//! The Qwen3 decoder (dense models: Qwen3-0.6B … 32B and fine-tunes such as farabi-1.7b),
//! the Llama decoder, which is the same without the per-head norms, and the Qwen3.5 hybrid
//! ([`Architecture`]).
//!
//! ```text
//! x = embed[token]
//! per layer:  h = RMSNorm(x)
//!             q, k, v = Wq·h, Wk·h, Wv·h            (GQA: fewer K/V heads than Q heads)
//!             q, k = RMSNorm per head (q_norm, k_norm; Qwen3 only), then RoPE (rotate-half)
//!             x += Wo · softmax(q·kᵀ / √d, causal) · v
//!             h = RMSNorm(x);  x += W_down · (SiLU(W_gate·h) ⊙ W_up·h)
//! logits = lm_head · RMSNorm(x)                     (lm_head = embed when tied)
//! ```
//!
//! Llama 3.1+ stretches the RoPE wavelengths ([`RopeScaling`]).
//!
//! Qwen3.5 (text part of `Qwen3_5ForConditionalGeneration`; the vision tower is not read)
//! mixes two kinds of layers ([`LayerKind`]):
//!
//! ```text
//! attention:  as Qwen3, but Wq gives a query and a gate per head, RoPE turns only the
//!             first rotary_dim values of a head, and the output is ⊙ sigmoid(gate)
//! DeltaNet:   q, k, v = SiLU(causal depthwise conv(Wqkv·h)),  q, k L2-normalised per head
//!             β = sigmoid(Wb·h),  g = −exp(A_log) · softplus(Wa·h + dt_bias)
//!             per value head (k head = value head / (value heads / key heads)):
//!               S ← exp(g)·S;  S ← S + k ⊗ β(v − Sᵀk);  o = Sᵀ q / √dk
//!             x += Wout · (RMSNorm(o) ⊙ SiLU(Wz·h))   per value head
//! ```
//!
//! Its RMSNorm weights are stored as offsets from 1 (except the gated norm in DeltaNet);
//! they are loaded as `1 + w`. A DeltaNet layer keeps a fixed-size state instead of keys
//! and values ([`KvCache`]).
//!
//! Weights stay in their stored type (`bf16` halves the memory and the bandwidth of
//! every token); arithmetic is `f32`. Linear weights are `[out, in]` as in Hugging Face.

use crate::calibrate::{ActivationStats, MatrixInput};
use crate::rglm::{Rglm, StoredDType};
use rust_math::blas::gemm_acc;
use rust_math::parallel::for_each_chunk;
use rust_math::quant::{quantize_q8, Q4Matrix, Q8Matrix, BLOCK};
use rust_math::store::Store;
use crate::{Error, Result};
use rust_gpt::dataset::json::{self, Json};

/// The model family, from `model_type` in `config.json`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Architecture {
    /// `qwen3`: RMSNorm of every query and key head before RoPE.
    Qwen3,
    /// `llama`: no per-head norms.
    Llama,
    /// `qwen3_5`: Gated DeltaNet and gated-attention layers ([`LayerKind`]).
    Qwen35,
    /// `mistral`: Llama with an optional sliding attention window ([`Qwen3Config::windows`]);
    /// graph engine only ([`Architecture::graph_only`]).
    Mistral,
    /// `gemma3_text` (or the text part of `gemma3`): `1 + w` RMSNorms, the embedding scaled by
    /// √hidden_size, norms after attention and around the MLP, GELU (tanh) gating, sliding and
    /// global layers with their own RoPE bases ([`GemmaConfig`]); graph engine only.
    Gemma3,
    /// `phi3`: Llama with q, k, v in one `qkv_proj` and gate, up in one `gate_up_proj` (split
    /// by rows when loaded), an optional sliding window and partial RoPE; graph engine only.
    Phi3,
    /// `qwen3_moe`: Qwen3 attention and mixture-of-experts feed-forward layers ([`MoeConfig`]);
    /// graph engine only.
    Qwen3Moe,
    /// `mixtral`: Mistral attention and mixture-of-experts feed-forward layers; graph engine only.
    Mixtral,
}

impl Architecture {
    /// Whether only the graph engine ([`crate::graph`]) runs this family: [`Qwen3::load`] and the
    /// GPU decoders refuse it.
    pub fn graph_only(self) -> bool {
        matches!(self, Architecture::Mistral | Architecture::Gemma3 | Architecture::Phi3 | Architecture::Qwen3Moe | Architecture::Mixtral)
    }
}

/// The token mixer of a layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LayerKind {
    /// Softmax attention over the cached keys and values (`full_attention`).
    Attention,
    /// Gated DeltaNet, a linear attention with a fixed-size state (`linear_attention`).
    DeltaNet,
}

/// The sizes of Qwen3.5's Gated DeltaNet layers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DeltaNetConfig {
    /// Query/key heads.
    pub key_heads: usize,
    /// Value heads (a multiple of `key_heads`).
    pub value_heads: usize,
    /// Width of a query/key head.
    pub key_dim: usize,
    /// Width of a value head.
    pub value_dim: usize,
    /// Taps of the causal convolution.
    pub conv_kernel: usize,
}

impl DeltaNetConfig {
    /// Channels of the convolution: queries, keys and values.
    pub fn conv_channels(&self) -> usize {
        2 * self.key_heads * self.key_dim + self.value_heads * self.value_dim
    }

    /// Values of the recurrent state of one layer.
    pub fn state_len(&self) -> usize {
        self.value_heads * self.key_dim * self.value_dim
    }
}

/// The mixture-of-experts feed-forward layers of Qwen3-MoE and Mixtral: a router picks the
/// `top_k` most likely of `experts` SwiGLU experts per token (softmax over all experts; ties go
/// to the lower index), whose outputs are added with their probabilities as weights (divided by
/// their sum when `normalize`).
#[derive(Debug, Clone, PartialEq)]
pub struct MoeConfig {
    /// Experts per layer.
    pub experts: usize,
    /// Experts per token.
    pub top_k: usize,
    /// Width of one expert's feed-forward layer.
    pub expert_size: usize,
    /// Whether the chosen experts' weights are divided by their sum (Mixtral always; Qwen3-MoE's
    /// `norm_topk_prob`).
    pub normalize: bool,
    /// Per layer: experts, or a dense feed-forward layer of `intermediate_size` (Qwen3-MoE's
    /// `mlp_only_layers` and `decoder_sparse_step`).
    pub sparse: Vec<bool>,
}

/// Gemma 3's settings beyond the common ones.
#[derive(Debug, Clone, PartialEq)]
pub struct GemmaConfig {
    /// Scores are multiplied by `query_pre_attn_scalar^(−1/2)`.
    pub query_pre_attn_scalar: f64,
    /// RoPE base of the global (`full_attention`) layers.
    pub global_theta: f64,
    /// Linear RoPE scaling of the global layers (positions divided by it; 1 = none).
    pub global_factor: f64,
    /// RoPE base of the sliding (`sliding_attention`) layers.
    pub local_theta: f64,
    /// Linear RoPE scaling of the sliding layers (1 = none).
    pub local_factor: f64,
    /// Whether each layer is a sliding one (local RoPE, and [`Qwen3Config::windows`]).
    pub sliding: Vec<bool>,
    /// The weights belong to `Gemma3ForConditionalGeneration` (`model_type: "gemma3"`): their
    /// names start with `language_model.model.`.
    pub multimodal: bool,
}

/// RoPE frequencies `θ^(−2i/d)` of `d` turned values per head, divided by a linear `factor`.
pub fn rope_frequencies(theta: f64, d: usize, factor: f64) -> Vec<f64> {
    (0..d / 2).map(|i| theta.powf(-((2 * i) as f64) / d as f64) / factor).collect()
}

/// Llama 3's RoPE scaling (`rope_type: "llama3"`): long wavelengths are divided by
/// `factor`, short ones kept, and those in between interpolated.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RopeScaling {
    /// Divisor of the low frequencies.
    pub factor: f64,
    /// Wavelengths above `original_max_position_embeddings / low_freq_factor` are scaled.
    pub low_freq_factor: f64,
    /// Wavelengths below `original_max_position_embeddings / high_freq_factor` are kept.
    pub high_freq_factor: f64,
    /// The context length of pre-training.
    pub original_max_position_embeddings: f64,
}

impl RopeScaling {
    /// Applies the scaling to RoPE frequencies, as `_compute_llama3_parameters` in
    /// transformers does.
    pub fn apply(&self, inv_freq: &mut [f64]) {
        let low_wavelen = self.original_max_position_embeddings / self.low_freq_factor;
        let high_wavelen = self.original_max_position_embeddings / self.high_freq_factor;
        for f in inv_freq {
            let wavelen = 2.0 * std::f64::consts::PI / *f;
            if wavelen > low_wavelen {
                *f /= self.factor;
            } else if wavelen >= high_wavelen {
                let smooth = (self.original_max_position_embeddings / wavelen - self.low_freq_factor) / (self.high_freq_factor - self.low_freq_factor);
                *f = (1.0 - smooth) * *f / self.factor + smooth * *f;
            }
        }
    }
}

/// The hyper-parameters of a Qwen3, Llama or Qwen3.5 model, from its `config.json`.
#[derive(Debug, Clone, PartialEq)]
pub struct Qwen3Config {
    /// The model family.
    pub architecture: Architecture,
    /// The mixer of each layer (all [`LayerKind::Attention`] except in Qwen3.5).
    pub layer_kinds: Vec<LayerKind>,
    /// Sizes of the DeltaNet layers (Qwen3.5 only).
    pub delta_net: Option<DeltaNetConfig>,
    /// Values of a head that RoPE turns (`head_dim` except in Qwen3.5).
    pub rotary_dim: usize,
    /// RoPE scaling (Llama 3.1+), if any.
    pub rope_scaling: Option<RopeScaling>,
    /// Rows of the embedding table (may exceed the tokenizer's vocabulary).
    pub vocab_size: usize,
    /// Model width.
    pub hidden_size: usize,
    /// Width of the feed-forward layer.
    pub intermediate_size: usize,
    /// Number of decoder layers.
    pub num_layers: usize,
    /// Query heads.
    pub num_heads: usize,
    /// Key/value heads (divides `num_heads`).
    pub num_kv_heads: usize,
    /// Width of one head.
    pub head_dim: usize,
    /// RMSNorm epsilon.
    pub rms_norm_eps: f32,
    /// RoPE base frequency.
    pub rope_theta: f64,
    /// Whether the output layer reuses the embedding table.
    pub tie_word_embeddings: bool,
    /// Longest context the model was trained for.
    pub max_position_embeddings: usize,
    /// The attention window of each layer: a query sees only the keys of the last `w` positions
    /// (itself included) when `Some(w)`, as transformers' `sliding_window_overlay`; `None` = all.
    pub windows: Vec<Option<usize>>,
    /// Gemma 3's own settings.
    pub gemma: Option<GemmaConfig>,
    /// The mixture-of-experts layers (Qwen3-MoE, Mixtral).
    pub moe: Option<MoeConfig>,
}

impl Qwen3Config {
    /// The configuration stored in an `.rglm` file (its `config.json`).
    ///
    /// # Errors
    /// [`Error::Config`] if the file has no `config.json`; otherwise as [`Qwen3Config::from_json`].
    pub fn from_rglm(file: &Rglm) -> Result<Self> {
        let text = file.meta("config.json").ok_or_else(|| Error::Config(format!("{} does not contain config.json", file.path().display())))?;
        Self::from_json(text)
    }

    /// Parses and validates a Hugging Face `config.json`.
    ///
    /// # Errors
    /// * [`Error::Format`] for invalid JSON or a missing or mistyped field.
    /// * [`Error::Config`] for a model or option this crate does not implement (another
    ///   architecture, a `rope_scaling` other than Llama 3's, a sliding window, attention
    ///   or MLP biases, an activation other than SiLU) or inconsistent sizes.
    pub fn from_json(text: &str) -> Result<Self> {
        let outer = json::parse(text).map_err(|e| Error::Format(format!("config.json: not valid JSON: {e}")))?;
        // Qwen3.5 keeps the language model's settings in "text_config".
        let root = match outer.get("model_type").and_then(Json::as_str) {
            Some(kind @ ("qwen3_5" | "gemma3")) => outer.get("text_config").filter(|t| matches!(t, Json::Object(_))).ok_or_else(|| Error::Format(format!("config.json: {kind} needs a text_config object")))?,
            _ => &outer,
        };
        let usize_field = |k: &str| {
            root.get(k).and_then(Json::as_usize).filter(|&v| v > 0).ok_or_else(|| Error::Format(format!("config.json: {k} must be a positive integer")))
        };
        let positive = |v: Option<&Json>| v.and_then(Json::as_f64).filter(|v| v.is_finite() && *v > 0.0);
        let float_field = |k: &str| positive(root.get(k)).ok_or_else(|| Error::Format(format!("config.json: {k} must be a positive number")));
        let unsupported = |what: String| Error::Config(format!("unsupported model: {what}"));
        let architecture = match root.get("model_type").and_then(Json::as_str) {
            Some("qwen3") => Architecture::Qwen3,
            Some("llama") => Architecture::Llama,
            Some("qwen3_5_text") => Architecture::Qwen35,
            Some("mistral") => Architecture::Mistral,
            Some("gemma3_text") => Architecture::Gemma3,
            Some("phi3") => Architecture::Phi3,
            Some("qwen3_moe") => Architecture::Qwen3Moe,
            Some("mixtral") => Architecture::Mixtral,
            other => return Err(unsupported(format!("model_type {other:?} (expected \"qwen3\", \"llama\", \"qwen3_5\", \"mistral\", \"gemma3\", \"phi3\", \"qwen3_moe\" or \"mixtral\")"))),
        };
        let is_gemma = architecture == Architecture::Gemma3;
        let activation = if is_gemma { "gelu_pytorch_tanh" } else { "silu" };
        for key in ["hidden_act", "hidden_activation"] {
            match root.get(key) {
                None | Some(Json::Null) => {}
                Some(a) if a.as_str() == Some(activation) => {}
                Some(a) if key == "hidden_activation" && !is_gemma => {
                    return Err(unsupported(format!("{key} {a}")));
                }
                Some(a) => return Err(unsupported(format!("{key} {a}"))),
            }
        }
        if architecture == Architecture::Mistral && root.get("layer_types").is_some() {
            return Err(unsupported("mistral with layer_types".into()));
        }
        for flag in ["attention_bias", "mlp_bias", "use_sliding_window"] {
            if matches!(root.get(flag), Some(Json::Bool(true))) {
                return Err(unsupported(format!("{flag} = true")));
            }
        }
        let rope_scaling = match root.get("rope_scaling") {
            None | Some(Json::Null) => None,
            // Gemma 3's linear scaling is read with its other RoPE settings
            Some(_) if is_gemma => None,
            Some(s) => {
                let kind = s.get("rope_type").or_else(|| s.get("type")).and_then(Json::as_str);
                if architecture != Architecture::Llama || kind != Some("llama3") {
                    return Err(unsupported(format!("rope_scaling {s}")));
                }
                let field = |k: &str| positive(s.get(k)).ok_or_else(|| Error::Format(format!("config.json: rope_scaling.{k} must be a positive number")));
                let scaling = RopeScaling {
                    factor: field("factor")?,
                    low_freq_factor: field("low_freq_factor")?,
                    high_freq_factor: field("high_freq_factor")?,
                    original_max_position_embeddings: field("original_max_position_embeddings")?,
                };
                if scaling.high_freq_factor <= scaling.low_freq_factor {
                    return Err(Error::Config(format!("rope_scaling: high_freq_factor must exceed low_freq_factor in {s}")));
                }
                Some(scaling)
            }
        };
        let qwen35 = architecture == Architecture::Qwen35;
        let num_layers = usize_field("num_hidden_layers")?;
        let gemma = if is_gemma { Some(gemma_settings(root, &outer, num_layers)?) } else { None };
        let (layer_kinds, delta_net) = if qwen35 { hybrid_layers(root, num_layers, &usize_field)? } else { (vec![LayerKind::Attention; num_layers], None) };
        // Qwen3.5 keeps rope_theta and partial_rotary_factor in "rope_parameters".
        let rope = if qwen35 {
            let r = root.get("rope_parameters").filter(|r| matches!(r, Json::Object(_))).ok_or_else(|| Error::Format("config.json: rope_parameters must be an object".into()))?;
            if r.get("rope_type").and_then(Json::as_str).is_some_and(|t| t != "default") {
                return Err(unsupported(format!("rope_parameters {r}")));
            }
            if !matches!(root.get("attn_output_gate"), None | Some(Json::Bool(true))) {
                return Err(unsupported("attn_output_gate = false".into()));
            }
            r
        } else {
            root
        };
        let num_heads = usize_field("num_attention_heads")?;
        let num_kv_heads = usize_field("num_key_value_heads")?;
        if !num_heads.is_multiple_of(num_kv_heads) {
            return Err(Error::Config(format!("{num_heads} attention heads are not a multiple of {num_kv_heads} key/value heads")));
        }
        let hidden_size = usize_field("hidden_size")?;
        // Llama, Mistral and Phi-3 may leave head_dim out: it is then hidden_size / num_attention_heads.
        let optional_head_dim = matches!(architecture, Architecture::Llama | Architecture::Mistral | Architecture::Phi3 | Architecture::Mixtral);
        let head_dim = match (optional_head_dim, root.get("head_dim")) {
            (true, None | Some(Json::Null)) if hidden_size.is_multiple_of(num_heads) => hidden_size / num_heads,
            (true, None | Some(Json::Null)) => {
                return Err(Error::Config(format!("hidden_size {hidden_size} is not a multiple of {num_heads} heads")));
            }
            _ => usize_field("head_dim")?,
        };
        if !head_dim.is_multiple_of(2) {
            return Err(Error::Config(format!("head_dim {head_dim} must be even for RoPE")));
        }
        let rotary_dim = match rope.get("partial_rotary_factor") {
            None | Some(Json::Null) => head_dim,
            Some(f) => {
                let f = positive(Some(f)).filter(|&f| f <= 1.0).ok_or_else(|| Error::Format(format!("config.json: partial_rotary_factor must be in (0, 1], not {f}")))?;
                (head_dim as f64 * f) as usize // Python's int(): truncation
            }
        };
        if rotary_dim == 0 || !rotary_dim.is_multiple_of(2) {
            return Err(Error::Config(format!("RoPE needs an even, positive number of values per head, not {rotary_dim}")));
        }
        let rope_theta = match &gemma {
            Some((g, _)) => g.global_theta,
            None => positive(rope.get("rope_theta")).ok_or_else(|| Error::Format("config.json: rope_theta must be a positive number".into()))?,
        };
        let tie = root.get("tie_word_embeddings").or_else(|| outer.get("tie_word_embeddings"));
        // transformers' Gemma 3 ties the output layer unless told otherwise
        let tie_word_embeddings = match tie {
            Some(Json::Bool(t)) => *t,
            _ => is_gemma,
        };
        // Mistral: transformers' default window is 4096 when config.json has no sliding_window
        let window = match (architecture, root.get("sliding_window")) {
            (Architecture::Mistral, None) => Some(4096),
            (Architecture::Mistral, Some(Json::Null)) => None,
            (Architecture::Mistral, Some(w)) => Some(w.as_usize().filter(|&w| w > 0).ok_or_else(|| Error::Format(format!("config.json: sliding_window must be a positive integer or null, not {w}")))?),
            // Phi-3 and Mixtral: transformers' default is no window
            (Architecture::Phi3 | Architecture::Mixtral, None | Some(Json::Null)) => None,
            (Architecture::Phi3 | Architecture::Mixtral, Some(w)) => Some(w.as_usize().filter(|&w| w > 0).ok_or_else(|| Error::Format(format!("config.json: sliding_window must be a positive integer or null, not {w}")))?),
            _ => None,
        };
        let (gemma, windows) = match gemma {
            Some((g, windows)) => (Some(g), windows),
            None => (None, vec![window; num_layers]),
        };
        let moe = match architecture {
            Architecture::Qwen3Moe => {
                let step = match root.get("decoder_sparse_step") {
                    None | Some(Json::Null) => 1,
                    Some(_) => usize_field("decoder_sparse_step")?,
                };
                let dense: Vec<usize> = match root.get("mlp_only_layers") {
                    None | Some(Json::Null) => Vec::new(),
                    Some(Json::Array(ids)) => ids.iter().map(|v| v.as_usize().ok_or_else(|| Error::Format(format!("config.json: mlp_only_layers holds {v}")))).collect::<Result<_>>()?,
                    Some(v) => return Err(Error::Format(format!("config.json: mlp_only_layers must be a list, not {v}"))),
                };
                let normalize = match root.get("norm_topk_prob") {
                    None | Some(Json::Null) => false, // transformers' default
                    Some(Json::Bool(b)) => *b,
                    Some(v) => return Err(Error::Format(format!("config.json: norm_topk_prob must be true or false, not {v}"))),
                };
                let experts = usize_field("num_experts")?;
                Some(MoeConfig {
                    experts,
                    top_k: usize_field("num_experts_per_tok")?,
                    expert_size: usize_field("moe_intermediate_size")?,
                    normalize,
                    sparse: (0..num_layers).map(|i| !dense.contains(&i) && (i + 1).is_multiple_of(step)).collect(),
                })
            }
            Architecture::Mixtral => Some(MoeConfig {
                experts: usize_field("num_local_experts")?,
                top_k: usize_field("num_experts_per_tok")?,
                expert_size: usize_field("intermediate_size")?,
                normalize: true,
                sparse: vec![true; num_layers],
            }),
            _ => None,
        };
        if let Some(m) = &moe {
            if m.top_k > m.experts {
                return Err(Error::Config(format!("{} experts per token but only {} experts", m.top_k, m.experts)));
            }
        }
        Ok(Self {
            architecture,
            layer_kinds,
            delta_net,
            rotary_dim,
            rope_scaling,
            vocab_size: usize_field("vocab_size")?,
            hidden_size,
            intermediate_size: usize_field("intermediate_size")?,
            num_layers,
            num_heads,
            num_kv_heads,
            head_dim,
            rms_norm_eps: float_field("rms_norm_eps")? as f32,
            rope_theta,
            tie_word_embeddings,
            max_position_embeddings: usize_field("max_position_embeddings")?,
            windows,
            gemma,
            moe,
        })
    }

    /// The RoPE frequency of each turned pair of a head, `θ^(−2i/d)` with `d` =
    /// [`rotary_dim`](Self::rotary_dim), scaled if the model asks.
    pub fn inv_freq(&self) -> Vec<f64> {
        let hd = self.rotary_dim;
        let mut f: Vec<f64> = (0..hd / 2).map(|i| self.rope_theta.powf(-((2 * i) as f64) / hd as f64)).collect();
        if let Some(s) = &self.rope_scaling {
            s.apply(&mut f);
        }
        f
    }

    /// The prefix of the language model's tensor names (`model.`, or
    /// `model.language_model.` in Qwen3.5).
    pub fn tensor_prefix(&self) -> &'static str {
        match self.architecture {
            Architecture::Qwen35 => "model.language_model.",
            Architecture::Gemma3 if self.gemma.as_ref().is_some_and(|g| g.multimodal) => "language_model.model.",
            _ => "model.",
        }
    }
}

/// Gemma 3's settings and the attention window of each layer. Both the `config.json` layout of
/// transformers 4 (`rope_theta`, `rope_local_base_freq`, `rope_scaling`, `sliding_window_pattern`)
/// and that of transformers 5 (`rope_parameters` per layer type, `layer_types`) are read, with
/// transformers' defaults (bases 10⁶ and 10⁴, a window of 4096, every sixth layer global).
fn gemma_settings(root: &Json, outer: &Json, num_layers: usize) -> Result<(GemmaConfig, Vec<Option<usize>>)> {
    let unsupported = |what: String| Error::Config(format!("unsupported model: {what}"));
    let positive = |v: &Json| v.as_f64().filter(|v| v.is_finite() && *v > 0.0);
    let number = |key: &str, default: f64| -> Result<f64> {
        match root.get(key) {
            None | Some(Json::Null) => Ok(default),
            Some(v) => positive(v).ok_or_else(|| Error::Format(format!("config.json: {key} must be a positive number, not {v}"))),
        }
    };
    for key in ["final_logit_softcapping", "attn_logit_softcapping"] {
        if !matches!(root.get(key), None | Some(Json::Null)) {
            return Err(unsupported(format!("{key} = {}", root.get(key).expect("present"))));
        }
    }
    if matches!(root.get("use_bidirectional_attention"), Some(Json::Bool(true))) {
        return Err(unsupported("use_bidirectional_attention = true".into()));
    }
    // (theta, linear factor) of one rope_parameters / rope_scaling entry
    let rope_entry = |what: &str, entry: &Json, theta: Option<f64>| -> Result<(f64, f64)> {
        let kind = entry.get("rope_type").or_else(|| entry.get("type")).and_then(Json::as_str).unwrap_or("default");
        let theta = match entry.get("rope_theta") {
            Some(t) => positive(t).ok_or_else(|| Error::Format(format!("config.json: {what}.rope_theta must be a positive number")))?,
            None => theta.ok_or_else(|| Error::Format(format!("config.json: {what} needs rope_theta")))?,
        };
        match kind {
            "default" => Ok((theta, 1.0)),
            "linear" => {
                let factor = entry.get("factor").and_then(positive).ok_or_else(|| Error::Format(format!("config.json: {what}.factor must be a positive number")))?;
                Ok((theta, factor))
            }
            _ => Err(unsupported(format!("{what} {entry}"))),
        }
    };
    let ((global_theta, global_factor), (local_theta, local_factor)) = match root.get("rope_parameters") {
        Some(r @ Json::Object(_)) => {
            let part = |key: &str, theta: f64| match r.get(key) {
                None | Some(Json::Null) => Ok((theta, 1.0)),
                Some(e) => rope_entry(&format!("rope_parameters.{key}"), e, Some(theta)),
            };
            (part("full_attention", 1e6)?, part("sliding_attention", 1e4)?)
        }
        Some(Json::Null) | None => {
            let global = match root.get("rope_scaling") {
                None | Some(Json::Null) => (number("rope_theta", 1e6)?, 1.0),
                Some(s) => rope_entry("rope_scaling", s, Some(number("rope_theta", 1e6)?))?,
            };
            (global, (number("rope_local_base_freq", 1e4)?, 1.0))
        }
        Some(r) => return Err(Error::Format(format!("config.json: rope_parameters must be an object, not {r}"))),
    };
    let sliding: Vec<bool> = match root.get("layer_types") {
        None | Some(Json::Null) => {
            let pattern = match root.get("sliding_window_pattern") {
                None | Some(Json::Null) => 6,
                Some(p) => p.as_usize().filter(|&p| p > 0).ok_or_else(|| Error::Format(format!("config.json: sliding_window_pattern must be a positive integer, not {p}")))?,
            };
            (0..num_layers).map(|i| !(i + 1).is_multiple_of(pattern)).collect()
        }
        Some(types) => {
            let types = types.as_array().ok_or_else(|| Error::Format("config.json: layer_types must be an array".into()))?;
            if types.len() != num_layers {
                return Err(Error::Config(format!("layer_types has {} entries for {num_layers} layers", types.len())));
            }
            types
                .iter()
                .map(|t| match t.as_str() {
                    Some("sliding_attention") => Ok(true),
                    Some("full_attention") => Ok(false),
                    _ => Err(unsupported(format!("layer type {t}"))),
                })
                .collect::<Result<_>>()?
        }
    };
    let window = match root.get("sliding_window") {
        None => Some(4096),
        Some(Json::Null) => None,
        Some(w) => Some(w.as_usize().filter(|&w| w > 0).ok_or_else(|| Error::Format(format!("config.json: sliding_window must be a positive integer or null, not {w}")))?),
    };
    let windows = sliding.iter().map(|&s| if s { window } else { None }).collect();
    let multimodal = outer.get("model_type").and_then(Json::as_str) == Some("gemma3");
    let g = GemmaConfig { query_pre_attn_scalar: number("query_pre_attn_scalar", 256.0)?, global_theta, global_factor, local_theta, local_factor, sliding, multimodal };
    Ok((g, windows))
}

/// Qwen3.5's `layer_types` and DeltaNet sizes.
fn hybrid_layers(root: &Json, num_layers: usize, usize_field: &dyn Fn(&str) -> Result<usize>) -> Result<(Vec<LayerKind>, Option<DeltaNetConfig>)> {
    let types = root.get("layer_types").and_then(Json::as_array).ok_or_else(|| Error::Format("config.json: layer_types must be an array".into()))?;
    if types.len() != num_layers {
        return Err(Error::Config(format!("layer_types has {} entries for {num_layers} layers", types.len())));
    }
    let kinds = types
        .iter()
        .map(|t| match t.as_str() {
            Some("full_attention") => Ok(LayerKind::Attention),
            Some("linear_attention") => Ok(LayerKind::DeltaNet),
            _ => Err(Error::Config(format!("unsupported model: layer type {t}"))),
        })
        .collect::<Result<Vec<_>>>()?;
    if root.get("mlp_only_layers").and_then(Json::as_array).is_some_and(|l| !l.is_empty()) {
        return Err(Error::Config("unsupported model: mlp_only_layers".into()));
    }
    let delta = DeltaNetConfig {
        key_heads: usize_field("linear_num_key_heads")?,
        value_heads: usize_field("linear_num_value_heads")?,
        key_dim: usize_field("linear_key_head_dim")?,
        value_dim: usize_field("linear_value_head_dim")?,
        conv_kernel: usize_field("linear_conv_kernel_dim")?,
    };
    if !delta.value_heads.is_multiple_of(delta.key_heads) {
        return Err(Error::Config(format!("{} DeltaNet value heads are not a multiple of {} key heads", delta.value_heads, delta.key_heads)));
    }
    Ok((kinds, Some(delta)))
}

/// A weight matrix `[rows, cols]`, row-major, in its stored type.
#[derive(Debug, Clone, PartialEq)]
pub enum Matrix {
    /// bfloat16 bits.
    Bf16 {
        /// Row-major bits (owned, or shared with a memory-mapped file).
        data: Store<u16>,
        /// Rows.
        rows: usize,
        /// Columns.
        cols: usize,
    },
    /// 8-bit blocks (`Q8_0`).
    Q8(Q8Matrix),
    /// 4-bit blocks (`Q4_0`).
    Q4(Q4Matrix),
    /// 32-bit floats.
    F32 {
        /// Row-major values (owned, or shared with a memory-mapped file).
        data: Store<f32>,
        /// Rows.
        rows: usize,
        /// Columns.
        cols: usize,
    },
}

impl Matrix {
    /// Whether the elements are shared with a memory-mapped file (`Rglm::open_mapped`)
    /// instead of owned.
    pub fn is_shared(&self) -> bool {
        match self {
            Self::Bf16 { data, .. } => data.is_shared(),
            Self::F32 { data, .. } => data.is_shared(),
            Self::Q8(m) => m.is_shared(),
            Self::Q4(m) => m.is_shared(),
        }
    }

    /// Rows.
    pub fn rows(&self) -> usize {
        match self {
            Self::Bf16 { rows, .. } | Self::F32 { rows, .. } => *rows,
            Self::Q8(m) => m.rows(),
            Self::Q4(m) => m.rows(),
        }
    }

    /// Columns.
    pub fn cols(&self) -> usize {
        match self {
            Self::Bf16 { cols, .. } | Self::F32 { cols, .. } => *cols,
            Self::Q8(m) => m.cols(),
            Self::Q4(m) => m.cols(),
        }
    }

    /// Writes row `r` as `f32` into `out` (`cols` long).
    pub(crate) fn row_into(&self, r: usize, out: &mut [f32]) {
        match self {
            Self::Bf16 { data, cols, .. } => {
                for (o, &b) in out.iter_mut().zip(&data[r * cols..(r + 1) * cols]) {
                    *o = f32::from_bits(u32::from(b) << 16);
                }
            }
            Self::F32 { data, cols, .. } => out.copy_from_slice(&data[r * cols..(r + 1) * cols]),
            Self::Q8(m) => m.dequantize_row(r, out).expect("row and width checked by the caller"),
            Self::Q4(m) => m.dequantize_row(r, out).expect("row and width checked by the caller"),
        }
    }

    /// `out[t] = self · xs[t]` for `t` tokens: `xs` is `t × cols`, `out` is `t × rows`.
    /// Rows are split over the [`rust_math::parallel`] threads; each output element is
    /// computed by one thread in a fixed order, so results do not depend on the thread
    /// count.
    ///
    /// One token (generation) is a matrix–vector product on the stored weights (`Q8`
    /// with 8-bit activations; a non-finite input then makes every output NaN). Up to
    /// 12 tokens on `Q8` weights (24 on `Q4`; any number on `aarch64`) take the same path,
    /// reading each weight row once for several of them, with the bits of one token at a
    /// time. Longer prompts (and several tokens on `f32`/`bf16` weights) convert each block of rows to `f32` once and
    /// multiply it with all tokens through `rust_math`'s blocked GEMM.
    pub fn matmul(&self, xs: &[f32], out: &mut [f32]) {
        let (rows, cols) = (self.rows(), self.cols());
        let t = xs.len() / cols;
        debug_assert_eq!(xs.len(), t * cols);
        debug_assert_eq!(out.len(), t * rows);
        if t == 1 {
            Self::matvec_stacked(&[self], xs, out, &mut QuantizedInput::default());
            return;
        }
        let most = match self {
            Self::Q8(_) => Q8_TOKENS,
            Self::Q4(_) => Q4_TOKENS,
            _ => 0,
        };
        // On `aarch64` GEMM never won on quantised weights (see `Q8_TOKENS`).
        if t <= most || cfg!(target_arch = "aarch64") && most > 0 {
            for (x, o) in xs.chunks(QUANT_GROUP * cols).zip(out.chunks_mut(QUANT_GROUP * rows)) {
                self.matmul_quantized(x, x.len() / cols, o);
            }
            return;
        }
        // Xᵀ (cols × t), shared by all tasks.
        let mut xt = vec![0.0f32; cols * t];
        for (j, x) in xs.chunks_exact(cols).enumerate() {
            for (c, &v) in x.iter().enumerate() {
                xt[c * t + j] = v;
            }
        }
        // [rows][t]: each task owns a contiguous block of rows; transposed afterwards.
        let mut by_row = vec![0.0f32; rows * t];
        for_each_chunk(&mut by_row, GEMM_ROWS_PER_TASK * t, |ci, chunk| {
            let first = ci * GEMM_ROWS_PER_TASK;
            let n = chunk.len() / t;
            let mut converted = Vec::new();
            let w: &[f32] = match self {
                Self::F32 { data, .. } => &data[first * cols..(first + n) * cols],
                _ => {
                    converted.resize(n * cols, 0.0);
                    for (k, row) in converted.chunks_exact_mut(cols).enumerate() {
                        self.row_into(first + k, row);
                    }
                    &converted
                }
            };
            gemm_acc(w, &xt, chunk, n, cols, t).expect("block sizes match");
        });
        for (r, outs) in by_row.chunks_exact(t).enumerate() {
            for (j, &v) in outs.iter().enumerate() {
                out[j * rows + r] = v;
            }
        }
    }

    /// One vector `x` times the matrices `parts` stacked on top of each other: `out` holds
    /// `Σ rows` values, part after part, each with the bits of that part's
    /// [`Matrix::matmul`] of `x` (the forward pass multiplies one token's input with q, k, v,
    /// and with gate, up, this way: one pass over the threads, `x` quantised once).
    ///
    /// # Errors
    /// [`Error::Config`] if `parts` is empty, a part is not as wide as `x`, or `out` does
    /// not have `Σ rows` values.
    pub fn matvec_stack(parts: &[&Matrix], x: &[f32], out: &mut [f32]) -> Result<()> {
        if parts.is_empty() || parts.iter().any(|m| m.cols() != x.len()) {
            return Err(Error::Config(format!("{} matrices for a vector of {}: every one must be that wide", parts.len(), x.len())));
        }
        let rows: usize = parts.iter().map(|m| m.rows()).sum();
        if out.len() != rows {
            return Err(Error::Config(format!("{} outputs for {rows} rows", out.len())));
        }
        Self::matvec_stacked(parts, x, out, &mut QuantizedInput::default());
        Ok(())
    }

    /// [`Matrix::matvec_stack`] without the checks, quantising `x` (when any part is
    /// `Q8`/`Q4`) into `input`, whose buffers are reused between calls. Every output is
    /// computed alone, as [`Matrix::matmul`] computes it for its part.
    fn matvec_stacked(parts: &[&Matrix], x: &[f32], out: &mut [f32], input: &mut QuantizedInput) {
        debug_assert!(parts.iter().all(|m| m.cols() == x.len()));
        debug_assert_eq!(out.len(), parts.iter().map(|m| m.rows()).sum::<usize>());
        // Widths are multiples of 32 (checked at load), so only a non-finite input fails:
        // it gives NaN outputs, as an `f32` product would, not a panic.
        let quantised = parts.iter().any(|m| matches!(m, Self::Q8(_) | Self::Q4(_)));
        let finite = !quantised || quantize_q8(x, &mut input.quants, &mut input.scales).is_ok();
        let (q, s) = (&input.quants[..], &input.scales[..]);
        for_each_chunk(out, ROWS_PER_TASK, |ci, chunk| {
            // The chunk's rows `row..row + chunk.len()` of the stack, split where a part ends.
            let mut row = ci * ROWS_PER_TASK;
            let mut first = 0; // the stack row where `parts[p]` starts
            let mut rest = chunk;
            for m in parts {
                let end = first + m.rows();
                if row < end && !rest.is_empty() {
                    let (seg, tail) = rest.split_at_mut(rest.len().min(end - row));
                    let r0 = row - first;
                    match m {
                        Self::Q8(_) | Self::Q4(_) if !finite => seg.fill(f32::NAN),
                        Self::Q8(w) => w.matvec_rows(r0, q, s, seg).expect("shapes checked at load"),
                        Self::Q4(w) => w.matvec_rows(r0, q, s, seg).expect("shapes checked at load"),
                        _ => seg.iter_mut().enumerate().for_each(|(k, o)| *o = m.row_dot(r0 + k, x)),
                    }
                    row += seg.len();
                    rest = tail;
                }
                first = end;
            }
        });
    }

    /// A few tokens times a `Q8`/`Q4` matrix: every token is quantised to 8 bits as in the
    /// one-token product, and each weight row is read once for all of them
    /// (`matvec_rows_multi`). Every output has the bits of the one-token product; a token
    /// with a non-finite input gets NaN outputs.
    fn matmul_quantized(&self, xs: &[f32], t: usize, out: &mut [f32]) {
        let (rows, cols) = (self.rows(), self.cols());
        let (mut q, mut s) = (Vec::with_capacity(t * cols), Vec::with_capacity(t * cols / 32));
        let (mut qi, mut si) = (Vec::new(), Vec::new());
        let mut bad = vec![false; t];
        for (x, b) in xs.chunks_exact(cols).zip(&mut bad) {
            // Widths are multiples of 32 (checked at load), so only a non-finite input fails.
            if quantize_q8(x, &mut qi, &mut si).is_err() {
                *b = true;
                qi.clear();
                qi.resize(cols, 0);
                si.clear();
                si.resize(cols / 32, 0.0);
            }
            q.extend_from_slice(&qi);
            s.extend_from_slice(&si);
        }
        let mut by_row = vec![0.0f32; rows * t];
        for_each_chunk(&mut by_row, ROWS_PER_TASK * t, |ci, chunk| {
            let first = ci * ROWS_PER_TASK;
            match self {
                Self::Q8(m) => m.matvec_rows_multi(first, &q, &s, chunk),
                Self::Q4(m) => m.matvec_rows_multi(first, &q, &s, chunk),
                _ => unreachable!(),
            }
            .expect("shapes checked at load");
        });
        for (r, outs) in by_row.chunks_exact(t).enumerate() {
            for (j, &v) in outs.iter().enumerate() {
                out[j * rows + r] = if bad[j] { f32::NAN } else { v };
            }
        }
    }

    /// A new matrix of the given rows, in that order, stored as here.
    ///
    /// # Errors
    /// [`Error::Config`] if `rows` is empty or a row is out of range.
    pub fn select_rows(&self, rows: &[usize]) -> Result<Self> {
        let n = self.rows();
        if rows.is_empty() {
            return Err(Error::Config("no rows selected".into()));
        }
        if let Some(&bad) = rows.iter().find(|&&r| r >= n) {
            return Err(Error::Config(format!("row {bad} is outside the matrix ({n} rows)")));
        }
        let pick = |data_cols: usize| -> Vec<usize> { rows.iter().flat_map(|&r| r * data_cols..(r + 1) * data_cols).collect() };
        Ok(match self {
            Self::Bf16 { data, cols, .. } => Self::Bf16 { data: pick(*cols).into_iter().map(|i| data[i]).collect::<Vec<_>>().into(), rows: rows.len(), cols: *cols },
            Self::F32 { data, cols, .. } => Self::F32 { data: pick(*cols).into_iter().map(|i| data[i]).collect::<Vec<_>>().into(), rows: rows.len(), cols: *cols },
            Self::Q8(m) => Self::Q8(m.select_rows(rows).expect("rows checked")),
            Self::Q4(m) => Self::Q4(m.select_rows(rows).expect("rows checked")),
        })
    }

    /// Writes row `r` as `f32` into `out` (the embedding of token `r`), exactly as the
    /// forward pass reads it.
    ///
    /// # Errors
    /// [`Error::Config`] if `r` is outside the matrix or `out` is not `cols` long.
    pub fn row(&self, r: usize, out: &mut [f32]) -> Result<()> {
        if r >= self.rows() || out.len() != self.cols() {
            return Err(Error::Config(format!("row {r} into {} values: the matrix is {} × {}", out.len(), self.rows(), self.cols())));
        }
        self.row_into(r, out);
        Ok(())
    }

    /// Row `r` times `x`, with the same arithmetic as converting the row and using [`dot`].
    fn row_dot(&self, r: usize, x: &[f32]) -> f32 {
        match self {
            Self::F32 { data, cols, .. } => dot(&data[r * cols..(r + 1) * cols], x),
            Self::Bf16 { data, cols, .. } => dot_bf16(&data[r * cols..(r + 1) * cols], x),
            Self::Q8(_) | Self::Q4(_) => unreachable!("quantised rows go through matvec_rows"),
        }
    }
}

/// Smallest attention (multiply-adds of scores and weighted values over all heads) that is
/// split across threads, one query head per task.
const MIN_PARALLEL_ATTENTION: usize = 1 << 14;

/// A stored key/value element: `f32`, or `bf16` widened on the fly.
trait KvElem: Copy + Send + Sync {
    /// `q · row` with [`dot`]'s summation order.
    fn dot(q: &[f32], row: &[Self]) -> f32;
    /// `out += w · row`, element by element.
    fn axpy(out: &mut [f32], w: f32, row: &[Self]);
}

impl KvElem for f32 {
    fn dot(q: &[f32], row: &[f32]) -> f32 {
        dot(q, row)
    }
    fn axpy(out: &mut [f32], w: f32, row: &[f32]) {
        for (o, &v) in out.iter_mut().zip(row) {
            *o += w * v;
        }
    }
}

impl KvElem for u16 {
    fn dot(q: &[f32], row: &[u16]) -> f32 {
        dot_bf16(row, q)
    }
    fn axpy(out: &mut [f32], w: f32, row: &[u16]) {
        for (o, &v) in out.iter_mut().zip(row) {
            *o += w * rust_math::bf16::to_f32(v);
        }
    }
}

/// The sizes of one attention call.
#[derive(Clone, Copy)]
struct HeadShape {
    /// New rows (queries).
    t: usize,
    /// Positions before them.
    start: usize,
    nh: usize,
    /// Query heads per key/value head.
    group: usize,
    hd: usize,
    kv_width: usize,
    scale: f32,
    /// Keys a query sees, itself included (`usize::MAX`: all).
    window: usize,
}

/// Causal softmax attention of `q` (`t × nh·hd`) over the cached `keys`/`values`
/// (`(start + t) × kv_width`): per query head, `work` holds `start + t` scores, then the
/// head's `t` outputs. Heads run on threads once the work is large enough.
fn attend_heads<S: KvElem>(q: &[f32], keys: &[S], values: &[S], work: &mut [f32], sh: HeadShape) {
    let HeadShape { t, start, nh, group, hd, kv_width, scale, window } = sh;
    let most = start + t;
    let chunk = most + t * hd;
    let head_task = |head: usize, work: &mut [f32]| {
        let (scores, outs) = work.split_at_mut(most);
        let kvh = head / group;
        for i in 0..t {
            let visible = start + i + 1; // causal: positions first..=start+i
            let first = visible.saturating_sub(window);
            let qh = &q[(i * nh + head) * hd..][..hd];
            let scores = &mut scores[..visible - first];
            for (p, s) in scores.iter_mut().enumerate() {
                *s = S::dot(qh, &keys[(first + p) * kv_width + kvh * hd..][..hd]) * scale;
            }
            let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut sum = 0.0f32;
            for s in scores.iter_mut() {
                *s = (*s - max).exp();
                sum += *s;
            }
            let out = &mut outs[i * hd..][..hd];
            out.fill(0.0);
            for (p, &w) in scores.iter().enumerate() {
                S::axpy(out, w, &values[(first + p) * kv_width + kvh * hd..][..hd]);
            }
            let inv = 1.0 / sum;
            out.iter_mut().for_each(|o| *o *= inv);
        }
    };
    // multiply-adds of scores and weighted values over all heads and rows
    let macs = 2 * nh * hd * (t * start + t * (t + 1) / 2);
    if nh > 1 && macs >= MIN_PARALLEL_ATTENTION {
        for_each_chunk(work, chunk, head_task);
    } else {
        work.chunks_mut(chunk).enumerate().for_each(|(h, w)| head_task(h, w));
    }
}

/// [`attend_heads`] into `attn` (`t × nh·hd`, row-major by token then head): per query head
/// (one task each) the scores for the most visible positions, then the outputs of all `t`
/// rows. Heads are independent and each runs the same operations in the same order on any
/// thread, so the bits do not depend on the thread count. `work` is reused scratch.
fn attend_into<S: KvElem>(q: &[f32], keys: &[S], values: &[S], work: &mut Vec<f32>, sh: HeadShape, attn: &mut [f32]) {
    let HeadShape { t, start, nh, hd, .. } = sh;
    let most = start + t;
    let chunk = most + t * hd;
    work.resize(nh * chunk, 0.0);
    attend_heads(q, keys, values, work, sh);
    for (head, w) in work.chunks(chunk).enumerate() {
        for (i, out) in w[most..].chunks_exact(hd).enumerate() {
            attn[(i * nh + head) * hd..][..hd].copy_from_slice(out);
        }
    }
}

/// Causal softmax attention of `t` query rows (`t × nh·hd`) at positions `start..` over the
/// `f32` cache (`(start + t) × nkv·hd`), scores times `scale`, each query over at most the last
/// `window` positions; with `scale` = 1/√hd and no window, `Qwen3::attention`'s bits (the graph
/// engine's [`crate::graph::Op::Attention`]).
#[allow(clippy::too_many_arguments)]
pub(crate) fn attend_f32(q: &[f32], keys: &[f32], values: &[f32], work: &mut Vec<f32>, t: usize, start: usize, nh: usize, nkv: usize, hd: usize, scale: f32, window: Option<usize>, attn: &mut [f32]) {
    let shape = HeadShape { t, start, nh, group: nh / nkv, hd, kv_width: nkv * hd, scale, window: window.unwrap_or(usize::MAX) };
    attend_into(q, keys, values, work, shape, attn);
}

/// Rows of a matrix per parallel task (matrix–vector products).
const ROWS_PER_TASK: usize = 16;

/// A vector quantised to 8 bits for `Q8`/`Q4` products; the buffers are reused.
#[derive(Debug, Clone, Default)]
struct QuantizedInput {
    quants: Vec<i8>,
    scales: Vec<f32>,
}

/// Buffers of the forward pass, kept in the [`KvCache`] so that generating a token
/// allocates nothing but the returned logits (multi-token calls use their own).
#[derive(Debug, Clone, Default)]
struct Scratch {
    /// Residual stream, `t × d`.
    x: Vec<f32>,
    /// Normalised input of a block, `t × d`.
    h: Vec<f32>,
    /// Output of a block, `t × d`.
    proj: Vec<f32>,
    /// Queries (with Qwen3.5's gates), keys, values: `t × rows` each, one after another.
    qkv: Vec<f32>,
    /// Queries without the gates (Qwen3.5), `t × heads·head_dim`.
    q: Vec<f32>,
    /// Qwen3.5's output gates, `t × heads·head_dim`.
    gates: Vec<f32>,
    /// Attention outputs, `t × heads·head_dim`.
    attn: Vec<f32>,
    /// Feed-forward gate, then up projection: `t × intermediate` each.
    ffn: Vec<f32>,
    /// `h` (or another single row) quantised once for all the products that read it.
    input: QuantizedInput,
}

/// The scratch buffers [`Qwen3::attention`] writes into.
struct AttentionBuffers<'a> {
    qkv: &'a mut Vec<f32>,
    q: &'a mut Vec<f32>,
    gates: &'a mut Vec<f32>,
    attn: &'a mut Vec<f32>,
    input: &'a mut QuantizedInput,
}

/// Resizes `v` to `n` values (contents unspecified); no allocation once it has been as long.
fn sized(v: &mut Vec<f32>, n: usize) -> &mut [f32] {
    v.resize(n, 0.0);
    &mut v[..n]
}

/// `xs` (`t` rows) times each of `parts` (all as wide as a row): `out` holds the products
/// part after part, `t × rows` each. One token goes through [`Matrix::matvec_stacked`] (one
/// pass over the threads, `xs` quantised once); several through [`Matrix::matmul`] per part.
/// The bits are those of [`Matrix::matmul`] on every part either way.
fn project(parts: &[&Matrix], xs: &[f32], out: &mut [f32], input: &mut QuantizedInput) {
    let t = xs.len() / parts[0].cols();
    if t == 1 {
        Matrix::matvec_stacked(parts, xs, out, input);
        return;
    }
    let mut rest = out;
    for m in parts {
        let (o, tail) = rest.split_at_mut(t * m.rows());
        m.matmul(xs, o);
        rest = tail;
    }
}

/// Most tokens multiplied with a `Q8` matrix on its stored weights (8-bit activations, the
/// bits of one token at a time); longer prompts convert the weights to `f32` for GEMM.
/// Fedora (AVX2, 2 threads, Qwen3-1.7B Q8): 12 tokens 31.6 vs GEMM 25.1 tokens/s, 16 tokens
/// 35.4 vs 35.2. On `aarch64` there is no limit (`matmul` skips it): on the phone (NEON, 4 threads) GEMM stays
/// behind at every length measured (16 tokens 12.0 vs 3.7 tokens/s, 384 tokens 9.5 vs 5.9).
const Q8_TOKENS: usize = 12;

/// [`Q8_TOKENS`] for `Q4` matrices, whose conversion to `f32` costs more. Fedora (Qwen3-1.7B
/// Q4): 24 tokens 30.5 vs GEMM 26.5 tokens/s, 32 tokens 28.3 vs 34.5.
const Q4_TOKENS: usize = 24;

/// Tokens per pass over a quantised matrix. On the phone 8 beat 16, 32 and all at once (384
/// tokens, `Q8`, 4 threads: 9.5, 8.9, 7.9, 5.8 tokens/s): more vectors no longer fit in the
/// caches next to the weights. Elsewhere one pass takes everything up to the limits above.
const QUANT_GROUP: usize = if cfg!(target_arch = "aarch64") { 8 } else { 24 };

/// Rows of a matrix per parallel task (matrix products: larger blocks keep GEMM efficient).
const GEMM_ROWS_PER_TASK: usize = 64;

/// [`dot`] of a `bf16` row (widened on the fly) with `x`: the same products and the same
/// summation order, so the same result.
pub fn dot_bf16(a: &[u16], b: &[f32]) -> f32 {
    let w = |bits: u16| f32::from_bits(u32::from(bits) << 16);
    let mut acc = [0.0f32; 8];
    let (ca, cb) = (a.chunks_exact(8), b.chunks_exact(8));
    let (ra, rb) = (ca.remainder(), cb.remainder());
    for (x, y) in ca.zip(cb) {
        for k in 0..8 {
            acc[k] += w(x[k]) * y[k];
        }
    }
    let mut tail = 0.0;
    for (&x, y) in ra.iter().zip(rb) {
        tail += w(x) * y;
    }
    ((acc[0] + acc[4]) + (acc[1] + acc[5])) + ((acc[2] + acc[6]) + (acc[3] + acc[7])) + tail
}

/// Dot product with eight partial sums (vectorises; same order for any input).
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut acc = [0.0f32; 8];
    let (ca, cb) = (a.chunks_exact(8), b.chunks_exact(8));
    let (ra, rb) = (ca.remainder(), cb.remainder());
    for (x, y) in ca.zip(cb) {
        for k in 0..8 {
            acc[k] += x[k] * y[k];
        }
    }
    let mut tail = 0.0;
    for (x, y) in ra.iter().zip(rb) {
        tail += x * y;
    }
    ((acc[0] + acc[4]) + (acc[1] + acc[5])) + ((acc[2] + acc[6]) + (acc[3] + acc[7])) + tail
}

/// The causal depthwise convolution of a DeltaNet layer (taps `[channels][kernel]`) over the
/// kept inputs (`state`: the last `kernel − 1` rows) and the new `x` rows (`t × channels`), then
/// SiLU; `state` keeps the last `kernel − 1` rows afterwards. (`Qwen3::delta_net` and the graph
/// engine's `CausalConvSilu`.)
pub(crate) fn causal_conv_silu(x: &[f32], taps: &[f32], state: &mut [f32], ch: usize, kern: usize) -> Vec<f32> {
    let t = x.len() / ch;
    // The convolution reads the kept inputs, then the new ones.
    let mut hist = state.to_vec();
    hist.extend_from_slice(x);
    let mut out = vec![0.0f32; t * ch];
    for (i, row) in out.chunks_exact_mut(ch).enumerate() {
        for (cc, o) in row.iter_mut().enumerate() {
            let taps = &taps[cc * kern..][..kern];
            let mut sum = 0.0f32;
            for (j, &w) in taps.iter().enumerate() {
                sum += w * hist[(i + j) * ch + cc];
            }
            *o = silu(sum);
        }
    }
    state.copy_from_slice(&hist[t * ch..]);
    out
}

/// The gated delta rule of a DeltaNet layer over `t` rows: `qkv` (`t × channels`, queries and
/// keys L2-normalised in place, queries scaled by `1/√key_dim`), the update strengths `b` and
/// decays `a` (`t × value_heads`, before their sigmoid/softplus), `neg_a = −exp(A_log)`, and the
/// per-head states `recurrent` (`value_heads × key_dim × value_dim`, updated). Returns the
/// outputs (`t × value_heads·value_dim`). (`Qwen3::delta_net` and the graph's `DeltaRule`.)
pub(crate) fn delta_rule(qkv: &mut [f32], b: &[f32], a: &[f32], neg_a: &[f64], dt_bias: &[f32], recurrent: &mut [f32], dn: DeltaNetConfig) -> Vec<f32> {
    let (nk, nv, dk, dv) = (dn.key_heads, dn.value_heads, dn.key_dim, dn.value_dim);
    let ch = dn.conv_channels();
    let t = qkv.len() / ch;
    let state = recurrent;
        let q_scale = 1.0 / (dk as f32).sqrt();
        for row in qkv.chunks_exact_mut(ch) {
            let (qs, rest) = row.split_at_mut(nk * dk);
            qs.chunks_exact_mut(dk).for_each(|q| {
                l2_norm(q);
                q.iter_mut().for_each(|v| *v *= q_scale);
            });
            rest[..nk * dk].chunks_exact_mut(dk).for_each(l2_norm);
        }
        // Value heads are independent: one task per head runs all `t` tokens on the head's state
        // in place, writing its outputs to its own rows of `outs`. Each head does the same
        // operations in the same order on any thread, so the bits do not depend on the thread
        // count (`delta_net_bits_do_not_depend_on_threads`).
        let sd = dk * dv;
        let mut outs = vec![0.0f32; nv * t * dv];
        let mut tasks: Vec<(&mut [f32], &mut [f32])> = state.chunks_exact_mut(sd).zip(outs.chunks_exact_mut(t * dv)).collect();
        let qkv = &qkv[..];
        for_each_chunk(&mut tasks, 1, |head, task| {
            let (s, outs) = &mut task[0];
            let mut kv = vec![0.0f32; dv];
            let kh = head / (nv / nk);
            for i in 0..t {
                let row = &qkv[i * ch..][..ch];
                let (q, k, v) = (&row[kh * dk..][..dk], &row[nk * dk + kh * dk..][..dk], &row[2 * nk * dk + head * dv..][..dv]);
                let beta = sigmoid(b[i * nv + head]);
                let x = f64::from(a[i * nv + head] + dt_bias[head]);
                let softplus = if x > 20.0 { x } else { x.exp().ln_1p() };
                let decay = (neg_a[head] * softplus).exp() as f32;
                // S ← decay·S, and kv = Sᵀk with the decayed S
                kv.fill(0.0);
                for (srow, &ki) in s.chunks_exact_mut(dv).zip(k) {
                    for (sv, m) in srow.iter_mut().zip(kv.iter_mut()) {
                        *sv *= decay;
                        *m += *sv * ki;
                    }
                }
                // S ← S + k ⊗ β(v − kv), and o = Sᵀq with the new S
                kv.iter_mut().zip(v).for_each(|(m, &vv)| *m = (vv - *m) * beta);
                let o = &mut outs[i * dv..][..dv];
                o.fill(0.0);
                for ((srow, &ki), &qi) in s.chunks_exact_mut(dv).zip(k).zip(q) {
                    for ((sv, &delta), ov) in srow.iter_mut().zip(kv.iter()).zip(o.iter_mut()) {
                        *sv += ki * delta;
                        *ov += *sv * qi;
                    }
                }
            }
        });
        drop(tasks);
        let mut out = vec![0.0f32; t * nv * dv];
        for (head, o) in outs.chunks_exact(t * dv).enumerate() {
            for (i, row) in o.chunks_exact(dv).enumerate() {
                out[(i * nv + head) * dv..][..dv].copy_from_slice(row);
            }
        }
    out
}

/// `x ← x / √(mean(x²) + eps) ⊙ weight`, with the mean in `f64`.
pub(crate) fn rms_norm(x: &mut [f32], weight: &[f32], eps: f32) {
    let mean = x.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>() / x.len() as f64;
    let scale = (1.0 / (mean + f64::from(eps)).sqrt()) as f32;
    for (v, w) in x.iter_mut().zip(weight) {
        *v = *v * scale * w;
    }
}

/// Rotate-half RoPE on one head: pairs `(i, i + d/2)` rotate by `pos · θ^(−2i/d)`.
pub(crate) fn rope(head: &mut [f32], pos: usize, inv_freq: &[f64]) {
    let half = head.len() / 2;
    for (i, &f) in inv_freq.iter().enumerate() {
        let (sin, cos) = (pos as f64 * f).sin_cos();
        let (sin, cos) = (sin as f32, cos as f32);
        let (a, b) = (head[i], head[i + half]);
        head[i] = a * cos - b * sin;
        head[i + half] = b * cos + a * sin;
    }
}

/// `x ← x / √(Σx² + 1e-6)`, with the sum in `f64` (DeltaNet's query/key normalisation).
pub(crate) fn l2_norm(x: &mut [f32]) {
    let sum = x.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>();
    let scale = (1.0 / (sum + 1e-6).sqrt()) as f32;
    x.iter_mut().for_each(|v| *v *= scale);
}

pub(crate) fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

pub(crate) fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// Softmax attention: Qwen3, Llama, and Qwen3.5's gated attention.
pub(crate) struct Attention {
    /// Per-head query and key norms (Qwen3, Qwen3.5).
    pub(crate) qk_norm: Option<(Vec<f32>, Vec<f32>)>,
    /// `[heads · head_dim, d]`; in Qwen3.5 `[heads · 2 · head_dim, d]`: each head's query,
    /// then its output gate.
    pub(crate) q: Matrix,
    pub(crate) k: Matrix,
    pub(crate) v: Matrix,
    pub(crate) o: Matrix,
}

/// Qwen3.5's Gated DeltaNet.
pub(crate) struct DeltaNet {
    /// `[conv channels, d]`: queries, keys, values.
    qkv: Matrix,
    /// `[value heads · value_dim, d]`: the output gate.
    z: Matrix,
    /// `[value heads, d]`: the update strength β (through a sigmoid).
    b: Matrix,
    /// `[value heads, d]`: the decay (through softplus).
    a: Matrix,
    /// `[d, value heads · value_dim]`.
    out: Matrix,
    /// `[channels][kernel]` taps of the causal convolution.
    conv: Vec<f32>,
    /// `−exp(A_log)` per value head.
    neg_a: Vec<f64>,
    dt_bias: Vec<f32>,
    /// Weight of the gated RMSNorm (used as stored, not as an offset from 1).
    norm: Vec<f32>,
}

/// The token mixer of a layer.
pub(crate) enum Mixer {
    Attention(Attention),
    DeltaNet(DeltaNet),
}

pub(crate) struct Layer {
    pub(crate) input_norm: Vec<f32>,
    pub(crate) post_norm: Vec<f32>,
    pub(crate) mixer: Mixer,
    pub(crate) gate: Matrix,
    pub(crate) up: Matrix,
    pub(crate) down: Matrix,
    /// LoRA corrections, indexed by [`LoraTarget`].
    pub(crate) lora: [Option<LoraDelta>; 7],
}

/// The weights of one softmax-attention layer (Qwen3, Llama), read-only, for other engines
/// such as a GPU decoder ([`Qwen3::attention_layer`]).
#[derive(Debug, Clone, Copy)]
pub struct AttentionLayer<'a> {
    /// RMSNorm weight before the attention.
    pub input_norm: &'a [f32],
    /// RMSNorm weight before the feed-forward block.
    pub post_norm: &'a [f32],
    /// Per-head query and key RMSNorm weights (Qwen3), `head_dim` each.
    pub qk_norm: Option<(&'a [f32], &'a [f32])>,
    /// `[heads · head_dim, d]`.
    pub q: &'a Matrix,
    /// `[kv_heads · head_dim, d]`.
    pub k: &'a Matrix,
    /// `[kv_heads · head_dim, d]`.
    pub v: &'a Matrix,
    /// `[d, heads · head_dim]`.
    pub o: &'a Matrix,
    /// `[intermediate, d]`.
    pub gate: &'a Matrix,
    /// `[intermediate, d]`.
    pub up: &'a Matrix,
    /// `[d, intermediate]`.
    pub down: &'a Matrix,
}

/// The matrices of a layer that LoRA can adapt.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum LoraTarget {
    /// Query projection.
    Q,
    /// Key projection.
    K,
    /// Value projection.
    V,
    /// Attention output projection.
    O,
    /// Feed-forward gate.
    Gate,
    /// Feed-forward input projection.
    Up,
    /// Feed-forward output projection.
    Down,
}

impl LoraTarget {
    /// Every target; `ALL[t as usize] == t`.
    pub const ALL: [Self; 7] = [Self::Q, Self::K, Self::V, Self::O, Self::Gate, Self::Up, Self::Down];

    /// Short name, as on the command line and in adapter files.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Q => "q",
            Self::K => "k",
            Self::V => "v",
            Self::O => "o",
            Self::Gate => "gate",
            Self::Up => "up",
            Self::Down => "down",
        }
    }

    /// The target called `name`.
    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|t| t.name() == name)
    }

    /// `[out, in]` of this matrix in a model with configuration `c`.
    pub fn shape(self, c: &Qwen3Config) -> (usize, usize) {
        let (d, ff) = (c.hidden_size, c.intermediate_size);
        let (q, kv) = (c.num_heads * c.head_dim, c.num_kv_heads * c.head_dim);
        match self {
            Self::Q => (q, d),
            Self::K | Self::V => (kv, d),
            Self::O => (d, q),
            Self::Gate | Self::Up => (ff, d),
            Self::Down => (d, ff),
        }
    }
}

/// A low-rank correction `scale · B · A` of a matrix, ready for inference.
#[derive(Debug, Clone)]
pub(crate) struct LoraDelta {
    rank: usize,
    /// `Aᵀ`, `in × rank`.
    at: Vec<f32>,
    /// `scale · Bᵀ`, `rank × out`.
    bt: Vec<f32>,
}

impl LoraDelta {
    /// From `A` (`rank × in`) and `B` (`out × rank`).
    pub(crate) fn new(a: &[f32], b: &[f32], rank: usize, scale: f32) -> Self {
        let transpose = |m: &[f32], rows: usize, factor: f32| {
            let cols = m.len() / rows;
            (0..cols).flat_map(|c| (0..rows).map(move |r| m[r * cols + c] * factor)).collect()
        };
        Self { rank, at: transpose(a, rank, 1.0), bt: transpose(b, b.len() / rank, scale) }
    }

    /// `out += scale · B · A · x` for every token of `xs`.
    fn add(&self, xs: &[f32], out: &mut [f32]) {
        let (cols, rows) = (self.at.len() / self.rank, self.bt.len() / self.rank);
        let t = xs.len() / cols;
        let mut low = vec![0.0; t * self.rank];
        gemm_acc(xs, &self.at, &mut low, t, cols, self.rank).expect("shapes checked by set_adapter");
        gemm_acc(&low, &self.bt, out, t, self.rank, rows).expect("shapes checked by set_adapter");
    }
}

impl Layer {
    fn add_lora(&self, target: LoraTarget, xs: &[f32], out: &mut [f32]) {
        if let Some(delta) = &self.lora[target as usize] {
            delta.add(xs, out);
        }
    }
}

/// The state of a DeltaNet layer after some tokens.
#[derive(Debug, Clone, Default)]
struct DeltaState {
    /// The last `kernel − 1` convolution inputs, oldest first (`× channels`).
    conv: Vec<f32>,
    /// Per value head, `key_dim × value_dim`.
    recurrent: Vec<f32>,
}

/// States kept for [`KvCache::truncate`] in a model with DeltaNet layers.
const SAVED_STATES: usize = 2;

/// What the model remembers of the processed tokens: per attention layer their keys and
/// values (`positions × kv_heads·head_dim`), per DeltaNet layer a fixed-size state.
#[derive(Debug, Clone, Default)]
pub struct KvCache {
    keys: Vec<Vec<f32>>,
    values: Vec<Vec<f32>>,
    /// With [`KvPrecision::Bf16`] the keys and values live here (`keys`/`values` stay empty).
    keys16: Vec<Vec<u16>>,
    values16: Vec<Vec<u16>>,
    precision: KvPrecision,
    len: usize,
    /// Values per position in each of `keys` and `values`.
    width: usize,
    /// Per layer (empty for attention layers).
    delta: Vec<DeltaState>,
    /// DeltaNet states after the last multi-token calls (prompts), oldest first.
    saved: Vec<(usize, Vec<DeltaState>)>,
    /// Attention scratch, reused between calls: per query head its scores and outputs.
    work: Vec<f32>,
    /// The other buffers of the forward pass, reused between calls.
    scratch: Scratch,
}

/// How a [`KvCache`] stores keys and values.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum KvPrecision {
    /// `f32`, as computed (the default; the reference bits).
    #[default]
    F32,
    /// `bf16`, rounded once when stored: half the memory, slightly different results.
    Bf16,
}

impl KvCache {
    /// How keys and values are stored.
    pub fn precision(&self) -> KvPrecision {
        self.precision
    }

    /// Reserves room for `positions` positions in all, so the cache does not reallocate
    /// (and copy itself) while it grows up to that.
    pub fn reserve(&mut self, positions: usize) {
        let want = positions.saturating_sub(self.len).saturating_mul(self.width);
        self.keys.iter_mut().chain(self.values.iter_mut()).for_each(|v| v.reserve(want));
        self.keys16.iter_mut().chain(self.values16.iter_mut()).for_each(|v| v.reserve(want));
    }

    /// Bytes the stored keys and values take now.
    pub fn bytes(&self) -> usize {
        let f: usize = self.keys.iter().chain(&self.values).map(Vec::len).sum();
        let h: usize = self.keys16.iter().chain(&self.values16).map(Vec::len).sum();
        4 * f + 2 * h
    }

    /// Number of tokens processed so far.
    pub fn len(&self) -> usize {
        self.len
    }

    /// Whether no token has been processed.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Keeps at most the first `len` positions and returns how many it kept; the next
    /// tokens are processed as if the later ones had never been.
    ///
    /// Attention caches keep exactly `len` (or all, if there are fewer). A DeltaNet state
    /// cannot be undone token by token: a model with DeltaNet layers goes back to the
    /// latest state saved at or before `len` (one is saved after each call with several
    /// tokens, the last few are kept), or to the start. The caller then processes again
    /// the tokens from the returned length on.
    pub fn truncate(&mut self, len: usize) -> usize {
        if len >= self.len {
            return self.len;
        }
        let keep = if self.delta.is_empty() {
            len
        } else {
            self.saved.retain(|(at, _)| *at <= len);
            match self.saved.last() {
                Some((at, states)) => {
                    self.delta.clone_from(states);
                    *at
                }
                None => {
                    self.delta.iter_mut().for_each(DeltaState::reset);
                    0
                }
            }
        };
        let n = keep * self.width;
        self.keys.iter_mut().chain(self.values.iter_mut()).for_each(|v| v.truncate(n));
        self.keys16.iter_mut().chain(self.values16.iter_mut()).for_each(|v| v.truncate(n));
        self.len = keep;
        keep
    }

    /// Forgets everything (a new conversation).
    pub fn clear(&mut self) {
        self.keys.iter_mut().chain(self.values.iter_mut()).for_each(Vec::clear);
        self.keys16.iter_mut().chain(self.values16.iter_mut()).for_each(Vec::clear);
        self.delta.iter_mut().for_each(DeltaState::reset);
        self.saved.clear();
        self.len = 0;
    }
}

impl DeltaState {
    fn reset(&mut self) {
        self.conv.fill(0.0);
        self.recurrent.fill(0.0);
    }
}

/// A loaded Qwen3, Llama or Qwen3.5 model.
pub struct Qwen3 {
    pub(crate) config: Qwen3Config,
    pub(crate) embed: Matrix,
    pub(crate) layers: Vec<Layer>,
    pub(crate) norm: Vec<f32>,
    /// `None` when tied to `embed`.
    pub(crate) lm_head: Option<Matrix>,
    pub(crate) inv_freq: Vec<f64>,
    /// The output vocabulary, if limited: sorted token ids and their rows of the output table.
    pub(crate) output: Option<(Vec<u32>, Matrix)>,
    /// How new caches store keys and values.
    pub(crate) kv_precision: KvPrecision,
}

impl std::fmt::Debug for Qwen3 {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Qwen3").field("config", &self.config).finish_non_exhaustive()
    }
}

/// Reads the `rows × cols` matrix `name` of an `.rglm` file, in its stored type (as
/// [`Qwen3::load`] does for every matrix; another engine can load one at a time with it).
///
/// # Errors
/// [`Error::Config`] if the tensor is missing; [`Error::Format`] if it has another shape or
/// is corrupt; [`Error::Io`] if reading fails.
pub fn read_matrix(file: &Rglm, name: &str, rows: usize, cols: usize) -> Result<Matrix> {
    let t = file.get(name).ok_or_else(|| Error::Config(format!("missing tensor {name}")))?;
    if t.shape != [rows, cols] {
        return Err(Error::Format(format!("tensor {name} has shape {:?}, expected [{rows}, {cols}]", t.shape)));
    }
    let bad = |e: rust_math::MathError| Error::Format(format!("tensor {name}: {e}"));
    if let Some((map, offset, len)) = file.mapped(name)? {
        // the shape and dtype fix `len` (checked when the file was opened)
        fn view<T: crate::mmap::Plain>(map: &std::sync::Arc<crate::mmap::Mapping>, o: usize, n: usize, name: &str) -> Result<Store<T>> {
            crate::mmap::store(map, o, n).ok_or_else(|| Error::Format(format!("tensor {name} is not aligned for a memory map")))
        }
        let n = rows * cols;
        return Ok(match t.dtype {
            StoredDType::BF16 => Matrix::Bf16 { data: view(map, offset, len / 2, name)?, rows, cols },
            StoredDType::F32 => Matrix::F32 { data: view(map, offset, len / 4, name)?, rows, cols },
            StoredDType::Q8 => Matrix::Q8(Q8Matrix::from_parts(view(map, offset, n, name)?, view(map, offset + n, n / BLOCK, name)?, rows, cols).map_err(bad)?),
            StoredDType::Q4 => Matrix::Q4(Q4Matrix::from_parts(view(map, offset, n / 2, name)?, view(map, offset + n / 2, n / BLOCK, name)?, rows, cols).map_err(bad)?),
        });
    }
    let bytes = file.read_bytes(name)?;
    Ok(match t.dtype {
        StoredDType::BF16 => Matrix::Bf16 { data: bytes.chunks_exact(2).map(|b| u16::from_le_bytes([b[0], b[1]])).collect::<Vec<_>>().into(), rows, cols },
        StoredDType::F32 => Matrix::F32 { data: bytes.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect::<Vec<_>>().into(), rows, cols },
        StoredDType::Q8 => {
            let (q, s) = bytes.split_at(rows * cols);
            let quants = q.iter().map(|&b| b as i8).collect::<Vec<i8>>();
            let scales = s.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect::<Vec<f32>>();
            Matrix::Q8(Q8Matrix::from_parts(quants, scales, rows, cols).map_err(bad)?)
        }
        StoredDType::Q4 => {
            let (p, s) = bytes.split_at(rows * cols / 2);
            let scales = s.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect::<Vec<f32>>();
            Matrix::Q4(Q4Matrix::from_parts(p.to_vec(), scales, rows, cols).map_err(bad)?)
        }
    })
}

/// Reads the vector `name` of `len` values of an `.rglm` file as `f32`.
///
/// # Errors
/// As [`read_matrix`].
pub fn read_vector(file: &Rglm, name: &str, len: usize) -> Result<Vec<f32>> {
    let t = file.get(name).ok_or_else(|| Error::Config(format!("missing tensor {name}")))?;
    if t.shape != [len] {
        return Err(Error::Format(format!("tensor {name} has shape {:?}, expected [{len}]", t.shape)));
    }
    file.read_f32(name)
}

impl Qwen3 {
    /// Loads a model from an `.rglm` file holding its `config.json` and weights. With
    /// tied embeddings, `lm_head.weight` is not read even if the file has it.
    ///
    /// # Errors
    /// * [`Error::Config`] if the file has no `config.json`, the configuration is not
    ///   supported, or a tensor is missing.
    /// * [`Error::Format`] if a tensor has the wrong shape or is corrupt.
    /// * [`Error::Io`] if reading fails.
    pub fn load(file: &Rglm) -> Result<Self> {
        let config = Qwen3Config::from_rglm(file)?;
        let c = &config;
        if c.architecture.graph_only() {
            return Err(Error::Config(format!("{:?} models run on the graph engine only (--engine graph)", c.architecture)));
        }
        let matrix = |name: &str, rows: usize, cols: usize| read_matrix(file, name, rows, cols);
        let vector = |name: &str, len: usize| read_vector(file, name, len);
        // Qwen3.5 stores RMSNorm weights as offsets from 1.
        let qwen35 = c.architecture == Architecture::Qwen35;
        let norm = |name: &str, len: usize| -> Result<Vec<f32>> {
            let mut w = vector(name, len)?;
            if qwen35 {
                w.iter_mut().for_each(|v| *v += 1.0);
            }
            Ok(w)
        };
        let (d, hd) = (c.hidden_size, c.head_dim);
        let prefix = c.tensor_prefix();
        let layers = (0..c.num_layers)
            .map(|i| {
                let p = |s: &str| format!("{prefix}layers.{i}.{s}");
                let mixer = match (c.layer_kinds[i], c.delta_net) {
                    (LayerKind::DeltaNet, Some(dn)) => {
                        let ch = dn.conv_channels();
                        let vd = dn.value_heads * dn.value_dim;
                        let conv = file.get(&p("linear_attn.conv1d.weight")).ok_or_else(|| Error::Config(format!("missing tensor {}", p("linear_attn.conv1d.weight"))))?;
                        if conv.shape != [ch, 1, dn.conv_kernel] {
                            return Err(Error::Format(format!("tensor {} has shape {:?}, expected [{ch}, 1, {}]", p("linear_attn.conv1d.weight"), conv.shape, dn.conv_kernel)));
                        }
                        Mixer::DeltaNet(DeltaNet {
                            qkv: matrix(&p("linear_attn.in_proj_qkv.weight"), ch, d)?,
                            z: matrix(&p("linear_attn.in_proj_z.weight"), vd, d)?,
                            b: matrix(&p("linear_attn.in_proj_b.weight"), dn.value_heads, d)?,
                            a: matrix(&p("linear_attn.in_proj_a.weight"), dn.value_heads, d)?,
                            out: matrix(&p("linear_attn.out_proj.weight"), d, vd)?,
                            conv: file.read_f32(&p("linear_attn.conv1d.weight"))?,
                            neg_a: vector(&p("linear_attn.A_log"), dn.value_heads)?.iter().map(|&v| -f64::from(v).exp()).collect(),
                            dt_bias: vector(&p("linear_attn.dt_bias"), dn.value_heads)?,
                            norm: vector(&p("linear_attn.norm.weight"), dn.value_dim)?,
                        })
                    }
                    _ => Mixer::Attention(Attention {
                        qk_norm: match c.architecture {
                            Architecture::Qwen3 | Architecture::Qwen35 => Some((norm(&p("self_attn.q_norm.weight"), hd)?, norm(&p("self_attn.k_norm.weight"), hd)?)),
                            Architecture::Llama | Architecture::Mistral | Architecture::Gemma3 | Architecture::Phi3 | Architecture::Qwen3Moe | Architecture::Mixtral => None,
                        },
                        q: matrix(&p("self_attn.q_proj.weight"), c.num_heads * hd * if qwen35 { 2 } else { 1 }, d)?,
                        k: matrix(&p("self_attn.k_proj.weight"), c.num_kv_heads * hd, d)?,
                        v: matrix(&p("self_attn.v_proj.weight"), c.num_kv_heads * hd, d)?,
                        o: matrix(&p("self_attn.o_proj.weight"), d, c.num_heads * hd)?,
                    }),
                };
                Ok(Layer {
                    lora: Default::default(),
                    input_norm: norm(&p("input_layernorm.weight"), d)?,
                    post_norm: norm(&p("post_attention_layernorm.weight"), d)?,
                    mixer,
                    gate: matrix(&p("mlp.gate_proj.weight"), c.intermediate_size, d)?,
                    up: matrix(&p("mlp.up_proj.weight"), c.intermediate_size, d)?,
                    down: matrix(&p("mlp.down_proj.weight"), d, c.intermediate_size)?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let embed = matrix(&format!("{prefix}embed_tokens.weight"), c.vocab_size, d)?;
        let lm_head = if c.tie_word_embeddings { None } else { Some(matrix("lm_head.weight", c.vocab_size, d)?) };
        let inv_freq = c.inv_freq();
        Ok(Self { norm: norm(&format!("{prefix}norm.weight"), d)?, config, embed, layers, lm_head, inv_freq, output: None, kv_precision: KvPrecision::F32 })
    }

    /// Applies a LoRA adapter from now on, replacing any earlier one.
    ///
    /// # Errors
    /// [`Error::Config`] if the adapter was made for a model of another shape, or the model
    /// is a Qwen3.5 hybrid.
    pub fn set_adapter(&mut self, adapter: &crate::finetune::Adapter) -> Result<()> {
        if !matches!(self.config.architecture, Architecture::Qwen3 | Architecture::Llama) {
            return Err(Error::Config("LoRA adapters are supported for Qwen3 and Llama only".into()));
        }
        adapter.check(&self.config)?;
        for layer in &mut self.layers {
            layer.lora = Default::default();
        }
        for (layer, target, a, b) in adapter.pairs() {
            self.layers[layer].lora[target as usize] = Some(LoraDelta::new(a, b, adapter.spec.rank, adapter.spec.scale()));
        }
        Ok(())
    }

    /// Limits the output to the tokens `ids` (or removes the limit with `None`): only their
    /// rows of the output table are multiplied, and the other logits are `−∞`, so they are
    /// never sampled. The input embeddings are unchanged. The kept logits are those of the
    /// whole table, bit for bit. A smaller table means fewer bytes read per token.
    ///
    /// # Errors
    /// [`Error::Config`] if `ids` is empty or an id is outside the vocabulary.
    pub fn set_output_vocab(&mut self, ids: Option<&[u32]>) -> Result<()> {
        let Some(ids) = ids else {
            self.output = None;
            return Ok(());
        };
        let mut sorted = ids.to_vec();
        sorted.sort_unstable();
        sorted.dedup();
        if sorted.is_empty() {
            return Err(Error::Config("the output vocabulary is empty".into()));
        }
        if let Some(&bad) = sorted.last().filter(|&&id| id as usize >= self.config.vocab_size) {
            return Err(Error::Config(format!("token id {bad} is outside the vocabulary ({})", self.config.vocab_size)));
        }
        let rows: Vec<usize> = sorted.iter().map(|&id| id as usize).collect();
        let head = self.lm_head.as_ref().unwrap_or(&self.embed).select_rows(&rows)?;
        self.output = Some((sorted, head));
        Ok(())
    }

    /// The limited output vocabulary (sorted ids), if any.
    pub fn output_vocab(&self) -> Option<&[u32]> {
        self.output.as_ref().map(|(ids, _)| ids.as_slice())
    }

    /// The configuration.
    pub fn config(&self) -> &Qwen3Config {
        &self.config
    }

    /// The weights of layer `i` if it is a softmax-attention layer of a Qwen3 or Llama model
    /// (`None` for Qwen3.5, whose attention is gated, for DeltaNet layers and past the last
    /// layer). LoRA corrections are not included: see [`Qwen3::has_adapter`].
    pub fn attention_layer(&self, i: usize) -> Option<AttentionLayer<'_>> {
        if self.config.architecture == Architecture::Qwen35 {
            return None;
        }
        let layer = self.layers.get(i)?;
        let Mixer::Attention(a) = &layer.mixer else { return None };
        Some(AttentionLayer {
            input_norm: &layer.input_norm,
            post_norm: &layer.post_norm,
            qk_norm: a.qk_norm.as_ref().map(|(q, k)| (q.as_slice(), k.as_slice())),
            q: &a.q,
            k: &a.k,
            v: &a.v,
            o: &a.o,
            gate: &layer.gate,
            up: &layer.up,
            down: &layer.down,
        })
    }

    /// The input embedding table `[vocab, d]`.
    pub fn embedding(&self) -> &Matrix {
        &self.embed
    }

    /// The final RMSNorm weight.
    pub fn final_norm(&self) -> &[f32] {
        &self.norm
    }

    /// The output table the forward pass multiplies and, when the output vocabulary is
    /// limited ([`Qwen3::set_output_vocab`]), the token ids of its rows (the other logits are
    /// `−∞`). Without a limit it is `lm_head`, or the embedding table when tied.
    pub fn output_head(&self) -> (&Matrix, Option<&[u32]>) {
        match &self.output {
            Some((ids, head)) => (head, Some(ids)),
            None => (self.lm_head.as_ref().unwrap_or(&self.embed), None),
        }
    }

    /// RoPE inverse frequencies (`rotary_dim / 2`, with any scaling applied): position `p`
    /// rotates pair `i` by `p · inv_freq[i]`, computed in `f64`.
    pub fn inv_freq(&self) -> &[f64] {
        &self.inv_freq
    }

    /// Whether a LoRA adapter is applied ([`Qwen3::set_adapter`]).
    pub fn has_adapter(&self) -> bool {
        self.layers.iter().any(|l| l.lora.iter().any(Option::is_some))
    }

    /// An empty cache for this model.
    pub fn new_cache(&self) -> KvCache {
        let c = &self.config;
        let n = c.num_layers;
        let delta = match c.delta_net {
            Some(dn) => c
                .layer_kinds
                .iter()
                .map(|k| match k {
                    LayerKind::DeltaNet => DeltaState { conv: vec![0.0; (dn.conv_kernel - 1) * dn.conv_channels()], recurrent: vec![0.0; dn.state_len()] },
                    LayerKind::Attention => DeltaState::default(),
                })
                .collect(),
            None => Vec::new(),
        };
        let (f, h) = match self.kv_precision {
            KvPrecision::F32 => (n, 0),
            KvPrecision::Bf16 => (0, n),
        };
        KvCache {
            keys: vec![Vec::new(); f],
            values: vec![Vec::new(); f],
            keys16: vec![Vec::new(); h],
            values16: vec![Vec::new(); h],
            precision: self.kv_precision,
            len: 0,
            width: c.num_kv_heads * c.head_dim,
            delta,
            saved: Vec::new(),
            work: Vec::new(),
            scratch: Scratch::default(),
        }
    }

    /// How the caches made from now on ([`Qwen3::new_cache`]) store keys and values.
    pub fn set_kv_precision(&mut self, precision: KvPrecision) {
        self.kv_precision = precision;
    }

    /// How [`Qwen3::new_cache`] stores keys and values.
    pub fn kv_precision(&self) -> KvPrecision {
        self.kv_precision
    }

    /// Runs `tokens` (at positions `cache.len()..`) through the model, appends their keys
    /// and values to `cache`, and returns the logits of the last token
    /// (`config.vocab_size` values).
    ///
    /// # Errors
    /// [`Error::Config`] if `tokens` is empty, a token id is outside the embedding table,
    /// the context would exceed `max_position_embeddings`, or `cache` belongs to a model
    /// with another number of layers. Nothing is changed on error.
    pub fn forward(&self, tokens: &[u32], cache: &mut KvCache) -> Result<Vec<f32>> {
        self.run(tokens, cache, false, None)
    }

    /// Like [`Qwen3::forward`], but returns the logits of **every** token
    /// (`tokens.len() × vocab_size`, row by row), e.g. to measure perplexity.
    ///
    /// # Errors
    /// As [`Qwen3::forward`].
    pub fn forward_all(&self, tokens: &[u32], cache: &mut KvCache) -> Result<Vec<f32>> {
        self.run(tokens, cache, true, None)
    }

    /// Like [`Qwen3::forward_all`], and adds the inputs of every layer matrix to `stats`
    /// (for calibrated quantisation). The logits are the same.
    ///
    /// # Errors
    /// As [`Qwen3::forward`]; [`Error::Config`] if `stats` was made for another model.
    pub fn forward_stats(&self, tokens: &[u32], cache: &mut KvCache, stats: &mut ActivationStats) -> Result<Vec<f32>> {
        stats.check(&self.config)?;
        self.run(tokens, cache, true, Some(stats))
    }

    fn run(&self, tokens: &[u32], cache: &mut KvCache, all: bool, mut stats: Option<&mut ActivationStats>) -> Result<Vec<f32>> {
        let c = &self.config;
        if tokens.is_empty() {
            return Err(Error::Config("no tokens to process".into()));
        }
        if let Some(&bad) = tokens.iter().find(|&&t| t as usize >= c.vocab_size) {
            return Err(Error::Config(format!("token id {bad} is outside the embedding table ({})", c.vocab_size)));
        }
        if cache.len + tokens.len() > c.max_position_embeddings {
            return Err(Error::Config(format!("the context would exceed {} positions", c.max_position_embeddings)));
        }
        if cache.keys.len().max(cache.keys16.len()) != c.num_layers {
            return Err(Error::Config("the cache belongs to another model".into()));
        }
        if cache.delta.len() != if c.delta_net.is_some() { c.num_layers } else { 0 } {
            return Err(Error::Config("the cache belongs to another model".into()));
        }
        let (t, d) = (tokens.len(), c.hidden_size);
        let start = cache.len;
        // One token: the cache's buffers, taken out for the call (the attention also needs the
        // cache) and put back. Several: fresh buffers, freed afterwards, so a long prompt does
        // not leave its large buffers in the cache.
        let mut sc = if t == 1 { std::mem::take(&mut cache.scratch) } else { Scratch::default() };
        let Scratch { x, h, proj, qkv, q, gates, attn, ffn, input } = &mut sc;
        let x = sized(x, t * d);
        for (row, &tok) in x.chunks_exact_mut(d).zip(tokens) {
            self.embed.row_into(tok as usize, row);
        }
        let h = sized(h, t * d);
        let proj = sized(proj, t * d);
        let inter = t * c.intermediate_size;
        let ffn = sized(ffn, 2 * inter);
        for (li, layer) in self.layers.iter().enumerate() {
            h.copy_from_slice(x);
            h.chunks_exact_mut(d).for_each(|r| rms_norm(r, &layer.input_norm, c.rms_norm_eps));
            match &layer.mixer {
                Mixer::Attention(a) => {
                    let bufs = AttentionBuffers { qkv, q, gates, attn, input };
                    self.attention(li, layer, a, h, start, cache, proj, bufs, stats.as_deref_mut());
                }
                Mixer::DeltaNet(n) => self.delta_net(li, n, h, &mut cache.delta[li], proj, stats.as_deref_mut()),
            }
            x.iter_mut().zip(proj.iter()).for_each(|(a, b)| *a += b);
            h.copy_from_slice(x);
            h.chunks_exact_mut(d).for_each(|r| rms_norm(r, &layer.post_norm, c.rms_norm_eps));
            if let Some(s) = stats.as_deref_mut() {
                s.add(li, MatrixInput::FeedForward, h);
            }
            project(&[&layer.gate, &layer.up], h, ffn, input);
            let (gate, up) = ffn.split_at_mut(inter);
            layer.add_lora(LoraTarget::Gate, h, gate);
            layer.add_lora(LoraTarget::Up, h, up);
            for (g, u) in gate.iter_mut().zip(up.iter()) {
                *g = silu(*g) * u;
            }
            if let Some(s) = stats.as_deref_mut() {
                s.add(li, MatrixInput::Down, gate);
            }
            project(&[&layer.down], gate, proj, input);
            layer.add_lora(LoraTarget::Down, gate, proj);
            x.iter_mut().zip(proj.iter()).for_each(|(a, b)| *a += b);
        }
        cache.len += t;
        if t > 1 && !cache.delta.is_empty() {
            if cache.saved.len() == SAVED_STATES {
                cache.saved.remove(0);
            }
            cache.saved.push((cache.len, cache.delta.clone()));
        }
        if let Some(s) = stats {
            s.tokens += t;
        }
        let rows = if all { &mut x[..] } else { &mut x[(t - 1) * d..] };
        rows.chunks_exact_mut(d).for_each(|r| rms_norm(r, &self.norm, c.rms_norm_eps));
        let n = rows.len() / d;
        let logits = match &self.output {
            None => {
                let mut logits = vec![0.0f32; n * c.vocab_size];
                project(&[self.lm_head.as_ref().unwrap_or(&self.embed)], rows, &mut logits, input);
                logits
            }
            Some((ids, head)) => {
                let mut kept = vec![0.0f32; n * ids.len()];
                project(&[head], rows, &mut kept, input);
                let mut logits = vec![f32::NEG_INFINITY; n * c.vocab_size];
                for (out, k) in logits.chunks_exact_mut(c.vocab_size).zip(kept.chunks_exact(ids.len())) {
                    for (&id, &v) in ids.iter().zip(k) {
                        out[id as usize] = v;
                    }
                }
                logits
            }
        };
        if t == 1 {
            cache.scratch = sc;
        }
        Ok(logits)
    }

    /// Softmax attention of the `h` rows (positions `start..`), appending their keys and
    /// values to the cache; the projected output goes to `proj`.
    #[allow(clippy::too_many_arguments)]
    fn attention(&self, li: usize, layer: &Layer, a: &Attention, h: &[f32], start: usize, cache: &mut KvCache, proj: &mut [f32], bufs: AttentionBuffers<'_>, mut stats: Option<&mut ActivationStats>) {
        let c = &self.config;
        let (d, hd, nh, nkv) = (c.hidden_size, c.head_dim, c.num_heads, c.num_kv_heads);
        let t = h.len() / d;
        let group = nh / nkv;
        let gated = c.architecture == Architecture::Qwen35;
        if let Some(s) = stats.as_deref_mut() {
            s.add(li, MatrixInput::Attention, h);
        }
        // One pass for the three products (one token: `h` quantised once).
        let (nq, nk) = (t * a.q.rows(), t * a.k.rows());
        let qkv = sized(bufs.qkv, nq + 2 * nk);
        project(&[&a.q, &a.k, &a.v], h, qkv, bufs.input);
        let (q, kv) = qkv.split_at_mut(nq);
        let (k, v) = kv.split_at_mut(nk);
        // Qwen3.5: each head's query is followed by its output gate.
        let mut gates: &[f32] = &[];
        let q = if gated {
            let (qs, gs) = (sized(bufs.q, t * nh * hd), sized(bufs.gates, t * nh * hd));
            for ((pair, qh), gh) in q.chunks_exact(2 * hd).zip(qs.chunks_exact_mut(hd)).zip(gs.chunks_exact_mut(hd)) {
                qh.copy_from_slice(&pair[..hd]);
                gh.copy_from_slice(&pair[hd..]);
            }
            gates = gs;
            qs
        } else {
            layer.add_lora(LoraTarget::Q, h, q);
            q
        };
        layer.add_lora(LoraTarget::K, h, k);
        layer.add_lora(LoraTarget::V, h, v);
        let rot = c.rotary_dim;
        for (j, head) in q.chunks_exact_mut(hd).enumerate() {
            if let Some((q_norm, _)) = &a.qk_norm {
                rms_norm(head, q_norm, c.rms_norm_eps);
            }
            rope(&mut head[..rot], start + j / nh, &self.inv_freq);
        }
        for (j, head) in k.chunks_exact_mut(hd).enumerate() {
            if let Some((_, k_norm)) = &a.qk_norm {
                rms_norm(head, k_norm, c.rms_norm_eps);
            }
            rope(&mut head[..rot], start + j / nkv, &self.inv_freq);
        }
        let kv_width = nkv * hd;
        let scale = 1.0 / (hd as f32).sqrt();
        let shape = HeadShape { t, start, nh, group, hd, kv_width, scale, window: usize::MAX };
        let attn = sized(bufs.attn, t * nh * hd);
        if cache.precision == KvPrecision::Bf16 {
            cache.keys16[li].extend(k.iter().map(|&x| rust_math::bf16::from_f32(x)));
            cache.values16[li].extend(v.iter().map(|&x| rust_math::bf16::from_f32(x)));
            attend_into(q, &cache.keys16[li], &cache.values16[li], &mut cache.work, shape, attn);
        } else {
            cache.keys[li].extend_from_slice(k);
            cache.values[li].extend_from_slice(v);
            attend_into(q, &cache.keys[li], &cache.values[li], &mut cache.work, shape, attn);
        }
        if gated {
            attn.iter_mut().zip(gates).for_each(|(o, &g)| *o *= sigmoid(g));
        }
        if let Some(s) = stats {
            s.add(li, MatrixInput::Output, attn);
        }
        project(&[&a.o], attn, proj, bufs.input);
        layer.add_lora(LoraTarget::O, attn, proj);
    }

    /// Gated DeltaNet over the `h` rows, token by token from `state`; the projected output
    /// goes to `proj`.
    fn delta_net(&self, li: usize, n: &DeltaNet, h: &[f32], state: &mut DeltaState, proj: &mut [f32], mut stats: Option<&mut ActivationStats>) {
        let c = &self.config;
        if let Some(s) = stats.as_deref_mut() {
            s.add(li, MatrixInput::Attention, h);
        }
        let dn = c.delta_net.expect("DeltaNet layers exist only with their sizes");
        let t = h.len() / c.hidden_size;
        let (ch, kern) = (dn.conv_channels(), dn.conv_kernel);
        let (nv, dv) = (dn.value_heads, dn.value_dim);
        let mut x = vec![0.0f32; t * ch];
        n.qkv.matmul(h, &mut x);
        let mut qkv = causal_conv_silu(&x, &n.conv, &mut state.conv, ch, kern);
        let mut z = vec![0.0f32; t * nv * dv];
        n.z.matmul(h, &mut z);
        let mut b = vec![0.0f32; t * nv];
        n.b.matmul(h, &mut b);
        let mut a = vec![0.0f32; t * nv];
        n.a.matmul(h, &mut a);
        let mut out = delta_rule(&mut qkv, &b, &a, &n.neg_a, &n.dt_bias, &mut state.recurrent, dn);
        for (o, zh) in out.chunks_exact_mut(dv).zip(z.chunks_exact(dv)) {
            rms_norm(o, &n.norm, c.rms_norm_eps);
            o.iter_mut().zip(zh).for_each(|(v, &g)| *v *= silu(g));
        }
        if let Some(s) = stats {
            s.add(li, MatrixInput::Output, &out);
        }
        n.out.matmul(&out, proj);
    }
}
