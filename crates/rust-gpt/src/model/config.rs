use crate::dataset::json::{self, Json, MAX_EXACT};
use crate::{Error, Result};

/// Where LayerNorm sits in a transformer block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NormPosition {
    /// GPT-2: `x + Attn(LN(x))`, `x + MLP(LN(x))`, plus a final LayerNorm. Trains more stably.
    Pre,
    /// Original transformer: `LN(x + Attn(x))`, `LN(x + MLP(x))`.
    Post,
}

/// The layer types of a model.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Architecture {
    /// GPT-2: learned position embeddings, LayerNorm, biases, a GELU MLP of width `4·D`.
    Gpt2,
    /// Llama: rotary position embeddings ([`ROPE_THETA`]) on queries and keys, RMSNorm,
    /// no biases, a SwiGLU MLP (`proj(silu(gate(x)) ⊙ up(x))`) of width
    /// [`GptConfig::ffn_hidden`]. Always pre-norm. Weights start from `N(0, 0.02²)` with
    /// scaled residual projections (GPT-2 models keep Xavier): with Xavier, a 12-layer model
    /// stayed at the unigram loss (the block outputs drown the token embeddings).
    Llama,
}

impl Architecture {
    /// The name used in `config.json` and on the command line.
    pub fn name(self) -> &'static str {
        match self {
            Self::Gpt2 => "gpt2",
            Self::Llama => "llama",
        }
    }

    /// Parses [`Architecture::name`].
    pub fn from_name(name: &str) -> Option<Self> {
        [Self::Gpt2, Self::Llama].into_iter().find(|a| a.name() == name)
    }
}

/// The RoPE base of [`Architecture::Llama`] models (as in Llama 2).
pub const ROPE_THETA: f64 = 10_000.0;

/// Standard deviation of the initial weights of [`Architecture::Llama`] models (GPT-2's
/// and Llama's `N(0, 0.02)`); the projections back into the residual stream use
/// [`GptConfig::residual_init_std`].
pub const INIT_STD: f64 = 0.02;

/// Hyper-parameters of a [`Gpt`](super::Gpt).
#[derive(Debug, Clone, PartialEq)]
pub struct GptConfig {
    /// Number of distinct tokens.
    pub vocab_size: usize,
    /// Maximum context length (positions).
    pub block_size: usize,
    /// Number of transformer blocks.
    pub n_layer: usize,
    /// Attention heads per block; must divide `n_embd`.
    pub n_head: usize,
    /// Embedding (model) width.
    pub n_embd: usize,
    /// Dropout probability in `[0, 1)`.
    pub dropout: f64,
    /// LayerNorm placement ([`Architecture::Llama`] requires [`NormPosition::Pre`]).
    pub norm: NormPosition,
    /// Layer types.
    pub arch: Architecture,
    /// Seed for weight initialisation and dropout masks.
    pub seed: u64,
    /// A mixture of experts in place of every block's MLP ([`Architecture::Llama`] only);
    /// `None` is the dense model.
    pub moe: Option<MoeConfig>,
}

/// A mixture-of-experts MLP (stage A3, SPEC §5e): a router `D → experts` picks `top_k`
/// SwiGLU experts of width `hidden` per token, weighted by their renormalised softmax
/// probabilities.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MoeConfig {
    /// Number of experts (at least 2).
    pub experts: usize,
    /// Experts per token, in `1..=experts`.
    pub top_k: usize,
    /// Hidden width of each expert.
    pub hidden: usize,
    /// Weight of the load-balancing loss `experts · Σₑ fₑ·Pₑ` (Switch Transformer) added to
    /// the training loss; 0 turns it off.
    pub aux_weight: f64,
    /// Rate γ of the auxiliary-loss-free balancing (DeepSeek-V3): every expert has a bias
    /// added to its router probability for the top-k choice only (the weights stay
    /// `p / Σ p`); after each optimiser step it moves by γ towards balance,
    /// `b_e += γ · sign(mean load − load_e)`. 0 turns it off (the biases stay 0).
    pub bias_rate: f64,
    /// Hidden width of a shared expert that every token passes through with weight 1, its
    /// output added after the routed experts' (DeepSeekMoE); 0 means none. Its parameters
    /// follow the routed experts' in `parameters()`.
    pub shared: usize,
}

impl MoeConfig {
    /// `experts` experts, `top_k` per token, of the width that gives a token the MLP compute
    /// of the dense model (`ffn_hidden / top_k`, rounded up to a multiple of 32), with the
    /// usual load-balancing weight 0.01.
    pub fn for_model(config: &GptConfig, experts: usize, top_k: usize) -> Self {
        let hidden = config.ffn_hidden().div_ceil(top_k.max(1)).next_multiple_of(32);
        Self { experts, top_k, hidden, aux_weight: 0.01, bias_rate: 0.0, shared: 0 }
    }
}

impl GptConfig {
    /// A small configuration for experiments: 2 layers, 2 heads, width 32, no dropout.
    pub fn tiny(vocab_size: usize, block_size: usize) -> Self {
        Self {
            vocab_size,
            block_size,
            n_layer: 2,
            n_head: 2,
            n_embd: 32,
            dropout: 0.0,
            norm: NormPosition::Pre,
            arch: Architecture::Gpt2,
            seed: 42,
            moe: None,
        }
    }

    /// Width of one attention head (`n_embd / n_head`).
    pub fn head_dim(&self) -> usize {
        self.n_embd / self.n_head
    }

    /// Width of the MLP's hidden layer: `4·D` for GPT-2; for Llama `8·D/3` rounded up to a
    /// multiple of 32, which gives its three matrices about the parameters of GPT-2's two.
    pub fn ffn_hidden(&self) -> usize {
        match self.arch {
            Architecture::Gpt2 => 4 * self.n_embd,
            Architecture::Llama => (8 * self.n_embd).div_ceil(3).next_multiple_of(32),
        }
    }

    /// Initial standard deviation of the projections that write into the residual stream
    /// (attention output, MLP down projection) of Llama models: [`INIT_STD`]` / √(2·n_layer)`,
    /// so that the stream does not grow with depth at the start (GPT-2's scheme).
    pub fn residual_init_std(&self) -> f64 {
        INIT_STD / ((2 * self.n_layer) as f64).sqrt()
    }

    /// Checks that the configuration describes a buildable model.
    ///
    /// # Errors
    /// [`Error::Config`] if a size is 0, `n_head` does not divide `n_embd`,
    /// `dropout` is outside `[0, 1)`, a Llama model is post-norm or has an odd head
    /// width (RoPE rotates pairs), or a mixture of experts is not Llama, has fewer than two
    /// experts, a `top_k` outside `1..=experts`, a zero width or an invalid loss weight.
    pub fn validate(&self) -> Result<()> {
        let sizes = [
            ("vocab_size", self.vocab_size),
            ("block_size", self.block_size),
            ("n_layer", self.n_layer),
            ("n_head", self.n_head),
            ("n_embd", self.n_embd),
        ];
        if let Some((name, _)) = sizes.iter().find(|(_, v)| *v == 0) {
            return Err(Error::Config(format!("{name} must be > 0")));
        }
        if !self.n_embd.is_multiple_of(self.n_head) {
            return Err(Error::Config(format!(
                "n_head {} must divide n_embd {}",
                self.n_head, self.n_embd
            )));
        }
        if !(0.0..1.0).contains(&self.dropout) {
            return Err(Error::Config(format!("dropout must be in [0, 1), got {}", self.dropout)));
        }
        if self.arch == Architecture::Llama {
            if self.norm != NormPosition::Pre {
                return Err(Error::Config("the llama architecture is pre-norm only".into()));
            }
            if !self.head_dim().is_multiple_of(2) {
                return Err(Error::Config(format!("llama needs an even head width, got {}", self.head_dim())));
            }
        }
        if let Some(m) = self.moe {
            if self.arch != Architecture::Llama {
                return Err(Error::Config("a mixture of experts needs the llama architecture".into()));
            }
            if m.experts < 2 || !(1..=m.experts).contains(&m.top_k) || m.hidden == 0 {
                return Err(Error::Config(format!("a mixture of experts needs ≥ 2 experts, 1 ≤ top_k ≤ experts and a width > 0, got {m:?}")));
            }
            if !(m.aux_weight.is_finite() && m.aux_weight >= 0.0) {
                return Err(Error::Config(format!("the load-balancing weight must be finite and >= 0, got {}", m.aux_weight)));
            }
            if !(m.bias_rate.is_finite() && m.bias_rate >= 0.0) {
                return Err(Error::Config(format!("the expert bias rate must be finite and >= 0, got {}", m.bias_rate)));
            }
        }
        Ok(())
    }
}

impl GptConfig {
    /// Serialises to the `config.json` format.
    ///
    /// # Errors
    /// [`Error::Config`] if `seed` exceeds 2⁵³ (JSON numbers are `f64`).
    pub fn to_json(&self) -> Result<String> {
        if self.seed as f64 > MAX_EXACT {
            return Err(Error::Config(format!("seed {} is too large to store exactly in JSON", self.seed)));
        }
        let n = |v: usize| Json::Number(v as f64);
        let norm = match self.norm {
            NormPosition::Pre => "pre",
            NormPosition::Post => "post",
        };
        let mut fields = vec![
            ("vocab_size".into(), n(self.vocab_size)),
            ("block_size".into(), n(self.block_size)),
            ("n_layer".into(), n(self.n_layer)),
            ("n_head".into(), n(self.n_head)),
            ("n_embd".into(), n(self.n_embd)),
            ("dropout".into(), Json::Number(self.dropout)),
            ("norm".into(), Json::String(norm.into())),
            ("arch".into(), Json::String(self.arch.name().into())),
            ("seed".into(), Json::Number(self.seed as f64)),
        ];
        // dense models keep the file they had before v0.11.0
        if let Some(m) = self.moe {
            let mut moe = vec![
                ("experts".into(), n(m.experts)),
                ("top_k".into(), n(m.top_k)),
                ("hidden".into(), n(m.hidden)),
                ("aux_weight".into(), Json::Number(m.aux_weight)),
            ];
            // (files without biases stay as v0.11.0 wrote them)
            if m.bias_rate != 0.0 {
                moe.push(("bias_rate".into(), Json::Number(m.bias_rate)));
            }
            // (and files without a shared expert as v0.12.0 wrote them)
            if m.shared != 0 {
                moe.push(("shared".into(), n(m.shared)));
            }
            fields.push(("moe".into(), Json::Object(moe)));
        }
        Ok(Json::Object(fields).to_string())
    }

    /// Parses and validates the `config.json` format. A file without `"arch"` (written
    /// before v0.7.0) is GPT-2; one without `"moe"` is dense; a `"moe"` without
    /// `"bias_rate"` has rate 0, one without `"shared"` no shared expert.
    ///
    /// # Errors
    /// [`Error::Format`] for invalid JSON or a missing/mistyped field;
    /// [`Error::Config`] if the values fail [`GptConfig::validate`].
    pub fn from_json(text: &str) -> Result<Self> {
        let bad = |what: String| Error::Format(format!("config.json: {what}"));
        let v = json::parse(text).map_err(bad)?;
        let int = |k: &str| v.get(k).and_then(Json::as_usize).ok_or_else(|| bad(format!("{k:?} must be a non-negative integer")));
        let config = Self {
            vocab_size: int("vocab_size")?,
            block_size: int("block_size")?,
            n_layer: int("n_layer")?,
            n_head: int("n_head")?,
            n_embd: int("n_embd")?,
            dropout: v.get("dropout").and_then(Json::as_f64).ok_or_else(|| bad("\"dropout\" must be a number".into()))?,
            norm: match v.get("norm").and_then(Json::as_str) {
                Some("pre") => NormPosition::Pre,
                Some("post") => NormPosition::Post,
                other => return Err(bad(format!("\"norm\" must be \"pre\" or \"post\", got {other:?}"))),
            },
            arch: match v.get("arch") {
                None => Architecture::Gpt2,
                Some(a) => a.as_str().and_then(Architecture::from_name).ok_or_else(|| {
                    bad(format!("\"arch\" must be \"gpt2\" or \"llama\", got {a:?}"))
                })?,
            },
            seed: int("seed")? as u64,
            moe: match v.get("moe") {
                None => None,
                Some(m) => {
                    let int = |k: &str| m.get(k).and_then(Json::as_usize).ok_or_else(|| bad(format!("\"moe\".{k:?} must be a non-negative integer")));
                    let aux = m.get("aux_weight").and_then(Json::as_f64).ok_or_else(|| bad("\"moe\".\"aux_weight\" must be a number".into()))?;
                    let bias_rate = match m.get("bias_rate") {
                        None => 0.0,
                        Some(r) => r.as_f64().ok_or_else(|| bad("\"moe\".\"bias_rate\" must be a number".into()))?,
                    };
                    let shared = match m.get("shared") {
                        None => 0,
                        Some(_) => int("shared")?,
                    };
                    Some(MoeConfig { experts: int("experts")?, top_k: int("top_k")?, hidden: int("hidden")?, aux_weight: aux, bias_rate, shared })
                }
            },
        };
        config.validate()?;
        Ok(config)
    }
}
