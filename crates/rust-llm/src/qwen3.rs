//! The Qwen3 decoder (dense models: Qwen3-0.6B … 32B and fine-tunes such as farabi-1.7b).
//!
//! ```text
//! x = embed[token]
//! per layer:  h = RMSNorm(x)
//!             q, k, v = Wq·h, Wk·h, Wv·h            (GQA: fewer K/V heads than Q heads)
//!             q, k = RMSNorm per head (q_norm, k_norm), then RoPE (rotate-half)
//!             x += Wo · softmax(q·kᵀ / √d, causal) · v
//!             h = RMSNorm(x);  x += W_down · (SiLU(W_gate·h) ⊙ W_up·h)
//! logits = lm_head · RMSNorm(x)                     (lm_head = embed when tied)
//! ```
//!
//! Weights stay in their stored type (`bf16` halves the memory and the bandwidth of
//! every token); arithmetic is `f32`. Linear weights are `[out, in]` as in Hugging Face.

use crate::calibrate::{ActivationStats, MatrixInput};
use crate::rglm::{Rglm, StoredDType};
use rust_math::blas::gemm_acc;
use rust_math::parallel::for_each_chunk;
use rust_math::quant::{quantize_q8, Q4Matrix, Q8Matrix};
use crate::{Error, Result};
use rust_gpt::dataset::json::{self, Json};

/// The hyper-parameters of a Qwen3 model, from its `config.json`.
#[derive(Debug, Clone, PartialEq)]
pub struct Qwen3Config {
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
}

impl Qwen3Config {
    /// Parses and validates a Hugging Face `config.json`.
    ///
    /// # Errors
    /// * [`Error::Format`] for invalid JSON or a missing or mistyped field.
    /// * [`Error::Config`] for a model or option this crate does not implement (another
    ///   architecture, `rope_scaling`, a sliding window, attention biases, an activation
    ///   other than SiLU) or inconsistent sizes.
    pub fn from_json(text: &str) -> Result<Self> {
        let root = json::parse(text).map_err(|e| Error::Format(format!("config.json: not valid JSON: {e}")))?;
        let usize_field = |k: &str| {
            root.get(k).and_then(Json::as_usize).filter(|&v| v > 0).ok_or_else(|| Error::Format(format!("config.json: {k} must be a positive integer")))
        };
        let float_field = |k: &str| {
            root.get(k).and_then(Json::as_f64).filter(|v| v.is_finite() && *v > 0.0).ok_or_else(|| Error::Format(format!("config.json: {k} must be a positive number")))
        };
        let unsupported = |what: String| Error::Config(format!("unsupported model: {what}"));
        let model_type = root.get("model_type").and_then(Json::as_str);
        if model_type != Some("qwen3") {
            return Err(unsupported(format!("model_type {model_type:?} (expected \"qwen3\")")));
        }
        if root.get("hidden_act").and_then(Json::as_str).is_some_and(|a| a != "silu") {
            return Err(unsupported(format!("hidden_act {}", root.get("hidden_act").expect("present"))));
        }
        for flag in ["attention_bias", "use_sliding_window"] {
            if matches!(root.get(flag), Some(Json::Bool(true))) {
                return Err(unsupported(format!("{flag} = true")));
            }
        }
        if !matches!(root.get("rope_scaling"), None | Some(Json::Null)) {
            return Err(unsupported(format!("rope_scaling {}", root.get("rope_scaling").expect("present"))));
        }
        let num_heads = usize_field("num_attention_heads")?;
        let num_kv_heads = usize_field("num_key_value_heads")?;
        if !num_heads.is_multiple_of(num_kv_heads) {
            return Err(Error::Config(format!("{num_heads} attention heads are not a multiple of {num_kv_heads} key/value heads")));
        }
        let head_dim = usize_field("head_dim")?;
        if !head_dim.is_multiple_of(2) {
            return Err(Error::Config(format!("head_dim {head_dim} must be even for RoPE")));
        }
        Ok(Self {
            vocab_size: usize_field("vocab_size")?,
            hidden_size: usize_field("hidden_size")?,
            intermediate_size: usize_field("intermediate_size")?,
            num_layers: usize_field("num_hidden_layers")?,
            num_heads,
            num_kv_heads,
            head_dim,
            rms_norm_eps: float_field("rms_norm_eps")? as f32,
            rope_theta: float_field("rope_theta")?,
            tie_word_embeddings: matches!(root.get("tie_word_embeddings"), Some(Json::Bool(true))),
            max_position_embeddings: usize_field("max_position_embeddings")?,
        })
    }
}

/// A weight matrix `[rows, cols]`, row-major, in its stored type.
#[derive(Debug, Clone)]
pub enum Matrix {
    /// bfloat16 bits.
    Bf16 {
        /// Row-major bits.
        data: Vec<u16>,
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
        /// Row-major values.
        data: Vec<f32>,
        /// Rows.
        rows: usize,
        /// Columns.
        cols: usize,
    },
}

impl Matrix {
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
    /// with 8-bit activations). Several tokens (a prompt) convert each block of rows to
    /// `f32` once and multiply it with all tokens through `rust_math`'s blocked GEMM.
    pub fn matmul(&self, xs: &[f32], out: &mut [f32]) {
        let (rows, cols) = (self.rows(), self.cols());
        let t = xs.len() / cols;
        debug_assert_eq!(xs.len(), t * cols);
        debug_assert_eq!(out.len(), t * rows);
        if t == 1 {
            if let Self::Q8(_) | Self::Q4(_) = self {
                let (mut q, mut s) = (Vec::new(), Vec::new());
                quantize_q8(xs, &mut q, &mut s).expect("activations are finite and a multiple of 32 wide");
                for_each_chunk(out, ROWS_PER_TASK, |ci, chunk| {
                    let first = ci * ROWS_PER_TASK;
                    match self {
                        Self::Q8(m) => m.matvec_rows(first, &q, &s, chunk),
                        Self::Q4(m) => m.matvec_rows(first, &q, &s, chunk),
                        _ => unreachable!(),
                    }
                    .expect("shapes checked at load");
                });
            } else {
                for_each_chunk(out, ROWS_PER_TASK, |ci, chunk| {
                    for (k, o) in chunk.iter_mut().enumerate() {
                        *o = self.row_dot(ci * ROWS_PER_TASK + k, xs);
                    }
                });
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
            Self::Bf16 { data, cols, .. } => Self::Bf16 { data: pick(*cols).into_iter().map(|i| data[i]).collect(), rows: rows.len(), cols: *cols },
            Self::F32 { data, cols, .. } => Self::F32 { data: pick(*cols).into_iter().map(|i| data[i]).collect(), rows: rows.len(), cols: *cols },
            Self::Q8(m) => Self::Q8(m.select_rows(rows).expect("rows checked")),
            Self::Q4(m) => Self::Q4(m.select_rows(rows).expect("rows checked")),
        })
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

/// Rows of a matrix per parallel task (matrix–vector products).
const ROWS_PER_TASK: usize = 16;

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

/// `x ← x / √(mean(x²) + eps) ⊙ weight`, with the mean in `f64`.
fn rms_norm(x: &mut [f32], weight: &[f32], eps: f32) {
    let mean = x.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>() / x.len() as f64;
    let scale = (1.0 / (mean + f64::from(eps)).sqrt()) as f32;
    for (v, w) in x.iter_mut().zip(weight) {
        *v = *v * scale * w;
    }
}

/// Rotate-half RoPE on one head: pairs `(i, i + d/2)` rotate by `pos · θ^(−2i/d)`.
fn rope(head: &mut [f32], pos: usize, inv_freq: &[f64]) {
    let half = head.len() / 2;
    for (i, &f) in inv_freq.iter().enumerate() {
        let (sin, cos) = (pos as f64 * f).sin_cos();
        let (sin, cos) = (sin as f32, cos as f32);
        let (a, b) = (head[i], head[i + half]);
        head[i] = a * cos - b * sin;
        head[i + half] = b * cos + a * sin;
    }
}

pub(crate) struct Layer {
    pub(crate) input_norm: Vec<f32>,
    pub(crate) post_norm: Vec<f32>,
    pub(crate) q_norm: Vec<f32>,
    pub(crate) k_norm: Vec<f32>,
    pub(crate) q: Matrix,
    pub(crate) k: Matrix,
    pub(crate) v: Matrix,
    pub(crate) o: Matrix,
    pub(crate) gate: Matrix,
    pub(crate) up: Matrix,
    pub(crate) down: Matrix,
    /// LoRA corrections, indexed by [`LoraTarget`].
    pub(crate) lora: [Option<LoraDelta>; 7],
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

/// Keys and values of the processed tokens, per layer (`positions × kv_heads·head_dim`).
#[derive(Debug, Clone, Default)]
pub struct KvCache {
    keys: Vec<Vec<f32>>,
    values: Vec<Vec<f32>>,
    len: usize,
    /// Values per position in each of `keys` and `values`.
    width: usize,
}

impl KvCache {
    /// Number of tokens processed so far.
    pub fn len(&self) -> usize {
        self.len
    }

    /// Whether no token has been processed.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Keeps only the first `len` positions (no effect if there are not more). The next
    /// tokens are processed as if the later ones had never been.
    pub fn truncate(&mut self, len: usize) {
        if len < self.len {
            let n = len * self.width;
            self.keys.iter_mut().chain(self.values.iter_mut()).for_each(|v| v.truncate(n));
            self.len = len;
        }
    }

    /// Forgets everything (a new conversation).
    pub fn clear(&mut self) {
        self.keys.iter_mut().chain(self.values.iter_mut()).for_each(Vec::clear);
        self.len = 0;
    }
}

/// A loaded Qwen3 model.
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
}

impl std::fmt::Debug for Qwen3 {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Qwen3").field("config", &self.config).finish_non_exhaustive()
    }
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
        let text = file.meta("config.json").ok_or_else(|| Error::Config(format!("{} does not contain config.json", file.path().display())))?;
        let config = Qwen3Config::from_json(text)?;
        let c = &config;
        let matrix = |name: &str, rows: usize, cols: usize| -> Result<Matrix> {
            let t = file.get(name).ok_or_else(|| Error::Config(format!("missing tensor {name}")))?;
            if t.shape != [rows, cols] {
                return Err(Error::Format(format!("tensor {name} has shape {:?}, expected [{rows}, {cols}]", t.shape)));
            }
            let bytes = file.read_bytes(name)?;
            Ok(match t.dtype {
                StoredDType::BF16 => Matrix::Bf16 { data: bytes.chunks_exact(2).map(|b| u16::from_le_bytes([b[0], b[1]])).collect(), rows, cols },
                StoredDType::F32 => Matrix::F32 { data: bytes.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect(), rows, cols },
                StoredDType::Q8 => {
                    let (q, s) = bytes.split_at(rows * cols);
                    let quants = q.iter().map(|&b| b as i8).collect();
                    let scales = s.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
                    Matrix::Q8(Q8Matrix::from_parts(quants, scales, rows, cols).map_err(|e| Error::Format(format!("tensor {name}: {e}")))?)
                }
                StoredDType::Q4 => {
                    let (p, s) = bytes.split_at(rows * cols / 2);
                    let scales = s.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
                    Matrix::Q4(Q4Matrix::from_parts(p.to_vec(), scales, rows, cols).map_err(|e| Error::Format(format!("tensor {name}: {e}")))?)
                }
            })
        };
        let vector = |name: &str, len: usize| -> Result<Vec<f32>> {
            let t = file.get(name).ok_or_else(|| Error::Config(format!("missing tensor {name}")))?;
            if t.shape != [len] {
                return Err(Error::Format(format!("tensor {name} has shape {:?}, expected [{len}]", t.shape)));
            }
            file.read_f32(name)
        };
        let (d, hd) = (c.hidden_size, c.head_dim);
        let layers = (0..c.num_layers)
            .map(|i| {
                let p = |s: &str| format!("model.layers.{i}.{s}");
                Ok(Layer {
                    lora: Default::default(),
                    input_norm: vector(&p("input_layernorm.weight"), d)?,
                    post_norm: vector(&p("post_attention_layernorm.weight"), d)?,
                    q_norm: vector(&p("self_attn.q_norm.weight"), hd)?,
                    k_norm: vector(&p("self_attn.k_norm.weight"), hd)?,
                    q: matrix(&p("self_attn.q_proj.weight"), c.num_heads * hd, d)?,
                    k: matrix(&p("self_attn.k_proj.weight"), c.num_kv_heads * hd, d)?,
                    v: matrix(&p("self_attn.v_proj.weight"), c.num_kv_heads * hd, d)?,
                    o: matrix(&p("self_attn.o_proj.weight"), d, c.num_heads * hd)?,
                    gate: matrix(&p("mlp.gate_proj.weight"), c.intermediate_size, d)?,
                    up: matrix(&p("mlp.up_proj.weight"), c.intermediate_size, d)?,
                    down: matrix(&p("mlp.down_proj.weight"), d, c.intermediate_size)?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let embed = matrix("model.embed_tokens.weight", c.vocab_size, d)?;
        let lm_head = if c.tie_word_embeddings { None } else { Some(matrix("lm_head.weight", c.vocab_size, d)?) };
        let inv_freq = (0..hd / 2).map(|i| c.rope_theta.powf(-((2 * i) as f64) / hd as f64)).collect();
        Ok(Self { norm: vector("model.norm.weight", d)?, config, embed, layers, lm_head, inv_freq, output: None })
    }

    /// Applies a LoRA adapter from now on, replacing any earlier one.
    ///
    /// # Errors
    /// [`Error::Config`] if the adapter was made for a model of another shape.
    pub fn set_adapter(&mut self, adapter: &crate::finetune::Adapter) -> Result<()> {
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

    /// An empty cache for this model.
    pub fn new_cache(&self) -> KvCache {
        let n = self.config.num_layers;
        KvCache { keys: vec![Vec::new(); n], values: vec![Vec::new(); n], len: 0, width: self.config.num_kv_heads * self.config.head_dim }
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
        if cache.keys.len() != c.num_layers {
            return Err(Error::Config("the cache belongs to another model".into()));
        }
        let (t, d, hd) = (tokens.len(), c.hidden_size, c.head_dim);
        let (nh, nkv) = (c.num_heads, c.num_kv_heads);
        let group = nh / nkv;
        let start = cache.len;
        let mut x = vec![0.0f32; t * d];
        for (row, &tok) in x.chunks_exact_mut(d).zip(tokens) {
            self.embed.row_into(tok as usize, row);
        }
        let mut h = vec![0.0f32; t * d];
        let mut q = vec![0.0f32; t * nh * hd];
        let mut k = vec![0.0f32; t * nkv * hd];
        let mut v = vec![0.0f32; t * nkv * hd];
        let mut attn = vec![0.0f32; t * nh * hd];
        let mut proj = vec![0.0f32; t * d];
        let mut gate = vec![0.0f32; t * c.intermediate_size];
        let mut up = vec![0.0f32; t * c.intermediate_size];
        let scale = 1.0 / (hd as f32).sqrt();
        let mut scores = Vec::new();
        for (li, layer) in self.layers.iter().enumerate() {
            h.copy_from_slice(&x);
            h.chunks_exact_mut(d).for_each(|r| rms_norm(r, &layer.input_norm, c.rms_norm_eps));
            if let Some(s) = stats.as_deref_mut() {
                s.add(li, MatrixInput::Attention, &h);
            }
            layer.q.matmul(&h, &mut q);
            layer.add_lora(LoraTarget::Q, &h, &mut q);
            layer.k.matmul(&h, &mut k);
            layer.add_lora(LoraTarget::K, &h, &mut k);
            layer.v.matmul(&h, &mut v);
            layer.add_lora(LoraTarget::V, &h, &mut v);
            for (j, head) in q.chunks_exact_mut(hd).enumerate() {
                rms_norm(head, &layer.q_norm, c.rms_norm_eps);
                rope(head, start + j / nh, &self.inv_freq);
            }
            for (j, head) in k.chunks_exact_mut(hd).enumerate() {
                rms_norm(head, &layer.k_norm, c.rms_norm_eps);
                rope(head, start + j / nkv, &self.inv_freq);
            }
            let (keys, values) = (&mut cache.keys[li], &mut cache.values[li]);
            keys.extend_from_slice(&k);
            values.extend_from_slice(&v);
            let kv_width = nkv * hd;
            for i in 0..t {
                let visible = start + i + 1; // causal: positions 0..=start+i
                for head in 0..nh {
                    let kvh = head / group;
                    let qh = &q[(i * nh + head) * hd..][..hd];
                    scores.clear();
                    scores.extend((0..visible).map(|p| dot(qh, &keys[p * kv_width + kvh * hd..][..hd]) * scale));
                    let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let mut sum = 0.0f32;
                    for s in scores.iter_mut() {
                        *s = (*s - max).exp();
                        sum += *s;
                    }
                    let out = &mut attn[(i * nh + head) * hd..][..hd];
                    out.fill(0.0);
                    for (p, &w) in scores.iter().enumerate() {
                        let vp = &values[p * kv_width + kvh * hd..][..hd];
                        for (o, &vv) in out.iter_mut().zip(vp) {
                            *o += w * vv;
                        }
                    }
                    let inv = 1.0 / sum;
                    out.iter_mut().for_each(|o| *o *= inv);
                }
            }
            if let Some(s) = stats.as_deref_mut() {
                s.add(li, MatrixInput::Output, &attn);
            }
            layer.o.matmul(&attn, &mut proj);
            layer.add_lora(LoraTarget::O, &attn, &mut proj);
            x.iter_mut().zip(&proj).for_each(|(a, b)| *a += b);
            h.copy_from_slice(&x);
            h.chunks_exact_mut(d).for_each(|r| rms_norm(r, &layer.post_norm, c.rms_norm_eps));
            if let Some(s) = stats.as_deref_mut() {
                s.add(li, MatrixInput::FeedForward, &h);
            }
            layer.gate.matmul(&h, &mut gate);
            layer.add_lora(LoraTarget::Gate, &h, &mut gate);
            layer.up.matmul(&h, &mut up);
            layer.add_lora(LoraTarget::Up, &h, &mut up);
            for (g, u) in gate.iter_mut().zip(&up) {
                *g = *g / (1.0 + (-*g).exp()) * u; // SiLU(gate) ⊙ up
            }
            if let Some(s) = stats.as_deref_mut() {
                s.add(li, MatrixInput::Down, &gate);
            }
            layer.down.matmul(&gate, &mut proj);
            layer.add_lora(LoraTarget::Down, &gate, &mut proj);
            x.iter_mut().zip(&proj).for_each(|(a, b)| *a += b);
        }
        cache.len += t;
        if let Some(s) = stats {
            s.tokens += t;
        }
        let rows = if all { &mut x[..] } else { &mut x[(t - 1) * d..] };
        rows.chunks_exact_mut(d).for_each(|r| rms_norm(r, &self.norm, c.rms_norm_eps));
        let n = rows.len() / d;
        let Some((ids, head)) = &self.output else {
            let mut logits = vec![0.0f32; n * c.vocab_size];
            self.lm_head.as_ref().unwrap_or(&self.embed).matmul(rows, &mut logits);
            return Ok(logits);
        };
        let mut kept = vec![0.0f32; n * ids.len()];
        head.matmul(rows, &mut kept);
        let mut logits = vec![f32::NEG_INFINITY; n * c.vocab_size];
        for (out, k) in logits.chunks_exact_mut(c.vocab_size).zip(kept.chunks_exact(ids.len())) {
            for (&id, &v) in ids.iter().zip(k) {
                out[id as usize] = v;
            }
        }
        Ok(logits)
    }
}
