//! `rustllm` on an NVIDIA GPU: a Qwen3/Llama decoder for rust-llm's `.rglm` models (stage
//! L-G1), and the `rustllm-gpu` command line. Tokenization, sampling, the chat loop and `eval`
//! are rust-llm's own; only the model's forward pass runs on the device ([`Gpu`] is a
//! `rust_llm::session::Backend`, [`GpuDecoder`] a `rust_llm::session::Engine`), as rust-vulkan's
//! `rustllm-vk` does on Vulkan.
//!
//! One token per step, every operation as the CPU's one-token path (`kernels/llm.cu`): the
//! `Q8_0`/`Q4_0` products quantise their input to 8 bits and give `rust_math::quant`'s bits
//! (exact integer block sums, the same lane chains); RMSNorm (a double sum in a tree, the CPU
//! sums in order) and `expf` differ by rounding, so the logits agree to about 1e-6 relative, and
//! an activation on a quant rounding boundary can move a step by up to about a percent.

use std::io::Write;
use std::path::Path;

use rust_llm::cli::{Command, EngineChoice};
use rust_llm::qwen3::{read_matrix, read_vector, Architecture, Matrix, Qwen3Config};
use rust_llm::rglm::{Rglm, StoredDType};
use rust_llm::session::{Backend, Model};
use rust_llm::vocab::OutputVocab;

use crate::{Device, DeviceBuffer, Error, Kernel, LaunchConfig, Result};

const SOURCE: &str = include_str!("kernels/llm.cu");
/// Values per quantisation block.
const BLOCK: usize = 32;
/// Threads of the element-wise kernels' blocks.
const THREADS: u32 = 256;
/// Most blocks of a grid-stride launch.
const MAX_BLOCKS: usize = 4096;
/// Rows per block of the matrix–vector kernels (one warp each).
const ROWS_PER_BLOCK: usize = 4;

/// The decoder's kernels (one NVRTC module).
pub(crate) struct Kernels {
    pub(crate) rms: Kernel,
    pub(crate) quantize: Kernel,
    pub(crate) q8: Kernel,
    pub(crate) q4: Kernel,
    pub(crate) rope: Kernel,
    pub(crate) store: Kernel,
    pub(crate) scores: Kernel,
    pub(crate) softmax: Kernel,
    pub(crate) values: Kernel,
    pub(crate) silu: Kernel,
    pub(crate) add: Kernel,
    pub(crate) add_out: Kernel,
    pub(crate) deinterleave: Kernel,
    pub(crate) sigmoid_mul: Kernel,
    pub(crate) scale: Kernel,
    pub(crate) gelu_mul: Kernel,
    pub(crate) gated_rms: Kernel,
    pub(crate) conv_silu: Kernel,
    pub(crate) delta_prep: Kernel,
    pub(crate) delta_step: Kernel,
    pub(crate) f32_matvec: Kernel,
    pub(crate) bf16_matvec: Kernel,
    pub(crate) q8_matmul: Kernel,
    pub(crate) q4_matmul: Kernel,
    pub(crate) rope_rows: Kernel,
    pub(crate) scores_rows: Kernel,
    pub(crate) softmax_rows: Kernel,
    pub(crate) values_rows: Kernel,
    pub(crate) gather_rows: Kernel,
    pub(crate) scatter_add_rows: Kernel,
}

impl Kernels {
    pub(crate) fn new(dev: &Device) -> Result<Self> {
        let m = dev.compile(SOURCE, "llm.cu", &[])?;
        Ok(Self {
            rms: m.kernel("llm_rms_norm")?,
            quantize: m.kernel("llm_quantize")?,
            q8: m.kernel("llm_q8_matvec")?,
            q4: m.kernel("llm_q4_matvec")?,
            rope: m.kernel("llm_rope")?,
            store: m.kernel("llm_kv_store")?,
            scores: m.kernel("llm_attn_scores")?,
            softmax: m.kernel("llm_attn_softmax")?,
            values: m.kernel("llm_attn_values")?,
            silu: m.kernel("llm_silu_mul")?,
            add: m.kernel("llm_add")?,
            add_out: m.kernel("llm_add_out")?,
            deinterleave: m.kernel("llm_deinterleave")?,
            sigmoid_mul: m.kernel("llm_sigmoid_mul")?,
            scale: m.kernel("llm_scale")?,
            gelu_mul: m.kernel("llm_gelu_mul")?,
            gated_rms: m.kernel("llm_gated_rms_norm")?,
            conv_silu: m.kernel("llm_conv_silu")?,
            delta_prep: m.kernel("llm_delta_prep")?,
            delta_step: m.kernel("llm_delta_step")?,
            f32_matvec: m.kernel("llm_f32_matvec")?,
            bf16_matvec: m.kernel("llm_bf16_matvec")?,
            q8_matmul: m.kernel("llm_q8_matmul")?,
            q4_matmul: m.kernel("llm_q4_matmul")?,
            rope_rows: m.kernel("llm_rope_rows")?,
            scores_rows: m.kernel("llm_attn_scores_rows")?,
            softmax_rows: m.kernel("llm_attn_softmax_rows")?,
            values_rows: m.kernel("llm_attn_values_rows")?,
            gather_rows: m.kernel("llm_gather_rows")?,
            scatter_add_rows: m.kernel("llm_scatter_add_rows")?,
        })
    }
}

/// A grid-stride launch over `n` elements.
pub(crate) fn strided(n: usize) -> LaunchConfig {
    let blocks = n.div_ceil(THREADS as usize).clamp(1, MAX_BLOCKS) as u32;
    LaunchConfig { grid: [blocks, 1, 1], block: [THREADS, 1, 1], shared_bytes: 0 }
}

/// One block of [`THREADS`] per row.
pub(crate) fn per_row(rows: usize) -> LaunchConfig {
    LaunchConfig { grid: [rows as u32, 1, 1], block: [THREADS, 1, 1], shared_bytes: 0 }
}

pub(crate) fn u32_of(what: &str, v: usize) -> Result<u32> {
    u32::try_from(v).map_err(|_| Error::Config(format!("GpuDecoder: {what} {v} exceeds u32")))
}

/// A quantised matrix on the device, in the file's layout: `Q8_0` (all quants, then one scale
/// per block of 32) or `Q4_0` (16 bytes per block, then the scales).
pub(crate) enum Weights {
    Q8 { quants: DeviceBuffer<i8>, scales: DeviceBuffer<f32> },
    Q4 { packed: DeviceBuffer<u8>, scales: DeviceBuffer<f32> },
    /// Read with an `f32` input (no quantisation): only the graph executor holds these.
    F32 { data: DeviceBuffer<f32> },
    /// bf16 bits, widened exactly.
    Bf16 { data: DeviceBuffer<u16> },
}

pub(crate) struct QMatrix {
    pub(crate) w: Weights,
    pub(crate) rows: usize,
    pub(crate) cols: usize,
}

impl QMatrix {
    /// A loaded `Q8_0` or `Q4_0` matrix on the device (the graph executor's weights).
    pub(crate) fn from_matrix(dev: &Device, what: &str, m: &Matrix) -> Result<Self> {
        let w = match m {
            Matrix::Q8(q) => Weights::Q8 { quants: dev.upload(q.quants())?, scales: dev.upload(q.scales())? },
            Matrix::Q4(q) => Weights::Q4 { packed: dev.upload(q.packed())?, scales: dev.upload(q.scales())? },
            Matrix::F32 { data, .. } => Weights::F32 { data: dev.upload(data)? },
            Matrix::Bf16 { data, .. } => Weights::Bf16 { data: dev.upload(data)? },
        };
        let _ = what;
        Ok(Self { w, rows: m.rows(), cols: m.cols() })
    }

    pub(crate) fn bytes(&self) -> usize {
        match &self.w {
            Weights::Q8 { quants, scales } => quants.len() + 4 * scales.len(),
            Weights::Q4 { packed, scales } => packed.len() + 4 * scales.len(),
            Weights::F32 { data } => 4 * data.len(),
            Weights::Bf16 { data } => 2 * data.len(),
        }
    }

    /// Whether the product reads an 8-bit copy of its input (`Q8_0`/`Q4_0`).
    pub(crate) fn quantised(&self) -> bool {
        matches!(self.w, Weights::Q8 { .. } | Weights::Q4 { .. })
    }
}

/// The rows `ids` of a row-major table with `width` elements per row.
fn select_rows<T: Copy>(table: &[T], width: usize, ids: &[u32]) -> Vec<T> {
    ids.iter().flat_map(|&i| &table[i as usize * width..(i as usize + 1) * width]).copied().collect()
}

/// The `Q8_0` or `Q4_0` matrix `name` of `file` (`rows × cols`) on the device, only the rows
/// `ids` if given.
fn read_q(dev: &Device, file: &Rglm, name: &str, rows: usize, cols: usize, ids: Option<&[u32]>) -> Result<QMatrix> {
    let t = file.get(name).ok_or_else(|| rust_llm::Error::Config(format!("missing tensor {name}")))?;
    if t.shape != [rows, cols] {
        return Err(rust_llm::Error::Format(format!("tensor {name} has shape {:?}, expected [{rows}, {cols}]", t.shape)).into());
    }
    let row_bytes = match t.dtype {
        StoredDType::Q8 => cols,
        StoredDType::Q4 => cols / 2,
        other => return Err(Error::Config(format!("GpuDecoder: {name} is {other:?}; the layer matrices and the output table must be Q8 or Q4 (rustllm convert --dtype q8|q4|mixed)"))),
    };
    let bytes = file.read_bytes(name)?;
    let (q, s) = bytes.split_at(rows * row_bytes);
    let scales: Vec<f32> = s.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
    let (q, scales, rows) = match ids {
        None => (q.to_vec(), scales, rows),
        Some(ids) => (select_rows(q, row_bytes, ids), select_rows(&scales, cols / BLOCK, ids), ids.len()),
    };
    let w = match t.dtype {
        StoredDType::Q8 => Weights::Q8 { quants: dev.upload(&q.iter().map(|&b| b as i8).collect::<Vec<_>>())?, scales: dev.upload(&scales)? },
        _ => Weights::Q4 { packed: dev.upload(&q)?, scales: dev.upload(&scales)? },
    };
    Ok(QMatrix { w, rows, cols })
}

/// Sorted, deduplicated output ids, checked against the vocabulary as `Qwen3::set_output_vocab`.
fn output_ids(ids: &[u32], vocab: usize) -> Result<Vec<u32>> {
    let mut sorted = ids.to_vec();
    sorted.sort_unstable();
    sorted.dedup();
    if sorted.is_empty() {
        return Err(Error::Config("the output vocabulary is empty".into()));
    }
    if let Some(&bad) = sorted.last().filter(|&&id| id as usize >= vocab) {
        return Err(Error::Config(format!("token id {bad} is outside the vocabulary ({vocab})")));
    }
    Ok(sorted)
}

/// One layer's weights on the device.
struct Layer {
    input_norm: DeviceBuffer<f32>,
    post_norm: DeviceBuffer<f32>,
    qk_norm: Option<(DeviceBuffer<f32>, DeviceBuffer<f32>)>,
    q: QMatrix,
    k: QMatrix,
    v: QMatrix,
    o: QMatrix,
    gate: QMatrix,
    up: QMatrix,
    down: QMatrix,
}

/// A Qwen3 or Llama model's weights on the device, for [`GpuDecoder`]s.
///
/// Every layer matrix and the output table must be `Q8_0` or `Q4_0` (`--dtype q8`, `q4` or a
/// mixed file). The embedding table stays on the host (one row is read per token); with tied
/// embeddings the device holds the output table as well. Weights are read one tensor at a
/// time. Qwen3.5, partial rotary embeddings and LoRA adapters are not supported.
pub struct GpuQwen3 {
    dev: Device,
    kernels: Kernels,
    config: Qwen3Config,
    layers: Vec<Layer>,
    norm: DeviceBuffer<f32>,
    head: QMatrix,
    head_ids: Option<Vec<u32>>,
    embedding: Matrix,
    inv_freq: Vec<f64>,
}

impl std::fmt::Debug for GpuQwen3 {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "GpuQwen3({} layers on {})", self.layers.len(), self.dev.info().name)
    }
}

impl GpuQwen3 {
    /// Loads the model of an `.rglm` file onto `dev`, with the output vocabulary limited to
    /// `vocab` if given (as `Qwen3::set_output_vocab`), and compiles the kernels.
    ///
    /// # Errors
    /// `Error::Config` for a Qwen3.5 hybrid, partial rotary embeddings, a layer matrix or
    /// output table that is neither `Q8_0` nor `Q4_0`, or an empty or out-of-range `vocab`;
    /// `Error::Llm` for a missing `config.json` or tensor, a wrong shape, a corrupt file or a
    /// read error; `Error::Compile`/`Error::Driver` from the device.
    pub fn load(dev: &Device, file: &Rglm, vocab: Option<&[u32]>) -> Result<Self> {
        let config = Qwen3Config::from_rglm(file)?;
        let c = &config;
        if c.architecture == Architecture::Qwen35 || c.delta_net.is_some() {
            return Err(Error::Config("GpuDecoder: Qwen3.5 hybrid models are not supported".into()));
        }
        if c.architecture.graph_only() {
            return Err(Error::Config(format!("GpuDecoder: {:?} models run on the graph engine only (--engine graph)", c.architecture)));
        }
        if c.rotary_dim != c.head_dim {
            return Err(Error::Config("GpuDecoder: partial rotary embeddings are not supported".into()));
        }
        let ids = vocab.map(|v| output_ids(v, c.vocab_size)).transpose()?;
        let (d, hd, ff) = (c.hidden_size, c.head_dim, c.intermediate_size);
        let prefix = c.tensor_prefix();
        let vector = |name: &str, len: usize| -> Result<DeviceBuffer<f32>> { dev.upload(&read_vector(file, name, len)?) };
        let mut layers = Vec::with_capacity(c.num_layers);
        for i in 0..c.num_layers {
            let p = |s: &str| format!("{prefix}layers.{i}.{s}");
            let matrix = |s: &str, rows: usize, cols: usize| read_q(dev, file, &p(s), rows, cols, None);
            layers.push(Layer {
                input_norm: vector(&p("input_layernorm.weight"), d)?,
                post_norm: vector(&p("post_attention_layernorm.weight"), d)?,
                qk_norm: match c.architecture {
                    Architecture::Llama => None,
                    _ => Some((vector(&p("self_attn.q_norm.weight"), hd)?, vector(&p("self_attn.k_norm.weight"), hd)?)),
                },
                q: matrix("self_attn.q_proj.weight", c.num_heads * hd, d)?,
                k: matrix("self_attn.k_proj.weight", c.num_kv_heads * hd, d)?,
                v: matrix("self_attn.v_proj.weight", c.num_kv_heads * hd, d)?,
                o: matrix("self_attn.o_proj.weight", d, c.num_heads * hd)?,
                gate: matrix("mlp.gate_proj.weight", ff, d)?,
                up: matrix("mlp.up_proj.weight", ff, d)?,
                down: matrix("mlp.down_proj.weight", d, ff)?,
            });
        }
        let table = format!("{prefix}embed_tokens.weight");
        let embedding = read_matrix(file, &table, c.vocab_size, d)?;
        let head_name = if c.tie_word_embeddings { table } else { "lm_head.weight".to_string() };
        let head = read_q(dev, file, &head_name, c.vocab_size, d, ids.as_deref())?;
        Ok(Self {
            kernels: Kernels::new(dev)?,
            dev: dev.clone(),
            layers,
            norm: vector(&format!("{prefix}norm.weight"), d)?,
            head,
            head_ids: ids,
            embedding,
            inv_freq: config.inv_freq(),
            config,
        })
    }

    /// The model's configuration.
    pub fn config(&self) -> &Qwen3Config {
        &self.config
    }

    /// Device memory of the weights, in bytes.
    pub fn device_bytes(&self) -> usize {
        let norms = |l: &Layer| 4 * (l.input_norm.len() + l.post_norm.len() + l.qk_norm.as_ref().map_or(0, |(q, k)| q.len() + k.len()));
        let layers: usize = self.layers.iter().map(|l| norms(l) + [&l.q, &l.k, &l.v, &l.o, &l.gate, &l.up, &l.down].iter().map(|m| m.bytes()).sum::<usize>()).sum();
        layers + 4 * self.norm.len() + self.head.bytes()
    }

    /// `out = m · x` for the quantised vector `(xq, xs)`.
    fn matvec(&self, m: &QMatrix, xq: &DeviceBuffer<i8>, xs: &DeviceBuffer<f32>, out: &DeviceBuffer<f32>) -> Result<()> {
        matvec(&self.kernels, m, xq, xs, out)
    }
}

/// `out_z = m · x_z` for an `f32`/bf16 matrix and `tokens` rows of `f32` input, with
/// `rust_llm::qwen3::dot`'s order.
pub(crate) fn float_matvec(kernels: &Kernels, m: &QMatrix, x: &DeviceBuffer<f32>, out: &DeviceBuffer<f32>, tokens: usize) -> Result<()> {
    if x.len() < tokens * m.cols || out.len() < tokens * m.rows {
        return Err(Error::Config(format!("float_matvec: {tokens} rows of a {}×{} product do not fit", m.rows, m.cols)));
    }
    let cfg = LaunchConfig { grid: [m.rows.div_ceil(32) as u32, u32_of("tokens", tokens)?, 1], block: [256, 1, 1], shared_bytes: 0 };
    let (rows, cols) = (u32_of("rows", m.rows)?, u32_of("columns", m.cols)?);
    match &m.w {
        Weights::F32 { data } => kernels.f32_matvec.launch(cfg, &[data.arg(), x.arg(), out.arg(), rows.into(), cols.into()]),
        Weights::Bf16 { data } => kernels.bf16_matvec.launch(cfg, &[data.arg(), x.arg(), out.arg(), rows.into(), cols.into()]),
        _ => Err(Error::Config("a quantised matrix takes an 8-bit input (matvec)".into())),
    }
}

/// `out = m · x` for the quantised vector `(xq, xs)`.
pub(crate) fn matvec(kernels: &Kernels, m: &QMatrix, xq: &DeviceBuffer<i8>, xs: &DeviceBuffer<f32>, out: &DeviceBuffer<f32>) -> Result<()> {
    {
        let cfg = LaunchConfig { grid: [m.rows.div_ceil(ROWS_PER_BLOCK) as u32, 1, 1], block: [32 * ROWS_PER_BLOCK as u32, 1, 1], shared_bytes: 0 };
        let (rows, blocks) = (u32_of("rows", m.rows)?, u32_of("blocks", m.cols / BLOCK)?);
        match &m.w {
            Weights::Q8 { quants, scales } => kernels.q8.launch(cfg, &[quants.arg(), scales.arg(), xq.arg(), xs.arg(), out.arg(), rows.into(), blocks.into()]),
            Weights::Q4 { packed, scales } => kernels.q4.launch(cfg, &[packed.arg(), scales.arg(), xq.arg(), xs.arg(), out.arg(), rows.into(), blocks.into()]),
            Weights::F32 { .. } | Weights::Bf16 { .. } => Err(Error::Config("a float matrix takes an f32 input (float_matvec)".into())),
        }
    }
}

/// Tokens per block of the multi-token quantised products (`MM_TOK` in `llm.cu`).
const MM_TOK: usize = 16;
/// Weight rows per lane (`MM_RPL`); a warp holds `8 · MM_RPL` rows.
const MM_RPL: usize = 2;
/// Warps per block (`MM_WARPS`).
const MM_WARPS: usize = 4;

/// `out_z = m · x_z` for `tokens` quantised rows `(xq, xs)`: each token gets the bits of
/// [`matvec`], while every weight row is read once per tile of [`MM_TOK`] tokens.
pub(crate) fn matmul(kernels: &Kernels, m: &QMatrix, xq: &DeviceBuffer<i8>, xs: &DeviceBuffer<f32>, out: &DeviceBuffer<f32>, tokens: usize) -> Result<()> {
    let blocks = m.cols / BLOCK;
    if xq.len() < tokens * m.cols || xs.len() < tokens * blocks || out.len() < tokens * m.rows {
        return Err(Error::Config(format!("matmul: {tokens} rows of a {}×{} product do not fit", m.rows, m.cols)));
    }
    let cfg = LaunchConfig { grid: [u32_of("token tiles", tokens.div_ceil(MM_TOK))?, u32_of("row groups", m.rows.div_ceil(8 * MM_RPL * MM_WARPS))?, 1], block: [32 * MM_WARPS as u32, 1, 1], shared_bytes: 0 };
    let (rows, bu, tu) = (u32_of("rows", m.rows)?, u32_of("blocks", blocks)?, u32_of("tokens", tokens)?);
    match &m.w {
        Weights::Q8 { quants, scales } => kernels.q8_matmul.launch(cfg, &[quants.arg(), scales.arg(), xq.arg(), xs.arg(), out.arg(), rows.into(), bu.into(), tu.into()]),
        Weights::Q4 { packed, scales } => kernels.q4_matmul.launch(cfg, &[packed.arg(), scales.arg(), xq.arg(), xs.arg(), out.arg(), rows.into(), bu.into(), tu.into()]),
        Weights::F32 { .. } | Weights::Bf16 { .. } => Err(Error::Config("a float matrix takes an f32 input (float_matvec)".into())),
    }
}

/// A vector quantised to 8 bits on the device.
pub(crate) struct QVector {
    pub(crate) quants: DeviceBuffer<i8>,
    pub(crate) scales: DeviceBuffer<f32>,
}

impl QVector {
    pub(crate) fn new(dev: &Device, len: usize) -> Result<Self> {
        Ok(Self { quants: dev.alloc(len)?, scales: dev.alloc(len / BLOCK)? })
    }
}

/// The intermediate vectors of one token.
struct Scratch {
    x: DeviceBuffer<f32>,
    h: DeviceBuffer<f32>,
    q: DeviceBuffer<f32>,
    k: DeviceBuffer<f32>,
    v: DeviceBuffer<f32>,
    attn: DeviceBuffer<f32>,
    proj: DeviceBuffer<f32>,
    gate: DeviceBuffer<f32>,
    up: DeviceBuffer<f32>,
    act: DeviceBuffer<f32>,
    logits: DeviceBuffer<f32>,
    /// `[heads, context]`.
    scores: DeviceBuffer<f32>,
    /// `1 / Σ` per head.
    inv: DeviceBuffer<f32>,
    xd: QVector,
    xa: QVector,
    xf: QVector,
}

/// A [`GpuQwen3`] with its KV cache: [`GpuDecoder::forward`] runs one token and returns its
/// logits, as `Qwen3::forward` with a one-token slice. The cache is `f32`, allocated for
/// `context` positions up front (`2 · layers · context · kv_heads · head_dim · 4` bytes).
pub struct GpuDecoder<'m> {
    model: &'m GpuQwen3,
    /// Keys and values per layer, `[context, kv_heads · head_dim]` each.
    cache: Vec<(DeviceBuffer<f32>, DeviceBuffer<f32>)>,
    cos: DeviceBuffer<f32>,
    sin: DeviceBuffer<f32>,
    s: Scratch,
    embedding: Vec<f32>,
    context: usize,
    len: usize,
}

impl std::fmt::Debug for GpuDecoder<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "GpuDecoder({}/{} positions)", self.len, self.context)
    }
}

impl<'m> GpuDecoder<'m> {
    /// A decoder for `model` with a KV cache for `context` positions.
    ///
    /// # Errors
    /// `Error::Config` if `context` is 0 or exceeds `max_position_embeddings`;
    /// `Error::Driver` from allocating memory.
    pub fn new(model: &'m GpuQwen3, context: usize) -> Result<Self> {
        let (c, dev) = (&model.config, &model.dev);
        if context == 0 || context > c.max_position_embeddings {
            return Err(Error::Config(format!("GpuDecoder: a context of {context} positions (the model allows {})", c.max_position_embeddings)));
        }
        let (d, hd, nh, nkv, ff) = (c.hidden_size, c.head_dim, c.num_heads, c.num_kv_heads, c.intermediate_size);
        let width = nkv * hd;
        let cache_len = context.checked_mul(width).ok_or_else(|| Error::Config("GpuDecoder: the KV cache is too large".into()))?;
        let cache = (0..c.num_layers).map(|_| Ok((dev.alloc(cache_len)?, dev.alloc(cache_len)?))).collect::<Result<Vec<_>>>()?;
        // the CPU's angles: (p · inv_freq) in f64, then sin/cos rounded to f32
        let half = hd / 2;
        let (mut cos, mut sin) = (Vec::with_capacity(context * half), Vec::with_capacity(context * half));
        for p in 0..context {
            for &f in &model.inv_freq {
                let (s, co) = (p as f64 * f).sin_cos();
                cos.push(co as f32);
                sin.push(s as f32);
            }
        }
        let alloc = |n: usize| dev.alloc::<f32>(n);
        let s = Scratch {
            x: alloc(d)?,
            h: alloc(d)?,
            q: alloc(nh * hd)?,
            k: alloc(width)?,
            v: alloc(width)?,
            attn: alloc(nh * hd)?,
            proj: alloc(d)?,
            gate: alloc(ff)?,
            up: alloc(ff)?,
            act: alloc(ff)?,
            logits: alloc(model.head.rows)?,
            scores: alloc(nh.checked_mul(context).ok_or_else(|| Error::Config("GpuDecoder: the context is too large".into()))?)?,
            inv: alloc(nh)?,
            xd: QVector::new(dev, d)?,
            xa: QVector::new(dev, nh * hd)?,
            xf: QVector::new(dev, ff)?,
        };
        Ok(Self { model, cache, cos: dev.upload(&cos)?, sin: dev.upload(&sin)?, s, embedding: vec![0.0; d], context, len: 0 })
    }

    /// Tokens processed so far (the next token's position).
    pub fn len(&self) -> usize {
        self.len
    }

    /// Whether no token has been processed.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// The most positions the KV cache holds.
    pub fn context(&self) -> usize {
        self.context
    }

    /// Keeps at most the first `len` positions.
    pub fn truncate(&mut self, len: usize) {
        self.len = self.len.min(len);
    }

    /// Forgets every token.
    pub fn clear(&mut self) {
        self.len = 0;
    }

    /// Runs `token` at position [`GpuDecoder::len`] and returns its logits (`vocab_size`
    /// values; with a limited output vocabulary the others are `−∞`, as on the CPU).
    ///
    /// # Errors
    /// `Error::Config` if `token` is outside the embedding table or the cache is full;
    /// `Error::Driver` if the device fails. Nothing is changed on an argument error.
    pub fn forward(&mut self, token: u32) -> Result<Vec<f32>> {
        Ok(self.run(token, true)?.expect("logits were asked for"))
    }

    /// Runs `token` like [`GpuDecoder::forward`] but only stores its keys and values (prompt
    /// tokens before the last: no head, nothing read back).
    ///
    /// # Errors
    /// As [`GpuDecoder::forward`].
    pub fn advance(&mut self, token: u32) -> Result<()> {
        self.run(token, false).map(|_| ())
    }

    fn run(&mut self, token: u32, logits: bool) -> Result<Option<Vec<f32>>> {
        let (m, c) = (self.model, &self.model.config);
        if self.len == self.context {
            return Err(Error::Config(format!("GpuDecoder: the KV cache is full ({} positions)", self.context)));
        }
        m.embedding.row(token as usize, &mut self.embedding).map_err(|e| Error::Config(format!("GpuDecoder: token {token}: {e}")))?;
        self.s.x.copy_from_host(&self.embedding)?;
        for li in 0..m.layers.len() {
            self.layer(li)?;
        }
        self.len += 1;
        if !logits {
            return Ok(None);
        }
        let (k, s, d) = (&m.kernels, &self.s, c.hidden_size);
        k.rms.launch(per_row(1), &[s.x.arg(), m.norm.arg(), s.h.arg(), u32_of("width", d)?.into(), c.rms_norm_eps.into()])?;
        self.quantize(&s.h, &s.xd, d)?;
        m.matvec(&m.head, &s.xd.quants, &s.xd.scales, &s.logits)?;
        let kept = s.logits.download()?;
        Ok(Some(match &m.head_ids {
            None => kept,
            Some(ids) => {
                let mut out = vec![f32::NEG_INFINITY; c.vocab_size];
                for (&id, &v) in ids.iter().zip(&kept) {
                    out[id as usize] = v;
                }
                out
            }
        }))
    }

    fn quantize(&self, v: &DeviceBuffer<f32>, out: &QVector, len: usize) -> Result<()> {
        let blocks = len / BLOCK;
        self.model.kernels.quantize.launch(strided(blocks), &[v.arg(), out.quants.arg(), out.scales.arg(), u32_of("blocks", blocks)?.into()])
    }

    /// Layer `li` for the token at position `self.len`.
    fn layer(&self, li: usize) -> Result<()> {
        let (m, c, s) = (self.model, &self.model.config, &self.s);
        let (k, l, (keys, values)) = (&m.kernels, &m.layers[li], &self.cache[li]);
        let (d, hd, nh, nkv, ff, eps) = (c.hidden_size, c.head_dim, c.num_heads, c.num_kv_heads, c.intermediate_size, c.rms_norm_eps);
        let width = nkv * hd;
        let (pos, visible) = (self.len, self.len + 1);
        let du = u32_of("width", d)?;
        // attention
        k.rms.launch(per_row(1), &[s.x.arg(), l.input_norm.arg(), s.h.arg(), du.into(), eps.into()])?;
        self.quantize(&s.h, &s.xd, d)?;
        m.matvec(&l.q, &s.xd.quants, &s.xd.scales, &s.q)?;
        m.matvec(&l.k, &s.xd.quants, &s.xd.scales, &s.k)?;
        m.matvec(&l.v, &s.xd.quants, &s.xd.scales, &s.v)?;
        let hdu = u32_of("head_dim", hd)?;
        if let Some((qn, kn)) = &l.qk_norm {
            k.rms.launch(per_row(nh), &[s.q.arg(), qn.arg(), s.q.arg(), hdu.into(), eps.into()])?;
            k.rms.launch(per_row(nkv), &[s.k.arg(), kn.arg(), s.k.arg(), hdu.into(), eps.into()])?;
        }
        let posu = u32_of("position", pos)?;
        k.rope.launch(strided(nh * hd / 2), &[s.q.arg(), self.cos.arg(), self.sin.arg(), u32_of("heads", nh)?.into(), hdu.into(), hdu.into(), posu.into()])?;
        k.rope.launch(strided(nkv * hd / 2), &[s.k.arg(), self.cos.arg(), self.sin.arg(), u32_of("heads", nkv)?.into(), hdu.into(), hdu.into(), posu.into()])?;
        let wu = u32_of("width", width)?;
        k.store.launch(strided(width), &[s.k.arg(), s.v.arg(), keys.arg(), values.arg(), wu.into(), ((pos * width) as u64).into()])?;
        let (nhu, group, len, ctx) = (u32_of("heads", nh)?, u32_of("group", nh / nkv)?, u32_of("positions", visible)?, u32_of("context", self.context)?);
        let scale = 1.0 / (hd as f32).sqrt();
        k.scores.launch(strided(nh * visible), &[s.q.arg(), keys.arg(), s.scores.arg(), nhu.into(), group.into(), hdu.into(), wu.into(), len.into(), ctx.into(), scale.into(), 0u32.into()])?;
        k.softmax.launch(per_row(nh), &[s.scores.arg(), s.inv.arg(), len.into(), ctx.into()])?;
        k.values.launch(strided(nh * hd), &[s.scores.arg(), values.arg(), s.inv.arg(), s.attn.arg(), nhu.into(), group.into(), hdu.into(), wu.into(), len.into(), ctx.into(), 0u32.into()])?;
        self.quantize(&s.attn, &s.xa, nh * hd)?;
        m.matvec(&l.o, &s.xa.quants, &s.xa.scales, &s.proj)?;
        k.add.launch(strided(d), &[s.x.arg(), s.proj.arg(), du.into()])?;
        // feed-forward
        k.rms.launch(per_row(1), &[s.x.arg(), l.post_norm.arg(), s.h.arg(), du.into(), eps.into()])?;
        self.quantize(&s.h, &s.xd, d)?;
        m.matvec(&l.gate, &s.xd.quants, &s.xd.scales, &s.gate)?;
        m.matvec(&l.up, &s.xd.quants, &s.xd.scales, &s.up)?;
        let ffu = u32_of("intermediate size", ff)?;
        k.silu.launch(strided(ff), &[s.gate.arg(), s.up.arg(), s.act.arg(), ffu.into()])?;
        self.quantize(&s.act, &s.xf, ff)?;
        m.matvec(&l.down, &s.xf.quants, &s.xf.scales, &s.proj)?;
        k.add.launch(strided(d), &[s.x.arg(), s.proj.arg(), du.into()])
    }
}

/// `rustllm-gpu` loads this model: its engines are [`GpuDecoder`]s.
impl Model for GpuQwen3 {
    fn config(&self) -> &Qwen3Config {
        &self.config
    }

    fn engine(&self, context: usize) -> rust_llm::Result<Box<dyn rust_llm::session::Engine + '_>> {
        Ok(Box::new(GpuDecoder::new(self, context).map_err(to_llm)?))
    }
}

/// The prompt goes through token by token; only the last token runs the head.
impl rust_llm::session::Engine for GpuDecoder<'_> {
    fn forward(&mut self, tokens: &[u32]) -> rust_llm::Result<Vec<f32>> {
        let Some((&last, first)) = tokens.split_last() else {
            return Err(rust_llm::Error::Config("GpuDecoder: no tokens to run".into()));
        };
        if self.len + tokens.len() > self.context {
            return Err(rust_llm::Error::Config(format!("GpuDecoder: {} tokens do not fit: {} of {} positions are used", tokens.len(), self.len, self.context)));
        }
        if let Some(&bad) = tokens.iter().find(|&&t| t as usize >= self.model.config.vocab_size) {
            return Err(rust_llm::Error::Config(format!("token id {bad} is outside the embedding table ({})", self.model.config.vocab_size)));
        }
        for &t in first {
            GpuDecoder::advance(self, t).map_err(to_llm)?;
        }
        GpuDecoder::forward(self, last).map_err(to_llm)
    }

    fn truncate(&mut self, len: usize) -> usize {
        GpuDecoder::truncate(self, len);
        self.len
    }
}

/// A `rust_llm` error: argument errors stay `Config` (a chat reports them and goes on),
/// device errors become `Io` (they end the program).
pub(crate) fn to_llm(e: Error) -> rust_llm::Error {
    match e {
        Error::Config(m) => rust_llm::Error::Config(m),
        Error::Llm(e) => e,
        other => rust_llm::Error::Io(other.to_string()),
    }
}

/// The CUDA backend: models load as [`GpuQwen3`] on one device.
pub struct Gpu {
    dev: Device,
    label: String,
    graph: bool,
}

impl std::fmt::Debug for Gpu {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Gpu").field("device", &self.label).finish_non_exhaustive()
    }
}

impl Gpu {
    /// Opens CUDA device `ordinal`.
    ///
    /// # Errors
    /// `Error::Unavailable` without a driver or GPU; `Error::Driver`.
    pub fn new(ordinal: usize) -> Result<Self> {
        Self::with_engine(ordinal, EngineChoice::Default)
    }

    /// Opens CUDA device `ordinal` with models running as [`GpuQwen3`]/[`GpuDecoder`]
    /// (`EngineChoice::Default`) or as graphs ([`crate::graph::GpuGraph`], `EngineChoice::Graph`).
    ///
    /// # Errors
    /// As [`Gpu::new`].
    pub fn with_engine(ordinal: usize, engine: EngineChoice) -> Result<Self> {
        let dev = Device::new(ordinal)?;
        let graph = engine == EngineChoice::Graph;
        let label = format!("{} ({}, CUDA{})", dev.info().name, dev.info().sm(), if graph { ", graph engine" } else { "" });
        Ok(Self { dev, label, graph })
    }

    /// The device.
    pub fn device(&self) -> &Device {
        &self.dev
    }
}

impl Backend for Gpu {
    fn load<'a>(&'a self, file: &Rglm, adapter: Option<&Path>, vocab: Option<&Path>) -> rust_llm::Result<Box<dyn Model + 'a>> {
        if adapter.is_some() {
            return Err(rust_llm::Error::Config("LoRA adapters run only on the CPU: use rustllm for --adapter".into()));
        }
        let ids = vocab.map(OutputVocab::load_ids).transpose()?;
        // the families only the graph engine runs go to it without --engine graph
        if self.graph || Qwen3Config::from_rglm(file)?.architecture.graph_only() {
            return Ok(Box::new(crate::graph::GpuGraph::load(&self.dev, file, ids.as_deref()).map_err(to_llm)?));
        }
        Ok(Box::new(GpuQwen3::load(&self.dev, file, ids.as_deref()).map_err(to_llm)?))
    }

    fn describe(&self) -> String {
        self.label.clone()
    }
}

/// Help text of `rustllm-gpu` (the options are `rustllm`'s: `rustllm help`).
pub const USAGE: &str = "\
rustllm-gpu — runs Qwen3, Llama, Qwen3.5, Mistral, Gemma 3, Phi-3, Qwen3-MoE and Mixtral models on an NVIDIA GPU (CUDA)

USAGE:
  rustllm-gpu generate --model FILE.rglm --prompt TEXT [options]    options as `rustllm generate`
  rustllm-gpu chat --model FILE.rglm [options]                      options as `rustllm chat`
  rustllm-gpu eval --model FILE.rglm --file QUESTIONS.jsonl [options]   options as `rustllm eval`
  rustllm-gpu bench --model FILE.rglm [options]                     options as `rustllm bench`
  rustllm-gpu devices                                               list the CUDA devices
  rustllm-gpu help

--device N picks the GPU (default 0). --engine graph runs the model as a graph of operations
(SPEC §5i; same kernels and bits as the default decoder for Qwen3 and Llama). The default decoder
runs Qwen3 or Llama models whose layer matrices and output table are Q8 or Q4 (`rustllm convert
--dtype q8|q4`, mixed files too); Qwen3.5 needs --engine graph, and Mistral, Gemma 3, Phi-3, Qwen3-MoE and
Mixtral always run on the graph. LoRA adapters (--adapter) run only with `rustllm`. --vocab, --docs, --tools and
--draft work as in `rustllm` (a --draft-model runs on the CPU). --load works only in `rustllm`. The embedding table stays on
the host; everything else is read one tensor at a time and copied to the device.

Tokens go through one by one with the 8-bit products `rustllm` uses for generated tokens:
the logits equal that path's up to rounding.";

/// A parsed `rustllm-gpu` command line.
#[derive(Debug, Clone, PartialEq)]
pub struct Invocation {
    /// `Generate`, `Chat`, `Eval`, `Bench` or `Help`.
    pub command: Command,
    /// The CUDA device.
    pub device: usize,
    /// `rustllm-gpu devices`.
    pub list_devices: bool,
    /// `--engine default|graph`.
    pub engine: EngineChoice,
}

/// Parses arguments (without the program name): `--device N` anywhere, `devices`, the rest
/// as `rust_llm::cli::parse`.
///
/// # Errors
/// `Error::Llm` (`rust_llm::Error::Config`) for anything `rust_llm::cli::parse` rejects, a bad
/// or repeated `--device`, another command, or an `--adapter`.
pub fn parse(args: &[String]) -> Result<Invocation> {
    let config = |msg: String| Error::Llm(rust_llm::Error::Config(msg));
    if args.first().map(String::as_str) == Some("devices") {
        if args.len() > 1 {
            return Err(config("devices takes no options".into()));
        }
        return Ok(Invocation { command: Command::Help, device: 0, list_devices: true, engine: EngineChoice::Default });
    }
    let (args, engine) = rust_llm::cli::split_engine(args)?;
    let args = &args[..];
    let mut device = None;
    let mut rest = Vec::with_capacity(args.len());
    let mut it = args.iter();
    while let Some(a) = it.next() {
        if a == "--device" {
            let v = it.next().ok_or_else(|| config("--device needs a value".into()))?;
            let n = v.parse::<usize>().map_err(|_| config(format!("invalid value {v:?} for --device: give a device number from `rustllm-gpu devices`")))?;
            if device.replace(n).is_some() {
                return Err(config("--device given twice".into()));
            }
        } else {
            rest.push(a.clone());
        }
    }
    let command = rust_llm::cli::parse(&rest)?;
    let adapter = match &command {
        Command::Generate(a) => a.adapter.is_some(),
        Command::Chat(a) => a.adapter.is_some(),
        Command::Eval(a) => a.adapter.is_some(),
        Command::Bench(_) => false,
        Command::Help if device.is_none() => false,
        Command::Help => return Err(config("--device needs a command".into())),
        _ => return Err(config("rustllm-gpu generates, chats, evaluates and benchmarks; use rustllm for the other commands".into())),
    };
    if adapter {
        return Err(config("LoRA adapters run only on the CPU: use rustllm for --adapter".into()));
    }
    Ok(Invocation { command, device: device.unwrap_or(0), list_devices: false, engine })
}

/// Runs a parsed command, writing the text to `out`.
///
/// # Errors
/// `Error::Unavailable`/`Error::Driver` when the device cannot be opened; `Error::Llm` for
/// everything `rustllm` reports.
pub fn run(invocation: Invocation, out: &mut dyn Write) -> Result<()> {
    if invocation.list_devices {
        for i in 0..Device::count()? {
            let d = Device::new(i)?;
            let info = d.info();
            writeln!(out, "{i}: {} ({}, {:.1} GB)", info.name, info.sm(), info.total_memory as f64 / 1e9).map_err(|e| Error::Llm(e.into()))?;
        }
        return Ok(());
    }
    match invocation.command {
        command @ (Command::Generate(_) | Command::Chat(_) | Command::Eval(_) | Command::Bench(_)) => {
            let gpu = Gpu::with_engine(invocation.device, invocation.engine)?;
            Ok(rust_llm::cli::run_with(command, out, &gpu)?)
        }
        _ => {
            writeln!(out, "{USAGE}").map_err(|e| Error::Llm(e.into()))?;
            Ok(())
        }
    }
}
