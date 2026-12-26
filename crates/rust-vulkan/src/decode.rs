//! A Qwen3/Llama decoder on the device for generation: one token per call, every layer
//! recorded into one [`Commands`] batch, as `rust_llm::qwen3::Qwen3::forward`.

use rust_llm::qwen3::{read_matrix, read_vector, Architecture, Matrix, Qwen3, Qwen3Config};
use rust_llm::rglm::{Rglm, StoredDType};

use crate::error::{Error, Result};
use crate::kernel::{Commands, Kernel, KernelArg};
use crate::ops::{source, Ops, Q8Vector, Q8Weights, RopeTables, Q8_BLOCK};
use crate::Buffer;

const DECODE: &str = include_str!("kernels/decode.comp");

/// Invocations per workgroup of the attention kernels.
const GROUP: usize = 64;
/// Most workgroups of one attention dispatch (they stride over the work).
const MAX_GROUPS: usize = 1024;

/// One layer's weights on the device.
struct Layer {
    input_norm: Buffer<f32>,
    post_norm: Buffer<f32>,
    qk_norm: Option<(Buffer<f32>, Buffer<f32>)>,
    q: Q8Weights,
    k: Q8Weights,
    v: Q8Weights,
    o: Q8Weights,
    gate: Q8Weights,
    up: Q8Weights,
    down: Q8Weights,
}

/// The intermediate vectors of one token.
struct Scratch {
    x: Buffer<f32>,
    h: Buffer<f32>,
    q: Buffer<f32>,
    k: Buffer<f32>,
    v: Buffer<f32>,
    attn: Buffer<f32>,
    proj: Buffer<f32>,
    gate: Buffer<f32>,
    up: Buffer<f32>,
    act: Buffer<f32>,
    logits: Buffer<f32>,
    /// `[heads, context]`.
    scores: Buffer<f32>,
    /// `1 / Σ` per head.
    inv: Buffer<f32>,
    rstd: Buffer<f32>,
    rstd_q: Buffer<f32>,
    rstd_k: Buffer<f32>,
    /// The quantised inputs of the products: width `d`, `heads · head_dim`, `intermediate`.
    xd: Q8Vector,
    xa: Q8Vector,
    xf: Q8Vector,
}

/// The decoder's kernels beyond [`Ops`] (the graph executor's attention too).
pub(crate) struct Kernels {
    store: Kernel,
    scores: Kernel,
    softmax: Kernel,
    values: Kernel,
    /// For a bf16 cache (`ATTN_VALUES` then takes two columns an invocation).
    bf16: bool,
}

/// The sizes of one token's attention.
#[derive(Clone, Copy)]
pub(crate) struct AttentionShape {
    pub(crate) heads: usize,
    pub(crate) kv_heads: usize,
    pub(crate) head_dim: usize,
    /// The token's position (keys and values are stored there).
    pub(crate) position: usize,
    /// Positions the cache holds (the row length of `scores`).
    pub(crate) context: usize,
    pub(crate) scale: f32,
    /// Positions the query sees, itself included; `None`: all.
    pub(crate) window: Option<usize>,
}

/// The buffers of one token's attention: `q` (`heads · head_dim`), `k`, `v` (`kv_heads · head_dim`),
/// the cache (`[context, kv_heads · head_dim]` each: an f32 `Buffer<f32>`, or a bf16 `Buffer<u32>`
/// of half as many words for kernels made with `bf16`), `scores` (`[heads, context]`), `inv`
/// (`heads`) and the output (`heads · head_dim`).
pub(crate) struct AttentionBuffers<'a> {
    pub(crate) q: &'a Buffer<f32>,
    pub(crate) k: &'a Buffer<f32>,
    pub(crate) v: &'a Buffer<f32>,
    pub(crate) keys: KernelArg<'a>,
    pub(crate) values: KernelArg<'a>,
    pub(crate) scores: &'a Buffer<f32>,
    pub(crate) inv: &'a Buffer<f32>,
    pub(crate) out: &'a Buffer<f32>,
}

/// Records one token's attention: stores its key and value at `position`, then scores, softmax
/// and weighted values over the visible positions.
pub(crate) fn record_attention(cmd: &mut Commands, k: &Kernels, b: &AttentionBuffers<'_>, sh: AttentionShape) -> Result<()> {
    let AttentionShape { heads: nh, kv_heads: nkv, head_dim: hd, position: pos, context, scale, window } = sh;
    if !hd.is_multiple_of(4) {
        return Err(Error::Config(format!("attention: head_dim {hd} is not a multiple of 4")));
    }
    let width = nkv * hd;
    let first = window.map_or(0, |w| (pos + 1).saturating_sub(w));
    let visible = pos + 1 - first;
    let groups = |n: usize| [n.div_ceil(GROUP).clamp(1, MAX_GROUPS) as u32, 1, 1];
    let (n, offset, ctx) = (u32_of("width", width)?, u32_of("offset", pos * width)?, u32_of("context", context)?);
    cmd.dispatch(&k.store, groups(width), &[b.k.arg(), b.v.arg(), b.keys, b.values, n.into(), offset.into()])?;
    let dims = [u32_of("heads", nh)?, u32_of("group", nh / nkv)?, u32_of("head_dim", hd)?, n, u32_of("positions", visible)?, ctx];
    let first = u32_of("first", first)?;
    let mut args = vec![b.q.arg(), b.keys, b.scores.arg()];
    args.extend(dims.map(KernelArg::from));
    args.push(scale.into());
    args.push(first.into());
    let head_blocks = nkv * (nh / nkv).div_ceil(DECODE_HEADS);
    cmd.dispatch(&k.scores, groups(head_blocks * visible), &args)?;
    cmd.dispatch(&k.softmax, [nh.min(MAX_GROUPS) as u32, 1, 1], &[b.scores.arg(), b.inv.arg(), dims[0].into(), dims[4].into(), ctx.into()])?;
    let mut args = vec![b.scores.arg(), b.values, b.inv.arg(), b.out.arg()];
    args.extend(dims.map(KernelArg::from));
    args.push(first.into());
    cmd.dispatch(&k.values, groups(if k.bf16 { nh * hd / 2 } else { nh * hd }), &args)
}

/// Dispatches recorded before a token's first flush (`Commands::flush`) and between later
/// ones, as the graph engine's.
const FLUSH_FIRST: usize = 32;
const FLUSH_EVERY: usize = 128;
/// Heads of one key/value head that one `ATTN_SCORES` invocation multiplies by each key it reads.
const DECODE_HEADS: usize = 2;
/// Positions `ATTN_VALUES` loads ahead of its chain.
const DECODE_UNROLL: usize = 16;
/// Queries that one `ATTN_SCORES_ROWS` invocation multiplies by each key it reads.
const SCORE_QUERIES: usize = 4;
/// Keys that one `ATTN_SCORES_ROWS` invocation multiplies by each query it reads.
const SCORE_KEYS: usize = 2;
/// Queries that one `ATTN_VALUES_ROWS` invocation weighs each value it reads for.
const VALUE_QUERIES: usize = 4;

/// The attention kernels for several consecutive queries (the graph executor's prompt passes).
pub(crate) struct RowKernels {
    scores: Kernel,
    softmax: Kernel,
    values: Kernel,
}

impl RowKernels {
    pub(crate) fn new(ops: &Ops) -> Result<Self> {
        Self::new_with(ops, false)
    }

    /// For an f32 cache or (`bf16`) a bf16 cache, as [`Kernels::attention_with`].
    pub(crate) fn new_with(ops: &Ops, bf16: bool) -> Result<Self> {
        let compile = |name: &str, extra: &[(&str, &str)]| {
            let mut defines = vec![(name, "1"), ("WG", "64u")];
            defines.extend_from_slice(extra);
            if bf16 {
                defines.push(("KV_BF16", "1"));
            }
            let label = format!("decode.comp ({name}{})", if bf16 { ", KV_BF16" } else { "" });
            ops.device().compile(&source(DECODE), &label, &defines)
        };
        let (qb, qv) = (format!("{SCORE_QUERIES}u"), format!("{VALUE_QUERIES}u"));
        Ok(Self {
            scores: compile("ATTN_SCORES_ROWS", &[("QB", &qb), ("KB", &format!("{SCORE_KEYS}u"))])?,
            softmax: compile("ATTN_SOFTMAX_ROWS", &[("ROW_REDUCE", "1")])?,
            values: compile("ATTN_VALUES_ROWS", &[("QV", &qv)])?,
        })
    }
}

/// Records the attention of `rows` consecutive tokens at positions `position ..`: stores their
/// keys and values, then for each row the scores, softmax and weighted values over the positions
/// it sees (itself and those before it, within the window). `q`, `k`, `v` and `out` hold `rows`
/// rows; `scores` `rows · heads` rows of `context` values; `inv` `rows · heads` values. Every
/// row gets the bits [`record_attention`] gives that token on its own.
pub(crate) fn record_attention_rows(cmd: &mut Commands, k: &Kernels, rk: &RowKernels, b: &AttentionBuffers<'_>, sh: AttentionShape, rows: usize) -> Result<()> {
    let AttentionShape { heads: nh, kv_heads: nkv, head_dim: hd, position: pos, context, scale, window } = sh;
    if rows == 0 || pos + rows > context || window == Some(0) || !hd.is_multiple_of(4) {
        return Err(Error::Config(format!("attention: {rows} rows at position {pos} of {context} (window {window:?}, head_dim {hd}: a multiple of 4)")));
    }
    let width = nkv * hd;
    let last = pos + rows - 1;
    // key positions some row sees: from the first row's first to the last row
    let kmin = window.map_or(0, |w| (pos + 1).saturating_sub(w));
    let kcount = last + 1 - kmin;
    let groups = |n: usize| [n.div_ceil(GROUP).clamp(1, MAX_GROUPS) as u32, 1, 1];
    let n = u32_of("width", width)?;
    cmd.dispatch(&k.store, groups(rows * width), &[b.k.arg(), b.v.arg(), b.keys, b.values, u32_of("values", rows * width)?.into(), u32_of("offset", pos * width)?.into()])?;
    let (h, group, hdu, ctx) = (u32_of("heads", nh)?, u32_of("group", nh / nkv)?, u32_of("head_dim", hd)?, u32_of("context", context)?);
    let (p0, win, r) = (u32_of("position", pos)?, u32_of("window", window.unwrap_or(0))?, u32_of("rows", rows)?);
    let (km, kn) = (u32_of("first key", kmin)?, u32_of("keys", kcount)?);
    let queries = rows * (nh / nkv);
    let score_blocks = nkv * queries.div_ceil(SCORE_QUERIES);
    let args = [b.q.arg(), b.keys, b.scores.arg(), h.into(), group.into(), hdu.into(), n.into(), ctx.into(), scale.into(), p0.into(), win.into(), r.into(), km.into(), kn.into()];
    cmd.dispatch(&rk.scores, [kcount.div_ceil(GROUP * SCORE_KEYS).clamp(1, MAX_GROUPS) as u32, u32_of("score blocks", score_blocks)?, 1], &args)?;
    cmd.dispatch(&rk.softmax, [(rows * nh).min(MAX_GROUPS) as u32, 1, 1], &[b.scores.arg(), b.inv.arg(), h.into(), ctx.into(), p0.into(), win.into(), r.into()])?;
    let args = [b.scores.arg(), b.values, b.inv.arg(), b.out.arg(), h.into(), group.into(), hdu.into(), n.into(), ctx.into(), p0.into(), win.into(), r.into(), km.into(), kn.into()];
    cmd.dispatch(&rk.values, groups(nkv * queries.div_ceil(VALUE_QUERIES) * hd / 4), &args)
}

impl Kernels {
    /// Compiles them, and the [`Ops`] kernels a decoder dispatches, so that loading a model
    /// pays for them rather than its first token.
    pub(crate) fn new(ops: &Ops) -> Result<Self> {
        ops.compile_decoder()?;
        Self::attention(ops)
    }

    /// Compiles only the attention kernels, for an f32 cache.
    pub(crate) fn attention(ops: &Ops) -> Result<Self> {
        Self::attention_with(ops, false)
    }

    /// Compiles only the attention kernels, for an f32 cache or (`bf16`) a bf16 cache (two values
    /// a word, `Buffer<u32>`).
    pub(crate) fn attention_with(ops: &Ops, bf16: bool) -> Result<Self> {
        let (unroll, sg) = (format!("{DECODE_UNROLL}u"), format!("{DECODE_HEADS}u"));
        let compile = |name: &str, row: bool| {
            let mut defines = vec![(name, "1"), ("WG", "64u"), ("UNROLL", unroll.as_str()), ("SG", sg.as_str())];
            if row {
                defines.push(("ROW_REDUCE", "1"));
            }
            if bf16 {
                defines.push(("KV_BF16", "1"));
            }
            let label = format!("decode.comp ({name}{})", if bf16 { ", KV_BF16" } else { "" });
            ops.device().compile(&source(DECODE), &label, &defines)
        };
        Ok(Self { store: compile("KV_STORE", false)?, scores: compile("ATTN_SCORES", false)?, softmax: compile("ATTN_SOFTMAX", true)?, values: compile("ATTN_VALUES", false)?, bf16 })
    }
}

/// A Qwen3 or Llama model's weights on the device, for [`GpuDecoder`]s.
///
/// Every layer matrix and the output table must be `Q8_0` (a `--dtype q8` file). The
/// embedding table stays on the host (one row is read per token) in its stored type; with
/// tied embeddings the device holds the output table as well. [`GpuQwen3::load`] reads the
/// weights from an `.rglm` file one tensor at a time, so the host never holds more than the
/// embedding table and one matrix; [`GpuQwen3::from_model`] copies a loaded CPU model.
/// LoRA adapters, Qwen3.5 and partial rotary embeddings are not supported.
pub struct GpuQwen3<'o> {
    ops: &'o Ops,
    config: Qwen3Config,
    kernels: Kernels,
    layers: Vec<Layer>,
    norm: Buffer<f32>,
    head: Q8Weights,
    /// The token ids of the head's rows when the output vocabulary is limited.
    head_ids: Option<Vec<u32>>,
    embedding: Matrix,
    inv_freq: Vec<f64>,
}

impl std::fmt::Debug for GpuQwen3<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "GpuQwen3({} layers, {:?})", self.layers.len(), self.ops.device())
    }
}

/// A layer matrix on the device; only `Q8_0` is supported.
fn q8(ops: &Ops, what: &str, m: &Matrix) -> Result<Q8Weights> {
    match m {
        Matrix::Q8(m) => ops.q8_weights(m.quants(), m.scales(), m.rows(), m.cols()),
        _ => Err(not_q8(what)),
    }
}

fn not_q8(what: &str) -> Error {
    Error::Config(format!("GpuDecoder: {what} is not Q8_0 (convert the model with --dtype q8)"))
}

/// The rows `ids` of a row-major table with `width` values per row.
fn select_rows<T: Copy>(table: &[T], width: usize, ids: &[u32]) -> Vec<T> {
    ids.iter().flat_map(|&i| &table[i as usize * width..(i as usize + 1) * width]).copied().collect()
}

/// The `Q8_0` matrix `name` of `file` (`rows × cols`) on the device, only the rows `ids` if
/// given: read as bytes and tiled part by part, without an `i8` copy of the whole matrix.
fn q8_from_file(ops: &Ops, file: &Rglm, name: &str, rows: usize, cols: usize, ids: Option<&[u32]>) -> Result<Q8Weights> {
    let t = file.get(name).ok_or_else(|| rust_llm::Error::Config(format!("missing tensor {name}")))?;
    if t.shape != [rows, cols] {
        return Err(rust_llm::Error::Format(format!("tensor {name} has shape {:?}, expected [{rows}, {cols}]", t.shape)).into());
    }
    if t.dtype != StoredDType::Q8 {
        return Err(not_q8(name));
    }
    let bytes = file.read_bytes(name)?;
    let (q, s) = bytes.split_at(rows * cols);
    let scales: Vec<f32> = s.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
    match ids {
        None => ops.q8_weights_from_bytes(q, &scales, rows, cols),
        Some(ids) => ops.q8_weights_from_bytes(&select_rows(q, cols, ids), &select_rows(&scales, cols / Q8_BLOCK, ids), ids.len(), cols),
    }
}

/// The checks shared by both constructors.
fn check_config(c: &Qwen3Config) -> Result<()> {
    if c.architecture == Architecture::Qwen35 || c.delta_net.is_some() {
        return Err(Error::Config("GpuDecoder: Qwen3.5 hybrid models are not supported".into()));
    }
    if c.architecture.graph_only() {
        return Err(Error::Config(format!("GpuDecoder: {:?} models are not supported yet", c.architecture)));
    }
    if c.rotary_dim != c.head_dim {
        return Err(Error::Config("GpuDecoder: partial rotary embeddings are not supported".into()));
    }
    Ok(())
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

impl<'o> GpuQwen3<'o> {
    /// Loads the model of an `.rglm` file onto `ops`'s device, one tensor at a time, with
    /// the output vocabulary limited to `vocab` if given (as `Qwen3::set_output_vocab`).
    ///
    /// # Errors
    /// [`Error::Config`] if the model is a Qwen3.5 hybrid, has partial rotary embeddings or a
    /// layer matrix or output table that is not `Q8_0`, or `vocab` is empty or has an id
    /// outside the vocabulary; [`Error::Llm`] for a missing `config.json` or tensor, a
    /// tensor of the wrong shape, a corrupt file or a read error; [`Error::Compile`] or
    /// [`Error::Vulkan`] from compiling the kernels or allocating memory.
    pub fn load(ops: &'o Ops, file: &Rglm, vocab: Option<&[u32]>) -> Result<Self> {
        let config = Qwen3Config::from_rglm(file)?;
        let c = &config;
        check_config(c)?;
        let ids = vocab.map(|v| output_ids(v, c.vocab_size)).transpose()?;
        let (d, hd, ff) = (c.hidden_size, c.head_dim, c.intermediate_size);
        let prefix = c.tensor_prefix();
        let dev = ops.device();
        let vector = |name: &str, len: usize| -> Result<Buffer<f32>> { dev.upload(&read_vector(file, name, len)?) };
        let mut layers = Vec::with_capacity(c.num_layers);
        for i in 0..c.num_layers {
            let p = |s: &str| format!("{prefix}layers.{i}.{s}");
            let matrix = |s: &str, rows: usize, cols: usize| q8_from_file(ops, file, &p(s), rows, cols, None);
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
        let embedding = read_matrix(file, &format!("{prefix}embed_tokens.weight"), c.vocab_size, d)?;
        let head = if c.tie_word_embeddings {
            match (&embedding, &ids) {
                (Matrix::Q8(m), None) => ops.q8_weights(m.quants(), m.scales(), m.rows(), d)?,
                (Matrix::Q8(m), Some(ids)) => ops.q8_weights(&select_rows(m.quants(), d, ids), &select_rows(m.scales(), d / Q8_BLOCK, ids), ids.len(), d)?,
                _ => return Err(not_q8("the output table")),
            }
        } else {
            q8_from_file(ops, file, "lm_head.weight", c.vocab_size, d, ids.as_deref())?
        };
        Ok(Self {
            ops,
            kernels: Kernels::new(ops)?,
            layers,
            norm: vector(&format!("{prefix}norm.weight"), d)?,
            head,
            head_ids: ids,
            embedding,
            inv_freq: config.inv_freq(),
            config,
        })
    }

    /// Copies a CPU model's weights to `ops`'s device (its output vocabulary too). The host
    /// then holds the model twice: prefer [`GpuQwen3::load`].
    ///
    /// # Errors
    /// [`Error::Config`] if the model has a LoRA adapter, or as [`GpuQwen3::load`].
    pub fn from_model(ops: &'o Ops, model: &Qwen3) -> Result<Self> {
        let c = model.config();
        if model.has_adapter() {
            return Err(Error::Config("GpuDecoder: LoRA adapters are not supported".into()));
        }
        check_config(c)?;
        let dev = ops.device();
        let mut layers = Vec::with_capacity(c.num_layers);
        for i in 0..c.num_layers {
            let a = model.attention_layer(i).ok_or_else(|| Error::Config(format!("GpuDecoder: layer {i} is not a softmax-attention layer of a Qwen3 or Llama model")))?;
            let name = |m: &str| format!("layer {i} {m}");
            layers.push(Layer {
                input_norm: dev.upload(a.input_norm)?,
                post_norm: dev.upload(a.post_norm)?,
                qk_norm: match a.qk_norm {
                    Some((qn, kn)) => Some((dev.upload(qn)?, dev.upload(kn)?)),
                    None => None,
                },
                q: q8(ops, &name("q"), a.q)?,
                k: q8(ops, &name("k"), a.k)?,
                v: q8(ops, &name("v"), a.v)?,
                o: q8(ops, &name("o"), a.o)?,
                gate: q8(ops, &name("gate"), a.gate)?,
                up: q8(ops, &name("up"), a.up)?,
                down: q8(ops, &name("down"), a.down)?,
            });
        }
        let (head, ids) = model.output_head();
        Ok(Self {
            ops,
            config: c.clone(),
            kernels: Kernels::new(ops)?,
            layers,
            norm: dev.upload(model.final_norm())?,
            head: q8(ops, "the output table", head)?,
            head_ids: ids.map(<[u32]>::to_vec),
            embedding: model.embedding().clone(),
            inv_freq: model.inv_freq().to_vec(),
        })
    }

    /// The model's configuration.
    pub fn config(&self) -> &Qwen3Config {
        &self.config
    }

    /// The kernels' device.
    pub fn ops(&self) -> &'o Ops {
        self.ops
    }

    /// Device memory of the weights, in bytes.
    pub fn device_bytes(&self) -> usize {
        let norms = |l: &Layer| 4 * (l.input_norm.len() + l.post_norm.len() + l.qk_norm.as_ref().map_or(0, |(q, k)| q.len() + k.len()));
        let layers: usize = self.layers.iter().map(|l| norms(l) + [&l.q, &l.k, &l.v, &l.o, &l.gate, &l.up, &l.down].iter().map(|m| m.bytes()).sum::<usize>()).sum();
        layers + 4 * self.norm.len() + self.head.bytes()
    }
}

/// A [`GpuQwen3`] with its KV cache: [`GpuDecoder::forward`] runs one token and returns its
/// logits, as `Qwen3::forward` with a one-token slice.
///
/// The products give the CPU's bits for the same quantised inputs ([`Ops::q8_matvec`]);
/// RMSNorm, the activation quantisation, the softmax and SiLU use the device's division,
/// square root and `exp`, so the logits agree with the CPU's to about 1e-4 relative, not bit
/// for bit. The KV cache is `f32`, allocated for `context` positions up front:
/// `2 · layers · context · kv_heads · head_dim · 4` bytes.
pub struct GpuDecoder<'m> {
    model: &'m GpuQwen3<'m>,
    /// Keys and values per layer, `[context, kv_heads · head_dim]` each.
    cache: Vec<(Buffer<f32>, Buffer<f32>)>,
    rope: RopeTables,
    s: Scratch,
    embedding: Vec<f32>,
    context: usize,
    len: usize,
}

impl std::fmt::Debug for GpuDecoder<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "GpuDecoder({} layers, {}/{} positions, {:?})", self.cache.len(), self.len, self.context, self.model.ops.device())
    }
}

fn u32_of(what: &str, v: usize) -> Result<u32> {
    u32::try_from(v).map_err(|_| Error::Config(format!("GpuDecoder: {what} {v} exceeds u32")))
}

impl<'m> GpuDecoder<'m> {
    /// A decoder for `model` with a KV cache for `context` positions.
    ///
    /// # Errors
    /// [`Error::Config`] if `context` is 0 or exceeds `max_position_embeddings`;
    /// [`Error::Vulkan`] from allocating memory.
    pub fn new(model: &'m GpuQwen3<'m>, context: usize) -> Result<Self> {
        let (c, ops) = (&model.config, model.ops);
        if context == 0 || context > c.max_position_embeddings {
            return Err(Error::Config(format!("GpuDecoder: a context of {context} positions (the model allows {})", c.max_position_embeddings)));
        }
        let (d, hd, nh, nkv, ff) = (c.hidden_size, c.head_dim, c.num_heads, c.num_kv_heads, c.intermediate_size);
        let dev = ops.device();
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
        let rope = ops.rope_tables(&cos, &sin, half)?;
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
            logits: alloc(model.head.rows())?,
            scores: alloc(nh.checked_mul(context).ok_or_else(|| Error::Config("GpuDecoder: the context is too large".into()))?)?,
            inv: alloc(nh)?,
            rstd: alloc(1)?,
            rstd_q: alloc(nh)?,
            rstd_k: alloc(nkv)?,
            xd: ops.q8_vector(d)?,
            xa: ops.q8_vector(nh * hd)?,
            xf: ops.q8_vector(ff)?,
        };
        Ok(Self { model, cache, rope, s, embedding: vec![0.0; d], context, len: 0 })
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

    /// Keeps at most the first `len` positions; the next token goes to position
    /// `min(len, self.len())`.
    pub fn truncate(&mut self, len: usize) {
        self.len = self.len.min(len);
    }

    /// Forgets every token (a new conversation).
    pub fn clear(&mut self) {
        self.len = 0;
    }

    /// Runs `token` at position [`GpuDecoder::len`] through the model, stores its keys and
    /// values, and returns its logits (`vocab_size` values; with a limited output vocabulary
    /// the other logits are `−∞`, as on the CPU).
    ///
    /// # Errors
    /// [`Error::Config`] if `token` is outside the embedding table or the KV cache is full;
    /// [`Error::Vulkan`] if the device fails. Nothing is changed on error.
    pub fn forward(&mut self, token: u32) -> Result<Vec<f32>> {
        Ok(self.run(token, true)?.expect("logits were asked for"))
    }

    /// Runs `token` like [`GpuDecoder::forward`] but only stores its keys and values: the
    /// output head is not run and nothing is read back (prompt tokens before the last).
    /// The cache gets the same bits as from `forward`.
    ///
    /// # Errors
    /// As [`GpuDecoder::forward`].
    pub fn advance(&mut self, token: u32) -> Result<()> {
        self.run(token, false).map(|_| ())
    }

    /// One token through every layer; with `logits`, also the final norm and the head.
    fn run(&mut self, token: u32, logits: bool) -> Result<Option<Vec<f32>>> {
        let (m, c) = (self.model, &self.model.config);
        if self.len == self.context {
            return Err(Error::Config(format!("GpuDecoder: the KV cache is full ({} positions)", self.context)));
        }
        m.embedding.row(token as usize, &mut self.embedding).map_err(|e| Error::Config(format!("GpuDecoder: token {token}: {e}")))?;
        self.s.x.copy_from_host(&self.embedding)?;
        let mut cmd = m.ops.device().commands()?;
        let mut next_flush = FLUSH_FIRST;
        for (layer, cache) in m.layers.iter().zip(&self.cache) {
            self.record_layer(&mut cmd, layer, cache)?;
            // start the GPU on the recorded layers while the host records the rest
            if cmd.len() >= next_flush {
                cmd.flush()?;
                next_flush = cmd.len() + FLUSH_EVERY;
            }
        }
        let (ops, s) = (m.ops, &self.s);
        if !logits {
            cmd.submit()?;
            self.len += 1;
            return Ok(None);
        }
        ops.rms_norm_inference(&mut cmd, &s.x, &m.norm, &s.h, &s.rstd, 1, c.rms_norm_eps)?;
        ops.q8_quantize(&mut cmd, &s.h, &s.xd)?;
        ops.q8_matvec(&mut cmd, &m.head, &s.xd, &s.logits)?;
        cmd.submit()?;
        let kept = s.logits.download()?;
        self.len += 1;
        Ok(Some(match &m.head_ids {
            None => kept,
            Some(ids) => {
                let mut logits = vec![f32::NEG_INFINITY; c.vocab_size];
                for (&id, &v) in ids.iter().zip(&kept) {
                    logits[id as usize] = v;
                }
                logits
            }
        }))
    }

    /// Records one layer for the token at position `self.len`.
    fn record_layer(&self, cmd: &mut Commands, l: &Layer, (keys, values): &(Buffer<f32>, Buffer<f32>)) -> Result<()> {
        let c = &self.model.config;
        let (ops, s, eps) = (self.model.ops, &self.s, c.rms_norm_eps);
        let (hd, nh, nkv) = (c.head_dim, c.num_heads, c.num_kv_heads);
        let pos = self.len;
        // attention
        ops.rms_norm_inference(cmd, &s.x, &l.input_norm, &s.h, &s.rstd, 1, eps)?;
        ops.q8_quantize(cmd, &s.h, &s.xd)?;
        ops.q8_matvec(cmd, &l.q, &s.xd, &s.q)?;
        ops.q8_matvec(cmd, &l.k, &s.xd, &s.k)?;
        ops.q8_matvec(cmd, &l.v, &s.xd, &s.v)?;
        if let Some((qn, kn)) = &l.qk_norm {
            ops.rms_norm_inference(cmd, &s.q, qn, &s.q, &s.rstd_q, nh, eps)?;
            ops.rms_norm_inference(cmd, &s.k, kn, &s.k, &s.rstd_k, nkv, eps)?;
        }
        ops.rope(cmd, &s.q, &self.rope, [1, 1, nh, hd], pos, false)?;
        ops.rope(cmd, &s.k, &self.rope, [1, 1, nkv, hd], pos, false)?;
        let shape = AttentionShape { heads: nh, kv_heads: nkv, head_dim: hd, position: pos, context: self.context, scale: 1.0 / (hd as f32).sqrt(), window: None };
        let bufs = AttentionBuffers { q: &s.q, k: &s.k, v: &s.v, keys: keys.arg(), values: values.arg(), scores: &s.scores, inv: &s.inv, out: &s.attn };
        record_attention(cmd, &self.model.kernels, &bufs, shape)?;
        ops.q8_quantize(cmd, &s.attn, &s.xa)?;
        ops.q8_matvec(cmd, &l.o, &s.xa, &s.proj)?;
        ops.add_assign(cmd, &s.x, &s.proj)?;
        // feed-forward
        ops.rms_norm_inference(cmd, &s.x, &l.post_norm, &s.h, &s.rstd, 1, eps)?;
        ops.q8_quantize(cmd, &s.h, &s.xd)?;
        ops.q8_matvec(cmd, &l.gate, &s.xd, &s.gate)?;
        ops.q8_matvec(cmd, &l.up, &s.xd, &s.up)?;
        ops.silu_mul(cmd, &s.gate, &s.up, &s.act)?;
        ops.q8_quantize(cmd, &s.act, &s.xf)?;
        ops.q8_matvec(cmd, &l.down, &s.xf, &s.proj)?;
        ops.add_assign(cmd, &s.x, &s.proj)
    }
}

/// `rustllm-vk` loads this model: its engines are [`GpuDecoder`]s.
impl rust_llm::session::Model for GpuQwen3<'_> {
    fn config(&self) -> &Qwen3Config {
        &self.config
    }

    fn engine(&self, context: usize) -> rust_llm::Result<Box<dyn rust_llm::session::Engine + '_>> {
        Ok(Box::new(GpuDecoder::new(self, context).map_err(to_llm)?))
    }

    fn set_kv_precision(&mut self, precision: rust_llm::qwen3::KvPrecision) -> rust_llm::Result<()> {
        match precision {
            rust_llm::qwen3::KvPrecision::F32 => Ok(()),
            other => Err(rust_llm::Error::Config(format!("the GPU decoder keeps an f32 KV cache; a {other:?} cache runs on the graph engine (--engine graph)"))),
        }
    }
}

/// `generate` and `chat` of `rustllm-vk` run on this engine. Tokens go through one by one (no
/// batched prompt yet). Errors become `rust_llm` errors: argument errors stay
/// [`rust_llm::Error::Config`] (a chat reports them and goes on), device errors become
/// [`rust_llm::Error::Io`] (they end the program).
impl rust_llm::session::Engine for GpuDecoder<'_> {
    fn forward(&mut self, tokens: &[u32]) -> rust_llm::Result<Vec<f32>> {
        let Some((&last, first)) = tokens.split_last() else {
            return Err(rust_llm::Error::Config("GpuDecoder: no tokens to run".into()));
        };
        if self.len + tokens.len() > self.context {
            return Err(rust_llm::Error::Config(format!(
                "GpuDecoder: {} tokens do not fit: {} of {} positions are used",
                tokens.len(),
                self.len,
                self.context
            )));
        }
        let llm = to_llm;
        // tokens before the last need only their keys and values: no head, no read-back
        for &t in first {
            GpuDecoder::advance(self, t).map_err(llm)?;
        }
        GpuDecoder::forward(self, last).map_err(llm)
    }

    fn truncate(&mut self, len: usize) -> usize {
        GpuDecoder::truncate(self, len);
        self.len
    }
}

/// A `rust_llm` error for `e`: argument errors stay [`rust_llm::Error::Config`], everything
/// else (device failures, Vulkan unavailable) becomes [`rust_llm::Error::Io`].
pub(crate) fn to_llm(e: Error) -> rust_llm::Error {
    match e {
        Error::Config(m) => rust_llm::Error::Config(m),
        Error::Llm(e) => e,
        other => rust_llm::Error::Io(other.to_string()),
    }
}
