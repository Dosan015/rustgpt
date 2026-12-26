//! The CUDA executor of rust-llm's graph engine (SPEC §5i, stages E2–E3): a `rust_llm::graph::Graph`
//! run on the device, one token per step, with the decoder's kernels (`kernels/llm.cu`). Every
//! operation is the launch [`crate::llm::GpuDecoder`] makes for it, in the same order, so a Qwen3
//! or Llama graph gives the decoder's logits bit for bit (`tests/graph_test.rs`); a new
//! architecture needs only a graph builder in rust-llm, plus kernels for any new operation.
//! Qwen3.5's operations (E3: DeltaNet's convolution and delta rule, gated RMSNorm, the output gate)
//! follow the CPU's arithmetic order; their `exp`/`log1p` are the device's, so they are compared
//! with the CPU to a tolerance. Recurrent states are saved after every call with several tokens
//! and truncation returns to them, as `rust_llm::qwen3::KvCache` does.

use rust_llm::graph::{Graph, GraphModel, Op, Weight};
use rust_llm::qwen3::{Matrix, Qwen3Config};
use rust_llm::rglm::Rglm;
use rust_llm::session::{Engine, Model};

use crate::llm::{float_matvec, matmul, matvec, per_row, strided, to_llm, u32_of, Kernels, QMatrix, QVector};
use crate::LaunchConfig;
use crate::{Device, DeviceBuffer, Error, Result};

/// Values per quantisation block.
const BLOCK: usize = 32;

/// A graph's weights on the device: matrices (`Q8_0`/`Q4_0`) and vectors by weight id; the
/// embedding tables stay on the host (one row is read per token).
pub struct GpuGraph {
    dev: Device,
    kernels: Kernels,
    config: Qwen3Config,
    graph: Graph,
    matrices: Vec<Option<QMatrix>>,
    vectors: Vec<Option<DeviceBuffer<f32>>>,
    /// Host tables of the `Embed` nodes, by weight id.
    tables: Vec<Option<Matrix>>,
    /// Key/value widths of the caches, in cache order.
    widths: Vec<usize>,
}

impl std::fmt::Debug for GpuGraph {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "GpuGraph({} nodes on {})", self.graph.nodes.len(), self.dev.info().name)
    }
}

impl GpuGraph {
    /// Loads a model's graph (see `rust_llm::graph::Graph::load`) onto `dev`.
    ///
    /// # Errors
    /// As [`GpuGraph::new`], and rust-llm's errors for the file (`Error::Llm`).
    pub fn load(dev: &Device, file: &Rglm, vocab: Option<&[u32]>) -> Result<Self> {
        Self::new(dev, GraphModel::load(file, vocab)?)
    }

    /// Copies a graph's weights to `dev` (the host keeps only the embedding tables) and
    /// compiles the kernels.
    ///
    /// # Errors
    /// `Error::Config` for an odd rotary width or a head count that does not divide;
    /// `Error::Compile`/`Error::Driver` from the device. Matrices may be `Q8_0`, `Q4_0`, bf16 or
    /// `f32` (the last two read an `f32` input, as on the CPU).
    pub fn new(dev: &Device, model: GraphModel) -> Result<Self> {
        let config = model.config().clone();
        let mut graph = model.graph;
        let n = graph.weights.len();
        let (mut matrices, mut vectors, mut tables) = ((0..n).map(|_| None).collect::<Vec<_>>(), (0..n).map(|_| None).collect::<Vec<_>>(), (0..n).map(|_| None).collect::<Vec<_>>());
        let mut widths = vec![0; graph.caches];
        let mut embedded = vec![false; n];
        for node in &graph.nodes {
            match &node.op {
                Op::Embed { table } => embedded[*table] = true,
                Op::Rope { head_dim, rotary, .. } if rotary % 2 != 0 || rotary > head_dim || node.width % head_dim != 0 => {
                    return Err(Error::Config(format!("GpuGraph: rotary width {rotary} of heads of {head_dim}")));
                }
                Op::Attention { heads, kv_heads, head_dim, cache, .. } => {
                    if *head_dim == 0 || *head_dim > 1024 {
                        return Err(Error::Config(format!("GpuGraph: heads of {head_dim} values (1 ..= 1024)")));
                    }
                    if *kv_heads == 0 || heads % kv_heads != 0 {
                        return Err(Error::Config(format!("GpuGraph: {heads} query heads over {kv_heads} key/value heads")));
                    }
                    widths[*cache] = kv_heads * head_dim;
                }
                _ => {}
            }
        }
        for (id, w) in graph.weights.iter().enumerate() {
            let used_by_matmul = graph.nodes.iter().any(|n| match &n.op {
                Op::MatMul { w, .. } => *w == id,
                Op::Moe { router, experts, .. } => *router == id || experts.iter().any(|e| e.contains(&id)),
                _ => false,
            });
            match w {
                Weight::Matrix(m) => {
                    if used_by_matmul {
                        matrices[id] = Some(QMatrix::from_matrix(dev, &format!("weight {id}"), m)?);
                    }
                }
                Weight::Vector(v) => vectors[id] = Some(dev.upload(v)?),
            }
        }
        // keep only the embedding tables on the host
        for (id, w) in graph.weights.iter_mut().enumerate() {
            let w = std::mem::replace(w, Weight::Vector(Vec::new()));
            if let (Weight::Matrix(m), true) = (w, embedded[id]) {
                tables[id] = Some(m);
            }
        }
        Ok(Self { kernels: Kernels::new(dev)?, dev: dev.clone(), config, graph, matrices, vectors, tables, widths })
    }

    /// Device memory of the weights, in bytes.
    pub fn device_bytes(&self) -> usize {
        self.matrices.iter().flatten().map(QMatrix::bytes).sum::<usize>() + self.vectors.iter().flatten().map(|v| 4 * v.len()).sum::<usize>()
    }

    fn matrix(&self, w: usize) -> &QMatrix {
        self.matrices[w].as_ref().expect("uploaded for its MatMul or Moe")
    }

    fn vector(&self, w: usize) -> &DeviceBuffer<f32> {
        self.vectors[w].as_ref().expect("a vector weight")
    }
}

/// Prompt tokens run in one pass (SPEC §5i E5), fewer if the attention scores of that many
/// queries over the whole context would exceed 2²⁶ values.
pub const PREFILL_CHUNK: usize = 128;
/// The most attention scores (`f32`) a pass keeps: `tokens × heads × context`.
const MAX_SCORES: usize = 1 << 26;

/// One conversation on a [`GpuGraph`]: node values in a pool of buffers (a buffer is reused once
/// its node's last reader has run), the quantised copy of the value products read, the KV caches
/// and the RoPE tables. A call with several tokens runs them in passes of up to
/// [`GpuGraphEngine::chunk`] rows; every token keeps the arithmetic of a one-token step, so the
/// logits and caches equal those of feeding the tokens one by one, bit for bit.
pub struct GpuGraphEngine<'g> {
    g: &'g GpuGraph,
    /// The pool buffer holding each node's value.
    slot: Vec<usize>,
    pool: Vec<DeviceBuffer<f32>>,
    /// Whether a node holds one row whatever the pass (it follows a `LastRow`).
    single: Vec<bool>,
    /// 8-bit copy of a product input, and the node it currently holds (reset every pass).
    quantised: Option<QVector>,
    quantised_of: Option<usize>,
    caches: Vec<(DeviceBuffer<f32>, DeviceBuffer<f32>)>,
    cos: DeviceBuffer<f32>,
    sin: DeviceBuffer<f32>,
    /// `[chunk, heads, context]` scores and `[chunk, heads]` inverse sums.
    scores: DeviceBuffer<f32>,
    inv: DeviceBuffer<f32>,
    /// Recurrent state slots (DeltaNet), zero at the start.
    states: Vec<DeviceBuffer<f32>>,
    /// States saved after calls with several tokens: (length, copies).
    saved: Vec<(usize, Vec<DeviceBuffer<f32>>)>,
    /// The delta rule's normalised q|k and per-head scalars (sized for the widest layer).
    delta_qk: DeviceBuffer<f32>,
    delta_beta: DeviceBuffer<f32>,
    delta_decay: DeviceBuffer<f32>,
    /// Mixture-of-experts scratch (none without `Op::Moe`).
    moe: Option<MoeScratch>,
    row: Vec<f32>,
    context: usize,
    chunk: usize,
    len: usize,
}

/// The buffers of `Op::Moe`, sized for the widest layer and a pass of `chunk` rows: router logits,
/// one expert's gathered rows, gate/up/activation and output rows, the 8-bit copy of a product
/// input, and the routing tables (rows grouped by expert, their weights).
struct MoeScratch {
    logits: DeviceBuffer<f32>,
    x: DeviceBuffer<f32>,
    gate: DeviceBuffer<f32>,
    up: DeviceBuffer<f32>,
    act: DeviceBuffer<f32>,
    y: DeviceBuffer<f32>,
    q: QVector,
    idx: DeviceBuffer<u32>,
    weights: DeviceBuffer<f32>,
    host_logits: Vec<f32>,
}

/// `out = m · x` for `rows` rows: quantised matrices through `q` (8-bit copy of `x`), float ones
/// on `x` itself.
fn product(k: &Kernels, m: &QMatrix, x: &DeviceBuffer<f32>, rows: usize, out: &DeviceBuffer<f32>, q: &QVector) -> Result<()> {
    if !m.quantised() {
        return float_matvec(k, m, x, out, rows);
    }
    let blocks = rows * m.cols / BLOCK;
    k.quantize.launch(strided(blocks), &[x.arg(), q.quants.arg(), q.scales.arg(), u32_of("blocks", blocks)?.into()])?;
    if rows == 1 { matvec(k, m, &q.quants, &q.scales, out) } else { matmul(k, m, &q.quants, &q.scales, out, rows) }
}

/// Queries per thread of the multi-token attention scores (`SC_TOK` in `llm.cu`).
const SCORE_TOKENS: usize = 4;
/// Queries per block of the multi-token weighted values (`AV_TOK`).
const VALUE_TOKENS: usize = 16;

/// States kept for truncation, as `KvCache` keeps them.
const SAVED_STATES: usize = 2;

impl std::fmt::Debug for GpuGraphEngine<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "GpuGraphEngine({}/{} positions)", self.len, self.context)
    }
}

/// A launch of `blocks` blocks of 256 threads (clamped as [`strided`]) for each of `rows` rows.
fn rows_launch(n: usize, rows: usize) -> Result<LaunchConfig> {
    let mut cfg = strided(n);
    cfg.grid[1] = u32_of("rows", rows)?;
    Ok(cfg)
}

/// Copies `values` `f32`s from `src` at element `from` to `dst` at element `to`.
fn copy_values(dst: &DeviceBuffer<f32>, to: usize, src: &DeviceBuffer<f32>, from: usize, values: usize) -> Result<()> {
    dst.mem().copy_from(4 * to, src.mem(), 4 * from, 4 * values)
}

impl<'g> GpuGraphEngine<'g> {
    /// An engine with KV caches for `context` positions.
    ///
    /// # Errors
    /// `Error::Config` if `context` is 0 or beyond the model's limit; `Error::Driver`.
    pub fn new(g: &'g GpuGraph, context: usize) -> Result<Self> {
        let (graph, dev) = (&g.graph, &g.dev);
        if context == 0 || context > graph.max_positions {
            return Err(Error::Config(format!("GpuGraph: a context of {context} positions (the model allows {})", graph.max_positions)));
        }
        let nodes = &graph.nodes;
        let (mut most_heads, mut most_qk, mut most_v, mut most_quantised) = (1, 1, 1, 0);
        let mut moe_dims: Option<(usize, usize, usize, usize)> = None;
        let mut single = vec![false; nodes.len()];
        for (i, node) in nodes.iter().enumerate() {
            let inputs = node.op.inputs();
            single[i] = matches!(node.op, Op::LastRow { .. }) || (!inputs.is_empty() && inputs.iter().all(|&x| single[x]));
            if let Op::MatMul { x, w } = node.op {
                if g.matrix(w).quantised() {
                    let w = nodes[x].width;
                    if w % BLOCK != 0 {
                        return Err(Error::Config(format!("GpuGraph: a product's input of width {w} is not a multiple of {BLOCK}")));
                    }
                    most_quantised = most_quantised.max(w);
                }
            }
            if let Op::Attention { heads, .. } = node.op {
                most_heads = most_heads.max(heads);
            }
            if let Op::Moe { x, router, experts, top_k, .. } = &node.op {
                let d = nodes[*x].width;
                let es = experts.first().map_or(0, |e| g.matrix(e[0]).rows);
                for m in experts.iter().flatten().chain(std::iter::once(router)).map(|&w| g.matrix(w)) {
                    if m.quantised() && m.cols % BLOCK != 0 {
                        return Err(Error::Config(format!("GpuGraph: a quantised expert matrix of width {} (a multiple of {BLOCK})", m.cols)));
                    }
                }
                moe_dims = Some(moe_dims.map_or((experts.len(), d, es, *top_k), |(e, dd, ee, kk): (usize, usize, usize, usize)| (e.max(experts.len()), dd.max(d), ee.max(es), kk.max(*top_k))));
            }
            if let Op::DeltaRule { sizes, .. } = node.op {
                if sizes.key_heads == 0 || sizes.value_heads % sizes.key_heads != 0 || sizes.value_dim > 1024 {
                    return Err(Error::Config(format!("GpuGraph: DeltaNet heads {sizes:?}")));
                }
                most_qk = most_qk.max(2 * sizes.key_heads * sizes.key_dim);
                most_v = most_v.max(sizes.value_heads);
            }
        }
        let chunk = PREFILL_CHUNK.min(context).min((MAX_SCORES / (most_heads * context)).max(1));
        // buffers by liveness: a node's buffer is free once every reader has run (never while
        // the node itself runs: its inputs are still live), and the graph's output is kept
        let mut last_use: Vec<usize> = (0..nodes.len()).collect();
        for (i, node) in nodes.iter().enumerate() {
            for x in node.op.inputs() {
                last_use[x] = i;
            }
        }
        if let Some(l) = last_use.last_mut() {
            *l = usize::MAX;
        }
        let mut by_end: Vec<Vec<usize>> = vec![Vec::new(); nodes.len() + 1];
        let (mut slot, mut sizes, mut free): (Vec<usize>, Vec<usize>, Vec<usize>) = (Vec::with_capacity(nodes.len()), Vec::new(), Vec::new());
        for (i, node) in nodes.iter().enumerate() {
            free.extend(by_end[i].drain(..).map(|n| slot[n]));
            let need = node.width * if single[i] { 1 } else { chunk };
            let best = free.iter().enumerate().filter(|&(_, &b)| sizes[b] >= need).min_by_key(|&(_, &b)| sizes[b]).map(|(at, _)| at);
            let b = match best {
                Some(at) => free.swap_remove(at),
                None => {
                    sizes.push(need);
                    sizes.len() - 1
                }
            };
            slot.push(b);
            if last_use[i] != usize::MAX {
                by_end[last_use[i] + 1].push(i);
            }
        }
        let pool = sizes.iter().map(|&n| dev.alloc::<f32>(n)).collect::<Result<Vec<_>>>()?;
        let caches = g.widths.iter().map(|&w| Ok((dev.alloc(context * w)?, dev.alloc(context * w)?))).collect::<Result<Vec<_>>>()?;
        // the CPU's angles: (p · inv_freq) in f64, then sin/cos rounded to f32; table t's
        // position p is row t · context + p
        let half = graph.rope_tables.first().map_or(0, Vec::len).max(1);
        if graph.rope_tables.iter().any(|t| t.len().max(1) != half) {
            return Err(Error::Config("GpuGraph: RoPE tables of different widths".into()));
        }
        let rows = context * graph.rope_tables.len().max(1);
        let (mut cos, mut sin) = (Vec::with_capacity(rows * half), Vec::with_capacity(rows * half));
        for table in &graph.rope_tables {
            for p in 0..context {
                for &f in table {
                    let (s, c) = (p as f64 * f).sin_cos();
                    cos.push(c as f32);
                    sin.push(s as f32);
                }
            }
        }
        cos.resize(rows * half, 0.0);
        sin.resize(rows * half, 0.0);
        let mut engine = Self {
            g,
            slot,
            pool,
            single,
            quantised: if most_quantised > 0 { Some(QVector::new(dev, chunk * most_quantised)?) } else { None },
            quantised_of: None,
            caches,
            cos: dev.upload(&cos)?,
            sin: dev.upload(&sin)?,
            scores: dev.alloc(chunk * most_heads * context)?,
            inv: dev.alloc(chunk * most_heads)?,
            states: graph.states.iter().map(|&n| dev.alloc(n.max(1))).collect::<Result<Vec<_>>>()?,
            saved: Vec::new(),
            delta_qk: dev.alloc(most_qk)?,
            delta_beta: dev.alloc(most_v)?,
            delta_decay: dev.alloc(most_v)?,
            moe: match moe_dims {
                Some((e, d, es, k)) => Some(MoeScratch {
                    logits: dev.alloc(chunk * e)?,
                    x: dev.alloc(chunk * d)?,
                    gate: dev.alloc(chunk * es)?,
                    up: dev.alloc(chunk * es)?,
                    act: dev.alloc(chunk * es)?,
                    y: dev.alloc(chunk * d)?,
                    q: QVector::new(dev, chunk * d.max(es))?,
                    idx: dev.alloc(chunk * k)?,
                    weights: dev.alloc(chunk * k)?,
                    host_logits: vec![0.0; chunk * e],
                }),
                None => None,
            },
            row: Vec::new(),
            context,
            chunk,
            len: 0,
        };
        for s in &mut engine.states {
            s.zero()?;
        }
        Ok(engine)
    }

    /// Copies of the recurrent states.
    fn copy_states(&self) -> Result<Vec<DeviceBuffer<f32>>> {
        self.states
            .iter()
            .map(|s| {
                let mut c = self.g.dev.alloc(s.len())?;
                c.copy_from(s)?;
                Ok(c)
            })
            .collect()
    }

    /// Keeps at most `len` positions; with recurrent states, returns to the latest state saved
    /// at or before `len` (else 0) and returns the length kept.
    fn truncate_to(&mut self, len: usize) -> Result<usize> {
        if len >= self.len {
            return Ok(self.len);
        }
        if self.states.is_empty() {
            self.len = len;
            return Ok(len);
        }
        self.saved.retain(|(at, _)| *at <= len);
        match self.saved.last() {
            Some((at, copies)) => {
                let at = *at;
                for (s, c) in self.states.iter_mut().zip(copies) {
                    s.copy_from(c)?;
                }
                self.len = at;
            }
            None => {
                for s in &mut self.states {
                    s.zero()?;
                }
                self.len = 0;
            }
        }
        Ok(self.len)
    }

    /// Tokens processed.
    pub fn len(&self) -> usize {
        self.len
    }

    /// Whether no token has been processed.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Tokens run in one pass of a multi-token call.
    pub fn chunk(&self) -> usize {
        self.chunk
    }

    fn buf(&self, v: usize) -> &DeviceBuffer<f32> {
        &self.pool[self.slot[v]]
    }

    /// Runs `tokens` (at most [`GpuGraphEngine::chunk`]) at positions `len…`; with `logits`, also
    /// the output head for the last one (else only up to the first `LastRow`: the caches and
    /// states are filled, nothing is read back).
    fn run(&mut self, tokens: &[u32], logits: bool) -> Result<Option<Vec<f32>>> {
        let (g, graph) = (self.g, &self.g.graph);
        let n = tokens.len();
        if n == 0 || n > self.chunk {
            return Err(Error::Config(format!("GpuGraph: a pass of {n} tokens (1 ..= {})", self.chunk)));
        }
        if self.len + n > self.context {
            return Err(Error::Config(format!("GpuGraph: the KV cache is full ({} positions)", self.context)));
        }
        if let Some(&bad) = tokens.iter().find(|&&t| t as usize >= graph.vocab) {
            return Err(Error::Config(format!("token id {bad} is outside the embedding table ({})", graph.vocab)));
        }
        let (k, pos) = (&g.kernels, self.len);
        self.quantised_of = None;
        for (i, node) in graph.nodes.iter().enumerate() {
            let w = node.width;
            let rows = if self.single[i] { 1 } else { n };
            match &node.op {
                Op::Embed { table } => {
                    let m = g.tables[*table].as_ref().expect("kept for its Embed");
                    let mut host = std::mem::take(&mut self.row);
                    host.resize(n * w, 0.0);
                    for (r, &t) in host.chunks_exact_mut(w).zip(tokens) {
                        m.row(t as usize, r).map_err(|e| Error::Config(format!("GpuGraph: token {t}: {e}")))?;
                    }
                    let r = self.pool[self.slot[i]].copy_prefix_from_host(&host);
                    self.row = host;
                    r?;
                }
                Op::RmsNorm { x, weight, eps, group } => {
                    let args = [self.buf(*x).arg(), g.vector(*weight).arg(), self.buf(i).arg(), u32_of("group", *group)?.into(), (*eps).into()];
                    k.rms.launch(per_row(rows * w / group), &args)?;
                }
                Op::MatMul { x, w: m } if !g.matrix(*m).quantised() => {
                    float_matvec(k, g.matrix(*m), self.buf(*x), self.buf(i), rows)?;
                }
                Op::MatMul { x, w: m } => {
                    let q = self.quantised.as_ref().expect("allocated for the products");
                    if self.quantised_of != Some(*x) {
                        let blocks = rows * graph.nodes[*x].width / BLOCK;
                        k.quantize.launch(strided(blocks), &[self.buf(*x).arg(), q.quants.arg(), q.scales.arg(), u32_of("blocks", blocks)?.into()])?;
                        self.quantised_of = Some(*x);
                    }
                    if rows == 1 {
                        matvec(k, g.matrix(*m), &q.quants, &q.scales, self.buf(i))?;
                    } else {
                        matmul(k, g.matrix(*m), &q.quants, &q.scales, self.buf(i), rows)?;
                    }
                }
                Op::Rope { x, head_dim, rotary, table } => {
                    copy_values(self.buf(i), 0, self.buf(*x), 0, rows * w)?;
                    let heads = w / head_dim;
                    let row0 = u32_of("position", table * self.context + pos)?;
                    let args = [self.buf(i).arg(), self.cos.arg(), self.sin.arg(), u32_of("heads", heads)?.into(), u32_of("head_dim", *head_dim)?.into(), u32_of("rotary", *rotary)?.into(), row0.into(), u32_of("rows", rows)?.into(), u32_of("width", w)?.into()];
                    k.rope_rows.launch(strided(rows * heads * rotary / 2), &args)?;
                }
                Op::Attention { q, k: kk, v, heads, kv_heads, head_dim, cache, scale, window } => {
                    let (keys, values) = &self.caches[*cache];
                    let width = kv_heads * head_dim;
                    // query z (position pos + z) sees positions first(z)..=pos + z
                    // a tile of SCORE_TOKENS queries spans its first query's first position to its last query
                    let span = (pos + SCORE_TOKENS.min(rows)) - window.map_or(0, |w| (pos + 1).saturating_sub(w));
                    let ru = u32_of("rows", rows)?;
                    let (wu, ctx, pu, winu) = (u32_of("width", width)?, u32_of("context", self.context)?, u32_of("position", pos)?, u32_of("window", window.unwrap_or(0))?);
                    k.store.launch(strided(rows * width), &[self.buf(*kk).arg(), self.buf(*v).arg(), keys.arg(), values.arg(), u32_of("values", rows * width)?.into(), ((pos * width) as u64).into()])?;
                    let (hu, gu, du) = (u32_of("heads", *heads)?, u32_of("group", heads / kv_heads)?, u32_of("head_dim", *head_dim)?);
                    k.scores_rows.launch(rows_launch(heads * span, rows.div_ceil(SCORE_TOKENS))?, &[self.buf(*q).arg(), keys.arg(), self.scores.arg(), hu.into(), gu.into(), du.into(), wu.into(), ctx.into(), (*scale).into(), pu.into(), winu.into(), ru.into()])?;
                    let softmax = LaunchConfig { grid: [hu, u32_of("rows", rows)?, 1], ..per_row(1) };
                    k.softmax_rows.launch(softmax, &[self.scores.arg(), self.inv.arg(), ctx.into(), pu.into(), winu.into()])?;
                    let tiles = LaunchConfig { grid: [hu, u32_of("query tiles", rows.div_ceil(VALUE_TOKENS))?, 1], block: [du, 1, 1], shared_bytes: 0 };
                    k.values_rows.launch(tiles, &[self.scores.arg(), values.arg(), self.inv.arg(), self.buf(i).arg(), hu.into(), gu.into(), du.into(), wu.into(), ctx.into(), pu.into(), winu.into(), ru.into()])?;
                }
                Op::Scale { x, factor } => {
                    k.scale.launch(strided(rows * w), &[self.buf(*x).arg(), self.buf(i).arg(), (*factor).into(), u32_of("values", rows * w)?.into()])?;
                }
                Op::GeluMul { gate, up } => {
                    k.gelu_mul.launch(strided(rows * w), &[self.buf(*gate).arg(), self.buf(*up).arg(), self.buf(i).arg(), u32_of("values", rows * w)?.into()])?;
                }
                Op::Moe { x, router, experts, top_k, normalize } => self.record_moe(i, *x, *router, experts, *top_k, *normalize, rows)?,
                Op::SiluMul { gate, up } => {
                    k.silu.launch(strided(rows * w), &[self.buf(*gate).arg(), self.buf(*up).arg(), self.buf(i).arg(), u32_of("values", rows * w)?.into()])?;
                }
                Op::Add { a, b } => {
                    k.add_out.launch(strided(rows * w), &[self.buf(*a).arg(), self.buf(*b).arg(), self.buf(i).arg(), u32_of("values", rows * w)?.into()])?;
                }
                Op::LastRow { x } => {
                    if !logits {
                        self.len += n;
                        return Ok(None);
                    }
                    copy_values(self.buf(i), 0, self.buf(*x), (n - 1) * w, w)?;
                }
                Op::Deinterleave { x, chunk, part } => {
                    k.deinterleave.launch(strided(rows * w), &[self.buf(*x).arg(), self.buf(i).arg(), u32_of("chunk", *chunk)?.into(), u32_of("part", *part)?.into(), u32_of("values", rows * w)?.into()])?;
                }
                Op::SigmoidMul { x, gate } => {
                    k.sigmoid_mul.launch(strided(rows * w), &[self.buf(*x).arg(), self.buf(*gate).arg(), self.buf(i).arg(), u32_of("values", rows * w)?.into()])?;
                }
                Op::GatedRmsNorm { x, gate, weight, eps, group } => {
                    let args = [self.buf(*x).arg(), self.buf(*gate).arg(), g.vector(*weight).arg(), self.buf(i).arg(), u32_of("group", *group)?.into(), (*eps).into()];
                    k.gated_rms.launch(per_row(rows * w / group), &args)?;
                }
                Op::CausalConvSilu { x, taps, kernel, state } => {
                    // recurrent: token by token
                    for r in 0..rows {
                        let args = [self.buf(*x).arg(), g.vector(*taps).arg(), self.states[*state].arg(), self.buf(i).arg(), u32_of("channels", w)?.into(), u32_of("kernel", *kernel)?.into(), u32_of("row", r)?.into()];
                        k.conv_silu.launch(strided(w), &args)?;
                    }
                }
                Op::DeltaRule { qkv, b, a, a_log, dt_bias, sizes, state } => {
                    let (nk, nv, dk, dv) = (sizes.key_heads, sizes.value_heads, sizes.key_dim, sizes.value_dim);
                    let (nku, nvu, dku, dvu) = (u32_of("key heads", nk)?, u32_of("value heads", nv)?, u32_of("key dim", dk)?, u32_of("value dim", dv)?);
                    let qkv_width = u32_of("qkv width", graph.nodes[*qkv].width)?;
                    let q_scale = 1.0 / (dk as f32).sqrt();
                    let prep = LaunchConfig { grid: [(nk + nv) as u32, 1, 1], block: [256, 1, 1], shared_bytes: 0 };
                    let step = LaunchConfig { grid: [nv as u32, 1, 1], block: [dv as u32, 1, 1], shared_bytes: 0 };
                    for r in 0..rows {
                        let ru = u32_of("row", r)?;
                        k.delta_prep.launch(prep, &[self.buf(*qkv).arg(), self.delta_qk.arg(), self.buf(*b).arg(), self.buf(*a).arg(), g.vector(*a_log).arg(), g.vector(*dt_bias).arg(), self.delta_beta.arg(), self.delta_decay.arg(), nku.into(), nvu.into(), dku.into(), q_scale.into(), qkv_width.into(), ru.into()])?;
                        k.delta_step.launch(step, &[self.delta_qk.arg(), self.buf(*qkv).arg(), self.delta_beta.arg(), self.delta_decay.arg(), self.states[*state].arg(), self.buf(i).arg(), nku.into(), nvu.into(), dku.into(), dvu.into(), qkv_width.into(), ru.into()])?;
                    }
                }
            }
        }
        self.len += n;
        let out = graph.nodes.len() - 1;
        let mut last = vec![0.0f32; graph.nodes[out].width];
        self.buf(out).mem().read(0, &mut last)?;
        Ok(Some(match &graph.output_ids {
            None => last,
            Some(ids) => {
                let mut out = vec![f32::NEG_INFINITY; graph.vocab];
                for (&id, &v) in ids.iter().zip(&last) {
                    out[id as usize] = v;
                }
                out
            }
        }))
    }

    /// `Op::Moe` for `rows` rows: the router's logits are read back and routed on the host as on
    /// the CPU (`rust_llm::graph::route`); then each chosen expert, in ascending order, takes its
    /// rows together (gathered, through its gate/up/down products) and adds them, times their
    /// weights, to the output.
    #[allow(clippy::too_many_arguments)]
    fn record_moe(&mut self, node: usize, x: usize, router: usize, experts: &[[usize; 3]], top_k: usize, normalize: bool, rows: usize) -> Result<()> {
        let g = self.g;
        let k = &g.kernels;
        let d = g.graph.nodes[x].width;
        let n = experts.len();
        let mut s = self.moe.take().expect("allocated for the mixtures of experts");
        let result = (|| -> Result<()> {
            product(k, g.matrix(router), self.buf(x), rows, &s.logits, &s.q)?;
            s.logits.mem().read(0, &mut s.host_logits[..rows * n])?;
            // rows grouped by expert, ascending, with their weights
            let mut members: Vec<Vec<(u32, f32)>> = vec![Vec::new(); n];
            for (r, l) in s.host_logits[..rows * n].chunks_exact(n).enumerate() {
                let (picked, weights) = rust_llm::graph::route(l, top_k, normalize);
                for (e, w) in picked.into_iter().zip(weights) {
                    members[e].push((r as u32, w));
                }
            }
            let (idx, wts): (Vec<u32>, Vec<f32>) = members.iter().flatten().copied().unzip();
            s.idx.copy_prefix_from_host(&idx)?;
            s.weights.copy_prefix_from_host(&wts)?;
            self.pool[self.slot[node]].zero()?;
            let out = self.buf(node);
            let du = u32_of("width", d)?;
            let mut offset = 0usize;
            for (e, m) in members.iter().enumerate() {
                if m.is_empty() {
                    continue;
                }
                let (count, [wg, wu, wd]) = (m.len(), experts[e]);
                let es = g.matrix(wg).rows;
                let (ou, cu) = (u32_of("offset", offset)?, u32_of("count", count)?);
                k.gather_rows.launch(strided(count * d), &[self.buf(x).arg(), s.x.arg(), s.idx.arg(), ou.into(), cu.into(), du.into()])?;
                product(k, g.matrix(wg), &s.x, count, &s.gate, &s.q)?;
                product(k, g.matrix(wu), &s.x, count, &s.up, &s.q)?;
                k.silu.launch(strided(count * es), &[s.gate.arg(), s.up.arg(), s.act.arg(), u32_of("values", count * es)?.into()])?;
                product(k, g.matrix(wd), &s.act, count, &s.y, &s.q)?;
                k.scatter_add_rows.launch(strided(count * d), &[s.y.arg(), out.arg(), s.idx.arg(), s.weights.arg(), ou.into(), cu.into(), du.into()])?;
                offset += count;
            }
            Ok(())
        })();
        self.moe = Some(s);
        result
    }

    /// Runs `token` and returns its logits.
    ///
    /// # Errors
    /// `Error::Config` for a token outside the vocabulary or a full cache; `Error::Driver`.
    pub fn forward(&mut self, token: u32) -> Result<Vec<f32>> {
        Ok(self.run(&[token], true)?.expect("logits were asked for"))
    }

    /// Runs `token` for its keys and values only.
    ///
    /// # Errors
    /// As [`GpuGraphEngine::forward`].
    pub fn advance(&mut self, token: u32) -> Result<()> {
        self.run(&[token], false).map(|_| ())
    }

    /// Runs `tokens` in passes of up to [`GpuGraphEngine::chunk`] and returns the last one's
    /// logits (the bits of running them one by one).
    ///
    /// # Errors
    /// `Error::Config` for no tokens, a token outside the vocabulary or too many tokens for the
    /// cache (nothing is run then); `Error::Driver`.
    pub fn forward_all(&mut self, tokens: &[u32]) -> Result<Vec<f32>> {
        if tokens.is_empty() {
            return Err(Error::Config("GpuGraph: no tokens to run".into()));
        }
        if self.len + tokens.len() > self.context {
            return Err(Error::Config(format!("GpuGraph: {} tokens do not fit: {} of {} positions are used", tokens.len(), self.len, self.context)));
        }
        if let Some(&bad) = tokens.iter().find(|&&t| t as usize >= self.g.graph.vocab) {
            return Err(Error::Config(format!("token id {bad} is outside the embedding table ({})", self.g.graph.vocab)));
        }
        let passes = tokens.len().div_ceil(self.chunk);
        let mut logits = None;
        for (p, part) in tokens.chunks(self.chunk).enumerate() {
            logits = self.run(part, p + 1 == passes)?;
        }
        Ok(logits.expect("the last pass reads the logits"))
    }
}

impl Engine for GpuGraphEngine<'_> {
    fn forward(&mut self, tokens: &[u32]) -> rust_llm::Result<Vec<f32>> {
        let logits = self.forward_all(tokens).map_err(to_llm)?;
        // as `KvCache`: keep the recurrent states after a call with several tokens
        if tokens.len() > 1 && !self.states.is_empty() {
            if self.saved.len() == SAVED_STATES {
                self.saved.remove(0);
            }
            let copies = self.copy_states().map_err(to_llm)?;
            self.saved.push((self.len, copies));
        }
        Ok(logits)
    }

    fn truncate(&mut self, len: usize) -> usize {
        // a device failure here leaves the cache empty: the caller then feeds from 0
        self.truncate_to(len).unwrap_or_else(|_| {
            self.len = 0;
            0
        })
    }
}

impl Model for GpuGraph {
    fn config(&self) -> &Qwen3Config {
        &self.config
    }

    fn engine(&self, context: usize) -> rust_llm::Result<Box<dyn Engine + '_>> {
        Ok(Box::new(GpuGraphEngine::new(self, context).map_err(to_llm)?))
    }
}
