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

use crate::llm::{float_matvec, matvec, per_row, strided, to_llm, u32_of, Kernels, QMatrix, QVector};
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
                    if *kv_heads == 0 || heads % kv_heads != 0 {
                        return Err(Error::Config(format!("GpuGraph: {heads} query heads over {kv_heads} key/value heads")));
                    }
                    widths[*cache] = kv_heads * head_dim;
                }
                _ => {}
            }
        }
        for (id, w) in graph.weights.iter().enumerate() {
            let used_by_matmul = graph.nodes.iter().any(|n| matches!(n.op, Op::MatMul { w, .. } if w == id));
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
        self.matrices[w].as_ref().expect("uploaded for its MatMul")
    }

    fn vector(&self, w: usize) -> &DeviceBuffer<f32> {
        self.vectors[w].as_ref().expect("a vector weight")
    }
}

/// One conversation on a [`GpuGraph`]: per-node output buffers, the quantised copies of the
/// values products read, the KV caches and the RoPE tables.
pub struct GpuGraphEngine<'g> {
    g: &'g GpuGraph,
    /// The value of each node (`None` for `LastRow`, which is its input at one token).
    outs: Vec<Option<DeviceBuffer<f32>>>,
    /// A node's value as products read it: itself, or a `LastRow`'s input.
    source: Vec<usize>,
    /// 8-bit copies of the values that products read.
    quantised: Vec<Option<QVector>>,
    caches: Vec<(DeviceBuffer<f32>, DeviceBuffer<f32>)>,
    cos: DeviceBuffer<f32>,
    sin: DeviceBuffer<f32>,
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
    row: Vec<f32>,
    context: usize,
    len: usize,
}

/// States kept for truncation, as `KvCache` keeps them.
const SAVED_STATES: usize = 2;

impl std::fmt::Debug for GpuGraphEngine<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "GpuGraphEngine({}/{} positions)", self.len, self.context)
    }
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
        let mut source: Vec<usize> = (0..nodes.len()).collect();
        let mut outs = Vec::with_capacity(nodes.len());
        let mut quantised: Vec<Option<QVector>> = (0..nodes.len()).map(|_| None).collect();
        let (mut most_heads, mut most_qk, mut most_v) = (1, 1, 1);
        for (i, node) in nodes.iter().enumerate() {
            match &node.op {
                Op::LastRow { x } => {
                    source[i] = source[*x];
                    outs.push(None);
                }
                _ => outs.push(Some(dev.alloc::<f32>(node.width)?)),
            }
            if let Op::MatMul { x, w } = node.op {
                let s = source[x];
                if g.matrix(w).quantised() && quantised[s].is_none() {
                    let w = nodes[s].width;
                    if w % BLOCK != 0 {
                        return Err(Error::Config(format!("GpuGraph: a product's input of width {w} is not a multiple of {BLOCK}")));
                    }
                    quantised[s] = Some(QVector::new(dev, w)?);
                }
            }
            if let Op::Attention { heads, .. } = node.op {
                most_heads = most_heads.max(heads);
            }
            if let Op::DeltaRule { sizes, .. } = node.op {
                if sizes.key_heads == 0 || sizes.value_heads % sizes.key_heads != 0 || sizes.value_dim > 1024 {
                    return Err(Error::Config(format!("GpuGraph: DeltaNet heads {sizes:?}")));
                }
                most_qk = most_qk.max(2 * sizes.key_heads * sizes.key_dim);
                most_v = most_v.max(sizes.value_heads);
            }
        }
        let caches = g.widths.iter().map(|&w| Ok((dev.alloc(context * w)?, dev.alloc(context * w)?))).collect::<Result<Vec<_>>>()?;
        // the CPU's angles: (p · inv_freq) in f64, then sin/cos rounded to f32
        let half = graph.inv_freq.len().max(1);
        let (mut cos, mut sin) = (Vec::with_capacity(context * half), Vec::with_capacity(context * half));
        for p in 0..context {
            for &f in &graph.inv_freq {
                let (s, c) = (p as f64 * f).sin_cos();
                cos.push(c as f32);
                sin.push(s as f32);
            }
        }
        if graph.inv_freq.is_empty() {
            cos.resize(context, 0.0);
            sin.resize(context, 0.0);
        }
        let mut engine = Self {
            g,
            outs,
            source,
            quantised,
            caches,
            cos: dev.upload(&cos)?,
            sin: dev.upload(&sin)?,
            scores: dev.alloc(most_heads * context)?,
            inv: dev.alloc(most_heads)?,
            states: graph.states.iter().map(|&n| dev.alloc(n.max(1))).collect::<Result<Vec<_>>>()?,
            saved: Vec::new(),
            delta_qk: dev.alloc(most_qk)?,
            delta_beta: dev.alloc(most_v)?,
            delta_decay: dev.alloc(most_v)?,
            row: Vec::new(),
            context,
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

    fn buf(&self, v: usize) -> &DeviceBuffer<f32> {
        self.outs[self.source[v]].as_ref().expect("every source has a buffer")
    }

    /// Runs `token` at position `len`; with `logits`, also the output head (else only up to the
    /// first `LastRow`: the caches are filled, nothing is read back).
    fn run(&mut self, token: u32, logits: bool) -> Result<Option<Vec<f32>>> {
        let (g, graph) = (self.g, &self.g.graph);
        if self.len == self.context {
            return Err(Error::Config(format!("GpuGraph: the KV cache is full ({} positions)", self.context)));
        }
        if token as usize >= graph.vocab {
            return Err(Error::Config(format!("token id {token} is outside the embedding table ({})", graph.vocab)));
        }
        let (k, pos) = (&g.kernels, self.len);
        let mut fresh = vec![false; graph.nodes.len()];
        for (i, node) in graph.nodes.iter().enumerate() {
            let w = node.width;
            match &node.op {
                Op::Embed { table } => {
                    let m = g.tables[*table].as_ref().expect("kept for its Embed");
                    self.row.resize(w, 0.0);
                    m.row(token as usize, &mut self.row).map_err(|e| Error::Config(format!("GpuGraph: token {token}: {e}")))?;
                    let row = std::mem::take(&mut self.row);
                    self.outs[i].as_mut().expect("a buffer").copy_from_host(&row)?;
                    self.row = row;
                }
                Op::RmsNorm { x, weight, eps, group } => {
                    let args = [self.buf(*x).arg(), g.vector(*weight).arg(), self.buf(i).arg(), u32_of("group", *group)?.into(), (*eps).into()];
                    k.rms.launch(per_row(w / group), &args)?;
                }
                Op::MatMul { x, w: m } if !g.matrix(*m).quantised() => {
                    float_matvec(k, g.matrix(*m), self.buf(*x), self.buf(i))?;
                }
                Op::MatMul { x, w: m } => {
                    let s = self.source[*x];
                    let q = self.quantised[s].as_ref().expect("allocated for its products");
                    if !fresh[s] {
                        let blocks = graph.nodes[s].width / BLOCK;
                        k.quantize.launch(strided(blocks), &[self.buf(s).arg(), q.quants.arg(), q.scales.arg(), u32_of("blocks", blocks)?.into()])?;
                        fresh[s] = true;
                    }
                    matvec(k, g.matrix(*m), &q.quants, &q.scales, self.buf(i))?;
                }
                Op::Rope { x, head_dim, rotary } => {
                    let mut out = self.outs[i].take().expect("a buffer");
                    out.copy_from(self.buf(*x))?;
                    let heads = w / head_dim;
                    let args = [out.arg(), self.cos.arg(), self.sin.arg(), u32_of("heads", heads)?.into(), u32_of("head_dim", *head_dim)?.into(), u32_of("rotary", *rotary)?.into(), u32_of("position", pos)?.into()];
                    let r = k.rope.launch(strided(heads * rotary / 2), &args);
                    self.outs[i] = Some(out);
                    r?;
                }
                Op::Attention { q, k: kk, v, heads, kv_heads, head_dim, cache } => {
                    let (keys, values) = &self.caches[*cache];
                    let width = kv_heads * head_dim;
                    let (wu, ctx, len) = (u32_of("width", width)?, u32_of("context", self.context)?, u32_of("positions", pos + 1)?);
                    k.store.launch(strided(width), &[self.buf(*kk).arg(), self.buf(*v).arg(), keys.arg(), values.arg(), wu.into(), ((pos * width) as u64).into()])?;
                    let (hu, gu, du) = (u32_of("heads", *heads)?, u32_of("group", heads / kv_heads)?, u32_of("head_dim", *head_dim)?);
                    let scale = 1.0 / (*head_dim as f32).sqrt();
                    k.scores.launch(strided(heads * (pos + 1)), &[self.buf(*q).arg(), keys.arg(), self.scores.arg(), hu.into(), gu.into(), du.into(), wu.into(), len.into(), ctx.into(), scale.into()])?;
                    k.softmax.launch(per_row(*heads), &[self.scores.arg(), self.inv.arg(), len.into(), ctx.into()])?;
                    k.values.launch(strided(heads * head_dim), &[self.scores.arg(), values.arg(), self.inv.arg(), self.buf(i).arg(), hu.into(), gu.into(), du.into(), wu.into(), len.into(), ctx.into()])?;
                }
                Op::SiluMul { gate, up } => {
                    k.silu.launch(strided(w), &[self.buf(*gate).arg(), self.buf(*up).arg(), self.buf(i).arg(), u32_of("width", w)?.into()])?;
                }
                Op::Add { a, b } => {
                    k.add_out.launch(strided(w), &[self.buf(*a).arg(), self.buf(*b).arg(), self.buf(i).arg(), u32_of("width", w)?.into()])?;
                }
                Op::LastRow { .. } => {
                    if !logits {
                        self.len += 1;
                        return Ok(None);
                    }
                }
                Op::Deinterleave { x, chunk, part } => {
                    k.deinterleave.launch(strided(w), &[self.buf(*x).arg(), self.buf(i).arg(), u32_of("chunk", *chunk)?.into(), u32_of("part", *part)?.into(), u32_of("width", w)?.into()])?;
                }
                Op::SigmoidMul { x, gate } => {
                    k.sigmoid_mul.launch(strided(w), &[self.buf(*x).arg(), self.buf(*gate).arg(), self.buf(i).arg(), u32_of("width", w)?.into()])?;
                }
                Op::GatedRmsNorm { x, gate, weight, eps, group } => {
                    let args = [self.buf(*x).arg(), self.buf(*gate).arg(), g.vector(*weight).arg(), self.buf(i).arg(), u32_of("group", *group)?.into(), (*eps).into()];
                    k.gated_rms.launch(per_row(w / group), &args)?;
                }
                Op::CausalConvSilu { x, taps, kernel, state } => {
                    let args = [self.buf(*x).arg(), g.vector(*taps).arg(), self.states[*state].arg(), self.buf(i).arg(), u32_of("channels", w)?.into(), u32_of("kernel", *kernel)?.into()];
                    k.conv_silu.launch(strided(w), &args)?;
                }
                Op::DeltaRule { qkv, b, a, a_log, dt_bias, sizes, state } => {
                    let (nk, nv, dk, dv) = (sizes.key_heads, sizes.value_heads, sizes.key_dim, sizes.value_dim);
                    let (nku, nvu, dku, dvu) = (u32_of("key heads", nk)?, u32_of("value heads", nv)?, u32_of("key dim", dk)?, u32_of("value dim", dv)?);
                    let q_scale = 1.0 / (dk as f32).sqrt();
                    let prep = LaunchConfig { grid: [(nk + nv) as u32, 1, 1], block: [256, 1, 1], shared_bytes: 0 };
                    k.delta_prep.launch(prep, &[self.buf(*qkv).arg(), self.delta_qk.arg(), self.buf(*b).arg(), self.buf(*a).arg(), g.vector(*a_log).arg(), g.vector(*dt_bias).arg(), self.delta_beta.arg(), self.delta_decay.arg(), nku.into(), nvu.into(), dku.into(), q_scale.into()])?;
                    let step = LaunchConfig { grid: [nv as u32, 1, 1], block: [dv as u32, 1, 1], shared_bytes: 0 };
                    k.delta_step.launch(step, &[self.delta_qk.arg(), self.buf(*qkv).arg(), self.delta_beta.arg(), self.delta_decay.arg(), self.states[*state].arg(), self.buf(i).arg(), nku.into(), nvu.into(), dku.into(), dvu.into()])?;
                }
            }
        }
        self.len += 1;
        let last = self.buf(graph.nodes.len() - 1).download()?;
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

    /// Runs `token` and returns its logits.
    ///
    /// # Errors
    /// `Error::Config` for a token outside the vocabulary or a full cache; `Error::Driver`.
    pub fn forward(&mut self, token: u32) -> Result<Vec<f32>> {
        Ok(self.run(token, true)?.expect("logits were asked for"))
    }

    /// Runs `token` for its keys and values only.
    ///
    /// # Errors
    /// As [`GpuGraphEngine::forward`].
    pub fn advance(&mut self, token: u32) -> Result<()> {
        self.run(token, false).map(|_| ())
    }
}

impl Engine for GpuGraphEngine<'_> {
    fn forward(&mut self, tokens: &[u32]) -> rust_llm::Result<Vec<f32>> {
        let Some((&last, first)) = tokens.split_last() else {
            return Err(rust_llm::Error::Config("GpuGraph: no tokens to run".into()));
        };
        if self.len + tokens.len() > self.context {
            return Err(rust_llm::Error::Config(format!("GpuGraph: {} tokens do not fit: {} of {} positions are used", tokens.len(), self.len, self.context)));
        }
        if let Some(&bad) = tokens.iter().find(|&&t| t as usize >= self.g.graph.vocab) {
            return Err(rust_llm::Error::Config(format!("token id {bad} is outside the embedding table ({})", self.g.graph.vocab)));
        }
        for &t in first {
            GpuGraphEngine::advance(self, t).map_err(to_llm)?;
        }
        let logits = GpuGraphEngine::forward(self, last).map_err(to_llm)?;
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
