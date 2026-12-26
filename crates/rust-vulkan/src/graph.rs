//! The Vulkan executor of rust-llm's graph engine (SPEC §5i, stage E6): a `rust_llm::graph::Graph`
//! run on a Vulkan device (integrated GPUs, phone GPUs, lavapipe), one token per step, every node
//! recorded into one [`Commands`] batch. A new architecture needs only a graph builder in rust-llm;
//! a new operation needs a kernel here (`kernels/graph.comp`).
//!
//! The operations of a Qwen3 or Llama model are [`crate::GpuDecoder`]'s dispatches in the
//! decoder's order (the same [`Ops`] kernels and the same attention), so on a `Q8_0` file the
//! graph gives the decoder's logits bit for bit (`tests/graph_test.rs`). The other operations
//! follow the CPU graph's arithmetic order: the products (`Q8_0`, `Q4_0`, bf16, `f32`) give the
//! CPU's bits for the same inputs; RMSNorm, division, `exp`, `log` and `tanh` are the device's
//! (RMSNorm sums in `f32` trees where the CPU uses `f64`, and DeltaNet's decay is `f32` where the
//! CPU uses `f64`), so the logits agree with the CPU to rounding. Recurrent states (DeltaNet) are
//! saved after every call with several tokens and truncation returns to them, as
//! `rust_llm::qwen3::KvCache` does.

use std::collections::HashMap;

use rust_llm::graph::{Graph, GraphModel, Op, Weight};
use rust_llm::qwen3::{Matrix, Qwen3Config};
use rust_llm::rglm::Rglm;
use rust_llm::session::{Engine, Model};

use crate::decode::{record_attention, to_llm, AttentionBuffers, AttentionShape, Kernels as AttentionKernels};
use crate::kernel::{Commands, Kernel, KernelArg};
use crate::ops::{source, Ops, Q8Vector, Q8Weights, Q8_BLOCK};
use crate::{Buffer, Error, Result};

const GRAPH: &str = include_str!("kernels/graph.comp");

/// Invocations per workgroup of the element-wise kernels (they stride over the work).
const GROUP: usize = 256;
/// Most workgroups of one element-wise dispatch.
const MAX_GROUPS: usize = 65_535;
/// Workgroups of the matrix–vector products (they stride over the rows).
const MATVEC_GROUPS: usize = 256;
/// Invocations per workgroup of the products.
const MATVEC_WG: usize = 64;

/// A matrix in its stored type, held as parts of consecutive rows (each at most one storage buffer).
enum GpuMatrix {
    /// `Q8_0`: [`Ops::q8_matvec`].
    Q8(Q8Weights),
    /// `Q4_0`: 4 words of packed nibbles and one scale per block.
    Q4(Vec<Part>),
    /// `f32` (`bf16` false) or bf16 (two values per word), read with an `f32` input.
    Float(Vec<Part>, bool),
}

/// Rows `first .. first + rows` of a matrix.
struct Part {
    data: Buffer<u32>,
    /// `Q4_0` scales.
    scales: Option<Buffer<f32>>,
    first: usize,
    rows: usize,
}

impl GpuMatrix {
    fn quantised(&self) -> bool {
        matches!(self, GpuMatrix::Q8(_) | GpuMatrix::Q4(_))
    }

    fn bytes(&self) -> usize {
        match self {
            GpuMatrix::Q8(m) => m.bytes(),
            GpuMatrix::Q4(parts) | GpuMatrix::Float(parts, _) => parts.iter().map(|p| 4 * (p.data.len() + p.scales.as_ref().map_or(0, Buffer::len))).sum(),
        }
    }
}

fn u32_of(what: &str, v: usize) -> Result<u32> {
    u32::try_from(v).map_err(|_| Error::Config(format!("VkGraph: {what} {v} exceeds u32")))
}

/// Splits `rows` rows of `row_bytes` bytes into parts of at most `limit` bytes (an even number of
/// rows when `even`, so that a part of bf16 rows of odd width starts at a whole word), and makes
/// each part's buffers with `make(first, rows)`.
fn parts(ops: &Ops, what: &str, rows: usize, row_bytes: usize, even: bool, make: &dyn Fn(usize, usize) -> (Vec<u32>, Option<Vec<f32>>)) -> Result<Vec<Part>> {
    let limit = ops.device().info().max_buffer_bytes.min(u64::from(u32::MAX));
    let mut per = usize::try_from(limit / row_bytes.max(1) as u64).unwrap_or(usize::MAX).min(rows);
    if even && per < rows {
        per -= per % 2;
    }
    if per == 0 {
        return Err(Error::Config(format!("VkGraph: a row of {what} does not fit into a buffer of {limit} bytes")));
    }
    let dev = ops.device();
    let mut out = Vec::with_capacity(rows.div_ceil(per));
    for first in (0..rows).step_by(per) {
        let n = per.min(rows - first);
        let (data, scales) = make(first, n);
        out.push(Part { data: dev.upload(&data)?, scales: scales.map(|s| dev.upload(&s)).transpose()?, first, rows: n });
    }
    Ok(out)
}

/// A stored matrix on the device.
fn upload_matrix(ops: &Ops, what: &str, m: &Matrix) -> Result<GpuMatrix> {
    let (rows, cols) = (m.rows(), m.cols());
    Ok(match m {
        Matrix::Q8(q) => GpuMatrix::Q8(ops.q8_weights(q.quants(), q.scales(), rows, cols)?),
        Matrix::Q4(q) => {
            let (packed, scales, blocks) = (q.packed(), q.scales(), cols / Q8_BLOCK);
            let make = |first: usize, n: usize| {
                let bytes = &packed[first * blocks * 16..(first + n) * blocks * 16];
                (bytes.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect(), Some(scales[first * blocks..(first + n) * blocks].to_vec()))
            };
            GpuMatrix::Q4(parts(ops, what, rows, blocks * 20, false, &make)?)
        }
        Matrix::F32 { data, .. } => GpuMatrix::Float(parts(ops, what, rows, 4 * cols, false, &|first, n| (data[first * cols..(first + n) * cols].iter().map(|v| v.to_bits()).collect(), None))?, false),
        Matrix::Bf16 { data, .. } => {
            let make = |first: usize, n: usize| (data[first * cols..(first + n) * cols].chunks(2).map(|c| u32::from(c[0]) | u32::from(c.get(1).copied().unwrap_or(0)) << 16).collect(), None);
            GpuMatrix::Float(parts(ops, what, rows, 2 * cols, cols % 2 == 1, &make)?, true)
        }
    })
}

/// A graph's weights on a Vulkan device: matrices in their stored type and vectors by weight id;
/// the embedding tables stay on the host (one row is read per token).
pub struct VkGraph<'o> {
    ops: &'o Ops,
    config: Qwen3Config,
    graph: Graph,
    matrices: Vec<Option<GpuMatrix>>,
    vectors: Vec<Option<Buffer<f32>>>,
    /// Host tables of the `Embed` nodes, by weight id.
    tables: Vec<Option<Matrix>>,
    /// Key/value widths of the caches, in cache order.
    widths: Vec<usize>,
    kernels: HashMap<&'static str, Kernel>,
    attention: AttentionKernels,
}

impl std::fmt::Debug for VkGraph<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "VkGraph({} nodes, {:?})", self.graph.nodes.len(), self.ops.device())
    }
}

/// A `graph.comp` kernel: name, extra defines, invocations per workgroup.
type KernelSpec = (&'static str, &'static [(&'static str, &'static str)], &'static str);

/// The `graph.comp` kernels.
const KERNELS: [KernelSpec; 10] = [
    ("Q4_MATVEC", &[], "64u"),
    ("FLOAT_MATVEC", &[], "64u"),
    ("ROPE_PART", &[], "256u"),
    ("SCALE_OUT", &[], "256u"),
    ("GELU_MUL", &[], "256u"),
    ("DEINTERLEAVE", &[], "256u"),
    ("SIGMOID_MUL", &[], "256u"),
    ("GATED_RMS_NORM", &[("ROW_REDUCE", "1")], "32u"),
    ("CONV_SILU", &[], "256u"),
    ("DELTA_PREP", &[("ROW_REDUCE", "1")], "64u"),
];

/// The bf16 product (`FLOAT_MATVEC` with `BF16`) and the delta rule's step.
const BF16_MATVEC: &str = "BF16_MATVEC";
const DELTA_STEP: &str = "DELTA_STEP";

impl<'o> VkGraph<'o> {
    /// Loads a model's graph (see `rust_llm::graph::Graph::load`) onto `ops`'s device.
    ///
    /// # Errors
    /// As [`VkGraph::new`], and rust-llm's errors for the file ([`Error::Llm`]).
    pub fn load(ops: &'o Ops, file: &Rglm, vocab: Option<&[u32]>) -> Result<Self> {
        Self::new(ops, GraphModel::load(file, vocab)?)
    }

    /// Copies a graph's weights to the device, freeing each host copy once it is uploaded (the host
    /// keeps only the embedding tables), and compiles the kernels the graph uses.
    ///
    /// # Errors
    /// [`Error::Config`] for an odd or too wide rotary width, a head count that does not divide, or a
    /// quantised product whose input is not a multiple of 32 wide; [`Error::Compile`] or
    /// [`Error::Vulkan`] from the device. Matrices may be `Q8_0`, `Q4_0`, bf16 or `f32`.
    pub fn new(ops: &'o Ops, model: GraphModel) -> Result<Self> {
        let config = model.config().clone();
        let mut graph = model.graph;
        let n = graph.weights.len();
        let mut widths = vec![0; graph.caches];
        let (mut embedded, mut multiplied) = (vec![false; n], vec![false; n]);
        let half = graph.rope_tables.first().map_or(0, Vec::len);
        if graph.rope_tables.iter().any(|t| t.len() != half) {
            return Err(Error::Config("VkGraph: RoPE tables of different widths".into()));
        }
        let mut needed: Vec<&'static str> = Vec::new();
        for node in &graph.nodes {
            let name = match &node.op {
                Op::Embed { table } => {
                    embedded[*table] = true;
                    None
                }
                Op::MatMul { w, .. } => {
                    multiplied[*w] = true;
                    None
                }
                Op::Rope { head_dim, rotary, table, .. } => {
                    if rotary % 2 != 0 || rotary > head_dim || node.width % head_dim != 0 || rotary / 2 != half || *table >= graph.rope_tables.len() {
                        return Err(Error::Config(format!("VkGraph: rotary width {rotary} of heads of {head_dim} (tables of {half})")));
                    }
                    Some("ROPE_PART")
                }
                Op::Attention { heads, kv_heads, head_dim, cache, .. } => {
                    if *head_dim == 0 || *kv_heads == 0 || heads % kv_heads != 0 {
                        return Err(Error::Config(format!("VkGraph: {heads} query heads over {kv_heads} key/value heads of {head_dim}")));
                    }
                    widths[*cache] = kv_heads * head_dim;
                    None
                }
                Op::DeltaRule { sizes, .. } => {
                    if sizes.key_heads == 0 || sizes.value_heads % sizes.key_heads != 0 {
                        return Err(Error::Config(format!("VkGraph: DeltaNet heads {sizes:?}")));
                    }
                    needed.push(DELTA_STEP);
                    Some("DELTA_PREP")
                }
                Op::Scale { .. } => Some("SCALE_OUT"),
                Op::GeluMul { .. } => Some("GELU_MUL"),
                Op::Deinterleave { .. } => Some("DEINTERLEAVE"),
                Op::SigmoidMul { .. } => Some("SIGMOID_MUL"),
                Op::GatedRmsNorm { .. } => Some("GATED_RMS_NORM"),
                Op::CausalConvSilu { .. } => Some("CONV_SILU"),
                Op::RmsNorm { .. } | Op::SiluMul { .. } | Op::Add { .. } | Op::LastRow { .. } => None,
            };
            needed.extend(name);
        }
        let mut matrices: Vec<Option<GpuMatrix>> = (0..n).map(|_| None).collect();
        let mut vectors: Vec<Option<Buffer<f32>>> = (0..n).map(|_| None).collect();
        let mut tables: Vec<Option<Matrix>> = (0..n).map(|_| None).collect();
        for (id, w) in graph.weights.iter_mut().enumerate() {
            // free each host copy as soon as it is on the device
            match std::mem::replace(w, Weight::Vector(Vec::new())) {
                Weight::Matrix(m) => {
                    if multiplied[id] {
                        let gm = upload_matrix(ops, &format!("weight {id}"), &m)?;
                        needed.push(match &gm {
                            GpuMatrix::Q8(_) => "",
                            GpuMatrix::Q4(_) => "Q4_MATVEC",
                            GpuMatrix::Float(_, false) => "FLOAT_MATVEC",
                            GpuMatrix::Float(_, true) => BF16_MATVEC,
                        });
                        matrices[id] = Some(gm);
                    }
                    if embedded[id] {
                        tables[id] = Some(m);
                    }
                }
                Weight::Vector(v) => vectors[id] = Some(ops.device().upload(&v)?),
            }
        }
        ops.compile_graph()?;
        let mut kernels = HashMap::new();
        needed.sort_unstable();
        needed.dedup();
        for name in needed.into_iter().filter(|n| !n.is_empty()) {
            let (body, mut defines, wg) = match name {
                BF16_MATVEC => ("FLOAT_MATVEC", vec![("BF16", "1")], "64u"),
                DELTA_STEP => (DELTA_STEP, vec![], "128u"),
                _ => {
                    let &(n, extra, wg) = KERNELS.iter().find(|k| k.0 == name).expect("a listed kernel");
                    (n, extra.to_vec(), wg)
                }
            };
            defines.push((body, "1"));
            defines.push(("WG", wg));
            kernels.insert(name, ops.device().compile(&source(GRAPH), &format!("graph.comp ({name})"), &defines)?);
        }
        Ok(Self { attention: AttentionKernels::attention(ops)?, ops, config, graph, matrices, vectors, tables, widths, kernels })
    }

    /// The model's configuration.
    pub fn config(&self) -> &Qwen3Config {
        &self.config
    }

    /// Device memory of the weights, in bytes.
    pub fn device_bytes(&self) -> usize {
        self.matrices.iter().flatten().map(GpuMatrix::bytes).sum::<usize>() + self.vectors.iter().flatten().map(|v| 4 * v.len()).sum::<usize>()
    }

    fn matrix(&self, w: usize) -> &GpuMatrix {
        self.matrices[w].as_ref().expect("uploaded for its MatMul")
    }

    fn vector(&self, w: usize) -> &Buffer<f32> {
        self.vectors[w].as_ref().expect("a vector weight")
    }

    fn kernel(&self, name: &str) -> &Kernel {
        &self.kernels[name]
    }
}

/// States kept for truncation, as `KvCache` keeps them.
const SAVED_STATES: usize = 2;

/// One conversation on a [`VkGraph`]: node values in a pool of buffers (a buffer of the same size
/// is reused once its node's last reader has run; a `LastRow` shares its input's), the 8-bit copies
/// of the values products read (one per width), RMSNorm's per-row factors (never read: one per row
/// count), the KV caches, the RoPE tables and the recurrent states.
pub struct VkGraphEngine<'g> {
    g: &'g VkGraph<'g>,
    /// The pool buffer of each node.
    slot: Vec<usize>,
    bufs: Vec<Buffer<f32>>,
    /// The `rstd` buffer of each RMSNorm node.
    rstd_of: Vec<usize>,
    rstd: Vec<Buffer<f32>>,
    /// The 8-bit vector each product input is quantised into.
    quantised_of: Vec<usize>,
    quantised: Vec<Q8Vector>,
    caches: Vec<(Buffer<f32>, Buffer<f32>)>,
    cos: Buffer<f32>,
    sin: Buffer<f32>,
    /// `[heads, context]` scores and `heads` inverse sums.
    scores: Buffer<f32>,
    inv: Buffer<f32>,
    states: Vec<Buffer<f32>>,
    /// States saved after calls with several tokens: (length, host copies).
    saved: Vec<(usize, Vec<Vec<f32>>)>,
    /// The delta rule's normalised q|k and per-head scalars (sized for the widest layer).
    delta_qk: Buffer<f32>,
    delta_beta: Buffer<f32>,
    delta_decay: Buffer<f32>,
    row: Vec<f32>,
    context: usize,
    len: usize,
}

impl std::fmt::Debug for VkGraphEngine<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "VkGraphEngine({}/{} positions)", self.len, self.context)
    }
}

/// Workgroups for `n` items of [`GROUP`] invocations.
fn groups(n: usize) -> [u32; 3] {
    [n.div_ceil(GROUP).clamp(1, MAX_GROUPS) as u32, 1, 1]
}

/// Workgroups of a product with `per_group` rows per workgroup.
fn matvec_groups(rows: usize, per_group: usize) -> [u32; 3] {
    [rows.div_ceil(per_group).clamp(1, MATVEC_GROUPS) as u32, 1, 1]
}

impl<'g> VkGraphEngine<'g> {
    /// An engine with KV caches for `context` positions.
    ///
    /// # Errors
    /// [`Error::Config`] if `context` is 0 or beyond the model's limit, or a quantised product's
    /// input is not a multiple of 32 wide; [`Error::Vulkan`] from allocating memory.
    pub fn new(g: &'g VkGraph<'g>, context: usize) -> Result<Self> {
        let (graph, dev) = (&g.graph, g.ops.device());
        if context == 0 || context > graph.max_positions {
            return Err(Error::Config(format!("VkGraph: a context of {context} positions (the model allows {})", graph.max_positions)));
        }
        let nodes = &graph.nodes;
        // buffers by liveness: a node's buffer is free once its last reader has run (never while
        // that reader runs: its inputs are still live); a LastRow's readers read its input's
        // buffer; the graph's output is kept
        let root: Vec<usize> = nodes.iter().enumerate().scan(Vec::new(), |roots: &mut Vec<usize>, (i, n)| {
            let r = if let Op::LastRow { x } = n.op { roots[x] } else { i };
            roots.push(r);
            Some(r)
        }).collect();
        let mut last_use: Vec<usize> = (0..nodes.len()).collect();
        for (i, node) in nodes.iter().enumerate() {
            for x in node.op.inputs() {
                last_use[root[x]] = i;
            }
        }
        last_use[root[nodes.len() - 1]] = usize::MAX;
        let mut by_end: Vec<Vec<usize>> = vec![Vec::new(); nodes.len() + 1];
        let (mut slot, mut bufs, mut free): (Vec<usize>, Vec<Buffer<f32>>, Vec<usize>) = (Vec::with_capacity(nodes.len()), Vec::new(), Vec::new());
        let (mut rstd_of, mut rstd, mut quantised_of, mut quantised) = (vec![usize::MAX; nodes.len()], Vec::<Buffer<f32>>::new(), vec![usize::MAX; nodes.len()], Vec::<Q8Vector>::new());
        let (mut most_heads, mut most_qk, mut most_v) = (1, 1, 1);
        for (i, node) in nodes.iter().enumerate() {
            free.extend(by_end[i].drain(..).map(|n| slot[n]));
            if root[i] != i {
                slot.push(slot[root[i]]);
            } else {
                let need = node.width.max(1);
                match free.iter().position(|&b| bufs[b].len() == need) {
                    Some(at) => slot.push(free.swap_remove(at)),
                    None => {
                        slot.push(bufs.len());
                        bufs.push(dev.alloc::<f32>(need)?);
                    }
                }
                if last_use[i] != usize::MAX {
                    by_end[last_use[i] + 1].push(i);
                }
            }
            match node.op {
                Op::RmsNorm { group, .. } => {
                    let rows = (node.width / group).max(1);
                    rstd_of[i] = match rstd.iter().position(|b| b.len() == rows) {
                        Some(at) => at,
                        None => {
                            rstd.push(dev.alloc::<f32>(rows)?);
                            rstd.len() - 1
                        }
                    };
                }
                Op::MatMul { x, w } if g.matrix(w).quantised() => {
                    let width = nodes[x].width;
                    if width % Q8_BLOCK != 0 {
                        return Err(Error::Config(format!("VkGraph: a product's input of width {width} is not a multiple of {Q8_BLOCK}")));
                    }
                    quantised_of[x] = match quantised.iter().position(|q| q.cols() == width) {
                        Some(at) => at,
                        None => {
                            quantised.push(g.ops.q8_vector(width)?);
                            quantised.len() - 1
                        }
                    };
                }
                Op::Attention { heads, .. } => most_heads = most_heads.max(heads),
                Op::DeltaRule { sizes, .. } => {
                    most_qk = most_qk.max(2 * sizes.key_heads * sizes.key_dim);
                    most_v = most_v.max(sizes.value_heads);
                }
                _ => {}
            }
        }
        let caches = g.widths.iter().map(|&w| Ok((dev.alloc(context * w)?, dev.alloc(context * w)?))).collect::<Result<Vec<_>>>()?;
        // the CPU's angles: (p · inv_freq) in f64, then sin/cos rounded to f32; table t's position p
        // is row t · context + p
        let half = graph.rope_tables.first().map_or(0, Vec::len);
        let (mut cos, mut sin) = (Vec::with_capacity(graph.rope_tables.len() * context * half), Vec::with_capacity(graph.rope_tables.len() * context * half));
        for table in &graph.rope_tables {
            for p in 0..context {
                for &f in table {
                    let (s, c) = (p as f64 * f).sin_cos();
                    cos.push(c as f32);
                    sin.push(s as f32);
                }
            }
        }
        cos.push(0.0);
        sin.push(0.0);
        let mut states = graph.states.iter().map(|&n| dev.alloc::<f32>(n.max(1))).collect::<Result<Vec<_>>>()?;
        for s in &mut states {
            s.zero()?;
        }
        Ok(Self {
            g,
            slot,
            bufs,
            rstd_of,
            rstd,
            quantised_of,
            quantised,
            caches,
            cos: dev.upload(&cos)?,
            sin: dev.upload(&sin)?,
            scores: dev.alloc(most_heads * context)?,
            inv: dev.alloc(most_heads)?,
            states,
            saved: Vec::new(),
            delta_qk: dev.alloc(most_qk)?,
            delta_beta: dev.alloc(most_v)?,
            delta_decay: dev.alloc(most_v)?,
            row: Vec::new(),
            context,
            len: 0,
        })
    }

    /// Tokens processed (the next token's position).
    pub fn len(&self) -> usize {
        self.len
    }

    /// Whether no token has been processed.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// The most positions the KV caches hold.
    pub fn context(&self) -> usize {
        self.context
    }

    fn buf(&self, v: usize) -> &Buffer<f32> {
        &self.bufs[self.slot[v]]
    }

    /// Runs `token` and returns its logits (`vocab` values; with a limited output vocabulary the
    /// other logits are `−∞`, as on the CPU).
    ///
    /// # Errors
    /// [`Error::Config`] for a token outside the vocabulary or a full cache; [`Error::Vulkan`] if the
    /// device fails. Nothing is changed on a configuration error.
    pub fn forward(&mut self, token: u32) -> Result<Vec<f32>> {
        Ok(self.run(token, true)?.expect("logits were asked for"))
    }

    /// Runs `token` for its keys, values and states only: the output head is not run and nothing
    /// is read back. The caches get the same bits as from [`VkGraphEngine::forward`].
    ///
    /// # Errors
    /// As [`VkGraphEngine::forward`].
    pub fn advance(&mut self, token: u32) -> Result<()> {
        self.run(token, false).map(|_| ())
    }

    /// Keeps at most `len` positions; with recurrent states, returns to the latest state saved at
    /// or before `len` (else 0). Returns the length kept.
    ///
    /// # Errors
    /// [`Error::Vulkan`] if restoring a state fails.
    pub fn truncate(&mut self, len: usize) -> Result<usize> {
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
                    s.copy_from_host(c)?;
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

    fn check(&self, tokens: &[u32]) -> Result<()> {
        if tokens.is_empty() {
            return Err(Error::Config("VkGraph: no tokens to run".into()));
        }
        if self.len + tokens.len() > self.context {
            return Err(Error::Config(format!("VkGraph: {} tokens do not fit: {} of {} positions are used", tokens.len(), self.len, self.context)));
        }
        if let Some(&bad) = tokens.iter().find(|&&t| t as usize >= self.g.graph.vocab) {
            return Err(Error::Config(format!("token id {bad} is outside the embedding table ({})", self.g.graph.vocab)));
        }
        Ok(())
    }

    /// Records `x`'s product with matrix `w` into `out`; `x` is quantised unless its 8-bit vector
    /// already holds it (`holder`: the node each 8-bit vector holds in this step).
    fn record_matmul(&self, cmd: &mut Commands, x: usize, w: usize, out: &Buffer<f32>, holder: &mut [usize]) -> Result<()> {
        let (g, ops) = (self.g, self.g.ops);
        let m = g.matrix(w);
        let qi = self.quantised_of[x];
        if m.quantised() && holder[qi] != x {
            ops.q8_quantize(cmd, self.buf(x), &self.quantised[qi])?;
            holder[qi] = x;
        }
        match m {
            GpuMatrix::Q8(q) => ops.q8_matvec(cmd, q, &self.quantised[qi], out),
            GpuMatrix::Q4(parts) => {
                let q = &self.quantised[qi];
                let (quants, scales) = q.buffers();
                let blocks = u32_of("blocks", q.cols() / Q8_BLOCK)?;
                for p in parts {
                    let args = [p.data.arg(), p.scales.as_ref().expect("Q4 scales").arg(), quants.arg(), scales.arg(), out.arg(), u32_of("rows", p.rows)?.into(), blocks.into(), u32_of("row", p.first)?.into()];
                    cmd.dispatch(g.kernel("Q4_MATVEC"), matvec_groups(p.rows, MATVEC_WG / 4), &args)?;
                }
                Ok(())
            }
            GpuMatrix::Float(parts, bf16) => {
                let kernel = g.kernel(if *bf16 { BF16_MATVEC } else { "FLOAT_MATVEC" });
                let cols = u32_of("columns", g.graph.nodes[x].width)?;
                for p in parts {
                    let args = [p.data.arg(), self.buf(x).arg(), out.arg(), u32_of("rows", p.rows)?.into(), cols.into(), u32_of("row", p.first)?.into()];
                    cmd.dispatch(kernel, matvec_groups(p.rows, MATVEC_WG / 8), &args)?;
                }
                Ok(())
            }
        }
    }

    /// One token through the graph at position `len`; with `logits`, also the output head (else
    /// only up to the first `LastRow`).
    fn run(&mut self, token: u32, logits: bool) -> Result<Option<Vec<f32>>> {
        self.check(&[token])?;
        let (g, graph) = (self.g, &self.g.graph);
        for (i, node) in graph.nodes.iter().enumerate() {
            if let Op::Embed { table } = node.op {
                let m = g.tables[table].as_ref().expect("kept for its Embed");
                let mut host = std::mem::take(&mut self.row);
                host.resize(node.width, 0.0);
                m.row(token as usize, &mut host).map_err(|e| Error::Config(format!("VkGraph: token {token}: {e}")))?;
                let r = self.bufs[self.slot[i]].copy_from_host(&host);
                self.row = host;
                r?;
            }
        }
        let (ops, pos) = (g.ops, self.len);
        let mut cmd = ops.device().commands()?;
        let mut holder = vec![usize::MAX; self.quantised.len()];
        for (i, node) in graph.nodes.iter().enumerate() {
            let (w, out) = (node.width, self.buf(i));
            let n = u32_of("values", w)?;
            match &node.op {
                Op::Embed { .. } => {}
                Op::RmsNorm { x, weight, eps, .. } => ops.rms_norm(&mut cmd, self.buf(*x), g.vector(*weight), out, &self.rstd[self.rstd_of[i]], *eps)?,
                Op::MatMul { x, w: m } => self.record_matmul(&mut cmd, *x, *m, out, &mut holder)?,
                Op::Rope { x, head_dim, rotary, table } => {
                    let args = [self.buf(*x).arg(), self.cos.arg(), self.sin.arg(), out.arg(), n.into(), u32_of("head_dim", *head_dim)?.into(), u32_of("rotary", *rotary)?.into(), u32_of("position", table * self.context + pos)?.into()];
                    cmd.dispatch(g.kernel("ROPE_PART"), groups(w), &args)?;
                }
                Op::Attention { q, k, v, heads, kv_heads, head_dim, cache, scale, window } => {
                    let (keys, values) = &self.caches[*cache];
                    let shape = AttentionShape { heads: *heads, kv_heads: *kv_heads, head_dim: *head_dim, position: pos, context: self.context, scale: *scale, window: *window };
                    let bufs = AttentionBuffers { q: self.buf(*q), k: self.buf(*k), v: self.buf(*v), keys, values, scores: &self.scores, inv: &self.inv, out };
                    record_attention(&mut cmd, &g.attention, &bufs, shape)?;
                }
                Op::Scale { x, factor } => cmd.dispatch(g.kernel("SCALE_OUT"), groups(w), &[self.buf(*x).arg(), out.arg(), n.into(), (*factor).into()])?,
                Op::GeluMul { gate, up } => cmd.dispatch(g.kernel("GELU_MUL"), groups(w), &[self.buf(*gate).arg(), self.buf(*up).arg(), out.arg(), n.into()])?,
                Op::SiluMul { gate, up } => ops.silu_mul(&mut cmd, self.buf(*gate), self.buf(*up), out)?,
                Op::Add { a, b } => ops.add(&mut cmd, self.buf(*a), self.buf(*b), out)?,
                Op::LastRow { .. } => {
                    if !logits {
                        cmd.submit()?;
                        self.len += 1;
                        return Ok(None);
                    }
                }
                Op::Deinterleave { x, chunk, part } => {
                    cmd.dispatch(g.kernel("DEINTERLEAVE"), groups(w), &[self.buf(*x).arg(), out.arg(), n.into(), u32_of("chunk", *chunk)?.into(), u32_of("part", *part)?.into()])?;
                }
                Op::SigmoidMul { x, gate } => cmd.dispatch(g.kernel("SIGMOID_MUL"), groups(w), &[self.buf(*x).arg(), self.buf(*gate).arg(), out.arg(), n.into()])?,
                Op::GatedRmsNorm { x, gate, weight, eps, group } => {
                    let rows = w / group;
                    let args = [self.buf(*x).arg(), self.buf(*gate).arg(), g.vector(*weight).arg(), out.arg(), u32_of("rows", rows)?.into(), u32_of("group", *group)?.into(), (*eps).into()];
                    cmd.dispatch(g.kernel("GATED_RMS_NORM"), [rows.clamp(1, MAX_GROUPS) as u32, 1, 1], &args)?;
                }
                Op::CausalConvSilu { x, taps, kernel, state } => {
                    let args = [self.buf(*x).arg(), g.vector(*taps).arg(), self.states[*state].arg(), out.arg(), n.into(), u32_of("kernel", *kernel)?.into()];
                    cmd.dispatch(g.kernel("CONV_SILU"), groups(w), &args)?;
                }
                Op::DeltaRule { qkv, b, a, a_log, dt_bias, sizes, state } => {
                    let (nk, nv, dk, dv) = (u32_of("key heads", sizes.key_heads)?, u32_of("value heads", sizes.value_heads)?, u32_of("key dim", sizes.key_dim)?, u32_of("value dim", sizes.value_dim)?);
                    let q_scale = 1.0 / (sizes.key_dim as f32).sqrt();
                    let mut args = vec![self.buf(*qkv).arg(), self.delta_qk.arg(), self.buf(*b).arg(), self.buf(*a).arg(), g.vector(*a_log).arg(), g.vector(*dt_bias).arg(), self.delta_beta.arg(), self.delta_decay.arg()];
                    args.extend([KernelArg::from(nk), nv.into(), dk.into(), q_scale.into()]);
                    cmd.dispatch(g.kernel("DELTA_PREP"), [nk + nv, 1, 1], &args)?;
                    let args = [self.delta_qk.arg(), self.buf(*qkv).arg(), self.delta_beta.arg(), self.delta_decay.arg(), self.states[*state].arg(), out.arg(), nk.into(), nv.into(), dk.into(), dv.into()];
                    cmd.dispatch(g.kernel(DELTA_STEP), [nv, 1, 1], &args)?;
                }
            }
        }
        cmd.submit()?;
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

    /// Runs `tokens` one by one (the ones before the last only for their keys, values and states)
    /// and returns the last one's logits; with recurrent states, saves them afterwards when there
    /// were several tokens (for [`VkGraphEngine::truncate`]).
    ///
    /// # Errors
    /// [`Error::Config`] for no tokens, a token outside the vocabulary or too many tokens for the
    /// cache (nothing is run then); [`Error::Vulkan`].
    pub fn forward_all(&mut self, tokens: &[u32]) -> Result<Vec<f32>> {
        self.check(tokens)?;
        let (&last, first) = tokens.split_last().expect("checked: not empty");
        for &t in first {
            self.advance(t)?;
        }
        let logits = self.forward(last)?;
        if tokens.len() > 1 && !self.states.is_empty() {
            if self.saved.len() == SAVED_STATES {
                self.saved.remove(0);
            }
            let copies = self.states.iter().map(Buffer::download).collect::<Result<Vec<_>>>()?;
            self.saved.push((self.len, copies));
        }
        Ok(logits)
    }
}

impl Engine for VkGraphEngine<'_> {
    fn forward(&mut self, tokens: &[u32]) -> rust_llm::Result<Vec<f32>> {
        self.forward_all(tokens).map_err(to_llm)
    }

    fn truncate(&mut self, len: usize) -> usize {
        // a device failure here leaves the cache empty: the caller then feeds from 0
        VkGraphEngine::truncate(self, len).unwrap_or_else(|_| {
            self.len = 0;
            0
        })
    }
}

impl Model for VkGraph<'_> {
    fn config(&self) -> &Qwen3Config {
        &self.config
    }

    fn engine(&self, context: usize) -> rust_llm::Result<Box<dyn Engine + '_>> {
        Ok(Box::new(VkGraphEngine::new(self, context).map_err(to_llm)?))
    }
}
