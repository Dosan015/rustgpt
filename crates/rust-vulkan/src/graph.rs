//! The Vulkan executor of rust-llm's graph engine (SPEC §5i, stage E6): a `rust_llm::graph::Graph`
//! run on a Vulkan device (integrated GPUs, phone GPUs, lavapipe), every node recorded into one
//! [`Commands`] batch. A call with several tokens (a prompt) runs them in passes of up to
//! [`PREFILL_CHUNK`] rows: the products read each weight once for several tokens, while every
//! token keeps the arithmetic of a one-token step, so the logits, caches and states equal those
//! of feeding the tokens one by one bit for bit. A new architecture needs only a graph builder in rust-llm;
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
use rust_llm::qwen3::{KvPrecision, Matrix, Qwen3Config};
use rust_llm::rglm::Rglm;
use rust_llm::session::{Engine, Model};

use crate::decode::{record_attention, record_attention_rows, to_llm, AttentionBuffers, AttentionShape, Kernels as AttentionKernels, RowKernels};
use crate::kernel::{Commands, Kernel, KernelArg};
use crate::ops::{source, Ops, Q8Vector, Q8Weights, Q8_BLOCK};
use crate::{Buffer, DeviceInfo, Error, Result};

const GRAPH: &str = include_str!("kernels/graph.comp");

/// Invocations per workgroup of the element-wise kernels (they stride over the work).
const GROUP: usize = 256;
/// Most workgroups of one element-wise dispatch.
const MAX_GROUPS: usize = 65_535;
/// Workgroups of the matrix–vector products (they stride over the rows).
const MATVEC_GROUPS: usize = 256;
/// Invocations per workgroup of the products.
const MATVEC_WG: usize = 64;
/// Most tokens of one prompt pass (rows of every value before the `LastRow`).
pub const PREFILL_CHUNK: usize = 32;
/// Most attention scores of one pass (`rows · heads · context`); longer contexts get fewer rows.
const MAX_SCORES: usize = 1 << 24;
/// Tokens the multi-token `Q4_0`/float products keep per invocation (`Q4_TOKENS`, `FLOAT_TOKENS`).
const MATMUL_TOKENS: &str = "4u";
/// Dispatches recorded before a step's first flush (`Commands::flush`: the GPU starts on them
/// while the host records the rest), and between later flushes.
const FLUSH_FIRST: usize = 32;
const FLUSH_EVERY: usize = 128;
/// Dispatches × rows of one flushed batch in a prompt pass: with `rows` tokens a batch holds
/// `FLUSH_ROWS / rows` dispatches (at most [`FLUSH_EVERY`]). On Adreno 512 Qwen3-1.7B Q8 passes
/// of 25+ rows with 128 dispatches a batch lost part of their work (24 rows, ≈ 1.6 s a batch, did
/// not; presumably the driver stops a command buffer that runs too long); 1024 keeps such a
/// batch ≈ 3× shorter.
const FLUSH_ROWS: usize = 1024;
/// Tokens per invocation of `Q4_MATMUL` with integer dot products.
const INT_DOT_TOKENS: &str = "8u";
/// Blocks of the x tile `Q4_MATMUL` with integer dot products keeps in shared memory (a multiple of 4).
const INT_DOT_X_CHUNK: &str = "24u";
/// Intel's PCI vendor id.
const VENDOR_INTEL: u32 = 0x8086;

/// Rows per group of four lane invocations in `Q4_MATVEC` on a device, with the kernel's define
/// (examples/vk_q4_gemv, one Qwen3-1.7B token's layer products): Intel UHD (TGL GT2, 2026-12-27)
/// 2 rows 26.8 ms, 1 row 31.0, 4 rows 33.9 (k/v with 1024 rows fill too few workgroups); Adreno 512
/// 4 rows fastest (2 and 8 slower). Other devices are unmeasured and get 4. Same bits for any value.
fn q4_matvec_rows(info: &DeviceInfo) -> (usize, &'static str) {
    if info.vendor_id == VENDOR_INTEL { (2, "2u") } else { (4, "4u") }
}
/// Rows of one `Q4_MATMUL` workgroup (`Q4_ROWS` rows per group of four invocations).
const Q4_MATMUL_ROWS: usize = MATVEC_WG / 4 * 4;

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
    /// The attention of several rows (prompt passes).
    rows: RowKernels,
    /// How the engines made from now on store keys and values ([`VkGraph::set_kv_precision`]).
    kv: KvPrecision,
    /// The one-token and row attention kernels for a bf16 cache, compiled when first asked for.
    attention16: Option<(AttentionKernels, RowKernels)>,
    /// Whether prompt products sum 8-bit quants with integer dot products
    /// ([`Ops::integer_dot_product`] when the graph was built).
    integer_dot: bool,
    /// Rows per group of four invocations of `Q4_MATVEC` (`q4_matvec_rows`).
    q4_rows: usize,
}

impl std::fmt::Debug for VkGraph<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "VkGraph({} nodes, {:?})", self.graph.nodes.len(), self.ops.device())
    }
}

/// The 8-bit quants of a prompt pass's rows: exact floats, or packed four to a word for integer
/// dot products.
enum RowQuants {
    Floats(Buffer<f32>),
    Packed(Buffer<u32>),
}

impl RowQuants {
    fn arg(&self) -> crate::KernelArg<'_> {
        match self {
            Self::Floats(b) => b.arg(),
            Self::Packed(b) => b.arg(),
        }
    }
}

/// One KV cache of an engine: keys and values as f32, or as bf16 two to a word.
enum KvStore {
    F32(Buffer<f32>, Buffer<f32>),
    Bf16(Buffer<u32>, Buffer<u32>),
}

/// A `graph.comp` kernel: name, extra defines, invocations per workgroup.
type KernelSpec = (&'static str, &'static [(&'static str, &'static str)], &'static str);

/// The `graph.comp` kernels.
const KERNELS: [KernelSpec; 15] = [
    ("MOE_GATHER", &[], "256u"),
    ("MOE_SCATTER", &[], "256u"),
    ("Q4_MATVEC", &[], "64u"),
    ("Q4_MATMUL", &[("Q4_TOKENS", MATMUL_TOKENS), ("Q4_ROWS", "4u")], "64u"),
    ("FLOAT_MATVEC", &[], "64u"),
    ("FLOAT_MATMUL", &[("FLOAT_TOKENS", MATMUL_TOKENS)], "64u"),
    ("ROW_COPY", &[], "256u"),
    ("ROPE_PART", &[], "256u"),
    ("SCALE_OUT", &[], "256u"),
    ("GELU_MUL", &[], "256u"),
    ("DEINTERLEAVE", &[], "256u"),
    ("SIGMOID_MUL", &[], "256u"),
    ("GATED_RMS_NORM", &[("ROW_REDUCE", "1")], "32u"),
    ("CONV_SILU", &[], "256u"),
    ("DELTA_PREP", &[("ROW_REDUCE", "1")], "64u"),
];

/// The bf16 products (`FLOAT_MATVEC`/`FLOAT_MATMUL` with `BF16`) and the delta rule's step.
const BF16_MATVEC: &str = "BF16_MATVEC";
const BF16_MATMUL: &str = "BF16_MATMUL";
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
        let mut needed: Vec<&'static str> = vec!["ROW_COPY"];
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
                Op::Attention { heads, kv_heads, head_dim, cache, window, .. } => {
                    if *head_dim == 0 || *kv_heads == 0 || heads % kv_heads != 0 || *window == Some(0) {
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
                Op::Moe { router, experts, .. } => {
                    for &w in experts.iter().flatten().chain(std::iter::once(router)) {
                        multiplied[w] = true;
                    }
                    needed.push("MOE_GATHER");
                    Some("MOE_SCATTER")
                }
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
                        needed.extend(match &gm {
                            GpuMatrix::Q8(_) => [""; 2],
                            GpuMatrix::Q4(_) => ["Q4_MATVEC", "Q4_MATMUL"],
                            GpuMatrix::Float(_, false) => ["FLOAT_MATVEC", "FLOAT_MATMUL"],
                            GpuMatrix::Float(_, true) => [BF16_MATVEC, BF16_MATMUL],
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
        let integer_dot = ops.integer_dot_product();
        let q4_rows = q4_matvec_rows(ops.device().info());
        let mut kernels = HashMap::new();
        needed.sort_unstable();
        needed.dedup();
        for name in needed.into_iter().filter(|n| !n.is_empty()) {
            let (body, mut defines, wg) = match name {
                BF16_MATVEC => ("FLOAT_MATVEC", vec![("BF16", "1")], "64u"),
                BF16_MATMUL => ("FLOAT_MATMUL", vec![("BF16", "1"), ("FLOAT_TOKENS", MATMUL_TOKENS)], "64u"),
                DELTA_STEP => (DELTA_STEP, vec![], "128u"),
                _ => {
                    let &(n, extra, wg) = KERNELS.iter().find(|k| k.0 == name).expect("a listed kernel");
                    (n, extra.to_vec(), wg)
                }
            };
            defines.push((body, "1"));
            defines.push(("WG", wg));
            if name == "Q4_MATVEC" {
                defines.push(("Q4_ROWS", q4_rows.1));
            }
            if integer_dot && name == "Q4_MATMUL" {
                defines.retain(|d| d.0 != "Q4_TOKENS");
                defines.extend([("INT_DOT", "1"), ("Q4_TOKENS", INT_DOT_TOKENS), ("XCHUNK", INT_DOT_X_CHUNK)]);
            }
            kernels.insert(name, ops.device().compile(&source(GRAPH), &format!("graph.comp ({name})"), &defines)?);
        }
        Ok(Self { attention: AttentionKernels::attention(ops)?, rows: RowKernels::new(ops)?, kv: KvPrecision::F32, attention16: None, ops, config, graph, matrices, vectors, tables, widths, kernels, integer_dot, q4_rows: q4_rows.0 })
    }

    /// The model's configuration.
    pub fn config(&self) -> &Qwen3Config {
        &self.config
    }

    /// How the engines made from now on ([`VkGraphEngine::new`]) store keys and values:
    /// [`KvPrecision::F32`] (the default) or [`KvPrecision::Bf16`], rounded to nearest even once
    /// when stored and widened exactly when read: half the cache memory and reading time,
    /// the arithmetic of rust-llm's `Qwen3` with the same precision, slightly different logits
    /// from the f32 cache. Engines already made keep theirs.
    ///
    /// # Errors
    /// [`Error::Config`] for a bf16 cache when a head is not a multiple of 4 wide;
    /// [`Error::Compile`] or [`Error::Vulkan`] from compiling its kernels.
    pub fn set_kv_precision(&mut self, precision: KvPrecision) -> Result<()> {
        if precision == KvPrecision::Bf16 && self.attention16.is_none() {
            if let Some(hd) = self.graph.nodes.iter().find_map(|n| match n.op { Op::Attention { head_dim, .. } if !head_dim.is_multiple_of(4) => Some(head_dim), _ => None }) {
                return Err(Error::Config(format!("VkGraph: a bf16 KV cache needs heads a multiple of 4 wide, not {hd}")));
            }
            self.attention16 = Some((AttentionKernels::attention_with(self.ops, true)?, RowKernels::new_with(self.ops, true)?));
        }
        self.kv = precision;
        Ok(())
    }

    /// How the engines made from now on store keys and values.
    pub fn kv_precision(&self) -> KvPrecision {
        self.kv
    }

    /// Device memory of the weights, in bytes.
    pub fn device_bytes(&self) -> usize {
        self.matrices.iter().flatten().map(GpuMatrix::bytes).sum::<usize>() + self.vectors.iter().flatten().map(|v| 4 * v.len()).sum::<usize>()
    }

    fn matrix(&self, w: usize) -> &GpuMatrix {
        self.matrices[w].as_ref().expect("uploaded for its MatMul")
    }

    /// Rows of an uploaded matrix.
    fn matrix_rows(&self, w: usize) -> usize {
        match self.matrix(w) {
            GpuMatrix::Q8(q) => q.rows(),
            GpuMatrix::Q4(parts) | GpuMatrix::Float(parts, _) => parts.iter().map(|p| p.rows).sum(),
        }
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

/// The buffers of `Op::Moe`, sized for the widest layer and a pass of `chunk` rows: router logits,
/// one expert's gathered rows, its gate/up/activation and output rows, the routing table (rows
/// grouped by expert) and weights, and 8-bit copies of product inputs of the model width `d` and
/// the expert width (one token, and a pass's rows; none for a width that is not a multiple of 32).
struct MoeScratch {
    d: usize,
    logits: Buffer<f32>,
    x: Buffer<f32>,
    gate: Buffer<f32>,
    up: Buffer<f32>,
    act: Buffer<f32>,
    y: Buffer<f32>,
    idx: Buffer<u32>,
    weights: Buffer<f32>,
    q_d: Option<Q8Vector>,
    qr_d: Option<(RowQuants, Buffer<f32>)>,
    q_e: Option<Q8Vector>,
    qr_e: Option<(RowQuants, Buffer<f32>)>,
}

/// One conversation on a [`VkGraph`]: node values in a pool of buffers (a buffer of the same size
/// is reused once its node's last reader has run), sized for a prompt pass of `chunk` rows before
/// the `LastRow` and one row after it; the 8-bit copies of the values products read (one per
/// width: a packed vector for one token, exact-float quants for a pass); RMSNorm's per-row factors
/// (never read: one per row count); the KV caches, the RoPE tables and the recurrent states.
pub struct VkGraphEngine<'g> {
    g: &'g VkGraph<'g>,
    /// The pool buffer of each node.
    slot: Vec<usize>,
    bufs: Vec<Buffer<f32>>,
    /// Whether a node has a row per token of the pass (else one row: after the `LastRow`).
    multi: Vec<bool>,
    /// Rows of one prompt pass.
    chunk: usize,
    /// The `rstd` buffer of each RMSNorm node.
    rstd_of: Vec<usize>,
    rstd: Vec<Buffer<f32>>,
    /// The 8-bit vector each product input is quantised into (one token), and the quants and
    /// scales of a pass's rows, by the same index.
    quantised_of: Vec<usize>,
    quantised: Vec<Q8Vector>,
    quantised_rows: Vec<(RowQuants, Buffer<f32>)>,
    caches: Vec<KvStore>,
    cos: Buffer<f32>,
    sin: Buffer<f32>,
    /// `[rows, heads, context]` scores and `rows · heads` inverse sums.
    scores: Buffer<f32>,
    inv: Buffer<f32>,
    states: Vec<Buffer<f32>>,
    /// States saved after calls with several tokens: (length, host copies).
    saved: Vec<(usize, Vec<Vec<f32>>)>,
    /// The delta rule's normalised q|k and per-head scalars (sized for the widest layer).
    delta_qk: Buffer<f32>,
    delta_beta: Buffer<f32>,
    delta_decay: Buffer<f32>,
    /// Mixture-of-experts scratch (none without `Op::Moe`).
    moe: Option<MoeScratch>,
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
    /// An engine with KV caches for `context` positions, stored as the graph's
    /// [`VkGraph::kv_precision`] says.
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
        // rows: one per token before the LastRow, one after it
        let mut multi = Vec::with_capacity(nodes.len());
        for node in nodes {
            let m = match node.op {
                Op::Embed { .. } => true,
                Op::LastRow { .. } => false,
                _ => node.op.inputs().iter().any(|&x| multi[x]),
            };
            multi.push(m);
        }
        let (mut most_heads, mut most_qk, mut most_v) = (1, 1, 1);
        // (experts, model width, expert width, experts per row) of the widest mixture
        let mut moe_dims: Option<(usize, usize, usize, usize)> = None;
        for node in nodes {
            if let Op::Moe { x, experts, top_k, .. } = &node.op {
                let (d, es) = (nodes[*x].width, experts.first().map_or(0, |e| g.matrix_rows(e[0])));
                moe_dims = Some(moe_dims.map_or((experts.len(), d, es, *top_k), |(e, dd, ee, k)| (e.max(experts.len()), dd.max(d), ee.max(es), k.max(*top_k))));
            }
            match node.op {
                Op::Attention { heads, .. } => most_heads = most_heads.max(heads),
                Op::DeltaRule { sizes, .. } => {
                    most_qk = most_qk.max(2 * sizes.key_heads * sizes.key_dim);
                    most_v = most_v.max(sizes.value_heads);
                }
                _ => {}
            }
        }
        let chunk = PREFILL_CHUNK.min((MAX_SCORES / (most_heads * context)).max(1));
        let rows_of = |i: usize| if multi[i] { chunk } else { 1 };
        // buffers by liveness: a node's buffer is free once its last reader has run (never while
        // that reader runs: its inputs are still live); the graph's output is kept
        let mut last_use: Vec<usize> = (0..nodes.len()).collect();
        for (i, node) in nodes.iter().enumerate() {
            for x in node.op.inputs() {
                last_use[x] = i;
            }
        }
        last_use[nodes.len() - 1] = usize::MAX;
        let mut by_end: Vec<Vec<usize>> = vec![Vec::new(); nodes.len() + 1];
        let (mut slot, mut bufs, mut free): (Vec<usize>, Vec<Buffer<f32>>, Vec<usize>) = (Vec::with_capacity(nodes.len()), Vec::new(), Vec::new());
        let (mut rstd_of, mut rstd, mut quantised_of) = (vec![usize::MAX; nodes.len()], Vec::<Buffer<f32>>::new(), vec![usize::MAX; nodes.len()]);
        let (mut quantised, mut quantised_rows) = (Vec::<Q8Vector>::new(), Vec::<(RowQuants, Buffer<f32>)>::new());
        for (i, node) in nodes.iter().enumerate() {
            free.extend(by_end[i].drain(..).map(|n| slot[n]));
            let need = (rows_of(i) * node.width).max(1);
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
            match node.op {
                Op::RmsNorm { group, .. } => {
                    let rows = (rows_of(i) * node.width / group).max(1);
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
                            let quants = if g.integer_dot { RowQuants::Packed(dev.alloc::<u32>(chunk * width / 4)?) } else { RowQuants::Floats(dev.alloc::<f32>(chunk * width)?) };
                            quantised_rows.push((quants, dev.alloc::<f32>(chunk * width / Q8_BLOCK)?));
                            quantised.len() - 1
                        }
                    };
                }
                _ => {}
            }
        }
        let caches = g
            .widths
            .iter()
            .map(|&w| {
                Ok(match g.kv {
                    KvPrecision::F32 => KvStore::F32(dev.alloc(context * w)?, dev.alloc(context * w)?),
                    // widths are multiples of 4 here (set_kv_precision): two values a word
                    KvPrecision::Bf16 => KvStore::Bf16(dev.alloc((context * w).div_ceil(2))?, dev.alloc((context * w).div_ceil(2))?),
                })
            })
            .collect::<Result<Vec<_>>>()?;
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
        let rows_quants = |width: usize| -> Result<Option<(RowQuants, Buffer<f32>)>> {
            if !width.is_multiple_of(Q8_BLOCK) {
                return Ok(None);
            }
            let quants = if g.integer_dot { RowQuants::Packed(dev.alloc::<u32>(chunk * width / 4)?) } else { RowQuants::Floats(dev.alloc::<f32>(chunk * width)?) };
            Ok(Some((quants, dev.alloc::<f32>(chunk * width / Q8_BLOCK)?)))
        };
        let moe = match moe_dims {
            Some((e, d, es, k)) => Some(MoeScratch {
                d,
                logits: dev.alloc(chunk * e)?,
                x: dev.alloc(chunk * d)?,
                gate: dev.alloc(chunk * es)?,
                up: dev.alloc(chunk * es)?,
                act: dev.alloc(chunk * es)?,
                y: dev.alloc(chunk * d)?,
                idx: dev.alloc(chunk * k)?,
                weights: dev.alloc(chunk * k)?,
                q_d: if d.is_multiple_of(Q8_BLOCK) { Some(g.ops.q8_vector(d)?) } else { None },
                qr_d: rows_quants(d)?,
                q_e: if es.is_multiple_of(Q8_BLOCK) { Some(g.ops.q8_vector(es)?) } else { None },
                qr_e: rows_quants(es)?,
            }),
            None => None,
        };
        let mut states = graph.states.iter().map(|&n| dev.alloc::<f32>(n.max(1))).collect::<Result<Vec<_>>>()?;
        for s in &mut states {
            s.zero()?;
        }
        Ok(Self {
            g,
            slot,
            bufs,
            multi,
            chunk,
            rstd_of,
            rstd,
            quantised_of,
            quantised,
            quantised_rows,
            caches,
            cos: dev.upload(&cos)?,
            sin: dev.upload(&sin)?,
            scores: dev.alloc(chunk * most_heads * context)?,
            inv: dev.alloc(chunk * most_heads)?,
            states,
            saved: Vec::new(),
            delta_qk: dev.alloc(most_qk)?,
            delta_beta: dev.alloc(most_v)?,
            delta_decay: dev.alloc(most_v)?,
            moe,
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

    /// Tokens of one prompt pass ([`PREFILL_CHUNK`], fewer for long contexts).
    pub fn chunk(&self) -> usize {
        self.chunk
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
        Ok(self.run(&[token], true)?.expect("logits were asked for"))
    }

    /// Runs `token` for its keys, values and states only: the output head is not run and nothing
    /// is read back. The caches get the same bits as from [`VkGraphEngine::forward`].
    ///
    /// # Errors
    /// As [`VkGraphEngine::forward`].
    pub fn advance(&mut self, token: u32) -> Result<()> {
        self.run(&[token], false).map(|_| ())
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

    /// Records `x`'s product with matrix `w` into `out` for one token; `x` is quantised unless its
    /// 8-bit vector already holds it (`holder`: the node each 8-bit vector holds in this step).
    fn record_matmul(&self, cmd: &mut Commands, x: usize, w: usize, out: &Buffer<f32>, holder: &mut [usize]) -> Result<()> {
        let qi = self.quantised_of[x];
        let quantise = self.g.matrix(w).quantised() && holder[qi] != x;
        if quantise {
            holder[qi] = x;
        }
        self.record_product(cmd, self.buf(x), self.g.graph.nodes[x].width, w, out, self.quantised.get(qi), quantise)
    }

    /// One token's product of the first `width` values of `x` with matrix `w` into `out`: quantised
    /// matrices read the 8-bit vector `q` (filled from `x` first when `quantise`), float ones `x`.
    #[allow(clippy::too_many_arguments)]
    fn record_product(&self, cmd: &mut Commands, x: &Buffer<f32>, width: usize, w: usize, out: &Buffer<f32>, q: Option<&Q8Vector>, quantise: bool) -> Result<()> {
        let (g, ops) = (self.g, self.g.ops);
        let m = g.matrix(w);
        let q8 = || q.ok_or_else(|| Error::Config(format!("VkGraph: a quantised product's input of width {width} is not a multiple of {Q8_BLOCK}")));
        if m.quantised() && quantise {
            ops.q8_quantize_prefix(cmd, x, q8()?)?;
        }
        match m {
            GpuMatrix::Q8(qm) => ops.q8_matvec_prefix(cmd, qm, q8()?, out),
            GpuMatrix::Q4(parts) => {
                let q = q8()?;
                let (quants, scales) = q.buffers();
                let blocks = u32_of("blocks", q.cols() / Q8_BLOCK)?;
                for p in parts {
                    let args = [p.data.arg(), p.scales.as_ref().expect("Q4 scales").arg(), quants.arg(), scales.arg(), out.arg(), u32_of("rows", p.rows)?.into(), blocks.into(), u32_of("row", p.first)?.into()];
                    cmd.dispatch(g.kernel("Q4_MATVEC"), matvec_groups(p.rows, MATVEC_WG / 4 * g.q4_rows), &args)?;
                }
                Ok(())
            }
            GpuMatrix::Float(parts, bf16) => {
                let kernel = g.kernel(if *bf16 { BF16_MATVEC } else { "FLOAT_MATVEC" });
                let cols = u32_of("columns", width)?;
                for p in parts {
                    let args = [p.data.arg(), x.arg(), out.arg(), u32_of("rows", p.rows)?.into(), cols.into(), u32_of("row", p.first)?.into()];
                    cmd.dispatch(kernel, matvec_groups(p.rows, MATVEC_WG / 8), &args)?;
                }
                Ok(())
            }
        }
    }

    /// [`VkGraphEngine::record_matmul`] for `rows` tokens: `out` gets one row of `ld` values per
    /// token, each with the bits of the one-token product.
    #[allow(clippy::too_many_arguments)]
    fn record_matmul_rows(&self, cmd: &mut Commands, x: usize, w: usize, out: &Buffer<f32>, rows: usize, ld: usize, holder: &mut [usize]) -> Result<()> {
        let qi = self.quantised_of[x];
        let quantise = self.g.matrix(w).quantised() && holder[qi] != x;
        if quantise {
            holder[qi] = x;
        }
        self.record_product_rows(cmd, self.buf(x), self.g.graph.nodes[x].width, w, out, rows, ld, self.quantised_rows.get(qi), quantise)
    }

    /// [`VkGraphEngine::record_product`] for `rows` rows of `width` values of `x`, with the rows'
    /// quants `q`.
    #[allow(clippy::too_many_arguments)]
    fn record_product_rows(&self, cmd: &mut Commands, x: &Buffer<f32>, width: usize, w: usize, out: &Buffer<f32>, rows: usize, ld: usize, q: Option<&(RowQuants, Buffer<f32>)>, quantise: bool) -> Result<()> {
        let (g, ops) = (self.g, self.g.ops);
        let m = g.matrix(w);
        let q8 = || q.ok_or_else(|| Error::Config(format!("VkGraph: a quantised product's input of width {width} is not a multiple of {Q8_BLOCK}")));
        if m.quantised() && quantise {
            match q8()? {
                (RowQuants::Floats(quants), scales) => ops.q8_quantize_floats(cmd, x, quants, scales, rows * width)?,
                (RowQuants::Packed(quants), scales) => ops.q8_quantize_packed(cmd, x, quants, scales, rows * width)?,
            }
        }
        let (tokens, ldu) = (u32_of("tokens", rows)?, u32_of("output width", ld)?);
        match m {
            GpuMatrix::Q8(qm) => match q8()? {
                (RowQuants::Floats(quants), scales) => ops.q8_matmul(cmd, qm, quants, scales, out, rows, ld),
                (RowQuants::Packed(quants), scales) => ops.q8_matmul(cmd, qm, quants, scales, out, rows, ld),
            },
            GpuMatrix::Q4(parts) => {
                let (quants, scales) = q8()?;
                let blocks = u32_of("blocks", width / Q8_BLOCK)?;
                for p in parts {
                    let args = [p.data.arg(), p.scales.as_ref().expect("Q4 scales").arg(), quants.arg(), scales.arg(), out.arg(), u32_of("rows", p.rows)?.into(), blocks.into(), u32_of("row", p.first)?.into(), tokens.into(), ldu.into()];
                    cmd.dispatch(g.kernel("Q4_MATMUL"), matvec_groups(p.rows, Q4_MATMUL_ROWS), &args)?;
                }
                Ok(())
            }
            GpuMatrix::Float(parts, bf16) => {
                let kernel = g.kernel(if *bf16 { BF16_MATMUL } else { "FLOAT_MATMUL" });
                let cols = u32_of("columns", width)?;
                for p in parts {
                    let args = [p.data.arg(), x.arg(), out.arg(), u32_of("rows", p.rows)?.into(), cols.into(), u32_of("row", p.first)?.into(), tokens.into(), ldu.into()];
                    cmd.dispatch(kernel, matvec_groups(p.rows, MATVEC_WG / 8), &args)?;
                }
                Ok(())
            }
        }
    }

    /// One product of `rows` rows (one row: the one-token kernels), quantising `x` into the MoE
    /// scratch's buffers of its width.
    #[allow(clippy::too_many_arguments)]
    fn moe_product(&self, cmd: &mut Commands, s: &MoeScratch, x: &Buffer<f32>, width: usize, w: usize, out: &Buffer<f32>, rows: usize) -> Result<()> {
        let (one, many) = if width == s.d { (&s.q_d, &s.qr_d) } else { (&s.q_e, &s.qr_e) };
        if rows == 1 {
            self.record_product(cmd, x, width, w, out, one.as_ref(), true)
        } else {
            self.record_product_rows(cmd, x, width, w, out, rows, self.g.matrix_rows(w), many.as_ref(), true)
        }
    }

    /// `Op::Moe` for `rows` rows of node `x` into node `node`: the router's logits are read back
    /// (the recorded work is submitted and waited for) and routed on the host as on the CPU
    /// (`rust_llm::graph::route`); then each chosen expert, in ascending order, gathers its rows,
    /// runs its gate/up/down products on them together and adds them, times their weights, to the
    /// zeroed output. Every row keeps the arithmetic of a one-token step.
    #[allow(clippy::too_many_arguments)]
    fn record_moe(&mut self, cmd: &mut Commands, node: usize, x: usize, router: usize, experts: &[[usize; 3]], top_k: usize, normalize: bool, rows: usize) -> Result<()> {
        let (g, ops) = (self.g, self.g.ops);
        let d = g.graph.nodes[x].width;
        let n = experts.len();
        let mut s = self.moe.take().expect("allocated for the mixtures of experts");
        let result = (|| -> Result<()> {
            self.moe_product(cmd, &s, self.buf(x), d, router, &s.logits, rows)?;
            std::mem::replace(cmd, ops.device().commands()?).submit()?;
            let logits = s.logits.download()?;
            let mut members: Vec<Vec<(u32, f32)>> = vec![Vec::new(); n];
            for (r, l) in logits[..rows * n].chunks_exact(n).enumerate() {
                let (picked, weights) = rust_llm::graph::route(l, top_k, normalize);
                for (e, w) in picked.into_iter().zip(weights) {
                    members[e].push((r as u32, w));
                }
            }
            let (idx, wts): (Vec<u32>, Vec<f32>) = members.iter().flatten().copied().unzip();
            s.idx.copy_from_host_at(0, &idx)?;
            s.weights.copy_from_host_at(0, &wts)?;
            let slot = self.slot[node];
            self.bufs[slot].zero()?;
            let (out, xb) = (self.buf(node), self.buf(x));
            let du = u32_of("width", d)?;
            let mut offset = 0usize;
            for (e, m) in members.iter().enumerate() {
                if m.is_empty() {
                    continue;
                }
                let (count, [wg, wu, wd]) = (m.len(), experts[e]);
                let es = g.matrix_rows(wg);
                let (ou, cu) = (u32_of("offset", offset)?, u32_of("count", count)?);
                cmd.dispatch(g.kernel("MOE_GATHER"), groups(count * d), &[xb.arg(), s.idx.arg(), s.x.arg(), ou.into(), cu.into(), du.into()])?;
                self.moe_product(cmd, &s, &s.x, d, wg, &s.gate, count)?;
                self.moe_product(cmd, &s, &s.x, d, wu, &s.up, count)?;
                ops.silu_mul_n(cmd, &s.gate, &s.up, &s.act, count * es)?;
                self.moe_product(cmd, &s, &s.act, es, wd, &s.y, count)?;
                cmd.dispatch(g.kernel("MOE_SCATTER"), groups(count * d), &[s.y.arg(), s.idx.arg(), s.weights.arg(), out.arg(), ou.into(), cu.into(), du.into()])?;
                offset += count;
            }
            Ok(())
        })();
        self.moe = Some(s);
        result
    }

    /// `tokens` (at most a pass) through the graph at positions `len ..`; with `logits`, also the
    /// output head on the last token (else only up to the first `LastRow`). Every node before the
    /// `LastRow` has a row per token, each computed as in a one-token step.
    fn run(&mut self, tokens: &[u32], logits: bool) -> Result<Option<Vec<f32>>> {
        self.check(tokens)?;
        let rows = tokens.len();
        if rows > self.chunk {
            return Err(Error::Config(format!("VkGraph: {rows} tokens in one pass (at most {})", self.chunk)));
        }
        let (g, graph) = (self.g, &self.g.graph);
        for (i, node) in graph.nodes.iter().enumerate() {
            if let Op::Embed { table } = node.op {
                let m = g.tables[table].as_ref().expect("kept for its Embed");
                let w = node.width;
                let mut host = std::mem::take(&mut self.row);
                host.resize(rows * w, 0.0);
                let mut r = Ok(());
                for (t, row) in tokens.iter().zip(host.chunks_exact_mut(w)) {
                    if let Err(e) = m.row(*t as usize, row) {
                        r = Err(Error::Config(format!("VkGraph: token {t}: {e}")));
                        break;
                    }
                }
                let r = r.and_then(|()| self.bufs[self.slot[i]].copy_from_host_at(0, &host));
                self.row = host;
                r?;
            }
        }
        let (ops, pos) = (g.ops, self.len);
        let mut cmd = ops.device().commands()?;
        let mut holder = vec![usize::MAX; self.quantised.len()];
        let mut holder_rows = vec![usize::MAX; self.quantised.len()];
        let every = (FLUSH_ROWS / rows).clamp(1, FLUSH_EVERY);
        let mut next_flush = FLUSH_FIRST.min(every);
        for (i, node) in graph.nodes.iter().enumerate() {
            // start the GPU on what is recorded while the host records the rest, and keep each
            // batch short enough for drivers that stop long submissions
            if cmd.len() >= next_flush {
                cmd.flush()?;
                next_flush = cmd.len() + every;
            }
            let rr = if self.multi[i] { rows } else { 1 };
            let (w, out) = (node.width, self.buf(i));
            let n = u32_of("values", rr * w)?;
            let nn = rr * w;
            match &node.op {
                Op::Embed { .. } => {}
                Op::RmsNorm { x, weight, eps, group } => ops.rms_norm_inference(&mut cmd, self.buf(*x), g.vector(*weight), out, &self.rstd[self.rstd_of[i]], nn / group, *eps)?,
                Op::MatMul { x, w: m } => {
                    if rr == 1 {
                        self.record_matmul(&mut cmd, *x, *m, out, &mut holder)?;
                    } else {
                        self.record_matmul_rows(&mut cmd, *x, *m, out, rr, w, &mut holder_rows)?;
                    }
                }
                Op::Rope { x, head_dim, rotary, table } => {
                    let args = [self.buf(*x).arg(), self.cos.arg(), self.sin.arg(), out.arg(), n.into(), u32_of("head_dim", *head_dim)?.into(), u32_of("rotary", *rotary)?.into(), u32_of("position", table * self.context + pos)?.into(), u32_of("width", w)?.into()];
                    cmd.dispatch(g.kernel("ROPE_PART"), groups(nn), &args)?;
                }
                Op::Attention { q, k, v, heads, kv_heads, head_dim, cache, scale, window } => {
                    let (keys, values, kernels) = match &self.caches[*cache] {
                        KvStore::F32(k, v) => (k.arg(), v.arg(), (&g.attention, &g.rows)),
                        KvStore::Bf16(k, v) => {
                            let (a, r) = g.attention16.as_ref().expect("compiled by set_kv_precision before a bf16 cache is made");
                            (k.arg(), v.arg(), (a, r))
                        }
                    };
                    let shape = AttentionShape { heads: *heads, kv_heads: *kv_heads, head_dim: *head_dim, position: pos, context: self.context, scale: *scale, window: *window };
                    let bufs = AttentionBuffers { q: self.buf(*q), k: self.buf(*k), v: self.buf(*v), keys, values, scores: &self.scores, inv: &self.inv, out };
                    let (attention, row_kernels) = kernels;
                    if rr == 1 {
                        record_attention(&mut cmd, attention, &bufs, shape)?;
                    } else {
                        record_attention_rows(&mut cmd, attention, row_kernels, &bufs, shape, rr)?;
                    }
                }
                Op::Scale { x, factor } => cmd.dispatch(g.kernel("SCALE_OUT"), groups(nn), &[self.buf(*x).arg(), out.arg(), n.into(), (*factor).into()])?,
                Op::GeluMul { gate, up } => cmd.dispatch(g.kernel("GELU_MUL"), groups(nn), &[self.buf(*gate).arg(), self.buf(*up).arg(), out.arg(), n.into()])?,
                Op::Moe { x, router, experts, top_k, normalize } => {
                    self.record_moe(&mut cmd, i, *x, *router, experts, *top_k, *normalize, rr)?;
                    next_flush = cmd.len() + FLUSH_FIRST.min(every);
                }
                Op::SiluMul { gate, up } => ops.silu_mul_n(&mut cmd, self.buf(*gate), self.buf(*up), out, nn)?,
                Op::Add { a, b } => ops.add_n(&mut cmd, self.buf(*a), self.buf(*b), out, nn)?,
                Op::LastRow { x } => {
                    if !logits {
                        cmd.submit()?;
                        self.len += rows;
                        return Ok(None);
                    }
                    let last = if self.multi[*x] { rows - 1 } else { 0 };
                    cmd.dispatch(g.kernel("ROW_COPY"), groups(w), &[self.buf(*x).arg(), out.arg(), n.into(), u32_of("offset", last * w)?.into()])?;
                }
                Op::Deinterleave { x, chunk, part } => {
                    cmd.dispatch(g.kernel("DEINTERLEAVE"), groups(nn), &[self.buf(*x).arg(), out.arg(), n.into(), u32_of("chunk", *chunk)?.into(), u32_of("part", *part)?.into()])?;
                }
                Op::SigmoidMul { x, gate } => cmd.dispatch(g.kernel("SIGMOID_MUL"), groups(nn), &[self.buf(*x).arg(), self.buf(*gate).arg(), out.arg(), n.into()])?,
                Op::GatedRmsNorm { x, gate, weight, eps, group } => {
                    let rows = nn / group;
                    let args = [self.buf(*x).arg(), self.buf(*gate).arg(), g.vector(*weight).arg(), out.arg(), u32_of("rows", rows)?.into(), u32_of("group", *group)?.into(), (*eps).into()];
                    cmd.dispatch(g.kernel("GATED_RMS_NORM"), [rows.clamp(1, MAX_GROUPS) as u32, 1, 1], &args)?;
                }
                Op::CausalConvSilu { x, taps, kernel, state } => {
                    // recurrent: token by token
                    for r in 0..rr {
                        let args = [self.buf(*x).arg(), g.vector(*taps).arg(), self.states[*state].arg(), out.arg(), u32_of("channels", w)?.into(), u32_of("kernel", *kernel)?.into(), u32_of("row", r)?.into()];
                        cmd.dispatch(g.kernel("CONV_SILU"), groups(w), &args)?;
                    }
                }
                Op::DeltaRule { qkv, b, a, a_log, dt_bias, sizes, state } => {
                    let (nk, nv, dk, dv) = (u32_of("key heads", sizes.key_heads)?, u32_of("value heads", sizes.value_heads)?, u32_of("key dim", sizes.key_dim)?, u32_of("value dim", sizes.value_dim)?);
                    let q_scale = 1.0 / (sizes.key_dim as f32).sqrt();
                    // recurrent: token by token
                    for r in 0..rr {
                        let row = u32_of("row", r)?;
                        let mut args = vec![self.buf(*qkv).arg(), self.delta_qk.arg(), self.buf(*b).arg(), self.buf(*a).arg(), g.vector(*a_log).arg(), g.vector(*dt_bias).arg(), self.delta_beta.arg(), self.delta_decay.arg()];
                        args.extend([KernelArg::from(nk), nv.into(), dk.into(), q_scale.into(), dv.into(), row.into()]);
                        cmd.dispatch(g.kernel("DELTA_PREP"), [nk + nv, 1, 1], &args)?;
                        let args = [self.delta_qk.arg(), self.buf(*qkv).arg(), self.delta_beta.arg(), self.delta_decay.arg(), self.states[*state].arg(), out.arg(), nk.into(), nv.into(), dk.into(), dv.into(), row.into()];
                        cmd.dispatch(g.kernel(DELTA_STEP), [nv, 1, 1], &args)?;
                    }
                }
            }
        }
        cmd.submit()?;
        self.len += rows;
        let out = graph.nodes.len() - 1;
        let width = graph.nodes[out].width;
        let mut last = self.buf(out).download()?;
        if self.multi[out] {
            last.drain(..(rows - 1) * width);
        }
        last.truncate(width);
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

    /// Runs `tokens` in passes of up to [`VkGraphEngine::chunk`] rows (the passes before the last
    /// only for their keys, values and states) and returns the last token's logits, bit for bit
    /// those of feeding the tokens one by one; with recurrent states, saves them afterwards when
    /// there were several tokens (for [`VkGraphEngine::truncate`]).
    ///
    /// # Errors
    /// [`Error::Config`] for no tokens, a token outside the vocabulary or too many tokens for the
    /// cache (nothing is run then); [`Error::Vulkan`].
    pub fn forward_all(&mut self, tokens: &[u32]) -> Result<Vec<f32>> {
        self.check(tokens)?;
        let mut rest = tokens;
        while rest.len() > self.chunk {
            let (pass, tail) = rest.split_at(self.chunk);
            self.run(pass, false)?;
            rest = tail;
        }
        let logits = self.run(rest, true)?.expect("logits were asked for");
        self.save_states(tokens.len())?;
        Ok(logits)
    }

    /// After a call with several tokens, keeps a host copy of the recurrent states at this length.
    fn save_states(&mut self, tokens: usize) -> Result<()> {
        if tokens > 1 && !self.states.is_empty() {
            if self.saved.len() == SAVED_STATES {
                self.saved.remove(0);
            }
            let copies = self.states.iter().map(Buffer::download).collect::<Result<Vec<_>>>()?;
            self.saved.push((self.len, copies));
        }
        Ok(())
    }

    /// [`VkGraphEngine::forward_all`] token by token (the reference the passes must equal).
    ///
    /// # Errors
    /// As [`VkGraphEngine::forward_all`].
    pub fn forward_one_by_one(&mut self, tokens: &[u32]) -> Result<Vec<f32>> {
        self.check(tokens)?;
        let (&last, first) = tokens.split_last().expect("checked: not empty");
        for &t in first {
            self.advance(t)?;
        }
        let logits = self.forward(last)?;
        self.save_states(tokens.len())?;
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

    fn set_kv_precision(&mut self, precision: KvPrecision) -> rust_llm::Result<()> {
        VkGraph::set_kv_precision(self, precision).map_err(to_llm)
    }
}
