//! Training kernels (stage G2): GEMM, element-wise ops, RMSNorm, RoPE, attention softmax,
//! cross-entropy, embedding, dropout and AdamW on `f32` device buffers. Since G7 the products
//! also take bf16 operands ([`Ops::gemm_bf16`]), and RMSNorm, dropout, cross-entropy and the
//! fused attention also store [`Bf16`] activations ([`Activation`]).
//!
//! [`Ops`] compiles the CUDA C sources in `src/kernels/` once per device and checks every
//! call: buffer lengths against the given dimensions, devices, and token ids against the
//! vocabulary, so a kernel never reads or writes outside its buffers. Each op is checked
//! against the CPU reference (`rust-math`/`rust-grad`) in `tests/ops_test.rs`.
//!
//! All reductions use fixed splits and no atomics: the same inputs on the same GPU give the
//! same bits. (Split-K depends on the SM count, so another GPU model may round differently.)

use crate::buffer::DeviceBuffer;
use crate::device::Device;
use crate::driver::Bf16;
use crate::error::{Error, Result};
use crate::fp8::{Fp8Format, GroupScales};
use crate::kernel::{Kernel, KernelArg, LaunchConfig};
use std::cell::{Cell, OnceCell, RefCell};

/// Put in front of every kernel source (dropout mask, SwiGLU, GEMM epilogues).
const COMMON_SRC: &str = include_str!("kernels/common.cu");
const GEMM_SRC: &str = include_str!("kernels/gemm.cu");
const GEMM_PIPE_SRC: &str = include_str!("kernels/gemm_pipe.cu");
const GEMM_BF16_SRC: &str = include_str!("kernels/gemm_bf16.cu");
const GEMM_BF16_CP_SRC: &str = include_str!("kernels/gemm_bf16_cp.cu");
/// FP8 GEMM and conversion (compute capability 8.9+; uses the bf16 sources' helpers).
const GEMM_FP8_SRC: &str = include_str!("kernels/gemm_fp8.cu");
/// K step of the FP8 GEMM (split-K chunks are multiples of it).
const BK_FP8: usize = 64;
/// Blocks of `fp8_amax` (each writes one partial maximum).
const FP8_AMAX_BLOCKS: usize = 256;
/// Length of an FP8 scale buffer: `[q, 1 / q, amax]` (see [`Ops::fp8_scale`]).
pub const FP8_SCALE_LEN: usize = 3;
const ATTENTION_SRC: &str = include_str!("kernels/attention.cu");
/// Head size of the fused attention kernels.
pub const FLASH_HEAD_DIM: usize = 64;
/// K step of the bf16 kernels (split-K chunks are multiples of it).
const BK_BF16: usize = 32;
const OPS_SRC: &str = include_str!("kernels/ops.cu");
/// Mixture-of-experts kernels (stage A3.2); compiled after `ops.cu`, whose `GRID_LOOP` they use.
const MOE_SRC: &str = include_str!("kernels/moe.cu");
const TILE: usize = 128;
/// The widest row of the one-pass RMSNorm backward: 8 float4 per lane (`rms_backward_rows_8`).
const RMS_ROWS_MAX_VEC: usize = 8;
const BK: usize = 8;
const THREADS: u32 = 256;
/// Blocks of `sum_squares` (each writes one partial sum).
const SUMSQ_BLOCKS: usize = 256;

/// A matrix product `C = alpha · op(A) · op(B) + beta · C` over `batch` matrices, row-major.
///
/// `op(A)` is `m × k` and `op(B)` is `k × n`. Without transposition A is stored `m × k`
/// (`lda ≥ k`); with `trans_a` it is stored `k × m` (`lda ≥ m`); likewise for B. Matrix `i`
/// of the batch starts `i · stride_*` elements into its buffer; a stride of 0 reuses one
/// A or B for every product.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Gemm {
    /// Rows of `op(A)` and `C`.
    pub m: usize,
    /// Columns of `op(B)` and `C`.
    pub n: usize,
    /// Inner dimension.
    pub k: usize,
    /// A is stored transposed (`k × m`).
    pub trans_a: bool,
    /// B is stored transposed (`n × k`).
    pub trans_b: bool,
    /// Number of products.
    pub batch: usize,
    /// Leading dimension (row length) of A as stored.
    pub lda: usize,
    /// Leading dimension of B as stored.
    pub ldb: usize,
    /// Leading dimension of C.
    pub ldc: usize,
    /// Elements between consecutive A matrices.
    pub stride_a: usize,
    /// Elements between consecutive B matrices.
    pub stride_b: usize,
    /// Elements between consecutive C matrices.
    pub stride_c: usize,
    /// Scale of the product.
    pub alpha: f32,
    /// Scale of the old C (0: C is only written, never read).
    pub beta: f32,
    /// Round A and B to bf16 and multiply on the tensor cores (f32 sums; compute
    /// capability 8.0 or newer). Memory stays f32.
    pub bf16: bool,
    /// Elements before the first A matrix in its buffer.
    pub offset_a: usize,
    /// Elements before the first B matrix in its buffer.
    pub offset_b: usize,
    /// Elements before the first C matrix in its buffer.
    pub offset_c: usize,
}

/// What a product does with its output `v = alpha · op(A) · op(B)` besides writing it:
/// element-wise work fused into the GEMM, so the output is not read again. Fused forms
/// need one product (`batch` 1), `beta` 0, a contiguous C (`ldc = n`) and extra matrices
/// of exactly `m × n` elements in C's layout; they give the same bits as the separate ops.
pub enum Epilogue<'a> {
    /// `C = v + beta · C`.
    Plain,
    /// `C = x + dropout(v)`: the residual connection after a projection. The mask is
    /// [`Ops::dropout`]'s for element `row · n + column` (`p` = 0: no dropout).
    Residual {
        /// The residual stream.
        x: &'a DeviceBuffer<f32>,
        /// Dropout probability in `[0, 1)`.
        p: f32,
        /// Mask seed.
        seed: u64,
    },
    /// `C = v` (the up projection) and `h = silu(gate) · v`, as [`Ops::silu_mul`].
    SwiGlu {
        /// The gate projection (bf16 only for [`Ops::gemm_bf16`]).
        gate: Input<'a>,
        /// The SwiGLU output (bf16 only from [`Ops::gemm_bf16`]).
        h: Output<'a>,
    },
    /// With `v` = d(h): `C` = d(gate) and `d_up`, as [`Ops::silu_mul_backward`].
    SwiGluBackward {
        /// The gate projection (bf16 only for [`Ops::gemm_bf16`], and then `up` too).
        gate: Input<'a>,
        /// The up projection (the same type as `gate`).
        up: Input<'a>,
        /// Gradient of the up projection (bf16 only from [`Ops::gemm_bf16`]).
        d_up: Output<'a>,
    },
    /// `C = rope(v)` for the first `columns` columns (whole heads; the others are written
    /// plain): they are `[b, t, heads, head_dim]` (rows `b·t`, head size from the tables),
    /// rotated as [`Ops::rope`] does at offset 0. Fused into bf16 products whose 128-column
    /// tiles hold whole heads; otherwise a separate [`Ops::rope`] follows (then `columns`
    /// must be `n`).
    Rope {
        /// The rotation tables.
        tables: &'a RopeTables,
        /// Positions per sequence (the rows of C are `b · t`).
        t: usize,
        /// Leading columns to rotate: `n`, or e.g. the q and k parts of a packed q/k/v.
        columns: usize,
    },
}

mod private {
    pub trait Sealed {}
    impl Sealed for f32 {}
    impl Sealed for crate::driver::Bf16 {}
}

/// Element types of activations, `f32` and [`Bf16`]: ops generic over it (RMSNorm output,
/// dropout output, cross-entropy logits, fused attention) pick the kernel for the type. bf16
/// kernels compute in `f32` and round what they write to bf16.
pub trait Activation: crate::DeviceCopy + private::Sealed {
    /// Whether the type is [`Bf16`].
    const IS_BF16: bool;
}

impl Activation for f32 {
    const IS_BF16: bool = false;
}

impl Activation for Bf16 {
    const IS_BF16: bool = true;
}

/// A buffer a product writes: `f32`, or [`Bf16`] (rounded to nearest even) for the
/// products of [`Ops::gemm_bf16`].
pub enum Output<'a> {
    /// An `f32` buffer.
    F32(&'a mut DeviceBuffer<f32>),
    /// A bf16 buffer.
    Bf16(&'a mut DeviceBuffer<Bf16>),
}

impl Output<'_> {
    fn len(&self) -> usize {
        match self {
            Output::F32(b) => b.len(),
            Output::Bf16(b) => b.len(),
        }
    }

    fn arg(&self) -> KernelArg {
        match self {
            Output::F32(b) => b.arg(),
            Output::Bf16(b) => b.arg(),
        }
    }

    fn is_bf16(&self) -> bool {
        matches!(self, Output::Bf16(_))
    }

    fn is_on(&self, device: &Device) -> bool {
        match self {
            Output::F32(b) => b.is_on(device),
            Output::Bf16(b) => b.is_on(device),
        }
    }
}

impl<'a> From<&'a mut DeviceBuffer<f32>> for Output<'a> {
    fn from(b: &'a mut DeviceBuffer<f32>) -> Self {
        Output::F32(b)
    }
}

impl<'a> From<&'a mut DeviceBuffer<Bf16>> for Output<'a> {
    fn from(b: &'a mut DeviceBuffer<Bf16>) -> Self {
        Output::Bf16(b)
    }
}

/// A matrix an epilogue reads: `f32`, or [`Bf16`] for [`Ops::gemm_bf16`].
#[derive(Clone, Copy)]
pub enum Input<'a> {
    /// An `f32` buffer.
    F32(&'a DeviceBuffer<f32>),
    /// A bf16 buffer.
    Bf16(&'a DeviceBuffer<Bf16>),
}

impl Input<'_> {
    fn len(&self) -> usize {
        match self {
            Input::F32(b) => b.len(),
            Input::Bf16(b) => b.len(),
        }
    }

    fn arg(&self) -> KernelArg {
        match self {
            Input::F32(b) => b.arg(),
            Input::Bf16(b) => b.arg(),
        }
    }

    fn is_bf16(&self) -> bool {
        matches!(self, Input::Bf16(_))
    }

    fn is_on(&self, device: &Device) -> bool {
        match self {
            Input::F32(b) => b.is_on(device),
            Input::Bf16(b) => b.is_on(device),
        }
    }
}

impl<'a> From<&'a DeviceBuffer<f32>> for Input<'a> {
    fn from(b: &'a DeviceBuffer<f32>) -> Self {
        Input::F32(b)
    }
}

impl<'a> From<&'a DeviceBuffer<Bf16>> for Input<'a> {
    fn from(b: &'a DeviceBuffer<Bf16>) -> Self {
        Input::Bf16(b)
    }
}

/// An operand of [`Ops::gemm_fp8`]: FP8 codes in `format`, stored K-major (A as `m × k`,
/// B as `n × k`), and optionally the scale buffer it was converted with (see
/// [`Ops::fp8_scale`]): the product is multiplied by its dequantisation factor `1 / q`.
#[derive(Clone, Copy)]
pub struct Fp8Operand<'a> {
    /// The codes.
    pub data: &'a DeviceBuffer<u8>,
    /// Their format.
    pub format: Fp8Format,
    /// How the codes are scaled.
    pub scale: Fp8Scale<'a>,
}

/// The dequantisation of an FP8 operand of [`Ops::gemm_fp8`].
#[derive(Clone, Copy)]
pub enum Fp8Scale<'a> {
    /// Codes stored unscaled.
    None,
    /// One factor for the whole matrix: `[q, 1 / q, amax]` from [`Ops::fp8_scale`].
    Tensor(&'a DeviceBuffer<f32>),
    /// One factor `1 / q` per row and group of [`FP8_GROUP`](crate::FP8_GROUP) columns, as laid out by
    /// [`GroupScales`], from [`Ops::fp8_quantize_groups`]. Only for A, in a single product
    /// at offset 0.
    Groups(&'a DeviceBuffer<u8>),
}

/// The RMSNorm whose output gradient [`Ops::gemm_bf16_rms_backward`] computes: its input
/// `x` (rows of `w.len()`), weight `w` and saved `rstd`, and the gradients it writes.
pub struct RmsBackward<'a> {
    /// The norm's input.
    pub x: &'a DeviceBuffer<f32>,
    /// The norm's weight.
    pub w: &'a DeviceBuffer<f32>,
    /// `rstd` from [`Ops::rms_norm`].
    pub rstd: &'a DeviceBuffer<f32>,
    /// The input gradient: written, or added to when `add` is set.
    pub dx: &'a mut DeviceBuffer<f32>,
    /// The weight gradient, added to.
    pub dw: &'a mut DeviceBuffer<f32>,
    /// Add to `dx` (the residual connection's sum) instead of writing it.
    pub add: bool,
    /// Also write `dropout(dx)` here, as [`Ops::dropout`] with this probability and seed
    /// would (the residual branch's dropout gradient, which reads `dx` next).
    pub dropout: Option<(Output<'a>, f32, u64)>,
}

/// The float4 count per lane of the one-pass RMSNorm backward for rows of `d`, if it has one.
fn rms_rows_vec(d: usize) -> Option<usize> {
    let vec = d.div_ceil(128);
    (d.is_multiple_of(4) && vec <= RMS_ROWS_MAX_VEC).then_some(vec)
}

/// The kernel arguments of an epilogue, checked against the product.
struct EpiArgs {
    kind: i32,
    e0: KernelArg,
    e1: KernelArg,
    e2: KernelArg,
    e2_bf16: bool,
    /// The SwiGLU inputs are bf16.
    inputs_bf16: bool,
    p: f32,
    seed: u64,
    /// Positions, half head, rotated columns.
    rope: (usize, usize, usize),
}

impl Gemm {
    /// `C = A · B` for contiguous `m × k` and `k × n` matrices.
    pub fn new(m: usize, n: usize, k: usize) -> Self {
        Self { m, n, k, trans_a: false, trans_b: false, batch: 1, lda: k, ldb: n, ldc: n, stride_a: m * k, stride_b: k * n, stride_c: m * n, alpha: 1.0, beta: 0.0, bf16: false, offset_a: 0, offset_b: 0, offset_c: 0 }
    }

    /// A is stored transposed (contiguous `k × m`).
    pub fn trans_a(mut self) -> Self {
        self.trans_a = true;
        self.lda = self.m;
        self
    }

    /// B is stored transposed (contiguous `n × k`).
    pub fn trans_b(mut self) -> Self {
        self.trans_b = true;
        self.ldb = self.k;
        self
    }

    /// `batch` contiguous products (strides `m·k`, `k·n`, `m·n`).
    pub fn batched(mut self, batch: usize) -> Self {
        self.batch = batch;
        (self.stride_a, self.stride_b, self.stride_c) = (self.m * self.k, self.k * self.n, self.m * self.n);
        self
    }

    /// Sets the batch strides.
    pub fn strides(mut self, a: usize, b: usize, c: usize) -> Self {
        (self.stride_a, self.stride_b, self.stride_c) = (a, b, c);
        self
    }

    /// Sets the leading dimensions.
    pub fn leading(mut self, lda: usize, ldb: usize, ldc: usize) -> Self {
        (self.lda, self.ldb, self.ldc) = (lda, ldb, ldc);
        self
    }

    /// Sets the offsets (in elements) of the first A, B and C matrices in their buffers,
    /// e.g. to multiply column blocks of a wider matrix.
    pub fn offsets(mut self, a: usize, b: usize, c: usize) -> Self {
        (self.offset_a, self.offset_b, self.offset_c) = (a, b, c);
        self
    }

    /// Sets `alpha` and `beta`.
    pub fn scale(mut self, alpha: f32, beta: f32) -> Self {
        (self.alpha, self.beta) = (alpha, beta);
        self
    }

    /// `C += op(A) · op(B)` (gradient accumulation).
    pub fn accumulate(self) -> Self {
        self.scale(1.0, 1.0)
    }

    /// Multiplies on the tensor cores with A and B rounded to bf16 (f32 sums).
    pub fn bf16(mut self) -> Self {
        self.bf16 = true;
        self
    }

    /// Uses the bf16 tensor cores when `on`.
    pub fn with_bf16(mut self, on: bool) -> Self {
        self.bf16 = on;
        self
    }

    /// Floating-point operations (2·m·n·k per product).
    pub fn flops(&self) -> f64 {
        2.0 * (self.m * self.n * self.k * self.batch) as f64
    }

    fn check(&self, a: usize, b: usize, c: usize) -> Result<()> {
        let bad = |msg: String| Err(Error::Config(format!("gemm {self:?}: {msg}")));
        if [self.m, self.n, self.k, self.batch].contains(&0) {
            return bad("empty dimension".into());
        }
        let small = |v: usize| v <= i32::MAX as usize;
        if ![self.m, self.n, self.k, self.lda, self.ldb, self.ldc].into_iter().all(small) {
            return bad("dimension above i32::MAX".into());
        }
        let (a_rows, a_cols) = if self.trans_a { (self.k, self.m) } else { (self.m, self.k) };
        let (b_rows, b_cols) = if self.trans_b { (self.n, self.k) } else { (self.k, self.n) };
        if self.lda < a_cols || self.ldb < b_cols || self.ldc < self.n {
            return bad("leading dimension shorter than a row".into());
        }
        // elements spanned by `batch` matrices of `rows × cols` with `ld` and `stride`
        let extent = |rows: usize, cols: usize, ld: usize, stride: usize| -> Option<usize> {
            let one = (rows - 1).checked_mul(ld)?.checked_add(cols)?;
            (self.batch - 1).checked_mul(stride)?.checked_add(one)
        };
        let at = |offset: usize, e: Option<usize>| e.and_then(|e| e.checked_add(offset));
        for (name, need, have) in [
            ("A", at(self.offset_a, extent(a_rows, a_cols, self.lda, self.stride_a)), a),
            ("B", at(self.offset_b, extent(b_rows, b_cols, self.ldb, self.stride_b)), b),
            ("C", at(self.offset_c, extent(self.m, self.n, self.ldc, self.stride_c)), c),
        ] {
            match need {
                Some(need) if need <= have => {}
                _ => return bad(format!("{name} needs {need:?} elements, the buffer has {have}")),
            }
        }
        if self.batch > 1 && self.stride_c < (self.m - 1) * self.ldc + self.n {
            return bad("C matrices of the batch overlap".into());
        }
        Ok(())
    }
}

/// Hyper-parameters of one AdamW step (as `rust_grad::optim::AdamW`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AdamWStep {
    /// Learning rate.
    pub lr: f32,
    /// Decoupled weight decay.
    pub weight_decay: f32,
    /// First-moment decay (0.9).
    pub beta1: f32,
    /// Second-moment decay (0.999).
    pub beta2: f32,
    /// Denominator epsilon (1e-8).
    pub eps: f32,
    /// The step number, from 1.
    pub step: i32,
}

impl AdamWStep {
    /// `rust-grad`'s defaults (β = 0.9, 0.999, ε = 1e-8) for step `step` (from 1).
    pub fn new(lr: f32, weight_decay: f32, step: i32) -> Self {
        Self { lr, weight_decay, beta1: 0.9, beta2: 0.999, eps: 1e-8, step }
    }
}

/// RoPE angle tables on the device: `cos` and `sin` of `[positions, half]`, where
/// `half = head_dim / 2` (as `rust_grad::nn::Rope::cos`/`sin`).
pub struct RopeTables {
    cos: DeviceBuffer<f32>,
    sin: DeviceBuffer<f32>,
    half: usize,
    positions: usize,
}

impl RopeTables {
    /// `head_dim / 2`.
    pub fn half(&self) -> usize {
        self.half
    }

    /// The number of positions covered.
    pub fn positions(&self) -> usize {
        self.positions
    }
}

/// The device value of a cross-entropy target that is skipped (see [`Ops::targets`]).
const SKIPPED_TARGET: u32 = u32::MAX;

/// Token ids on the device, checked against the vocabulary, with the index the embedding
/// gradient needs (the positions of each distinct id, in order). Cross-entropy targets
/// ([`Ops::targets`]) may skip some rows; such tokens cannot be embedded.
pub struct Tokens {
    ids: DeviceBuffer<u32>,
    unique: DeviceBuffer<u32>,
    offsets: DeviceBuffer<u32>,
    positions: DeviceBuffer<u32>,
    distinct: usize,
    vocab: usize,
    kept: usize,
    /// Whether `unique`/`offsets`/`positions` index `ids` ([`Ops::tokens`]; not targets).
    indexed: bool,
}

impl Tokens {
    /// The number of tokens.
    pub fn len(&self) -> usize {
        self.ids.len()
    }

    /// Always `false`: there is at least one token.
    pub fn is_empty(&self) -> bool {
        false
    }

    /// The vocabulary size the ids were checked against.
    pub fn vocab(&self) -> usize {
        self.vocab
    }

    /// The number of ids that are not skipped (all of them, except for [`Ops::targets`]).
    pub fn kept(&self) -> usize {
        self.kept
    }

    /// The ids as a device buffer.
    pub fn ids(&self) -> &DeviceBuffer<u32> {
        &self.ids
    }
}

struct Bf16Kernels {
    /// f32 operands rounded to bf16 as they are staged.
    staged: [Kernel; 4],
    /// bf16 operands copied with cp.async.
    cp: [Kernel; 4],
    /// The grouped products of a mixture of experts: by rows (`nn`, `nt`) and by K (`tn`).
    rows: [Kernel; 2],
    kgroup: Kernel,
    set_pointers: Kernel,
    to_bf16: Kernel,
    to_bf16_block: Kernel,
}

struct Fp8Kernels {
    /// Indexed `[2 · fused epilogues + A group scales][2 · A format + B format]` (e4m3 0,
    /// e5m2 1).
    gemm: [[Kernel; 4]; 4],
    amax: Kernel,
    scale: Kernel,
    cast: Kernel,
    quantize_groups: Kernel,
}

struct Compiled {
    gemm: [Kernel; 4],
    /// The cp.async f32 products (`gemm_pipe.cu`): 128 × 128 tiles `nn, nt, tn, tt`, then
    /// 64 × 64, then 256 × 128 (dynamic shared memory); `None` below compute capability 8.0.
    gemm_pipe: Option<[Kernel; 12]>,
    /// `None` below compute capability 8.0.
    gemm_bf16: Option<Bf16Kernels>,
    /// Forward, delta, dQ, dK/dV for f32, then for bf16; `None` below compute capability 8.0.
    flash: Option<[Kernel; 8]>,
    gemm_reduce: Kernel,
    gemm_reduce4: Kernel,
    add: Kernel,
    grad_round_bf16: Kernel,
    add_bf16: Kernel,
    widen_bf16: Kernel,
    axpy: Kernel,
    scale: Kernel,
    silu_mul: Kernel,
    silu_mul_backward: Kernel,
    dropout: Kernel,
    dropout_bf16: Kernel,
    embedding: Kernel,
    embedding_backward: Kernel,
    rms_norm: Kernel,
    rms_norm_bf16: Kernel,
    rms_norm_backward: Kernel,
    rms_norm_weight_partial: Kernel,
    column_sum: Kernel,
    column_sum_tree: Kernel,
    rms_backward_rows: Vec<Kernel>,
    rope: Kernel,
    permute_heads: Kernel,
    causal_softmax: Kernel,
    softmax_backward: Kernel,
    cross_entropy: Kernel,
    cross_entropy_bf16: Kernel,
    adamw: Kernel,
    sum_squares: Kernel,
    moe: MoeKernels,
}

struct MoeKernels {
    route: Kernel,
    count: Kernel,
    order: Kernel,
    gather: Kernel,
    combine: Kernel,
    combine_backward: Kernel,
    router_backward: Kernel,
    scatter: Kernel,
    plan: Kernel,
    aux: Kernel,
    add_load: Kernel,
    router_logits: Kernel,
    router_weight_partial: Kernel,
    router_weight_sum: Kernel,
    scatter_router: Kernel,
}

/// The routing of `n` tokens to `top_k` of `experts` experts on the device, filled by
/// [`Ops::moe_route`] and read by the other mixture-of-experts ops (stage A3.2).
///
/// A token's slots are `r·top_k + j`, in the order of its experts (largest probability
/// first). The slots sorted by (expert, token) give every expert a contiguous block of rows
/// ([`MoeRouting::blocks`]): the layout of the experts' inputs and outputs.
pub struct MoeRouting {
    n: usize,
    experts: usize,
    top_k: usize,
    chosen: DeviceBuffer<u32>,
    weights: DeviceBuffer<f32>,
    sorted: DeviceBuffer<u32>,
    pos: DeviceBuffer<u32>,
    counts_dev: DeviceBuffer<i32>,
    /// The `experts + 1` block offsets (the last is `tokens · top_k`), then `tile_capacity`
    /// row tiles `(expert, first row, end row)` of at most [`TILE`] rows inside one expert's
    /// block (unused ones empty): the tables of the grouped products, made on the device.
    table_dev: DeviceBuffer<i32>,
    tile_capacity: usize,
    routed: bool,
}

impl MoeRouting {
    /// Tokens routed.
    pub fn tokens(&self) -> usize {
        self.n
    }

    /// Number of experts.
    pub fn experts(&self) -> usize {
        self.experts
    }

    /// Experts per token.
    pub fn top_k(&self) -> usize {
        self.top_k
    }

    /// Routing slots per expert of the last [`Ops::moe_route`] (they sum to
    /// `tokens · top_k`); zeros before the first. Copied from the device, so this waits for it.
    ///
    /// # Errors
    /// `Error::Driver` if the copy fails.
    pub fn counts(&self) -> Result<Vec<usize>> {
        if !self.routed {
            return Ok(vec![0; self.experts]);
        }
        Ok(self.counts_dev.download()?.iter().map(|&c| c.max(0) as usize).collect())
    }

    /// `(first row, rows)` of every expert's block in the grouped `[tokens · top_k, d]`
    /// layout of [`Ops::moe_gather`] (from [`MoeRouting::counts`], so this waits too).
    ///
    /// # Errors
    /// `Error::Driver` if the copy fails.
    pub fn blocks(&self) -> Result<Vec<(usize, usize)>> {
        let mut at = 0;
        Ok(self
            .counts()?
            .iter()
            .map(|&c| {
                let b = (at, c);
                at += c;
                b
            })
            .collect())
    }

    /// The experts of every slot (`[tokens · top_k]`; for tests).
    ///
    /// # Errors
    /// `Error::Driver` if the copy fails.
    pub fn chosen(&self) -> Result<Vec<u32>> {
        self.chosen.download()
    }

    /// The weight of every slot (`[tokens · top_k]`; for tests).
    ///
    /// # Errors
    /// `Error::Driver` if the copy fails.
    pub fn weights(&self) -> Result<Vec<f32>> {
        self.weights.download()
    }
}

impl std::fmt::Debug for MoeRouting {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MoeRouting").field("tokens", &self.n).field("experts", &self.experts).field("top_k", &self.top_k).field("routed", &self.routed).finish()
    }
}

/// The kernel and tile of a cp.async f32 product (see `Ops::f32_plan`).
struct F32Plan<'a> {
    kernel: &'a Kernel,
    /// Rows and columns of C per block.
    tile: (usize, usize),
    per_sm: usize,
    /// Dynamic shared memory per block in bytes.
    shared: u32,
}

/// Dynamic shared memory of the 256 × 128 f32 tiles: 3 stages of 16 k of A and B in floats.
const PIPE256_SHARED: u32 = 3 * (256 + 128) * 16 * 4;

/// The training kernels of one device, compiled once. Scratch memory for split-K products
/// and column sums is kept between calls.
pub struct Ops {
    device: Device,
    k: Compiled,
    /// Compiled on first use (compute capability 8.9 or newer).
    fp8: OnceCell<Fp8Kernels>,
    scratch: RefCell<Option<DeviceBuffer<f32>>>,
    /// Whether f32 products may use the cp.async kernels ([`Ops::set_f32_pipeline`]).
    f32_pipeline: Cell<bool>,
    scratch64: RefCell<Option<DeviceBuffer<f64>>>,
    /// Device pointers of the buffers of one grouped product (written by a kernel).
    pointers: RefCell<Option<DeviceBuffer<u64>>>,
}

/// A buffer argument `offset` elements of `size` bytes into the buffer (in bounds: checked
/// by the caller).
fn at(arg: KernelArg, offset: usize, size: usize) -> KernelArg {
    match arg {
        KernelArg::Ptr(p) => KernelArg::Ptr(p + (offset * size) as u64),
        other => other,
    }
}

fn u32_of(what: &str, v: usize) -> Result<u32> {
    u32::try_from(v).map_err(|_| Error::Config(format!("{what} = {v} does not fit in u32")))
}

/// Refuses cross-entropy targets ([`Ops::targets`]) where token ids are embedded.
fn embeddable(tokens: &Tokens) -> Result<()> {
    if tokens.indexed {
        Ok(())
    } else {
        Err(Error::Config("cross-entropy targets (Ops::targets) cannot be embedded: upload the ids with Ops::tokens".into()))
    }
}

fn same_len(what: &str, expected: usize, found: usize) -> Result<()> {
    if expected == found { Ok(()) } else { Err(Error::Config(format!("{what}: expected {expected} elements, found {found}"))) }
}

/// `rows` when `len` is a positive multiple of `d`.
fn rows_of(what: &str, len: usize, d: usize) -> Result<usize> {
    if d == 0 || !len.is_multiple_of(d) {
        return Err(Error::Config(format!("{what}: {len} elements are not rows of {d}")));
    }
    Ok(len / d)
}

impl Ops {
    /// Compiles the kernels for `device` (about a second with NVRTC).
    ///
    /// # Errors
    /// `Error::Unavailable` without NVRTC, `Error::Compile` if the sources do not compile
    /// for this device, `Error::Driver` if loading fails.
    pub fn new(device: &Device) -> Result<Self> {
        let gemm = device.compile(&format!("{COMMON_SRC}\n{GEMM_SRC}"), "gemm.cu", &[])?;
        let gemm_pipe = if device.info().compute_capability.0 >= 8 {
            let m = device.compile(&format!("{COMMON_SRC}\n{GEMM_PIPE_SRC}"), "gemm_pipe.cu", &[])?;
            let mut kernels = Vec::with_capacity(12);
            for size in ["", "64", "256"] {
                for which in ["nn", "nt", "tn", "tt"] {
                    let k = m.kernel(&format!("gemm_pipe{size}_{which}"))?;
                    if size == "256" {
                        k.set_max_dynamic_shared(PIPE256_SHARED)?;
                    }
                    kernels.push(k);
                }
            }
            Some(kernels.try_into().unwrap_or_else(|_| unreachable!("twelve names")))
        } else {
            None
        };
        let gemm_bf16 = if device.info().compute_capability.0 >= 8 {
            let m = device.compile(&format!("{COMMON_SRC}\n{GEMM_BF16_SRC}\n{GEMM_BF16_CP_SRC}"), "gemm_bf16.cu", &[])?;
            Some(Bf16Kernels {
                staged: [m.kernel("gemm_bf16_nn")?, m.kernel("gemm_bf16_nt")?, m.kernel("gemm_bf16_tn")?, m.kernel("gemm_bf16_tt")?],
                cp: [m.kernel("gemm_bf16_cp_nn")?, m.kernel("gemm_bf16_cp_nt")?, m.kernel("gemm_bf16_cp_tn")?, m.kernel("gemm_bf16_cp_tt")?],
                rows: [m.kernel("gemm_bf16_rows_nn")?, m.kernel("gemm_bf16_rows_nt")?],
                kgroup: m.kernel("gemm_bf16_kgroup_tn")?,
                set_pointers: m.kernel("set_pointers")?,
                to_bf16: m.kernel("to_bf16_kernel")?,
                to_bf16_block: m.kernel("to_bf16_block")?,
            })
        } else {
            None
        };
        let flash = if device.info().compute_capability.0 >= 8 {
            let m = device.compile(&format!("{COMMON_SRC}\n{ATTENTION_SRC}"), "attention.cu", &[])?;
            let names = ["flash_forward", "flash_delta", "flash_backward_dq", "flash_backward_dkv"];
            let k = |sfx: &str, i: usize| m.kernel(&format!("{}{sfx}", names[i]));
            Some([k("", 0)?, k("", 1)?, k("", 2)?, k("", 3)?, k("_bf16", 0)?, k("_bf16", 1)?, k("_bf16", 2)?, k("_bf16", 3)?])
        } else {
            None
        };
        let ops = device.compile(&format!("{COMMON_SRC}\n{OPS_SRC}\n{MOE_SRC}"), "ops.cu", &[])?;
        let o = |name: &str| ops.kernel(name);
        let k = Compiled {
            gemm: [gemm.kernel("gemm_nn")?, gemm.kernel("gemm_nt")?, gemm.kernel("gemm_tn")?, gemm.kernel("gemm_tt")?],
            gemm_pipe,
            gemm_bf16,
            flash,
            gemm_reduce: gemm.kernel("gemm_reduce")?,
            gemm_reduce4: gemm.kernel("gemm_reduce4")?,
            add: o("add")?,
            grad_round_bf16: o("grad_round_bf16")?,
            add_bf16: o("add_bf16")?,
            widen_bf16: o("widen_bf16")?,
            axpy: o("axpy")?,
            scale: o("scale")?,
            silu_mul: o("silu_mul")?,
            silu_mul_backward: o("silu_mul_backward")?,
            dropout: o("dropout")?,
            dropout_bf16: o("dropout_bf16")?,
            embedding: o("embedding")?,
            embedding_backward: o("embedding_backward")?,
            rms_norm: o("rms_norm")?,
            rms_norm_bf16: o("rms_norm_bf16")?,
            rms_norm_backward: o("rms_norm_backward")?,
            rms_norm_weight_partial: o("rms_norm_weight_partial")?,
            column_sum: o("column_sum")?,
            column_sum_tree: o("column_sum_tree")?,
            rms_backward_rows: (1..=RMS_ROWS_MAX_VEC).map(|v| o(&format!("rms_backward_rows_{v}"))).collect::<Result<_>>()?,
            rope: o("rope")?,
            permute_heads: o("permute_heads")?,
            causal_softmax: o("causal_softmax")?,
            softmax_backward: o("softmax_backward")?,
            cross_entropy: o("cross_entropy")?,
            cross_entropy_bf16: o("cross_entropy_bf16")?,
            adamw: o("adamw")?,
            sum_squares: o("sum_squares")?,
            moe: MoeKernels {
                route: o("moe_route")?,
                count: o("moe_count")?,
                order: o("moe_order")?,
                gather: o("moe_gather")?,
                combine: o("moe_combine")?,
                combine_backward: o("moe_combine_backward")?,
                router_backward: o("moe_router_backward")?,
                scatter: o("moe_scatter")?,
                plan: o("moe_plan")?,
                aux: o("moe_aux")?,
                add_load: o("moe_add_load")?,
                router_logits: o("moe_router_logits")?,
                router_weight_partial: o("moe_router_weight_partial")?,
                router_weight_sum: o("moe_router_weight_sum")?,
                scatter_router: o("moe_scatter_router")?,
            },
        };
        Ok(Self { device: device.clone(), k, fp8: OnceCell::new(), scratch: RefCell::new(None), f32_pipeline: Cell::new(true), scratch64: RefCell::new(None), pointers: RefCell::new(None) })
    }

    /// Compiles the FP8 kernels (only on first use: they take NVRTC about 20 s).
    fn compile_fp8(device: &Device) -> Result<Fp8Kernels> {
        let src = format!("#define HELPERS_ONLY\n{COMMON_SRC}\n{GEMM_BF16_SRC}\n{GEMM_BF16_CP_SRC}\n{GEMM_FP8_SRC}");
        let m = device.compile(&src, "gemm_fp8.cu", &[])?;
        let variant = |suffix: &str| -> Result<[Kernel; 4]> {
            Ok([m.kernel(&format!("gemm_fp8_e4e4{suffix}"))?, m.kernel(&format!("gemm_fp8_e4e5{suffix}"))?, m.kernel(&format!("gemm_fp8_e5e4{suffix}"))?, m.kernel(&format!("gemm_fp8_e5e5{suffix}"))?])
        };
        Ok(Fp8Kernels {
            gemm: [variant("")?, variant("_g")?, variant("_epi")?, variant("_epi_g")?],
            amax: m.kernel("fp8_amax")?,
            scale: m.kernel("fp8_scale")?,
            cast: m.kernel("fp8_cast")?,
            quantize_groups: m.kernel("fp8_quantize_groups")?,
        })
    }

    /// The error for `feature` on a device older than `min`, whose kernels `Ops::new` did not
    /// compile (they would not compile for it).
    fn too_old(&self, feature: &str, min: (u32, u32)) -> Error {
        let info = self.device.info();
        info.require(feature, min).err().unwrap_or_else(|| Error::Config(format!("{feature}: its kernels are missing on this GPU ({})", info.sm())))
    }

    /// The device the kernels run on.
    pub fn device(&self) -> &Device {
        &self.device
    }

    fn on_device<T: crate::DeviceCopy>(&self, buffers: &[&DeviceBuffer<T>]) -> Result<()> {
        if buffers.iter().all(|b| b.is_on(&self.device)) { Ok(()) } else { Err(Error::Config("a buffer belongs to another device".into())) }
    }

    /// A launch covering `n` elements with grid-stride loops.
    fn elementwise(&self, n: usize) -> LaunchConfig {
        let max_blocks = self.device.info().multiprocessors as usize * 16;
        let blocks = n.div_ceil(THREADS as usize).clamp(1, max_blocks) as u32;
        LaunchConfig { grid: [blocks, 1, 1], block: [THREADS, 1, 1], shared_bytes: 0 }
    }

    /// One block per row, with a power-of-two thread count in 32..=256 suited to `d`.
    fn per_row(&self, rows: usize, d: usize) -> Result<LaunchConfig> {
        let threads = d.next_power_of_two().clamp(32, 256) as u32;
        Ok(LaunchConfig { grid: [u32_of("rows", rows)?, 1, 1], block: [threads, 1, 1], shared_bytes: 0 })
    }

    fn scratch(&self, len: usize) -> Result<std::cell::RefMut<'_, Option<DeviceBuffer<f32>>>> {
        let mut s = self.scratch.borrow_mut();
        if s.as_ref().is_none_or(|b| b.len() < len) {
            *s = None; // free the old one first
            *s = Some(self.device.alloc(len)?);
        }
        Ok(s)
    }

    fn scratch64(&self, len: usize) -> Result<std::cell::RefMut<'_, Option<DeviceBuffer<f64>>>> {
        let mut s = self.scratch64.borrow_mut();
        if s.as_ref().is_none_or(|b| b.len() < len) {
            *s = None;
            *s = Some(self.device.alloc(len)?);
        }
        Ok(s)
    }

    // ------------------------------------------------------------------ GEMM

    /// The number of K splits for `g`, from a cost model: a split product runs
    /// `⌈blocks · splits / resident⌉` waves of `⌈K / splits⌉` products per output (two blocks
    /// fit on an SM), and a split adds a reduction that reads every slice (a fixed launch cost
    /// plus a cost per float, in units of one wave's product of length 1; measured on an
    /// L40S, 2026-12-09). Products with K < 512 and splits shorter than 256 are not split.
    /// Depends only on the shape, the precision and the SM count.
    pub fn gemm_splits(&self, g: &Gemm) -> usize {
        match self.f32_plan(g) {
            Some(F32Plan { tile, per_sm, .. }) => self.splits_tiled(g, tile, per_sm),
            None => self.splits_tiled(g, (TILE, TILE), 2),
        }
    }

    /// Lets f32 products use the cp.async kernels (on, the default) or keeps them on the
    /// register-staged kernel of `gemm.cu` (off), e.g. to compare the two. Both sum every
    /// output in ascending k; for the same number of K splits they give the same bits.
    pub fn set_f32_pipeline(&self, on: bool) {
        self.f32_pipeline.set(on);
    }

    /// Whether f32 products can run on the cp.async kernels of `gemm_pipe.cu`: compiled
    /// (compute capability 8.0 or newer) and allowed by [`Ops::set_f32_pipeline`]. Otherwise
    /// they run on `gemm.cu`, which compiles for every supported GPU (sm_75 included).
    pub fn has_f32_pipeline(&self) -> bool {
        self.k.gemm_pipe.is_some() && self.f32_pipeline.get()
    }

    /// The cp.async kernel for the f32 product `g`, or `None` if it must use `gemm.cu`
    /// (bf16, the pipeline switched off or unavailable, or operands whose rows, offsets or
    /// batch strides are not 16-byte aligned). Tiles are 64 × 64 while 128 × 128 tiles would
    /// give fewer blocks than a quarter of the SMs (measured on an L40S, 2026-12-15: 64 × 64
    /// was 2.0× faster at 256³ and 1.65× at 512³, slower from 1024³ on), and 256 × 128 (one
    /// block per SM) while those make one wave of ¾ to all of the SMs (same day: the L8 f32
    /// step 113.4 → 111.8 ms; 256 × 128 for every larger product too made it 114.2 ms, and
    /// sozkz50's 263 → 270 ms). The f32 kernels run into the L40S's 350 W power cap: at a locked
    /// 1305 MHz 256 × 128 is per clock within 1% of 128 × 128 in NN and 8–9% faster in NT
    /// within one wave, 0–21% slower in NN and 12% slower to 6% faster in NT beyond it, and
    /// draws ≈ 10% less power, so under the cap it gets a higher clock (8192³ alone: 1815 vs
    /// 1350 MHz). The gain of one-wave 256 × 128 in the model is that clock (the L8 step is
    /// 141.2 ms both ways at 1305 MHz).
    fn f32_plan(&self, g: &Gemm) -> Option<F32Plan<'_>> {
        let kernels = self.k.gemm_pipe.as_ref()?;
        let aligned = [g.lda, g.ldb, g.offset_a, g.offset_b].iter().all(|v| v.is_multiple_of(4))
            && (g.batch == 1 || (g.stride_a.is_multiple_of(4) && g.stride_b.is_multiple_of(4)));
        if g.bf16 || !self.f32_pipeline.get() || !aligned {
            return None;
        }
        let sms = self.device.info().multiprocessors as usize;
        let tiles = g.m.div_ceil(TILE) * g.n.div_ceil(TILE) * g.batch;
        let large = g.m.div_ceil(2 * TILE) * g.n.div_ceil(TILE) * g.batch;
        let which = usize::from(g.trans_a) * 2 + usize::from(g.trans_b);
        let (tile, per_sm, index, shared) = if 4 * tiles < sms {
            ((TILE / 2, TILE / 2), 4, 4 + which, 0)
        } else if 4 * large >= 3 * sms && large <= sms {
            ((2 * TILE, TILE), 1, 8 + which, PIPE256_SHARED)
        } else {
            ((TILE, TILE), 2, which, 0)
        };
        Some(F32Plan { kernel: &kernels[index], tile, per_sm, shared })
    }

    /// [`Ops::gemm_splits`]' cost model for `tile.0 × tile.1` blocks of which `per_sm` are
    /// resident on one SM.
    fn splits_tiled(&self, g: &Gemm, tile: (usize, usize), per_sm: usize) -> usize {
        // (launch, floats per unit): bf16 tensor cores ≈ 26 ns per unit, f32 ≈ 0.55 µs;
        // the reduction moves ≈ 2 TB/s and starts in ≈ 3 µs
        let (launch, floats_per_unit) = if g.bf16 { (116, 6_450) } else { (6, 136_000) };
        let step = if g.bf16 { BK_BF16 } else { BK };
        let tiles = g.m.div_ceil(tile.0) * g.n.div_ceil(tile.1) * g.batch;
        let resident = per_sm * self.device.info().multiprocessors as usize;
        if g.k < 512 || tiles >= resident {
            return 1;
        }
        let floats = g.m * g.n * g.batch;
        let mut best = (usize::MAX, 1);
        for wanted in 1..=g.k / 256 {
            let chunk = g.k.div_ceil(wanted).next_multiple_of(step);
            let splits = g.k.div_ceil(chunk);
            let waves = (tiles * splits).div_ceil(resident);
            let reduce = if splits > 1 { launch + (splits + 1) * floats / floats_per_unit } else { 0 };
            let cost = waves * chunk + reduce;
            if cost < best.0 {
                best = (cost, splits);
            }
        }
        best.1
    }

    /// `C = alpha · op(A) · op(B) + beta · C` as described by `g`.
    ///
    /// # Errors
    /// `Error::Config` if a dimension is 0 or too large, a buffer is too short for the
    /// shape, the C matrices of a batch overlap, or a buffer is on another device;
    /// `Error::Driver` if a launch fails.
    pub fn gemm(&self, g: &Gemm, a: &DeviceBuffer<f32>, b: &DeviceBuffer<f32>, c: &mut DeviceBuffer<f32>) -> Result<()> {
        self.gemm_with(g, a, b, c, Epilogue::Plain)
    }

    /// [`Ops::gemm`] with element-wise work fused into its output (see [`Epilogue`]).
    ///
    /// # Errors
    /// As [`Ops::gemm`]; also `Error::Config` if a fused epilogue gets a batch, a `beta`,
    /// a strided C, matrices that are not `m × n`, a buffer on another device, or a
    /// dropout probability outside `[0, 1)`.
    pub fn gemm_with(&self, g: &Gemm, a: &DeviceBuffer<f32>, b: &DeviceBuffer<f32>, c: &mut DeviceBuffer<f32>, ep: Epilogue<'_>) -> Result<()> {
        g.check(a.len(), b.len(), c.len())?;
        self.on_device(&[a, b, c])?;
        let e = self.epilogue_args(g, c.len(), &ep)?;
        if e.e2_bf16 || e.inputs_bf16 {
            return Err(Error::Config("bf16 epilogue matrices need Ops::gemm_bf16".into()));
        }
        let (kind, e0, e1, e2, p, seed, rope) = (e.kind, e.e0, e.e1, e.e2, e.p, e.seed, e.rope);
        let null = KernelArg::Ptr(0);
        let splits = self.gemm_splits(g);
        if let Epilogue::Rope { tables, t, columns } = &ep
            && !(g.bf16 && splits == 1 && TILE.is_multiple_of(2 * tables.half) && tables.half.is_multiple_of(4))
        {
            if *columns != g.n {
                return Err(Error::Config("RoPE epilogue: rotating some columns needs the fused (bf16) path".into()));
            }
            // the rotation needs the element half a head away: only the staged bf16 epilogue has it
            self.gemm_with(g, a, b, c, Epilogue::Plain)?;
            let hd = 2 * tables.half;
            return self.rope(c, tables, [g.m / t, *t, g.n / hd, hd], 0, false);
        }
        let rope_args = [u32_of("rope positions", rope.0).map(|v| KernelArg::I32(v as i32))?, KernelArg::I32(rope.1 as i32), KernelArg::I32(rope.2 as i32)];
        let epi = [KernelArg::I32(kind), e0, e1, e2, p.into(), (1.0 / (1.0 - p)).into(), seed.into(), rope_args[0], rope_args[1], rope_args[2]];
        let which = usize::from(g.trans_a) * 2 + usize::from(g.trans_b);
        let (kernel, tile, shared) = if g.bf16 {
            let Some(k) = &self.k.gemm_bf16 else {
                return Err(self.too_old("bf16 GEMM", (8, 0)));
            };
            (&k.staged[which], (TILE, TILE), 0)
        } else if let Some(plan) = self.f32_plan(g) {
            (plan.kernel, plan.tile, plan.shared)
        } else {
            (&self.k.gemm[which], (TILE, TILE), 0)
        };
        let grid_xy = [u32_of("n tiles", g.n.div_ceil(tile.1))?, u32_of("m tiles", g.m.div_ceil(tile.0))?];
        let i = |v: usize| KernelArg::I32(v as i32);
        let l = |v: usize| KernelArg::I64(v as i64);
        if splits == 1 {
            let config = LaunchConfig { grid: [grid_xy[0], grid_xy[1], u32_of("batch", g.batch)?], block: [THREADS, 1, 1], shared_bytes: shared };
            let args = [i(g.m), i(g.n), i(g.k), at(a.arg(), g.offset_a, 4), i(g.lda), at(b.arg(), g.offset_b, 4), i(g.ldb), at(c.arg(), g.offset_c, 4), i(g.ldc), l(g.stride_a), l(g.stride_b), l(g.stride_c), g.alpha.into(), g.beta.into(), i(1), i(g.k)];
            return kernel.launch(config, &[&args[..], &epi].concat());
        }
        let chunk = g.k.div_ceil(splits).next_multiple_of(if g.bf16 { BK_BF16 } else { BK });
        let mn = g.m * g.n;
        let scratch = self.scratch(g.batch * splits * mn)?;
        let p = scratch.as_ref().expect("allocated");
        let config = LaunchConfig { grid: [grid_xy[0], grid_xy[1], u32_of("batch × splits", g.batch * splits)?], block: [THREADS, 1, 1], shared_bytes: shared };
        let args = [i(g.m), i(g.n), i(g.k), at(a.arg(), g.offset_a, 4), i(g.lda), at(b.arg(), g.offset_b, 4), i(g.ldb), p.arg(), i(g.n), l(g.stride_a), l(g.stride_b), l(mn), 1.0f32.into(), 0.0f32.into(), i(splits), i(chunk)];
        let plain = [KernelArg::I32(0), null, null, null, 0.0f32.into(), 1.0f32.into(), 0u64.into(), KernelArg::I32(0), KernelArg::I32(0), KernelArg::I32(0)];
        kernel.launch(config, &[&args[..], &plain].concat())?;
        self.reduce_splits(g, p, splits, at(c.arg(), g.offset_c, 4), &epi)
    }

    /// Adds the `splits` partial products in `p` (contiguous `m × n` slices, `splits` per
    /// batch entry) in order into C (`c`, at its offset) through the epilogue `epi`. Uses
    /// float4 loads when the rows, C's layout and the slices allow it; both kernels give the
    /// same bits.
    fn reduce_splits(&self, g: &Gemm, p: &DeviceBuffer<f32>, splits: usize, c: KernelArg, epi: &[KernelArg]) -> Result<()> {
        let mn = g.m * g.n;
        let i = |v: usize| KernelArg::I32(v as i32);
        let l = |v: usize| KernelArg::I64(v as i64);
        let wide = [g.n, g.ldc, g.stride_c, g.offset_c].iter().all(|v| v.is_multiple_of(4)) && mn < 1 << 31;
        let per_thread = if wide { 4 } else { 1 };
        let blocks = mn.div_ceil(THREADS as usize * per_thread).min(self.device.info().multiprocessors as usize * 8) as u32;
        let config = LaunchConfig { grid: [blocks, u32_of("batch", g.batch)?, 1], block: [THREADS, 1, 1], shared_bytes: 0 };
        let args = [i(g.m), i(g.n), p.arg(), i(splits), c, i(g.ldc), l(g.stride_c), g.alpha.into(), g.beta.into()];
        let kernel = if wide { &self.k.gemm_reduce4 } else { &self.k.gemm_reduce };
        kernel.launch(config, &[&args[..], epi].concat())
    }

    /// Checks a fused epilogue against the product (`c_len` elements of C) and returns its
    /// kernel arguments.
    fn epilogue_args(&self, g: &Gemm, c_len: usize, ep: &Epilogue<'_>) -> Result<EpiArgs> {
        let null = KernelArg::Ptr(0);
        let plain = EpiArgs { kind: 0, e0: null, e1: null, e2: null, e2_bf16: false, inputs_bf16: false, p: 0.0, seed: 0, rope: (0, 0, 0) };
        let mut extra: Vec<Input<'_>> = vec![];
        let mut out: Option<&Output<'_>> = None;
        let e = match ep {
            Epilogue::Plain => return Ok(plain),
            Epilogue::Rope { tables, t, columns } => {
                let hd = 2 * tables.half;
                if *t == 0 || !g.m.is_multiple_of(*t) || !g.n.is_multiple_of(hd) || tables.positions < *t || *columns > g.n || !columns.is_multiple_of(hd) {
                    return Err(Error::Config(format!("RoPE epilogue: {}×{} is not [b·{t}, heads·{hd}] within {} positions, or {columns} columns are not whole heads", g.m, g.n, tables.positions)));
                }
                self.on_device(&[&tables.cos, &tables.sin])?;
                EpiArgs { kind: 4, e0: tables.cos.arg(), e1: tables.sin.arg(), rope: (*t, tables.half, *columns), ..plain }
            }
            Epilogue::Residual { x, p, seed } => {
                if !(0.0..1.0).contains(p) {
                    return Err(Error::Config(format!("dropout probability must be in [0, 1), got {p}")));
                }
                extra.push(Input::F32(x));
                EpiArgs { kind: 1, e0: x.arg(), p: *p, seed: *seed, ..plain }
            }
            Epilogue::SwiGlu { gate, h } => {
                extra.push(*gate);
                out = Some(h);
                EpiArgs { kind: 2, e0: gate.arg(), e2: h.arg(), e2_bf16: h.is_bf16(), inputs_bf16: gate.is_bf16(), ..plain }
            }
            Epilogue::SwiGluBackward { gate, up, d_up } => {
                if gate.is_bf16() != up.is_bf16() {
                    return Err(Error::Config("SwiGLU backward epilogue: gate and up must have the same type".into()));
                }
                extra.extend([*gate, *up]);
                out = Some(d_up);
                EpiArgs { kind: 3, e0: gate.arg(), e1: up.arg(), e2: d_up.arg(), e2_bf16: d_up.is_bf16(), inputs_bf16: gate.is_bf16(), ..plain }
            }
        };
        let mn = g.m * g.n;
        if g.batch != 1 || g.beta != 0.0 || g.ldc != g.n {
            return Err(Error::Config("a fused GEMM epilogue needs one product, beta 0 and contiguous rows of C".into()));
        }
        // SwiGLU (and its backward pass) work element by element: C may be a block of rows
        // of a larger matrix (`offset_c`), whose matrices of the same shape are read and
        // written at the same offset. RoPE and the residual depend on the row and the index.
        let swiglu = matches!(ep, Epilogue::SwiGlu { .. } | Epilogue::SwiGluBackward { .. });
        if g.offset_c != 0 && !swiglu {
            return Err(Error::Config("only the SwiGLU epilogues take a C at an offset".into()));
        }
        let len = if swiglu { c_len } else { mn };
        same_len("GEMM epilogue output", len, c_len)?;
        for x in &extra {
            same_len("GEMM epilogue matrix", len, x.len())?;
            if !x.is_on(&self.device) {
                return Err(Error::Config("a buffer belongs to another device".into()));
            }
        }
        if let Some(o) = out {
            same_len("GEMM epilogue matrix", len, o.len())?;
            if !o.is_on(&self.device) {
                return Err(Error::Config("a buffer belongs to another device".into()));
            }
        }
        let input = if e.inputs_bf16 { 2 } else { 4 };
        let output = if e.e2_bf16 { 2 } else { 4 };
        // (unused matrices stay null)
        let shift = |arg: KernelArg, size: usize| if matches!(arg, KernelArg::Ptr(0)) { arg } else { at(arg, g.offset_c, size) };
        Ok(EpiArgs { e0: shift(e.e0, input), e1: shift(e.e1, input), e2: shift(e.e2, output), ..e })
    }

    /// A product of bf16 matrices on the tensor cores (compute capability 8.0 or newer):
    /// `C = alpha · op(A) · op(B) + beta · C` as described by `g` (its `bf16` flag is
    /// ignored), with f32 sums and an `f32` or bf16 `C`, and an optional fused epilogue.
    /// The operands are copied to shared memory with `cp.async` in a three-stage pipeline,
    /// so the contiguous dimension of A and B as stored (`k`, or `m`/`n` when transposed),
    /// their leading dimensions and batch strides must be multiples of 8. A bf16 C is only
    /// written (`beta` 0). On the same (rounded) values an f32 C has the bits of
    /// [`Ops::gemm_with`] with [`Gemm::bf16`]; fused epilogues and a bf16 C are written by one
    /// pass without split-K.
    ///
    /// # Errors
    /// As [`Ops::gemm_with`]; also `Error::Config` below compute capability 8.0, if a
    /// dimension, leading dimension or stride is not a multiple of 8 as above, if a bf16 C
    /// has `beta ≠ 0`, or a RoPE epilogue's head size does not divide 128 or its half is not
    /// a multiple of 4.
    pub fn gemm_bf16(&self, g: &Gemm, a: &DeviceBuffer<Bf16>, b: &DeviceBuffer<Bf16>, c: Output<'_>, ep: Epilogue<'_>) -> Result<()> {
        let g = &Gemm { bf16: true, ..*g };
        self.check_bf16_operands(g, a, b, c.len())?;
        let k = self.k.gemm_bf16.as_ref().expect("checked by check_bf16_operands");
        if !c.is_on(&self.device) {
            return Err(Error::Config("a buffer belongs to another device".into()));
        }
        let c_size = if c.is_bf16() { 2 } else { 4 };
        if c.is_bf16() && g.beta != 0.0 {
            return Err(Error::Config("gemm_bf16: a bf16 C cannot be accumulated (beta must be 0)".into()));
        }
        let e = self.epilogue_args(g, c.len(), &ep)?;
        if e.kind == 4 && !(TILE.is_multiple_of(2 * e.rope.1) && e.rope.1.is_multiple_of(4)) {
            return Err(Error::Config(format!("gemm_bf16: a RoPE epilogue needs a head size dividing {TILE} and a multiple of 8")));
        }
        // fused epilogues and bf16 outputs are written by the product itself: no split-K
        let splits = if e.kind != 0 || c.is_bf16() { 1 } else { self.splits_tiled(g, (TILE, TILE), 2) };
        let rope_args = [u32_of("rope positions", e.rope.0).map(|v| KernelArg::I32(v as i32))?, KernelArg::I32(e.rope.1 as i32), KernelArg::I32(e.rope.2 as i32)];
        let flags = KernelArg::I32(i32::from(c.is_bf16()) | (i32::from(e.e2_bf16) << 1) | (i32::from(e.inputs_bf16) << 2));
        let epi = [flags, KernelArg::I32(e.kind), e.e0, e.e1, e.e2, e.p.into(), (1.0 / (1.0 - e.p)).into(), e.seed.into(), rope_args[0], rope_args[1], rope_args[2]];
        let kernel = &k.cp[usize::from(g.trans_a) * 2 + usize::from(g.trans_b)];
        let grid_xy = [u32_of("n tiles", g.n.div_ceil(TILE))?, u32_of("m tiles", g.m.div_ceil(TILE))?];
        let i = |v: usize| KernelArg::I32(v as i32);
        let l = |v: usize| KernelArg::I64(v as i64);
        if splits == 1 {
            let config = LaunchConfig { grid: [grid_xy[0], grid_xy[1], u32_of("batch", g.batch)?], block: [THREADS, 1, 1], shared_bytes: 0 };
            let args = [i(g.m), i(g.n), i(g.k), at(a.arg(), g.offset_a, 2), i(g.lda), at(b.arg(), g.offset_b, 2), i(g.ldb), at(c.arg(), g.offset_c, c_size), i(g.ldc), l(g.stride_a), l(g.stride_b), l(g.stride_c), g.alpha.into(), g.beta.into(), i(1), i(g.k)];
            return kernel.launch(config, &[&args[..], &epi].concat());
        }
        let scratch = self.gemm_bf16_slices(g, a, b, kernel, splits)?;
        let p = scratch.as_ref().expect("allocated");
        self.reduce_splits(g, p, splits, at(c.arg(), g.offset_c, 4), &epi[1..])
    }

    /// Every expert's block of rows times its own matrix, in one launch (a mixture of experts,
    /// after [`Ops::moe_route`]): for expert `e` with rows `o..o + c` ([`MoeRouting::blocks`]),
    /// `C[o..o + c] = alpha · A[o..o + c] · op(B_e) + beta · C[o..o + c]`, where `B_e` starts at
    /// `offset_b + e · stride_b` of `b` (`g`'s batch stride of B). `g` describes all rows:
    /// `m = tokens · top_k`, `n`, `k`, A not transposed, one product. Every tile lies inside
    /// one expert's rows and adds its products in the order of [`Ops::gemm_bf16`] without
    /// split-K, so the result has the bits of per-expert products that are not split. The
    /// epilogue is `Plain`, `SwiGlu` or `SwiGluBackward` (its matrices are `[m, n]` like C).
    ///
    /// # Errors
    /// As [`Ops::gemm_bf16`]; also `Error::Config` if `routing` has not been routed, `m` is
    /// not its slot count, A is transposed, `g` has a batch, the last expert's B does not fit
    /// in `b`, `stride_b` is not a multiple of 8, or the epilogue is RoPE or a residual.
    pub fn gemm_bf16_experts(&self, g: &Gemm, routing: &MoeRouting, a: &DeviceBuffer<Bf16>, b: &DeviceBuffer<Bf16>, c: Output<'_>, ep: Epilogue<'_>) -> Result<()> {
        self.check_routed("gemm_bf16_experts", routing)?;
        let g = &Gemm { bf16: true, ..*g };
        let experts = routing.experts;
        if g.m != routing.n * routing.top_k || g.trans_a || g.batch != 1 || !g.stride_b.is_multiple_of(8) {
            return Err(Error::Config(format!("gemm_bf16_experts {g:?}: needs m = {} slots, A not transposed, one product and a B stride that is a multiple of 8", routing.n * routing.top_k)));
        }
        if matches!(ep, Epilogue::Rope { .. } | Epilogue::Residual { .. }) {
            return Err(Error::Config("gemm_bf16_experts: only the plain and SwiGLU epilogues".into()));
        }
        self.check_bf16_operands(g, a, b, c.len())?;
        let last = (experts - 1).checked_mul(g.stride_b).and_then(|s| s.checked_add(g.offset_b));
        let Some(last) = last else {
            return Err(Error::Config(format!("gemm_bf16_experts {g:?}: B stride too large")));
        };
        self.check_bf16_operands(&Gemm { offset_b: last, ..*g }, a, b, c.len())?;
        if !c.is_on(&self.device) {
            return Err(Error::Config("a buffer belongs to another device".into()));
        }
        if c.is_bf16() && g.beta != 0.0 {
            return Err(Error::Config("gemm_bf16_experts: a bf16 C cannot be accumulated (beta must be 0)".into()));
        }
        let e = self.epilogue_args(g, c.len(), &ep)?;
        let k = self.k.gemm_bf16.as_ref().expect("checked by check_bf16_operands");
        let c_size = if c.is_bf16() { 2 } else { 4 };
        let flags = KernelArg::I32(i32::from(c.is_bf16()) | (i32::from(e.e2_bf16) << 1) | (i32::from(e.inputs_bf16) << 2));
        let i = |v: usize| KernelArg::I32(v as i32);
        let l = |v: usize| KernelArg::I64(v as i64);
        let config = LaunchConfig { grid: [u32_of("n tiles", g.n.div_ceil(TILE))?, u32_of("row tiles", routing.tile_capacity)?, 1], block: [THREADS, 1, 1], shared_bytes: 0 };
        let args = [i(g.m), i(g.n), i(g.k), at(a.arg(), g.offset_a, 2), i(g.lda), at(b.arg(), g.offset_b, 2), i(g.ldb), at(c.arg(), g.offset_c, c_size), i(g.ldc), l(0), l(g.stride_b), l(0), g.alpha.into(), g.beta.into(), i(1), i(g.k)];
        let epi = [flags, KernelArg::I32(e.kind), e.e0, e.e1, e.e2, e.p.into(), (1.0 / (1.0 - e.p)).into(), e.seed.into(), i(0), i(0), i(0)];
        let tiles = at(routing.table_dev.arg(), experts + 1, 4);
        k.rows[usize::from(g.trans_b)].launch(config, &[&args[..], &epi, &[tiles, KernelArg::Ptr(0)]].concat())
    }

    /// Every expert's weight gradient in one launch (a mixture of experts, after
    /// [`Ops::moe_route`]): for expert `e` with rows `o..o + c` ([`MoeRouting::blocks`]),
    /// `C_e = alpha · A[o..o + c]ᵀ · B[o..o + c] + beta · C_e`, where `C_e` is `c[e]` (at
    /// `g`'s offset of C). `g`: `m × n` of one `C_e`, `k = tokens · top_k`, A transposed
    /// (stored `[k, m]`), B not (`[k, n]`), one product. An expert without rows gets
    /// `beta · C_e`. The sums run over the expert's rows in the order of [`Ops::gemm_bf16`]
    /// without split-K, so they have the bits of per-expert products that are not split. The
    /// buffers' addresses reach the kernel through a small table written by a kernel, so
    /// nothing waits for the device.
    ///
    /// # Errors
    /// As [`Ops::gemm_bf16`]; also `Error::Config` if `routing` has not been routed, `k` is
    /// not its slot count, A is not transposed or B is, `g` has a batch, `c` does not hold one
    /// buffer per expert, or a C matrix does not fit in its buffer.
    pub fn gemm_bf16_expert_grads(&self, g: &Gemm, routing: &MoeRouting, a: &DeviceBuffer<Bf16>, b: &DeviceBuffer<Bf16>, c: &mut [&mut DeviceBuffer<f32>]) -> Result<()> {
        self.check_routed("gemm_bf16_expert_grads", routing)?;
        let experts = routing.experts;
        if g.k != routing.n * routing.top_k || !g.trans_a || g.trans_b || g.batch != 1 || c.len() != experts {
            return Err(Error::Config(format!("gemm_bf16_expert_grads {g:?}: needs k = {} slots, A transposed, B not, one product and {experts} C buffers (got {})", routing.n * routing.top_k, c.len())));
        }
        let g = &Gemm { bf16: true, ..*g };
        for ce in c.iter() {
            self.check_bf16_operands(g, a, b, ce.len())?;
            if !ce.is_on(&self.device) {
                return Err(Error::Config("a buffer belongs to another device".into()));
            }
        }
        let k = self.k.gemm_bf16.as_ref().expect("checked by check_bf16_operands");
        let mut table = self.pointers.borrow_mut();
        if table.as_ref().is_none_or(|t| t.len() < experts) {
            *table = None;
            *table = Some(self.device.alloc(experts)?);
        }
        let table = table.as_ref().expect("allocated");
        let i = |v: usize| KernelArg::I32(v as i32);
        for (start, group) in (0..).step_by(8).zip(c.chunks(8)) {
            let mut ptrs = [KernelArg::U64(0); 8];
            for (p, ce) in ptrs.iter_mut().zip(group) {
                if let KernelArg::Ptr(addr) = at(ce.arg(), g.offset_c, 4) {
                    *p = KernelArg::U64(addr);
                }
            }
            let one = LaunchConfig { grid: [1, 1, 1], block: [32, 1, 1], shared_bytes: 0 };
            k.set_pointers.launch(one, &[&[table.arg(), i(start), i(group.len())][..], &ptrs].concat())?;
        }
        let l = |v: usize| KernelArg::I64(v as i64);
        let config = LaunchConfig { grid: [u32_of("n tiles", g.n.div_ceil(TILE))?, u32_of("m tiles", g.m.div_ceil(TILE))?, u32_of("experts", experts)?], block: [THREADS, 1, 1], shared_bytes: 0 };
        let null = KernelArg::Ptr(0);
        let args = [i(g.m), i(g.n), i(g.k), at(a.arg(), g.offset_a, 2), i(g.lda), at(b.arg(), g.offset_b, 2), i(g.ldb), null, i(g.ldc), l(0), l(0), l(0), g.alpha.into(), g.beta.into(), i(1), i(g.k)];
        let plain = [i(0), i(0), null, null, null, 0.0f32.into(), 1.0f32.into(), 0u64.into(), i(0), i(0), i(0)];
        k.kgroup.launch(config, &[&args[..], &plain, &[routing.table_dev.arg(), table.arg()]].concat())
    }

    /// Checks a bf16 product's shape, operands and alignment (`c_len`: C's length) and that
    /// the device has the bf16 kernels.
    fn check_bf16_operands(&self, g: &Gemm, a: &DeviceBuffer<Bf16>, b: &DeviceBuffer<Bf16>, c_len: usize) -> Result<()> {
        if self.k.gemm_bf16.is_none() {
            return Err(self.too_old("bf16 GEMM", (8, 0)));
        }
        g.check(a.len(), b.len(), c_len)?;
        if !(a.is_on(&self.device) && b.is_on(&self.device)) {
            return Err(Error::Config("a buffer belongs to another device".into()));
        }
        let a_cols = if g.trans_a { g.m } else { g.k };
        let b_cols = if g.trans_b { g.k } else { g.n };
        let strides = if g.batch > 1 { [g.stride_a, g.stride_b] } else { [0, 0] };
        if ![a_cols, b_cols, g.lda, g.ldb, strides[0], strides[1], g.offset_a, g.offset_b].iter().all(|v| v.is_multiple_of(8)) {
            return Err(Error::Config(format!("gemm_bf16 {g:?}: rows, leading dimensions, strides and offsets of A and B must be multiples of 8")));
        }
        Ok(())
    }

    /// Runs the `splits` K slices of a checked bf16 product into the scratch buffer:
    /// `batch · splits` contiguous `m × n` partial products (alpha 1, beta 0).
    fn gemm_bf16_slices(&self, g: &Gemm, a: &DeviceBuffer<Bf16>, b: &DeviceBuffer<Bf16>, kernel: &Kernel, splits: usize) -> Result<std::cell::RefMut<'_, Option<DeviceBuffer<f32>>>> {
        let i = |v: usize| KernelArg::I32(v as i32);
        let l = |v: usize| KernelArg::I64(v as i64);
        let chunk = g.k.div_ceil(splits).next_multiple_of(BK_BF16);
        let mn = g.m * g.n;
        let scratch = self.scratch(g.batch * splits * mn)?;
        let p = scratch.as_ref().expect("allocated");
        let grid = [u32_of("n tiles", g.n.div_ceil(TILE))?, u32_of("m tiles", g.m.div_ceil(TILE))?, u32_of("batch × splits", g.batch * splits)?];
        let config = LaunchConfig { grid, block: [THREADS, 1, 1], shared_bytes: 0 };
        let args = [i(g.m), i(g.n), i(g.k), at(a.arg(), g.offset_a, 2), i(g.lda), at(b.arg(), g.offset_b, 2), i(g.ldb), p.arg(), i(g.n), l(g.stride_a), l(g.stride_b), l(mn), 1.0f32.into(), 0.0f32.into(), i(splits), i(chunk)];
        let null = KernelArg::Ptr(0);
        let plain = [KernelArg::I32(0), KernelArg::I32(0), null, null, null, 0.0f32.into(), 1.0f32.into(), 0u64.into(), KernelArg::I32(0), KernelArg::I32(0), KernelArg::I32(0)];
        kernel.launch(config, &[&args[..], &plain].concat())?;
        Ok(scratch)
    }

    /// Rounds the `rows × cols` matrix `x` to bf16 into a column block of `y`: element
    /// `(r, c)` goes to `y[offset + r · ld + c]` (e.g. weight matrices side by side).
    ///
    /// # Errors
    /// `Error::Config` below compute capability 8.0, if `x` is not `rows × cols` for some
    /// `rows`, `ld < cols`, the block does not fit in `y`, or a buffer is on another device;
    /// `Error::Driver` if the launch fails.
    pub fn to_bf16_block(&self, x: &DeviceBuffer<f32>, cols: usize, y: &mut DeviceBuffer<Bf16>, ld: usize, offset: usize) -> Result<()> {
        let Some(k) = &self.k.gemm_bf16 else {
            return Err(self.too_old("bf16 conversion", (8, 0)));
        };
        let rows = rows_of("to_bf16_block", x.len(), cols)?;
        let end = (rows - 1).checked_mul(ld).and_then(|v| v.checked_add(offset + cols));
        if ld < cols || end.is_none_or(|e| e > y.len()) {
            return Err(Error::Config(format!("to_bf16_block: {rows}×{cols} at {offset} with row length {ld} does not fit in {} elements", y.len())));
        }
        if !(x.is_on(&self.device) && y.is_on(&self.device)) {
            return Err(Error::Config("a buffer belongs to another device".into()));
        }
        let args = [x.arg(), at(y.arg(), offset, 2), KernelArg::I64(x.len() as i64), KernelArg::I64(cols as i64), KernelArg::I64(ld as i64)];
        k.to_bf16_block.launch(self.elementwise(x.len()), &args)
    }

    /// `y = bf16(x)` (round to nearest even, as [`Bf16::from_f32`]).
    ///
    /// # Errors
    /// `Error::Config` below compute capability 8.0, on a length mismatch or another
    /// device; `Error::Driver` if the launch fails.
    pub fn to_bf16(&self, x: &DeviceBuffer<f32>, y: &mut DeviceBuffer<Bf16>) -> Result<()> {
        let Some(k) = &self.k.gemm_bf16 else {
            return Err(self.too_old("bf16 conversion", (8, 0)));
        };
        same_len("to_bf16", x.len(), y.len())?;
        if !(x.is_on(&self.device) && y.is_on(&self.device)) {
            return Err(Error::Config("a buffer belongs to another device".into()));
        }
        k.to_bf16.launch(self.elementwise(x.len()), &[x.arg(), y.arg(), KernelArg::I64(x.len() as i64)])
    }

    // ------------------------------------------------------------------ FP8

    /// Whether this device has the FP8 kernels (compute capability 8.9 or newer; they are
    /// compiled on first use, which takes NVRTC about 20 s).
    pub fn has_fp8(&self) -> bool {
        self.device.info().compute_capability >= (8, 9)
    }

    /// The FP8 kernels, compiled on the first call.
    fn fp8(&self) -> Result<&Fp8Kernels> {
        if !self.has_fp8() {
            return Err(self.too_old("FP8", (8, 9)));
        }
        if let Some(k) = self.fp8.get() {
            return Ok(k);
        }
        let k = Self::compile_fp8(&self.device)?;
        Ok(self.fp8.get_or_init(|| k))
    }

    /// Writes `[q, 1 / q, amax]` for converting `x` to `format` into `scale`: `amax` is the
    /// largest magnitude of `x` (NaN ignored), `q` is `format.scale_for(amax)` (a power of
    /// two). Nothing is copied to the host.
    ///
    /// # Errors
    /// `Error::Config` below compute capability 8.9, if `x` is empty, `scale` does not hold
    /// [`FP8_SCALE_LEN`] floats, or a buffer is on another device; `Error::Driver` if a launch
    /// fails.
    pub fn fp8_scale<E: Activation>(&self, x: &DeviceBuffer<E>, format: Fp8Format, scale: &mut DeviceBuffer<f32>) -> Result<()> {
        let k = self.fp8()?;
        same_len("fp8_scale", FP8_SCALE_LEN, scale.len())?;
        if x.is_empty() {
            return Err(Error::Config("fp8_scale: empty tensor".into()));
        }
        if !(x.is_on(&self.device) && scale.is_on(&self.device)) {
            return Err(Error::Config("a buffer belongs to another device".into()));
        }
        let partial = self.scratch(FP8_AMAX_BLOCKS)?;
        let partial = partial.as_ref().expect("allocated");
        let blocks = x.len().div_ceil(THREADS as usize).min(FP8_AMAX_BLOCKS);
        let config = LaunchConfig { grid: [blocks as u32, 1, 1], block: [THREADS, 1, 1], shared_bytes: 0 };
        k.amax.launch(config, &[x.arg(), KernelArg::I32(i32::from(E::IS_BF16)), KernelArg::I64(x.len() as i64), partial.arg()])?;
        let one = LaunchConfig { grid: [1, 1, 1], block: [THREADS, 1, 1], shared_bytes: 0 };
        k.scale.launch(one, &[partial.arg(), KernelArg::I32(blocks as i32), format.max().into(), scale.arg()])
    }

    /// Converts the matrix `x` (rows of `cols`) to `format` with the scale `q = scale[0]`:
    /// `y = encode(x · q)` (as [`Fp8Format::encode`]), row-major, or transposed (`cols ×
    /// rows`) when `transpose`, which gives the K-major copy that [`Ops::gemm_fp8`] needs of
    /// an operand stored the other way.
    ///
    /// # Errors
    /// `Error::Config` below compute capability 8.9, if `x` is not rows of `cols`, `y` has
    /// another length, `scale` does not hold [`FP8_SCALE_LEN`] floats, a dimension exceeds
    /// the grid, or a buffer is on another device; `Error::Driver` if the launch fails.
    pub fn fp8_cast<E: Activation>(&self, x: &DeviceBuffer<E>, cols: usize, scale: &DeviceBuffer<f32>, format: Fp8Format, y: &mut DeviceBuffer<u8>, transpose: bool) -> Result<()> {
        let k = self.fp8()?;
        let rows = rows_of("fp8_cast", x.len(), cols)?;
        same_len("fp8_cast", x.len(), y.len())?;
        same_len("fp8_cast scale", FP8_SCALE_LEN, scale.len())?;
        if !(x.is_on(&self.device) && y.is_on(&self.device) && scale.is_on(&self.device)) {
            return Err(Error::Config("a buffer belongs to another device".into()));
        }
        let (gx, gy) = (cols.div_ceil(32), rows.div_ceil(32));
        if gy > 65_535 || rows > i32::MAX as usize || cols > i32::MAX as usize {
            return Err(Error::Config(format!("fp8_cast: {rows} × {cols} is too large")));
        }
        let config = LaunchConfig { grid: [u32_of("column tiles", gx)?, gy as u32, 1], block: [32, 8, 1], shared_bytes: 0 };
        let args = [x.arg(), KernelArg::I32(i32::from(E::IS_BF16)), KernelArg::I32(rows as i32), KernelArg::I32(cols as i32), scale.arg(), y.arg(), KernelArg::I32(fp8_index(format)), KernelArg::I32(i32::from(transpose))];
        k.cast.launch(config, &args)
    }

    /// Quantises the `rows × cols` matrix `x` to `format` in groups of one row and
    /// [`FP8_GROUP`](crate::FP8_GROUP) columns: `y = fp8(x · q)` with `q = format.group_scale_for(the group's
    /// amax)` (NaN ignored in the amax), and the factors `1 / q` in `scales` as laid out by
    /// [`GroupScales`] (`GroupScales { rows, cols }.len()` bytes), for [`Fp8Scale::Groups`].
    /// One pass over `x`; nothing is copied to the host.
    ///
    /// # Errors
    /// `Error::Config` below compute capability 8.9, if `x` is not rows of `cols`, `y` has
    /// another length, `scales` another length than [`GroupScales::len`], or a buffer is on
    /// another device; `Error::Driver` if the launch fails.
    pub fn fp8_quantize_groups<E: Activation>(&self, x: &DeviceBuffer<E>, cols: usize, format: Fp8Format, y: &mut DeviceBuffer<u8>, scales: &mut DeviceBuffer<u8>) -> Result<()> {
        let k = self.fp8()?;
        let rows = rows_of("fp8_quantize_groups", x.len(), cols)?;
        same_len("fp8_quantize_groups", x.len(), y.len())?;
        same_len("fp8_quantize_groups scales", GroupScales { rows, cols }.len(), scales.len())?;
        if !(x.is_on(&self.device) && y.is_on(&self.device) && scales.is_on(&self.device)) {
            return Err(Error::Config("a buffer belongs to another device".into()));
        }
        if rows > i32::MAX as usize || cols > i32::MAX as usize {
            return Err(Error::Config(format!("fp8_quantize_groups: {rows} × {cols} is too large")));
        }
        let warps = rows * cols.div_ceil(128);
        let config = self.elementwise(warps * 32);
        let i = |v: usize| KernelArg::I32(v as i32);
        let args = [x.arg(), i(usize::from(E::IS_BF16)), i(rows), i(cols), KernelArg::I32(fp8_index(format)), format.max().into(), y.arg(), scales.arg()];
        k.quantize_groups.launch(config, &args)
    }

    /// An FP8 product on the tensor cores (compute capability 8.9 or newer):
    /// `C = alpha · sa · sb · A · Bᵀ + beta · C` for `g` with `trans_b` and without `trans_a`
    /// (A stored `m × k`, B stored `n × k`; its `bf16` flag is ignored), where `sa`, `sb` are
    /// the operands' dequantisation factors `1 / q` (1 without a scale), with the fused
    /// epilogues of [`Ops::gemm_bf16`] applied to the dequantised sums. Sums are f32 in a
    /// fixed order, promoted to f32 once per K tile of 64 (see `kernels/gemm_fp8.cu`); C is
    /// `f32` or bf16 (bf16 only written, `beta` 0). `k`, the leading dimensions, offsets and
    /// (batched) strides of A and B must be multiples of 16.
    ///
    /// # Errors
    /// As [`Ops::gemm_bf16`]; also `Error::Config` below compute capability 8.9, for a
    /// transposed A or an untransposed B, a dimension not a multiple of 16 as above, or a
    /// scale buffer that does not hold [`FP8_SCALE_LEN`] floats.
    pub fn gemm_fp8(&self, g: &Gemm, a: Fp8Operand<'_>, b: Fp8Operand<'_>, c: Output<'_>, ep: Epilogue<'_>) -> Result<()> {
        let e = self.epilogue_args(g, c.len(), &ep)?;
        let (kernel, dq) = self.check_fp8_operands(g, &a, &b, c.len(), e.kind != 0)?;
        let g = &Gemm { bf16: true, ..*g };
        if !c.is_on(&self.device) {
            return Err(Error::Config("a buffer belongs to another device".into()));
        }
        if c.is_bf16() && g.beta != 0.0 {
            return Err(Error::Config("gemm_fp8: a bf16 C cannot be accumulated (beta must be 0)".into()));
        }
        if e.kind == 4 && !(TILE.is_multiple_of(2 * e.rope.1) && e.rope.1.is_multiple_of(4)) {
            return Err(Error::Config(format!("gemm_fp8: a RoPE epilogue needs a head size dividing {TILE} and a multiple of 8")));
        }
        let c_size = if c.is_bf16() { 2 } else { 4 };
        // fused epilogues and bf16 outputs are written by the product itself: no split-K
        let splits = if e.kind != 0 || c.is_bf16() { 1 } else { self.fp8_splits(g) };
        let rope_args = [u32_of("rope positions", e.rope.0).map(|v| KernelArg::I32(v as i32))?, KernelArg::I32(e.rope.1 as i32), KernelArg::I32(e.rope.2 as i32)];
        let flags = KernelArg::I32(i32::from(c.is_bf16()) | (i32::from(e.e2_bf16) << 1) | (i32::from(e.inputs_bf16) << 2));
        let epi = [flags, KernelArg::I32(e.kind), e.e0, e.e1, e.e2, e.p.into(), (1.0 / (1.0 - e.p)).into(), e.seed.into(), rope_args[0], rope_args[1], rope_args[2]];
        if splits == 1 {
            let i = |v: usize| KernelArg::I32(v as i32);
            let l = |v: usize| KernelArg::I64(v as i64);
            let grid = [u32_of("n tiles", g.n.div_ceil(TILE))?, u32_of("m tiles", g.m.div_ceil(TILE))?, u32_of("batch", g.batch)?];
            let config = LaunchConfig { grid, block: [THREADS, 1, 1], shared_bytes: 0 };
            let (pa, pb) = (at(a.data.arg(), g.offset_a, 1), at(b.data.arg(), g.offset_b, 1));
            let args = [i(g.m), i(g.n), i(g.k), pa, i(g.lda), pb, i(g.ldb), at(c.arg(), g.offset_c, c_size), i(g.ldc), l(g.stride_a), l(g.stride_b), l(g.stride_c), g.alpha.into(), dq[0], dq[1], g.beta.into(), i(1), i(g.k)];
            return kernel.launch(config, &[&args[..], &epi, &dq[2..]].concat());
        }
        // K slices (dequantised, alpha 1) into the scratch buffer, then alpha and beta in the sum
        let scratch = self.gemm_fp8_slices(g, &a, &b, kernel, dq, splits)?;
        let p = scratch.as_ref().expect("allocated");
        self.reduce_splits(g, p, splits, at(c.arg(), g.offset_c, 4), &epi[1..])
    }

    /// The number of K splits of an FP8 product: [`Ops::gemm_splits`]' choice, with slices
    /// rounded to whole K tiles of 64.
    fn fp8_splits(&self, g: &Gemm) -> usize {
        let splits = self.splits_tiled(g, (TILE, TILE), 2);
        g.k.div_ceil(g.k.div_ceil(splits).next_multiple_of(BK_FP8))
    }

    /// Checks an FP8 product's shape, operands, scales and alignment (`c_len`: C's length)
    /// and returns its kernel (with the fused epilogues if `fused`) and the dequantisation
    /// arguments.
    fn check_fp8_operands(&self, g: &Gemm, a: &Fp8Operand<'_>, b: &Fp8Operand<'_>, c_len: usize, fused: bool) -> Result<(&Kernel, [KernelArg; 4])> {
        let k = self.fp8()?;
        if g.trans_a || !g.trans_b {
            return Err(Error::Config("gemm_fp8: A must be stored m × k and B n × k (trans_b, not trans_a)".into()));
        }
        g.check(a.data.len(), b.data.len(), c_len)?;
        let strides = if g.batch > 1 { [g.stride_a, g.stride_b] } else { [0, 0] };
        if ![g.k, g.lda, g.ldb, strides[0], strides[1], g.offset_a, g.offset_b].iter().all(|v| v.is_multiple_of(16)) {
            return Err(Error::Config(format!("gemm_fp8 {g:?}: k, leading dimensions, strides and offsets of A and B must be multiples of 16")));
        }
        let mut dq = [KernelArg::Ptr(0), KernelArg::Ptr(0), KernelArg::Ptr(0), KernelArg::I32(0)];
        for (slot, (op, is_a)) in [(a, true), (b, false)].into_iter().enumerate() {
            if !op.data.is_on(&self.device) {
                return Err(Error::Config("a buffer belongs to another device".into()));
            }
            match op.scale {
                Fp8Scale::None => {}
                Fp8Scale::Tensor(s) => {
                    same_len("gemm_fp8 scale", FP8_SCALE_LEN, s.len())?;
                    self.on_device(&[s])?;
                    dq[slot] = at(s.arg(), 1, 4);
                }
                Fp8Scale::Groups(s) => {
                    if !is_a || g.batch != 1 || g.offset_a != 0 {
                        return Err(Error::Config("gemm_fp8: group scales are for A only, in one product at offset 0".into()));
                    }
                    same_len("gemm_fp8 group scales", GroupScales { rows: g.m, cols: g.k }.len(), s.len())?;
                    if !s.is_on(&self.device) {
                        return Err(Error::Config("a buffer belongs to another device".into()));
                    }
                    dq[2] = s.arg();
                    dq[3] = KernelArg::I32(i32::try_from(g.m.div_ceil(64)).map_err(|_| Error::Config("gemm_fp8: m is too large".into()))?);
                }
            }
        }
        let variant = 2 * usize::from(fused) + usize::from(matches!(a.scale, Fp8Scale::Groups(_)));
        Ok((&k.gemm[variant][fp8_index(a.format) as usize * 2 + fp8_index(b.format) as usize], dq))
    }

    /// Runs the `splits` K slices of a checked FP8 product into the scratch buffer:
    /// `batch · splits` contiguous `m × n` dequantised partial products (alpha 1, beta 0).
    fn gemm_fp8_slices(&self, g: &Gemm, a: &Fp8Operand<'_>, b: &Fp8Operand<'_>, kernel: &Kernel, dq: [KernelArg; 4], splits: usize) -> Result<std::cell::RefMut<'_, Option<DeviceBuffer<f32>>>> {
        let i = |v: usize| KernelArg::I32(v as i32);
        let l = |v: usize| KernelArg::I64(v as i64);
        let chunk = g.k.div_ceil(splits).next_multiple_of(BK_FP8);
        let mn = g.m * g.n;
        let scratch = self.scratch(g.batch * splits * mn)?;
        let p = scratch.as_ref().expect("allocated");
        let grid = [u32_of("n tiles", g.n.div_ceil(TILE))?, u32_of("m tiles", g.m.div_ceil(TILE))?, u32_of("batch × splits", g.batch * splits)?];
        let config = LaunchConfig { grid, block: [THREADS, 1, 1], shared_bytes: 0 };
        let (pa, pb) = (at(a.data.arg(), g.offset_a, 1), at(b.data.arg(), g.offset_b, 1));
        let args = [i(g.m), i(g.n), i(g.k), pa, i(g.lda), pb, i(g.ldb), p.arg(), i(g.n), l(g.stride_a), l(g.stride_b), l(mn), 1.0f32.into(), dq[0], dq[1], 0.0f32.into(), i(splits), i(chunk)];
        let null = KernelArg::Ptr(0);
        let plain = [KernelArg::I32(0), KernelArg::I32(0), null, null, null, 0.0f32.into(), 1.0f32.into(), 0u64.into(), KernelArg::I32(0), KernelArg::I32(0), KernelArg::I32(0)];
        kernel.launch(config, &[&args[..], &plain, &dq[2..]].concat())?;
        Ok(scratch)
    }

    /// [`Ops::gemm_bf16_rms_backward`] with an FP8 product ([`Ops::gemm_fp8`]): `dy = alpha ·
    /// sa · sb · A · Bᵀ (+ beta · dy)`, then the RMSNorm's backward pass on `dy` and the
    /// optional dropout of `dx`, fused with the split-K sum where the product is split.
    ///
    /// # Errors
    /// As [`Ops::gemm_bf16_rms_backward`] and [`Ops::gemm_fp8`].
    pub fn gemm_fp8_rms_backward(&self, g: &Gemm, a: Fp8Operand<'_>, b: Fp8Operand<'_>, dy: &mut DeviceBuffer<f32>, rms: RmsBackward<'_>) -> Result<()> {
        let rows = self.check_rms_product(g, dy, &rms)?;
        let (kernel, dq) = self.check_fp8_operands(g, &a, &b, dy.len(), false)?;
        self.on_device(&[&*dy])?;
        let g = &Gemm { bf16: true, ..*g };
        let splits = self.fp8_splits(g);
        if rms_rows_vec(g.n).is_none() || splits == 1 {
            self.gemm_fp8(g, a, b, dy.into(), Epilogue::Plain)?;
            return self.rms_backward_after(rows, dy, rms);
        }
        let scratch = self.gemm_fp8_slices(g, &a, &b, kernel, dq, splits)?;
        let p = scratch.as_ref().expect("allocated");
        let RmsBackward { x, w, rstd, dx, dw, add, dropout } = rms;
        self.rms_backward_rows(rows, x, w, rstd, dy, dx, dw, add, Some((p, splits, g.alpha, g.beta)), dropout.as_ref())
    }

    // ------------------------------------------------------------------ element-wise

    /// `y = a + b`.
    ///
    /// # Errors
    /// `Error::Config` on a length mismatch or another device; `Error::Driver` if the
    /// launch fails.
    pub fn add(&self, a: &DeviceBuffer<f32>, b: &DeviceBuffer<f32>, y: &mut DeviceBuffer<f32>) -> Result<()> {
        same_len("add", a.len(), b.len())?;
        same_len("add", a.len(), y.len())?;
        self.on_device(&[a, b, y])?;
        self.k.add.launch(self.elementwise(y.len()), &[a.arg(), b.arg(), y.arg(), KernelArg::U64(y.len() as u64)])
    }

    /// `y += x` (the residual connection).
    ///
    /// # Errors
    /// As [`Ops::add`].
    pub fn add_assign(&self, y: &mut DeviceBuffer<f32>, x: &DeviceBuffer<f32>) -> Result<()> {
        same_len("add_assign", y.len(), x.len())?;
        self.on_device(&[x, y])?;
        self.k.add.launch(self.elementwise(y.len()), &[y.arg(), x.arg(), y.arg(), KernelArg::U64(y.len() as u64)])
    }

    /// `y = x + y` (`x_first`) or `y = y + x` on `stream`: the gradient sums of
    /// [`crate::DataParallel`], which fix the order of the operands.
    pub(crate) fn sum_into_on(&self, stream: &crate::driver::Stream, y: &mut DeviceBuffer<f32>, x: &DeviceBuffer<f32>, x_first: bool) -> Result<()> {
        same_len("sum_into", y.len(), x.len())?;
        self.on_device(&[x, y])?;
        let (a, b) = if x_first { (x.arg(), y.arg()) } else { (y.arg(), x.arg()) };
        self.k.add.launch_on(stream, self.elementwise(y.len()), &[a, b, y.arg(), KernelArg::U64(y.len() as u64)])
    }

    /// On `stream`: rounds `x` to bf16 in place and writes its bits to `y[offset..]` (the
    /// bf16 gradient exchange of [`crate::DataParallel`]).
    pub(crate) fn grad_round_bf16_on(&self, stream: &crate::driver::Stream, x: &mut DeviceBuffer<f32>, y: &mut DeviceBuffer<Bf16>, offset: usize) -> Result<()> {
        self.check_slice("grad_round_bf16", x, y, offset)?;
        self.k.grad_round_bf16.launch_on(stream, self.elementwise(x.len()), &[x.arg(), at(y.arg(), offset, 2), KernelArg::U64(x.len() as u64)])
    }

    /// On `stream`: `y = a + x[offset..]` with `a` = `y` when `None`, or `y = x[offset..]`
    /// widened when `widen`.
    pub(crate) fn add_bf16_on(&self, stream: &crate::driver::Stream, y: &mut DeviceBuffer<f32>, a: Option<&DeviceBuffer<f32>>, x: &DeviceBuffer<Bf16>, offset: usize, widen: bool) -> Result<()> {
        self.check_slice("add_bf16", y, x, offset)?;
        let n = KernelArg::U64(y.len() as u64);
        if widen {
            return self.k.widen_bf16.launch_on(stream, self.elementwise(y.len()), &[at(x.arg(), offset, 2), y.arg(), n]);
        }
        let a = match a {
            Some(a) => {
                same_len("add_bf16", y.len(), a.len())?;
                self.on_device(&[a])?;
                a.arg()
            }
            None => y.arg(),
        };
        self.k.add_bf16.launch_on(stream, self.elementwise(y.len()), &[a, at(x.arg(), offset, 2), y.arg(), n])
    }

    /// `x` (f32) and `y[offset..offset + x.len()]` (bf16) on this device.
    fn check_slice(&self, what: &str, x: &DeviceBuffer<f32>, y: &DeviceBuffer<Bf16>, offset: usize) -> Result<()> {
        if offset.checked_add(x.len()).is_none_or(|e| e > y.len()) {
            return Err(Error::Config(format!("{what}: {} elements at {offset} do not fit in {}", x.len(), y.len())));
        }
        if !(x.is_on(&self.device) && y.is_on(&self.device)) {
            return Err(Error::Config("a buffer belongs to another device".into()));
        }
        Ok(())
    }

    /// `y += alpha · x`.
    ///
    /// # Errors
    /// As [`Ops::add`].
    pub fn axpy(&self, y: &mut DeviceBuffer<f32>, alpha: f32, x: &DeviceBuffer<f32>) -> Result<()> {
        same_len("axpy", y.len(), x.len())?;
        self.on_device(&[x, y])?;
        self.k.axpy.launch(self.elementwise(y.len()), &[y.arg(), x.arg(), alpha.into(), KernelArg::U64(y.len() as u64)])
    }

    /// `y *= alpha`.
    ///
    /// # Errors
    /// `Error::Config` if `y` is on another device; `Error::Driver` if the launch fails.
    pub fn scale(&self, y: &mut DeviceBuffer<f32>, alpha: f32) -> Result<()> {
        self.on_device(&[y])?;
        self.k.scale.launch(self.elementwise(y.len()), &[y.arg(), alpha.into(), KernelArg::U64(y.len() as u64)])
    }

    /// SwiGLU: `h = silu(g) · u`.
    ///
    /// # Errors
    /// As [`Ops::add`].
    pub fn silu_mul(&self, g: &DeviceBuffer<f32>, u: &DeviceBuffer<f32>, h: &mut DeviceBuffer<f32>) -> Result<()> {
        same_len("silu_mul", g.len(), u.len())?;
        same_len("silu_mul", g.len(), h.len())?;
        self.on_device(&[g, u, h])?;
        self.k.silu_mul.launch(self.elementwise(h.len()), &[g.arg(), u.arg(), h.arg(), KernelArg::U64(h.len() as u64)])
    }

    /// Gradients of [`Ops::silu_mul`]: `dg = dh · u · silu′(g)`, `du = dh · silu(g)`.
    ///
    /// # Errors
    /// As [`Ops::add`].
    pub fn silu_mul_backward(&self, g: &DeviceBuffer<f32>, u: &DeviceBuffer<f32>, dh: &DeviceBuffer<f32>, dg: &mut DeviceBuffer<f32>, du: &mut DeviceBuffer<f32>) -> Result<()> {
        for len in [u.len(), dh.len(), dg.len(), du.len()] {
            same_len("silu_mul_backward", g.len(), len)?;
        }
        self.on_device(&[g, u, dh, dg, du])?;
        let n = KernelArg::U64(g.len() as u64);
        self.k.silu_mul_backward.launch(self.elementwise(g.len()), &[g.arg(), u.arg(), dh.arg(), dg.arg(), du.arg(), n])
    }

    /// Inverted dropout `y = mask · x / (1 − p)` with a counter-based mask: element `i` is
    /// dropped when `uniform(seed, i) < p`. Calling it on the output gradient with the same
    /// seed is the backward pass. `p == 0` copies. A [`Bf16`] `y` receives the values rounded
    /// (with `p == 0`: `x` rounded to bf16).
    ///
    /// # Errors
    /// `Error::Config` unless `0 ≤ p < 1`, on a length mismatch or another device;
    /// `Error::Driver` if the launch fails.
    pub fn dropout<E: Activation>(&self, x: &DeviceBuffer<f32>, y: &mut DeviceBuffer<E>, p: f32, seed: u64) -> Result<()> {
        if !(0.0..1.0).contains(&p) {
            return Err(Error::Config(format!("dropout probability must be in [0, 1), got {p}")));
        }
        same_len("dropout", x.len(), y.len())?;
        self.on_device(&[x])?;
        self.on_device(&[&*y])?;
        let args = [x.arg(), y.arg(), KernelArg::U64(x.len() as u64), p.into(), (1.0 / (1.0 - p)).into(), seed.into()];
        let kernel = if E::IS_BF16 { &self.k.dropout_bf16 } else { &self.k.dropout };
        kernel.launch(self.elementwise(x.len()), &args)
    }

    /// [`Ops::dropout`] in place.
    ///
    /// # Errors
    /// `Error::Config` unless `0 ≤ p < 1` or if `x` is on another device; `Error::Driver`
    /// if the launch fails.
    pub fn dropout_in_place(&self, x: &mut DeviceBuffer<f32>, p: f32, seed: u64) -> Result<()> {
        if !(0.0..1.0).contains(&p) {
            return Err(Error::Config(format!("dropout probability must be in [0, 1), got {p}")));
        }
        self.on_device(&[x])?;
        let args = [x.arg(), x.arg(), KernelArg::U64(x.len() as u64), p.into(), (1.0 / (1.0 - p)).into(), seed.into()];
        self.k.dropout.launch(self.elementwise(x.len()), &args)
    }

    // ------------------------------------------------------------------ embedding

    /// Uploads token ids (all `< vocab`) with the index for [`Ops::embedding_backward`].
    ///
    /// # Errors
    /// `Error::Config` if `ids` is empty, an id is `>= vocab`, or the vocabulary does not
    /// fit in `u32`; `Error::Driver` if the upload fails.
    pub fn tokens(&self, ids: &[usize], vocab: usize) -> Result<Tokens> {
        u32_of("vocab", vocab)?;
        u32_of("tokens", ids.len() + 1)?;
        if ids.is_empty() {
            return Err(Error::Config("a device buffer cannot be empty".into()));
        }
        let d = &self.device;
        // the index buffers have room for every id being distinct, so that they can be refilled
        let n = ids.len();
        let mut t = Tokens { ids: d.alloc(n)?, unique: d.alloc(n)?, offsets: d.alloc(n + 1)?, positions: d.alloc(n)?, distinct: 0, vocab, kept: 0, indexed: false };
        self.refill_tokens(&mut t, ids)?;
        Ok(t)
    }

    /// Uploads cross-entropy targets: ids `< vocab`, or `ignore` for rows that
    /// [`Ops::cross_entropy`] skips (as `rust_grad::loss::cross_entropy_ignoring`). Such
    /// tokens are refused by [`Ops::embedding`] and [`Ops::embedding_backward`].
    ///
    /// # Errors
    /// As [`Ops::tokens`] (`ignore` excepted from the vocabulary check).
    pub fn targets(&self, ids: &[usize], vocab: usize, ignore: usize) -> Result<Tokens> {
        u32_of("vocab", vocab)?;
        u32_of("tokens", ids.len() + 1)?;
        if ids.is_empty() {
            return Err(Error::Config("a device buffer cannot be empty".into()));
        }
        let d = &self.device;
        let n = ids.len();
        let mut t = Tokens { ids: d.alloc(n)?, unique: d.alloc(n)?, offsets: d.alloc(n + 1)?, positions: d.alloc(n)?, distinct: 0, vocab, kept: 0, indexed: false };
        self.refill_targets(&mut t, ids, ignore)?;
        Ok(t)
    }

    /// Overwrites `targets` (from [`Ops::targets`] or [`Ops::tokens`]; afterwards they are
    /// targets) with `ids`, `ignore` marking skipped rows, without allocating: freeing device
    /// memory waits for the whole device.
    ///
    /// # Errors
    /// `Error::Config` if the count differs or an id other than `ignore` is outside the
    /// vocabulary; `Error::Driver` if the upload fails.
    pub fn refill_targets(&self, targets: &mut Tokens, ids: &[usize], ignore: usize) -> Result<()> {
        if ids.len() != targets.len() {
            return Err(Error::Config(format!("{} targets for buffers of {}", ids.len(), targets.len())));
        }
        let vocab = targets.vocab;
        if let Some(bad) = ids.iter().find(|&&i| i >= vocab && i != ignore) {
            return Err(Error::Config(format!("token id {bad} is outside the vocabulary of {vocab}")));
        }
        // the embedding index is not built: targets are never embedded
        let ids32: Vec<u32> = ids.iter().map(|&i| if i == ignore { SKIPPED_TARGET } else { i as u32 }).collect();
        targets.ids.copy_from_host(&ids32)?;
        targets.distinct = 0;
        targets.indexed = false;
        targets.kept = ids32.iter().filter(|&&i| i != SKIPPED_TARGET).count();
        Ok(())
    }

    /// Overwrites `tokens` with `ids` (as many as before, same vocabulary) without
    /// allocating: freeing device memory waits for the whole device, which would stop the
    /// host from feeding the other GPUs.
    pub(crate) fn refill_tokens(&self, tokens: &mut Tokens, ids: &[usize]) -> Result<()> {
        let vocab = tokens.vocab;
        if ids.len() != tokens.len() {
            return Err(Error::Config(format!("{} token ids for buffers of {}", ids.len(), tokens.len())));
        }
        if let Some(bad) = ids.iter().find(|&&i| i >= vocab) {
            return Err(Error::Config(format!("token id {bad} is outside the vocabulary of {vocab}")));
        }
        let mut order: Vec<u32> = (0..ids.len() as u32).collect();
        order.sort_by_key(|&p| (ids[p as usize], p)); // stable: positions ascending per id
        let (mut unique, mut offsets) = (Vec::new(), Vec::new());
        for (k, &p) in order.iter().enumerate() {
            let id = ids[p as usize] as u32;
            if unique.last() != Some(&id) {
                unique.push(id);
                offsets.push(k as u32);
            }
        }
        offsets.push(order.len() as u32);
        let ids32: Vec<u32> = ids.iter().map(|&i| i as u32).collect();
        tokens.ids.copy_from_host(&ids32)?;
        tokens.unique.copy_prefix_from_host(&unique)?;
        tokens.offsets.copy_prefix_from_host(&offsets)?;
        tokens.positions.copy_from_host(&order)?;
        tokens.distinct = unique.len();
        tokens.kept = ids.len();
        tokens.indexed = true;
        Ok(())
    }

    /// `out[r] = table[ids[r]]` for a `[vocab, d]` table.
    ///
    /// # Errors
    /// `Error::Config` if `table` is not `[tokens.vocab(), d]`, `out` is not
    /// `[tokens.len(), d]`, a buffer is on another device, or `tokens` are cross-entropy
    /// targets from [`Ops::targets`]; `Error::Driver` if the launch fails.
    pub fn embedding(&self, table: &DeviceBuffer<f32>, tokens: &Tokens, out: &mut DeviceBuffer<f32>, d: usize) -> Result<()> {
        embeddable(tokens)?;
        same_len("embedding table", tokens.vocab * d, table.len())?;
        same_len("embedding output", tokens.len() * d, out.len())?;
        self.on_device(&[table, out])?;
        self.on_device(&[&tokens.ids])?;
        let args = [table.arg(), tokens.ids.arg(), out.arg(), u32_of("tokens", tokens.len())?.into(), u32_of("d", d)?.into()];
        self.k.embedding.launch(self.elementwise(out.len()), &args)
    }

    /// `dtable[id] += Σ dout[r]` over the rows `r` with that id, in ascending order (as
    /// `rust-grad`'s `index_select`).
    ///
    /// # Errors
    /// As [`Ops::embedding`].
    pub fn embedding_backward(&self, dout: &DeviceBuffer<f32>, tokens: &Tokens, dtable: &mut DeviceBuffer<f32>, d: usize) -> Result<()> {
        embeddable(tokens)?;
        same_len("embedding table gradient", tokens.vocab * d, dtable.len())?;
        same_len("embedding output gradient", tokens.len() * d, dout.len())?;
        self.on_device(&[dout, dtable])?;
        self.on_device(&[&tokens.ids])?;
        let config = LaunchConfig { grid: [tokens.distinct as u32, 1, 1], block: [d.next_power_of_two().clamp(32, 256) as u32, 1, 1], shared_bytes: 0 };
        let args = [dout.arg(), tokens.unique.arg(), tokens.offsets.arg(), tokens.positions.arg(), dtable.arg(), u32_of("d", d)?.into()];
        self.k.embedding_backward.launch(config, &args)
    }

    // ------------------------------------------------------------------ RMSNorm

    /// RMSNorm over rows of `w.len()`: `y = x · rstd · w`; `rstd` (one per row) is kept for
    /// the backward pass. A [`Bf16`] `y` receives the f32 values rounded.
    ///
    /// # Errors
    /// `Error::Config` if `x` is not whole rows, `y` or `rstd` have the wrong length, or a
    /// buffer is on another device; `Error::Driver` if the launch fails.
    pub fn rms_norm<E: Activation>(&self, x: &DeviceBuffer<f32>, w: &DeviceBuffer<f32>, y: &mut DeviceBuffer<E>, rstd: &mut DeviceBuffer<f32>, eps: f32) -> Result<()> {
        let d = w.len();
        let rows = rows_of("rms_norm", x.len(), d)?;
        same_len("rms_norm output", x.len(), y.len())?;
        same_len("rms_norm rstd", rows, rstd.len())?;
        self.on_device(&[x, w, rstd])?;
        self.on_device(&[&*y])?;
        let args = [x.arg(), w.arg(), y.arg(), rstd.arg(), u32_of("d", d)?.into(), eps.into()];
        let kernel = if E::IS_BF16 { &self.k.rms_norm_bf16 } else { &self.k.rms_norm };
        kernel.launch(self.per_row(rows, d)?, &args)
    }

    /// Gradients of [`Ops::rms_norm`]: writes `dx` and adds the weight gradient to `dw`.
    ///
    /// # Errors
    /// As [`Ops::rms_norm`].
    pub fn rms_norm_backward(&self, x: &DeviceBuffer<f32>, w: &DeviceBuffer<f32>, rstd: &DeviceBuffer<f32>, dy: &DeviceBuffer<f32>, dx: &mut DeviceBuffer<f32>, dw: &mut DeviceBuffer<f32>) -> Result<()> {
        self.rms_norm_backward_with(x, w, rstd, dy, dx, dw, false)
    }

    /// As [`Ops::rms_norm_backward`], but adds the input gradient to `dx` (`dx += …`, the
    /// same bits as a separate [`Ops::add_assign`]): the residual connection's sum.
    ///
    /// # Errors
    /// As [`Ops::rms_norm`].
    pub fn rms_norm_backward_add(&self, x: &DeviceBuffer<f32>, w: &DeviceBuffer<f32>, rstd: &DeviceBuffer<f32>, dy: &DeviceBuffer<f32>, dx: &mut DeviceBuffer<f32>, dw: &mut DeviceBuffer<f32>) -> Result<()> {
        self.rms_norm_backward_with(x, w, rstd, dy, dx, dw, true)
    }

    #[allow(clippy::too_many_arguments)]
    fn rms_norm_backward_with(&self, x: &DeviceBuffer<f32>, w: &DeviceBuffer<f32>, rstd: &DeviceBuffer<f32>, dy: &DeviceBuffer<f32>, dx: &mut DeviceBuffer<f32>, dw: &mut DeviceBuffer<f32>, accumulate: bool) -> Result<()> {
        let rows = self.check_rms_backward(x, w, rstd, dx, dw)?;
        same_len("rms_norm_backward dy", x.len(), dy.len())?;
        self.on_device(&[dy])?;
        let d = w.len();
        if rms_rows_vec(d).is_some() {
            return self.rms_backward_rows(rows, x, w, rstd, dy, dx, dw, accumulate, None, None);
        }
        let d32 = u32_of("d", d)?;
        self.k.rms_norm_backward.launch(self.per_row(rows, d)?, &[x.arg(), w.arg(), rstd.arg(), dy.arg(), dx.arg(), d32.into(), KernelArg::I32(i32::from(accumulate))])?;
        // weight gradient: fixed row chunks, then the chunks in order
        let chunks = rows.min(64);
        let chunk = rows.div_ceil(chunks);
        let chunks = rows.div_ceil(chunk);
        let partial = self.scratch64(chunks * d)?;
        let partial = partial.as_ref().expect("allocated");
        let cols = d.div_ceil(128) as u32;
        let config = LaunchConfig { grid: [cols, chunks as u32, 1], block: [128, 1, 1], shared_bytes: 0 };
        let args = [x.arg(), rstd.arg(), dy.arg(), partial.arg(), u32_of("rows", rows)?.into(), d32.into(), (chunk as u32).into()];
        self.k.rms_norm_weight_partial.launch(config, &args)?;
        let config = LaunchConfig { grid: [cols, 1, 1], block: [128, 1, 1], shared_bytes: 0 };
        self.k.column_sum.launch(config, &[partial.arg(), dw.arg(), (chunks as u32).into(), d32.into()])
    }

    /// Checks the buffers of an RMSNorm backward pass (all but `dy`) and returns the rows.
    fn check_rms_backward(&self, x: &DeviceBuffer<f32>, w: &DeviceBuffer<f32>, rstd: &DeviceBuffer<f32>, dx: &DeviceBuffer<f32>, dw: &DeviceBuffer<f32>) -> Result<usize> {
        let d = w.len();
        let rows = rows_of("rms_norm_backward", x.len(), d)?;
        same_len("rms_norm_backward dx", x.len(), dx.len())?;
        same_len("rms_norm_backward rstd", rows, rstd.len())?;
        same_len("rms_norm_backward dw", d, dw.len())?;
        self.on_device(&[x, w, rstd, dx, dw])?;
        Ok(rows)
    }

    /// The one-pass RMSNorm backward (`rms_backward_rows`, `d` a multiple of 4 up to 1024):
    /// dx and the weight gradient's block sums in one kernel, then `column_sum`. With
    /// `split = Some((slices, splits, alpha, beta))`, dy is the split product of `slices`
    /// (see [`Ops::gemm_bf16_rms_backward`]) and `dy` is its C.
    #[allow(clippy::too_many_arguments)]
    fn rms_backward_rows(&self, rows: usize, x: &DeviceBuffer<f32>, w: &DeviceBuffer<f32>, rstd: &DeviceBuffer<f32>, dy: &DeviceBuffer<f32>, dx: &mut DeviceBuffer<f32>, dw: &mut DeviceBuffer<f32>, accumulate: bool, split: Option<(&DeviceBuffer<f32>, usize, f32, f32)>, dropout: Option<&(Output<'_>, f32, u64)>) -> Result<()> {
        let d = w.len();
        let vec = rms_rows_vec(d).expect("checked by the caller");
        // about 256 blocks of 8 warps; the row split depends on the row count only
        let per_block = rows.div_ceil(256).next_multiple_of(8);
        let blocks = rows.div_ceil(per_block);
        let partial = self.scratch64(blocks * d)?;
        let partial = partial.as_ref().expect("allocated");
        let d32 = u32_of("d", d)?;
        let (p, splits, alpha, beta) = match split {
            Some((p, splits, alpha, beta)) => (p.arg(), splits, alpha, beta),
            None => (KernelArg::Ptr(0), 0, 1.0, 0.0),
        };
        let config = LaunchConfig { grid: [u32_of("blocks", blocks)?, 1, 1], block: [256, 1, 1], shared_bytes: 0 };
        let (z, z_kind, prob, seed) = match dropout {
            Some((z, prob, seed)) => (z.arg(), 1 + i32::from(z.is_bf16()), *prob, *seed),
            None => (KernelArg::Ptr(0), 0, 0.0, 0),
        };
        let args = [x.arg(), w.arg(), rstd.arg(), dy.arg(), dx.arg(), partial.arg(), u32_of("rows", rows)?.into(), d32.into(), (per_block as u32).into(), KernelArg::I32(i32::from(accumulate)), p, KernelArg::I32(splits as i32), alpha.into(), beta.into(), z, KernelArg::I32(z_kind), prob.into(), (1.0 / (1.0 - prob)).into(), seed.into()];
        self.k.rms_backward_rows[vec - 1].launch(config, &args)?;
        let config = LaunchConfig { grid: [d.div_ceil(32) as u32, 1, 1], block: [32, 32, 1], shared_bytes: 0 };
        self.k.column_sum_tree.launch(config, &[partial.arg(), dw.arg(), (blocks as u32).into(), d32.into()])
    }

    /// The RMSNorm backward pass `rms` of the gradient `dy` and the optional dropout of the
    /// new `dx`, as [`Ops::gemm_bf16_rms_backward`] does after its product (one pass where
    /// rows of `d` allow it).
    ///
    /// # Errors
    /// As [`Ops::rms_norm_backward`]; also `Error::Config` if `dy` is not as long as `rms.x`,
    /// or the dropout's probability or output is wrong. Nothing runs when a check fails.
    pub fn rms_backward(&self, dy: &DeviceBuffer<f32>, rms: RmsBackward<'_>) -> Result<()> {
        let g = Gemm::new(rms.x.len() / rms.w.len().max(1), rms.w.len(), 1);
        let rows = self.check_rms_product(&g, dy, &rms)?;
        self.on_device(&[dy])?;
        self.rms_backward_after(rows, dy, rms)
    }

    /// `dy = alpha · op(A) · op(B) + beta · dy` (a bf16 product as [`Ops::gemm_bf16`], one
    /// matrix of `rows × d`), followed by the RMSNorm backward pass `rms` of that gradient
    /// ([`Ops::rms_norm_backward`], or [`Ops::rms_norm_backward_add`] with `rms.add`), and
    /// optionally the dropout of the new `dx` (`rms.dropout`, as [`Ops::dropout`]). When
    /// the product is split over K, the slices are summed inside the backward kernel, so the
    /// product is never written: afterwards `dy` holds it only if the product was not split.
    /// `dx`, `dw` and the dropout output get the bits of the separate product, backward pass
    /// and dropout.
    ///
    /// # Errors
    /// As [`Ops::gemm_bf16`] and [`Ops::rms_norm_backward`]; also `Error::Config` unless the
    /// product is one contiguous `rows × d` matrix (batch 1, `ldc = d`, no offset), or the
    /// dropout's probability or output is wrong. Nothing runs when a check fails.
    pub fn gemm_bf16_rms_backward(&self, g: &Gemm, a: &DeviceBuffer<Bf16>, b: &DeviceBuffer<Bf16>, dy: &mut DeviceBuffer<f32>, rms: RmsBackward<'_>) -> Result<()> {
        let rows = self.check_rms_product(g, dy, &rms)?;
        let g = &Gemm { bf16: true, ..*g };
        self.check_bf16_operands(g, a, b, dy.len())?;
        self.on_device(&[&*dy])?;
        let splits = self.gemm_splits(g);
        if rms_rows_vec(g.n).is_none() || splits == 1 {
            self.gemm_bf16(g, a, b, dy.into(), Epilogue::Plain)?;
            return self.rms_backward_after(rows, dy, rms);
        }
        let k = self.k.gemm_bf16.as_ref().expect("checked by check_bf16_operands");
        let scratch = self.gemm_bf16_slices(g, a, b, &k.cp[usize::from(g.trans_a) * 2 + usize::from(g.trans_b)], splits)?;
        let p = scratch.as_ref().expect("allocated");
        let RmsBackward { x, w, rstd, dx, dw, add, dropout } = rms;
        self.rms_backward_rows(rows, x, w, rstd, dy, dx, dw, add, Some((p, splits, g.alpha, g.beta)), dropout.as_ref())
    }

    /// Checks the norm of a fused RMSNorm backward product against `g` and `dy`; returns the
    /// rows.
    fn check_rms_product(&self, g: &Gemm, dy: &DeviceBuffer<f32>, rms: &RmsBackward<'_>) -> Result<usize> {
        let RmsBackward { x, w, rstd, dx, dw, dropout, .. } = rms;
        let rows = self.check_rms_backward(x, w, rstd, dx, dw)?;
        if let Some((z, prob, _)) = dropout {
            if !(0.0..1.0).contains(prob) {
                return Err(Error::Config(format!("dropout probability must be in [0, 1), got {prob}")));
            }
            same_len("RMSNorm backward dropout output", x.len(), z.len())?;
            if !z.is_on(&self.device) {
                return Err(Error::Config("a buffer belongs to another device".into()));
            }
        }
        if g.batch != 1 || g.m != rows || g.n != w.len() || g.ldc != g.n || g.offset_c != 0 {
            return Err(Error::Config(format!("RMSNorm backward product {g:?}: the product must be one contiguous {rows} × {} matrix", w.len())));
        }
        same_len("RMSNorm backward product dy", x.len(), dy.len())?;
        Ok(rows)
    }

    /// The norm's backward pass and the dropout of `dx` after an unsplit product into `dy`.
    fn rms_backward_after(&self, rows: usize, dy: &DeviceBuffer<f32>, rms: RmsBackward<'_>) -> Result<()> {
        let RmsBackward { x, w, rstd, dx, dw, add, mut dropout } = rms;
        if rms_rows_vec(w.len()).is_none() {
            // the per-row kernels: backward pass and dropout one after another
            self.rms_norm_backward_with(x, w, rstd, dy, dx, dw, add)?;
            return match &mut dropout {
                Some((Output::F32(z), prob, seed)) => self.dropout(dx, *z, *prob, *seed),
                Some((Output::Bf16(z), prob, seed)) => self.dropout(dx, *z, *prob, *seed),
                None => Ok(()),
            };
        }
        self.rms_backward_rows(rows, x, w, rstd, dy, dx, dw, add, None, dropout.as_ref())
    }

    // ------------------------------------------------------------------ RoPE and heads

    /// Uploads RoPE tables: `cos` and `sin` hold `[positions, half]` angles.
    ///
    /// # Errors
    /// `Error::Config` unless both tables are the same whole number (> 0) of rows of
    /// `half > 0`; `Error::Driver` if the upload fails.
    pub fn rope_tables(&self, cos: &[f32], sin: &[f32], half: usize) -> Result<RopeTables> {
        same_len("rope tables", cos.len(), sin.len())?;
        let positions = rows_of("rope tables", cos.len(), half)?;
        let d = &self.device;
        Ok(RopeTables { cos: d.upload(cos)?, sin: d.upload(sin)?, half, positions })
    }

    /// Rotary embedding in place on `x: [b, t, h, hd]` at positions `offset..offset + t`.
    /// `inverse` rotates back (the backward pass).
    ///
    /// # Errors
    /// `Error::Config` if `hd != 2 · tables.half()`, `x` is not `b·t·h·hd` long, the tables
    /// cover fewer than `offset + t` positions, or a buffer is on another device;
    /// `Error::Driver` if the launch fails.
    pub fn rope(&self, x: &mut DeviceBuffer<f32>, tables: &RopeTables, [b, t, h, hd]: [usize; 4], offset: usize, inverse: bool) -> Result<()> {
        if hd != 2 * tables.half {
            return Err(Error::Config(format!("the rope tables are for head dimension {}, got {hd}", 2 * tables.half)));
        }
        same_len("rope input", b * t * h * hd, x.len())?;
        if tables.positions < offset + t {
            return Err(Error::Config(format!("rope tables cover {} positions, need {}", tables.positions, offset + t)));
        }
        let (cos, sin) = (&tables.cos, &tables.sin);
        self.on_device(&[x, cos, sin])?;
        let u = |what, v| u32_of(what, v).map(KernelArg::U32);
        let args = [x.arg(), cos.arg(), sin.arg(), u("rows", b * t)?, u("t", t)?, u("h", h)?, u("hd", hd)?, u("offset", offset)?, KernelArg::I32(inverse.into())];
        self.k.rope.launch(self.elementwise(x.len() / 2), &args)
    }

    /// Reorders `[b, t, h, hd]` into `[b, h, t, hd]` (`to_heads`) or back.
    ///
    /// # Errors
    /// `Error::Config` unless both buffers hold `b·t·h·hd` elements on this device;
    /// `Error::Driver` if the launch fails.
    pub fn permute_heads(&self, x: &DeviceBuffer<f32>, y: &mut DeviceBuffer<f32>, [b, t, h, hd]: [usize; 4], to_heads: bool) -> Result<()> {
        same_len("permute_heads input", b * t * h * hd, x.len())?;
        same_len("permute_heads output", x.len(), y.len())?;
        self.on_device(&[x, y])?;
        let u = |what, v| u32_of(what, v).map(KernelArg::U32);
        let args = [x.arg(), y.arg(), u("b", b)?, u("t", t)?, u("h", h)?, u("hd", hd)?, KernelArg::I32(to_heads.into())];
        self.k.permute_heads.launch(self.elementwise(x.len()), &args)
    }

    // ------------------------------------------------------------------ attention

    /// Whether the fused attention kernels exist (compute capability 8.0 or newer).
    pub fn has_flash_attention(&self) -> bool {
        self.k.flash.is_some()
    }

    fn flash_kernels<E: Activation>(&self, what: &str, dims: [usize; 3], p: f32) -> Result<&[Kernel]> {
        let Some(k) = &self.k.flash else {
            return Err(self.too_old(what, (8, 0)));
        };
        let [b, t, h] = dims;
        if b * t * h == 0 {
            return Err(Error::Config(format!("{what}: empty shape {dims:?}")));
        }
        if !(0.0..1.0).contains(&p) {
            return Err(Error::Config(format!("dropout probability must be in [0, 1), got {p}")));
        }
        Ok(if E::IS_BF16 { &k[4..] } else { &k[..4] })
    }

    fn flash_check<E: Activation>(&self, what: &str, bufs: &[(&DeviceBuffer<E>, usize)], stats: &[&DeviceBuffer<f32>], dims: [usize; 3]) -> Result<()> {
        let [b, t, h] = dims;
        for (x, heads) in bufs {
            same_len(what, b * t * heads * FLASH_HEAD_DIM, x.len())?;
            self.on_device(&[*x])?;
        }
        for x in stats {
            same_len(what, b * h * t, x.len())?;
        }
        self.on_device(stats)
    }

    /// Fused causal attention for heads of [`FLASH_HEAD_DIM`] (= 64) on the bf16 tensor
    /// cores: `o = dropout(softmax(scale · q·kᵀ)) · v` per head. `q`, `k`, `v` and `o` are in
    /// the projections' layout `[b, t, h, 64]` (`dims = [b, t, h]`); `lse` (`[b·h, t]`)
    /// receives each row's log-sum-exp for the backward pass. The dropout mask is
    /// [`Ops::dropout`]'s on the `[b·h, t, t]` probabilities with `seed`, as in the unfused
    /// attention. The tensors are all `f32` (rounded to bf16 as they are staged) or all
    /// [`Bf16`] (copied as they are with `cp.async`, `o` rounded): on the same values both
    /// give the same sums, and the same `lse`.
    ///
    /// # Errors
    /// `Error::Config` below compute capability 8.0, unless `0 ≤ p < 1`, on a length
    /// mismatch or another device; `Error::Driver` if the launch fails.
    #[allow(clippy::too_many_arguments)]
    pub fn flash_attention<E: Activation>(&self, q: &DeviceBuffer<E>, k: &DeviceBuffer<E>, v: &DeviceBuffer<E>, o: &mut DeviceBuffer<E>, lse: &mut DeviceBuffer<f32>, dims: [usize; 3], scale: f32, p: f32, seed: u64) -> Result<()> {
        let kernels = self.flash_kernels::<E>("flash_attention", dims, p)?;
        let h = dims[2];
        self.flash_check("flash_attention", &[(q, h), (k, h), (v, h), (&*o, h)], &[lse], dims)?;
        self.flash_forward_launch(kernels, [q.arg(), k.arg(), v.arg()], h * FLASH_HEAD_DIM, o, lse, dims, scale, p, seed)
    }

    /// [`Ops::flash_attention`] with `q`, `k` and `v` packed in one tensor `qkv` of
    /// `[b, t, 3·h·64]` (each row: the h query heads, the h key heads, the h value heads), as
    /// one product with the three weight matrices side by side writes them. `o` is
    /// `[b, t, h, 64]`.
    ///
    /// # Errors
    /// As [`Ops::flash_attention`].
    #[allow(clippy::too_many_arguments)]
    pub fn flash_attention_packed<E: Activation>(&self, qkv: &DeviceBuffer<E>, o: &mut DeviceBuffer<E>, lse: &mut DeviceBuffer<f32>, dims: [usize; 3], scale: f32, p: f32, seed: u64) -> Result<()> {
        let kernels = self.flash_kernels::<E>("flash_attention_packed", dims, p)?;
        let h = dims[2];
        self.flash_check("flash_attention_packed", &[(qkv, 3 * h), (&*o, h)], &[lse], dims)?;
        let d = h * FLASH_HEAD_DIM;
        let size = size_of::<E>();
        let parts = [qkv.arg(), at(qkv.arg(), d, size), at(qkv.arg(), 2 * d, size)];
        self.flash_forward_launch(kernels, parts, 3 * d, o, lse, dims, scale, p, seed)
    }

    #[allow(clippy::too_many_arguments)]
    fn flash_forward_launch<E: Activation>(&self, kernels: &[Kernel], qkv: [KernelArg; 3], rs: usize, o: &mut DeviceBuffer<E>, lse: &mut DeviceBuffer<f32>, dims: [usize; 3], scale: f32, p: f32, seed: u64) -> Result<()> {
        let [b, t, h] = dims;
        let config = LaunchConfig { grid: [u32_of("query tiles", t.div_ceil(64))?, u32_of("heads", b * h)?, 1], block: [128, 1, 1], shared_bytes: 0 };
        let [q, k, v] = qkv;
        let args = [q, k, v, o.arg(), lse.arg(), u32_of("t", t)?.into(), u32_of("h", h)?.into(), u32_of("row", rs)?.into(), u32_of("row", h * FLASH_HEAD_DIM)?.into(), scale.into(), p.into(), (1.0 / (1.0 - p)).into(), seed.into()];
        kernels[0].launch(config, &args)
    }

    /// Gradients of [`Ops::flash_attention`] (same `dims`, `scale`, `p` and `seed`): `grads`
    /// (`dq`, `dk`, `dv`, layout `[b, t, h, 64]`) are overwritten; `delta` (`[b·h, t]`) is
    /// scratch. With `rope`, `dq` and `dk` are rotated back by the inverse RoPE (positions
    /// from 0) as they are written: the gradients of the projections before the rotation,
    /// with the bits of a separate inverse [`Ops::rope`]. [`Bf16`] tensors as in
    /// [`Ops::flash_attention`]: the gradients are the f32 kernel's, rounded.
    ///
    /// # Errors
    /// As [`Ops::flash_attention`]; also `Error::Config` if the RoPE tables are not for
    /// head size 64 or cover fewer than `t` positions.
    #[allow(clippy::too_many_arguments)]
    pub fn flash_attention_backward<E: Activation>(
        &self,
        q: &DeviceBuffer<E>,
        k: &DeviceBuffer<E>,
        v: &DeviceBuffer<E>,
        o: &DeviceBuffer<E>,
        d_o: &DeviceBuffer<E>,
        lse: &DeviceBuffer<f32>,
        delta: &mut DeviceBuffer<f32>,
        grads: [&mut DeviceBuffer<E>; 3],
        dims: [usize; 3],
        scale: f32,
        p: f32,
        seed: u64,
        rope: Option<&RopeTables>,
    ) -> Result<()> {
        let [dq, dk, dv] = grads;
        let kernels = self.flash_kernels::<E>("flash_attention_backward", dims, p)?;
        let h = dims[2];
        self.flash_check("flash_attention_backward", &[(q, h), (k, h), (v, h), (o, h), (d_o, h), (&*dq, h), (&*dk, h), (&*dv, h)], &[lse, delta], dims)?;
        let inputs = [q.arg(), k.arg(), v.arg()];
        let outputs = [dq.arg(), dk.arg(), dv.arg()];
        self.flash_backward_launch(kernels, inputs, outputs, h * FLASH_HEAD_DIM, o, d_o, lse, delta, dims, scale, p, seed, rope)
    }

    /// Gradients of [`Ops::flash_attention_packed`]: `dqkv` (`[b, t, 3·h·64]`, packed as
    /// `qkv`) is overwritten, as [`Ops::flash_attention_backward`] does.
    ///
    /// # Errors
    /// As [`Ops::flash_attention_backward`].
    #[allow(clippy::too_many_arguments)]
    pub fn flash_attention_backward_packed<E: Activation>(
        &self,
        qkv: &DeviceBuffer<E>,
        o: &DeviceBuffer<E>,
        d_o: &DeviceBuffer<E>,
        lse: &DeviceBuffer<f32>,
        delta: &mut DeviceBuffer<f32>,
        dqkv: &mut DeviceBuffer<E>,
        dims: [usize; 3],
        scale: f32,
        p: f32,
        seed: u64,
        rope: Option<&RopeTables>,
    ) -> Result<()> {
        let kernels = self.flash_kernels::<E>("flash_attention_backward_packed", dims, p)?;
        let h = dims[2];
        self.flash_check("flash_attention_backward_packed", &[(qkv, 3 * h), (o, h), (d_o, h), (&*dqkv, 3 * h)], &[lse, delta], dims)?;
        let d = h * FLASH_HEAD_DIM;
        let size = size_of::<E>();
        let split = |x: KernelArg| [x, at(x, d, size), at(x, 2 * d, size)];
        self.flash_backward_launch(kernels, split(qkv.arg()), split(dqkv.arg()), 3 * d, o, d_o, lse, delta, dims, scale, p, seed, rope)
    }

    #[allow(clippy::too_many_arguments)]
    fn flash_backward_launch<E: Activation>(
        &self,
        kernels: &[Kernel],
        inputs: [KernelArg; 3],
        outputs: [KernelArg; 3],
        rs: usize,
        o: &DeviceBuffer<E>,
        d_o: &DeviceBuffer<E>,
        lse: &DeviceBuffer<f32>,
        delta: &mut DeviceBuffer<f32>,
        dims: [usize; 3],
        scale: f32,
        p: f32,
        seed: u64,
        rope: Option<&RopeTables>,
    ) -> Result<()> {
        let [b, t, h] = dims;
        let (rope_cos, rope_sin) = match rope {
            None => (KernelArg::Ptr(0), KernelArg::Ptr(0)),
            Some(r) => {
                if 2 * r.half != FLASH_HEAD_DIM || r.positions < t {
                    return Err(Error::Config(format!("rope tables for head size {} and {} positions, need {FLASH_HEAD_DIM} and {t}", 2 * r.half, r.positions)));
                }
                self.on_device(&[&r.cos, &r.sin])?;
                (r.cos.arg(), r.sin.arg())
            }
        };
        let (rows, t32, h32) = (b * h * t, u32_of("t", t)?, u32_of("h", h)?);
        let (rs, rso) = (u32_of("row", rs)?, u32_of("row", h * FLASH_HEAD_DIM)?);
        let config = LaunchConfig { grid: [u32_of("rows", rows.div_ceil(8))?, 1, 1], block: [256, 1, 1], shared_bytes: 0 };
        kernels[1].launch(config, &[d_o.arg(), o.arg(), delta.arg(), KernelArg::U64(rows as u64), t32.into(), h32.into(), rso.into()])?;
        let config = LaunchConfig { grid: [u32_of("tiles", t.div_ceil(64))?, u32_of("heads", b * h)?, 1], block: [128, 1, 1], shared_bytes: 0 };
        let tail: [KernelArg; 10] = [t32.into(), h32.into(), rs.into(), rso.into(), scale.into(), p.into(), (1.0 / (1.0 - p)).into(), seed.into(), rope_cos, rope_sin];
        let [q, k, v] = inputs;
        let [dq, dk, dv] = outputs;
        let mut args = vec![q, k, v, d_o.arg(), lse.arg(), delta.arg(), dq];
        args.extend(tail);
        kernels[2].launch(config, &args)?;
        let mut args = vec![q, k, v, d_o.arg(), lse.arg(), delta.arg(), dk, dv];
        args.extend(tail);
        kernels[3].launch(config, &args)
    }

    /// In place on scores `[n, t, t]`: causal softmax of `scale · s` per row (entries after
    /// the diagonal become 0).
    ///
    /// # Errors
    /// `Error::Config` unless the buffer is whole `t × t` matrices on this device;
    /// `Error::Driver` if the launch fails.
    pub fn causal_softmax(&self, s: &mut DeviceBuffer<f32>, t: usize, scale: f32) -> Result<()> {
        let rows = rows_of("causal_softmax", s.len(), t)?;
        rows_of("causal_softmax", rows, t)?;
        self.on_device(&[s])?;
        let config = LaunchConfig { grid: [u32_of("rows", rows)?, 1, 1], block: [128, 1, 1], shared_bytes: 0 };
        self.k.causal_softmax.launch(config, &[s.arg(), u32_of("t", t)?.into(), scale.into()])
    }

    /// Backward of [`Ops::causal_softmax`]: replaces `dp` (gradient of the probabilities
    /// `p`) by the gradient of the raw scores, `scale · p · (dp − Σ p·dp)` per row.
    ///
    /// # Errors
    /// As [`Ops::causal_softmax`], and `Error::Config` if `p` and `dp` differ in length.
    pub fn softmax_backward(&self, p: &DeviceBuffer<f32>, dp: &mut DeviceBuffer<f32>, t: usize, scale: f32) -> Result<()> {
        same_len("softmax_backward", p.len(), dp.len())?;
        let rows = rows_of("softmax_backward", p.len(), t)?;
        self.on_device(&[p, dp])?;
        let config = LaunchConfig { grid: [u32_of("rows", rows)?, 1, 1], block: [128, 1, 1], shared_bytes: 0 };
        self.k.softmax_backward.launch(config, &[p.arg(), dp.arg(), u32_of("t", t)?.into(), scale.into()])
    }

    // ------------------------------------------------------------------ loss

    /// Cross-entropy of `logits: [n, v]` against `targets`: writes each row's loss to
    /// `losses` and replaces the logits by their gradient `(softmax − onehot) · grad_scale`
    /// (`1 / n` for a mean loss). [`Bf16`] logits are read exactly, the arithmetic is f32
    /// and the gradient is rounded to bf16. Rows skipped by [`Ops::targets`] get loss 0 and
    /// a zero gradient (`1 / targets.kept()` gives the mean over the others); the other
    /// rows have the bits they would have without them.
    ///
    /// # Errors
    /// `Error::Config` if the shapes do not match (`v` must be the targets' vocabulary) or
    /// a buffer is on another device; `Error::Driver` if the launch fails.
    pub fn cross_entropy<E: Activation>(&self, logits: &mut DeviceBuffer<E>, targets: &Tokens, losses: &mut DeviceBuffer<f32>, grad_scale: f32) -> Result<()> {
        let v = targets.vocab;
        same_len("cross_entropy logits", targets.len() * v, logits.len())?;
        same_len("cross_entropy losses", targets.len(), losses.len())?;
        self.on_device(&[&*logits])?;
        self.on_device(&[&*losses])?;
        self.on_device(&[&targets.ids])?;
        let config = LaunchConfig { grid: [u32_of("rows", targets.len())?, 1, 1], block: [256, 1, 1], shared_bytes: 0 };
        let kernel = if E::IS_BF16 { &self.k.cross_entropy_bf16 } else { &self.k.cross_entropy };
        kernel.launch(config, &[logits.arg(), targets.ids.arg(), losses.arg(), u32_of("v", v)?.into(), grad_scale.into()])
    }

    // ------------------------------------------------------------------ optimiser

    /// One AdamW update of parameter `p` with gradient `g` and moments `m`, `v`, bit for
    /// bit as `rust_grad::optim::AdamW` in `f32`.
    ///
    /// # Errors
    /// `Error::Config` on a length mismatch, a step below 1, or another device;
    /// `Error::Driver` if the launch fails.
    pub fn adamw(&self, p: &mut DeviceBuffer<f32>, g: &DeviceBuffer<f32>, m: &mut DeviceBuffer<f32>, v: &mut DeviceBuffer<f32>, s: AdamWStep) -> Result<()> {
        for len in [g.len(), m.len(), v.len()] {
            same_len("adamw", p.len(), len)?;
        }
        if s.step < 1 {
            return Err(Error::Config(format!("AdamW steps count from 1, got {}", s.step)));
        }
        self.on_device(&[p, g, m, v])?;
        // the scalars exactly as AdamW::step computes them in f32
        let t = s.step as f64 as f32;
        let (c1, c2) = (1.0 - s.beta1.powf(t), 1.0 - s.beta2.powf(t));
        let decay = 1.0 - s.lr * s.weight_decay;
        let args = [p.arg(), g.arg(), m.arg(), v.arg(), KernelArg::U64(p.len() as u64), s.lr.into(), decay.into(), s.beta1.into(), (1.0 - s.beta1).into(), s.beta2.into(), (1.0 - s.beta2).into(), c1.into(), c2.into(), s.eps.into()];
        self.k.adamw.launch(self.elementwise(p.len()), &args)
    }

    /// `Σ x²` over all `buffers` (in `f64`; the global gradient norm is its square root).
    /// Waits for the device.
    ///
    /// # Errors
    /// `Error::Config` if a buffer is on another device; `Error::Driver` if a launch or the
    /// copy fails.
    pub fn sum_squares(&self, buffers: &[&DeviceBuffer<f32>]) -> Result<f64> {
        if buffers.is_empty() {
            return Ok(0.0);
        }
        self.on_device(buffers)?;
        let partial = self.scratch64(buffers.len() * SUMSQ_BLOCKS)?;
        let partial = partial.as_ref().expect("allocated");
        let config = LaunchConfig { grid: [SUMSQ_BLOCKS as u32, 1, 1], block: [THREADS, 1, 1], shared_bytes: 0 };
        let base = match partial.arg() {
            KernelArg::Ptr(p) => p,
            _ => unreachable!("a buffer argument is a pointer"),
        };
        for (i, b) in buffers.iter().enumerate() {
            let slot = KernelArg::Ptr(base + (i * SUMSQ_BLOCKS * size_of::<f64>()) as u64);
            self.k.sum_squares.launch(config, &[b.arg(), KernelArg::U64(b.len() as u64), slot])?;
        }
        let mut sums = vec![0.0f64; partial.len()];
        partial.copy_to_host(&mut sums)?;
        Ok(sums[..buffers.len() * SUMSQ_BLOCKS].iter().sum())
    }

    // ------------------------------------------------------------------ mixture of experts

    /// Buffers for routing `n` tokens to `top_k` of `experts` experts ([`Ops::moe_route`]).
    ///
    /// # Errors
    /// `Error::Config` for zero sizes or `top_k > experts`; `Error::Driver` if an allocation fails.
    pub fn moe_routing(&self, n: usize, experts: usize, top_k: usize) -> Result<MoeRouting> {
        if n == 0 || experts == 0 || top_k == 0 || top_k > experts {
            return Err(Error::Config(format!("MoE routing: {n} tokens, {top_k} of {experts} experts")));
        }
        let nk = n * top_k;
        if nk > i32::MAX as usize || n * experts > i32::MAX as usize {
            return Err(Error::Config(format!("MoE routing: {n} tokens are too many")));
        }
        let dev = &self.device;
        Ok(MoeRouting {
            n,
            experts,
            top_k,
            chosen: dev.alloc(nk)?,
            weights: dev.alloc(nk)?,
            sorted: dev.alloc(nk)?,
            pos: dev.alloc(nk)?,
            counts_dev: dev.alloc(experts)?,
            // Σ ⌈c_e / TILE⌉ ≤ ⌈Σ c_e / TILE⌉ + experts
            table_dev: dev.alloc(experts + 1 + 3 * (nk.div_ceil(TILE) + experts))?,
            tile_capacity: nk.div_ceil(TILE) + experts,
            routed: false,
        })
    }

    /// Routes the tokens: `probs` (the router logits `[n, experts]`) becomes their softmax in
    /// place; each token's `top_k` largest probabilities (ties: the lower expert) give its
    /// experts and weights `p / Σ p`; the slots are counted per expert and sorted by (expert,
    /// token), and the tables of the grouped products are made, all on the device (nothing
    /// waits for it).
    ///
    /// # Errors
    /// `Error::Config` if `probs` is not `[n, experts]` of `routing` or on another device;
    /// `Error::Driver` if a launch or copy fails.
    pub fn moe_route(&self, probs: &mut DeviceBuffer<f32>, routing: &mut MoeRouting) -> Result<()> {
        self.moe_route_biased(probs, None, routing)
    }

    /// [`Ops::moe_route`] choosing each token's experts by `p_e + bias_e` (`f32`, as
    /// `rust_gpt::transformer::top_k_biased` on an `f32` model); the weights stay `p / Σ p`.
    /// `None` is [`Ops::moe_route`].
    ///
    /// # Errors
    /// As [`Ops::moe_route`]; also `Error::Config` if `bias` does not hold one value per expert
    /// or is on another device.
    pub fn moe_route_biased(&self, probs: &mut DeviceBuffer<f32>, bias: Option<&DeviceBuffer<f32>>, routing: &mut MoeRouting) -> Result<()> {
        let MoeRouting { n, experts, top_k, .. } = *routing;
        same_len("moe_route", n * experts, probs.len())?;
        self.on_device(&[&*probs])?;
        if let Some(b) = bias {
            same_len("moe_route bias", experts, b.len())?;
            self.on_device(&[b])?;
        }
        let bias = bias.map_or(KernelArg::Ptr(0), DeviceBuffer::arg);
        let i = |v: usize| KernelArg::I32(v as i32);
        routing.routed = false;
        let per_token = LaunchConfig { grid: [u32_of("token blocks", n.div_ceil(THREADS as usize))?, 1, 1], block: [THREADS, 1, 1], shared_bytes: 0 };
        self.k.moe.route.launch(per_token, &[probs.arg(), i(n), i(experts), i(top_k), routing.chosen.arg(), routing.weights.arg(), bias])?;
        let per_expert = LaunchConfig { grid: [u32_of("experts", experts)?, 1, 1], block: [THREADS, 1, 1], shared_bytes: 0 };
        self.k.moe.count.launch(per_expert, &[routing.chosen.arg(), i(n * top_k), routing.counts_dev.arg()])?;
        let one = LaunchConfig { grid: [1, 1, 1], block: [1, 1, 1], shared_bytes: 0 };
        self.k.moe.plan.launch(one, &[routing.counts_dev.arg(), i(experts), i(TILE), i(routing.tile_capacity), routing.table_dev.arg()])?;
        self.k.moe.order.launch(per_expert, &[routing.chosen.arg(), i(n * top_k), routing.table_dev.arg(), routing.sorted.arg(), routing.pos.arg()])?;
        routing.routed = true;
        Ok(())
    }

    /// The load-balancing loss's gradient for every router probability of expert `e`:
    /// `aux[e] = coef · counts[e] / (tokens · top_k)` (computed in `f64`, rounded once), on the
    /// device from the counts of the last [`Ops::moe_route`].
    ///
    /// # Errors
    /// `Error::Config` if `routing` has not been routed, `aux` does not hold one value per
    /// expert or is on another device; `Error::Driver` if the launch fails.
    pub fn moe_aux(&self, routing: &MoeRouting, coef: f64, aux: &mut DeviceBuffer<f32>) -> Result<()> {
        self.check_routed("moe_aux", routing)?;
        same_len("moe_aux", routing.experts, aux.len())?;
        self.on_device(&[&*aux])?;
        let config = LaunchConfig { grid: [u32_of("expert blocks", routing.experts.div_ceil(THREADS as usize))?, 1, 1], block: [THREADS, 1, 1], shared_bytes: 0 };
        let slots = (routing.n * routing.top_k) as f64;
        self.k.moe.aux.launch(config, &[routing.counts_dev.arg(), KernelArg::I32(routing.experts as i32), coef.into(), slots.into(), aux.arg()])
    }

    /// `load[e] += counts[e]` (the routing slots of the last [`Ops::moe_route`]): a training
    /// step's load, on the device.
    ///
    /// # Errors
    /// `Error::Config` if `routing` has not been routed or `load` does not hold one count per
    /// expert or is on another device; `Error::Driver` if the launch fails.
    pub fn moe_add_load(&self, routing: &MoeRouting, load: &mut DeviceBuffer<i32>) -> Result<()> {
        self.check_routed("moe_add_load", routing)?;
        same_len("moe_add_load", routing.experts, load.len())?;
        self.on_device(&[&*load])?;
        let config = LaunchConfig { grid: [u32_of("expert blocks", routing.experts.div_ceil(THREADS as usize))?, 1, 1], block: [THREADS, 1, 1], shared_bytes: 0 };
        self.k.moe.add_load.launch(config, &[routing.counts_dev.arg(), KernelArg::I32(routing.experts as i32), load.arg()])
    }

    fn check_routed(&self, what: &str, routing: &MoeRouting) -> Result<()> {
        if !routing.routed {
            return Err(Error::Config(format!("{what}: the routing has not been computed (Ops::moe_route)")));
        }
        if !routing.chosen.is_on(&self.device) {
            return Err(Error::Config("a buffer belongs to another device".into()));
        }
        Ok(())
    }

    /// `xg[p] = x[token of slot p]`: the experts' input rows `[n·top_k, d]`, grouped by expert
    /// (rows `offsets[e]..offsets[e] + counts[e]` for expert `e`, see [`MoeRouting::blocks`]),
    /// in f32 or bf16 (copied as they are).
    ///
    /// # Errors
    /// `Error::Config` if the routing is not computed, `x` is not `[n, d]`, `xg` not
    /// `[n·top_k, d]`, or a buffer is on another device; `Error::Driver` if the launch fails.
    pub fn moe_gather<E: Activation>(&self, x: &DeviceBuffer<E>, d: usize, routing: &MoeRouting, xg: &mut DeviceBuffer<E>) -> Result<()> {
        self.check_routed("moe_gather", routing)?;
        let nk = routing.n * routing.top_k;
        same_len("moe_gather input", routing.n * d, x.len())?;
        same_len("moe_gather output", nk * d, xg.len())?;
        self.on_device(&[x, &*xg])?;
        let args = [x.arg(), routing.sorted.arg(), KernelArg::U64(nk as u64), KernelArg::I32(routing.top_k as i32), KernelArg::I32(d as i32), xg.arg(), KernelArg::I32(i32::from(E::IS_BF16))];
        self.k.moe.gather.launch(self.elementwise(nk * d), &args)
    }

    /// `out[r] = Σ w·yg[slot]` over token `r`'s experts in ascending expert order, from the
    /// experts' outputs `yg` (`[n·top_k, d]`, grouped as [`Ops::moe_gather`]).
    ///
    /// # Errors
    /// As [`Ops::moe_gather`].
    pub fn moe_combine(&self, yg: &DeviceBuffer<f32>, d: usize, routing: &MoeRouting, out: &mut DeviceBuffer<f32>) -> Result<()> {
        self.check_routed("moe_combine", routing)?;
        let n = routing.n;
        same_len("moe_combine input", n * routing.top_k * d, yg.len())?;
        same_len("moe_combine output", n * d, out.len())?;
        self.on_device(&[yg, &*out])?;
        let args = [yg.arg(), routing.chosen.arg(), routing.weights.arg(), routing.pos.arg(), KernelArg::U64(n as u64), KernelArg::I32(routing.top_k as i32), KernelArg::I32(d as i32), out.arg()];
        self.k.moe.combine.launch(self.elementwise(n * d), &args)
    }

    /// The backward pass of [`Ops::moe_combine`] for the output gradient `dout` (`[n, d]`):
    /// `dyg[p] = w·dout[token]` (`[n·top_k, d]`) and the weights' gradients
    /// `dw[slot] = dout[token]·yg[p]` (`[n·top_k]`). `dout` and `dyg` may be bf16 (`dyg`
    /// rounded once from the f32 product).
    ///
    /// # Errors
    /// As [`Ops::moe_gather`], for every buffer's length.
    pub fn moe_combine_backward<A: Activation, B: Activation>(&self, dout: &DeviceBuffer<A>, yg: &DeviceBuffer<f32>, d: usize, routing: &MoeRouting, dyg: &mut DeviceBuffer<B>, dw: &mut DeviceBuffer<f32>) -> Result<()> {
        self.check_routed("moe_combine_backward", routing)?;
        let (n, nk) = (routing.n, routing.n * routing.top_k);
        same_len("moe_combine_backward dout", n * d, dout.len())?;
        for (what, len) in [("yg", yg.len()), ("dyg", dyg.len())] {
            same_len(&format!("moe_combine_backward {what}"), nk * d, len)?;
        }
        same_len("moe_combine_backward dw", nk, dw.len())?;
        if !(dout.is_on(&self.device) && dyg.is_on(&self.device)) {
            return Err(Error::Config("a buffer belongs to another device".into()));
        }
        self.on_device(&[yg, &*dw])?;
        let config = LaunchConfig { grid: [u32_of("slots", nk)?, 1, 1], block: [THREADS, 1, 1], shared_bytes: 0 };
        let flags = i32::from(A::IS_BF16) | (i32::from(B::IS_BF16) << 1);
        let args = [dout.arg(), yg.arg(), routing.weights.arg(), routing.sorted.arg(), KernelArg::I32(routing.top_k as i32), KernelArg::I32(d as i32), dyg.arg(), dw.arg(), KernelArg::I32(flags)];
        self.k.moe.combine_backward.launch(config, &args)
    }

    /// The gradient of the router logits (`[n, experts]`) from the weights' gradients `dw`,
    /// plus `aux[e]` added to the gradient of every probability of expert `e` (the
    /// load-balancing loss), through the softmax kept in `probs` by [`Ops::moe_route`].
    ///
    /// # Errors
    /// As [`Ops::moe_gather`], for every buffer's length.
    pub fn moe_router_backward(&self, probs: &DeviceBuffer<f32>, routing: &MoeRouting, dw: &DeviceBuffer<f32>, aux: &DeviceBuffer<f32>, dlogits: &mut DeviceBuffer<f32>) -> Result<()> {
        self.check_routed("moe_router_backward", routing)?;
        let MoeRouting { n, experts, top_k, .. } = *routing;
        same_len("moe_router_backward probs", n * experts, probs.len())?;
        same_len("moe_router_backward dlogits", n * experts, dlogits.len())?;
        same_len("moe_router_backward dw", n * top_k, dw.len())?;
        same_len("moe_router_backward aux", experts, aux.len())?;
        self.on_device(&[probs, dw, aux, &*dlogits])?;
        let i = |v: usize| KernelArg::I32(v as i32);
        let config = LaunchConfig { grid: [u32_of("token blocks", n.div_ceil(THREADS as usize))?, 1, 1], block: [THREADS, 1, 1], shared_bytes: 0 };
        let args = [probs.arg(), routing.chosen.arg(), routing.weights.arg(), dw.arg(), aux.arg(), i(n), i(experts), i(top_k), dlogits.arg()];
        self.k.moe.router_backward.launch(config, &args)
    }

    /// `dx[r] (+)= Σ dxg[slot]` over token `r`'s experts in ascending expert order (the
    /// backward pass of [`Ops::moe_gather`]); `accumulate` adds to `dx`.
    ///
    /// # Errors
    /// As [`Ops::moe_gather`].
    pub fn moe_scatter(&self, dxg: &DeviceBuffer<f32>, d: usize, routing: &MoeRouting, dx: &mut DeviceBuffer<f32>, accumulate: bool) -> Result<()> {
        self.check_routed("moe_scatter", routing)?;
        let n = routing.n;
        same_len("moe_scatter input", n * routing.top_k * d, dxg.len())?;
        same_len("moe_scatter output", n * d, dx.len())?;
        self.on_device(&[dxg, &*dx])?;
        let args = [dxg.arg(), routing.chosen.arg(), routing.pos.arg(), KernelArg::U64(n as u64), KernelArg::I32(routing.top_k as i32), KernelArg::I32(d as i32), dx.arg(), KernelArg::I32(i32::from(accumulate))];
        self.k.moe.scatter.launch(self.elementwise(n * d), &args)
    }

    /// The router's logits `[n, experts] = x · router` (`x`: `[n, d]`, `router`: `[d, experts]`),
    /// one warp per token: as [`Ops::gemm`], without its 128-column tiles (a router has few
    /// columns). Deterministic; the sums are in another order than [`Ops::gemm`]'s.
    ///
    /// # Errors
    /// `Error::Config` if the lengths are not `[n, d]`, `[d, experts]`, `[n, experts]` or a
    /// buffer is on another device; `Error::Driver` if the launch fails.
    pub fn moe_router_logits(&self, x: &DeviceBuffer<f32>, router: &DeviceBuffer<f32>, d: usize, logits: &mut DeviceBuffer<f32>) -> Result<()> {
        let n = rows_of("moe_router_logits input", x.len(), d)?;
        let experts = rows_of("moe_router_logits router", router.len(), d)?;
        same_len("moe_router_logits output", n * experts, logits.len())?;
        self.on_device(&[x, router, &*logits])?;
        let i = |v: usize| KernelArg::I32(v as i32);
        let warps_per_block = THREADS as usize / 32;
        let config = LaunchConfig { grid: [u32_of("token blocks", n.div_ceil(warps_per_block))?, 1, 1], block: [THREADS, 1, 1], shared_bytes: 0 };
        self.k.moe.router_logits.launch(config, &[x.arg(), router.arg(), i(n), i(d), i(experts), logits.arg()])
    }

    /// The router's weight gradient: `grad += xᵀ · dlogits` (`x`: `[n, d]`, `dlogits`:
    /// `[n, experts]`, `grad`: `[d, experts]`), summed over fixed chunks of 64 rows and then
    /// over the chunks in order (deterministic).
    ///
    /// # Errors
    /// `Error::Config` if the lengths do not match or a buffer is on another device;
    /// `Error::Driver` if a launch fails.
    pub fn moe_router_weight_grad(&self, x: &DeviceBuffer<f32>, dlogits: &DeviceBuffer<f32>, d: usize, grad: &mut DeviceBuffer<f32>) -> Result<()> {
        const ROWS: usize = 64;
        let n = rows_of("moe_router_weight_grad input", x.len(), d)?;
        let experts = rows_of("moe_router_weight_grad gradient", grad.len(), d)?;
        same_len("moe_router_weight_grad dlogits", n * experts, dlogits.len())?;
        self.on_device(&[x, dlogits, &*grad])?;
        let chunks = n.div_ceil(ROWS);
        let scratch = self.scratch(chunks * d * experts)?;
        let partial = scratch.as_ref().expect("allocated");
        let i = |v: usize| KernelArg::I32(v as i32);
        let config = LaunchConfig { grid: [u32_of("column blocks", d.div_ceil(THREADS as usize))?, u32_of("row chunks", chunks)?, 1], block: [THREADS, 1, 1], shared_bytes: 0 };
        self.k.moe.router_weight_partial.launch(config, &[x.arg(), dlogits.arg(), i(n), i(d), i(experts), i(ROWS), partial.arg()])?;
        self.k.moe.router_weight_sum.launch(self.elementwise(d * experts), &[partial.arg(), i(chunks), i(d * experts), grad.arg()])
    }

    /// [`Ops::moe_scatter`] (not accumulating) plus the router's input gradient:
    /// `dx = dlogits · routerᵀ + Σ_j dxg[slot j]` (`dlogits`: `[n, experts]`, `router`:
    /// `[d, experts]`), in one pass.
    ///
    /// # Errors
    /// As [`Ops::moe_scatter`]; also `Error::Config` if `dlogits` or `router` do not match.
    pub fn moe_scatter_router(&self, dxg: &DeviceBuffer<f32>, d: usize, routing: &MoeRouting, dlogits: &DeviceBuffer<f32>, router: &DeviceBuffer<f32>, dx: &mut DeviceBuffer<f32>) -> Result<()> {
        self.check_routed("moe_scatter_router", routing)?;
        let (n, experts) = (routing.n, routing.experts);
        same_len("moe_scatter_router input", n * routing.top_k * d, dxg.len())?;
        same_len("moe_scatter_router dlogits", n * experts, dlogits.len())?;
        same_len("moe_scatter_router router", d * experts, router.len())?;
        same_len("moe_scatter_router output", n * d, dx.len())?;
        self.on_device(&[dxg, dlogits, router, &*dx])?;
        let i = |v: usize| KernelArg::I32(v as i32);
        let args = [dxg.arg(), routing.chosen.arg(), routing.pos.arg(), KernelArg::U64(n as u64), i(routing.top_k), i(d), dlogits.arg(), router.arg(), i(experts), dx.arg()];
        self.k.moe.scatter_router.launch(self.elementwise(n * d), &args)
    }
}

impl std::fmt::Debug for Ops {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Ops").field("device", &self.device.info().name).finish()
    }
}

/// The kernels' index of an FP8 format (0 = e4m3, 1 = e5m2).
fn fp8_index(format: Fp8Format) -> i32 {
    match format {
        Fp8Format::E4M3 => 0,
        Fp8Format::E5M2 => 1,
    }
}
