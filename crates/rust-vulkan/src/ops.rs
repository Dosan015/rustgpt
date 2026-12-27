use std::cell::{Cell, OnceCell, RefCell};

use crate::error::{Error, Result};
use crate::kernel::{Commands, Kernel, KernelArg, Scalar};
use crate::DeviceCopy;
use crate::{Buffer, Device};

const COMMON: &str = include_str!("kernels/common.glsl");
const GEMM: &str = include_str!("kernels/gemm.comp");
const GEMM_ANY: &str = include_str!("kernels/gemm_any.comp");
const OPS: &str = include_str!("kernels/ops.comp");
const Q8: &str = include_str!("kernels/q8.comp");

/// Values per `Q8_0` block (rust-math's `quant::BLOCK`).
pub const Q8_BLOCK: usize = rust_math::quant::BLOCK;
/// Invocations per workgroup of [`Ops::q8_matvec`].
const Q8_GROUP: usize = 64;
/// Rows each group of four invocations of [`Ops::q8_matvec`] computes.
const Q8_ROWS: usize = 4;
/// Most workgroups of one [`Ops::q8_matvec`] (they stride over the rows).
const Q8_MAX_GROUPS: usize = 256;
/// Tokens one pass of [`Ops::q8_matmul`] keeps per invocation (it loops over larger counts).
const Q8_TOKENS: usize = 4;
/// Most quant bytes of one part of [`Q8Weights`]. In the tiled order a row group's consecutive
/// blocks lie `groups · 64` bytes apart, so in a large part (a 151 936-row output head: ≈ 2.4 MB)
/// every read lands on another page: on Adreno 512 a 75 968 × 2048 product took 64.6 ms in one
/// part and 48.9 ms in 16 MiB parts (4 MiB: 48.2), the 6144 × 2048 layer matrices (14 MB, one
/// part) are unchanged (examples/vk_q8_gemv, 2026-12-27).
pub const Q8_PART_BYTES: u64 = 16 << 20;
/// [`Q8_TOKENS`] of the integer dot product kernel.
const Q8_INT_TOKENS: usize = 8;
/// Invocations per row of the inference engines' RMSNorm on rows of at least [`RMS_WIDE_FROM`].
const RMS_WIDE: usize = 256;
/// The narrowest row that takes [`RMS_WIDE`] invocations.
const RMS_WIDE_FROM: usize = 512;
/// Blocks of the x tile the integer dot product kernel keeps in shared memory (a multiple of 4).
const Q8_X_CHUNK: usize = 24;
const _: () = assert!(Q8_X_CHUNK.is_multiple_of(4), "each lane takes blocks k ≡ l (mod 4)");

/// Rows and columns of C that one workgroup of the GEMM kernels computes.
pub const GEMM_TILE: usize = 64;

/// Invocations per workgroup of the element-wise and per-row kernels.
const GROUP: usize = 256;
/// Most workgroups along x that a dispatch uses (Vulkan guarantees 65 535); larger jobs loop.
const MAX_GROUPS: usize = 65_535;
/// Elements one workgroup of the sum-of-squares kernel reduces per chunk (16 per invocation).
const SUM_CHUNK: usize = 16 * GROUP;
/// Rows per partial sum of the RMSNorm weight gradient.
const WEIGHT_CHUNK: usize = 32;

/// One product `C = op(A) · op(B)` (or `C += …`) for [`Ops::gemm`]: dimensions, layouts,
/// batch and offsets, as rust-cuda's `Gemm`. All sizes are in elements.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Gemm {
    /// Rows of C.
    pub m: usize,
    /// Columns of C.
    pub n: usize,
    /// The inner dimension.
    pub k: usize,
    /// A is stored transposed (`k × m`).
    pub trans_a: bool,
    /// B is stored transposed (`n × k`).
    pub trans_b: bool,
    /// Number of products.
    pub batch: usize,
    /// Leading dimension (row length in memory) of A as stored.
    pub lda: usize,
    /// Leading dimension of B as stored.
    pub ldb: usize,
    /// Leading dimension of C.
    pub ldc: usize,
    /// Distance between the A matrices of consecutive products.
    pub stride_a: usize,
    /// Distance between the B matrices.
    pub stride_b: usize,
    /// Distance between the C matrices.
    pub stride_c: usize,
    /// Position of the first A matrix in its buffer.
    pub offset_a: usize,
    /// Position of the first B matrix.
    pub offset_b: usize,
    /// Position of the first C matrix.
    pub offset_c: usize,
    /// `C += op(A) · op(B)` instead of `C = …`.
    pub accumulate: bool,
}

impl Gemm {
    /// `C = A · B` for contiguous `m × k` and `k × n` matrices.
    pub fn new(m: usize, n: usize, k: usize) -> Self {
        Self { m, n, k, trans_a: false, trans_b: false, batch: 1, lda: k, ldb: n, ldc: n, stride_a: m.saturating_mul(k), stride_b: k.saturating_mul(n), stride_c: m.saturating_mul(n), offset_a: 0, offset_b: 0, offset_c: 0, accumulate: false }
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
        (self.stride_a, self.stride_b, self.stride_c) = (self.m.saturating_mul(self.k), self.k.saturating_mul(self.n), self.m.saturating_mul(self.n));
        self
    }

    /// Sets the batch strides (0 shares one matrix between all products).
    pub fn strides(mut self, a: usize, b: usize, c: usize) -> Self {
        (self.stride_a, self.stride_b, self.stride_c) = (a, b, c);
        self
    }

    /// Sets the leading dimensions.
    pub fn leading(mut self, lda: usize, ldb: usize, ldc: usize) -> Self {
        (self.lda, self.ldb, self.ldc) = (lda, ldb, ldc);
        self
    }

    /// Sets the offsets of the first A, B and C matrices in their buffers, e.g. to multiply
    /// column blocks of a wider matrix.
    pub fn offsets(mut self, a: usize, b: usize, c: usize) -> Self {
        (self.offset_a, self.offset_b, self.offset_c) = (a, b, c);
        self
    }

    /// `C += op(A) · op(B)` (gradient accumulation).
    pub fn accumulate(mut self) -> Self {
        self.accumulate = true;
        self
    }

    /// Floating-point operations (2·m·n·k per product).
    pub fn flops(&self) -> f64 {
        2.0 * self.m as f64 * self.n as f64 * self.k as f64 * self.batch as f64
    }

    fn check(&self, a: usize, b: usize, c: usize) -> Result<()> {
        let bad = |msg: String| Err(Error::Config(format!("gemm {self:?}: {msg}")));
        if [self.m, self.n, self.k, self.batch].contains(&0) {
            return bad("empty dimension".into());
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

    /// Whether the vectorised kernel applies: whole tiles, everything in vec4s.
    fn tiled(&self) -> bool {
        let four = [self.lda, self.ldb, self.ldc, self.offset_a, self.offset_b, self.offset_c, self.stride_a, self.stride_b, self.stride_c];
        self.m.is_multiple_of(GEMM_TILE) && self.n.is_multiple_of(GEMM_TILE) && self.k.is_multiple_of(16) && four.iter().all(|v| v.is_multiple_of(4))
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
    cos: Buffer<f32>,
    sin: Buffer<f32>,
    half: usize,
}

impl RopeTables {
    /// Half the head dimension.
    pub fn half(&self) -> usize {
        self.half
    }

    /// Positions covered.
    pub fn positions(&self) -> usize {
        self.cos.len() / self.half
    }
}

/// Targets of the cross-entropy on the device, some of them skipped (see [`Ops::targets`]).
pub struct Targets {
    ids: Buffer<u32>,
    vocab: usize,
    kept: usize,
}

/// The id the kernel reads as "skip this row"; never a class (`vocab <= u32::MAX`).
const SKIPPED: u32 = u32::MAX;

impl Targets {
    /// Number of targets, skipped ones included.
    pub fn len(&self) -> usize {
        self.ids.len()
    }

    /// Always `false` (there is at least one target).
    pub fn is_empty(&self) -> bool {
        self.ids.is_empty()
    }

    /// The vocabulary size the targets were checked against.
    pub fn vocab(&self) -> usize {
        self.vocab
    }

    /// Number of targets that are not skipped.
    pub fn kept(&self) -> usize {
        self.kept
    }
}

/// Token ids on the device (all `< vocab`), with the index the embedding's backward pass
/// needs: the distinct ids and, for each, the rows holding it in ascending order.
pub struct Tokens {
    ids: Buffer<u32>,
    unique: Buffer<u32>,
    offsets: Buffer<u32>,
    positions: Buffer<u32>,
    distinct: usize,
    vocab: usize,
}

impl Tokens {
    /// Number of tokens.
    pub fn len(&self) -> usize {
        self.ids.len()
    }

    /// Always `false` (there is at least one token).
    pub fn is_empty(&self) -> bool {
        self.ids.is_empty()
    }

    /// The vocabulary size the ids were checked against.
    pub fn vocab(&self) -> usize {
        self.vocab
    }

    /// Number of distinct ids.
    pub fn distinct(&self) -> usize {
        self.distinct
    }
}

/// A `Q8_0` matrix on the device for [`Ops::q8_matvec`]: `rows × cols` signed byte quants
/// and one scale per block of [`Q8_BLOCK`] values of a row, as rust-math's `Q8Matrix`,
/// reordered for the kernel (see [`Ops::q8_weights`]). A matrix larger than one storage
/// buffer is held as several parts of consecutive rows.
pub struct Q8Weights {
    parts: Vec<Q8Part>,
    rows: usize,
    cols: usize,
}

/// Rows `first .. first + rows` of a [`Q8Weights`], tiled on their own.
struct Q8Part {
    quants: Buffer<u32>,
    scales: Buffer<f32>,
    first: usize,
    rows: usize,
}

impl Q8Weights {
    /// Rows.
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// Columns.
    pub fn cols(&self) -> usize {
        self.cols
    }

    /// Device memory of the quants and scales, in bytes (with the padding of the tiled
    /// order: up to 3 blocks per row and 3 rows per part).
    pub fn bytes(&self) -> usize {
        self.parts.iter().map(|p| 4 * (p.quants.len() + p.scales.len())).sum()
    }

    /// How many buffers (parts of consecutive rows) hold the matrix.
    pub fn parts(&self) -> usize {
        self.parts.len()
    }
}

impl std::fmt::Debug for Q8Weights {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Q8Weights[{} × {} in {} parts]", self.rows, self.cols, self.parts.len())
    }
}

/// A `Q8_0` vector on the device for [`Ops::q8_matvec`]: `cols` quants and `cols / Q8_BLOCK`
/// scales, set with [`Q8Vector::upload`] (zero until then).
pub struct Q8Vector {
    quants: Buffer<u32>,
    scales: Buffer<f32>,
    cols: usize,
}

impl Q8Vector {
    /// Length.
    pub fn cols(&self) -> usize {
        self.cols
    }

    /// The quants (4 per word) and scales buffers.
    pub(crate) fn buffers(&self) -> (&Buffer<u32>, &Buffer<f32>) {
        (&self.quants, &self.scales)
    }

    /// Downloads the vector's quants and scales (e.g. after [`Ops::q8_quantize`]).
    ///
    /// # Errors
    /// [`Error::Vulkan`] if the device was lost.
    pub fn download(&self) -> Result<(Vec<i8>, Vec<f32>)> {
        let quants = self.quants.download()?.iter().flat_map(|w| w.to_le_bytes().map(|b| b as i8)).collect();
        Ok((quants, self.scales.download()?))
    }

    /// Copies a quantised vector (as rust-math's `quantize_q8` gives it) to the device.
    ///
    /// # Errors
    /// [`Error::Config`] if `quants` is not `cols` long, `scales` not `cols / Q8_BLOCK`, or
    /// a scale is negative or not finite; [`Error::Vulkan`] if the device was lost.
    pub fn upload(&mut self, quants: &[i8], scales: &[f32]) -> Result<()> {
        check_q8("q8 vector", quants.len(), scales, 1, self.cols)?;
        self.quants.copy_from_host(&words(quants))?;
        self.scales.copy_from_host(scales)
    }
}

impl std::fmt::Debug for Q8Vector {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Q8Vector[{}]", self.cols)
    }
}

/// Checks `Q8_0` parts as `rust_math::quant::Q8Matrix::from_parts` does.
fn check_q8(what: &str, quants: usize, scales: &[f32], rows: usize, cols: usize) -> Result<()> {
    let bad = |msg: String| Err(Error::Config(format!("{what}: {msg}")));
    if rows == 0 || cols == 0 || !cols.is_multiple_of(Q8_BLOCK) {
        return bad(format!("{rows} × {cols}: rows must be positive and columns a positive multiple of {Q8_BLOCK}"));
    }
    let Some(n) = rows.checked_mul(cols) else { return bad("matrix too large".into()) };
    if quants != n || scales.len() != n / Q8_BLOCK {
        return bad(format!("{quants} quants and {} scales, expected {n} and {}", scales.len(), n / Q8_BLOCK));
    }
    if let Some(s) = scales.iter().find(|s| !(s.is_finite() && **s >= 0.0)) {
        return bad(format!("invalid scale {s}"));
    }
    Ok(())
}

/// Little-endian `u32` words of `i8` quants (4 per word).
fn words(q: &[i8]) -> Vec<u32> {
    q.chunks_exact(4).map(|c| u32::from_le_bytes([c[0] as u8, c[1] as u8, c[2] as u8, c[3] as u8])).collect()
}

/// The kernel's order of row-major `Q8_0` quants (as `u32` words, 8 per block) and scales:
/// rows in groups `g` of [`Q8_ROWS`] (row `g · Q8_ROWS + r`), blocks `k = 4i + l`. Half `h`
/// (16 bytes) of block `k` of that row goes to uvec4 `(((i · Q8_ROWS + r) · 2 + h) · G + g) · 4 + l`,
/// its scale to `((i · Q8_ROWS + r) · G + g) · 4 + l`, with `G = ⌈rows / Q8_ROWS⌉`; the
/// padding is zero. So the four lane invocations of consecutive row groups read
/// consecutive uvec4s.
fn tile_q8(words: &[u32], scales: &[f32], rows: usize, blocks: usize) -> (Vec<u32>, Vec<f32>) {
    let (groups, steps) = (rows.div_ceil(Q8_ROWS), blocks.div_ceil(4));
    let (mut q, mut s) = (vec![0u32; steps * Q8_ROWS * 2 * groups * 4 * 4], vec![0.0f32; steps * Q8_ROWS * groups * 4]);
    for row in 0..rows {
        let (g, r) = (row / Q8_ROWS, row % Q8_ROWS);
        for k in 0..blocks {
            let (i, l) = (k / 4, k % 4);
            for h in 0..2 {
                let dst = ((((i * Q8_ROWS + r) * 2 + h) * groups + g) * 4 + l) * 4;
                let src = ((row * blocks + k) * 2 + h) * 4;
                q[dst..dst + 4].copy_from_slice(&words[src..src + 4]);
            }
            s[((i * Q8_ROWS + r) * groups + g) * 4 + l] = scales[row * blocks + k];
        }
    }
    (q, s)
}

/// The compiled kernels of one device. Every operation is recorded into a [`Commands`]
/// batch and runs on [`Commands::submit`], except [`Ops::sum_squares`], which submits its
/// own batch.
///
/// Exactness on the GPU: `+`, `−`, `×` are correctly rounded and the kernels never fuse
/// them where the CPU does not, so element-wise operations without division (`add`, `axpy`,
/// `scale`, `rope`, `permute_heads`, `embedding`, the AdamW moments) and the products give
/// the CPU's bits. Division, `sqrt` and `log` are the GPU's (a few ulp), and row reductions
/// are `f32` trees where rust-grad sums in `f64`: those results agree to ≈ 1e-6.
pub struct Ops {
    device: Device,
    /// The vectorised product, by `trans_a + 2·trans_b`.
    gemm: [Lazy; 4],
    /// The bounds-checked product, by `trans_a + 2·trans_b`.
    gemm_any: [Lazy; 4],
    axpy: Lazy,
    dropout: Lazy,
    add: Lazy,
    scale: Lazy,
    silu_mul: Lazy,
    silu_mul_backward: Lazy,
    embedding: Lazy,
    embedding_backward: Lazy,
    rms_norm: Lazy,
    /// RMSNorm with [`RMS_WIDE`] invocations per row, for the inference engines' wide rows.
    rms_norm_wide: Lazy,
    rms_norm_backward: Lazy,
    rms_norm_weight_partial: Lazy,
    rms_norm_weight: Lazy,
    /// Scratch space of the RMSNorm weight gradient, grown on demand. A recorded batch keeps
    /// the buffer it uses alive; its dispatches run in order, so one buffer serves them all.
    scratch: RefCell<Option<Buffer<f32>>>,
    rope: Lazy,
    permute_heads: Lazy,
    causal_softmax: Lazy,
    softmax_backward: Lazy,
    cross_entropy: Lazy,
    adamw: Lazy,
    sum_squares: Lazy,
    q8_matvec: Lazy,
    q8_quantize: Lazy,
    /// [`Ops::q8_quantize_floats`].
    q8_quantize_floats: Lazy,
    /// [`Ops::q8_matmul`].
    q8_matmul: Lazy,
    /// [`Ops::q8_matmul`] on packed quants with integer dot products (devices that have them).
    q8_matmul_int: Lazy,
    /// Whether prompt products use integer dot products ([`Ops::set_integer_dot_product`]).
    integer_dot: Cell<bool>,
}

/// A kernel compiled on its first dispatch. Compiling all of [`Ops`]'s kernels took 4.6 s
/// with shaderc on an Intel UHD (2026-12-16), while the decoder needs six of them.
struct Lazy {
    body: &'static str,
    name: String,
    defines: Vec<(&'static str, String)>,
    kernel: OnceCell<Kernel>,
}

impl Lazy {
    fn new(body: &'static str, name: impl Into<String>, defines: &[(&'static str, &str)]) -> Self {
        Self { body, name: name.into(), defines: defines.iter().map(|&(k, v)| (k, v.to_string())).collect(), kernel: OnceCell::new() }
    }

    /// The kernel, compiled for `device` if this is its first use.
    fn get(&self, device: &Device) -> Result<&Kernel> {
        if let Some(k) = self.kernel.get() {
            return Ok(k);
        }
        let defines: Vec<(&str, &str)> = self.defines.iter().map(|(k, v)| (*k, v.as_str())).collect();
        let k = device.compile(&source(self.body), &self.name, &defines)?;
        Ok(self.kernel.get_or_init(|| k))
    }
}

/// `#version`, then common.glsl, then the kernel.
pub(crate) fn source(body: &str) -> String {
    format!("#version 450\n{COMMON}\n{body}")
}

/// A dimension as a push constant.
fn u32_of(what: &str, v: usize) -> Result<u32> {
    u32::try_from(v).map_err(|_| Error::Config(format!("{what}: {v} exceeds u32")))
}

/// Workgroups for `n` items of [`GROUP`] invocations each, capped at [`MAX_GROUPS`].
fn groups(n: usize) -> [u32; 3] {
    [n.div_ceil(GROUP).clamp(1, MAX_GROUPS) as u32, 1, 1]
}

/// Workgroups for `rows` rows (one each), capped at [`MAX_GROUPS`].
fn row_groups(rows: usize) -> [u32; 3] {
    [rows.clamp(1, MAX_GROUPS) as u32, 1, 1]
}

/// Checks that every buffer holds at least `n` elements.
fn at_least(op: &str, bufs: &[(&str, usize)], n: usize) -> Result<()> {
    for (name, len) in bufs {
        if *len < n {
            return Err(Error::Config(format!("{op}: {name} has {len} elements, needs {n}")));
        }
    }
    Ok(())
}

fn same_len(op: &str, bufs: &[(&str, usize)], n: usize) -> Result<()> {
    for (name, len) in bufs {
        if *len != n {
            return Err(Error::Config(format!("{op}: {name} has {len} elements, expected {n}")));
        }
    }
    Ok(())
}

impl Ops {
    /// Prepares the kernels for `device`. Each is compiled with shaderc on its first dispatch
    /// (a compile error is returned by that call); [`Ops::compile_all`] compiles them all now.
    ///
    /// # Errors
    /// [`Error::Unavailable`] without shaderc.
    pub fn new(device: &Device) -> Result<Self> {
        crate::sys::shaderc()?;
        let tiled = |ta: &'static str, tb: &'static str| Lazy::new(GEMM, "gemm.comp", &[("TA", ta), ("TB", tb)]);
        let any = |ta: &'static str, tb: &'static str| Lazy::new(GEMM_ANY, "gemm_any.comp", &[("TA", ta), ("TB", tb)]);
        let op = |name: &'static str| Lazy::new(OPS, format!("ops.comp ({name})"), &[(name, "1")]);
        // per-row kernels with `width` invocations per row (fastest on an Intel UHD, TGL GT2,
        // 2026-12-15: 256 left RMSNorm and the causal softmax 2–3× slower, bound by barriers)
        let row = |name: &'static str, width: &str| Lazy::new(OPS, format!("ops.comp ({name})"), &[(name, "1"), ("ROW_REDUCE", "1"), ("WG", width)]);
        Ok(Self {
            device: device.clone(),
            scratch: RefCell::new(None),
            gemm: [tiled("0", "0"), tiled("1", "0"), tiled("0", "1"), tiled("1", "1")],
            gemm_any: [any("0", "0"), any("1", "0"), any("0", "1"), any("1", "1")],
            axpy: op("AXPY"),
            dropout: op("DROPOUT"),
            add: op("ADD"),
            scale: op("SCALE"),
            silu_mul: op("SILU_MUL"),
            silu_mul_backward: op("SILU_MUL_BACKWARD"),
            embedding: op("EMBEDDING"),
            embedding_backward: op("EMBEDDING_BACKWARD"),
            rms_norm: row("RMS_NORM", "32"),
            rms_norm_wide: Lazy::new(OPS, "ops.comp (RMS_NORM, wide)", &[("RMS_NORM", "1"), ("ROW_REDUCE", "1"), ("WG", &format!("{RMS_WIDE}u"))]),
            rms_norm_backward: row("RMS_NORM_BACKWARD", "64"),
            rms_norm_weight_partial: op("RMS_NORM_WEIGHT_PARTIAL"),
            rms_norm_weight: op("RMS_NORM_WEIGHT"),
            rope: op("ROPE"),
            permute_heads: op("PERMUTE_HEADS"),
            causal_softmax: row("CAUSAL_SOFTMAX", "64"),
            softmax_backward: row("SOFTMAX_BACKWARD", "64"),
            cross_entropy: row("CROSS_ENTROPY", "256"),
            adamw: op("ADAMW"),
            sum_squares: Lazy::new(OPS, "ops.comp (SUM_SQUARES)", &[("SUM_SQUARES", "1"), ("ROW_REDUCE", "1")]),
            q8_matvec: Lazy::new(Q8, "q8.comp", &[("WG", &format!("{Q8_GROUP}u")), ("Q8_ROWS", &format!("{Q8_ROWS}u"))]),
            q8_quantize: Lazy::new(Q8, "q8.comp (Q8_QUANTIZE)", &[("WG", &format!("{Q8_GROUP}u")), ("Q8_QUANTIZE", "1")]),
            q8_quantize_floats: Lazy::new(Q8, "q8.comp (Q8_QUANTIZE, FLOAT_QUANTS)", &[("WG", &format!("{Q8_GROUP}u")), ("Q8_QUANTIZE", "1"), ("FLOAT_QUANTS", "1")]),
            q8_matmul: Lazy::new(Q8, "q8.comp (Q8_MATMUL)", &[("WG", &format!("{Q8_GROUP}u")), ("Q8_ROWS", &format!("{Q8_ROWS}u")), ("Q8_MATMUL", "1"), ("Q8_TOKENS", &format!("{Q8_TOKENS}u"))]),
            q8_matmul_int: Lazy::new(Q8, "q8.comp (Q8_MATMUL, INT_DOT)", &[("WG", &format!("{Q8_GROUP}u")), ("Q8_ROWS", &format!("{Q8_ROWS}u")), ("Q8_MATMUL", "1"), ("Q8_TOKENS", &format!("{Q8_INT_TOKENS}u")), ("INT_DOT", "1"), ("XCHUNK", &format!("{Q8_X_CHUNK}u"))]),
            integer_dot: Cell::new(device.info().integer_dot_accelerated),
        })
    }

    fn kernels(&self) -> Vec<&Lazy> {
        let mut all: Vec<&Lazy> = self.gemm.iter().chain(&self.gemm_any).collect();
        all.extend([
            &self.axpy, &self.dropout, &self.add, &self.scale, &self.silu_mul, &self.silu_mul_backward, &self.embedding, &self.embedding_backward,
            &self.rms_norm, &self.rms_norm_wide, &self.rms_norm_backward, &self.rms_norm_weight_partial, &self.rms_norm_weight, &self.rope, &self.permute_heads,
            &self.causal_softmax, &self.softmax_backward, &self.cross_entropy, &self.adamw, &self.sum_squares, &self.q8_matvec, &self.q8_quantize,
            &self.q8_quantize_floats, &self.q8_matmul,
        ]);
        if self.device.info().integer_dot_product {
            all.push(&self.q8_matmul_int);
        }
        all
    }

    /// Whether prompt products ([`crate::VkGraphEngine::forward_all`]) use integer dot products
    /// (`dotPacked4x8EXT` on packed 8-bit quants). By default they do where the device reports
    /// them accelerated ([`crate::DeviceInfo::integer_dot_accelerated`]). The results are the
    /// same bits either way: block sums are exact integers.
    pub fn integer_dot_product(&self) -> bool {
        self.integer_dot.get()
    }

    /// Turns integer dot products for prompt products on or off. A graph reads the setting when
    /// it is built ([`crate::VkGraph::new`]).
    ///
    /// # Errors
    /// [`Error::Config`] when turning them on for a device without them.
    pub fn set_integer_dot_product(&self, on: bool) -> Result<()> {
        if on && !self.device.info().integer_dot_product {
            return Err(Error::Config(format!("{} has no integer dot products (VK_KHR_shader_integer_dot_product)", self.device.info().name)));
        }
        self.integer_dot.set(on);
        Ok(())
    }

    /// Compiles every kernel that is not compiled yet (otherwise each is compiled on its first
    /// dispatch).
    ///
    /// # Errors
    /// [`Error::Compile`] or [`Error::Vulkan`] from [`Device::compile`].
    pub fn compile_all(&self) -> Result<()> {
        for k in self.kernels() {
            k.get(&self.device)?;
        }
        Ok(())
    }

    /// Compiles the kernels [`crate::GpuDecoder`] dispatches, so that loading a model pays for
    /// them rather than its first token.
    pub(crate) fn compile_decoder(&self) -> Result<()> {
        for k in [&self.axpy, &self.rms_norm, &self.rms_norm_wide, &self.rope, &self.silu_mul, &self.q8_matvec, &self.q8_quantize] {
            k.get(&self.device)?;
        }
        Ok(())
    }

    /// Compiles the kernels the graph executor ([`crate::VkGraph`]) dispatches from here.
    pub(crate) fn compile_graph(&self) -> Result<()> {
        // prompt products: packed quants (`q8_quantize`) and integer dot products, or exact float quants
        let prompt: [&Lazy; 2] = if self.integer_dot.get() { [&self.q8_quantize, &self.q8_matmul_int] } else { [&self.q8_quantize_floats, &self.q8_matmul] };
        for k in [&self.add, &self.rms_norm, &self.rms_norm_wide, &self.silu_mul, &self.q8_matvec, &self.q8_quantize].into_iter().chain(prompt) {
            k.get(&self.device)?;
        }
        Ok(())
    }

    /// How many kernels are compiled, and how many there are.
    pub fn compiled(&self) -> (usize, usize) {
        let all = self.kernels();
        (all.iter().filter(|k| k.kernel.get().is_some()).count(), all.len())
    }

    /// The device the kernels belong to.
    pub fn device(&self) -> &Device {
        &self.device
    }

    /// Records the product `g` (see [`Gemm`]).
    ///
    /// Each element is accumulated with fused multiply-adds in increasing `p`, from zero (or
    /// from C's value with [`Gemm::accumulate`]), so C equals the sequential loop
    /// `acc = a[i][p].mul_add(b[p][j], acc)` bit for bit (and rust-math's AVX2/NEON gemm,
    /// which accumulates the same way) on devices whose `fma` rounds once; where it rounds
    /// twice ([`Device::fused_fma`] is false, e.g. Adreno 512) C equals the loop
    /// `acc = a[i][p] * b[p][j] + acc` instead. Products whose shapes are whole 64 × 64 tiles
    /// (`k % 16 == 0`, leading dimensions, offsets and strides multiples of 4) use the
    /// vectorised kernel, others a bounds-checked one with the same results.
    ///
    /// # Errors
    /// [`Error::Config`] if a dimension is 0, a buffer is shorter than the matrices it must
    /// hold, the C matrices of a batch overlap, C is A or B, a size exceeds `u32`, the batch
    /// exceeds the device's workgroup count, or a buffer belongs to another device.
    pub fn gemm(&self, cmd: &mut Commands, g: &Gemm, a: &Buffer<f32>, b: &Buffer<f32>, c: &Buffer<f32>) -> Result<()> {
        g.check(a.len(), b.len(), c.len())?;
        if std::ptr::eq(c, a) || std::ptr::eq(c, b) {
            return Err(Error::Config("gemm: C must not be A or B".into()));
        }
        let tiled = g.tiled();
        let unit = if tiled { 4 } else { 1 };
        let mut push = Vec::with_capacity(13);
        for (what, v) in [("m", g.m), ("n", g.n), ("k", g.k)] {
            push.push(u32_of(what, v)?);
        }
        for (what, v) in [("lda", g.lda), ("ldb", g.ldb), ("ldc", g.ldc), ("offset_a", g.offset_a), ("offset_b", g.offset_b), ("offset_c", g.offset_c), ("stride_a", g.stride_a), ("stride_b", g.stride_b), ("stride_c", g.stride_c)] {
            push.push(u32_of(what, v / unit)?);
        }
        push.push(u32::from(g.accumulate));
        let layout = usize::from(g.trans_a) + 2 * usize::from(g.trans_b);
        let kernel = if tiled { &self.gemm[layout] } else { &self.gemm_any[layout] }.get(&self.device)?;
        let groups = [u32_of("gemm columns", g.n.div_ceil(GEMM_TILE))?, u32_of("gemm rows", g.m.div_ceil(GEMM_TILE))?, u32_of("gemm batch", g.batch)?];
        let mut args = vec![a.arg(), b.arg(), c.arg()];
        args.extend(push.into_iter().map(KernelArg::from));
        cmd.dispatch(kernel, groups, &args)
    }

    /// Records `y = a + b`.
    ///
    /// # Errors
    /// [`Error::Config`] on a length mismatch or a buffer of another device.
    pub fn add(&self, cmd: &mut Commands, a: &Buffer<f32>, b: &Buffer<f32>, y: &Buffer<f32>) -> Result<()> {
        let n = y.len();
        same_len("add", &[("a", a.len()), ("b", b.len())], n)?;
        self.add_n(cmd, a, b, y, n)
    }

    /// [`Ops::add`] on the first `n` elements of each buffer.
    pub(crate) fn add_n(&self, cmd: &mut Commands, a: &Buffer<f32>, b: &Buffer<f32>, y: &Buffer<f32>, n: usize) -> Result<()> {
        at_least("add", &[("a", a.len()), ("b", b.len()), ("y", y.len())], n)?;
        cmd.dispatch(self.add.get(&self.device)?, groups(n), &[a.arg(), b.arg(), y.arg(), u32_of("add", n)?.into()])
    }

    /// Records `y = y + x` (the residual connection).
    ///
    /// # Errors
    /// As [`Ops::add`].
    pub fn add_assign(&self, cmd: &mut Commands, y: &Buffer<f32>, x: &Buffer<f32>) -> Result<()> {
        self.axpy(cmd, y, 1.0, x)
    }

    /// Records `y = y + alpha · x`, rounded twice (`y + (alpha · x)`, never fused).
    ///
    /// # Errors
    /// As [`Ops::add`].
    pub fn axpy(&self, cmd: &mut Commands, y: &Buffer<f32>, alpha: f32, x: &Buffer<f32>) -> Result<()> {
        let n = y.len();
        same_len("axpy", &[("x", x.len())], n)?;
        cmd.dispatch(self.axpy.get(&self.device)?, groups(n), &[y.arg(), x.arg(), u32_of("axpy", n)?.into(), alpha.into()])
    }

    /// Records dropout: `y = x / (1 − p)`, or 0 for the elements the mask of `seed` drops
    /// (element `i` is dropped when the top 24 bits of `splitmix64(seed ^ splitmix64(i))`,
    /// divided by 2²⁴, are below `p`: rust-cuda's mask, so both drop the same elements). The
    /// same seed gives the same mask (the backward pass); `y` may be `x`. `p == 0` copies.
    ///
    /// # Errors
    /// [`Error::Config`] unless `0 ≤ p < 1`, on a length mismatch or a buffer of another device.
    pub fn dropout(&self, cmd: &mut Commands, x: &Buffer<f32>, y: &Buffer<f32>, p: f32, seed: u64) -> Result<()> {
        if !(0.0..1.0).contains(&p) {
            return Err(Error::Config(format!("dropout probability must be in [0, 1), got {p}")));
        }
        let n = x.len();
        same_len("dropout", &[("y", y.len())], n)?;
        let args = [x.arg(), y.arg(), u32_of("dropout", n)?.into(), p.into(), (1.0 / (1.0 - p)).into(), (seed as u32).into(), ((seed >> 32) as u32).into()];
        cmd.dispatch(self.dropout.get(&self.device)?, groups(n), &args)
    }

    /// Records `y = alpha · y`.
    ///
    /// # Errors
    /// [`Error::Config`] if `y` belongs to another device.
    pub fn scale(&self, cmd: &mut Commands, y: &Buffer<f32>, alpha: f32) -> Result<()> {
        cmd.dispatch(self.scale.get(&self.device)?, groups(y.len()), &[y.arg(), u32_of("scale", y.len())?.into(), alpha.into()])
    }

    /// Records SwiGLU: `h = silu(g) · u`, with `silu(g) = g · σ(g)` (rust-grad's `silu`,
    /// then `mul`).
    ///
    /// # Errors
    /// As [`Ops::add`].
    pub fn silu_mul(&self, cmd: &mut Commands, g: &Buffer<f32>, u: &Buffer<f32>, h: &Buffer<f32>) -> Result<()> {
        let n = h.len();
        same_len("silu_mul", &[("g", g.len()), ("u", u.len())], n)?;
        self.silu_mul_n(cmd, g, u, h, n)
    }

    /// [`Ops::silu_mul`] on the first `n` elements of each buffer.
    pub(crate) fn silu_mul_n(&self, cmd: &mut Commands, g: &Buffer<f32>, u: &Buffer<f32>, h: &Buffer<f32>, n: usize) -> Result<()> {
        at_least("silu_mul", &[("g", g.len()), ("u", u.len()), ("h", h.len())], n)?;
        cmd.dispatch(self.silu_mul.get(&self.device)?, groups(n), &[g.arg(), u.arg(), h.arg(), u32_of("silu_mul", n)?.into()])
    }

    /// Records the gradients of [`Ops::silu_mul`]: `dg = dh · u · silu′(g)`,
    /// `du = dh · silu(g)`.
    ///
    /// # Errors
    /// As [`Ops::add`].
    pub fn silu_mul_backward(&self, cmd: &mut Commands, g: &Buffer<f32>, u: &Buffer<f32>, dh: &Buffer<f32>, dg: &Buffer<f32>, du: &Buffer<f32>) -> Result<()> {
        let n = g.len();
        same_len("silu_mul_backward", &[("u", u.len()), ("dh", dh.len()), ("dg", dg.len()), ("du", du.len())], n)?;
        cmd.dispatch(self.silu_mul_backward.get(&self.device)?, groups(n), &[g.arg(), u.arg(), dh.arg(), dg.arg(), du.arg(), u32_of("silu_mul_backward", n)?.into()])
    }

    /// Uploads token ids (all `< vocab`) with the index for [`Ops::embedding_backward`].
    ///
    /// # Errors
    /// [`Error::Config`] if `ids` is empty, an id is `>= vocab`, or the vocabulary does not
    /// fit in `u32`; [`Error::Vulkan`] if the buffers cannot be allocated.
    pub fn tokens(&self, ids: &[usize], vocab: usize) -> Result<Tokens> {
        if ids.is_empty() {
            return Err(Error::Config("tokens: no ids".into()));
        }
        u32_of("tokens: vocabulary", vocab)?;
        u32_of("tokens: count", ids.len() + 1)?;
        let n = ids.len();
        let dev = &self.device;
        let mut tokens = Tokens { ids: dev.alloc(n)?, unique: dev.alloc(n)?, offsets: dev.alloc(n + 1)?, positions: dev.alloc(n)?, distinct: 0, vocab };
        self.refill_tokens(&mut tokens, ids)?;
        Ok(tokens)
    }

    /// Replaces the ids of `tokens` by `ids` (as many, of the same vocabulary) without
    /// allocating. Batches recorded but not yet submitted read the new ids.
    ///
    /// # Errors
    /// [`Error::Config`] if the count differs or an id is `>= tokens.vocab()`.
    pub fn refill_tokens(&self, tokens: &mut Tokens, ids: &[usize]) -> Result<()> {
        let vocab = tokens.vocab;
        if ids.len() != tokens.len() {
            return Err(Error::Config(format!("refill_tokens: {} ids for {} tokens", ids.len(), tokens.len())));
        }
        if let Some(&bad) = ids.iter().find(|&&id| id >= vocab) {
            return Err(Error::Config(format!("tokens: id {bad} is outside the vocabulary of {vocab}")));
        }
        // rows sorted by id, stable: ascending rows within an id
        let mut order: Vec<u32> = (0..ids.len() as u32).collect();
        order.sort_by_key(|&r| ids[r as usize]);
        let (mut unique, mut offsets) = (Vec::with_capacity(ids.len()), Vec::with_capacity(ids.len() + 1));
        for (q, &r) in order.iter().enumerate() {
            let id = ids[r as usize] as u32;
            if unique.last() != Some(&id) {
                unique.push(id);
                offsets.push(q as u32);
            }
        }
        offsets.push(ids.len() as u32);
        tokens.distinct = unique.len();
        let as_u32: Vec<u32> = ids.iter().map(|&id| id as u32).collect();
        // the buffers hold `len` (offsets `len + 1`) entries; the tails are not read
        unique.resize(ids.len(), 0);
        offsets.resize(ids.len() + 1, 0);
        tokens.ids.copy_from_host(&as_u32)?;
        tokens.unique.copy_from_host(&unique)?;
        tokens.offsets.copy_from_host(&offsets)?;
        tokens.positions.copy_from_host(&order)
    }

    /// Uploads cross-entropy targets: ids `< vocab`, or `ignore` for rows to skip (as
    /// `rust_grad::loss::cross_entropy_ignoring`).
    ///
    /// # Errors
    /// [`Error::Config`] if `ids` is empty, another id is `>= vocab`, or the vocabulary does
    /// not fit in `u32`; [`Error::Vulkan`] if the buffer cannot be allocated.
    pub fn targets(&self, ids: &[usize], vocab: usize, ignore: usize) -> Result<Targets> {
        if ids.is_empty() {
            return Err(Error::Config("targets: no ids".into()));
        }
        u32_of("targets: vocabulary", vocab)?;
        let mut targets = Targets { ids: self.device.alloc(ids.len())?, vocab, kept: 0 };
        self.refill_targets(&mut targets, ids, ignore)?;
        Ok(targets)
    }

    /// Replaces the ids of `targets` by `ids` (as many, of the same vocabulary) without
    /// allocating. Batches recorded but not yet submitted read the new ids.
    ///
    /// # Errors
    /// [`Error::Config`] if the count differs or an id other than `ignore` is
    /// `>= targets.vocab()`.
    pub fn refill_targets(&self, targets: &mut Targets, ids: &[usize], ignore: usize) -> Result<()> {
        let vocab = targets.vocab;
        if ids.len() != targets.len() {
            return Err(Error::Config(format!("refill_targets: {} ids for {} targets", ids.len(), targets.len())));
        }
        if let Some(&bad) = ids.iter().find(|&&id| id >= vocab && id != ignore) {
            return Err(Error::Config(format!("targets: id {bad} is outside the vocabulary of {vocab}")));
        }
        let as_u32: Vec<u32> = ids.iter().map(|&id| if id == ignore { SKIPPED } else { id as u32 }).collect();
        targets.ids.copy_from_host(&as_u32)?;
        targets.kept = as_u32.iter().filter(|&&id| id != SKIPPED).count();
        Ok(())
    }

    fn check_embedding(op: &str, table: usize, tokens: &Tokens, rows: usize, d: usize) -> Result<()> {
        if d == 0 || tokens.vocab.checked_mul(d) != Some(table) || tokens.len().checked_mul(d) != Some(rows) {
            return Err(Error::Config(format!("{op}: the table must be [{}, {d}] and the rows [{}, {d}], got {table} and {rows} elements", tokens.vocab, tokens.len())));
        }
        Ok(())
    }

    /// Records `out[r] = table[ids[r]]` for a `[vocab, d]` table.
    ///
    /// # Errors
    /// [`Error::Config`] if `table` is not `[tokens.vocab(), d]`, `out` is not
    /// `[tokens.len(), d]`, or a buffer belongs to another device.
    pub fn embedding(&self, cmd: &mut Commands, table: &Buffer<f32>, tokens: &Tokens, out: &Buffer<f32>, d: usize) -> Result<()> {
        Self::check_embedding("embedding", table.len(), tokens, out.len(), d)?;
        let n = out.len();
        cmd.dispatch(self.embedding.get(&self.device)?, groups(n), &[table.arg(), tokens.ids.arg(), out.arg(), u32_of("embedding", n)?.into(), u32_of("embedding", d)?.into()])
    }

    /// Records `dtable[id] += Σ dout[r]` over the rows `r` with that id, summed from zero in
    /// ascending order (as `rust-grad`'s `index_select`), then added.
    ///
    /// # Errors
    /// As [`Ops::embedding`].
    pub fn embedding_backward(&self, cmd: &mut Commands, dout: &Buffer<f32>, tokens: &Tokens, dtable: &Buffer<f32>, d: usize) -> Result<()> {
        Self::check_embedding("embedding_backward", dtable.len(), tokens, dout.len(), d)?;
        let n = tokens.distinct * d;
        let args = [dout.arg(), tokens.unique.arg(), tokens.offsets.arg(), tokens.positions.arg(), dtable.arg(), u32_of("embedding_backward", n)?.into(), u32_of("embedding_backward", d)?.into()];
        cmd.dispatch(self.embedding_backward.get(&self.device)?, groups(n), &args)
    }

    /// Rows of `d` in `len` elements.
    fn rows(op: &str, len: usize, d: usize) -> Result<usize> {
        if d == 0 || !len.is_multiple_of(d) {
            return Err(Error::Config(format!("{op}: {len} elements are not whole rows of {d}")));
        }
        Ok(len / d)
    }

    /// Records RMSNorm over rows of `w.len()`: `y = x · rstd · w` with
    /// `rstd = 1 / sqrt(mean(x²) + eps)`, kept (one per row) for the backward pass.
    ///
    /// # Errors
    /// [`Error::Config`] if `x` is not whole rows, `y` or `rstd` have the wrong length, or a
    /// buffer belongs to another device.
    pub fn rms_norm(&self, cmd: &mut Commands, x: &Buffer<f32>, w: &Buffer<f32>, y: &Buffer<f32>, rstd: &Buffer<f32>, eps: f32) -> Result<()> {
        let d = w.len();
        let rows = Self::rows("rms_norm", x.len(), d)?;
        same_len("rms_norm", &[("y", y.len())], x.len())?;
        same_len("rms_norm", &[("rstd", rstd.len())], rows)?;
        self.rms_norm_rows(cmd, x, w, y, rstd, rows, eps)
    }

    /// [`Ops::rms_norm_rows`] for the inference engines (`GpuDecoder`, the graph): rows of at
    /// least [`RMS_WIDE_FROM`] values (a model's hidden width) take [`RMS_WIDE`] invocations each
    /// instead of 32 (a single row on 32 invocations left the GPU almost idle: 40–57 µs for 2048
    /// values on an Intel UHD). The sum's order depends only on the row width, so a row gets the
    /// same bits alone and among others; training keeps [`Ops::rms_norm`].
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn rms_norm_inference(&self, cmd: &mut Commands, x: &Buffer<f32>, w: &Buffer<f32>, y: &Buffer<f32>, rstd: &Buffer<f32>, rows: usize, eps: f32) -> Result<()> {
        let d = w.len();
        if d < RMS_WIDE_FROM {
            return self.rms_norm_rows(cmd, x, w, y, rstd, rows, eps);
        }
        let n = rows.checked_mul(d).ok_or_else(|| Error::Config("rms_norm: too many rows".into()))?;
        at_least("rms_norm", &[("x", x.len()), ("y", y.len())], n.max(1))?;
        at_least("rms_norm", &[("rstd", rstd.len())], rows.max(1))?;
        cmd.dispatch(self.rms_norm_wide.get(&self.device)?, row_groups(rows), &[x.arg(), w.arg(), y.arg(), rstd.arg(), u32_of("rms_norm", rows)?.into(), u32_of("rms_norm", d)?.into(), eps.into()])
    }

    /// [`Ops::rms_norm`] on the first `rows` rows of `x`, `y` and `rstd`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn rms_norm_rows(&self, cmd: &mut Commands, x: &Buffer<f32>, w: &Buffer<f32>, y: &Buffer<f32>, rstd: &Buffer<f32>, rows: usize, eps: f32) -> Result<()> {
        let d = w.len();
        let n = rows.checked_mul(d).ok_or_else(|| Error::Config("rms_norm: too many rows".into()))?;
        at_least("rms_norm", &[("x", x.len()), ("y", y.len())], n.max(1))?;
        at_least("rms_norm", &[("rstd", rstd.len())], rows.max(1))?;
        cmd.dispatch(self.rms_norm.get(&self.device)?, row_groups(rows), &[x.arg(), w.arg(), y.arg(), rstd.arg(), u32_of("rms_norm", rows)?.into(), u32_of("rms_norm", d)?.into(), eps.into()])
    }

    /// Records the gradients of [`Ops::rms_norm`]: writes `dx` (or adds to it when `add`,
    /// for the residual connection) and adds the weight gradient to `dw`.
    ///
    /// # Errors
    /// As [`Ops::rms_norm`], and [`Error::Config`] if `dw` is not as long as `w`.
    #[allow(clippy::too_many_arguments)]
    pub fn rms_norm_backward(&self, cmd: &mut Commands, x: &Buffer<f32>, w: &Buffer<f32>, rstd: &Buffer<f32>, dy: &Buffer<f32>, dx: &Buffer<f32>, dw: &Buffer<f32>, add: bool) -> Result<()> {
        let d = w.len();
        let rows = Self::rows("rms_norm_backward", x.len(), d)?;
        same_len("rms_norm_backward", &[("dy", dy.len()), ("dx", dx.len())], x.len())?;
        same_len("rms_norm_backward", &[("rstd", rstd.len())], rows)?;
        same_len("rms_norm_backward", &[("dw", dw.len())], d)?;
        let (r, du) = (u32_of("rms_norm_backward", rows)?, u32_of("rms_norm_backward", d)?);
        cmd.dispatch(self.rms_norm_backward.get(&self.device)?, row_groups(rows), &[x.arg(), w.arg(), rstd.arg(), dy.arg(), dx.arg(), r.into(), du.into(), u32::from(add).into()])?;
        let chunks = rows.div_ceil(WEIGHT_CHUNK);
        let partial = self.scratch(chunks * d)?;
        let n = u32_of("rms_norm_backward", chunks * d)?;
        cmd.dispatch(self.rms_norm_weight_partial.get(&self.device)?, groups(chunks * d), &[x.arg(), rstd.arg(), dy.arg(), partial.arg(), r.into(), du.into(), n.into()])?;
        cmd.dispatch(self.rms_norm_weight.get(&self.device)?, groups(d), &[partial.arg(), dw.arg(), u32_of("rms_norm_backward", chunks)?.into(), du.into()])
    }

    /// A scratch buffer of at least `len` elements.
    fn scratch(&self, len: usize) -> Result<Buffer<f32>> {
        let mut slot = self.scratch.borrow_mut();
        match &*slot {
            Some(b) if b.len() >= len => {}
            _ => *slot = Some(self.device.alloc::<f32>(len.max(1 << 16))?),
        }
        Ok(slot.as_ref().expect("allocated above").share())
    }

    /// Uploads RoPE tables: `cos` and `sin` hold `[positions, half]` angles.
    ///
    /// # Errors
    /// [`Error::Config`] unless both tables are the same whole number (> 0) of rows of
    /// `half > 0`; [`Error::Vulkan`] if the buffers cannot be allocated.
    pub fn rope_tables(&self, cos: &[f32], sin: &[f32], half: usize) -> Result<RopeTables> {
        if half == 0 || cos.is_empty() || cos.len() != sin.len() || !cos.len().is_multiple_of(half) {
            return Err(Error::Config(format!("rope_tables: {} cosines and {} sines are not equal whole rows of {half}", cos.len(), sin.len())));
        }
        Ok(RopeTables { cos: self.device.upload(cos)?, sin: self.device.upload(sin)?, half })
    }

    /// Records the rotary embedding in place on `x: [b, t, h, hd]` at positions
    /// `offset..offset + t`; `inverse` rotates back (the backward pass). Gives the bits of
    /// rust-grad's `rope` in `f32`.
    ///
    /// # Errors
    /// [`Error::Config`] if `hd != 2 · tables.half()`, `x` is not `b·t·h·hd` long, the tables
    /// cover fewer than `offset + t` positions, or a buffer belongs to another device.
    pub fn rope(&self, cmd: &mut Commands, x: &Buffer<f32>, tables: &RopeTables, [b, t, h, hd]: [usize; 4], offset: usize, inverse: bool) -> Result<()> {
        if hd != 2 * tables.half || [b, t, h].contains(&0) || b.checked_mul(t).and_then(|v| v.checked_mul(h)).and_then(|v| v.checked_mul(hd)) != Some(x.len()) {
            return Err(Error::Config(format!("rope: {} elements are not [{b}, {t}, {h}, {hd}] with a head of {}", x.len(), 2 * tables.half)));
        }
        if offset + t > tables.positions() {
            return Err(Error::Config(format!("rope: positions {offset}..{} exceed the tables' {}", offset + t, tables.positions())));
        }
        let n = x.len() / 2;
        let push = [n, t, h, tables.half, offset].map(|v| u32_of("rope", v));
        let mut args = vec![x.arg(), tables.cos.arg(), tables.sin.arg()];
        for v in push {
            args.push(v?.into());
        }
        args.push(u32::from(inverse).into());
        cmd.dispatch(self.rope.get(&self.device)?, groups(n), &args)
    }

    /// Records the reordering of `[b, t, h, hd]` into `[b, h, t, hd]` (`to_heads`) or back.
    ///
    /// # Errors
    /// [`Error::Config`] unless both buffers hold `b·t·h·hd` elements of this device.
    pub fn permute_heads(&self, cmd: &mut Commands, x: &Buffer<f32>, y: &Buffer<f32>, [b, t, h, hd]: [usize; 4], to_heads: bool) -> Result<()> {
        let n = b.checked_mul(t).and_then(|v| v.checked_mul(h)).and_then(|v| v.checked_mul(hd));
        if n != Some(x.len()) || n != Some(y.len()) {
            return Err(Error::Config(format!("permute_heads: {} and {} elements are not [{b}, {t}, {h}, {hd}]", x.len(), y.len())));
        }
        let mut args = vec![x.arg(), y.arg()];
        for v in [x.len(), t, h, hd] {
            args.push(u32_of("permute_heads", v)?.into());
        }
        args.push(u32::from(to_heads).into());
        cmd.dispatch(self.permute_heads.get(&self.device)?, groups(x.len()), &args)
    }

    /// Rows of `t × t` matrices in `len` elements.
    fn score_rows(op: &str, len: usize, t: usize) -> Result<usize> {
        match t.checked_mul(t) {
            Some(tt) if t > 0 && len.is_multiple_of(tt) => Ok(len / t),
            _ => Err(Error::Config(format!("{op}: {len} elements are not whole {t} × {t} matrices"))),
        }
    }

    /// Records, in place on scores `[n, t, t]`, the causal softmax of `scale · s` per row
    /// (entries after the diagonal become 0). The exponential is rust-math's `exp_f32`.
    ///
    /// # Errors
    /// [`Error::Config`] unless the buffer is whole `t × t` matrices of this device.
    pub fn causal_softmax(&self, cmd: &mut Commands, s: &Buffer<f32>, t: usize, scale: f32) -> Result<()> {
        let rows = Self::score_rows("causal_softmax", s.len(), t)?;
        cmd.dispatch(self.causal_softmax.get(&self.device)?, row_groups(rows), &[s.arg(), u32_of("causal_softmax", rows)?.into(), u32_of("causal_softmax", t)?.into(), scale.into()])
    }

    /// Records the backward pass of [`Ops::causal_softmax`]: replaces `dp` (gradient of the
    /// probabilities `p`) by the gradient of the raw scores, `scale · p · (dp − Σ p·dp)`.
    ///
    /// # Errors
    /// As [`Ops::causal_softmax`], and [`Error::Config`] if `p` and `dp` differ in length.
    pub fn softmax_backward(&self, cmd: &mut Commands, p: &Buffer<f32>, dp: &Buffer<f32>, t: usize, scale: f32) -> Result<()> {
        let rows = Self::score_rows("softmax_backward", p.len(), t)?;
        same_len("softmax_backward", &[("dp", dp.len())], p.len())?;
        cmd.dispatch(self.softmax_backward.get(&self.device)?, row_groups(rows), &[p.arg(), dp.arg(), u32_of("softmax_backward", rows)?.into(), u32_of("softmax_backward", t)?.into(), scale.into()])
    }

    /// Records the cross-entropy of `logits: [n, v]` against `targets` (`n` ids of a
    /// vocabulary of `v`): `losses[r] = logsumexp(logits[r]) − logits[r][target]`, and the
    /// logits are replaced by their gradient `(softmax − one_hot) · grad_scale` (pass
    /// `1 / n` for the mean loss).
    ///
    /// # Errors
    /// [`Error::Config`] if the shapes do not match (`v` must be the targets' vocabulary) or
    /// a buffer belongs to another device.
    pub fn cross_entropy(&self, cmd: &mut Commands, logits: &Buffer<f32>, targets: &Tokens, losses: &Buffer<f32>, grad_scale: f32) -> Result<()> {
        self.record_cross_entropy(cmd, logits, &targets.ids, targets.vocab, losses, grad_scale)
    }

    /// [`Ops::cross_entropy`] that skips the ignored rows of `targets`: their loss and their
    /// gradient are 0, the other rows get the same bits as without skipping. Pass
    /// `1 / targets.kept()` as `grad_scale` for the mean over the other rows.
    ///
    /// # Errors
    /// As [`Ops::cross_entropy`].
    pub fn cross_entropy_ignoring(&self, cmd: &mut Commands, logits: &Buffer<f32>, targets: &Targets, losses: &Buffer<f32>, grad_scale: f32) -> Result<()> {
        self.record_cross_entropy(cmd, logits, &targets.ids, targets.vocab, losses, grad_scale)
    }

    fn record_cross_entropy(&self, cmd: &mut Commands, logits: &Buffer<f32>, targets: &Buffer<u32>, v: usize, losses: &Buffer<f32>, grad_scale: f32) -> Result<()> {
        let n = targets.len();
        if n.checked_mul(v) != Some(logits.len()) || losses.len() != n {
            return Err(Error::Config(format!("cross_entropy: logits of {} and losses of {} elements for {n} targets of a vocabulary of {v}", logits.len(), losses.len())));
        }
        cmd.dispatch(self.cross_entropy.get(&self.device)?, row_groups(n), &[logits.arg(), targets.arg(), losses.arg(), u32_of("cross_entropy", n)?.into(), u32_of("cross_entropy", v)?.into(), grad_scale.into()])
    }

    /// Records one AdamW update of parameter `p` with gradient `g` and moments `m`, `v`, as
    /// `rust_grad::optim::AdamW` in `f32`: the moments get the CPU's bits, the parameter
    /// differs by the GPU's division and `sqrt` (a few ulp of the update).
    ///
    /// # Errors
    /// [`Error::Config`] on a length mismatch, a step below 1, or a buffer of another device.
    pub fn adamw(&self, cmd: &mut Commands, p: &Buffer<f32>, g: &Buffer<f32>, m: &Buffer<f32>, v: &Buffer<f32>, s: AdamWStep) -> Result<()> {
        let n = p.len();
        same_len("adamw", &[("g", g.len()), ("m", m.len()), ("v", v.len())], n)?;
        if s.step < 1 {
            return Err(Error::Config(format!("adamw: step {} must be at least 1", s.step)));
        }
        // the host part of rust-grad's AdamHyper, in f32 as there
        let t = s.step as f32;
        let (c1, c2) = (1.0 - s.beta1.powf(t), 1.0 - s.beta2.powf(t));
        let decay = 1.0 - s.lr * s.weight_decay;
        let consts = [s.lr, s.beta1, s.beta2, 1.0 - s.beta1, 1.0 - s.beta2, s.eps, c1, c2, decay];
        let mut args = vec![p.arg(), g.arg(), m.arg(), v.arg(), u32_of("adamw", n)?.into()];
        args.extend(consts.map(KernelArg::from));
        cmd.dispatch(self.adamw.get(&self.device)?, groups(n), &args)
    }

    /// `Σ x²` over all `buffers`: per workgroup in `f32` trees (≈ 1e-7 relative), the
    /// partial sums added in `f64` on the host. Submits a batch of its own and waits, so
    /// record and submit the batches that write the buffers first.
    ///
    /// # Errors
    /// [`Error::Config`] if a buffer belongs to another device; [`Error::Vulkan`] if the
    /// batch fails.
    pub fn sum_squares(&self, buffers: &[&Buffer<f32>]) -> Result<f64> {
        if buffers.is_empty() {
            return Ok(0.0);
        }
        let parts: Vec<usize> = buffers.iter().map(|b| b.len().div_ceil(SUM_CHUNK).min(MAX_GROUPS)).collect();
        let partial = self.device.alloc::<f32>(parts.iter().sum())?;
        let mut cmd = self.device.commands()?;
        let mut base = 0;
        for (b, &groups) in buffers.iter().zip(&parts) {
            cmd.dispatch(self.sum_squares.get(&self.device)?, [groups as u32, 1, 1], &[b.arg(), partial.arg(), u32_of("sum_squares", b.len())?.into(), u32_of("sum_squares", base)?.into()])?;
            base += groups;
        }
        cmd.submit()?;
        Ok(partial.download()?.iter().map(|&v| f64::from(v)).sum())
    }
}

impl Ops {
    /// Copies a row-major `Q8_0` matrix (`rows · cols` quants and `rows · cols / Q8_BLOCK`
    /// scales, as rust-math's `quantize_q8` and `Q8Matrix` hold them) to the device, in the
    /// order [`Ops::q8_matvec`] reads (groups of 4 rows, blocks interleaved by `k mod 4`).
    ///
    /// The matrix is split into parts of consecutive rows of at most [`Q8_PART_BYTES`] (and the
    /// device's largest storage buffer,
    /// [`DeviceInfo::max_buffer_bytes`](crate::DeviceInfo::max_buffer_bytes)); the results have
    /// the same bits (each row is computed on its own).
    ///
    /// # Errors
    /// [`Error::Config`] if `rows` is 0, `cols` is not a positive multiple of [`Q8_BLOCK`], a
    /// length is wrong, a scale is negative or not finite, or one group of 4 rows does not fit
    /// into a buffer; [`Error::Vulkan`] if the device runs out of memory.
    pub fn q8_weights(&self, quants: &[i8], scales: &[f32], rows: usize, cols: usize) -> Result<Q8Weights> {
        self.q8_weights_with_limit(quants, scales, rows, cols, Q8_PART_BYTES)
    }

    /// [`Ops::q8_weights`] with parts of at most `limit` bytes (also capped by the device's
    /// largest buffer and the kernel's 32-bit indices), e.g. to test the split on small matrices.
    ///
    /// # Errors
    /// As [`Ops::q8_weights`].
    pub fn q8_weights_with_limit(&self, quants: &[i8], scales: &[f32], rows: usize, cols: usize, limit: u64) -> Result<Q8Weights> {
        check_q8("q8 weights", quants.len(), scales, rows, cols)?;
        self.upload_q8(&|first, n| words(&quants[first * cols..(first + n) * cols]), scales, rows, cols, limit)
    }

    /// [`Ops::q8_weights`] with the quants as stored bytes (two's complement), e.g. as read
    /// from a file: they are packed part by part, without a copy of the whole matrix.
    pub(crate) fn q8_weights_from_bytes(&self, quants: &[u8], scales: &[f32], rows: usize, cols: usize) -> Result<Q8Weights> {
        check_q8("q8 weights", quants.len(), scales, rows, cols)?;
        let pack = |first: usize, n: usize| quants[first * cols..(first + n) * cols].chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        self.upload_q8(&pack, scales, rows, cols, Q8_PART_BYTES)
    }

    /// Tiles and uploads checked `Q8_0` parts; `words(first, n)` gives rows `first .. first + n`
    /// of the quants as `u32` words.
    fn upload_q8(&self, words: &dyn Fn(usize, usize) -> Vec<u32>, scales: &[f32], rows: usize, cols: usize, limit: u64) -> Result<Q8Weights> {
        let blocks = cols / Q8_BLOCK;
        // bytes of the quants of one group of Q8_ROWS rows in the tiled order (scales are 8× fewer)
        let group_bytes = (blocks.div_ceil(4) as u64) * (Q8_ROWS * 2 * 4 * 16) as u64;
        let limit = limit.min(self.device.info().max_buffer_bytes).min(16 * u64::from(u32::MAX));
        let per_part = usize::try_from(limit / group_bytes).unwrap_or(usize::MAX).saturating_mul(Q8_ROWS);
        if per_part == 0 {
            return Err(Error::Config(format!("q8 weights: 4 rows of {cols} columns do not fit into a buffer of {limit} bytes")));
        }
        u32_of("q8 rows", rows)?;
        let mut parts = Vec::with_capacity(rows.div_ceil(per_part));
        for first in (0..rows).step_by(per_part) {
            let n = per_part.min(rows - first);
            let (q, s) = tile_q8(&words(first, n), &scales[first * blocks..(first + n) * blocks], n, blocks);
            parts.push(Q8Part { quants: self.device.upload(&q)?, scales: self.device.upload(&s)?, first, rows: n });
        }
        Ok(Q8Weights { parts, rows, cols })
    }

    /// A zero `Q8_0` vector of `cols` values on the device, for [`Q8Vector::upload`].
    ///
    /// # Errors
    /// [`Error::Config`] unless `cols` is a positive multiple of [`Q8_BLOCK`];
    /// [`Error::Vulkan`] if the device runs out of memory.
    pub fn q8_vector(&self, cols: usize) -> Result<Q8Vector> {
        if cols == 0 || !cols.is_multiple_of(Q8_BLOCK) {
            return Err(Error::Config(format!("q8 vector: {cols} values are not a positive multiple of {Q8_BLOCK}")));
        }
        Ok(Q8Vector { quants: self.device.alloc(cols / 4)?, scales: self.device.alloc(cols / Q8_BLOCK)?, cols })
    }

    /// Records the quantisation of `x` into `out` as rust-math's `quantize_q8`: per block of
    /// [`Q8_BLOCK`], `scale = max|v| / 127` and `q = round(v / scale)` (half away from zero,
    /// clamped to ±127; a zero block gets scale 0). The two divisions are the device's:
    /// where they are not correctly rounded (Intel, Adreno: a few ulp) a scale can differ
    /// from the CPU's in the last bits and a value within a few ulp of a rounding boundary
    /// can get the neighbouring quant. Values must be finite (not checked).
    ///
    /// # Errors
    /// [`Error::Config`] if `x` is not `out.cols()` long or a buffer belongs to another device.
    pub fn q8_quantize(&self, cmd: &mut Commands, x: &Buffer<f32>, out: &Q8Vector) -> Result<()> {
        if x.len() != out.cols {
            return Err(Error::Config(format!("q8_quantize: {} values into a vector of {}", x.len(), out.cols)));
        }
        self.q8_quantize_prefix(cmd, x, out)
    }

    /// [`Ops::q8_quantize`] of the first `out.cols()` values of `x`.
    pub(crate) fn q8_quantize_prefix(&self, cmd: &mut Commands, x: &Buffer<f32>, out: &Q8Vector) -> Result<()> {
        at_least("q8_quantize", &[("x", x.len())], out.cols)?;
        let blocks = out.cols / Q8_BLOCK;
        let groups = [blocks.div_ceil(Q8_GROUP).min(MAX_GROUPS) as u32, 1, 1];
        cmd.dispatch(self.q8_quantize.get(&self.device)?, groups, &[x.arg(), out.quants.arg(), out.scales.arg(), u32_of("q8 blocks", blocks)?.into()])
    }

    /// Records `out = W · x` for a `Q8_0` matrix and vector: `out[i]` has the bits of
    /// rust-math's `Q8Matrix::matvec_rows` (and so of its NEON, AVX2 and portable kernels) on
    /// every device: each block's sum of `i8` products is exact, its term `sum · (s_w · s_x)`
    /// is added without FMA to lane `k mod 4` in increasing block `k`, and the row is
    /// `(l0 + l1) + (l2 + l3)`.
    ///
    /// # Errors
    /// [`Error::Config`] if `x` is not `w.cols()` long, `out` not `w.rows()`, or a buffer
    /// belongs to another device.
    pub fn q8_matvec(&self, cmd: &mut Commands, w: &Q8Weights, x: &Q8Vector, out: &Buffer<f32>) -> Result<()> {
        if out.len() != w.rows {
            return Err(Error::Config(format!("q8_matvec: {} × {} matrix, vector of {}, output of {}", w.rows, w.cols, x.cols, out.len())));
        }
        self.q8_matvec_prefix(cmd, w, x, out)
    }

    /// [`Ops::q8_matvec`] into the first `w.rows()` elements of `out`.
    pub(crate) fn q8_matvec_prefix(&self, cmd: &mut Commands, w: &Q8Weights, x: &Q8Vector, out: &Buffer<f32>) -> Result<()> {
        if x.cols != w.cols || out.len() < w.rows {
            return Err(Error::Config(format!("q8_matvec: {} × {} matrix, vector of {}, output of {}", w.rows, w.cols, x.cols, out.len())));
        }
        let blocks = u32_of("q8 blocks", w.cols / Q8_BLOCK)?;
        for p in &w.parts {
            let groups = [p.rows.div_ceil(Q8_GROUP / 4 * Q8_ROWS).min(Q8_MAX_GROUPS) as u32, 1, 1];
            let args = [p.quants.arg(), p.scales.arg(), x.quants.arg(), x.scales.arg(), out.arg(), u32_of("q8 rows", p.rows)?.into(), blocks.into(), u32_of("q8 first row", p.first)?.into()];
            cmd.dispatch(self.q8_matvec.get(&self.device)?, groups, &args)?;
        }
        Ok(())
    }

    /// Records [`Ops::q8_quantize`] of the first `n` values of `x` (whole rows of a width that is
    /// a multiple of [`Q8_BLOCK`], so blocks never straddle rows), each quant stored as an exact
    /// `f32` in `quants` and one scale per block in `scales`: the quants and scales of
    /// `q8_quantize`, row by row, for [`Ops::q8_matmul`].
    ///
    /// # Errors
    /// [`Error::Config`] unless `n` is a positive multiple of [`Q8_BLOCK`] that fits the buffers,
    /// or if a buffer belongs to another device.
    pub(crate) fn q8_quantize_floats(&self, cmd: &mut Commands, x: &Buffer<f32>, quants: &Buffer<f32>, scales: &Buffer<f32>, n: usize) -> Result<()> {
        if n == 0 || !n.is_multiple_of(Q8_BLOCK) {
            return Err(Error::Config(format!("q8_quantize_floats: {n} values are not a positive multiple of {Q8_BLOCK}")));
        }
        at_least("q8_quantize_floats", &[("x", x.len()), ("quants", quants.len())], n)?;
        at_least("q8_quantize_floats", &[("scales", scales.len())], n / Q8_BLOCK)?;
        let blocks = n / Q8_BLOCK;
        let groups = [blocks.div_ceil(Q8_GROUP).min(MAX_GROUPS) as u32, 1, 1];
        cmd.dispatch(self.q8_quantize_floats.get(&self.device)?, groups, &[x.arg(), quants.arg(), scales.arg(), u32_of("q8 blocks", blocks)?.into()])
    }

    /// [`Ops::q8_quantize`] of the first `n` values of `x` (whole rows) into raw buffers: packed
    /// quants (8 words per block) and scales, row by row, for [`Ops::q8_matmul`] with integer dot
    /// products.
    pub(crate) fn q8_quantize_packed(&self, cmd: &mut Commands, x: &Buffer<f32>, quants: &Buffer<u32>, scales: &Buffer<f32>, n: usize) -> Result<()> {
        if n == 0 || !n.is_multiple_of(Q8_BLOCK) {
            return Err(Error::Config(format!("q8_quantize: {n} values are not a positive multiple of {Q8_BLOCK}")));
        }
        at_least("q8_quantize", &[("x", x.len())], n)?;
        at_least("q8_quantize", &[("quants", quants.len())], n / 4)?;
        at_least("q8_quantize", &[("scales", scales.len())], n / Q8_BLOCK)?;
        let blocks = n / Q8_BLOCK;
        let groups = [blocks.div_ceil(Q8_GROUP).min(MAX_GROUPS) as u32, 1, 1];
        cmd.dispatch(self.q8_quantize.get(&self.device)?, groups, &[x.arg(), quants.arg(), scales.arg(), u32_of("q8 blocks", blocks)?.into()])
    }

    /// Records `out[t · ld + i] = W row i · x_t` for `tokens` quantised rows `x_t`, either exact
    /// `f32` quants ([`Ops::q8_quantize_floats`]) or packed `u32` quants
    /// ([`Ops::q8_quantize_packed`], summed with integer dot products), `w.cols()` values each.
    /// Each result has the bits
    /// of [`Ops::q8_matvec`] on that row's [`Q8Vector`]: the same exact block sums, the same
    /// four lane chains in increasing block order and the same final sum; the weights are read
    /// once per [`Q8_TOKENS`] tokens instead of once per token.
    ///
    /// # Errors
    /// [`Error::Config`] if `tokens` is 0, `ld < w.rows()`, a buffer is too short, or a buffer
    /// belongs to another device.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn q8_matmul<T: DeviceCopy>(&self, cmd: &mut Commands, w: &Q8Weights, quants: &Buffer<T>, scales: &Buffer<f32>, out: &Buffer<f32>, tokens: usize, ld: usize) -> Result<()> {
        let (kernel, per_word) = match T::SCALAR {
            Scalar::F32 => (&self.q8_matmul, 1),
            Scalar::U32 => (&self.q8_matmul_int, 4),
            s => return Err(Error::Config(format!("q8_matmul: quants of {s:?}"))),
        };
        if tokens == 0 || ld < w.rows {
            return Err(Error::Config(format!("q8_matmul: {tokens} tokens, output rows of {ld} for {} weight rows", w.rows)));
        }
        let blocks = w.cols / Q8_BLOCK;
        at_least("q8_matmul", &[("quants", quants.len())], tokens * w.cols / per_word)?;
        at_least("q8_matmul", &[("scales", scales.len())], tokens * blocks)?;
        at_least("q8_matmul", &[("out", out.len())], (tokens - 1) * ld + w.rows)?;
        let (blocks, t, ldu) = (u32_of("q8 blocks", blocks)?, u32_of("q8 tokens", tokens)?, u32_of("q8 output rows", ld)?);
        for p in &w.parts {
            let groups = [p.rows.div_ceil(Q8_GROUP / 4 * Q8_ROWS).min(Q8_MAX_GROUPS) as u32, 1, 1];
            let args = [p.quants.arg(), p.scales.arg(), quants.arg(), scales.arg(), out.arg(), u32_of("q8 rows", p.rows)?.into(), blocks.into(), u32_of("q8 first row", p.first)?.into(), t.into(), ldu.into()];
            cmd.dispatch(kernel.get(&self.device)?, groups, &args)?;
        }
        Ok(())
    }
}

impl std::fmt::Debug for Ops {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Ops({:?})", self.device)
    }
}
