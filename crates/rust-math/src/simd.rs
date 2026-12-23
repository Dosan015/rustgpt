//! Hand-written SIMD kernels (the crate's only `unsafe` code).
//!
//! | Target | `f32` matmul micro-kernel |
//! |---|---|
//! | `aarch64` (NEON, always present) | 4×16 tiles, plus 1×16 tiles for the leftover rows (one-row products), with fused multiply-add |
//! | `x86_64` with AVX2 and FMA (detected at run time) | the same 4×16 and 1×16 tiles, plus a streaming one-row kernel, with fused multiply-add |
//! | anything else | the portable safe kernel |
//!
//! Quantised dot products ([`quant`](crate::quant)): on `aarch64` the integer block sums
//! of `Q8_0`/`Q4_0` rows use NEON widening multiplies (`smull` + `sadalp`; the CPUs this
//! was written on have no `sdot`), and on `x86_64` with AVX2 they use sign extension and
//! `pmaddwd`. Integer sums are exact, so the results are identical to the portable code.
//! On both, one weight row can also be multiplied with several vectors at once
//! (`rows_dot_quant_multi`, each weight block loaded once for up to four vectors), with the
//! bits of one vector at a time.
//!
//! `f64` always uses the portable kernel.
//!
//! `f32` `exp` ([`vmath::exp_slice`](crate::vmath::exp_slice)): NEON intrinsics on `aarch64`,
//! the auto-vectorised loop built for AVX2 on `x86_64`; both have the bits of the scalar
//! function (no FMA).
//!
//! **Numerics.** FMA rounds `acc + a·b` once instead of twice, so `f32` products are no
//! longer bit-identical to a naive loop (they are slightly *more* accurate). They stay
//! deterministic on a given machine: the same inputs give the same bits for every
//! thread count. Disable SIMD with [`set_enabled`] to get the portable,
//! bit-reproducible-everywhere kernel.

use std::sync::atomic::{AtomicBool, Ordering};

static ENABLED: AtomicBool = AtomicBool::new(true);

/// Turns the SIMD kernels on (default) or off for the whole process.
pub fn set_enabled(enabled: bool) {
    ENABLED.store(enabled, Ordering::Relaxed);
}

/// Returns `true` if SIMD kernels are enabled *and* available on this target.
pub fn enabled() -> bool {
    ENABLED.load(Ordering::Relaxed) && backend() != "portable"
}

/// Name of the SIMD backend this process can use: `"neon"`, `"avx2"` or `"portable"`.
///
/// NEON is chosen at compile time. AVX2 + FMA are detected on the running CPU (the result
/// is cached by `std`), so one `x86_64` binary works on every CPU.
pub fn backend() -> &'static str {
    if cfg!(all(target_arch = "aarch64", target_feature = "neon")) {
        return "neon";
    }
    #[cfg(target_arch = "x86_64")]
    if avx2_available() {
        return "avx2";
    }
    "portable"
}

#[cfg(target_arch = "x86_64")]
fn avx2_available() -> bool {
    std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
}

/// Reinterprets `&[T]` as `&[f32]` when `T` *is* `f32`.
pub(crate) fn as_f32<T: 'static>(s: &[T]) -> Option<&[f32]> {
    if std::any::TypeId::of::<T>() == std::any::TypeId::of::<f32>() {
        // SAFETY: T and f32 are the same type, so layout, length and lifetime are unchanged.
        Some(unsafe { &*(s as *const [T] as *const [f32]) })
    } else {
        None
    }
}

/// Mutable counterpart of [`as_f32`].
pub(crate) fn as_f32_mut<T: 'static>(s: &mut [T]) -> Option<&mut [f32]> {
    if std::any::TypeId::of::<T>() == std::any::TypeId::of::<f32>() {
        // SAFETY: as in `as_f32`; the exclusive borrow is carried over.
        Some(unsafe { &mut *(s as *mut [T] as *mut [f32]) })
    } else {
        None
    }
}

/// `exp` of every element (see [`vmath`](crate::vmath)). The AVX2 build of the loop gives
/// the same bits as the portable one; it only runs 8 lanes at a time.
pub(crate) fn exp_f32_slice(x: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    if enabled() {
        // SAFETY: on x86_64 `enabled()` implies that AVX2 was detected (`avx2_available`).
        return unsafe { exp_avx2(x) };
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    if enabled() {
        return exp_neon(x);
    }
    exp_loop(x);
}

/// [`exp_loop`] with NEON intrinsics, four vectors (16 values) per iteration. LLVM leaves the
/// plain loop scalar on aarch64. Phone (Cortex-A73, 2026-12-17): 8.8 → 4.1 ns per value; one
/// vector at a time is no faster than the scalar loop (latency), eight are slower than four.
/// The A73 issues one 128-bit operation per cycle and a vector takes ≈ 34, so ≈ 2× is the
/// limit for these bits (FMA would save a third of them but change the bits). Every lane runs the operations of
/// [`vmath::exp_f32`](crate::vmath) in the same order, each rounded once (`vmulq` then
/// `vaddq`, never `vfmaq`), the comparisons as bit selects and the exponent arithmetic in
/// wrapping `i32` lanes, so the bits are those of the scalar function. Linux runs aarch64
/// with FPCR.FZ = 0 (subnormals kept) and FPCR.DN = 0 (NaN payloads propagate), as for the
/// scalar instructions.
#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
fn exp_neon(x: &mut [f32]) {
    use std::arch::aarch64::{
        float32x4_t, vaddq_f32, vaddq_s32, vbslq_f32, vcgtq_f32, vcltq_f32, vdupq_n_f32, vdupq_n_s32, vld1q_f32, vmulq_f32,
        vreinterpretq_f32_s32, vreinterpretq_s32_f32, vshlq_n_s32, vshrq_n_s32, vst1q_f32, vsubq_f32, vsubq_s32,
    };
    const MAGIC: f32 = 12_582_912.0;
    const LN2_HI: f32 = 0.693_359_4;
    const LN2_LO: f32 = -2.121_944_4e-4;
    const P: [f32; 6] = [1.987_569_1e-4, 1.398_199_9e-3, 8.333_452e-3, 4.166_579_6e-2, 1.666_666_5e-1, 5e-1];

    /// `N` independent vectors step by step, so their dependency chains overlap.
    #[inline(always)]
    fn lanes<const N: usize>(v: [float32x4_t; N]) -> [float32x4_t; N] {
        // SAFETY: pure register arithmetic on lanes; NEON is always present on this target.
        unsafe {
            let zero = vdupq_n_f32(0.0);
            let under = std::array::from_fn::<_, N, _>(|i| vcltq_f32(v[i], vdupq_n_f32(-104.0)));
            let x: [float32x4_t; N] = std::array::from_fn(|i| vbslq_f32(under[i], zero, vbslq_f32(vcgtq_f32(v[i], vdupq_n_f32(89.0)), vdupq_n_f32(89.0), v[i])));
            let shifted: [float32x4_t; N] = std::array::from_fn(|i| vaddq_f32(vmulq_f32(x[i], vdupq_n_f32(std::f32::consts::LOG2_E)), vdupq_n_f32(MAGIC)));
            let n: [float32x4_t; N] = std::array::from_fn(|i| vsubq_f32(shifted[i], vdupq_n_f32(MAGIC)));
            let r: [float32x4_t; N] = std::array::from_fn(|i| vsubq_f32(vsubq_f32(x[i], vmulq_f32(n[i], vdupq_n_f32(LN2_HI))), vmulq_f32(n[i], vdupq_n_f32(LN2_LO))));
            let mut p = [vdupq_n_f32(P[0]); N];
            for &c in &P[1..] {
                p = std::array::from_fn(|i| vaddq_f32(vmulq_f32(p[i], r[i]), vdupq_n_f32(c)));
            }
            let p: [float32x4_t; N] = std::array::from_fn(|i| vaddq_f32(vaddq_f32(vmulq_f32(p[i], vmulq_f32(r[i], r[i])), r[i]), vdupq_n_f32(1.0)));
            let pow2 = |e| vreinterpretq_f32_s32(vshlq_n_s32::<23>(vaddq_s32(e, vdupq_n_s32(127))));
            std::array::from_fn(|i| {
                let n = vsubq_s32(vreinterpretq_s32_f32(shifted[i]), vdupq_n_s32(MAGIC.to_bits() as i32));
                let half = vshrq_n_s32::<1>(n);
                vbslq_f32(under[i], zero, vmulq_f32(vmulq_f32(p[i], pow2(half)), pow2(vsubq_s32(n, half))))
            })
        }
    }
    const V: usize = 4;
    let mut blocks = x.chunks_exact_mut(4 * V);
    for b in &mut blocks {
        // SAFETY: `b` holds exactly 4·V values: lanes 4i..4i + 4 for i < V are in bounds;
        // unaligned loads and stores are allowed for these intrinsics.
        unsafe {
            let y = lanes::<V>(std::array::from_fn(|i| vld1q_f32(b.as_ptr().add(4 * i))));
            for (i, y) in y.into_iter().enumerate() {
                vst1q_f32(b.as_mut_ptr().add(4 * i), y);
            }
        }
    }
    // the last 0–15 values
    exp_loop(blocks.into_remainder());
}

#[inline(always)]
fn exp_loop(x: &mut [f32]) {
    x.iter_mut().for_each(|v| *v = crate::vmath::exp_f32(*v));
}

/// [`exp_loop`], auto-vectorised for AVX2 (deliberately without FMA: same bits).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn exp_avx2(x: &mut [f32]) {
    exp_loop(x);
}

/// Operands of one 4×16 tile `out[i..i+4, j..j+16] += A[i..i+4, p0..p1] · B[p0..p1, j..j+16]`.
#[cfg_attr(not(any(target_arch = "aarch64", target_arch = "x86_64")), allow(dead_code))]
pub(crate) struct Tile<'a> {
    /// `A` data; element `(r, p)` of the tile is at `a_at + r·a_rs + (p − p0)·a_cs`.
    pub a: &'a [f32],
    pub a_at: usize,
    pub a_rs: usize,
    pub a_cs: usize,
    /// `B` panel; row `p − p0` of the tile starts at `b_at + (p − p0)·ldb` (16 contiguous values).
    pub b: &'a [f32],
    pub b_at: usize,
    pub ldb: usize,
    /// `out`; row `r` of the tile starts at `o_at + r·n` (16 contiguous values).
    pub o_at: usize,
    pub n: usize,
    /// Number of `p` steps (`p1 − p0`).
    pub depth: usize,
}

/// Runs one 4×16 tile with FMA. Panics (in safe code, before any `unsafe`) if any
/// element the tile would touch is out of bounds.
#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
pub(crate) fn tile_4x16(t: &Tile<'_>, out: &mut [f32]) {
    use std::arch::aarch64::{float32x4_t, vdupq_n_f32, vfmaq_f32, vfmaq_laneq_f32, vld1q_f32, vst1q_f32};

    if t.depth == 0 {
        return;
    }
    // Bounds of every access, checked once. All index maths below stays within them.
    let last_a = t.a_at + 3 * t.a_rs + (t.depth - 1) * t.a_cs;
    let last_b = t.b_at + (t.depth - 1) * t.ldb + 15;
    let last_o = t.o_at + 3 * t.n + 15;
    assert!(last_a < t.a.len() && last_b < t.b.len() && last_o < out.len(), "tile out of bounds");
    assert!(t.n >= 16 && t.ldb >= 16, "rows of B and out must hold 16 values");

    // SAFETY: every pointer offset below is ≤ the corresponding `last_*` checked above
    // (a: r ≤ 3, step < depth — the 4-wide loads read steps `step..step+4` only while
    // `step + 4 <= depth`; b: step < depth, lane ≤ 15; out: r ≤ 3, lane ≤ 15), the
    // regions are valid for the borrows' lifetimes, `out` is borrowed exclusively, and
    // unaligned loads/stores are allowed for these intrinsics.
    unsafe {
        let o = out.as_mut_ptr().add(t.o_at);
        let mut acc: [[float32x4_t; 4]; 4] = [[vdupq_n_f32(0.0); 4]; 4];
        for (r, row) in acc.iter_mut().enumerate() {
            for (v, lane) in row.iter_mut().enumerate() {
                *lane = vld1q_f32(o.add(r * t.n + 4 * v));
            }
        }
        let (ap, bp) = (t.a.as_ptr().add(t.a_at), t.b.as_ptr().add(t.b_at));
        let mut step = 0;
        if t.a_cs == 1 {
            // Rows of A are contiguous: load four consecutive `p` values of each row with
            // one vector load and broadcast lane `L` in step `L` (`vfmaq_laneq_f32`).
            // Each FMA is the same as in the scalar-broadcast loop below.
            while step + 4 <= t.depth {
                let a4 = [
                    vld1q_f32(ap.add(step)),
                    vld1q_f32(ap.add(t.a_rs + step)),
                    vld1q_f32(ap.add(2 * t.a_rs + step)),
                    vld1q_f32(ap.add(3 * t.a_rs + step)),
                ];
                macro_rules! lane_step {
                    ($l:literal) => {{
                        let brow = bp.add((step + $l) * t.ldb);
                        let b = [vld1q_f32(brow), vld1q_f32(brow.add(4)), vld1q_f32(brow.add(8)), vld1q_f32(brow.add(12))];
                        for (row, &av) in acc.iter_mut().zip(&a4) {
                            for (lane, &bv) in row.iter_mut().zip(&b) {
                                *lane = vfmaq_laneq_f32::<$l>(*lane, bv, av);
                            }
                        }
                    }};
                }
                lane_step!(0);
                lane_step!(1);
                lane_step!(2);
                lane_step!(3);
                step += 4;
            }
        }
        while step < t.depth {
            let brow = bp.add(step * t.ldb);
            let b = [vld1q_f32(brow), vld1q_f32(brow.add(4)), vld1q_f32(brow.add(8)), vld1q_f32(brow.add(12))];
            for (r, row) in acc.iter_mut().enumerate() {
                let av = vdupq_n_f32(*ap.add(r * t.a_rs + step * t.a_cs));
                for (lane, &bv) in row.iter_mut().zip(&b) {
                    *lane = vfmaq_f32(*lane, bv, av);
                }
            }
            step += 1;
        }
        for (r, row) in acc.iter().enumerate() {
            for (v, &lane) in row.iter().enumerate() {
                vst1q_f32(o.add(r * t.n + 4 * v), lane);
            }
        }
    }
}

/// One-row 1×16 tile (`a_rs` is unused): the matrix–vector case of generation. Keeps
/// the 16 outputs in registers for the whole `k` block, so each step only loads one
/// row segment of `B`. Same bounds discipline as [`tile_4x16`].
#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
pub(crate) fn tile_1x16(t: &Tile<'_>, out: &mut [f32]) {
    use std::arch::aarch64::{vdupq_n_f32, vfmaq_f32, vfmaq_laneq_f32, vld1q_f32, vst1q_f32};

    if t.depth == 0 {
        return;
    }
    let last_a = t.a_at + (t.depth - 1) * t.a_cs;
    let last_b = t.b_at + (t.depth - 1) * t.ldb + 15;
    let last_o = t.o_at + 15;
    assert!(last_a < t.a.len() && last_b < t.b.len() && last_o < out.len(), "tile out of bounds");
    assert!(t.ldb >= 16, "rows of B must hold 16 values");

    // SAFETY: offsets stay ≤ the `last_*` bounds checked above (a: step < depth, the
    // 4-wide load only while `step + 4 <= depth` with `a_cs == 1`; b: step < depth,
    // lane ≤ 15; out: lane ≤ 15). Borrows are valid and `out` is exclusive.
    unsafe {
        let o = out.as_mut_ptr().add(t.o_at);
        let mut acc = [vld1q_f32(o), vld1q_f32(o.add(4)), vld1q_f32(o.add(8)), vld1q_f32(o.add(12))];
        let (ap, bp) = (t.a.as_ptr().add(t.a_at), t.b.as_ptr().add(t.b_at));
        let mut step = 0;
        if t.a_cs == 1 {
            while step + 4 <= t.depth {
                let a4 = vld1q_f32(ap.add(step));
                macro_rules! lane_step {
                    ($l:literal) => {{
                        let brow = bp.add((step + $l) * t.ldb);
                        for (v, lane) in acc.iter_mut().enumerate() {
                            *lane = vfmaq_laneq_f32::<$l>(*lane, vld1q_f32(brow.add(4 * v)), a4);
                        }
                    }};
                }
                lane_step!(0);
                lane_step!(1);
                lane_step!(2);
                lane_step!(3);
                step += 4;
            }
        }
        while step < t.depth {
            let brow = bp.add(step * t.ldb);
            let av = vdupq_n_f32(*ap.add(step * t.a_cs));
            for (v, lane) in acc.iter_mut().enumerate() {
                *lane = vfmaq_f32(*lane, vld1q_f32(brow.add(4 * v)), av);
            }
            step += 1;
        }
        for (v, &lane) in acc.iter().enumerate() {
            vst1q_f32(o.add(4 * v), lane);
        }
    }
}

/// Runs one 4×16 tile with AVX2 + FMA. Panics (in safe code) if the CPU lacks them or if
/// any element the tile would touch is out of bounds.
#[cfg(target_arch = "x86_64")]
pub(crate) fn tile_4x16(t: &Tile<'_>, out: &mut [f32]) {
    tile_x86::<4>(t, out);
}

/// One-row 1×16 tile (`a_rs` is unused): the matrix–vector case of generation.
#[cfg(target_arch = "x86_64")]
pub(crate) fn tile_1x16(t: &Tile<'_>, out: &mut [f32]) {
    tile_x86::<1>(t, out);
}

/// Checks the CPU and every bound, then runs the `R×16` AVX2 tile.
#[cfg(target_arch = "x86_64")]
fn tile_x86<const R: usize>(t: &Tile<'_>, out: &mut [f32]) {
    if t.depth == 0 {
        return;
    }
    assert!(avx2_available(), "AVX2 and FMA are required");
    // Bounds of every access, checked once. All index maths in the kernel stays within them.
    let last_a = t.a_at + (R - 1) * t.a_rs + (t.depth - 1) * t.a_cs;
    let last_b = t.b_at + (t.depth - 1) * t.ldb + 15;
    let last_o = t.o_at + (R - 1) * t.n + 15;
    assert!(last_a < t.a.len() && last_b < t.b.len() && last_o < out.len(), "tile out of bounds");
    assert!(t.n >= 16 && t.ldb >= 16, "rows of B and out must hold 16 values");
    // SAFETY: the CPU supports AVX2 and FMA, and the bounds required by `tile_avx2` hold
    // (both checked above).
    unsafe { tile_avx2::<R>(t, out) }
}

/// The AVX2 kernel: `R` rows × 2 vectors of accumulators (8 registers for `R = 4`, enough
/// to cover the latency of two FMA units), 2 vectors of `B`, and 1 broadcast of `A`.
///
/// # Safety
/// The CPU must support AVX2 and FMA, and the last elements of `a`, `b` and `out` that the
/// tile touches (`last_*` in [`tile_x86`]) must be in bounds, with `depth > 0`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn tile_avx2<const R: usize>(t: &Tile<'_>, out: &mut [f32]) {
    use std::arch::x86_64::{__m256, _mm256_broadcast_ss, _mm256_fmadd_ps, _mm256_loadu_ps, _mm256_setzero_ps, _mm256_storeu_ps};

    // SAFETY: every offset below is ≤ the corresponding bound promised by the caller
    // (a: r < R, step < depth; b: step < depth, lane ≤ 15; out: r < R, lane ≤ 15), the
    // regions are valid for the borrows' lifetimes, `out` is borrowed exclusively, and
    // the load/store intrinsics used here accept unaligned addresses.
    unsafe {
        let o = out.as_mut_ptr().add(t.o_at);
        let (ap, bp) = (t.a.as_ptr().add(t.a_at), t.b.as_ptr().add(t.b_at));
        let mut acc: [[__m256; 2]; R] = [[_mm256_setzero_ps(); 2]; R];
        for (r, row) in acc.iter_mut().enumerate() {
            *row = [_mm256_loadu_ps(o.add(r * t.n)), _mm256_loadu_ps(o.add(r * t.n + 8))];
        }
        for step in 0..t.depth {
            let brow = bp.add(step * t.ldb);
            let (b0, b1) = (_mm256_loadu_ps(brow), _mm256_loadu_ps(brow.add(8)));
            for (r, row) in acc.iter_mut().enumerate() {
                let av = _mm256_broadcast_ss(&*ap.add(r * t.a_rs + step * t.a_cs));
                row[0] = _mm256_fmadd_ps(av, b0, row[0]);
                row[1] = _mm256_fmadd_ps(av, b1, row[1]);
            }
        }
        for (r, row) in acc.iter().enumerate() {
            _mm256_storeu_ps(o.add(r * t.n), row[0]);
            _mm256_storeu_ps(o.add(r * t.n + 8), row[1]);
        }
    }
}

/// Runs a whole one-row product `out[o_at..o_at+width] += a[..] · B` (`width` a multiple of
/// 16, `B` row-major; `a_rs` and `n` are unused) and returns `true`, or returns `false` if
/// this target has no such kernel and the caller must use [`tile_1x16`].
///
/// Bit-identical to covering the row with 1×16 tiles (the same FMAs in the same order), but
/// it streams 8 rows of `B` at a time instead of walking down a 16-column strip. A strip
/// of a large `B` touches a new page at every step, which the prefetcher cannot follow.
#[cfg(target_arch = "x86_64")]
pub(crate) fn row_product(t: &Tile<'_>, width: usize, out: &mut [f32]) -> bool {
    if t.depth == 0 || width == 0 {
        return true;
    }
    assert!(avx2_available(), "AVX2 and FMA are required");
    let last_a = t.a_at + (t.depth - 1) * t.a_cs;
    let last_b = t.b_at + (t.depth - 1) * t.ldb + width - 1;
    let last_o = t.o_at + width - 1;
    assert!(last_a < t.a.len() && last_b < t.b.len() && last_o < out.len(), "row out of bounds");
    assert!(width.is_multiple_of(16) && t.ldb >= width, "rows of B must hold `width` values");
    let mut step = 0;
    // SAFETY: the CPU supports AVX2 and FMA, the bounds required by `axpy_avx2` hold for
    // every `step + D <= depth`, and `width` is a multiple of 8 (all checked above).
    unsafe {
        while step + 8 <= t.depth {
            axpy_avx2::<8>(t, step, width, out);
            step += 8;
        }
        while step < t.depth {
            axpy_avx2::<1>(t, step, width, out);
            step += 1;
        }
    }
    true
}

/// `out += Σ_{d<D} a[step + d] · B[step + d, ..width]`, in increasing `d`.
///
/// # Safety
/// The CPU must support AVX2 and FMA; `step + D <= depth`, `width` is a multiple of 8, and
/// the bounds checked in [`row_product`] hold.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn axpy_avx2<const D: usize>(t: &Tile<'_>, step: usize, width: usize, out: &mut [f32]) {
    use std::arch::x86_64::{_mm256_fmadd_ps, _mm256_loadu_ps, _mm256_set1_ps, _mm256_storeu_ps};

    // SAFETY: a and b offsets use steps `step + d < depth`, and lanes `j + 7 < width`, so
    // they are within the bounds promised by the caller. The borrows are valid, `out` is
    // exclusive, and the loads and stores accept unaligned addresses.
    unsafe {
        let o = out.as_mut_ptr().add(t.o_at);
        let (ap, bp) = (t.a.as_ptr().add(t.a_at), t.b.as_ptr().add(t.b_at));
        let av: [_; D] = std::array::from_fn(|d| _mm256_set1_ps(*ap.add((step + d) * t.a_cs)));
        let rows: [_; D] = std::array::from_fn(|d| bp.add((step + d) * t.ldb));
        let mut j = 0;
        while j < width {
            let mut acc = _mm256_loadu_ps(o.add(j));
            for d in 0..D {
                acc = _mm256_fmadd_ps(av[d], _mm256_loadu_ps(rows[d].add(j)), acc);
            }
            _mm256_storeu_ps(o.add(j), acc);
            j += 8;
        }
    }
}

/// NEON [`row_product`]: the same streaming walk over rows of `B` (`ROWS` at a time), with
/// the same FMAs in the same order as the 1×16 tiles, so the bits are identical to them.
///
/// The 1×16 tiles walk down a 16-column strip of `B`; with a wide `B` (the `lm_head` of a
/// generation step) each step lands on a new page, and on the phone that ran at
/// ≈ 0.2 GMAC/s.
#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
pub(crate) fn row_product(t: &Tile<'_>, width: usize, out: &mut [f32]) -> bool {
    if t.depth == 0 || width == 0 {
        return true;
    }
    let last_a = t.a_at + (t.depth - 1) * t.a_cs;
    let last_b = t.b_at + (t.depth - 1) * t.ldb + width - 1;
    let last_o = t.o_at + width - 1;
    assert!(last_a < t.a.len() && last_b < t.b.len() && last_o < out.len(), "row out of bounds");
    assert!(width.is_multiple_of(16) && t.ldb >= width, "rows of B must hold `width` values");
    let mut step = 0;
    // SAFETY: the bounds required by `axpy_neon` hold for every `step + D <= depth`, and
    // `width` is a multiple of 16 (all checked above).
    unsafe {
        while step + ROWS <= t.depth {
            axpy_neon::<ROWS>(t, step, width, out);
            step += ROWS;
        }
        while step < t.depth {
            axpy_neon::<1>(t, step, width, out);
            step += 1;
        }
    }
    true
}

/// Rows of `B` that [`row_product`] streams at once on NEON.
#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
const ROWS: usize = 4;

/// `out[o_at..o_at+width] += Σ_{d<D} a[step + d] · B[step + d, ..width]`, in increasing `d`.
///
/// # Safety
/// `step + D <= depth`, `width` is a multiple of 16, and the bounds checked in
/// [`row_product`] hold.
#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
#[inline(always)]
unsafe fn axpy_neon<const D: usize>(t: &Tile<'_>, step: usize, width: usize, out: &mut [f32]) {
    use std::arch::aarch64::{vdupq_n_f32, vfmaq_f32, vld1q_f32, vst1q_f32};

    // SAFETY: a offsets use steps `step + d < depth`, b offsets those steps and lanes
    // `j + 15 < width`, out lanes `j + 15 < width`: within the bounds promised by the
    // caller. Borrows are valid, `out` is exclusive, loads and stores accept unaligned
    // addresses.
    unsafe {
        let o = out.as_mut_ptr().add(t.o_at);
        let (ap, bp) = (t.a.as_ptr().add(t.a_at), t.b.as_ptr().add(t.b_at));
        let av: [_; D] = std::array::from_fn(|d| vdupq_n_f32(*ap.add((step + d) * t.a_cs)));
        let rows: [_; D] = std::array::from_fn(|d| bp.add((step + d) * t.ldb));
        let mut j = 0;
        while j < width {
            let mut acc = [vld1q_f32(o.add(j)), vld1q_f32(o.add(j + 4)), vld1q_f32(o.add(j + 8)), vld1q_f32(o.add(j + 12))];
            for d in 0..D {
                let r = rows[d].add(j);
                for (v, lane) in acc.iter_mut().enumerate() {
                    *lane = vfmaq_f32(*lane, vld1q_f32(r.add(4 * v)), av[d]);
                }
            }
            for (v, &lane) in acc.iter().enumerate() {
                vst1q_f32(o.add(j + 4 * v), lane);
            }
            j += 16;
        }
    }
}

/// `out[..width] += a[..depth] · B[..depth, ..width]` for a row-major `bf16` matrix `B`
/// (`b[b_at + p·ldb + j]`), `width` a multiple of 16, and returns `true`; or `false` if this
/// target has no such kernel. Each `B` value is widened exactly, and every output gets the FMAs
/// of [`row_product`] in the same order (so the bits of the `f32` product on the widened matrix).
#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn row_product_bf16(a: &[f32], b: &[u16], b_at: usize, ldb: usize, depth: usize, width: usize, out: &mut [f32]) -> bool {
    if depth == 0 || width == 0 {
        return true;
    }
    assert!(depth <= a.len() && width <= out.len(), "row out of bounds");
    assert!(b_at + (depth - 1) * ldb + width <= b.len(), "row out of bounds");
    assert!(width.is_multiple_of(16) && ldb >= width, "rows of B must hold `width` values");
    let mut step = 0;
    // SAFETY: the bounds required by `axpy_bf16_neon` hold for every `step + D <= depth` (checked above).
    unsafe {
        while step + ROWS <= depth {
            axpy_bf16_neon::<ROWS>(a, b, b_at, ldb, step, width, out);
            step += ROWS;
        }
        while step < depth {
            axpy_bf16_neon::<1>(a, b, b_at, ldb, step, width, out);
            step += 1;
        }
    }
    true
}

/// `out[..width] += Σ_{d<D} a[step + d] · widen(B[step + d, ..width])`, in increasing `d`.
///
/// # Safety
/// `step + D <= depth`, `width` is a multiple of 16, and the bounds checked in
/// [`row_product_bf16`] hold.
#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
#[inline(always)]
unsafe fn axpy_bf16_neon<const D: usize>(a: &[f32], b: &[u16], b_at: usize, ldb: usize, step: usize, width: usize, out: &mut [f32]) {
    use std::arch::aarch64::{
        vdupq_n_f32, vfmaq_f32, vget_low_u16, vld1q_f32, vld1q_u16, vreinterpretq_f32_u32, vshll_high_n_u16, vshll_n_u16, vst1q_f32,
    };

    // SAFETY: a offsets are `step + d < depth <= a.len()`, b offsets `b_at + (step + d)·ldb + j + 15`
    // with `j + 15 < width` (within the checked bound), out lanes `j + 15 < width <= out.len()`.
    // Borrows are valid, `out` is exclusive, and the loads and stores accept unaligned addresses.
    unsafe {
        let o = out.as_mut_ptr();
        let av: [_; D] = std::array::from_fn(|d| vdupq_n_f32(*a.as_ptr().add(step + d)));
        let rows: [_; D] = std::array::from_fn(|d| b.as_ptr().add(b_at + (step + d) * ldb));
        let mut j = 0;
        while j < width {
            let mut acc = [vld1q_f32(o.add(j)), vld1q_f32(o.add(j + 4)), vld1q_f32(o.add(j + 8)), vld1q_f32(o.add(j + 12))];
            for d in 0..D {
                let (lo, hi) = (vld1q_u16(rows[d].add(j)), vld1q_u16(rows[d].add(j + 8)));
                // bf16 → f32: the 16 bits become the upper half of the f32 (exact)
                let w = [
                    vreinterpretq_f32_u32(vshll_n_u16::<16>(vget_low_u16(lo))),
                    vreinterpretq_f32_u32(vshll_high_n_u16::<16>(lo)),
                    vreinterpretq_f32_u32(vshll_n_u16::<16>(vget_low_u16(hi))),
                    vreinterpretq_f32_u32(vshll_high_n_u16::<16>(hi)),
                ];
                for (lane, &wv) in acc.iter_mut().zip(&w) {
                    *lane = vfmaq_f32(*lane, wv, av[d]);
                }
            }
            for (v, &lane) in acc.iter().enumerate() {
                vst1q_f32(o.add(j + 4 * v), lane);
            }
            j += 16;
        }
    }
}

/// AVX2 `row_product_bf16`: the walk of [`row_product`] (8 rows of `B` at a time) with every
/// `bf16` value widened in a register, so the same FMAs in the same order.
#[cfg(target_arch = "x86_64")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn row_product_bf16(a: &[f32], b: &[u16], b_at: usize, ldb: usize, depth: usize, width: usize, out: &mut [f32]) -> bool {
    if depth == 0 || width == 0 {
        return true;
    }
    assert!(avx2_available(), "AVX2 and FMA are required");
    assert!(depth <= a.len() && width <= out.len(), "row out of bounds");
    assert!(b_at + (depth - 1) * ldb + width <= b.len(), "row out of bounds");
    assert!(width.is_multiple_of(16) && ldb >= width, "rows of B must hold `width` values");
    let mut step = 0;
    // SAFETY: the CPU supports AVX2 and FMA, and the bounds required by `axpy_bf16_avx2` hold
    // for every `step + D <= depth` (all checked above).
    unsafe {
        while step + 8 <= depth {
            axpy_bf16_avx2::<8>(a, b, b_at, ldb, step, width, out);
            step += 8;
        }
        while step < depth {
            axpy_bf16_avx2::<1>(a, b, b_at, ldb, step, width, out);
            step += 1;
        }
    }
    true
}

/// `out[..width] += Σ_{d<D} a[step + d] · widen(B[step + d, ..width])`, in increasing `d`.
///
/// # Safety
/// The CPU must support AVX2 and FMA; `step + D <= depth`, `width` is a multiple of 8, and
/// the bounds checked in [`row_product_bf16`] hold.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn axpy_bf16_avx2<const D: usize>(a: &[f32], b: &[u16], b_at: usize, ldb: usize, step: usize, width: usize, out: &mut [f32]) {
    use std::arch::x86_64::{
        _mm_loadu_si128, _mm256_castsi256_ps, _mm256_cvtepu16_epi32, _mm256_fmadd_ps, _mm256_loadu_ps, _mm256_set1_ps,
        _mm256_slli_epi32, _mm256_storeu_ps,
    };

    // SAFETY: a offsets are `step + d < depth <= a.len()`, b offsets `b_at + (step + d)·ldb + j + 7`
    // with `j + 7 < width` (within the checked bound), out lanes `j + 7 < width <= out.len()`.
    // Borrows are valid, `out` is exclusive, and the loads and stores accept unaligned addresses.
    unsafe {
        let o = out.as_mut_ptr();
        let av: [_; D] = std::array::from_fn(|d| _mm256_set1_ps(*a.as_ptr().add(step + d)));
        let rows: [_; D] = std::array::from_fn(|d| b.as_ptr().add(b_at + (step + d) * ldb));
        let mut j = 0;
        while j < width {
            let mut acc = _mm256_loadu_ps(o.add(j));
            for d in 0..D {
                // bf16 → f32: the 16 bits become the upper half of the f32 (exact)
                let wide = _mm256_cvtepu16_epi32(_mm_loadu_si128(rows[d].add(j).cast()));
                acc = _mm256_fmadd_ps(av[d], _mm256_castsi256_ps(_mm256_slli_epi32::<16>(wide)), acc);
            }
            _mm256_storeu_ps(o.add(j), acc);
            j += 8;
        }
    }
}

/// No `bf16` row kernel on this target: the caller widens tiles for the `f32` kernels.
#[cfg(not(any(target_arch = "x86_64", all(target_arch = "aarch64", target_feature = "neon"))))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn row_product_bf16(_: &[f32], _: &[u16], _: usize, _: usize, _: usize, _: usize, _: &mut [f32]) -> bool {
    false
}

/// No streaming row kernel on this target: the caller uses [`tile_1x16`].
#[cfg(not(any(target_arch = "x86_64", all(target_arch = "aarch64", target_feature = "neon"))))]
pub(crate) fn row_product(_: &Tile<'_>, _: usize, _: &mut [f32]) -> bool {
    false
}

/// Portable stand-in on targets without a SIMD backend (never called: `enabled()` is false).
#[cfg(not(any(all(target_arch = "aarch64", target_feature = "neon"), target_arch = "x86_64")))]
pub(crate) fn tile_4x16(_: &Tile<'_>, _: &mut [f32]) {
    unreachable!("no SIMD backend on this target");
}

/// Portable stand-in on targets without a SIMD backend (never called).
#[cfg(not(any(all(target_arch = "aarch64", target_feature = "neon"), target_arch = "x86_64")))]
pub(crate) fn tile_1x16(_: &Tile<'_>, _: &mut [f32]) {
    unreachable!("no SIMD backend on this target");
}

/// Dot product of a quantised row with a `Q8_0` vector, NEON version of
/// [`quant`](crate::quant)'s portable `row_dot`: four blocks at a time, their exact integer
/// sums gathered into one vector, converted to `f32` (exact: |sum| ≤ 32·128·128 < 2²⁴),
/// multiplied by `scale_a · scale_b` and added to lane `k mod 4` (no FMA), then
/// `(l0 + l1) + (l2 + l3)`. The same operations in the same order as the portable code,
/// so the same bits. Returns `None` where there is no SIMD kernel or SIMD is disabled.
#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
pub(crate) fn row_dot_quant(a: crate::quant::QuantRow<'_>, a_scales: &[f32], b: &[i8], b_scales: &[f32]) -> Option<f32> {
    use crate::quant::QuantRow;
    use std::arch::aarch64::{
        int32x4_t, vaddq_f32, vandq_u8, vcvtq_f32_s32, vdupq_n_f32, vdupq_n_s32, vdupq_n_s8, vdupq_n_u8, vget_low_s8, vld1q_f32,
        vld1q_s8, vld1q_u8, vmulq_f32, vmull_high_s8, vmull_s8, vpadalq_s16, vpaddq_s32, vreinterpretq_s8_u8, vshrq_n_u8,
        vst1q_f32, vsubq_s8,
    };
    if !enabled() {
        return None;
    }
    let n = a_scales.len();
    let a_len = match a {
        QuantRow::Q8(q) => q.len(),
        QuantRow::Q4(p) => 2 * p.len(),
    };
    assert!(a_len == 32 * n && b.len() == 32 * n && b_scales.len() == n, "block lengths");
    let mut lanes = [0.0f32; 4];
    // SAFETY: block k reads 32 values of `a` at block k (16 bytes if packed), b[32k ..][..32], and the scales
    // at k .. k + 4 only for k + 4 ≤ n; all in bounds by the assert above. NEON is always
    // present on this target.
    unsafe {
        let block = |k: usize| -> int32x4_t {
            let pb = b.as_ptr().add(32 * k);
            let (b0, b1) = (vld1q_s8(pb), vld1q_s8(pb.add(16)));
            let (a0, a1) = match a {
                QuantRow::Q4(p) => {
                    let bytes = vld1q_u8(p.as_ptr().add(16 * k));
                    let eight = vdupq_n_s8(8);
                    (
                        vsubq_s8(vreinterpretq_s8_u8(vandq_u8(bytes, vdupq_n_u8(0x0F))), eight),
                        vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8::<4>(bytes)), eight),
                    )
                }
                QuantRow::Q8(q) => {
                    let pa = q.as_ptr().add(32 * k);
                    (vld1q_s8(pa), vld1q_s8(pa.add(16)))
                }
            };
            // i8·i8 fits in i16; pairs are widened to i32 as they are added.
            let mut acc = vpadalq_s16(vdupq_n_s32(0), vmull_s8(vget_low_s8(a0), vget_low_s8(b0)));
            acc = vpadalq_s16(acc, vmull_high_s8(a0, b0));
            acc = vpadalq_s16(acc, vmull_s8(vget_low_s8(a1), vget_low_s8(b1)));
            vpadalq_s16(acc, vmull_high_s8(a1, b1))
        };
        let mut total = vdupq_n_f32(0.0);
        let mut k = 0;
        while k + 4 <= n {
            let (s0, s1, s2, s3) = (block(k), block(k + 1), block(k + 2), block(k + 3));
            let sums = vpaddq_s32(vpaddq_s32(s0, s1), vpaddq_s32(s2, s3));
            let scales = vmulq_f32(vld1q_f32(a_scales.as_ptr().add(k)), vld1q_f32(b_scales.as_ptr().add(k)));
            total = vaddq_f32(total, vmulq_f32(vcvtq_f32_s32(sums), scales));
            k += 4;
        }
        vst1q_f32(lanes.as_mut_ptr(), total);
        while k < n {
            let s = block(k);
            let sum = vpaddq_s32(vpaddq_s32(s, s), vpaddq_s32(s, s));
            let sum = std::arch::aarch64::vgetq_lane_s32::<0>(sum);
            lanes[k % 4] += sum as f32 * (a_scales[k] * b_scales[k]);
            k += 1;
        }
    }
    Some((lanes[0] + lanes[1]) + (lanes[2] + lanes[3]))
}

/// Dot product of a quantised row with a `Q8_0` vector, AVX2 version: the same operations
/// in the same order as the portable `row_dot`, so the same bits (see the NEON version).
/// Returns `None` without AVX2 or with SIMD disabled.
#[cfg(target_arch = "x86_64")]
pub(crate) fn row_dot_quant(a: crate::quant::QuantRow<'_>, a_scales: &[f32], b: &[i8], b_scales: &[f32]) -> Option<f32> {
    use crate::quant::QuantRow;
    if !enabled() {
        return None;
    }
    let n = a_scales.len();
    assert!(b.len() == 32 * n && b_scales.len() == n, "block lengths");
    Some(match a {
        QuantRow::Q8(q) => {
            assert!(q.len() == 32 * n, "block lengths");
            // SAFETY: `enabled()` implies AVX2 and FMA; the lengths are checked above.
            unsafe { row_dot_avx2::<false>(q.as_ptr().cast(), a_scales, b, b_scales) }
        }
        QuantRow::Q4(p) => {
            assert!(p.len() == 16 * n, "block lengths");
            // SAFETY: as above, with 16 packed bytes per block.
            unsafe { row_dot_avx2::<true>(p.as_ptr(), a_scales, b, b_scales) }
        }
    })
}

/// The body of [`row_dot_quant`]. Every `i8` is sign-extended to `i16` and pairs of products
/// are summed in `i32` (`pmaddwd`), which is exact for all inputs, −128 included.
///
/// # Safety
/// The CPU must support AVX2; with `n = a_scales.len()`, `a` must be valid for reads of
/// `32 n` bytes (`16 n` if `PACKED`), and `b` and `b_scales` must hold `32 n` and `n` values.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn row_dot_avx2<const PACKED: bool>(a: *const u8, a_scales: &[f32], b: &[i8], b_scales: &[f32]) -> f32 {
    use std::arch::x86_64::{
        __m128i, _mm256_add_epi32, _mm256_castsi256_si128, _mm256_cvtepi8_epi16, _mm256_extracti128_si256, _mm256_madd_epi16,
        _mm_add_epi32, _mm_add_ps, _mm_and_si128, _mm_cvtepi32_ps, _mm_cvtsi128_si32, _mm_hadd_epi32, _mm_loadu_ps,
        _mm_loadu_si128, _mm_mul_ps, _mm_set1_epi8, _mm_setzero_ps, _mm_srli_epi16, _mm_storeu_ps, _mm_sub_epi8,
    };
    let n = a_scales.len();
    let mut lanes = [0.0f32; 4];
    // SAFETY: block k < n reads b[32k ..][..32] and the caller-promised bytes of `a` at block
    // k; the scales are read at k .. k + 4 only for k + 4 ≤ n. All loads may be unaligned.
    unsafe {
        let block = |k: usize| -> __m128i {
            let pb = b.as_ptr().add(32 * k).cast::<__m128i>();
            let (b0, b1) = (_mm_loadu_si128(pb), _mm_loadu_si128(pb.add(1)));
            let (a0, a1) = if PACKED {
                let bytes = _mm_loadu_si128(a.add(16 * k).cast());
                let (low, eight) = (_mm_set1_epi8(0x0F), _mm_set1_epi8(8));
                let high = _mm_and_si128(_mm_srli_epi16::<4>(bytes), low);
                (_mm_sub_epi8(_mm_and_si128(bytes, low), eight), _mm_sub_epi8(high, eight))
            } else {
                let pa = a.add(32 * k).cast::<__m128i>();
                (_mm_loadu_si128(pa), _mm_loadu_si128(pa.add(1)))
            };
            let s0 = _mm256_madd_epi16(_mm256_cvtepi8_epi16(a0), _mm256_cvtepi8_epi16(b0));
            let s1 = _mm256_madd_epi16(_mm256_cvtepi8_epi16(a1), _mm256_cvtepi8_epi16(b1));
            let s = _mm256_add_epi32(s0, s1);
            _mm_add_epi32(_mm256_castsi256_si128(s), _mm256_extracti128_si256::<1>(s))
        };
        let mut total = _mm_setzero_ps();
        let mut k = 0;
        while k + 4 <= n {
            let sums = _mm_hadd_epi32(_mm_hadd_epi32(block(k), block(k + 1)), _mm_hadd_epi32(block(k + 2), block(k + 3)));
            let scales = _mm_mul_ps(_mm_loadu_ps(a_scales.as_ptr().add(k)), _mm_loadu_ps(b_scales.as_ptr().add(k)));
            total = _mm_add_ps(total, _mm_mul_ps(_mm_cvtepi32_ps(sums), scales));
            k += 4;
        }
        _mm_storeu_ps(lanes.as_mut_ptr(), total);
        while k < n {
            let s = block(k);
            let s = _mm_hadd_epi32(s, s);
            let sum = _mm_cvtsi128_si32(_mm_hadd_epi32(s, s));
            lanes[k % 4] += sum as f32 * (a_scales[k] * b_scales[k]);
            k += 1;
        }
    }
    (lanes[0] + lanes[1]) + (lanes[2] + lanes[3])
}

/// Quantised rows times `t` `Q8_0` vectors stored one after another in `xs`, AVX2:
/// `out[i · t + j] = row(i) · x_j` with `row(i)` giving row `i`'s quants and scales. The
/// vectors are widened to `i16` once; each weight block is loaded and widened once for up
/// to four vectors, and every vector then gets exactly the operations of
/// [`row_dot_quant`] (same exact integer sums, same lane additions), so every output has
/// its bits. Returns `false` without AVX2 or with SIMD disabled.
#[cfg(target_arch = "x86_64")]
pub(crate) fn rows_dot_quant_multi<'a>(row: impl Fn(usize) -> (crate::quant::QuantRow<'a>, &'a [f32]), xs: &[i8], xs_scales: &[f32], t: usize, out: &mut [f32]) -> bool {
    use crate::quant::QuantRow;
    if !enabled() {
        return false;
    }
    assert!(t > 0 && out.len().is_multiple_of(t) && xs.len().is_multiple_of(32 * t), "block lengths");
    let n = xs.len() / (32 * t);
    assert!(xs_scales.len() == n * t, "block lengths");
    let wide: Vec<i16> = xs.iter().map(|&v| i16::from(v)).collect();
    for (i, o) in out.chunks_exact_mut(t).enumerate() {
        let (a, a_scales) = row(i);
        assert!(a_scales.len() == n, "block lengths");
        let (ptr, packed) = match a {
            QuantRow::Q8(q) => {
                assert!(q.len() == 32 * n, "block lengths");
                (q.as_ptr().cast::<u8>(), false)
            }
            QuantRow::Q4(p) => {
                assert!(p.len() == 16 * n, "block lengths");
                (p.as_ptr(), true)
            }
        };
        let mut j = 0;
        while j < t {
            let g = (t - j).min(4);
            let (x, s, o) = (&wide[32 * n * j..32 * n * (j + g)], &xs_scales[n * j..n * (j + g)], &mut o[j..j + g]);
            // SAFETY: `enabled()` implies AVX2 and FMA; `a` holds n blocks (asserted above)
            // and `x`, `s`, `o` hold exactly `g` vectors, scale rows and outputs.
            unsafe {
                match (packed, g) {
                    (false, 4) => row_dot_avx2_multi::<false, 4>(ptr, a_scales, x, s, o),
                    (false, 3) => row_dot_avx2_multi::<false, 3>(ptr, a_scales, x, s, o),
                    (false, 2) => row_dot_avx2_multi::<false, 2>(ptr, a_scales, x, s, o),
                    (false, _) => row_dot_avx2_multi::<false, 1>(ptr, a_scales, x, s, o),
                    (true, 4) => row_dot_avx2_multi::<true, 4>(ptr, a_scales, x, s, o),
                    (true, 3) => row_dot_avx2_multi::<true, 3>(ptr, a_scales, x, s, o),
                    (true, 2) => row_dot_avx2_multi::<true, 2>(ptr, a_scales, x, s, o),
                    (true, _) => row_dot_avx2_multi::<true, 1>(ptr, a_scales, x, s, o),
                }
            }
            j += g;
        }
    }
    true
}

/// The body of [`rows_dot_quant_multi`] for one row and `T` vectors (`xs` already widened).
///
/// # Safety
/// The CPU must support AVX2; with `n = a_scales.len()`, `a` must be valid for reads of
/// `32 n` bytes (`16 n` if `PACKED`), `xs` must hold `32 n T` values, `xs_scales` `n T` and
/// `out` `T`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn row_dot_avx2_multi<const PACKED: bool, const T: usize>(a: *const u8, a_scales: &[f32], xs: &[i16], xs_scales: &[f32], out: &mut [f32]) {
    use std::arch::x86_64::{
        __m128, __m128i, __m256i, _mm256_add_epi32, _mm256_castsi256_si128, _mm256_cvtepi8_epi16, _mm256_extracti128_si256,
        _mm256_loadu_si256, _mm256_madd_epi16, _mm_add_epi32, _mm_add_ps, _mm_and_si128, _mm_cvtepi32_ps, _mm_cvtsi128_si32,
        _mm_hadd_epi32, _mm_loadu_ps, _mm_loadu_si128, _mm_mul_ps, _mm_set1_epi8, _mm_setzero_ps, _mm_setzero_si128, _mm_srli_epi16,
        _mm_storeu_ps, _mm_sub_epi8,
    };
    let n = a_scales.len();
    let cols = 32 * n;
    // SAFETY: block k < n of the row and of vector j < T is in bounds by the caller's
    // promise; scales are read at k .. k + 4 only for k + 4 ≤ n. All loads may be unaligned.
    unsafe {
        let widen = |k: usize| -> (__m256i, __m256i) {
            let (a0, a1) = if PACKED {
                let bytes = _mm_loadu_si128(a.add(16 * k).cast());
                let (low, eight) = (_mm_set1_epi8(0x0F), _mm_set1_epi8(8));
                let high = _mm_and_si128(_mm_srli_epi16::<4>(bytes), low);
                (_mm_sub_epi8(_mm_and_si128(bytes, low), eight), _mm_sub_epi8(high, eight))
            } else {
                let pa = a.add(32 * k).cast::<__m128i>();
                (_mm_loadu_si128(pa), _mm_loadu_si128(pa.add(1)))
            };
            (_mm256_cvtepi8_epi16(a0), _mm256_cvtepi8_epi16(a1))
        };
        let block = |w: (__m256i, __m256i), j: usize, k: usize| -> __m128i {
            let pb = xs.as_ptr().add(j * cols + 32 * k).cast::<__m256i>();
            let s0 = _mm256_madd_epi16(w.0, _mm256_loadu_si256(pb));
            let s1 = _mm256_madd_epi16(w.1, _mm256_loadu_si256(pb.add(1)));
            let s = _mm256_add_epi32(s0, s1);
            _mm_add_epi32(_mm256_castsi256_si128(s), _mm256_extracti128_si256::<1>(s))
        };
        let mut total: [__m128; T] = [_mm_setzero_ps(); T];
        let mut k = 0;
        while k + 4 <= n {
            let (w0, w1) = (widen(k), widen(k + 1));
            let mut low: [__m128i; T] = [_mm_setzero_si128(); T];
            for (j, l) in low.iter_mut().enumerate() {
                *l = _mm_hadd_epi32(block(w0, j, k), block(w1, j, k + 1));
            }
            let (w2, w3) = (widen(k + 2), widen(k + 3));
            let sa = _mm_loadu_ps(a_scales.as_ptr().add(k));
            for (j, tot) in total.iter_mut().enumerate() {
                let sums = _mm_hadd_epi32(low[j], _mm_hadd_epi32(block(w2, j, k + 2), block(w3, j, k + 3)));
                let scales = _mm_mul_ps(sa, _mm_loadu_ps(xs_scales.as_ptr().add(j * n + k)));
                *tot = _mm_add_ps(*tot, _mm_mul_ps(_mm_cvtepi32_ps(sums), scales));
            }
            k += 4;
        }
        let mut lanes = [[0.0f32; 4]; T];
        for (l, tot) in lanes.iter_mut().zip(&total) {
            _mm_storeu_ps(l.as_mut_ptr(), *tot);
        }
        while k < n {
            let w = widen(k);
            for (j, l) in lanes.iter_mut().enumerate() {
                let s = block(w, j, k);
                let s = _mm_hadd_epi32(s, s);
                let sum = _mm_cvtsi128_si32(_mm_hadd_epi32(s, s));
                l[k % 4] += sum as f32 * (a_scales[k] * xs_scales[j * n + k]);
            }
            k += 1;
        }
        for (o, l) in out.iter_mut().zip(&lanes) {
            *o = (l[0] + l[1]) + (l[2] + l[3]);
        }
    }
}

/// Quantised rows times `t` `Q8_0` vectors stored one after another in `xs`, NEON:
/// `out[i · t + j] = row(i) · x_j` with `row(i)` giving row `i`'s quants and scales. Each
/// weight block is loaded once for up to four vectors. The integer block sums are exact and
/// the `f32` operations are those of [`row_dot_quant`] in the same order, so every output has
/// its bits. Returns `false` with SIMD disabled.
#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
pub(crate) fn rows_dot_quant_multi<'a>(row: impl Fn(usize) -> (crate::quant::QuantRow<'a>, &'a [f32]), xs: &[i8], xs_scales: &[f32], t: usize, out: &mut [f32]) -> bool {
    use crate::quant::QuantRow;
    if !enabled() {
        return false;
    }
    assert!(t > 0 && out.len().is_multiple_of(t) && xs.len().is_multiple_of(32 * t), "block lengths");
    let n = xs.len() / (32 * t);
    assert!(xs_scales.len() == n * t, "block lengths");
    // Two i8·i8 products fit in an i16 unless all four factors are −128. `quantize_q8` never
    // writes −128, but a caller may pass it: then every product is widened on its own.
    let pairs = xs.iter().fold(true, |ok, &v| ok & (v != i8::MIN));
    for (i, o) in out.chunks_exact_mut(t).enumerate() {
        let (a, a_scales) = row(i);
        assert!(a_scales.len() == n, "block lengths");
        let (ptr, kind) = match a {
            QuantRow::Q8(q) => {
                assert!(q.len() == 32 * n, "block lengths");
                (q.as_ptr().cast::<u8>(), if pairs { Q8_PAIRS } else { Q8_ANY })
            }
            QuantRow::Q4(p) => {
                assert!(p.len() == 16 * n, "block lengths");
                (p.as_ptr(), Q4_PACKED)
            }
        };
        let mut j = 0;
        while j < t {
            let g = (t - j).min(4);
            let (x, s, o) = (&xs[32 * n * j..32 * n * (j + g)], &xs_scales[n * j..n * (j + g)], &mut o[j..j + g]);
            // SAFETY: NEON is always present on this target; `a` holds n blocks (asserted
            // above), `x`, `s`, `o` hold exactly `g` vectors, scale rows and outputs, and
            // `Q8_PAIRS` is used only when no value of `xs` is −128.
            unsafe {
                match (kind, g) {
                    (Q8_PAIRS, 4) => row_dot_neon_multi::<Q8_PAIRS, 4>(ptr, a_scales, x, s, o),
                    (Q8_PAIRS, 3) => row_dot_neon_multi::<Q8_PAIRS, 3>(ptr, a_scales, x, s, o),
                    (Q8_PAIRS, 2) => row_dot_neon_multi::<Q8_PAIRS, 2>(ptr, a_scales, x, s, o),
                    (Q8_PAIRS, _) => row_dot_neon_multi::<Q8_PAIRS, 1>(ptr, a_scales, x, s, o),
                    (Q4_PACKED, 4) => row_dot_neon_multi::<Q4_PACKED, 4>(ptr, a_scales, x, s, o),
                    (Q4_PACKED, 3) => row_dot_neon_multi::<Q4_PACKED, 3>(ptr, a_scales, x, s, o),
                    (Q4_PACKED, 2) => row_dot_neon_multi::<Q4_PACKED, 2>(ptr, a_scales, x, s, o),
                    (Q4_PACKED, _) => row_dot_neon_multi::<Q4_PACKED, 1>(ptr, a_scales, x, s, o),
                    (_, 4) => row_dot_neon_multi::<Q8_ANY, 4>(ptr, a_scales, x, s, o),
                    (_, 3) => row_dot_neon_multi::<Q8_ANY, 3>(ptr, a_scales, x, s, o),
                    (_, 2) => row_dot_neon_multi::<Q8_ANY, 2>(ptr, a_scales, x, s, o),
                    (_, _) => row_dot_neon_multi::<Q8_ANY, 1>(ptr, a_scales, x, s, o),
                }
            }
            j += g;
        }
    }
    true
}

/// [`row_dot_neon_multi`] on `Q8_0` rows, any values.
#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
const Q8_ANY: u8 = 0;
/// [`row_dot_neon_multi`] on `Q8_0` rows and vectors without −128.
#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
const Q8_PAIRS: u8 = 1;
/// [`row_dot_neon_multi`] on packed `Q4_0` rows.
#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
const Q4_PACKED: u8 = 2;

/// The body of [`rows_dot_quant_multi`] for one row and `T` vectors. A block's 32 products are
/// added in `i16` as far as they fit: four per lane for `Q4` (|sum| ≤ 4·8·128 = 2¹², and still
/// ≤ 2¹⁴ after the two pairwise additions), two for [`Q8_PAIRS`] (≤ 2·128·127 < 2¹⁵), one for
/// [`Q8_ANY`].
///
/// # Safety
/// With `n = a_scales.len()`, `a` must be valid for reads of `32 n` bytes (`16 n` for
/// [`Q4_PACKED`]), `xs` must hold `32 n T` values, `xs_scales` `n T` and `out` `T`.
#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
unsafe fn row_dot_neon_multi<const KIND: u8, const T: usize>(a: *const u8, a_scales: &[f32], xs: &[i8], xs_scales: &[f32], out: &mut [f32]) {
    use std::arch::aarch64::{
        float32x4_t, int32x4_t, int8x16_t, vaddq_f32, vaddvq_s32, vandq_u8, vcvtq_f32_s32, vdupq_n_f32, vdupq_n_s32, vdupq_n_s8,
        vdupq_n_u8, vget_low_s8, vld1q_f32, vld1q_s8, vld1q_u8, vmlal_high_s8, vmlal_s8, vmulq_f32, vmull_high_s8, vmull_s8,
        vpadalq_s16, vpaddlq_s16, vpaddq_s16, vpaddq_s32, vreinterpretq_s16_s32, vreinterpretq_s32_s16, vreinterpretq_s8_u8,
        vshrq_n_u8, vst1q_f32, vsubq_s8,
    };
    let n = a_scales.len();
    let cols = 32 * n;
    // SAFETY: block k < n of the row and of vector j < T is in bounds by the caller's
    // promise; scales are read at k .. k + 4 only for k + 4 ≤ n.
    unsafe {
        let load = |k: usize| -> (int8x16_t, int8x16_t) {
            if KIND == Q4_PACKED {
                let bytes = vld1q_u8(a.add(16 * k));
                let eight = vdupq_n_s8(8);
                (
                    vsubq_s8(vreinterpretq_s8_u8(vandq_u8(bytes, vdupq_n_u8(0x0F))), eight),
                    vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8::<4>(bytes)), eight),
                )
            } else {
                let pa = a.add(32 * k).cast::<i8>();
                (vld1q_s8(pa), vld1q_s8(pa.add(16)))
            }
        };
        // The partial sums of block k: eight i16 lanes for Q4, four i32 lanes for Q8.
        let block = |w: (int8x16_t, int8x16_t), j: usize, k: usize| -> int32x4_t {
            let pb = xs.as_ptr().add(j * cols + 32 * k);
            let (b0, b1) = (vld1q_s8(pb), vld1q_s8(pb.add(16)));
            let s0 = vmull_s8(vget_low_s8(w.0), vget_low_s8(b0));
            if KIND == Q4_PACKED {
                let s = vmlal_high_s8(s0, w.0, b0);
                let s = vmlal_s8(s, vget_low_s8(w.1), vget_low_s8(b1));
                vreinterpretq_s32_s16(vmlal_high_s8(s, w.1, b1))
            } else if KIND == Q8_PAIRS {
                let s1 = vmull_s8(vget_low_s8(w.1), vget_low_s8(b1));
                vpadalq_s16(vpaddlq_s16(vmlal_high_s8(s0, w.0, b0)), vmlal_high_s8(s1, w.1, b1))
            } else {
                let s = vpadalq_s16(vpaddlq_s16(s0), vmull_high_s8(w.0, b0));
                let s = vpadalq_s16(s, vmull_s8(vget_low_s8(w.1), vget_low_s8(b1)));
                vpadalq_s16(s, vmull_high_s8(w.1, b1))
            }
        };
        // Adds neighbouring lanes of two blocks' partial sums.
        let pair = |x: int32x4_t, y: int32x4_t| -> int32x4_t {
            if KIND == Q4_PACKED {
                vreinterpretq_s32_s16(vpaddq_s16(vreinterpretq_s16_s32(x), vreinterpretq_s16_s32(y)))
            } else {
                vpaddq_s32(x, y)
            }
        };
        // After two `pair`s: one i32 sum per block.
        let finish = |x: int32x4_t| -> int32x4_t { if KIND == Q4_PACKED { vpaddlq_s16(vreinterpretq_s16_s32(x)) } else { x } };
        let mut total: [float32x4_t; T] = [vdupq_n_f32(0.0); T];
        let mut k = 0;
        while k + 4 <= n {
            let (w0, w1) = (load(k), load(k + 1));
            let mut low: [int32x4_t; T] = [vdupq_n_s32(0); T];
            for (j, l) in low.iter_mut().enumerate() {
                *l = pair(block(w0, j, k), block(w1, j, k + 1));
            }
            let (w2, w3) = (load(k + 2), load(k + 3));
            let sa = vld1q_f32(a_scales.as_ptr().add(k));
            for (j, tot) in total.iter_mut().enumerate() {
                let sums = finish(pair(low[j], pair(block(w2, j, k + 2), block(w3, j, k + 3))));
                let scales = vmulq_f32(sa, vld1q_f32(xs_scales.as_ptr().add(j * n + k)));
                *tot = vaddq_f32(*tot, vmulq_f32(vcvtq_f32_s32(sums), scales));
            }
            k += 4;
        }
        let mut lanes = [[0.0f32; 4]; T];
        for (l, tot) in lanes.iter_mut().zip(&total) {
            vst1q_f32(l.as_mut_ptr(), *tot);
        }
        while k < n {
            let w = load(k);
            for (j, l) in lanes.iter_mut().enumerate() {
                let s = block(w, j, k);
                let sum = if KIND == Q4_PACKED { vaddvq_s32(vpaddlq_s16(vreinterpretq_s16_s32(s))) } else { vaddvq_s32(s) };
                l[k % 4] += sum as f32 * (a_scales[k] * xs_scales[j * n + k]);
            }
            k += 1;
        }
        for (o, l) in out.iter_mut().zip(&lanes) {
            *o = (l[0] + l[1]) + (l[2] + l[3]);
        }
    }
}

/// No multi-vector kernel on this target: the caller runs [`row_dot_quant`] per row and
/// vector (same bits).
#[cfg(not(any(all(target_arch = "aarch64", target_feature = "neon"), target_arch = "x86_64")))]
pub(crate) fn rows_dot_quant_multi<'a>(_: impl Fn(usize) -> (crate::quant::QuantRow<'a>, &'a [f32]), _: &[i8], _: &[f32], _: usize, _: &mut [f32]) -> bool {
    false
}

#[cfg(not(any(all(target_arch = "aarch64", target_feature = "neon"), target_arch = "x86_64")))]
pub(crate) fn row_dot_quant(_: crate::quant::QuantRow<'_>, _: &[f32], _: &[i8], _: &[f32]) -> Option<f32> {
    None
}
