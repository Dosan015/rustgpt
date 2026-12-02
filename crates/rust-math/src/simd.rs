//! Hand-written SIMD kernels (the crate's only `unsafe` code).
//!
//! | Target | `f32` matmul micro-kernel |
//! |---|---|
//! | `aarch64` (NEON, always present) | 4×16 tiles, plus 1×16 tiles for the leftover rows (one-row products), with fused multiply-add |
//! | anything else | the portable safe kernel |
//!
//! `f64` always uses the portable kernel.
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

/// Name of the SIMD backend compiled for this target: `"neon"` or `"portable"`.
pub fn backend() -> &'static str {
    if cfg!(all(target_arch = "aarch64", target_feature = "neon")) { "neon" } else { "portable" }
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

/// Operands of one 4×16 tile `out[i..i+4, j..j+16] += A[i..i+4, p0..p1] · B[p0..p1, j..j+16]`.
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

/// Portable stand-in on targets without a SIMD backend (never called: `enabled()` is false).
#[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
pub(crate) fn tile_4x16(_: &Tile<'_>, _: &mut [f32]) {
    unreachable!("no SIMD backend on this target");
}

/// Portable stand-in on targets without a SIMD backend (never called).
#[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
pub(crate) fn tile_1x16(_: &Tile<'_>, _: &mut [f32]) {
    unreachable!("no SIMD backend on this target");
}
