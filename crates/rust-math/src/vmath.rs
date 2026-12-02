//! Vectorised element-wise functions on slices.

use crate::numeric::Float;

/// Replaces every element with `eˣ`.
///
/// For `f32` this is a branch-free polynomial that vectorises (error below 1 ulp over all inputs; see
/// the tests), instead of one `libm` call per element. It uses no fused multiply-add, so
/// the result has the same bits on every target, whatever the slice length and with
/// [`simd`](crate::simd) on or off. It may differ from [`Float::exp`] in the last bit. For
/// `f64` it is exactly [`Float::exp`].
///
/// Special values are those of `exp`: `NaN → NaN`, `+∞ → +∞`, `−∞ → 0`, overflow gives
/// `+∞`, and underflow goes through the subnormals to 0.
pub fn exp_slice<T: Float>(x: &mut [T]) {
    match crate::simd::as_f32_mut(x) {
        Some(x) => crate::simd::exp_f32_slice(x),
        None => x.iter_mut().for_each(|v| *v = v.exp()),
    }
}

/// `eˣ = 2ⁿ·eʳ` with `n = round(x / ln 2)`, `|r| ≤ ln 2 / 2`: two-part (Cody–Waite) range
/// reduction and the degree-7 polynomial of Cephes `expf`.
#[inline(always)]
pub(crate) fn exp_f32(x: f32) -> f32 {
    /// Adding `1.5·2²³` rounds to an integer, which is then in the low mantissa bits.
    const MAGIC: f32 = 12_582_912.0;
    /// `ln 2 = LN2_HI + LN2_LO`; `n·LN2_HI` is exact (9 significant bits × 8 bits).
    const LN2_HI: f32 = 0.693_359_4;
    const LN2_LO: f32 = -2.121_944_4e-4;

    // Beyond these the result is +∞ or 0 anyway. NaN fails both comparisons and is kept.
    // Inputs that underflow to 0 (every masked attention score is −∞) are computed as e⁰
    // and replaced at the end: an underflowing multiplication costs ~100 cycles on x86.
    let underflow = x < -104.0;
    let x = if x > 89.0 { 89.0 } else { x };
    let x = if underflow { 0.0 } else { x };
    let shifted = x * std::f32::consts::LOG2_E + MAGIC;
    let n = shifted - MAGIC;
    let r = (x - n * LN2_HI) - n * LN2_LO;
    let p = 1.987_569_1e-4;
    let p = p * r + 1.398_199_9e-3;
    let p = p * r + 8.333_452e-3;
    let p = p * r + 4.166_579_6e-2;
    let p = p * r + 1.666_666_5e-1;
    let p = p * r + 5e-1;
    let p = p * (r * r) + r + 1.0;
    // Scale in two steps of 2^(n/2), so that n = 128 and subnormal results work. For NaN
    // the integer is meaningless (hence wrapping), but p is NaN already.
    let n = shifted.to_bits().wrapping_sub(MAGIC.to_bits()) as i32;
    let half = n >> 1;
    let pow2 = |e: i32| f32::from_bits((e.wrapping_add(127) as u32) << 23);
    let y = p * pow2(half) * pow2(n.wrapping_sub(half));
    if underflow { 0.0 } else { y }
}
