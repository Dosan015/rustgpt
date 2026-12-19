//! `bf16` (bfloat16) storage: the upper 16 bits of an `f32`. Used to halve the memory a
//! weight matrix takes and the bandwidth a one-row product needs ([`blas::row_product_bf16`](crate::blas::row_product_bf16));
//! arithmetic stays in `f32`/`f64`.

/// Narrows `x` to `bf16` bits, rounding to nearest with ties to even. Infinities and
/// overflow give ±∞; NaN stays NaN (made quiet so it cannot turn into ∞).
pub const fn from_f32(x: f32) -> u16 {
    let bits = x.to_bits();
    if x.is_nan() {
        return ((bits >> 16) as u16) | 0x0040;
    }
    let lsb = (bits >> 16) & 1;
    (bits.wrapping_add(0x7FFF + lsb) >> 16) as u16
}

/// Widens `bf16` bits to `f32`. Exact.
pub const fn to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

/// `x` rounded to the nearest `bf16` value (as [`from_f32`]), as an `f32`.
pub const fn round(x: f32) -> f32 {
    to_f32(from_f32(x))
}

/// Narrows every value of `x` with [`from_f32`].
pub fn from_f32_slice(x: &[f32]) -> Vec<u16> {
    x.iter().map(|&v| from_f32(v)).collect()
}
