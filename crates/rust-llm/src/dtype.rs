//! Element types of weight files and conversions between floating-point formats.
//!
//! * `bf16` is the top half of an `f32`: same exponent range, 8 bits of mantissa.
//!   Widening is exact; narrowing rounds to nearest, ties to even.
//! * `f16` (IEEE binary16) has a 5-bit exponent; every `f16` value, subnormals
//!   included, is exactly representable as `f32`.

use crate::{Error, Result};

/// Element types that can appear in a `.safetensors` file.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DType {
    /// `BOOL` (one byte).
    Bool,
    /// `U8`.
    U8,
    /// `I8`.
    I8,
    /// `F8_E4M3`.
    F8E4M3,
    /// `F8_E5M2`.
    F8E5M2,
    /// `U16`.
    U16,
    /// `I16`.
    I16,
    /// `F16` (IEEE binary16).
    F16,
    /// `BF16` (bfloat16).
    BF16,
    /// `U32`.
    U32,
    /// `I32`.
    I32,
    /// `F32`.
    F32,
    /// `U64`.
    U64,
    /// `I64`.
    I64,
    /// `F64`.
    F64,
}

impl DType {
    /// All types, for iteration in tests and tools.
    pub const ALL: [DType; 15] = [
        Self::Bool,
        Self::U8,
        Self::I8,
        Self::F8E4M3,
        Self::F8E5M2,
        Self::U16,
        Self::I16,
        Self::F16,
        Self::BF16,
        Self::U32,
        Self::I32,
        Self::F32,
        Self::U64,
        Self::I64,
        Self::F64,
    ];

    /// The type named `name` in a safetensors header (e.g. `"BF16"`).
    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|d| d.name() == name)
    }

    /// The safetensors name of this type.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Bool => "BOOL",
            Self::U8 => "U8",
            Self::I8 => "I8",
            Self::F8E4M3 => "F8_E4M3",
            Self::F8E5M2 => "F8_E5M2",
            Self::U16 => "U16",
            Self::I16 => "I16",
            Self::F16 => "F16",
            Self::BF16 => "BF16",
            Self::U32 => "U32",
            Self::I32 => "I32",
            Self::F32 => "F32",
            Self::U64 => "U64",
            Self::I64 => "I64",
            Self::F64 => "F64",
        }
    }

    /// Size of one element in bytes.
    pub const fn size(self) -> usize {
        match self {
            Self::Bool | Self::U8 | Self::I8 | Self::F8E4M3 | Self::F8E5M2 => 1,
            Self::U16 | Self::I16 | Self::F16 | Self::BF16 => 2,
            Self::U32 | Self::I32 | Self::F32 => 4,
            Self::U64 | Self::I64 | Self::F64 => 8,
        }
    }

    /// Whether [`decode_f32`] can read this type (`F16`, `BF16`, `F32`, `F64`).
    pub const fn is_float(self) -> bool {
        matches!(self, Self::F16 | Self::BF16 | Self::F32 | Self::F64)
    }
}

/// Widens a `bf16` (given by its bits) to `f32`. Exact.
pub const fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

/// Narrows `x` to `bf16` bits, rounding to nearest with ties to even. Infinities and
/// overflow give ±∞; NaN stays NaN (made quiet so it cannot turn into ∞).
pub const fn f32_to_bf16(x: f32) -> u16 {
    let bits = x.to_bits();
    if x.is_nan() {
        return ((bits >> 16) as u16) | 0x0040;
    }
    let lsb = (bits >> 16) & 1;
    (bits.wrapping_add(0x7FFF + lsb) >> 16) as u16
}

/// Widens an IEEE `f16` (given by its bits) to `f32`. Exact, including subnormals,
/// infinities and NaN payloads.
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits >> 15) << 31;
    let exp = u32::from((bits >> 10) & 0x1F);
    let mant = u32::from(bits & 0x3FF);
    let magnitude = match (exp, mant) {
        (0, 0) => 0,
        // subnormal: mant · 2⁻²⁴, exact in f32
        (0, m) => (m as f32 * f32::from_bits(0x3380_0000)).to_bits(),
        (0x1F, m) => 0x7F80_0000 | (m << 13),
        (e, m) => ((e + 112) << 23) | (m << 13),
    };
    f32::from_bits(sign | magnitude)
}

/// Decodes little-endian elements of `dtype` from `bytes` and appends them to `out` as
/// `f32` (`F64` is rounded to nearest).
///
/// # Errors
/// * [`Error::Config`] if `dtype` is not a floating-point type ([`DType::is_float`]).
/// * [`Error::Format`] if `bytes` is not a whole number of elements.
pub fn decode_f32(dtype: DType, bytes: &[u8], out: &mut Vec<f32>) -> Result<()> {
    if !dtype.is_float() {
        return Err(Error::Config(format!("cannot read {} values as floats", dtype.name())));
    }
    if !bytes.len().is_multiple_of(dtype.size()) {
        return Err(Error::Format(format!(
            "{} bytes are not a whole number of {} values",
            bytes.len(),
            dtype.name()
        )));
    }
    out.reserve(bytes.len() / dtype.size());
    match dtype {
        DType::F32 => out.extend(bytes.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))),
        DType::BF16 => out.extend(bytes.chunks_exact(2).map(|c| bf16_to_f32(u16::from_le_bytes([c[0], c[1]])))),
        DType::F16 => out.extend(bytes.chunks_exact(2).map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]])))),
        _ => out.extend(bytes.chunks_exact(8).map(|c| {
            f64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]) as f32
        })),
    }
    Ok(())
}
