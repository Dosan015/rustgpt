//! The two 8-bit float formats of the FP8 tensor cores (OCP FP8, compute capability 8.9+), on
//! the host: the reference for the FP8 kernels of [`crate::Ops`] (stage A2, SPEC §5e).
//!
//! | Format | Bits | Bias | Largest finite | Smallest subnormal | Infinity | NaN |
//! |---|---|---|---|---|---|---|
//! | [`Fp8Format::E4M3`] | 1.4.3 | 7 | 448 | 2⁻⁹ | none | `S.1111.111` |
//! | [`Fp8Format::E5M2`] | 1.5.2 | 15 | 57 344 | 2⁻¹⁶ | `S.11111.00` | `S.11111.xx` |
//!
//! Conversion from `f32` is PTX's `cvt.rn.satfinite`: round to nearest, ties to even (one
//! rounding, subnormals included), magnitudes beyond the largest finite value (infinity too)
//! saturate to it, NaN becomes `0x7f`. A tensor is converted with a power-of-two scale
//! ([`Fp8Format::scale_for`]), so scaling itself is exact.

/// An FP8 format.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Fp8Format {
    /// 4 exponent bits, 3 mantissa bits: more precision (weights, activations).
    E4M3,
    /// 5 exponent bits, 2 mantissa bits: more range (gradients).
    E5M2,
}

/// The code every NaN converts to.
pub const FP8_NAN: u8 = 0x7f;

impl Fp8Format {
    /// Mantissa bits.
    fn mantissa_bits(self) -> u32 {
        match self {
            Self::E4M3 => 3,
            Self::E5M2 => 2,
        }
    }

    /// The code of the largest finite value (positive).
    pub fn max_code(self) -> u8 {
        match self {
            Self::E4M3 => 0x7e,
            Self::E5M2 => 0x7b,
        }
    }

    /// The largest finite value: 448 or 57 344.
    pub fn max(self) -> f32 {
        self.decode(self.max_code())
    }

    /// The exact value of `code` (NaN for the NaN codes, ±∞ for E5M2's infinities).
    pub fn decode(self, code: u8) -> f32 {
        let sign = if code & 0x80 != 0 { -1.0 } else { 1.0 };
        let mb = self.mantissa_bits();
        let (bias, emax) = match self {
            Self::E4M3 => (7, 15),
            Self::E5M2 => (15, 31),
        };
        let e = i32::from((code & 0x7f) >> mb);
        let m = f64::from(code & ((1 << mb) - 1));
        let one = f64::from(1u32 << mb);
        let magnitude = match self {
            Self::E4M3 if e == emax && m == one - 1.0 => return f32::NAN,
            Self::E5M2 if e == emax => return if m == 0.0 { sign * f32::INFINITY } else { f32::NAN },
            _ if e == 0 => m / one * 2f64.powi(1 - bias),
            _ => (1.0 + m / one) * 2f64.powi(e - bias),
        };
        (sign as f64 * magnitude) as f32
    }

    /// `x` converted as `cvt.rn.satfinite`: nearest code, ties to the even code, saturating
    /// at [`Fp8Format::max`]; NaN gives [`FP8_NAN`]. The sign of zero is kept.
    pub fn encode(self, x: f32) -> u8 {
        if x.is_nan() {
            return FP8_NAN;
        }
        let sign = if x.is_sign_negative() { 0x80 } else { 0 };
        let a = f64::from(x.abs());
        let max = self.max_code();
        if a >= f64::from(self.max()) {
            return sign | max;
        }
        // codes 0..=max increase in value: find the last one not above `a`
        let (mut lo, mut hi) = (0u8, max);
        while lo < hi {
            let mid = (lo + hi).div_ceil(2);
            if f64::from(self.decode(mid)) <= a { lo = mid } else { hi = mid - 1 }
        }
        let below = f64::from(self.decode(lo));
        if below == a {
            return sign | lo;
        }
        let above = f64::from(self.decode(lo + 1));
        let code = match (a - below).total_cmp(&(above - a)) {
            std::cmp::Ordering::Less => lo,
            std::cmp::Ordering::Greater => lo + 1,
            std::cmp::Ordering::Equal => if lo & 1 == 0 { lo } else { lo + 1 },
        };
        sign | code
    }

    /// The quantisation scale for a tensor whose largest magnitude is `amax`: the largest
    /// power of two `q` with `amax · q ≤ max()` (that is, the exponent bits of
    /// `max() / amax` rounded in `f32`), clamped to `[2⁻¹²⁶, 2¹²⁷]`; 1 if `amax` is 0 or
    /// not finite. Values are stored as `x · q` and read back as `code · (1 / q)`, both exact.
    pub fn scale_for(self, amax: f32) -> f32 {
        if !(amax.is_finite() && amax > 0.0) {
            return 1.0;
        }
        let ratio = (self.max() / amax).clamp(f32::MIN_POSITIVE, f32::MAX);
        f32::from_bits(ratio.to_bits() & 0x7f80_0000)
    }
}
