use rust_math::bf16;

/// Value of `bf16` bits in `f64`; the exponent field 255 (∞) counts as 2¹²⁸, the step after
/// the largest finite value, so overflow is decided by the same half-way rule.
fn value(bits: u16) -> f64 {
    let sign = if bits & 0x8000 != 0 { -1.0 } else { 1.0 };
    let (e, m) = (i32::from((bits >> 7) & 0xFF), f64::from(bits & 0x7F));
    sign * match e {
        0 => m * 2f64.powi(-133),
        255 => 2f64.powi(128),
        _ => (1.0 + m / 128.0) * 2f64.powi(e - 127),
    }
}

/// The nearest `bf16` with ties to even, from first principles: the two neighbours of `x`
/// (truncation and the next value away from zero) compared in `f64`.
fn nearest(x: f32) -> u16 {
    let low = (x.to_bits() >> 16) as u16;
    if x.to_bits() & 0xFFFF == 0 {
        return low;
    }
    let high = low + 1; // no carry out: x is finite
    let (dl, dh) = ((f64::from(x) - value(low)).abs(), (value(high) - f64::from(x)).abs());
    if dl < dh || (dl == dh && low & 1 == 0) { low } else { high }
}

#[test]
fn rounding_is_to_nearest_even() {
    // every 13th f32 bit pattern (all exponents, signs and many mantissas), plus every tie
    let mut checked = 0u64;
    for bits in (0..=u32::MAX).step_by(13).chain((0..=u16::MAX as u32).map(|hi| hi << 16 | 0x8000)) {
        let x = f32::from_bits(bits);
        if x.is_nan() {
            let r = bf16::from_f32(x);
            assert!(bf16::to_f32(r).is_nan(), "{bits:#x}");
            continue;
        }
        assert_eq!(bf16::from_f32(x), nearest(x), "{bits:#x}");
        checked += 1;
    }
    assert!(checked > 300_000_000);
}

#[test]
fn widening_is_exact_and_round_trips() {
    for v in [0.0f32, -0.0, 1.0, -2.5, 1.0e-40, f32::INFINITY, f32::NEG_INFINITY, f32::MAX, 3.140625] {
        let r = bf16::round(v);
        assert_eq!(bf16::round(r).to_bits(), r.to_bits(), "{v}");
    }
    assert_eq!(bf16::round(1.0 + 1.0 / 256.0), 1.0); // tie → even
    assert_eq!(bf16::round(1.0 + 3.0 / 256.0), 1.0 + 4.0 / 256.0); // tie → even (up)
    assert_eq!(bf16::round(f32::MAX), f32::INFINITY);
    assert_eq!(bf16::from_f32_slice(&[1.0, -1.0]), [0x3F80, 0xBF80]);
}
