use rust_llm::dtype::{bf16_to_f32, decode_f32, f16_to_f32, f32_to_bf16, DType};
use rust_llm::Error;

#[test]
fn names_and_sizes() {
    for d in DType::ALL {
        assert_eq!(DType::from_name(d.name()), Some(d));
        assert!([1, 2, 4, 8].contains(&d.size()));
    }
    assert_eq!(DType::from_name("bf16"), None, "names are case-sensitive");
    assert_eq!(DType::from_name("F8_E4M3"), Some(DType::F8E4M3));
    assert_eq!((DType::BF16.size(), DType::F64.size(), DType::Bool.size()), (2, 8, 1));
    let floats: Vec<_> = DType::ALL.into_iter().filter(|d| d.is_float()).collect();
    assert_eq!(floats, [DType::F16, DType::BF16, DType::F32, DType::F64]);
}

#[test]
fn bf16_known_values() {
    assert_eq!(bf16_to_f32(0x3F80), 1.0);
    assert_eq!(bf16_to_f32(0xC000), -2.0);
    assert_eq!(bf16_to_f32(0x0000), 0.0);
    assert!(bf16_to_f32(0x8000).is_sign_negative());
    assert_eq!(bf16_to_f32(0x7F80), f32::INFINITY);
    assert_eq!(bf16_to_f32(0xFF80), f32::NEG_INFINITY);
    assert!(bf16_to_f32(0x7FC0).is_nan());
    assert_eq!(f32_to_bf16(1.0), 0x3F80);
    assert_eq!(f32_to_bf16(-2.0), 0xC000);
}

#[test]
fn bf16_rounds_to_nearest_even() {
    let one = 1.0f32.to_bits(); // 0x3F80_0000; one bf16 ulp is 0x1_0000
    let f = f32::from_bits;
    assert_eq!(f32_to_bf16(f(one + 0x7FFF)), 0x3F80, "below half rounds down");
    assert_eq!(f32_to_bf16(f(one + 0x8000)), 0x3F80, "tie to even (down)");
    assert_eq!(f32_to_bf16(f(one + 0x8001)), 0x3F81, "above half rounds up");
    assert_eq!(f32_to_bf16(f(one + 0x1_8000)), 0x3F82, "tie to even (up)");
    assert_eq!(f32_to_bf16(f32::MAX), 0x7F80, "overflow gives infinity");
    assert_eq!(f32_to_bf16(f32::INFINITY), 0x7F80);
    // a signalling NaN whose payload lives only in the low bits must stay NaN
    let snan = f(0x7F80_0001);
    assert!(snan.is_nan());
    assert!(bf16_to_f32(f32_to_bf16(snan)).is_nan());
    assert!(bf16_to_f32(f32_to_bf16(f32::NAN)).is_nan());
}

#[test]
fn every_bf16_round_trips() {
    for b in 0..=u16::MAX {
        let x = bf16_to_f32(b);
        if x.is_nan() {
            assert!(bf16_to_f32(f32_to_bf16(x)).is_nan());
        } else {
            assert_eq!(f32_to_bf16(x), b, "{b:#06x}");
        }
    }
}

/// Independent IEEE binary16 decoding in f64.
fn f16_reference(h: u16) -> f64 {
    let sign = if h >> 15 == 1 { -1.0 } else { 1.0 };
    let e = ((h >> 10) & 0x1F) as i32;
    let m = (h & 0x3FF) as f64;
    match e {
        0 => sign * m * 2f64.powi(-24),
        31 if m == 0.0 => sign * f64::INFINITY,
        31 => f64::NAN,
        _ => sign * (1.0 + m / 1024.0) * 2f64.powi(e - 15),
    }
}

#[test]
fn f16_known_values() {
    assert_eq!(f16_to_f32(0x3C00), 1.0);
    assert_eq!(f16_to_f32(0xC000), -2.0);
    assert_eq!(f16_to_f32(0x7BFF), 65504.0);
    assert_eq!(f16_to_f32(0x0001), 2f32.powi(-24));
    assert_eq!(f16_to_f32(0x0400), 2f32.powi(-14));
    assert_eq!(f16_to_f32(0x7C00), f32::INFINITY);
    assert_eq!(f16_to_f32(0xFC00), f32::NEG_INFINITY);
    assert!(f16_to_f32(0x7E00).is_nan());
    let neg_zero = f16_to_f32(0x8000);
    assert!(neg_zero == 0.0 && neg_zero.is_sign_negative());
}

#[test]
fn every_f16_matches_the_reference() {
    for h in 0..=u16::MAX {
        let got = f16_to_f32(h);
        let want = f16_reference(h);
        if want.is_nan() {
            assert!(got.is_nan(), "{h:#06x}");
        } else {
            assert_eq!(got as f64, want, "{h:#06x}");
            assert_eq!(got.is_sign_negative(), h >> 15 == 1, "sign of {h:#06x}");
        }
    }
}

#[test]
fn decode_all_float_types() {
    let mut out = Vec::new();
    decode_f32(DType::F32, &[0, 0, 0x80, 0x3F], &mut out).unwrap();
    decode_f32(DType::BF16, &[0x00, 0xC0], &mut out).unwrap();
    decode_f32(DType::F16, &[0x00, 0x3C], &mut out).unwrap();
    decode_f32(DType::F64, &1.5f64.to_le_bytes(), &mut out).unwrap();
    assert_eq!(out, [1.0, -2.0, 1.0, 1.5]);
}

#[test]
fn decode_errors() {
    let mut out = Vec::new();
    assert!(matches!(decode_f32(DType::I32, &[0; 4], &mut out), Err(Error::Config(_))));
    assert!(matches!(decode_f32(DType::BF16, &[0; 3], &mut out), Err(Error::Format(_))));
    assert!(out.is_empty());
}
