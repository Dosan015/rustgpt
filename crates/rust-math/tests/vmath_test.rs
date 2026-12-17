use rust_math::vmath::exp_slice;
use rust_math::{simd, Float};

/// Distance from the correctly rounded result, in ulps of it.
fn ulps(x: f32, got: f32) -> f64 {
    let want = f64::from(x).exp();
    let rounded = want as f32;
    if rounded.is_infinite() || got.is_infinite() {
        return if rounded == got { 0.0 } else { f64::INFINITY };
    }
    let ulp = f64::from(f32::from_bits(rounded.to_bits() + 1)) - f64::from(rounded);
    (f64::from(got) - want).abs() / ulp
}

/// Largest error over every `stride`-th bit pattern (chunked, as the slice function is).
fn worst(stride: usize) -> (f64, f32) {
    let mut worst = (0.0, 0.0);
    let mut xs = Vec::with_capacity(4096);
    let mut bits = (0..=u64::from(u32::MAX)).step_by(stride).peekable();
    while bits.peek().is_some() {
        xs.clear();
        xs.extend(bits.by_ref().take(4096).map(|b| f32::from_bits(b as u32)));
        let mut ys = xs.clone();
        exp_slice(&mut ys);
        for (&x, &y) in xs.iter().zip(&ys) {
            if x.is_nan() {
                assert!(y.is_nan());
                continue;
            }
            let e = ulps(x, y);
            if e > worst.0 {
                worst = (e, x);
            }
        }
    }
    worst
}

#[test]
fn exp_f32_is_accurate_over_the_whole_range() {
    let (e, x) = worst(997);
    assert!(e <= 1.0, "{e} ulp at {x}");
}

/// All 2³² inputs: `cargo test --release -p rust-math --test vmath_test -- --ignored --nocapture`.
#[test]
#[ignore = "exhaustive, takes about a minute"]
fn exp_f32_exhaustive() {
    let (e, x) = worst(1);
    println!("worst error: {e} ulp at {x}");
    assert!(e <= 1.0, "{e} ulp at {x}");
}

#[test]
fn exp_f32_special_values() {
    let mut x = [0.0f32, -0.0, f32::INFINITY, f32::NEG_INFINITY, f32::NAN, 88.8, 1e30, -104.5, -1e30, -100.0, f32::MIN_POSITIVE];
    exp_slice(&mut x);
    assert_eq!(x[..4], [1.0, 1.0, f32::INFINITY, 0.0]);
    assert!(x[4].is_nan());
    assert_eq!(x[5..9], [f32::INFINITY, f32::INFINITY, 0.0, 0.0]);
    assert!(x[9] > 0.0 && x[9].is_subnormal());
    assert_eq!(x[10], 1.0);
}

/// `simd::set_enabled` is process-wide: tests that switch it run one at a time.
static SIMD_SWITCH: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// The SIMD kernel (NEON, AVX2) against the portable loop on every `stride`-th bit pattern,
/// NaNs included (their payloads too).
fn simd_equals_portable(stride: usize) {
    let _guard = SIMD_SWITCH.lock().unwrap_or_else(|e| e.into_inner());
    let mut bits = (0..=u64::from(u32::MAX)).step_by(stride).peekable();
    while bits.peek().is_some() {
        let xs: Vec<f32> = bits.by_ref().take(1 << 16).map(|b| f32::from_bits(b as u32)).collect();
        let (mut on, mut off) = (xs.clone(), xs.clone());
        exp_slice(&mut on);
        simd::set_enabled(false);
        exp_slice(&mut off);
        simd::set_enabled(true);
        for ((x, a), b) in xs.iter().zip(&on).zip(&off) {
            assert_eq!(a.to_bits(), b.to_bits(), "exp({x:e}) = {a:e} with SIMD, {b:e} without");
        }
    }
}

#[test]
fn exp_f32_simd_equals_portable() {
    simd_equals_portable(613);
}

/// All 2³² inputs: `cargo test --release -p rust-math --test vmath_test -- --ignored`.
#[test]
#[ignore = "exhaustive, takes about a minute"]
fn exp_f32_simd_equals_portable_exhaustive() {
    simd_equals_portable(1);
}

/// The same bits at every length and position, with SIMD on and off, pinned for all targets.
#[test]
fn exp_f32_bits_do_not_depend_on_the_path() {
    let _guard = SIMD_SWITCH.lock().unwrap_or_else(|e| e.into_inner());
    let xs: Vec<f32> = (0..200).map(|i| i as f32 * 0.937 - 95.0).collect();
    let run = |on: bool, len: usize| {
        simd::set_enabled(on);
        let mut v = xs[..len].to_vec();
        exp_slice(&mut v);
        simd::set_enabled(true);
        v
    };
    let full = run(true, xs.len());
    for len in [0, 1, 7, 8, 9, 31, 33, 200] {
        for on in [true, false] {
            assert!(run(on, len).iter().zip(&full).all(|(a, b)| a.to_bits() == b.to_bits()), "{len} {on}");
        }
    }
    let hash = full.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, v| (h ^ u64::from(v.to_bits())).wrapping_mul(0x100_0000_01b3));
    assert_eq!(hash, 0xc0ee_f962_72d8_f6f7, "stream changed: {hash:#x}");
}

#[test]
fn exp_f64_is_the_scalar_function() {
    let mut x = [-3.0f64, 0.0, 0.5, 700.0, f64::NEG_INFINITY];
    let want = x.map(Float::exp);
    exp_slice(&mut x);
    assert_eq!(x, want);
}
