//! Resampling against the analytic signal.

use rust_asr::Error;
use rust_asr::resample::resample;

fn tones(rate: f64, n: usize, freqs: &[f64]) -> Vec<f32> {
    (0..n).map(|i| freqs.iter().map(|f| 0.3 * (2.0 * std::f64::consts::PI * f * i as f64 / rate).sin()).sum::<f64>() as f32).collect()
}

/// Max error away from the edges (the filter sees zeros outside the signal).
fn interior_error(got: &[f32], want: &[f32], margin: usize) -> f64 {
    got[margin..got.len() - margin].iter().zip(&want[margin..]).map(|(a, b)| f64::from(a - b).abs()).fold(0.0, f64::max)
}

#[test]
fn tones_in_the_pass_band_survive() {
    // (16001, 16000) has 16000 phases: its filters are not tabulated
    for (from, to) in [(44100, 16000), (48000, 16000), (8000, 16000), (22050, 16000), (16000, 8000), (16001, 16000)] {
        let freqs = [440.0, 1000.0, 3000.0];
        let x = tones(f64::from(from), from as usize / 2, &freqs);
        let y = resample(&x, from, to).unwrap();
        assert_eq!(y.len(), (x.len() as u64 * u64::from(to)).div_ceil(u64::from(from)) as usize);
        let want = tones(f64::from(to), y.len(), &freqs);
        let err = interior_error(&y, &want, 200);
        assert!(err < 3e-3, "{from} → {to}: {err}");
    }
}

#[test]
fn tones_above_the_new_nyquist_are_removed() {
    // 7 kHz cannot be represented at 8 kHz: its residue must be small
    let x = tones(16000.0, 8000, &[7000.0]);
    let y = resample(&x, 16000, 8000).unwrap();
    let peak = y[200..y.len() - 200].iter().map(|v| v.abs()).fold(0.0f32, f32::max);
    assert!(peak < 0.01, "{peak}");
}

#[test]
fn equal_rates_copy_and_zero_rates_fail() {
    let x = vec![0.1, -0.2, 0.3];
    assert_eq!(resample(&x, 16000, 16000).unwrap(), x);
    assert!(resample(&[], 44100, 16000).unwrap().is_empty());
    assert!(matches!(resample(&x, 0, 16000), Err(Error::Config(_))));
    assert!(matches!(resample(&x, 16000, 0), Err(Error::Config(_))));
}
