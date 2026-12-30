//! Sample-rate conversion by band-limited (windowed-sinc) interpolation.
//!
//! Output sample `j` is at input time `t = j · from / to`; it is `Σ x[k] · h(t − k)` over the inputs
//! within `ZEROS` zero crossings of the filter, where `h(d) = c · sinc(c · d) · w(d)`,
//! `c = ROLLOFF · min(1, to / from)` (the cut-off, as a fraction of the input's Nyquist frequency)
//! and `w` a Hann window over `±ZEROS / c`. Samples outside the input count as zero. Arithmetic in `f64`.
//!
//! ```
//! use rust_asr::resample::resample;
//!
//! let x: Vec<f32> = (0..4410).map(|i| (2.0 * std::f32::consts::PI * 440.0 * i as f32 / 44100.0).sin()).collect();
//! let y = resample(&x, 44100, 16000).unwrap();
//! assert_eq!(y.len(), 1600);
//! ```

use crate::{Error, Result};

/// Zero crossings of the sinc on each side.
pub const ZEROS: usize = 16;
/// Cut-off below the lower Nyquist frequency.
pub const ROLLOFF: f64 = 0.945;
/// Filters are tabulated per output phase when the reduced ratio has at most this many phases.
const MAX_PHASES: u64 = 4096;

fn gcd(a: u64, b: u64) -> u64 {
    if b == 0 { a } else { gcd(b, a % b) }
}

/// `x` at `from` Hz converted to `to` Hz: `ceil(len · to / from)` samples. Equal rates return a copy.
///
/// # Errors
/// [`Error::Config`] for a zero rate.
pub fn resample(x: &[f32], from: u32, to: u32) -> Result<Vec<f32>> {
    if from == 0 || to == 0 {
        return Err(Error::Config(format!("cannot resample from {from} Hz to {to} Hz")));
    }
    if from == to {
        return Ok(x.to_vec());
    }
    let g = gcd(u64::from(from), u64::from(to));
    let (num, den) = (u64::from(from) / g, u64::from(to) / g); // t = j · num / den
    let out_len = (x.len() as u64 * den).div_ceil(num) as usize;
    let c = ROLLOFF * (f64::from(to) / f64::from(from)).min(1.0);
    let half = ZEROS as f64 / c; // filter half-width in input samples
    let pi = std::f64::consts::PI;
    // Output j sits at t = j·num/den = base + (j·num mod den)/den: the taps depend only on j mod den.
    let taps = |phase: u64| -> (i64, Vec<f64>) {
        let t = phase as f64 / den as f64; // in [0, 1)
        let lo = (t - half).ceil() as i64;
        let hi = (t + half).floor() as i64;
        let w = (lo..=hi)
            .map(|k| {
                let d = t - k as f64;
                let s = if d == 0.0 { 1.0 } else { (pi * c * d).sin() / (pi * c * d) };
                c * s * (0.5 + 0.5 * (pi * d / half).cos())
            })
            .collect();
        (lo, w)
    };
    let cached: Vec<(i64, Vec<f64>)> = if den <= MAX_PHASES { (0..den).map(|p| taps((p * num) % den)).collect() } else { Vec::new() };
    let n = x.len() as i64;
    Ok((0..out_len as u64)
        .map(|j| {
            let base = (j * num / den) as i64;
            let fresh;
            let (lo, w) = if cached.is_empty() {
                fresh = taps((j * num) % den);
                (fresh.0, &fresh.1)
            } else {
                let (lo, w) = &cached[(j % den) as usize];
                (*lo, w)
            };
            let mut sum = 0.0;
            for (i, &wi) in w.iter().enumerate() {
                let k = base + lo + i as i64;
                if (0..n).contains(&k) {
                    sum += f64::from(x[k as usize]) * wi;
                }
            }
            sum as f32
        })
        .collect())
}
