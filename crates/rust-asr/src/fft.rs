//! An iterative radix-2 complex FFT in `f64`, with its tables computed once per size.
//!
//! ```
//! use rust_asr::fft::Fft;
//!
//! let fft = Fft::new(8).unwrap();
//! let (mut re, mut im) = (vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], vec![0.0; 8]);
//! fft.forward(&mut re, &mut im);
//! assert!(re.iter().all(|&x| (x - 1.0).abs() < 1e-15)); // an impulse has a flat spectrum
//! ```

use crate::{Error, Result};

/// FFT tables for one power-of-two size.
#[derive(Debug, Clone)]
pub struct Fft {
    n: usize,
    /// Bit-reversed index of each position.
    rev: Vec<usize>,
    /// `cos(2πk/n)`, `sin(2πk/n)` for `k < n/2`.
    cos: Vec<f64>,
    sin: Vec<f64>,
}

impl Fft {
    /// Tables for size `n`.
    ///
    /// # Errors
    /// [`Error::Config`] if `n` is not a power of two ≥ 2.
    pub fn new(n: usize) -> Result<Self> {
        if n < 2 || !n.is_power_of_two() {
            return Err(Error::Config(format!("FFT size {n} is not a power of two ≥ 2")));
        }
        let bits = n.trailing_zeros();
        let rev = (0..n).map(|i| i.reverse_bits() >> (usize::BITS - bits)).collect();
        let angle = |k: usize| 2.0 * std::f64::consts::PI * k as f64 / n as f64;
        Ok(Self { n, rev, cos: (0..n / 2).map(|k| angle(k).cos()).collect(), sin: (0..n / 2).map(|k| angle(k).sin()).collect() })
    }

    /// The size.
    pub fn len(&self) -> usize {
        self.n
    }

    /// Always `false` (sizes are ≥ 2).
    pub fn is_empty(&self) -> bool {
        false
    }

    /// In place: `X[k] = Σ x[j] e^{−2πi jk/n}` on (`re`, `im`).
    ///
    /// # Panics
    /// If `re` or `im` is not of the table's size.
    pub fn forward(&self, re: &mut [f64], im: &mut [f64]) {
        assert!(re.len() == self.n && im.len() == self.n, "FFT input of {} / {} values, expected {}", re.len(), im.len(), self.n);
        for (i, &j) in self.rev.iter().enumerate() {
            if i < j {
                re.swap(i, j);
                im.swap(i, j);
            }
        }
        let mut half = 1;
        while half < self.n {
            let step = self.n / (2 * half);
            for start in (0..self.n).step_by(2 * half) {
                for k in 0..half {
                    let (c, s) = (self.cos[k * step], -self.sin[k * step]);
                    let (a, b) = (start + k, start + k + half);
                    let tr = re[b] * c - im[b] * s;
                    let ti = re[b] * s + im[b] * c;
                    re[b] = re[a] - tr;
                    im[b] = im[a] - ti;
                    re[a] += tr;
                    im[a] += ti;
                }
            }
            half *= 2;
        }
    }

    /// `|X[k]|²` for `k = 0..=n/2` of the real signal `x` (zero-padded to the size).
    ///
    /// # Panics
    /// If `x` is longer than the size.
    pub fn power_spectrum(&self, x: &[f64]) -> Vec<f64> {
        assert!(x.len() <= self.n, "{} values do not fit an FFT of {}", x.len(), self.n);
        let mut re = vec![0.0; self.n];
        re[..x.len()].copy_from_slice(x);
        let mut im = vec![0.0; self.n];
        self.forward(&mut re, &mut im);
        (0..=self.n / 2).map(|k| re[k] * re[k] + im[k] * im[k]).collect()
    }
}
