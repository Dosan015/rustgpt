//! Kaldi-style log mel filterbank features (`compute-fbank-feats`; also `torchaudio.compliance.kaldi.fbank`
//! and lhotse's `Fbank`), from the published algorithm:
//!
//! 1. frames of `frame_length_ms` every `frame_shift_ms` (with `snip_edges`, only whole frames; without,
//!    frame `f` starts at `shift·f + shift/2 − length/2` and samples outside the signal are mirrored);
//! 2. per frame: subtract the mean (`remove_dc_offset`), pre-emphasis `x[i] −= k·x[i−1]` (and `x[0] −= k·x[0]`),
//!    a window (Povey: `(0.5 − 0.5·cos(2πi/(N−1)))^0.85`), zero padding to a power of two;
//! 3. the power spectrum `|X|²`, triangular filters equally spaced on the mel scale `1127·ln(1 + f/700)`
//!    between `low_freq` and `high_freq` (bins up to, not including, the Nyquist bin);
//! 4. `ln(max(energy, f32::EPSILON))`.
//!
//! Settings that differ between toolkits (`snip_edges`, `high_freq`, the scale of the samples) are
//! fields of [`FbankConfig`]. Arithmetic is `f64`; features are returned as `f32`.

use crate::fft::Fft;
use crate::{Error, Result};

/// The analysis window.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Window {
    /// Kaldi's default: a Hann window raised to the power 0.85.
    Povey,
    /// `0.5 − 0.5·cos(2πi/(N−1))`.
    Hann,
    /// `0.54 − 0.46·cos(2πi/(N−1))`.
    Hamming,
}

/// Filterbank settings; [`Default`] is Kaldi's (`snip_edges` true, `high_freq` = Nyquist) at 16 kHz
/// with 80 bins and samples used as given.
#[derive(Debug, Clone, PartialEq)]
pub struct FbankConfig {
    /// Samples per second.
    pub sample_rate: u32,
    /// Frame length (ms).
    pub frame_length_ms: f64,
    /// Frame shift (ms).
    pub frame_shift_ms: f64,
    /// Mel bins.
    pub num_bins: usize,
    /// Lowest filter edge (Hz).
    pub low_freq: f64,
    /// Highest filter edge (Hz); ≤ 0 means Nyquist + `high_freq` (lhotse uses −400).
    pub high_freq: f64,
    /// Pre-emphasis coefficient (0: none).
    pub preemph: f64,
    /// Subtract each frame's mean first.
    pub remove_dc_offset: bool,
    /// The window.
    pub window: Window,
    /// Only whole frames inside the signal (Kaldi's default) or centred frames with mirrored edges.
    pub snip_edges: bool,
    /// Samples are multiplied by this first (Kaldi reads 16-bit integers: 32768 for audio in [−1, 1)).
    pub input_scale: f64,
}

impl Default for FbankConfig {
    fn default() -> Self {
        Self {
            sample_rate: 16000,
            frame_length_ms: 25.0,
            frame_shift_ms: 10.0,
            num_bins: 80,
            low_freq: 20.0,
            high_freq: 0.0,
            preemph: 0.97,
            remove_dc_offset: true,
            window: Window::Povey,
            snip_edges: true,
            input_scale: 1.0,
        }
    }
}

/// Features: `frames × bins`, row-major.
#[derive(Debug, Clone, PartialEq)]
pub struct Features {
    /// Frames.
    pub frames: usize,
    /// Mel bins per frame.
    pub bins: usize,
    /// `frames · bins` log energies.
    pub data: Vec<f32>,
}

impl Features {
    /// Frame `t`.
    ///
    /// # Panics
    /// If `t >= frames`.
    pub fn frame(&self, t: usize) -> &[f32] {
        &self.data[t * self.bins..(t + 1) * self.bins]
    }
}

/// A filterbank with its window, FFT and filters computed once.
#[derive(Debug, Clone)]
pub struct Fbank {
    config: FbankConfig,
    length: usize,
    shift: usize,
    window: Vec<f64>,
    fft: Fft,
    /// Per bin: the first FFT bin it covers and its weights from there.
    filters: Vec<(usize, Vec<f64>)>,
}

/// The mel scale.
pub fn mel(hz: f64) -> f64 {
    1127.0 * (1.0 + hz / 700.0).ln()
}

impl Fbank {
    /// Builds the filterbank.
    ///
    /// # Errors
    /// [`Error::Config`] for a zero sample rate or bin count, a frame shorter than 2 samples, a
    /// shift of 0 samples, a non-finite or negative setting, or `low_freq`/`high_freq` that do
    /// not leave a band below Nyquist.
    pub fn new(config: FbankConfig) -> Result<Self> {
        let bad = |m: String| Err(Error::Config(m));
        let c = &config;
        let finite = [c.frame_length_ms, c.frame_shift_ms, c.low_freq, c.high_freq, c.preemph, c.input_scale].iter().all(|v| v.is_finite());
        if !finite || c.sample_rate == 0 || c.num_bins == 0 || c.low_freq < 0.0 || c.preemph < 0.0 {
            return bad(format!("invalid filterbank settings {c:?}"));
        }
        let rate = f64::from(c.sample_rate);
        let length = (rate * c.frame_length_ms / 1000.0).round() as usize;
        let shift = (rate * c.frame_shift_ms / 1000.0).round() as usize;
        if length < 2 || shift == 0 {
            return bad(format!("frames of {length} samples every {shift} samples"));
        }
        let nyquist = rate / 2.0;
        let high = if c.high_freq <= 0.0 { nyquist + c.high_freq } else { c.high_freq };
        if !(c.low_freq < high && high <= nyquist) {
            return bad(format!("mel band {} – {high} Hz is empty or above Nyquist ({nyquist} Hz)", c.low_freq));
        }
        let n = length.next_power_of_two();
        let a = 2.0 * std::f64::consts::PI / (length - 1) as f64;
        let window = (0..length)
            .map(|i| {
                let hann = 0.5 - 0.5 * (a * i as f64).cos();
                match c.window {
                    Window::Povey => hann.powf(0.85),
                    Window::Hann => hann,
                    Window::Hamming => 0.54 - 0.46 * (a * i as f64).cos(),
                }
            })
            .collect();
        let (lo, hi) = (mel(c.low_freq), mel(high));
        let delta = (hi - lo) / (c.num_bins + 1) as f64;
        let width = rate / n as f64;
        let filters = (0..c.num_bins)
            .map(|b| {
                let left = lo + b as f64 * delta;
                let (center, right) = (left + delta, left + 2.0 * delta);
                let w: Vec<(usize, f64)> = (0..n / 2)
                    .filter_map(|k| {
                        let m = mel(width * k as f64);
                        (m > left && m < right).then(|| (k, if m <= center { (m - left) / (center - left) } else { (right - m) / (right - center) }))
                    })
                    .collect();
                let first = w.first().map_or(0, |p| p.0);
                (first, w.into_iter().map(|p| p.1).collect())
            })
            .collect();
        Ok(Self { fft: Fft::new(n)?, config, length, shift, window, filters })
    }

    /// The settings.
    pub fn config(&self) -> &FbankConfig {
        &self.config
    }

    /// Samples per frame and per shift.
    pub fn frame_samples(&self) -> (usize, usize) {
        (self.length, self.shift)
    }

    /// Frames for `samples` samples.
    pub fn num_frames(&self, samples: usize) -> usize {
        if self.config.snip_edges {
            if samples < self.length { 0 } else { 1 + (samples - self.length) / self.shift }
        } else {
            (samples + self.shift / 2) / self.shift
        }
    }

    /// The filter weights of bin `b` as (first FFT bin, weights).
    ///
    /// # Panics
    /// If `b` is not a bin.
    pub fn filter(&self, b: usize) -> (usize, &[f64]) {
        let (first, w) = &self.filters[b];
        (*first, w)
    }

    /// Features of `samples` (at the configured sample rate).
    ///
    /// # Errors
    /// [`Error::Config`] if the audio is too short for one frame.
    pub fn compute(&self, samples: &[f32]) -> Result<Features> {
        let frames = self.num_frames(samples.len());
        if frames == 0 {
            return Err(Error::Config(format!("{} samples are too short for one frame of {}", samples.len(), self.length)));
        }
        let c = &self.config;
        let n = samples.len() as i64;
        let start = |f: usize| -> i64 {
            if c.snip_edges { (f * self.shift) as i64 } else { (f * self.shift + self.shift / 2) as i64 - (self.length / 2) as i64 }
        };
        let mut data = Vec::with_capacity(frames * c.num_bins);
        let mut x = vec![0.0f64; self.length];
        for f in 0..frames {
            let s0 = start(f);
            for (i, v) in x.iter_mut().enumerate() {
                let mut s = s0 + i as i64;
                // mirror at the edges (only without snip_edges)
                while s < 0 || s >= n {
                    s = if s < 0 { -s - 1 } else { 2 * n - 1 - s };
                }
                *v = f64::from(samples[s as usize]) * c.input_scale;
            }
            if c.remove_dc_offset {
                let mean = x.iter().sum::<f64>() / self.length as f64;
                x.iter_mut().for_each(|v| *v -= mean);
            }
            if c.preemph != 0.0 {
                for i in (1..self.length).rev() {
                    x[i] -= c.preemph * x[i - 1];
                }
                x[0] -= c.preemph * x[0];
            }
            x.iter_mut().zip(&self.window).for_each(|(v, w)| *v *= w);
            let power = self.fft.power_spectrum(&x);
            for (first, w) in &self.filters {
                let e: f64 = w.iter().zip(&power[*first..]).map(|(a, p)| a * p).sum();
                data.push(e.max(f64::from(f32::EPSILON)).ln() as f32);
            }
        }
        Ok(Features { frames, bins: c.num_bins, data })
    }
}
