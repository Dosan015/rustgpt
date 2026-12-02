//! Deterministic random numbers and weight initialisation.
//!
//! [`Rng`] is xoshiro256** seeded through SplitMix64. The same seed always yields
//! the same stream on every platform, so training runs are reproducible. The
//! exact stream is pinned by a regression test; changing it is a breaking change.

use crate::error::{MathError, Result};
use crate::numeric::Float;

/// Pseudo-random number generator (xoshiro256**). Not cryptographically secure.
#[derive(Debug, Clone)]
pub struct Rng {
    state: [u64; 4],
    spare_normal: Option<f64>,
}

/// A snapshot of an [`Rng`], for saving and restoring its position in the stream.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RngState {
    /// The xoshiro256** state words (not all zero).
    pub words: [u64; 4],
    /// The second Box–Muller sample, if one is pending.
    pub spare_normal: Option<f64>,
}

impl Default for Rng {
    /// Creates a generator with seed 42.
    fn default() -> Self {
        Self::new(42)
    }
}

impl Rng {
    /// Creates a generator from a seed. Any `u64`, including 0, is a valid seed.
    pub fn new(seed: u64) -> Self {
        let mut sm = seed;
        let mut next = || {
            sm = sm.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = sm;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        };
        Self { state: [next(), next(), next(), next()], spare_normal: None }
    }

    /// Returns a snapshot from which [`Rng::from_state`] continues the same stream.
    pub fn state(&self) -> RngState {
        RngState { words: self.state, spare_normal: self.spare_normal }
    }

    /// Creates a generator that continues the stream at `state`.
    ///
    /// # Errors
    /// [`MathError::InvalidArgument`] if all words are zero (the generator would be stuck)
    /// or the pending sample is not finite.
    pub fn from_state(state: RngState) -> Result<Self> {
        if state.words == [0; 4] || state.spare_normal.is_some_and(|z| !z.is_finite()) {
            return Err(invalid("invalid random generator state".into()));
        }
        Ok(Self { state: state.words, spare_normal: state.spare_normal })
    }

    /// Returns the next 64 random bits.
    pub fn next_u64(&mut self) -> u64 {
        let s = &mut self.state;
        let result = s[1].wrapping_mul(5).rotate_left(7).wrapping_mul(9);
        let t = s[1] << 17;
        s[2] ^= s[0];
        s[3] ^= s[1];
        s[1] ^= s[2];
        s[0] ^= s[3];
        s[2] ^= t;
        s[3] = s[3].rotate_left(45);
        result
    }

    /// Returns a uniform `f64` in `[0, 1)` with 53 random bits.
    pub fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0 / (1u64 << 53) as f64)
    }

    /// Returns a uniform integer in `[0, n)` (Lemire's multiply-shift, bias < 2⁻⁶⁴·n).
    ///
    /// # Errors
    /// [`MathError::InvalidArgument`] if `n == 0`.
    pub fn gen_range(&mut self, n: usize) -> Result<usize> {
        if n == 0 {
            return Err(invalid("gen_range: n must be > 0".into()));
        }
        Ok(self.below(n))
    }

    fn below(&mut self, n: usize) -> usize {
        ((self.next_u64() as u128 * n as u128) >> 64) as usize
    }

    /// Shuffles `items` in place (Fisher–Yates). Every permutation is equally likely.
    pub fn shuffle<E>(&mut self, items: &mut [E]) {
        for i in (1..items.len()).rev() {
            let j = self.below(i + 1);
            items.swap(i, j);
        }
    }

    /// Returns a uniform sample in `[low, high)`; returns `low` when `low == high`.
    ///
    /// # Errors
    /// [`MathError::InvalidArgument`] if a bound is not finite or `low > high`.
    pub fn uniform<T: Float>(&mut self, low: T, high: T) -> Result<T> {
        let sampler = Uniform::new(low, high)?;
        Ok(sampler.sample(self))
    }

    /// Returns a sample from the normal distribution `N(mean, std²)` (Box–Muller).
    ///
    /// # Errors
    /// [`MathError::InvalidArgument`] if `mean` or `std` is not finite or `std < 0`.
    pub fn normal<T: Float>(&mut self, mean: T, std: T) -> Result<T> {
        let sampler = Normal::new(mean, std)?;
        Ok(sampler.sample(self))
    }

    fn standard_normal(&mut self) -> f64 {
        if let Some(z) = self.spare_normal.take() {
            return z;
        }
        // u1 ∈ (0, 1] so that ln(u1) is finite.
        let u1 = 1.0 - self.next_f64();
        let u2 = self.next_f64();
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = std::f64::consts::TAU * u2;
        self.spare_normal = Some(r * theta.sin());
        r * theta.cos()
    }
}

fn invalid(reason: String) -> MathError {
    MathError::InvalidArgument { reason }
}

fn finite<T: Float>(x: T) -> bool {
    let x = x.to_f64();
    x.is_finite()
}

/// Validated uniform distribution on `[low, high)`. Validate once, sample many times.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Uniform {
    low: f64,
    high: f64,
}

impl Uniform {
    pub(crate) fn new<T: Float>(low: T, high: T) -> Result<Self> {
        if !finite(low) || !finite(high) || low > high {
            return Err(invalid(format!("uniform: need finite low <= high, got [{low}, {high})")));
        }
        Ok(Self { low: low.to_f64(), high: high.to_f64() })
    }

    pub(crate) fn sample<T: Float>(self, rng: &mut Rng) -> T {
        if self.low == self.high {
            return T::from_f64(self.low);
        }
        let high = T::from_f64(self.high);
        loop {
            // Rounding to `T` can land exactly on `high`; resample in that (rare) case.
            let x = T::from_f64(self.low + (self.high - self.low) * rng.next_f64());
            if x < high {
                return x;
            }
        }
    }
}

/// Validated normal distribution `N(mean, std²)`.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Normal {
    mean: f64,
    std: f64,
}

impl Normal {
    pub(crate) fn new<T: Float>(mean: T, std: T) -> Result<Self> {
        if !finite(mean) || !finite(std) || std < T::ZERO {
            return Err(invalid(format!("normal: need finite mean and std >= 0, got N({mean}, {std}²)")));
        }
        Ok(Self { mean: mean.to_f64(), std: std.to_f64() })
    }

    pub(crate) fn sample<T: Float>(self, rng: &mut Rng) -> T {
        T::from_f64(self.mean + self.std * rng.standard_normal())
    }
}

/// Fills a new vector of `n` samples.
pub(crate) fn fill<T: Float>(n: usize, mut sample: impl FnMut() -> T) -> Vec<T> {
    (0..n).map(|_| sample()).collect()
}

/// Xavier/Glorot uniform bound `sqrt(6 / (fan_in + fan_out))`: weights drawn from
/// `U(-b, b)` keep activation variance roughly constant through `tanh`/linear layers.
///
/// # Errors
/// [`MathError::InvalidArgument`] if `fan_in + fan_out == 0`.
pub fn xavier_bound<T: Float>(fan_in: usize, fan_out: usize) -> Result<T> {
    if fan_in + fan_out == 0 {
        return Err(invalid("xavier_bound: fan_in + fan_out must be > 0".into()));
    }
    Ok(T::from_f64((6.0 / (fan_in + fan_out) as f64).sqrt()))
}

/// Kaiming/He normal standard deviation `sqrt(2 / fan_in)`, suited to ReLU/GELU layers.
///
/// # Errors
/// [`MathError::InvalidArgument`] if `fan_in == 0`.
pub fn kaiming_std<T: Float>(fan_in: usize) -> Result<T> {
    if fan_in == 0 {
        return Err(invalid("kaiming_std: fan_in must be > 0".into()));
    }
    Ok(T::from_f64((2.0 / fan_in as f64).sqrt()))
}
