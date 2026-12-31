//! Choosing the next token from logits (stage 18).

use rust_math::{Float, Rng};

use crate::{Error, Result};

/// Decoding strategy. Filters combine: temperature scales the logits, then
/// top-k keeps the `k` most likely tokens, then top-p keeps the smallest set whose
/// probability mass reaches `p`; one token is drawn from what remains.
///
/// `temperature == 0` is greedy decoding (argmax; the filters do not matter).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Sampler {
    /// Softmax temperature: `< 1` sharpens, `> 1` flattens, `0` is greedy.
    pub temperature: f64,
    /// Keep only the `k` highest logits.
    pub top_k: Option<usize>,
    /// Nucleus sampling: keep the smallest prefix with cumulative probability `≥ p`.
    pub top_p: Option<f64>,
}

impl Default for Sampler {
    /// Plain sampling at temperature 1.
    fn default() -> Self {
        Self::temperature(1.0)
    }
}

impl Sampler {
    /// Always picks the most likely token.
    pub fn greedy() -> Self {
        Self { temperature: 0.0, top_k: None, top_p: None }
    }

    /// Samples from `softmax(logits / t)`.
    pub fn temperature(t: f64) -> Self {
        Self { temperature: t, top_k: None, top_p: None }
    }

    /// Samples among the `k` most likely tokens.
    pub fn top_k(k: usize, temperature: f64) -> Self {
        Self { temperature, top_k: Some(k), top_p: None }
    }

    /// Nucleus sampling with mass `p`.
    pub fn top_p(p: f64, temperature: f64) -> Self {
        Self { temperature, top_k: None, top_p: Some(p) }
    }

    /// Checks the parameters.
    ///
    /// # Errors
    /// [`Error::Config`] unless `temperature ≥ 0` (finite), `top_k ≥ 1`, `0 < top_p ≤ 1`.
    pub fn validate(&self) -> Result<()> {
        if !(self.temperature.is_finite() && self.temperature >= 0.0) {
            return Err(Error::Config(format!("temperature must be >= 0, got {}", self.temperature)));
        }
        if self.top_k == Some(0) {
            return Err(Error::Config("top_k must be >= 1".into()));
        }
        if let Some(p) = self.top_p {
            if !(p > 0.0 && p <= 1.0) {
                return Err(Error::Config(format!("top_p must be in (0, 1], got {p}")));
            }
        }
        Ok(())
    }

    /// Returns the probabilities the sampler would draw from (zero for filtered-out tokens).
    ///
    /// Bit for bit [`Sampler::probabilities_reference`], without sorting the whole
    /// vocabulary: see [`Sampler::sample`].
    ///
    /// # Errors
    /// As [`Sampler::validate`]; [`Error::Config`] for empty or NaN logits.
    pub fn probabilities<T: Float>(&self, logits: &[T]) -> Result<Vec<f64>> {
        let mut probs = vec![0.0; logits.len()];
        for (i, p) in self.kept(logits)? {
            probs[i] = p;
        }
        Ok(probs)
    }

    /// The tokens with their probabilities, by ascending id: exactly the non-zero entries of
    /// [`Sampler::probabilities_reference`] (and any it computes as zero), in less time.
    ///
    /// Candidates are sorted by descending logit (ties: lower id first), and the reference
    /// sums their weights `exp((l − max)/T)` in that order, starting from the largest, 1.
    /// A weight below 2⁻⁵³ (logit more than 40·T below the largest) is under half an ulp of
    /// any sum ≥ 1, so adding it changes nothing: only the logits within 40·T of the largest
    /// are sorted, the rest keep their weights unsorted. Top-p ends among the sorted ones
    /// unless its mass is not reached there; then the reference itself runs.
    fn kept<T: Float>(&self, logits: &[T]) -> Result<Vec<(usize, f64)>> {
        self.validate()?;
        if logits.is_empty() {
            return Err(Error::Config("no logits to sample from".into()));
        }
        let x = |i: usize| logits[i].to_f64();
        if logits.iter().any(|v| v.to_f64().is_nan()) {
            return Err(Error::Config("logits contain NaN".into()));
        }
        let n = logits.len();
        if self.temperature == 0.0 {
            let best = (0..n).fold(0, |b, i| if x(i) > x(b) { i } else { b });
            return Ok(vec![(best, 1.0)]);
        }
        // descending logit (f64::total_cmp), then ascending id: the reference's order
        let key = |&i: &usize| {
            let b = x(i).to_bits() as i64;
            (std::cmp::Reverse(b ^ ((((b >> 63) as u64) >> 1) as i64)), i)
        };
        let max = (0..n).map(x).fold(f64::NEG_INFINITY, f64::max);
        let cut = max - 40.0 * self.temperature;
        let (mut head, mut tail): (Vec<usize>, Vec<usize>) = (0..n).partition(|&i| x(i) >= cut);
        if let Some(k) = self.top_k.filter(|&k| k < n) {
            if k <= head.len() {
                if k < head.len() {
                    head.select_nth_unstable_by_key(k - 1, key);
                    head.truncate(k);
                }
                tail.clear();
            } else {
                let rest = k - head.len();
                if rest < tail.len() {
                    tail.select_nth_unstable_by_key(rest - 1, key);
                    tail.truncate(rest);
                }
            }
        }
        sort_descending(&mut head, &x);
        let top = x(head[0]);
        let weight = |i: usize| ((x(i) - top) / self.temperature).exp();
        let weights: Vec<f64> = head.iter().map(|&i| weight(i)).collect();
        let total: f64 = weights.iter().sum();
        let mut kept: Vec<(usize, f64)> = match self.top_p {
            Some(p) => {
                let mut mass = 0.0;
                let Some(end) = weights.iter().position(|w| {
                    mass += w / total;
                    mass >= p
                }) else {
                    let probs = self.probabilities_reference(logits)?;
                    return Ok(probs.into_iter().enumerate().filter(|&(_, p)| p != 0.0).collect());
                };
                let kept_total: f64 = weights[..=end].iter().sum();
                head[..=end].iter().zip(&weights).map(|(&i, &w)| (i, w / kept_total)).collect()
            }
            None => head.iter().zip(&weights).map(|(&i, &w)| (i, w / total)).chain(tail.iter().map(|&i| (i, weight(i) / total))).collect(),
        };
        kept.sort_unstable_by_key(|&(i, _)| i);
        Ok(kept)
    }

    /// [`Sampler::probabilities`] the straightforward way (every logit copied to `f64`, all
    /// candidates sorted): the reference its faster path must equal bit for bit.
    ///
    /// # Errors
    /// As [`Sampler::validate`]; [`Error::Config`] for empty or NaN logits.
    pub fn probabilities_reference<T: Float>(&self, logits: &[T]) -> Result<Vec<f64>> {
        self.validate()?;
        if logits.is_empty() {
            return Err(Error::Config("no logits to sample from".into()));
        }
        let logits: Vec<f64> = logits.iter().map(|x| x.to_f64()).collect();
        if logits.iter().any(|x| x.is_nan()) {
            return Err(Error::Config("logits contain NaN".into()));
        }
        let mut probs = vec![0.0; logits.len()];
        if self.temperature == 0.0 {
            let best = (0..logits.len()).fold(0, |b, i| if logits[i] > logits[b] { i } else { b });
            probs[best] = 1.0;
            return Ok(probs);
        }
        // candidates by descending logit; ties keep the lower id first
        let mut order: Vec<usize> = (0..logits.len()).collect();
        let by_logit = |a: &usize, b: &usize| logits[*b].total_cmp(&logits[*a]).then(a.cmp(b));
        if let Some(k) = self.top_k.filter(|&k| k < order.len()) {
            // a total order, so the kept set is the same as after a full sort
            order.select_nth_unstable_by(k - 1, by_logit);
            order.truncate(k);
        }
        order.sort_unstable_by(by_logit);
        let max = logits[order[0]];
        let weights: Vec<f64> = order.iter().map(|&i| ((logits[i] - max) / self.temperature).exp()).collect();
        let total: f64 = weights.iter().sum();
        let mut keep = order.len();
        if let Some(p) = self.top_p {
            let mut mass = 0.0;
            keep = weights.iter().position(|w| {
                mass += w / total;
                mass >= p
            }).map_or(order.len(), |i| i + 1);
        }
        let kept_total: f64 = weights[..keep].iter().sum();
        for (&i, &w) in order[..keep].iter().zip(&weights) {
            probs[i] = w / kept_total;
        }
        Ok(probs)
    }

    /// Draws a token id from `logits`.
    ///
    /// # Errors
    /// As [`Sampler::probabilities`].
    pub fn sample<T: Float>(&self, logits: &[T], rng: &mut Rng) -> Result<usize> {
        // the reference walks all ids in order; only the kept ones have p > 0
        let kept = self.kept(logits)?;
        let mut r = rng.next_f64();
        let mut last = 0;
        for &(i, p) in &kept {
            if p > 0.0 {
                last = i;
                if r < p {
                    return Ok(i);
                }
                r -= p;
            }
        }
        Ok(last) // rounding left a sliver of mass: take the last kept token
    }
}

/// Penalties against repeating tokens of the text generated so far, applied to the logits
/// before the [`Sampler`] (the rules of `rust-llm`'s `generation` module):
///
/// * `repetition` (CTRL's and transformers' rule; 1 = none): every distinct token among the
///   last `window` generated tokens has a positive logit divided by it, any other multiplied;
/// * `presence` (OpenAI's and vLLM's; 0 = none, negative favours repeats): subtracted from the
///   logit of every distinct generated token.
///
/// Each token is penalised once however often it occurs; ids outside the logits are ignored
/// and a logit of −∞ stays −∞.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Penalties {
    /// Repetition penalty, `> 0` (1 = none).
    pub repetition: f64,
    /// How many of the latest generated tokens the repetition penalty looks at, `≥ 1`.
    pub window: usize,
    /// Presence penalty, finite (0 = none).
    pub presence: f64,
}

impl Default for Penalties {
    /// No penalty (repetition 1 over 256 tokens, presence 0).
    fn default() -> Self {
        Self::NONE
    }
}

impl Penalties {
    /// No penalty.
    pub const NONE: Penalties = Penalties { repetition: 1.0, window: 256, presence: 0.0 };

    /// Whether the penalties leave every logit unchanged.
    pub fn is_none(&self) -> bool {
        self.repetition == 1.0 && self.presence == 0.0
    }

    /// Checks the parameters.
    ///
    /// # Errors
    /// [`Error::Config`] unless `repetition > 0` (finite), `window ≥ 1` and `presence` is finite.
    pub fn validate(&self) -> Result<()> {
        if !(self.repetition.is_finite() && self.repetition > 0.0) {
            return Err(Error::Config(format!("repetition penalty must be > 0, got {}", self.repetition)));
        }
        if self.window == 0 {
            return Err(Error::Config("repetition window must be >= 1".into()));
        }
        if !self.presence.is_finite() {
            return Err(Error::Config(format!("presence penalty must be finite, got {}", self.presence)));
        }
        Ok(())
    }

    /// Applies the penalties to `logits` for the tokens `generated` so far (oldest first).
    pub fn apply<T: Float>(&self, logits: &mut [T], generated: &[usize]) {
        if self.repetition != 1.0 {
            let p = T::from_f64(self.repetition);
            for id in distinct(&generated[generated.len().saturating_sub(self.window)..]) {
                if let Some(l) = logits.get_mut(id) {
                    *l = if *l > T::ZERO { *l / p } else { *l * p };
                }
            }
        }
        if self.presence != 0.0 {
            let p = T::from_f64(self.presence);
            for id in distinct(generated) {
                if let Some(l) = logits.get_mut(id) {
                    *l = *l - p;
                }
            }
        }
    }
}

/// The distinct ids of `ids`, ascending.
fn distinct(ids: &[usize]) -> Vec<usize> {
    let mut v = ids.to_vec();
    v.sort_unstable();
    v.dedup();
    v
}


/// Sorts `ids` by descending `x(id)` (`f64::total_cmp`), ties by ascending id: the order of
/// the reference. When every value has zero in the low 29 bits of its `f64` bits (always for
/// `f32` values widened to `f64`) and the ids fit in 29 bits, the ordered key without those
/// bits (in it they depend only on the sign, which it keeps) and the id are packed into one
/// `u64`, and plain integers are sorted: on the phone 150 000 Qwen3 logits took ≈ 6 ms
/// instead of ≈ 23 ms through a key closure (an LSD radix sort was no faster there).
fn sort_descending(ids: &mut [usize], x: &impl Fn(usize) -> f64) {
    // ascending in this key = descending in f64::total_cmp
    let key = |i: usize| {
        let b = x(i).to_bits() as i64;
        !((b ^ ((((b >> 63) as u64) >> 1) as i64)) as u64 ^ (1 << 63))
    };
    const LOW: u32 = 29;
    let mask = (1u64 << LOW) - 1;
    if ids.iter().all(|&i| i as u64 <= mask && x(i).to_bits() & mask == 0) {
        let mut packed: Vec<u64> = ids.iter().map(|&i| (key(i) & !mask) | i as u64).collect();
        packed.sort_unstable(); // packed values are distinct: unstable is exact
        for (id, p) in ids.iter_mut().zip(&packed) {
            *id = (p & mask) as usize;
        }
    } else {
        ids.sort_unstable_by_key(|&i| (key(i), i));
    }
}
