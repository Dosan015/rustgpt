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
    /// # Errors
    /// As [`Sampler::validate`]; [`Error::Config`] for empty or NaN logits.
    pub fn probabilities<T: Float>(&self, logits: &[T]) -> Result<Vec<f64>> {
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
        let probs = self.probabilities(logits)?;
        let mut r = rng.next_f64();
        let mut last = 0;
        for (i, &p) in probs.iter().enumerate() {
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
