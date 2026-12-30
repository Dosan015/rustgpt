//! `rustgpt eval` on the GPU: a [`rust_gpt::eval::Scorer`] over [`GpuModel::logits`].

use rust_gpt::eval::Scorer;

use crate::{GpuModel, Result};

/// Sequence lengths are padded up to a multiple of this (at most the block size), so that a
/// few activation shapes serve a whole evaluation and bf16 row counts stay multiples of 8.
pub const LENGTH_STEP: usize = 64;

/// [`Scorer`] for a [`GpuModel`]: the requests of one call run as one padded batch (as
/// `rust_gpt::eval::GptScorer` on the CPU), the log-softmax is taken on the host in `f64`.
#[derive(Debug)]
pub struct GpuScorer<'a> {
    model: &'a mut GpuModel,
}

impl<'a> GpuScorer<'a> {
    /// Scores with `model`, switched to evaluation mode (no dropout).
    pub fn new(model: &'a mut GpuModel) -> Self {
        model.set_training(false);
        Self { model }
    }
}

impl Scorer for GpuScorer<'_> {
    fn window(&self) -> usize {
        self.model.config().block_size
    }

    fn logprobs(&mut self, requests: &[(Vec<usize>, Vec<usize>)]) -> rust_gpt::Result<Vec<Vec<f64>>> {
        self.batch(requests).map_err(|e| rust_gpt::Error::Config(format!("GPU: {e}")))
    }
}

impl GpuScorer<'_> {
    fn batch(&mut self, requests: &[(Vec<usize>, Vec<usize>)]) -> Result<Vec<Vec<f64>>> {
        if requests.is_empty() {
            return Ok(Vec::new());
        }
        let block = self.model.config().block_size;
        let v = self.model.config().vocab_size;
        let inputs: Vec<Vec<usize>> = requests.iter().map(|(c, x)| c.iter().chain(&x[..x.len().saturating_sub(1)]).copied().collect()).collect();
        let longest = inputs.iter().map(Vec::len).max().unwrap_or(1).max(1);
        let t = longest.div_ceil(LENGTH_STEP).saturating_mul(LENGTH_STEP).min(block).max(longest);
        // padding after a sequence does not change its (causal) logits
        let ids: Vec<usize> = inputs.iter().flat_map(|s| s.iter().copied().chain(std::iter::repeat_n(0, t.saturating_sub(s.len())))).collect();
        let logits = self.model.logits(&ids, requests.len())?;
        Ok(requests
            .iter()
            .enumerate()
            .map(|(b, (c, x))| (0..x.len()).map(|j| log_softmax_at(&logits[(b * t + c.len() - 1 + j) * v..][..v], x[j])).collect())
            .collect())
    }
}

/// `log softmax(row)[i]` in f64 (as `rust_gpt::eval`).
fn log_softmax_at(row: &[f32], i: usize) -> f64 {
    let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
    let sum: f64 = row.iter().map(|&z| (z as f64 - max).exp()).sum();
    row[i] as f64 - max - sum.ln()
}
