use rust_math::Rng;

use crate::{Error, Result};

/// One training batch for next-token prediction: `targets` is `inputs` shifted by one.
/// Both are row-major `[batch_size, block_size]`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Batch {
    /// Input token ids.
    pub inputs: Vec<usize>,
    /// The next token after each input position.
    pub targets: Vec<usize>,
    /// Number of sequences.
    pub batch_size: usize,
    /// Sequence length.
    pub block_size: usize,
}

/// A flat stream of token ids.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TokenDataset {
    tokens: Vec<usize>,
}

impl TokenDataset {
    /// Wraps a token stream.
    pub fn new(tokens: Vec<usize>) -> Self {
        Self { tokens }
    }

    /// Number of tokens.
    pub fn len(&self) -> usize {
        self.tokens.len()
    }

    /// Returns `true` if there are no tokens.
    pub fn is_empty(&self) -> bool {
        self.tokens.is_empty()
    }

    /// The token stream.
    pub fn tokens(&self) -> &[usize] {
        &self.tokens
    }

    /// Splits into `(first, rest)` at `fraction` of the tokens (e.g. 0.9 for train/validation).
    ///
    /// # Errors
    /// [`Error::Config`] unless `0 < fraction < 1`.
    pub fn split(&self, fraction: f64) -> Result<(Self, Self)> {
        if !(fraction > 0.0 && fraction < 1.0) {
            return Err(Error::Config(format!("split fraction must be in (0, 1), got {fraction}")));
        }
        let at = (self.len() as f64 * fraction).round() as usize;
        Ok((Self::new(self.tokens[..at].to_vec()), Self::new(self.tokens[at..].to_vec())))
    }

    fn check(&self, batch_size: usize, block_size: usize) -> Result<usize> {
        if batch_size == 0 || block_size == 0 {
            return Err(Error::Config("batch_size and block_size must be > 0".into()));
        }
        // a window needs block_size inputs plus one more token for the last target
        let windows = self.len().saturating_sub(block_size);
        if windows == 0 {
            return Err(Error::Data(format!(
                "{} tokens are not enough for block_size {block_size}",
                self.len()
            )));
        }
        Ok(windows)
    }

    fn window(&self, start: usize, block_size: usize, batch: &mut Batch) {
        batch.inputs.extend_from_slice(&self.tokens[start..start + block_size]);
        batch.targets.extend_from_slice(&self.tokens[start + 1..start + block_size + 1]);
    }

    /// Samples `batch_size` windows at uniformly random positions (with replacement).
    ///
    /// # Errors
    /// * [`Error::Config`] if a size is 0.
    /// * [`Error::Data`] if the dataset has `<= block_size` tokens.
    pub fn random_batch(&self, batch_size: usize, block_size: usize, rng: &mut Rng) -> Result<Batch> {
        let windows = self.check(batch_size, block_size)?;
        let mut batch = Batch { inputs: Vec::new(), targets: Vec::new(), batch_size, block_size };
        for _ in 0..batch_size {
            let start = rng.gen_range(windows)?;
            self.window(start, block_size, &mut batch);
        }
        Ok(batch)
    }

    /// One epoch of non-overlapping windows (`0, block, 2·block, …`), grouped into
    /// batches; shuffled if `rng` is given. A final incomplete batch is dropped.
    ///
    /// # Errors
    /// * [`Error::Config`] if a size is 0.
    /// * [`Error::Data`] if there are fewer windows than `batch_size`.
    pub fn epoch(&self, batch_size: usize, block_size: usize, rng: Option<&mut Rng>) -> Result<Vec<Batch>> {
        let windows = self.check(batch_size, block_size)?;
        let mut starts: Vec<usize> = (0..windows).step_by(block_size).collect();
        if starts.len() < batch_size {
            return Err(Error::Data(format!(
                "only {} windows of {block_size} tokens, fewer than batch_size {batch_size}",
                starts.len()
            )));
        }
        if let Some(rng) = rng {
            rng.shuffle(&mut starts);
        }
        Ok(starts
            .chunks_exact(batch_size)
            .map(|group| {
                let mut batch = Batch { inputs: Vec::new(), targets: Vec::new(), batch_size, block_size };
                for &s in group {
                    self.window(s, block_size, &mut batch);
                }
                batch
            })
            .collect())
    }
}
