use rust_math::Rng;

use crate::{Error, Result};

/// The target of a position that is not trained (see [`TokenDataset::with_mask`]); the
/// model's loss skips it ([`rust_grad::loss::cross_entropy_ignoring`]).
pub const IGNORE: usize = usize::MAX;

/// One training batch for next-token prediction: `targets` is `inputs` shifted by one
/// ([`IGNORE`] where the dataset's mask excludes the token). Both are row-major
/// `[batch_size, block_size]`.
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

/// A flat stream of token ids, optionally with a mask of the tokens to train on.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TokenDataset {
    tokens: Vec<usize>,
    mask: Option<Vec<bool>>,
    starts: Option<Vec<usize>>,
}

impl TokenDataset {
    /// Wraps a token stream; every token is a training target.
    pub fn new(tokens: Vec<usize>) -> Self {
        Self { tokens, mask: None, starts: None }
    }

    /// Wraps a token stream in which only tokens with `mask[i] == true` are training
    /// targets: the others still serve as inputs (context), but their targets are
    /// [`IGNORE`]. Used for chat fine-tuning, where only the assistant's replies are learnt.
    ///
    /// # Errors
    /// [`Error::Config`] if `mask` and `tokens` differ in length.
    pub fn with_mask(tokens: Vec<usize>, mask: Vec<bool>) -> Result<Self> {
        if mask.len() != tokens.len() {
            return Err(Error::Config(format!("{} mask entries for {} tokens", mask.len(), tokens.len())));
        }
        Ok(Self { tokens, mask: Some(mask), starts: None })
    }

    /// Makes [`TokenDataset::random_batch`] begin every window at one of `starts` (the first
    /// tokens of the documents) instead of anywhere. Chat fine-tuning needs this: a window
    /// cut out of the middle of a long reply would train the reply without its question.
    ///
    /// # Errors
    /// [`Error::Config`] if `starts` is empty, not strictly ascending, or reaches past the end.
    pub fn with_starts(self, starts: Vec<usize>) -> Result<Self> {
        if starts.is_empty() || starts.windows(2).any(|w| w[0] >= w[1]) || starts.last().is_some_and(|&s| s >= self.len()) {
            return Err(Error::Config(format!("window starts must be ascending positions below {}", self.len())));
        }
        Ok(Self { starts: Some(starts), ..self })
    }

    /// The window starts given to [`TokenDataset::with_starts`], if any.
    pub fn starts(&self) -> Option<&[usize]> {
        self.starts.as_deref()
    }

    /// The mask given to [`TokenDataset::with_mask`], if any.
    pub fn mask(&self) -> Option<&[bool]> {
        self.mask.as_deref()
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
    /// Each part keeps the window starts that lie in it.
    ///
    /// # Errors
    /// [`Error::Config`] unless `0 < fraction < 1`.
    pub fn split(&self, fraction: f64) -> Result<(Self, Self)> {
        if !(fraction > 0.0 && fraction < 1.0) {
            return Err(Error::Config(format!("split fraction must be in (0, 1), got {fraction}")));
        }
        let at = (self.len() as f64 * fraction).round() as usize;
        let part = |r: std::ops::Range<usize>| Self { tokens: self.tokens[r.clone()].to_vec(), mask: self.mask.as_ref().map(|m| m[r.clone()].to_vec()), starts: self.starts.as_ref().map(|s| s.iter().filter(|s| r.contains(s)).map(|s| s - r.start).collect()) };
        Ok((part(0..at), part(at..self.len())))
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
        let next = start + 1..start + block_size + 1;
        match &self.mask {
            None => batch.targets.extend_from_slice(&self.tokens[next]),
            Some(m) => batch.targets.extend(self.tokens[next.clone()].iter().zip(&m[next]).map(|(&t, &keep)| if keep { t } else { IGNORE })),
        }
    }

    /// Samples `batch_size` windows at uniformly random positions (with replacement), or at
    /// random [`TokenDataset::with_starts`] positions if the dataset has them.
    ///
    /// # Errors
    /// * [`Error::Config`] if a size is 0.
    /// * [`Error::Data`] if the dataset has `<= block_size` tokens, or no window start is
    ///   followed by that many.
    pub fn random_batch(&self, batch_size: usize, block_size: usize, rng: &mut Rng) -> Result<Batch> {
        let windows = self.check(batch_size, block_size)?;
        let mut batch = Batch { inputs: Vec::new(), targets: Vec::new(), batch_size, block_size };
        // starts are ascending: those with a whole window after them come first
        let starts = self.starts.as_ref().map(|s| &s[..s.partition_point(|&s| s < windows)]);
        if starts.is_some_and(<[usize]>::is_empty) {
            return Err(Error::Data(format!("no document is followed by {block_size} tokens")));
        }
        for _ in 0..batch_size {
            let start = match starts {
                None => rng.gen_range(windows)?,
                Some(s) => s[rng.gen_range(s.len())?],
            };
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
