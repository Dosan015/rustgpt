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

/// A flat stream of token ids, optionally with a mask of the tokens to train on and a
/// replay stream mixed into its batches (see [`TokenDataset::with_replay`]).
#[derive(Debug, Clone, PartialEq)]
pub struct TokenDataset {
    tokens: Vec<usize>,
    mask: Option<Vec<bool>>,
    starts: Option<Vec<usize>>,
    replay: Option<Replay>,
}

/// Plain text replayed during fine-tuning: every token a target, windows anywhere.
#[derive(Debug, Clone, PartialEq)]
struct Replay {
    tokens: Vec<usize>,
    ratio: f64,
}

impl TokenDataset {
    /// Wraps a token stream; every token is a training target.
    pub fn new(tokens: Vec<usize>) -> Self {
        Self { tokens, mask: None, starts: None, replay: None }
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
        Ok(Self { tokens, mask: Some(mask), starts: None, replay: None })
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

    /// Mixes windows of a plain token stream (e.g. the base model's pre-training corpus) into
    /// [`TokenDataset::random_batch`]: each window comes from `tokens` with probability
    /// `ratio` (every token a target, at a uniformly random position), else from this
    /// dataset as before. Fine-tuning uses it so the model keeps its base knowledge.
    /// [`TokenDataset::split`] gives the replay to the first (training) part only.
    ///
    /// # Errors
    /// [`Error::Config`] unless `0 < ratio < 1` and `tokens` is non-empty.
    pub fn with_replay(self, tokens: Vec<usize>, ratio: f64) -> Result<Self> {
        if !(ratio > 0.0 && ratio < 1.0) {
            return Err(Error::Config(format!("replay ratio must be in (0, 1), got {ratio}")));
        }
        if tokens.is_empty() {
            return Err(Error::Config("the replay text has no tokens".into()));
        }
        Ok(Self { replay: Some(Replay { tokens, ratio }), ..self })
    }

    /// The replay stream and its ratio given to [`TokenDataset::with_replay`], if any.
    pub fn replay(&self) -> Option<(&[usize], f64)> {
        self.replay.as_ref().map(|r| (&r.tokens[..], r.ratio))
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
    /// Each part keeps the window starts that lie in it; only the first keeps the replay.
    ///
    /// # Errors
    /// [`Error::Config`] unless `0 < fraction < 1`.
    pub fn split(&self, fraction: f64) -> Result<(Self, Self)> {
        if !(fraction > 0.0 && fraction < 1.0) {
            return Err(Error::Config(format!("split fraction must be in (0, 1), got {fraction}")));
        }
        let at = (self.len() as f64 * fraction).round() as usize;
        let part = |r: std::ops::Range<usize>| Self { tokens: self.tokens[r.clone()].to_vec(), mask: self.mask.as_ref().map(|m| m[r.clone()].to_vec()), starts: self.starts.as_ref().map(|s| s.iter().filter(|s| r.contains(s)).map(|s| s - r.start).collect()), replay: None };
        let first = Self { replay: self.replay.clone(), ..part(0..at) };
        Ok((first, part(at..self.len())))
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
    /// random [`TokenDataset::with_starts`] positions if the dataset has them. With a
    /// [`TokenDataset::with_replay`] stream, each window first draws whether it comes from the
    /// replay (`next_f64() < ratio`); without one the random draws are as before.
    ///
    /// # Errors
    /// * [`Error::Config`] if a size is 0.
    /// * [`Error::Data`] if the dataset (or the replay) has `<= block_size` tokens, or no
    ///   window start is followed by that many.
    pub fn random_batch(&self, batch_size: usize, block_size: usize, rng: &mut Rng) -> Result<Batch> {
        let windows = self.check(batch_size, block_size)?;
        let mut batch = Batch { inputs: Vec::new(), targets: Vec::new(), batch_size, block_size };
        // starts are ascending: those with a whole window after them come first
        let starts = self.starts.as_ref().map(|s| &s[..s.partition_point(|&s| s < windows)]);
        if starts.is_some_and(<[usize]>::is_empty) {
            return Err(Error::Data(format!("no document is followed by {block_size} tokens")));
        }
        let replay = match &self.replay {
            Some(r) if r.tokens.len() <= block_size => {
                return Err(Error::Data(format!("{} replay tokens are not enough for block_size {block_size}", r.tokens.len())));
            }
            r => r.as_ref().map(|r| (r, r.tokens.len() - block_size)),
        };
        for _ in 0..batch_size {
            if let Some((r, replay_windows)) = replay {
                if rng.next_f64() < r.ratio {
                    let start = rng.gen_range(replay_windows)?;
                    batch.inputs.extend_from_slice(&r.tokens[start..start + block_size]);
                    batch.targets.extend_from_slice(&r.tokens[start + 1..start + block_size + 1]);
                    continue;
                }
            }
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
