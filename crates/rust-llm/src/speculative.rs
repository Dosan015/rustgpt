//! Speculative decoding: a [`Drafter`] proposes the next few tokens, and the model checks the
//! whole draft in one call ([`Engine::forward_all`]). Drafts come from the context
//! ([`PromptLookup`]: when the last few tokens occurred earlier, the tokens that followed
//! them) or from a smaller model with the same tokenizer ([`ModelDraft`]: its greedy choices).
//!
//! Each row of that call is sampled exactly as plain decoding would sample it (same
//! penalties, same random draws in the same order); a draft token is kept only if it equals
//! the sampled token. The first mismatch ends the step with the sampled token, and the cache
//! is cut back to the tokens whose logits were used. So the output is the output of plain
//! decoding whenever the verifying call gives each row the logits of one token at a time:
//! on `Q8` weights with at most 12 tokens per call, on `Q4` with at most 24, on `aarch64` always (see
//! [`Matrix::matmul`](crate::qwen3::Matrix::matmul)). For a deterministic draft this
//! keeps a draft token with probability `p(token)`, which is what rejection sampling would
//! give, so nothing is lost by sampling first.
//!
//! The checked model's cache must go back exactly to any length, so models with DeltaNet
//! layers (Qwen3.5) cannot be checked this way (a draft model may have them).

use std::time::{Duration, Instant};

use crate::session::{Engine, Finish};
use crate::{Error, Result};

/// Proposes draft tokens.
pub trait Drafter {
    /// Writes into `out` (cleared first) at most `limit` tokens that may follow `history`
    /// (the checked model's context, ending with the token about to be run).
    ///
    /// # Errors
    /// Errors of a draft model.
    fn propose(&mut self, history: &[u32], limit: usize, out: &mut Vec<u32>) -> Result<()>;
}

/// Most draft tokens: with the token before them a verifying call has at most 12 tokens,
/// which `Q8` weights compute with the bits of one token at a time.
pub const MAX_DRAFT: usize = 11;

/// Proposes drafts from earlier occurrences of the context's last tokens.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PromptLookup {
    /// Most draft tokens per step (1 ..= [`MAX_DRAFT`]).
    pub draft: usize,
    /// Longest suffix looked up first.
    pub max_ngram: usize,
    /// Shortest suffix that may still give a draft.
    pub min_ngram: usize,
}

impl PromptLookup {
    /// Drafts of up to `draft` tokens, after suffixes of 3 down to 2 tokens.
    pub fn new(draft: usize) -> Self {
        Self { draft, max_ngram: 3, min_ngram: 2 }
    }

    /// Checks the settings.
    ///
    /// # Errors
    /// [`Error::Config`] if `draft` is 0 or above [`MAX_DRAFT`], or the n-gram lengths are
    /// 0 or out of order.
    pub fn validate(&self) -> Result<()> {
        if self.draft == 0 || self.draft > MAX_DRAFT {
            return Err(Error::Config(format!("a draft must have 1 to {MAX_DRAFT} tokens, not {}", self.draft)));
        }
        if self.min_ngram == 0 || self.min_ngram > self.max_ngram {
            return Err(Error::Config(format!("invalid n-gram lengths {} ..= {}", self.min_ngram, self.max_ngram)));
        }
        Ok(())
    }

    /// Writes into `out` (cleared first) at most `limit` tokens that followed the latest
    /// earlier occurrence of the longest suffix of `history` (from `max_ngram` down to
    /// `min_ngram` tokens) that occurred before; nothing if none did.
    pub fn propose(&self, history: &[u32], limit: usize, out: &mut Vec<u32>) {
        out.clear();
        let limit = limit.min(self.draft);
        if limit == 0 {
            return;
        }
        let len = history.len();
        for n in (self.min_ngram..=self.max_ngram.min(len.saturating_sub(1))).rev() {
            let suffix = &history[len - n..];
            // Latest start `s < len − n` with history[s..s + n] == suffix: its continuation
            // starts at s + n < len.
            if let Some(s) = (0..len - n).rev().find(|&s| &history[s..s + n] == suffix) {
                let from = s + n;
                out.extend_from_slice(&history[from..(from + limit).min(len)]);
                return;
            }
        }
    }
}

impl Drafter for PromptLookup {
    fn propose(&mut self, history: &[u32], limit: usize, out: &mut Vec<u32>) -> Result<()> {
        PromptLookup::propose(self, history, limit, out);
        Ok(())
    }
}

/// Drafts from a smaller model with the same tokenizer: its greedy choices after the checked
/// model's context. Its own cache follows that context: the part they share is kept (a cache
/// that cannot go back exactly, as DeltaNet's, is fed again from where it could).
pub struct ModelDraft<'m> {
    engine: Box<dyn Engine + 'm>,
    /// The tokens in `engine`'s cache.
    cached: Vec<u32>,
    /// Most draft tokens per step.
    draft: usize,
    /// Tokens that may be drafted (`logits[..vocab]`).
    vocab: usize,
}

impl<'m> ModelDraft<'m> {
    /// Drafts of up to `draft` tokens (1 ..= [`MAX_DRAFT`]) of the first `vocab` token ids from
    /// `engine`, whose cache must be empty.
    ///
    /// # Errors
    /// [`Error::Config`] for a draft length outside 1 ..= [`MAX_DRAFT`] or `vocab = 0`.
    pub fn new(engine: Box<dyn Engine + 'm>, draft: usize, vocab: usize) -> Result<Self> {
        PromptLookup::new(draft).validate()?;
        if vocab == 0 {
            return Err(Error::Config("a draft model needs a vocabulary".into()));
        }
        Ok(Self { engine, cached: Vec::new(), draft, vocab })
    }
}

impl Drafter for ModelDraft<'_> {
    fn propose(&mut self, history: &[u32], limit: usize, out: &mut Vec<u32>) -> Result<()> {
        out.clear();
        let limit = limit.min(self.draft);
        if limit == 0 || history.is_empty() {
            return Ok(());
        }
        // Keep the shared part (at least the last token runs again: its logits are needed).
        let common = history.iter().zip(&self.cached).take_while(|(a, b)| a == b).count().min(history.len() - 1);
        let common = self.engine.truncate(common);
        self.cached.truncate(common);
        let mut logits = self.engine.forward(&history[common..])?;
        self.cached.extend_from_slice(&history[common..]);
        loop {
            let row = &logits[..self.vocab.min(logits.len())];
            // The first largest logit (NaN never wins).
            let (best, _) = row.iter().enumerate().fold((0, f32::NEG_INFINITY), |(bi, bv), (i, &v)| if v > bv { (i, v) } else { (bi, bv) });
            out.push(best as u32);
            if out.len() == limit {
                return Ok(());
            }
            logits = self.engine.forward(&[best as u32])?;
            self.cached.push(best as u32);
        }
    }
}

/// Counts of a speculative run.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DraftStats {
    /// Draft tokens checked by the model.
    pub drafted: usize,
    /// Of them, kept.
    pub accepted: usize,
    /// Model calls during decoding.
    pub calls: usize,
    /// Time spent making drafts.
    pub drafting: Duration,
}

/// Picks the next token from one row of logits (penalties and sampling), given the tokens
/// produced so far.
pub type Choose<'c> = dyn FnMut(&mut [f32], &[u32]) -> Result<u32> + 'c;

/// What [`decode`] needs besides the engine.
pub struct DecodeSetup<'s> {
    /// Tokens sampled from `logits[..vocab]` only (the table may be padded past the vocabulary).
    pub vocab: usize,
    /// Most tokens produced.
    pub max_tokens: usize,
    /// Tokens that end the output (not produced).
    pub stops: &'s [u32],
}

/// The generation loop of `chat` and `generate`, with drafts from `drafter` or without.
/// `cached` holds the tokens in the engine's cache and `logits` the logits after them. `choose(logits, produced)` picks the next token
/// (penalties and sampling); `on_token` gets each produced token. Returns the produced tokens
/// (the stop token not among them), why it ended, and the draft counts. `cached` is kept equal
/// to the cache: on return it holds everything produced but the last token (all of it after a
/// stop), as plain decoding leaves it.
///
/// # Errors
/// Errors of the engine, `choose` and `on_token`; [`Error::Config`] if a cache cannot go back
/// exactly (DeltaNet layers).
pub fn decode(
    engine: &mut dyn Engine,
    cached: &mut Vec<u32>,
    mut logits: Vec<f32>,
    setup: &DecodeSetup<'_>,
    mut drafter: Option<&mut dyn Drafter>,
    choose: &mut Choose<'_>,
    on_token: &mut dyn FnMut(u32) -> Result<()>,
) -> Result<(Vec<u32>, Finish, DraftStats)> {
    let v = logits.len();
    let mut produced = Vec::new();
    let mut stats = DraftStats::default();
    let mut draft = Vec::new();
    let mut batch = Vec::new();
    // The logits of rows 0 ..= draft.len() of the last call (one row without a draft).
    loop {
        // Rows of the last call: row i follows the pending token and draft[..i].
        let rows = logits.len() / v;
        let mut used = 0;
        let mut next = 0;
        let mut finish = None;
        for i in 0..rows {
            // a tokenizer may have special tokens past the table (Gemma 3 1B)
            next = choose(&mut logits[i * v..i * v + setup.vocab.min(v)], &produced)?;
            used = i;
            if setup.stops.contains(&next) {
                finish = Some(Finish::Stop);
                break;
            }
            produced.push(next);
            on_token(next)?;
            if produced.len() == setup.max_tokens {
                finish = Some(Finish::Length);
                break;
            }
            if i + 1 < rows && next == draft[i] {
                stats.accepted += 1;
                continue;
            }
            break;
        }
        // Keep the pending token and the accepted drafts before row `used`.
        if rows > 1 {
            let keep = cached.len() - (rows - 1) + used;
            if engine.truncate(keep) != keep {
                return Err(Error::Config("speculative decoding needs a cache that can go back exactly".into()));
            }
            cached.truncate(keep);
        }
        if let Some(f) = finish {
            return Ok((produced, f, stats));
        }
        // `next` is pending: run it, with a draft when the context suggests one (a draft
        // never runs past the last token plain decoding would run).
        let room = setup.max_tokens - produced.len() - 1;
        draft.clear();
        if let Some(d) = drafter.as_deref_mut() {
            let start = Instant::now();
            cached.push(next);
            let proposed = d.propose(cached, room, &mut draft);
            cached.pop();
            stats.drafting += start.elapsed();
            proposed?;
        }
        batch.clear();
        batch.push(next);
        batch.extend_from_slice(&draft);
        logits = if draft.is_empty() { engine.forward(&batch)? } else { engine.forward_all(&batch)? };
        stats.calls += 1;
        stats.drafted += draft.len();
        cached.extend_from_slice(&batch);
    }
}
