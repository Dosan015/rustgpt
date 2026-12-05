//! A smaller output vocabulary: the tokens a model may produce, chosen by how often they
//! occur in a corpus.
//!
//! Every generated token reads the whole output table (151 936 rows for Qwen3, ≈ 17 % of a
//! 1.7B model's bytes). Text in a few languages uses a small part of it, so
//! [`Qwen3::set_output_vocab`](crate::qwen3::Qwen3::set_output_vocab) multiplies only the
//! chosen rows. The input side is unchanged: any text can still be read.
//!
//! [`choose`] always keeps the single-byte tokens, so any text can still be written byte by
//! byte, and the control tokens (`<|im_end|>`, `<think>`, …: added tokens that are special
//! or matched on raw text), so replies still end. Added *words* (`normalized` added tokens,
//! such as Qwen3.5-Kazakh's 16 000 Kazakh words) are ordinary vocabulary and are chosen by
//! frequency like any other token.

use std::collections::BTreeSet;
use std::path::Path;

use rust_gpt::dataset::json::{self, Json};

use crate::tokenizer::{AddedTokens, Tokenizer};
use crate::{Error, Result};

/// How often each token occurs in a corpus.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TokenCounts {
    counts: Vec<u64>,
    total: u64,
}

impl TokenCounts {
    /// No tokens yet, for a tokenizer of `len` tokens.
    pub fn new(len: usize) -> Self {
        Self { counts: vec![0; len], total: 0 }
    }

    /// Counts the tokens of `text` (added tokens in it are plain text, as in a prompt).
    pub fn add_text(&mut self, tok: &Tokenizer, text: &str) {
        for id in tok.encode(text, AddedTokens::AsText) {
            if let Some(c) = self.counts.get_mut(id as usize) {
                *c += 1;
                self.total += 1;
            }
        }
    }

    /// Tokens counted.
    pub fn total(&self) -> u64 {
        self.total
    }

    /// How often `id` occurred.
    pub fn count(&self, id: u32) -> u64 {
        self.counts.get(id as usize).copied().unwrap_or(0)
    }
}

/// When [`choose`] stops adding tokens.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Limit {
    /// At this many tokens (the required ones included).
    Size(usize),
    /// Once this fraction of the corpus's tokens is covered (0 < f ≤ 1).
    Coverage(f64),
}

/// A chosen output vocabulary.
#[derive(Debug, Clone, PartialEq)]
pub struct OutputVocab {
    /// Sorted token ids.
    pub ids: Vec<u32>,
    /// Corpus tokens counted.
    pub tokens: u64,
    /// Fraction of them that are in `ids`.
    pub coverage: f64,
}

/// Chooses the output vocabulary: the single-byte and control tokens of `tok` (added tokens
/// that are special or not `normalized`), then the most frequent tokens of `counts` (ties: lower id first) until `limit`.
///
/// # Errors
/// [`Error::Config`] if nothing was counted, a size is smaller than the required tokens, or
/// a coverage is not in (0, 1].
pub fn choose(tok: &Tokenizer, counts: &TokenCounts, limit: Limit) -> Result<OutputVocab> {
    if counts.total == 0 {
        return Err(Error::Config("the corpus has no tokens".into()));
    }
    let mut kept: BTreeSet<u32> = (0..tok.len() as u32).filter(|&id| tok.token_bytes(id).is_some_and(|b| b.len() == 1)).collect();
    kept.extend(tok.added_tokens().iter().filter(|t| t.special || !t.normalized).map(|t| t.id));
    match limit {
        Limit::Size(n) if n < kept.len() => {
            return Err(Error::Config(format!("the size must be at least {} (the single-byte and control tokens)", kept.len())));
        }
        Limit::Coverage(f) if !(f > 0.0 && f <= 1.0) => return Err(Error::Config(format!("the coverage must be in (0, 1], not {f}"))),
        _ => {}
    }
    let mut covered: u64 = kept.iter().map(|&id| counts.count(id)).sum();
    let mut order: Vec<u32> = (0..counts.counts.len() as u32).filter(|id| counts.count(*id) > 0 && !kept.contains(id)).collect();
    order.sort_by(|a, b| counts.count(*b).cmp(&counts.count(*a)).then(a.cmp(b)));
    for id in order {
        let done = match limit {
            Limit::Size(n) => kept.len() >= n,
            Limit::Coverage(f) => covered as f64 >= f * counts.total as f64,
        };
        if done {
            break;
        }
        kept.insert(id);
        covered += counts.count(id);
    }
    Ok(OutputVocab { ids: kept.into_iter().collect(), tokens: counts.total, coverage: covered as f64 / counts.total as f64 })
}

impl OutputVocab {
    /// As JSON: `{"tokens":N,"coverage":F,"ids":[…]}`.
    pub fn to_json(&self) -> String {
        let ids: Vec<String> = self.ids.iter().map(u32::to_string).collect();
        format!("{{\"tokens\":{},\"coverage\":{},\"ids\":[{}]}}\n", self.tokens, self.coverage, ids.join(","))
    }

    /// Reads the ids of a [`OutputVocab::to_json`] file.
    ///
    /// # Errors
    /// [`Error::Io`] if it cannot be read; [`Error::Format`] (with the path) if it is not
    /// such a file or an id is not a whole number below 2³².
    pub fn load_ids(path: &Path) -> Result<Vec<u32>> {
        let bad = |what: &str| Error::Format(format!("{}: {what}", path.display()));
        let root = json::parse(&std::fs::read_to_string(path)?).map_err(|e| bad(&format!("not valid JSON: {e}")))?;
        let ids = root.get("ids").and_then(Json::as_array).ok_or_else(|| bad("needs an \"ids\" array"))?;
        ids.iter()
            .map(|v| v.as_usize().and_then(|n| u32::try_from(n).ok()).ok_or_else(|| bad("ids must be whole numbers below 2^32")))
            .collect()
    }
}
