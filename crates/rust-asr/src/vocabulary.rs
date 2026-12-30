//! `tokens.json`: the pieces of the vocabulary, `▁` standing for a space.

use std::path::Path;

use rust_gpt::dataset::json::{self, Json};

use crate::{Error, Result};

/// The text of every token id.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Vocabulary {
    pieces: Vec<String>,
}

impl Vocabulary {
    /// Reads a JSON array of strings.
    ///
    /// # Errors
    /// [`Error::Io`] if the file cannot be read, [`Error::Format`] if it is not such an array.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        Self::parse(&std::fs::read_to_string(path)?).map_err(|e| match e {
            Error::Format(m) => Error::Format(format!("{}: {m}", path.display())),
            other => other,
        })
    }

    /// Parses the text of `tokens.json`.
    ///
    /// # Errors
    /// [`Error::Format`] if it is not an array of strings.
    pub fn parse(text: &str) -> Result<Self> {
        let Json::Array(items) = json::parse(text).map_err(|e| Error::Format(e.to_string()))? else {
            return Err(Error::Format("not a JSON array".into()));
        };
        let pieces = items
            .iter()
            .enumerate()
            .map(|(i, v)| v.as_str().map(String::from).ok_or_else(|| Error::Format(format!("token {i} is not a string"))))
            .collect::<Result<_>>()?;
        Ok(Self { pieces })
    }

    /// Number of tokens.
    pub fn len(&self) -> usize {
        self.pieces.len()
    }

    /// Whether there are no tokens.
    pub fn is_empty(&self) -> bool {
        self.pieces.is_empty()
    }

    /// The text of `ids`, without spaces at its ends.
    ///
    /// # Errors
    /// [`Error::Config`] for an id that is not in the vocabulary.
    pub fn text(&self, ids: &[u32]) -> Result<String> {
        self.join(ids, |_| true)
    }

    /// [`text`](Self::text) without the tokens that have a character outside `characters` (`▁` counts as a space).
    /// Such a token is left out whole.
    ///
    /// # Errors
    /// [`Error::Config`] for an id that is not in the vocabulary.
    pub fn text_within(&self, ids: &[u32], characters: &str) -> Result<String> {
        self.join(ids, |piece| piece.chars().all(|c| characters.contains(if c == '▁' { ' ' } else { c })))
    }

    fn join(&self, ids: &[u32], keep: impl Fn(&str) -> bool) -> Result<String> {
        let mut out = String::new();
        for &id in ids {
            let piece = self.pieces.get(id as usize).ok_or_else(|| Error::Config(format!("token {id} is not in the vocabulary of {}", self.len())))?;
            if keep(piece) {
                out += piece;
            }
        }
        Ok(out.replace('▁', " ").trim().to_string())
    }
}
