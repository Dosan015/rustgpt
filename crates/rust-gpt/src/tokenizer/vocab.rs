use std::collections::HashMap;

use crate::{Error, Result};

/// Bidirectional token ↔ id table. Ids are `0..len()` in insertion order.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Vocab {
    tokens: Vec<String>,
    index: HashMap<String, usize>,
}

impl Vocab {
    /// Creates an empty vocabulary.
    pub fn new() -> Self {
        Self::default()
    }

    /// Builds a vocabulary from tokens in id order.
    ///
    /// # Errors
    /// [`Error::Config`] if a token appears twice.
    pub fn from_tokens(tokens: impl IntoIterator<Item = String>) -> Result<Self> {
        let mut vocab = Self::new();
        for t in tokens {
            if vocab.contains(&t) {
                return Err(Error::Config(format!("duplicate token {t:?}")));
            }
            vocab.push(t);
        }
        Ok(vocab)
    }

    /// Adds `token` if absent and returns its id.
    pub fn push(&mut self, token: String) -> usize {
        if let Some(&id) = self.index.get(&token) {
            return id;
        }
        let id = self.tokens.len();
        self.index.insert(token.clone(), id);
        self.tokens.push(token);
        id
    }

    /// Returns the id of `token`.
    pub fn id(&self, token: &str) -> Option<usize> {
        self.index.get(token).copied()
    }

    /// Returns the token with `id`.
    pub fn token(&self, id: usize) -> Option<&str> {
        self.tokens.get(id).map(String::as_str)
    }

    /// Returns `true` if `token` is known.
    pub fn contains(&self, token: &str) -> bool {
        self.index.contains_key(token)
    }

    /// Number of tokens.
    pub fn len(&self) -> usize {
        self.tokens.len()
    }

    /// Returns `true` if there are no tokens.
    pub fn is_empty(&self) -> bool {
        self.tokens.is_empty()
    }

    /// Tokens in id order.
    pub fn tokens(&self) -> &[String] {
        &self.tokens
    }

    pub(crate) fn decode(&self, ids: &[usize]) -> Result<String> {
        ids.iter().map(|&id| self.token(id).ok_or(Error::UnknownId(id))).collect()
    }
}
