use super::{Tokenizer, Vocab};
use crate::{Error, Result};

/// One token per Unicode character. The vocabulary is the sorted set of
/// characters in the training text.
#[derive(Debug, Clone, PartialEq)]
pub struct CharTokenizer {
    vocab: Vocab,
}

impl CharTokenizer {
    /// Builds the vocabulary from every distinct character of `text`.
    pub fn from_text(text: &str) -> Self {
        let mut chars: Vec<char> = text.chars().collect();
        chars.sort_unstable();
        chars.dedup();
        let mut vocab = Vocab::new();
        for c in chars {
            vocab.push(c.to_string());
        }
        Self { vocab }
    }

    /// Rebuilds a tokenizer from a saved vocabulary.
    ///
    /// # Errors
    /// [`Error::Format`] if a token is not exactly one character.
    pub fn from_vocab(vocab: Vocab) -> Result<Self> {
        if let Some(t) = vocab.tokens().iter().find(|t| t.chars().count() != 1) {
            return Err(Error::Format(format!("char vocabulary contains {t:?}")));
        }
        Ok(Self { vocab })
    }

    /// The vocabulary.
    pub fn vocab(&self) -> &Vocab {
        &self.vocab
    }
}

impl Tokenizer for CharTokenizer {
    fn encode(&self, text: &str) -> Result<Vec<usize>> {
        let mut buf = [0u8; 4];
        text.chars()
            .map(|c| {
                let s = c.encode_utf8(&mut buf);
                self.vocab.id(s).ok_or_else(|| Error::UnknownToken(s.to_string()))
            })
            .collect()
    }

    fn decode(&self, ids: &[usize]) -> Result<String> {
        self.vocab.decode(ids)
    }

    fn vocab_size(&self) -> usize {
        self.vocab.len()
    }
}
