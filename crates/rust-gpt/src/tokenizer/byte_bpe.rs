use std::collections::HashMap;

use super::bpe::{apply_merges, count_pieces, encode_pieces, learn_merges, TokenTable};
use super::{Case, Pretokenizer, Tokenizer};
use crate::{Error, Result};

/// Byte-level byte-pair encoding (as in GPT-2).
///
/// The base vocabulary is all 256 byte values, so **any** text can be encoded, including
/// characters never seen in training. Merged tokens are byte sequences; a token may
/// therefore end in the middle of a multi-byte UTF-8 character (decode the whole
/// sequence, or stream with [`Utf8Stream`]).
///
/// Ids `0..256` are the bytes `0x00..=0xFF`; learned merges follow.
#[derive(Debug, Clone, PartialEq)]
pub struct ByteBpeTokenizer {
    tokens: Vec<Vec<u8>>,
    merges: Vec<((usize, usize), usize)>,
    ranks: HashMap<(usize, usize), usize>,
    pre: Pretokenizer,
    case: Case,
}

#[derive(Default)]
struct ByteTable {
    tokens: Vec<Vec<u8>>,
    index: HashMap<Vec<u8>, usize>,
}

impl ByteTable {
    fn with_bytes() -> Self {
        let mut t = Self::default();
        for b in 0..=255u8 {
            t.push(vec![b]);
        }
        t
    }

    fn push(&mut self, token: Vec<u8>) -> usize {
        if let Some(&id) = self.index.get(&token) {
            return id;
        }
        let id = self.tokens.len();
        self.index.insert(token.clone(), id);
        self.tokens.push(token);
        id
    }
}

impl TokenTable for ByteTable {
    fn size(&self) -> usize {
        self.tokens.len()
    }

    fn add_merged(&mut self, a: usize, b: usize) -> usize {
        let token = [self.tokens[a].as_slice(), &self.tokens[b]].concat();
        self.push(token)
    }
}

impl ByteBpeTokenizer {
    /// Learns merges from `text` until there are `vocab_size` tokens (or no pair occurs
    /// twice), with [`Pretokenizer::Space`]. Deterministic.
    ///
    /// # Errors
    /// [`Error::Config`] if `vocab_size < 256`.
    pub fn train(text: &str, vocab_size: usize) -> Result<Self> {
        Self::train_with(text, vocab_size, Pretokenizer::Space)
    }

    /// [`ByteBpeTokenizer::train`] with the given pre-tokenizer.
    ///
    /// # Errors
    /// [`Error::Config`] if `vocab_size < 256`.
    pub fn train_with(text: &str, vocab_size: usize, pre: Pretokenizer) -> Result<Self> {
        Self::train_cased(text, vocab_size, pre, Case::Keep)
    }

    /// [`ByteBpeTokenizer::train_with`] on text with its case folded as `case` says
    /// (encoding folds and decoding restores it, see [`Case`]).
    ///
    /// # Errors
    /// [`Error::Config`] if `vocab_size < 256`, or for [`Case::Marker`] without
    /// [`Pretokenizer::Words`] (only it keeps markers out of word pieces).
    pub fn train_cased(text: &str, vocab_size: usize, pre: Pretokenizer, case: Case) -> Result<Self> {
        if vocab_size < 256 {
            return Err(Error::Config(format!("byte-level BPE needs vocab_size >= 256, got {vocab_size}")));
        }
        check_case(pre, case)?;
        let text = case.apply(text);
        let words = count_pieces(&text, pre).into_iter().map(|(piece, n)| (byte_ids(piece), n)).collect();
        let mut table = ByteTable::with_bytes();
        let merges = learn_merges(words, &mut table, vocab_size);
        Ok(Self { case, ..Self::assemble(table.tokens, merges).with_pretokenizer(pre) })
    }

    /// Rebuilds a tokenizer from its merge list (the 256 byte tokens are implicit), with
    /// [`Pretokenizer::Space`] (see [`ByteBpeTokenizer::with_pretokenizer`]).
    ///
    /// # Errors
    /// [`Error::Format`] if a merge refers to an unknown id or produces an id that is
    /// neither the next new id nor an existing identical token.
    pub fn from_merges(merges: Vec<((usize, usize), usize)>) -> Result<Self> {
        let mut table = ByteTable::with_bytes();
        for &((a, b), id) in &merges {
            if a >= table.size() || b >= table.size() {
                return Err(Error::Format(format!("merge ({a}, {b}) uses an unknown id")));
            }
            if table.add_merged(a, b) != id {
                return Err(Error::Format(format!("merge ({a}, {b}) → {id} is inconsistent")));
            }
        }
        Ok(Self::assemble(table.tokens, merges))
    }

    fn assemble(tokens: Vec<Vec<u8>>, merges: Vec<((usize, usize), usize)>) -> Self {
        let ranks = merges.iter().enumerate().map(|(rank, &(pair, _))| (pair, rank)).collect();
        Self { tokens, merges, ranks, pre: Pretokenizer::Space, case: Case::Keep }
    }

    /// The same merges with another case mode (the one they were learned with, when loading).
    ///
    /// # Errors
    /// [`Error::Config`] for [`Case::Marker`] without [`Pretokenizer::Words`].
    pub fn with_case(mut self, case: Case) -> Result<Self> {
        check_case(self.pre, case)?;
        self.case = case;
        Ok(self)
    }

    /// The case mode.
    pub fn case(&self) -> Case {
        self.case
    }

    /// The same merges with another pre-tokenizer (the one the merges were learned with,
    /// when loading a saved tokenizer).
    pub fn with_pretokenizer(mut self, pre: Pretokenizer) -> Self {
        self.pre = pre;
        self
    }

    /// The pre-tokenizer.
    pub fn pretokenizer(&self) -> Pretokenizer {
        self.pre
    }

    /// The learned merges, in order.
    pub fn merges(&self) -> &[((usize, usize), usize)] {
        &self.merges
    }

    /// The bytes of token `id`.
    pub fn token_bytes(&self, id: usize) -> Option<&[u8]> {
        self.tokens.get(id).map(Vec::as_slice)
    }
}

/// The tokens (256 bytes, then merged byte strings) of byte-level BPE trained on `words`
/// (byte ids with counts) up to `target` tokens.
pub(crate) fn learn_byte_tokens(words: Vec<(Vec<usize>, usize)>, target: usize) -> Vec<Vec<u8>> {
    let mut table = ByteTable::with_bytes();
    learn_merges(words, &mut table, target);
    table.tokens
}

/// Case markers need the `Words` pre-tokenizer.
pub(crate) fn check_case(pre: Pretokenizer, case: Case) -> Result<()> {
    if case == Case::Marker && pre != Pretokenizer::Words {
        return Err(Error::Config("case markers need the words pre-tokenizer (--pretokenizer words)".into()));
    }
    Ok(())
}

fn byte_ids(piece: &str) -> Vec<usize> {
    piece.bytes().map(usize::from).collect()
}

impl Tokenizer for ByteBpeTokenizer {
    fn encode(&self, text: &str) -> Result<Vec<usize>> {
        encode_pieces(&self.case.apply(text), self.pre, |piece| Ok(apply_merges(byte_ids(piece), &self.ranks, &self.merges)))
    }

    /// Decodes to text; byte sequences that are not valid UTF-8 (e.g. a single token that
    /// splits a character) become `U+FFFD`. Use [`Tokenizer::decode_bytes`] for the raw bytes.
    fn decode(&self, ids: &[usize]) -> Result<String> {
        Ok(String::from_utf8_lossy(&self.decode_bytes(ids)?).into_owned())
    }

    /// With [`Case::Marker`], the restored text: decode a whole sequence, not token by token
    /// (a marker and its word are separate tokens).
    fn decode_bytes(&self, ids: &[usize]) -> Result<Vec<u8>> {
        let mut out = Vec::new();
        for &id in ids {
            out.extend_from_slice(self.token_bytes(id).ok_or(Error::UnknownId(id))?);
        }
        Ok(self.case.restore(out))
    }

    fn vocab_size(&self) -> usize {
        self.tokens.len()
    }
}

/// Turns a stream of byte chunks (e.g. one token at a time) into text, holding back an
/// incomplete UTF-8 character until its remaining bytes arrive.
#[derive(Debug, Default)]
pub struct Utf8Stream {
    pending: Vec<u8>,
}

impl Utf8Stream {
    /// An empty stream.
    pub fn new() -> Self {
        Self::default()
    }

    /// Adds bytes and returns all text that is complete so far. Invalid bytes become `U+FFFD`.
    pub fn push(&mut self, bytes: &[u8]) -> String {
        self.pending.extend_from_slice(bytes);
        let mut out = String::new();
        loop {
            match std::str::from_utf8(&self.pending) {
                Ok(s) => {
                    out.push_str(s);
                    self.pending.clear();
                    return out;
                }
                Err(e) => {
                    let valid = e.valid_up_to();
                    out.push_str(std::str::from_utf8(&self.pending[..valid]).expect("valid prefix"));
                    match e.error_len() {
                        // incomplete character at the end: keep it for the next push
                        None => {
                            self.pending.drain(..valid);
                            return out;
                        }
                        Some(bad) => {
                            out.push('\u{FFFD}');
                            self.pending.drain(..valid + bad);
                        }
                    }
                }
            }
        }
    }

    /// Returns whatever is left (an incomplete character becomes `U+FFFD`).
    pub fn finish(&mut self) -> String {
        let rest = String::from_utf8_lossy(&self.pending).into_owned();
        self.pending.clear();
        rest
    }
}
