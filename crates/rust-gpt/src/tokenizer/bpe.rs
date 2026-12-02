use std::collections::HashMap;

use super::{Tokenizer, Vocab};
use crate::{Error, Result};

/// Byte-pair encoding over characters.
///
/// Training starts from the distinct characters of the corpus and repeatedly
/// merges the most frequent adjacent pair into a new token. Text is first split
/// into pieces that start at a whitespace boundary (`"the cat"` → `"the"`, `" cat"`),
/// so merges never cross words, as in GPT-2. Encoding replays the merges in the
/// order they were learned, which reproduces the training segmentation.
#[derive(Debug, Clone, PartialEq)]
pub struct BpeTokenizer {
    vocab: Vocab,
    /// Learned merges in order: `(left, right) → merged`.
    merges: Vec<((usize, usize), usize)>,
    ranks: HashMap<(usize, usize), usize>,
}

impl BpeTokenizer {
    /// Learns merges from `text` until the vocabulary has `vocab_size` tokens or no
    /// pair occurs at least twice. Ties are broken towards the smallest pair of ids,
    /// so training is deterministic.
    ///
    /// # Errors
    /// [`Error::Config`] if `vocab_size` is smaller than the number of distinct characters.
    pub fn train(text: &str, vocab_size: usize) -> Result<Self> {
        let base = super::CharTokenizer::from_text(text);
        let mut vocab = base.vocab().clone();
        if vocab_size < vocab.len() {
            return Err(Error::Config(format!(
                "vocab_size {vocab_size} is smaller than the {} distinct characters",
                vocab.len()
            )));
        }
        let mut words: HashMap<Vec<usize>, usize> = HashMap::new();
        for piece in pretokenize(text) {
            *words.entry(base.encode(piece)?).or_default() += 1;
        }
        let merges = learn_merges(words, &mut vocab, vocab_size);
        let ranks = merges.iter().enumerate().map(|(rank, &(pair, _))| (pair, rank)).collect();
        Ok(Self { vocab, merges, ranks })
    }

    /// Rebuilds a tokenizer from a saved vocabulary and merge list.
    ///
    /// # Errors
    /// [`Error::Format`] if a merge refers to an unknown id or its token is not the
    /// concatenation of the pair.
    pub fn from_parts(vocab: Vocab, merges: Vec<((usize, usize), usize)>) -> Result<Self> {
        for &((a, b), id) in &merges {
            let tok = |i: usize| vocab.token(i).ok_or_else(|| Error::Format(format!("merge uses unknown id {i}")));
            if tok(id)? != format!("{}{}", tok(a)?, tok(b)?) {
                return Err(Error::Format(format!("merge ({a}, {b}) → {id} does not concatenate")));
            }
        }
        let ranks = merges.iter().enumerate().map(|(rank, &(pair, _))| (pair, rank)).collect();
        Ok(Self { vocab, merges, ranks })
    }

    /// The vocabulary (characters first, then merged tokens).
    pub fn vocab(&self) -> &Vocab {
        &self.vocab
    }

    /// The learned merges, in order.
    pub fn merges(&self) -> &[((usize, usize), usize)] {
        &self.merges
    }

    fn encode_piece(&self, piece: &str) -> Result<Vec<usize>> {
        let mut buf = [0u8; 4];
        let ids: Vec<usize> = piece
            .chars()
            .map(|c| {
                let s = c.encode_utf8(&mut buf);
                self.vocab.id(s).ok_or_else(|| Error::UnknownToken(s.to_string()))
            })
            .collect::<Result<_>>()?;
        Ok(apply_merges(ids, &self.ranks, &self.merges))
    }
}

/// A growable token table that BPE training can add merged tokens to.
pub(crate) trait TokenTable {
    /// Number of tokens.
    fn size(&self) -> usize;
    /// Adds the concatenation of tokens `a` and `b` (or finds it) and returns its id.
    fn add_merged(&mut self, a: usize, b: usize) -> usize;
}

impl TokenTable for Vocab {
    fn size(&self) -> usize {
        self.len()
    }

    fn add_merged(&mut self, a: usize, b: usize) -> usize {
        let token = format!("{}{}", self.tokens()[a], self.tokens()[b]);
        self.push(token)
    }
}

/// BPE training on id sequences with counts: repeatedly merges the most frequent
/// adjacent pair (ties → smallest pair) until `table` has `target` tokens or no pair
/// occurs at least twice. Returns the merges in order.
pub(crate) fn learn_merges(
    mut words: HashMap<Vec<usize>, usize>,
    table: &mut impl TokenTable,
    target: usize,
) -> Vec<((usize, usize), usize)> {
    let mut merges = Vec::new();
    while table.size() < target {
        let mut counts: HashMap<(usize, usize), usize> = HashMap::new();
        for (word, &n) in &words {
            for pair in word.windows(2) {
                *counts.entry((pair[0], pair[1])).or_default() += n;
            }
        }
        let Some((&pair, &count)) = counts.iter().max_by(|a, b| a.1.cmp(b.1).then(b.0.cmp(a.0))) else {
            break;
        };
        if count < 2 {
            break;
        }
        let id = table.add_merged(pair.0, pair.1);
        merges.push((pair, id));
        words = words.into_iter().fold(HashMap::new(), |mut acc, (w, n)| {
            *acc.entry(merge(&w, pair, id)).or_default() += n;
            acc
        });
    }
    merges
}

/// Applies learned merges to `ids`: the earliest-learned merge present first, until
/// none applies. This reproduces the segmentation seen during training.
pub(crate) fn apply_merges(
    mut ids: Vec<usize>,
    ranks: &HashMap<(usize, usize), usize>,
    merges: &[((usize, usize), usize)],
) -> Vec<usize> {
    while let Some((rank, pair)) =
        ids.windows(2).filter_map(|w| ranks.get(&(w[0], w[1])).map(|&r| (r, (w[0], w[1])))).min()
    {
        ids = merge(&ids, pair, merges[rank].1);
    }
    ids
}

/// Replaces every non-overlapping occurrence of `pair` (left to right) with `id`.
pub(crate) fn merge(ids: &[usize], pair: (usize, usize), id: usize) -> Vec<usize> {
    let mut out = Vec::with_capacity(ids.len());
    let mut i = 0;
    while i < ids.len() {
        if i + 1 < ids.len() && (ids[i], ids[i + 1]) == pair {
            out.push(id);
            i += 2;
        } else {
            out.push(ids[i]);
            i += 1;
        }
    }
    out
}

/// Splits text so that a new piece starts at whitespace following non-whitespace:
/// `"the cat  sat"` → `["the", " cat", "  sat"]`.
pub(crate) fn pretokenize(text: &str) -> Vec<&str> {
    let mut pieces = Vec::new();
    let mut start = 0;
    let mut prev_space = true;
    for (i, c) in text.char_indices() {
        let space = c.is_whitespace();
        if space && !prev_space && i > start {
            pieces.push(&text[start..i]);
            start = i;
        }
        prev_space = space;
    }
    if start < text.len() {
        pieces.push(&text[start..]);
    }
    pieces
}

impl Tokenizer for BpeTokenizer {
    fn encode(&self, text: &str) -> Result<Vec<usize>> {
        let mut ids = Vec::new();
        for piece in pretokenize(text) {
            ids.extend(self.encode_piece(piece)?);
        }
        Ok(ids)
    }

    fn decode(&self, ids: &[usize]) -> Result<String> {
        self.vocab.decode(ids)
    }

    fn vocab_size(&self) -> usize {
        self.vocab.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pretokenize_keeps_leading_space() {
        assert_eq!(pretokenize("the cat  sat"), ["the", " cat", "  sat"]);
        assert_eq!(pretokenize(" a\nb "), [" a", "\nb", " "]);
        assert!(pretokenize("").is_empty());
    }

    #[test]
    fn merge_is_left_to_right() {
        assert_eq!(merge(&[1, 1, 1], (1, 1), 9), [9, 1]);
        assert_eq!(merge(&[1, 2, 3, 1, 2], (1, 2), 7), [7, 3, 7]);
        assert_eq!(merge(&[], (1, 2), 7), Vec::<usize>::new());
    }
}
