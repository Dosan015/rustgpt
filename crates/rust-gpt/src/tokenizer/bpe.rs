use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap, HashSet};
use std::ops::Range;

use super::{Pretokenizer, Tokenizer, Vocab};
use crate::{Error, Result};

/// Two adjacent token ids.
type Pair = (usize, usize);

/// Byte-pair encoding over characters.
///
/// Training starts from the distinct characters of the corpus and repeatedly
/// merges the most frequent adjacent pair into a new token. Text is first split
/// into pieces by a [`Pretokenizer`] (by default at whitespace boundaries:
/// `"the cat"` → `"the"`, `" cat"`), so merges never cross words, as in GPT-2. Encoding
/// replays the merges in the order they were learned, which reproduces the training
/// segmentation.
#[derive(Debug, Clone, PartialEq)]
pub struct BpeTokenizer {
    vocab: Vocab,
    /// Learned merges in order: `(left, right) → merged`.
    merges: Vec<((usize, usize), usize)>,
    ranks: HashMap<(usize, usize), usize>,
    pre: Pretokenizer,
}

impl BpeTokenizer {
    /// Learns merges from `text` until the vocabulary has `vocab_size` tokens or no
    /// pair occurs at least twice, with [`Pretokenizer::Space`]. Ties are broken
    /// towards the smallest pair of ids, so training is deterministic.
    ///
    /// # Errors
    /// [`Error::Config`] if `vocab_size` is smaller than the number of distinct characters.
    pub fn train(text: &str, vocab_size: usize) -> Result<Self> {
        Self::train_with(text, vocab_size, Pretokenizer::Space)
    }

    /// [`BpeTokenizer::train`] with the given pre-tokenizer.
    ///
    /// # Errors
    /// [`Error::Config`] if `vocab_size` is smaller than the number of distinct characters.
    pub fn train_with(text: &str, vocab_size: usize, pre: Pretokenizer) -> Result<Self> {
        let base = super::CharTokenizer::from_text(text);
        let mut vocab = base.vocab().clone();
        if vocab_size < vocab.len() {
            return Err(Error::Config(format!(
                "vocab_size {vocab_size} is smaller than the {} distinct characters",
                vocab.len()
            )));
        }
        let words = count_pieces(text, pre)
            .into_iter()
            .map(|(piece, n)| Ok((base.encode(piece)?, n)))
            .collect::<Result<_>>()?;
        let merges = learn_merges(words, &mut vocab, vocab_size);
        let ranks = merges.iter().enumerate().map(|(rank, &(pair, _))| (pair, rank)).collect();
        Ok(Self { vocab, merges, ranks, pre })
    }

    /// Rebuilds a tokenizer from a saved vocabulary and merge list, with
    /// [`Pretokenizer::Space`] (see [`BpeTokenizer::with_pretokenizer`]).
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
        Ok(Self { vocab, merges, ranks, pre: Pretokenizer::Space })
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
///
/// Pair counts are kept up to date incrementally: a merge only visits the words that
/// contain its pair. The result equals recounting everything after each merge.
pub(crate) fn learn_merges(
    words: Vec<(Vec<usize>, usize)>,
    table: &mut impl TokenTable,
    target: usize,
) -> Vec<(Pair, usize)> {
    let mut words = words;
    let mut counts: HashMap<Pair, usize> = HashMap::new();
    // Words that contain a pair, or contained it once (a superset, possibly repeated).
    let mut places: HashMap<Pair, Vec<usize>> = HashMap::new();
    for (w, (word, n)) in words.iter().enumerate() {
        for pair in pairs(word) {
            *counts.entry(pair).or_default() += n;
            places.entry(pair).or_default().push(w);
        }
    }
    // Every current count is in the heap; entries that no longer match `counts` are stale.
    let mut heap: BinaryHeap<(usize, Reverse<Pair>)> = counts.iter().map(|(&p, &n)| (n, Reverse(p))).collect();
    let mut merges = Vec::new();
    while table.size() < target {
        let Some((count, Reverse(pair))) = heap.pop() else { break };
        if counts.get(&pair) != Some(&count) {
            continue;
        }
        if count < 2 {
            break;
        }
        let id = table.add_merged(pair.0, pair.1);
        merges.push((pair, id));
        let mut affected = places.remove(&pair).unwrap_or_default();
        affected.sort_unstable();
        affected.dedup();
        let mut changed = HashSet::new();
        for w in affected {
            let (word, n) = &mut words[w];
            let merged = merge(word, pair, id);
            if merged.len() == word.len() {
                continue; // an earlier merge removed the pair from this word
            }
            for p in pairs(word) {
                *counts.get_mut(&p).expect("the pairs of every word are counted") -= *n;
                changed.insert(p);
            }
            for p in pairs(&merged) {
                *counts.entry(p).or_default() += *n;
                changed.insert(p);
                if p.0 == id || p.1 == id {
                    places.entry(p).or_default().push(w);
                }
            }
            *word = merged;
        }
        for p in changed {
            match counts[&p] {
                0 => {
                    counts.remove(&p);
                }
                n => heap.push((n, Reverse(p))),
            }
        }
    }
    merges
}

fn pairs(word: &[usize]) -> impl Iterator<Item = Pair> + '_ {
    word.windows(2).map(|w| (w[0], w[1]))
}

/// Distinct pieces of `text` (see [`Pretokenizer::split`]) with their number of occurrences
/// (counted on several threads for large texts; the counts do not depend on them).
pub(crate) fn count_pieces(text: &str, pre: Pretokenizer) -> HashMap<&str, usize> {
    super::parallel::count_pieces_in(text, super::parallel::workers(text.len()), pre)
}

/// Encodes `text` piece by piece, calling `encode_piece` once per distinct piece.
pub(crate) fn encode_pieces(text: &str, pre: Pretokenizer, encode_piece: impl Fn(&str) -> Result<Vec<usize>>) -> Result<Vec<usize>> {
    encode_split(pre.split(text), encode_piece)
}

/// [`encode_pieces`] of text that is already cut.
pub(crate) fn encode_split(pieces: Vec<&str>, encode_piece: impl Fn(&str) -> Result<Vec<usize>>) -> Result<Vec<usize>> {
    let mut ids = Vec::new();
    let mut seen: HashMap<&str, Range<usize>> = HashMap::new();
    for piece in pieces {
        if let Some(range) = seen.get(piece) {
            ids.extend_from_within(range.clone());
        } else {
            let start = ids.len();
            ids.extend(encode_piece(piece)?);
            seen.insert(piece, start..ids.len());
        }
    }
    Ok(ids)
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

impl Tokenizer for BpeTokenizer {
    fn encode(&self, text: &str) -> Result<Vec<usize>> {
        encode_pieces(text, self.pre, |piece| self.encode_piece(piece))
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
    use rust_math::Rng;

    /// The definition: recount all pairs after every merge.
    fn learn_merges_reference(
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

    #[test]
    fn incremental_training_matches_the_reference() {
        let mut rng = Rng::new(1);
        // few letters, so overlaps ("aaa"), ties and re-created tokens are common
        for case in 0..300 {
            let letters = 1 + case % 4;
            let text: String = (0..rng.gen_range(400).unwrap())
                .map(|_| if rng.gen_range(6).unwrap() == 0 { ' ' } else { (b'a' + rng.gen_range(letters).unwrap() as u8) as char })
                .collect();
            let base = super::super::CharTokenizer::from_text(&text);
            let words: Vec<_> = count_pieces(&text, Pretokenizer::Space).into_iter().map(|(p, n)| (base.encode(p).unwrap(), n)).collect();
            for target in [8, 40, 1000] {
                let (mut a, mut b) = (base.vocab().clone(), base.vocab().clone());
                let fast = learn_merges(words.clone(), &mut a, target);
                let slow = learn_merges_reference(words.iter().cloned().collect(), &mut b, target);
                assert_eq!(fast, slow, "case {case}, target {target}: {text:?}");
                assert_eq!(a, b);
            }
            for pre in [Pretokenizer::Space, Pretokenizer::Words] {
                let bpe = BpeTokenizer::train_with(&text, 40, pre).unwrap();
                let plain: Vec<usize> = pre.split(&text).into_iter().flat_map(|p| bpe.encode_piece(p).unwrap()).collect();
                assert_eq!(bpe.encode(&text).unwrap(), plain);
            }
        }
    }

    #[test]
    fn merge_is_left_to_right() {
        assert_eq!(merge(&[1, 1, 1], (1, 1), 9), [9, 1]);
        assert_eq!(merge(&[1, 2, 3, 1, 2], (1, 2), 7), [7, 3, 7]);
        assert_eq!(merge(&[], (1, 2), 7), Vec::<usize>::new());
    }
}
