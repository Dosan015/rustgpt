//! Phrases: frequent runs of 2–4 words of one line that may become single tokens.

use std::collections::{HashMap, HashSet};

use super::case::is_letter;
use super::parallel::{run_chunks, split_at_lines};
use super::Pretokenizer;

/// Most words in a phrase.
const MAX_WORDS: usize = 4;
/// Rarer phrases are not considered.
const MIN_COUNT: usize = 5;

/// A set of phrases and the cutting rule they add to [`Pretokenizer::Words`]: from left to
/// right, the longest phrase that starts at a word becomes one piece.
#[derive(Debug, Clone, PartialEq, Default)]
pub(crate) struct Phrases {
    set: HashSet<String>,
    /// First words of the phrases (a quick test before looking up runs).
    first: HashSet<String>,
}

/// A word piece: letters after at most one space.
fn is_word(piece: &str) -> bool {
    piece.chars().next_back().is_some_and(is_letter)
}

/// A word that can follow another in a phrase.
fn continues(piece: &str) -> bool {
    piece.starts_with(' ') && is_word(piece)
}

impl Phrases {
    /// `None` if a phrase is not a run of 2–4 words.
    pub(crate) fn new(phrases: impl IntoIterator<Item = String>) -> Option<Self> {
        let mut out = Self::default();
        for p in phrases {
            let words = Pretokenizer::Words.split(&p);
            if !(2..=MAX_WORDS).contains(&words.len()) || !is_word(words[0]) || !words[1..].iter().all(|w| continues(w)) {
                return None;
            }
            out.first.insert(words[0].to_string());
            out.set.insert(p);
        }
        Some(out)
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.set.is_empty()
    }

    pub(crate) fn contains(&self, piece: &str) -> bool {
        self.set.contains(piece)
    }

    /// Cuts `text` into words and phrases; the pieces concatenate to `text`.
    pub(crate) fn split<'a>(&self, text: &'a str) -> Vec<&'a str> {
        let pieces = Pretokenizer::Words.split(text);
        if self.is_empty() {
            return pieces;
        }
        let mut out = Vec::with_capacity(pieces.len());
        let (mut i, mut start) = (0, 0);
        while i < pieces.len() {
            let (mut taken, mut end) = (1, start + pieces[i].len());
            if self.first.contains(pieces[i]) {
                let mut e = end;
                for (k, p) in pieces[i + 1..].iter().take(MAX_WORDS - 1).enumerate() {
                    if !continues(p) {
                        break;
                    }
                    e += p.len();
                    if self.set.contains(&text[start..e]) {
                        (taken, end) = (k + 2, e);
                    }
                }
            }
            out.push(&text[start..end]);
            i += taken;
            start = end;
        }
        out
    }

    /// Distinct pieces of `text` with their counts, over `parts` threads.
    pub(crate) fn count<'a>(&self, text: &'a str, parts: usize) -> HashMap<&'a str, usize> {
        sum(run_chunks(split_at_lines(text, parts), |chunk| {
            let mut counts = HashMap::new();
            for p in self.split(chunk) {
                *counts.entry(p).or_default() += 1;
            }
            counts
        }))
    }
}

fn sum(maps: Vec<HashMap<&str, usize>>) -> HashMap<&str, usize> {
    let mut maps = maps.into_iter();
    let mut total = maps.next().unwrap_or_default();
    for m in maps {
        for (p, n) in m {
            *total.entry(p).or_default() += n;
        }
    }
    total
}

/// The `n` runs of 2–4 words that would save the most tokens (ties by text), where `tokens` is
/// the length of a run without phrases. A pair saves count × (`tokens(pair)` − 1). A longer run
/// is credited only with what it saves over its shorter runs as phrases: its first or last
/// word for three words, one token for four; else every "X болып табылады" would rank as high
/// as the pair they share. Runs are counted length by length: a longer one only where its first words
/// are frequent too.
pub(crate) fn candidates(text: &str, parts: usize, n: usize, tokens: impl Fn(&str) -> usize) -> Vec<String> {
    let mut found: Vec<(usize, &str)> = Vec::new();
    let mut shorter: HashSet<&str> = HashSet::new();
    for words in 2..=MAX_WORDS {
        let counts = sum(run_chunks(split_at_lines(text, parts), |chunk| {
            let mut counts: HashMap<&str, usize> = HashMap::new();
            let pieces = Pretokenizer::Words.split(chunk);
            let mut start = 0;
            for (i, p) in pieces.iter().enumerate() {
                let run = &pieces[i..(i + words).min(pieces.len())];
                if run.len() == words && is_word(p) && run[1..].iter().all(|w| continues(w)) {
                    let len: usize = run.iter().map(|w| w.len()).sum();
                    let head = &chunk[start..start + len - run[words - 1].len()];
                    if words == 2 || shorter.contains(head) {
                        *counts.entry(&chunk[start..start + len]).or_default() += 1;
                    }
                }
                start += p.len();
            }
            counts
        }));
        shorter = counts.into_iter().filter(|&(_, c)| c >= MIN_COUNT).map(|(p, c)| {
            found.push((c, p));
            p
        }).collect();
    }
    let mut scored: Vec<(usize, &str)> = found.into_iter().map(|(c, p)| {
        let words = Pretokenizer::Words.split(p);
        let saved = match words[..] {
            [first, _, last] => tokens(first).min(tokens(last)),
            [_, _] => tokens(p).saturating_sub(1),
            _ => 1,
        };
        (c * saved, p)
    }).collect();
    scored.sort_unstable_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(b.1)));
    scored.truncate(n);
    scored.into_iter().map(|(_, p)| p.to_string()).collect()
}
