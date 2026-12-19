//! Tokenizer work on large texts spread over threads. Text is cut only where a new
//! pre-tokenizer piece starts (whitespace after non-whitespace, a piece boundary for every
//! [`Pretokenizer`]), so every chunk holds whole pieces and the results equal the single-threaded ones for
//! any number of threads.

use std::collections::{HashMap, HashSet};

use super::{Pretokenizer, Tokenizer};
use crate::Result;

/// Bytes of text per thread below which work stays on fewer threads.
const MIN_CHUNK: usize = 1 << 22;

/// The number of threads for `len` bytes of text: one per 4 MiB, at most the cores.
pub(crate) fn workers(len: usize) -> usize {
    let cores = std::thread::available_parallelism().map_or(1, |n| n.get());
    (len / MIN_CHUNK).clamp(1, cores.min(64))
}

/// Cuts `text` into at most `parts` consecutive slices, each (but the first) starting at
/// a piece boundary. The slices concatenate to `text`.
pub(crate) fn split_at_pieces(text: &str, parts: usize) -> Vec<&str> {
    split_where(text, parts, |prev, c| c.is_whitespace() && !prev.is_whitespace())
}

/// Cuts `text` into at most `parts` consecutive slices; a slice (but the first) starts at a
/// character `c` after `prev` with `cut(prev, c)`.
pub(crate) fn split_where(text: &str, parts: usize, cut: impl Fn(char, char) -> bool) -> Vec<&str> {
    let bytes = text.as_bytes();
    let mut chunks = Vec::with_capacity(parts.max(1));
    let mut start = 0;
    for k in 1..parts.max(1) {
        let mut i = (text.len() * k / parts).max(start + 1);
        // the next boundary at or after i
        let mut found = None;
        while i < text.len() {
            if !text.is_char_boundary(i) {
                i += 1;
                continue;
            }
            let c = text[i..].chars().next().expect("not at the end");
            if cut(text[..i].chars().next_back().expect("i > 0"), c) {
                found = Some(i);
                break;
            }
            i += if bytes[i] < 0x80 { 1 } else { c.len_utf8() };
        }
        let Some(at) = found else { break };
        chunks.push(&text[start..at]);
        start = at;
    }
    chunks.push(&text[start..]);
    chunks
}

/// [`split_at_pieces`] for tokens that span words: cuts only at line breaks (after
/// non-whitespace), which no phrase crosses.
pub(crate) fn split_at_lines(text: &str, parts: usize) -> Vec<&str> {
    split_where(text, parts, |prev, c| c == '\n' && !prev.is_whitespace())
}

/// `f` on each chunk of `split_at_pieces(text, parts)`, on its own thread, in order.
pub(crate) fn map_chunks<'a, R: Send>(text: &'a str, parts: usize, f: impl Fn(&'a str) -> R + Sync) -> Vec<R> {
    run_chunks(split_at_pieces(text, parts), f)
}

/// `f` on each chunk, on its own thread, in order.
pub(crate) fn run_chunks<'a, R: Send>(chunks: Vec<&'a str>, f: impl Fn(&'a str) -> R + Sync) -> Vec<R> {
    if chunks.len() == 1 {
        return vec![f(chunks[0])];
    }
    std::thread::scope(|s| {
        let f = &f;
        let handles: Vec<_> = chunks.into_iter().map(|c| s.spawn(move || f(c))).collect();
        handles.into_iter().map(|h| h.join().expect("tokenizer worker panicked")).collect()
    })
}

/// Distinct pieces with their counts, over `parts` threads.
pub(crate) fn count_pieces_in(text: &str, parts: usize, pre: Pretokenizer) -> HashMap<&str, usize> {
    let mut maps = map_chunks(text, parts, |chunk| {
        let mut counts: HashMap<&str, usize> = HashMap::new();
        for piece in pre.split(chunk) {
            *counts.entry(piece).or_default() += 1;
        }
        counts
    });
    maps.sort_by_key(|m| std::cmp::Reverse(m.len()));
    let mut maps = maps.into_iter();
    let mut total = maps.next().expect("at least one chunk");
    for m in maps {
        for (piece, n) in m {
            *total.entry(piece).or_default() += n;
        }
    }
    total
}

/// The distinct characters of `text`, sorted, over `parts` threads.
pub(crate) fn distinct_chars_in(text: &str, parts: usize) -> Vec<char> {
    let sets = map_chunks(text, parts, |chunk| chunk.chars().collect::<HashSet<char>>());
    let mut chars: Vec<char> = sets.into_iter().flatten().collect::<HashSet<char>>().into_iter().collect();
    chars.sort_unstable();
    chars
}

/// `tokenizer.encode(text)` over `parts` threads.
pub(crate) fn encode_in<T: Tokenizer + Sync + ?Sized>(tokenizer: &T, text: &str, parts: usize) -> Result<Vec<usize>> {
    let chunks = if tokenizer.joins_words() { split_at_lines(text, parts) } else { split_at_pieces(text, parts) };
    let pieces = run_chunks(chunks, |chunk| tokenizer.encode(chunk));
    let mut ids = Vec::with_capacity(pieces.iter().map(|p| p.as_ref().map_or(0, Vec::len)).sum());
    for p in pieces {
        ids.extend(p?);
    }
    Ok(ids)
}

/// Encodes a large text (a training corpus) on all cores: the same ids as
/// [`Tokenizer::encode`], for any number of threads. Short texts stay on one thread.
///
/// # Errors
/// As [`Tokenizer::encode`] (the error of the earliest failing part of the text).
pub fn encode_parallel<T: Tokenizer + Sync + ?Sized>(tokenizer: &T, text: &str) -> Result<Vec<usize>> {
    encode_in(tokenizer, text, workers(text.len()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tokenizer::{BpeTokenizer, ByteBpeTokenizer, CharTokenizer};
    use rust_math::Rng;

    fn text(seed: u64, n: usize) -> String {
        let alphabet: Vec<char> = "ab cdeқәө \n\t  .,ё😀x1«-9\u{301}".chars().collect();
        let mut rng = Rng::new(seed);
        (0..n).map(|_| alphabet[rng.gen_range(alphabet.len()).unwrap()]).collect()
    }

    #[test]
    fn chunks_hold_whole_pieces() {
        for seed in 0..50 {
            let t = text(seed, 300 + seed as usize * 7);
            for pre in [Pretokenizer::Space, Pretokenizer::Words] {
                let whole = pre.split(&t);
                assert_eq!(whole.concat(), t);
                for parts in [1, 2, 3, 7, 64, 1000] {
                    let chunks = split_at_pieces(&t, parts);
                    assert!(chunks.len() <= parts.max(1));
                    assert_eq!(chunks.concat(), t);
                    let joined: Vec<&str> = chunks.iter().flat_map(|c| pre.split(c)).collect();
                    assert_eq!(joined, whole, "{pre:?}, seed {seed}, {parts} parts");
                }
            }
        }
        assert_eq!(split_at_pieces("", 4), [""]);
        assert_eq!(split_at_pieces("    ", 4), ["    "]);
        assert_eq!(split_at_pieces("abc", 4), ["abc"]);
    }

    #[test]
    fn results_do_not_depend_on_the_number_of_threads() {
        let t = text(7, 20_000);
        let bpe = BpeTokenizer::train(&t, 80).unwrap();
        let byte = ByteBpeTokenizer::train(&t, 300).unwrap();
        let words = ByteBpeTokenizer::train_with(&t, 300, Pretokenizer::Words).unwrap();
        let chars = CharTokenizer::from_text(&t);
        let one = count_pieces_in(&t, 1, Pretokenizer::Space);
        let one_words = count_pieces_in(&t, 1, Pretokenizer::Words);
        for parts in [2, 5, 16] {
            assert_eq!(count_pieces_in(&t, parts, Pretokenizer::Space), one);
            assert_eq!(count_pieces_in(&t, parts, Pretokenizer::Words), one_words);
            assert_eq!(encode_in(&words, &t, parts).unwrap(), words.encode(&t).unwrap());
            assert_eq!(distinct_chars_in(&t, parts), distinct_chars_in(&t, 1));
            assert_eq!(encode_in(&bpe, &t, parts).unwrap(), bpe.encode(&t).unwrap());
            assert_eq!(encode_in(&byte, &t, parts).unwrap(), byte.encode(&t).unwrap());
            assert_eq!(encode_in(&chars, &t, parts).unwrap(), chars.encode(&t).unwrap());
        }
        // the first unknown character is reported, as without threads
        let other = format!("{t}Ж{t}ŋ");
        assert_eq!(encode_in(&chars, &other, 9).unwrap_err(), chars.encode(&other).unwrap_err());
        assert_eq!(encode_parallel(&bpe, &t).unwrap(), bpe.encode(&t).unwrap());
    }
}
