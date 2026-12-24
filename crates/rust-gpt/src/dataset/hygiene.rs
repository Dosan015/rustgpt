//! Data hygiene: near-duplicate documents (MinHash with LSH bands) and overlap with held-out or
//! benchmark texts (word n-grams).
//!
//! Texts are compared as lower-cased word sequences: a word is a maximal run of alphanumeric
//! characters (`char::is_alphanumeric`), so punctuation, spacing and case do not matter.
//!
//! **Near duplicates.** A document's shingles are its runs of [`SHINGLE_WORDS`] words (a shorter
//! document is one shingle, so it matches only the same words). Its [`Signature`] holds, for each of
//! [`PERMUTATIONS`] fixed hash functions, the smallest hash over its shingles; the share of equal
//! entries of two signatures estimates the Jaccard similarity of their shingle sets (standard error
//! ≤ 0.045). [`NearDuplicates`] finds candidates through LSH bands: the signature is cut into
//! `PERMUTATIONS / r` bands of `r` entries, and documents sharing a whole band are compared. It takes
//! the largest `r` of 16, 8, 4, 2 for which a pair at the threshold `t` is found with probability
//! `1 − (1 − tʳ)^(128/r)` ≥ 0.99 ([`rows_for`]: t 0.8 → r 4, 0.9 → 8, 0.5 → 2), and accepts a candidate
//! whose estimate reaches `t`. Everything is deterministic: no random seeds.
//!
//! **Overlap.** [`Overlap`] bans every run of `n` words (13 by default, the rule of GPT-3 and of
//! `scripts/clean_corpus.py`) of the held-out texts; a held-out text of fewer than `n` but at least
//! [`MIN_OVERLAP_WORDS`] words bans its whole word sequence (benchmark questions are short). A
//! document containing a banned sequence overlaps.

use std::collections::{BTreeSet, HashMap, HashSet};

use crate::{Error, Result};

/// Hash functions per signature.
pub const PERMUTATIONS: usize = 128;
/// The probability that a pair of similarity `t` shares at least one band of `rows` entries.
pub fn band_probability(t: f64, rows: usize) -> f64 {
    1.0 - (1.0 - t.powi(rows as i32)).powi((PERMUTATIONS / rows) as i32)
}

/// Entries per LSH band for the threshold `t` (see the module documentation).
pub fn rows_for(t: f64) -> usize {
    [16, 8, 4].into_iter().find(|&r| band_probability(t, r) >= 0.99).unwrap_or(2)
}
/// Words per shingle.
pub const SHINGLE_WORDS: usize = 5;
/// The similarity at which [`clean`] calls two questions the same (measured on the Kazakh chat
/// data, 2026-12-24: at 0.6 pairs such as «Кибербуллинг деген не және оны қалай болдырмауға болады?» /
/// «Аға, кибербуллинг деген не, және оны қалай болдырмауға болады?» (0.79) are still one question).
pub const QUESTION_THRESHOLD: f64 = 0.6;
/// The shortest held-out text (in words) that [`Overlap`] bans when it is shorter than `n`.
pub const MIN_OVERLAP_WORDS: usize = 8;

/// The lower-cased words of `text`: maximal runs of alphanumeric characters.
pub fn words(text: &str) -> Vec<String> {
    text.split(|c: char| !c.is_alphanumeric()).filter(|w| !w.is_empty()).map(str::to_lowercase).collect()
}

/// FNV-1a over the words, each followed by a separator byte that UTF-8 never contains.
fn hash_words(words: &[String]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325_u64;
    for w in words {
        for &b in w.as_bytes().iter().chain(&[0xff]) {
            h = (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    h
}

/// The splitmix64 finaliser: a bijection that mixes every input bit into every output bit.
fn mix(mut x: u64) -> u64 {
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

/// A hash of a text's word sequence: equal for texts that differ only in case, punctuation and
/// spacing. Used for exact repeats and for the validation split of `rustgpt clean`.
pub fn text_key(text: &str) -> u64 {
    mix(hash_words(&words(text)))
}

/// The MinHash signature of a document (see the module documentation).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Signature(Box<[u32; PERMUTATIONS]>);

impl Signature {
    /// The signature of `text`, `None` if it has no words.
    pub fn of(text: &str) -> Option<Self> {
        let words = words(text);
        if words.is_empty() {
            return None;
        }
        let width = SHINGLE_WORDS.min(words.len());
        let mut min = Box::new([u32::MAX; PERMUTATIONS]);
        let seeds: [u64; PERMUTATIONS] = std::array::from_fn(|i| mix((i as u64 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15)));
        for shingle in words.windows(width) {
            let h = hash_words(shingle);
            for (m, &seed) in min.iter_mut().zip(&seeds) {
                *m = (*m).min((mix(h ^ seed) >> 32) as u32);
            }
        }
        Some(Self(min))
    }

    /// The share of equal entries: an estimate of the Jaccard similarity of the shingle sets.
    pub fn similarity(&self, other: &Self) -> f64 {
        self.0.iter().zip(other.0.iter()).filter(|(a, b)| a == b).count() as f64 / PERMUTATIONS as f64
    }

    fn band_keys(&self, rows: usize) -> impl Iterator<Item = u64> + '_ {
        self.0.chunks(rows).enumerate().map(|(band, rows)| {
            let h = rows.iter().fold(band as u64, |h, &r| mix(h ^ u64::from(r)));
            mix(h ^ band as u64)
        })
    }
}

/// The signatures of many texts, computed on [`rust_math::parallel::num_threads`] threads.
pub fn signatures(texts: &[&str]) -> Vec<Option<Signature>> {
    par_map(texts, |t| Signature::of(t))
}

/// Maps `f` over `items` on the configured number of threads, in contiguous parts (order kept).
fn par_map<T: Sync, R: Send>(items: &[T], f: impl Fn(&T) -> R + Sync) -> Vec<R> {
    let threads = rust_math::parallel::num_threads().clamp(1, items.len().max(1));
    if threads == 1 {
        return items.iter().map(f).collect();
    }
    let part = items.len().div_ceil(threads);
    std::thread::scope(|s| {
        let handles: Vec<_> = items.chunks(part).map(|chunk| s.spawn(|| chunk.iter().map(&f).collect::<Vec<R>>())).collect();
        handles.into_iter().flat_map(|h| h.join().expect("a hygiene worker panicked")).collect()
    })
}

/// The documents kept so far, indexed by LSH bands.
#[derive(Debug)]
pub struct NearDuplicates {
    threshold: f64,
    rows: usize,
    kept: Vec<Signature>,
    buckets: HashMap<u64, Vec<u32>>,
}

impl NearDuplicates {
    /// An empty index that calls documents of estimated similarity ≥ `threshold` near duplicates.
    ///
    /// # Errors
    /// [`Error::Config`] unless `0 < threshold <= 1`.
    pub fn new(threshold: f64) -> Result<Self> {
        if !(threshold > 0.0 && threshold <= 1.0) {
            return Err(Error::Config(format!("the near-duplicate threshold must be in (0, 1], got {threshold}")));
        }
        Ok(Self { threshold, rows: rows_for(threshold), kept: Vec::new(), buckets: HashMap::new() })
    }

    /// The number of documents in the index.
    pub fn len(&self) -> usize {
        self.kept.len()
    }

    /// Whether the index is empty.
    pub fn is_empty(&self) -> bool {
        self.kept.is_empty()
    }

    /// The earliest indexed document similar to `sig` and its similarity, if any.
    pub fn find(&self, sig: &Signature) -> Option<(usize, f64)> {
        let mut candidates: Vec<u32> = sig.band_keys(self.rows).filter_map(|k| self.buckets.get(&k)).flatten().copied().collect();
        candidates.sort_unstable();
        candidates.dedup();
        candidates.into_iter().map(|i| (i as usize, sig.similarity(&self.kept[i as usize]))).find(|&(_, s)| s >= self.threshold)
    }

    /// Adds `sig` to the index (also when it has a near duplicate there); returns its index.
    pub fn insert(&mut self, sig: Signature) -> usize {
        let i = self.kept.len();
        for k in sig.band_keys(self.rows) {
            self.buckets.entry(k).or_default().push(i as u32);
        }
        self.kept.push(sig);
        i
    }

    /// The earliest similar document if there is one, else adds `sig` and returns `None`.
    pub fn check_and_insert(&mut self, sig: Signature) -> Option<(usize, f64)> {
        let found = self.find(&sig);
        if found.is_none() {
            self.insert(sig);
        }
        found
    }
}

/// The banned word sequences of held-out texts (see the module documentation).
#[derive(Debug, Clone)]
pub struct Overlap {
    lengths: BTreeSet<usize>,
    banned: HashSet<(usize, u64)>,
    short: usize,
}

impl Overlap {
    /// Bans the `n`-word runs of `texts` (and the whole word sequence of texts of
    /// [`MIN_OVERLAP_WORDS`]`..n` words).
    ///
    /// # Errors
    /// [`Error::Config`] if `n < MIN_OVERLAP_WORDS`.
    pub fn new<'a>(texts: impl IntoIterator<Item = &'a str>, n: usize) -> Result<Self> {
        if n < MIN_OVERLAP_WORDS {
            return Err(Error::Config(format!("the overlap length must be at least {MIN_OVERLAP_WORDS} words, got {n}")));
        }
        let mut o = Self { lengths: BTreeSet::new(), banned: HashSet::new(), short: 0 };
        for text in texts {
            let w = words(text);
            if w.len() < MIN_OVERLAP_WORDS {
                o.short += usize::from(!w.is_empty());
                continue;
            }
            let len = n.min(w.len());
            o.lengths.insert(len);
            o.banned.extend(w.windows(len).map(|g| (len, hash_words(g))));
        }
        Ok(o)
    }

    /// The number of banned word sequences.
    pub fn len(&self) -> usize {
        self.banned.len()
    }

    /// Whether nothing is banned.
    pub fn is_empty(&self) -> bool {
        self.banned.is_empty()
    }

    /// Held-out texts too short to ban (1 to `MIN_OVERLAP_WORDS - 1` words).
    pub fn too_short(&self) -> usize {
        self.short
    }

    /// Whether `text` contains a banned word sequence.
    pub fn overlaps(&self, text: &str) -> bool {
        if self.banned.is_empty() {
            return false;
        }
        let w = words(text);
        self.lengths.iter().any(|&len| w.windows(len).any(|g| self.banned.contains(&(len, hash_words(g)))))
    }

    /// [`Overlap::overlaps`] for many texts, on the configured number of threads.
    pub fn overlaps_all(&self, texts: &[&str]) -> Vec<bool> {
        par_map(texts, |t| self.overlaps(t))
    }
}

/// One document of a corpus file for [`clean`]: the text compared and the source written back.
#[derive(Debug, Clone, PartialEq)]
pub struct Record {
    /// The words that are compared: a `.txt` document, or the strings of a JSON line (without the
    /// values of `role` and `source` keys), joined by newlines.
    pub text: String,
    /// The document as it is written back: the `.txt` part or the JSON line, unchanged.
    pub raw: String,
    /// The first user message of a `{"messages": [...]}` line.
    pub question: Option<String>,
}

/// The strings of a JSON value in order, without the values of keys in `skip`.
fn strings<'a>(value: &'a super::json::Json, skip: &[&str], out: &mut Vec<&'a str>) {
    use super::json::Json;
    match value {
        Json::String(s) => out.push(s),
        Json::Array(items) => items.iter().for_each(|v| strings(v, skip, out)),
        Json::Object(fields) => fields.iter().filter(|(k, _)| !skip.contains(&k.as_str())).for_each(|(_, v)| strings(v, skip, out)),
        _ => {}
    }
}

/// Parses corpus content for [`clean`]: `jsonl` (one record per non-blank line) or plain text
/// (records separated by blank lines).
///
/// # Errors
/// [`Error::Parse`] for an invalid JSON line.
pub fn parse_records(content: &str, jsonl: bool) -> Result<Vec<Record>> {
    if !jsonl {
        let text = content.replace("\r\n", "\n");
        return Ok(text
            .split("\n\n")
            .map(|d| d.trim_matches('\n'))
            .filter(|d| !d.is_empty())
            .map(|d| Record { text: d.to_string(), raw: d.to_string(), question: None })
            .collect());
    }
    let mut out = Vec::new();
    for (i, line) in content.lines().enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        let value = super::json::parse(line).map_err(|reason| Error::Parse { line: i + 1, reason })?;
        let mut parts = Vec::new();
        strings(&value, &["role", "source"], &mut parts);
        let question = value
            .get("messages")
            .and_then(|m| m.as_array())
            .and_then(|m| m.first())
            .filter(|m| m.get("role").and_then(|r| r.as_str()) == Some("user"))
            .and_then(|m| m.get("content")?.as_str())
            .map(str::to_string);
        out.push(Record { text: parts.join("\n"), raw: line.to_string(), question });
    }
    Ok(out)
}

/// Parses held-out content for [`Overlap`]: `jsonl` gives every string of every line separately
/// (a benchmark's question, passage and answers), `tsv` every field of every row, anything else the
/// blank-line separated documents.
///
/// # Errors
/// [`Error::Parse`] for an invalid JSON line.
pub fn parse_held_out(content: &str, kind: &str) -> Result<Vec<String>> {
    match kind {
        "jsonl" => {
            let mut out = Vec::new();
            for (i, line) in content.lines().enumerate().filter(|(_, l)| !l.trim().is_empty()) {
                let value = super::json::parse(line).map_err(|reason| Error::Parse { line: i + 1, reason })?;
                let mut parts = Vec::new();
                strings(&value, &[], &mut parts);
                out.extend(parts.into_iter().map(str::to_string));
            }
            Ok(out)
        }
        "tsv" => Ok(content.lines().flat_map(|l| l.split('\t')).map(str::to_string).collect()),
        _ => Ok(parse_records(content, false)?.into_iter().map(|r| r.text).collect()),
    }
}

/// What [`clean`] decided for each record (indices into its input, in input order).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Cleaned {
    /// Records kept for training.
    pub train: Vec<usize>,
    /// Records kept for validation.
    pub val: Vec<usize>,
    /// Records without words.
    pub empty: Vec<usize>,
    /// Records sharing a banned word sequence with a held-out text.
    pub overlapping: Vec<usize>,
    /// `(record, earlier kept record)`: the same words.
    pub repeats: Vec<(usize, usize)>,
    /// `(record, earlier kept record, estimated similarity)`: near duplicates.
    pub near: Vec<(usize, usize, f64)>,
    /// Validation records moved to training because a training record asks a near-duplicate
    /// question (similarity ≥ [`QUESTION_THRESHOLD`]).
    pub moved: usize,
}

/// Cleans a corpus: drops records without words, records overlapping a held-out text, exact
/// repeats and near duplicates of earlier kept records (similarity ≥ `threshold`). With
/// `val_fraction`, a fixed share of the kept records (chosen by a hash of their words, so the same
/// record goes to the same side in any file) is set aside for validation; a validation conversation
/// whose first question is a near duplicate (≥ [`QUESTION_THRESHOLD`]) of a training conversation's
/// goes to training instead.
/// Near duplicates are removed across both sides, so validation has no near copy in training.
///
/// # Errors
/// [`Error::Config`] for a threshold outside (0, 1] or a fraction outside (0, 1).
pub fn clean(records: &[Record], overlap: &Overlap, threshold: f64, val_fraction: Option<f64>) -> Result<Cleaned> {
    if let Some(f) = val_fraction.filter(|f| !(*f > 0.0 && *f < 1.0)) {
        return Err(Error::Config(format!("the validation fraction must be in (0, 1), got {f}")));
    }
    let mut index = NearDuplicates::new(threshold)?;
    let texts: Vec<&str> = records.iter().map(|r| r.text.as_str()).collect();
    let sigs = signatures(&texts);
    let overlaps = overlap.overlaps_all(&texts);
    let mut out = Cleaned::default();
    let mut seen: HashMap<u64, usize> = HashMap::new();
    let mut kept = Vec::new();
    for (i, sig) in sigs.into_iter().enumerate() {
        let Some(sig) = sig else {
            out.empty.push(i);
            continue;
        };
        if overlaps[i] {
            out.overlapping.push(i);
            continue;
        }
        let key = text_key(&records[i].text);
        if let Some(&first) = seen.get(&key) {
            out.repeats.push((i, first));
            continue;
        }
        if let Some((j, s)) = index.check_and_insert(sig) {
            out.near.push((i, kept[j], s));
            continue;
        }
        seen.insert(key, i);
        kept.push(i);
    }
    let Some(fraction) = val_fraction else {
        out.train = kept;
        return Ok(out);
    };
    let limit = (fraction * 1e6).round() as u64;
    let (val, train): (Vec<usize>, Vec<usize>) = kept.into_iter().partition(|&i| text_key(&records[i].text) % 1_000_000 < limit);
    let question = |i: usize| records[i].question.as_deref().and_then(Signature::of);
    let mut asked = NearDuplicates::new(QUESTION_THRESHOLD)?;
    let questions: Vec<&str> = train.iter().filter_map(|&i| records[i].question.as_deref()).collect();
    for sig in signatures(&questions).into_iter().flatten() {
        asked.insert(sig);
    }
    let (moved, val): (Vec<usize>, Vec<usize>) = val.into_iter().partition(|&i| question(i).is_some_and(|q| asked.find(&q).is_some()));
    out.moved = moved.len();
    out.train = train;
    out.train.extend(moved);
    out.train.sort_unstable();
    out.val = val;
    Ok(out)
}
