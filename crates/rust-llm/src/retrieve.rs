//! Retrieval for chat (SPEC §5h P1-6): a BM25 index of passages from a document collection
//! (e.g. Kazakh Wikipedia), so that `chat --docs` and `eval --docs` can put the passages most
//! related to a question in front of it.
//!
//! **Passages.** Each document is cut at sentence ends (`.`, `!`, `?` followed by a space) into
//! passages of at most `passage_chars` characters (a longer sentence is cut at a space); every
//! passage starts with the document's title on its own line, and the title's words are indexed with
//! it. Line breaks inside a document become spaces (dumps break lines inside sentences).
//! With `title_weight` w, each title term counts w times in the passage's term frequency and length
//! (a crude BM25F: a question naming a country should reach that country's article first).
//!
//! **Terms.** A term is a lower-cased word (a maximal run of alphanumeric characters) cut to its
//! first `prefix` characters (0 = whole words). Kazakh adds suffixes (`Францияның`, `Францияда`):
//! a fixed prefix is a crude stemmer that needs no word list.
//!
//! **Scoring.** Okapi BM25 with k1 = 1.2, b = 0.75 and idf = ln(1 + (N − df + 0.5) / (df + 0.5)),
//! each distinct query term once. Scores are summed in f64 in the order of the query's terms;
//! ties go to the lower passage number. Deterministic.
//!
//! **Named documents** (version 2). A document is named by the query when each of its title
//! words (whole, lower-cased) begins a word of the query: «Францияның астанасы» names «Франция»
//! (a suffix may follow), but «қалай» does not name «Қалайы» and «антонимі» not «Антонов», which
//! 5-character prefixes would confuse. A named document adds `title_boost` × the sum of its title
//! words' term idf to every one of its passages ([`Index::set_title_boost`]). BM25 alone ranks
//! passages full of the question's common words («қай», «қала», «астана») above the named article.
//!
//! **Match.** [`Hit::matched`] is the share of the query's idf sum whose terms the passage holds (0 to 1;
//! a term the collection does not have counts with the idf of df = 0, so no passage matches it).
//! Unlike the score it compares between queries. [`Index::set_min_match`] leaves out the best
//! passages below a limit: an unrelated passage can turn a right answer into a wrong one.
//!
//! **File** (`.bm25`, little-endian, version 1): `RBM25\0\0\0`, u32 version, u32 prefix, u32 title
//! weight, u64
//! passages N, u64 terms T, u64 total passage length (terms); the term table, sorted by bytes: per
//! term u16 byte length, the bytes, u32 df, u64 first posting; the postings, per term `df` entries of
//! u32 passage and u16 term frequency (capped at 65 535), passages ascending; N u32 passage lengths
//! (terms); N + 1 u64 offsets into the text; the UTF-8 text of the passages; since version 2 the
//! documents: u64 D, per document u32 first passage, u32 passage count (in order, together exactly
//! the N passages), u16 number of distinct title words (lower-cased, whole), then each as u16 byte
//! length and the bytes.
//! Version 1 files have no document table and get no title boost. [`Index::open`] checks
//! every size, offset and order against the file before use; postings and passage texts are read
//! from the file when a query needs them, so memory holds only the term table and the lengths.

use std::collections::HashMap;
use std::fs::File;
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::path::Path;
use std::sync::Mutex;

use crate::{Error, Result};

const MAGIC: &[u8; 8] = b"RBM25\0\0\0";
const VERSION: u32 = 2;
/// Most distinct words kept from one title.
const MAX_TITLE_TERMS: usize = 64;
const K1: f64 = 1.2;
const B: f64 = 0.75;
const POSTING_BYTES: u64 = 6;

/// Default characters per passage.
pub const PASSAGE_CHARS: usize = 500;
/// Default term prefix length in characters.
pub const PREFIX: usize = 5;
/// Default weight of title terms.
pub const TITLE_WEIGHT: usize = 1;

/// Default weight of a named document's title idf sum (see the module docs). Chosen on
/// `kk_eval_dev.jsonl` (answer in the top 3 passages of the Kazakh Wikipedia index, 0 / 0.5 / 1 /
/// 2 / 4: 21 / 23 / 25 / 27 / 24 of 48); on `kk_eval_test.jsonl` 2 gives 81 of 141 (0: 78).
pub const TITLE_BOOST: f64 = 2.0;
/// Default lowest [`Hit::matched`] of a passage: 0 keeps all.
pub const MIN_MATCH: f64 = 0.0;

/// The terms of `text` (see the module documentation).
pub fn terms(text: &str, prefix: usize) -> Vec<String> {
    text.split(|c: char| !c.is_alphanumeric())
        .filter(|w| !w.is_empty())
        .map(|w| {
            let w = w.to_lowercase();
            if prefix == 0 { w } else { w.chars().take(prefix).collect() }
        })
        .collect()
}

/// Cuts a document into passages of at most `max_chars` characters (see the module documentation),
/// each starting with `title` and a line break. `max_chars` must be > 0.
pub fn passages(title: &str, text: &str, max_chars: usize) -> Vec<String> {
    let flat: String = text.split_whitespace().collect::<Vec<_>>().join(" ");
    // sentences: up to and including an end mark that a space follows
    let mut sentences = Vec::new();
    let mut start = 0;
    let chars: Vec<(usize, char)> = flat.char_indices().collect();
    for (k, &(i, c)) in chars.iter().enumerate() {
        if matches!(c, '.' | '!' | '?') && chars.get(k + 1).is_some_and(|&(_, n)| n == ' ') {
            sentences.push(&flat[start..i + c.len_utf8()]);
            start = i + c.len_utf8() + 1;
        }
    }
    if start < flat.len() {
        sentences.push(&flat[start..]);
    }
    let mut pieces: Vec<String> = Vec::new();
    for s in sentences {
        let mut rest = s;
        while rest.chars().count() > max_chars {
            // cut at the last space within the limit, else hard at the limit
            let limit = rest.char_indices().nth(max_chars).map_or(rest.len(), |(i, _)| i);
            let cut = rest[..limit].rfind(' ').filter(|&c| c > 0).unwrap_or(limit);
            pieces.push(rest[..cut].to_string());
            rest = rest[cut..].trim_start();
        }
        if !rest.is_empty() {
            pieces.push(rest.to_string());
        }
    }
    let mut out: Vec<String> = Vec::new();
    let mut current = String::new();
    for p in pieces {
        if !current.is_empty() && current.chars().count() + 1 + p.chars().count() > max_chars {
            out.push(std::mem::take(&mut current));
        }
        if !current.is_empty() {
            current.push(' ');
        }
        current.push_str(&p);
    }
    if !current.is_empty() {
        out.push(current);
    }
    out.into_iter().map(|p| format!("{title}\n{p}")).collect()
}

/// What [`build`] wrote.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BuildStats {
    /// Documents read.
    pub documents: usize,
    /// Passages indexed.
    pub passages: usize,
    /// Distinct terms.
    pub terms: usize,
    /// Bytes written.
    pub bytes: u64,
}

/// Builds an index of `documents` (`(title, text)`) at `path` (written to `<path>.tmp`, then
/// renamed).
///
/// # Errors
/// [`Error::Config`] for `passage_chars` or `title_weight` = 0 (or above 1000), no passages, more than `u32::MAX` passages or a term
/// longer than 65 535 bytes; [`Error::Io`] from writing.
pub fn build(documents: impl IntoIterator<Item = (String, String)>, path: &Path, prefix: usize, passage_chars: usize, title_weight: usize) -> Result<BuildStats> {
    if passage_chars == 0 {
        return Err(Error::Config("passage length must be at least 1 character".into()));
    }
    if !(1..=1000).contains(&title_weight) {
        return Err(Error::Config(format!("title weight must be 1 to 1000, not {title_weight}")));
    }
    let mut texts: Vec<String> = Vec::new();
    let mut documents_read = 0;
    // (first passage, passage count, distinct title terms) per document with passages
    let mut docs: Vec<(u32, u32, Vec<String>)> = Vec::new();
    for (title, text) in documents {
        documents_read += 1;
        let first = texts.len();
        texts.extend(passages(&title, &text, passage_chars));
        if texts.len() > first {
            let mut title_terms: Vec<String> = Vec::new();
            for t in terms(&title, 0) {
                if !title_terms.contains(&t) && title_terms.len() < MAX_TITLE_TERMS {
                    title_terms.push(t);
                }
            }
            let to_u32 = |x: usize| u32::try_from(x).map_err(|_| Error::Config("more than 2³² passages".into()));
            docs.push((to_u32(first)?, to_u32(texts.len() - first)?, title_terms));
        }
    }
    if texts.is_empty() {
        return Err(Error::Config("no passages to index".into()));
    }
    let n = u32::try_from(texts.len()).map_err(|_| Error::Config("more than 2³² passages".into()))?;
    let threads = rust_math::parallel::num_threads().max(1);
    let count = |t: &String| {
        // the passage's terms counted, in first-appearance order
        let mut order: Vec<(String, u32)> = Vec::new();
        let mut at: HashMap<String, usize> = HashMap::new();
        let (title, body) = t.split_once('\n').unwrap_or(("", t.as_str()));
        let weighted = terms(title, prefix).into_iter().map(|w| (w, title_weight as u32)).chain(terms(body, prefix).into_iter().map(|w| (w, 1)));
        for (term, n) in weighted {
            match at.get(&term) {
                Some(&i) => order[i].1 += n,
                None => {
                    at.insert(term.clone(), order.len());
                    order.push((term, n));
                }
            }
        }
        order
    };
    let mut lengths: Vec<u32> = Vec::with_capacity(texts.len());
    let mut postings: HashMap<String, Vec<(u32, u16)>> = HashMap::new();
    // in blocks, so that only one block's term lists are held at a time; merged in passage order
    for (b, block) in texts.chunks(threads * 4096).enumerate() {
        let part = block.len().div_ceil(threads);
        let counted: Vec<Vec<(String, u32)>> = std::thread::scope(|s| {
            let handles: Vec<_> = block.chunks(part).map(|chunk| s.spawn(move || chunk.iter().map(count).collect::<Vec<_>>())).collect();
            handles.into_iter().flat_map(|h| h.join().expect("an index worker panicked")).collect()
        });
        for (i, list) in counted.into_iter().enumerate() {
            let p = (b * threads * 4096 + i) as u32;
            lengths.push(list.iter().map(|(_, f)| *f).sum());
            for (term, f) in list {
                postings.entry(term).or_default().push((p, f.min(u32::from(u16::MAX)) as u16));
            }
        }
    }
    let mut table: Vec<(String, Vec<(u32, u16)>)> = postings.into_iter().collect();
    table.sort_unstable_by(|a, b| a.0.as_bytes().cmp(b.0.as_bytes()));
    if let Some((t, _)) = table.iter().find(|(t, _)| t.len() > usize::from(u16::MAX)) {
        return Err(Error::Config(format!("term of {} bytes is too long", t.len())));
    }

    let tmp = std::path::PathBuf::from(format!("{}.tmp", path.display()));
    let result = (|| -> Result<u64> {
        let mut w = BufWriter::new(File::create(&tmp)?);
        w.write_all(MAGIC)?;
        w.write_all(&VERSION.to_le_bytes())?;
        w.write_all(&(prefix as u32).to_le_bytes())?;
        w.write_all(&(title_weight as u32).to_le_bytes())?;
        w.write_all(&u64::from(n).to_le_bytes())?;
        w.write_all(&(table.len() as u64).to_le_bytes())?;
        w.write_all(&lengths.iter().map(|&l| u64::from(l)).sum::<u64>().to_le_bytes())?;
        let mut first = 0u64;
        for (term, list) in &table {
            w.write_all(&(term.len() as u16).to_le_bytes())?;
            w.write_all(term.as_bytes())?;
            w.write_all(&(list.len() as u32).to_le_bytes())?;
            w.write_all(&first.to_le_bytes())?;
            first += list.len() as u64;
        }
        for (_, list) in &table {
            for &(p, f) in list {
                w.write_all(&p.to_le_bytes())?;
                w.write_all(&f.to_le_bytes())?;
            }
        }
        for l in &lengths {
            w.write_all(&l.to_le_bytes())?;
        }
        let mut offset = 0u64;
        w.write_all(&offset.to_le_bytes())?;
        for t in &texts {
            offset += t.len() as u64;
            w.write_all(&offset.to_le_bytes())?;
        }
        for t in &texts {
            w.write_all(t.as_bytes())?;
        }
        w.write_all(&(docs.len() as u64).to_le_bytes())?;
        for (first, count, title_terms) in &docs {
            w.write_all(&first.to_le_bytes())?;
            w.write_all(&count.to_le_bytes())?;
            w.write_all(&(title_terms.len() as u16).to_le_bytes())?;
            for t in title_terms {
                w.write_all(&(t.len() as u16).to_le_bytes())?;
                w.write_all(t.as_bytes())?;
            }
        }
        w.flush()?;
        Ok(w.get_ref().metadata()?.len())
    })();
    match result {
        Ok(bytes) => {
            std::fs::rename(&tmp, path)?;
            Ok(BuildStats { documents: documents_read, passages: texts.len(), terms: table.len(), bytes })
        }
        Err(e) => {
            let _ = std::fs::remove_file(&tmp);
            Err(e)
        }
    }
}

/// One retrieved passage.
#[derive(Debug, Clone, PartialEq)]
pub struct Hit {
    /// Passage number.
    pub passage: u32,
    /// BM25 score.
    pub score: f64,
    /// Share of the query's idf sum whose terms the passage holds (0 to 1).
    pub matched: f64,
    /// The document's title.
    pub title: String,
    /// The passage without its title line.
    pub text: String,
}

struct Term {
    df: u32,
    first: u64,
}

/// An opened index (see the module documentation).
pub struct Index {
    file: Mutex<File>,
    prefix: usize,
    title_weight: usize,
    terms: HashMap<String, Term>,
    lengths: Vec<u32>,
    average: f64,
    postings_at: u64,
    offsets_at: u64,
    text_at: u64,
    text_len: u64,
    /// Per document: first passage, passage count, distinct title words (version 2).
    documents: Vec<(u32, u32, u16)>,
    /// A title word's term (its prefix) → (document, the whole word) for every title holding it.
    titled: HashMap<String, Vec<(u32, String)>>,
    title_boost: f64,
    min_match: f64,
}

impl std::fmt::Debug for Index {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Index").field("passages", &self.lengths.len()).field("terms", &self.terms.len()).field("prefix", &self.prefix).finish()
    }
}

/// Reads exactly `n` bytes, checked against what is left of the file first.
fn take(r: &mut impl Read, left: &mut u64, n: u64, path: &Path, what: &str) -> Result<Vec<u8>> {
    if n > *left {
        return Err(Error::Format(format!("{}: truncated {what}", path.display())));
    }
    *left -= n;
    let mut buf = vec![0; n as usize];
    r.read_exact(&mut buf)?;
    Ok(buf)
}

fn u16_at(b: &[u8], i: usize) -> u16 {
    u16::from_le_bytes([b[i], b[i + 1]])
}

fn u32_at(b: &[u8], i: usize) -> u32 {
    u32::from_le_bytes(b[i..i + 4].try_into().expect("4 bytes"))
}

fn u64_at(b: &[u8], i: usize) -> u64 {
    u64::from_le_bytes(b[i..i + 8].try_into().expect("8 bytes"))
}

impl Index {
    /// Opens and validates an index file.
    ///
    /// # Errors
    /// [`Error::Io`] if it cannot be read; [`Error::Format`] (starting with the path) for a wrong
    /// magic or version, a truncated file, terms out of order or not UTF-8, postings that do not add
    /// up, offsets out of order or past the text, or trailing bytes.
    pub fn open(path: &Path) -> Result<Self> {
        let bad = |what: String| Error::Format(format!("{}: {what}", path.display()));
        let mut file = File::open(path)?;
        let size = file.metadata()?.len();
        let mut left = size;
        let mut r = std::io::BufReader::new(&mut file);
        let header = take(&mut r, &mut left, 44, path, "header")?;
        if &header[..8] != MAGIC {
            return Err(bad("not a BM25 index".into()));
        }
        let version = u32_at(&header, 8);
        if !(1..=VERSION).contains(&version) {
            return Err(bad(format!("index version {version}, this program reads 1 to {VERSION}")));
        }
        let (prefix, title_weight) = (u32_at(&header, 12) as usize, u32_at(&header, 16) as usize);
        if title_weight == 0 {
            return Err(bad("title weight 0".into()));
        }
        let (n, t, total) = (u64_at(&header, 20), u64_at(&header, 28), u64_at(&header, 36));
        // every term takes at least 14 bytes and every passage 12
        if n == 0 || n > u64::from(u32::MAX) || n.saturating_mul(12) > left || t.saturating_mul(14) > left {
            return Err(bad(format!("{n} passages and {t} terms do not fit the file")));
        }
        let mut terms = HashMap::with_capacity(t as usize);
        let mut previous: Option<Vec<u8>> = None;
        let mut postings = 0u64;
        for _ in 0..t {
            let len = u16_at(&take(&mut r, &mut left, 2, path, "term table")?, 0);
            let bytes = take(&mut r, &mut left, u64::from(len), path, "term table")?;
            let rest = take(&mut r, &mut left, 12, path, "term table")?;
            let (df, first) = (u32_at(&rest, 0), u64_at(&rest, 4));
            if previous.as_ref().is_some_and(|p| *p >= bytes) {
                return Err(bad("terms are not in order".into()));
            }
            if df == 0 || u64::from(df) > n || first != postings {
                return Err(bad("term postings do not add up".into()));
            }
            postings += u64::from(df);
            let term = String::from_utf8(bytes.clone()).map_err(|_| bad("a term is not UTF-8".into()))?;
            terms.insert(term, Term { df, first });
            previous = Some(bytes);
        }
        let postings_at = size - left;
        let postings_bytes = postings.checked_mul(POSTING_BYTES).filter(|&b| b <= left).ok_or_else(|| bad("truncated postings".into()))?;
        r.seek_relative(postings_bytes as i64)?;
        left -= postings_bytes;
        let raw = take(&mut r, &mut left, 4 * n, path, "passage lengths")?;
        let lengths: Vec<u32> = (0..n as usize).map(|i| u32_at(&raw, 4 * i)).collect();
        if lengths.iter().map(|&l| u64::from(l)).sum::<u64>() != total {
            return Err(bad("passage lengths do not add up".into()));
        }
        let offsets_at = size - left;
        let raw = take(&mut r, &mut left, 8 * (n + 1), path, "passage offsets")?;
        let text_at = size - left;
        let offsets = (0..=n as usize).map(|i| u64_at(&raw, 8 * i));
        let mut last = None;
        for o in offsets {
            if last.is_none() && o != 0 || last.is_some_and(|l| o < l) {
                return Err(bad("passage offsets are out of order".into()));
            }
            last = Some(o);
        }
        let text_len = last.expect("n + 1 offsets");
        if version == 1 && text_len != left || text_len > left {
            return Err(bad("passage offsets do not match the text".into()));
        }
        let (mut documents, mut titled) = (Vec::new(), HashMap::<String, Vec<(u32, String)>>::new());
        if version >= 2 {
            r.seek_relative(text_len as i64)?;
            left -= text_len;
            let d = u64_at(&take(&mut r, &mut left, 8, path, "document table")?, 0);
            // every document takes at least 10 bytes and one passage
            if d > n || d.saturating_mul(10) > left {
                return Err(bad(format!("{d} documents do not fit the file")));
            }
            let mut next = 0u64;
            for doc in 0..d as u32 {
                let head = take(&mut r, &mut left, 10, path, "document table")?;
                let (first, count, k) = (u32_at(&head, 0), u32_at(&head, 4), u16_at(&head, 8));
                if u64::from(first) != next || count == 0 || usize::from(k) > MAX_TITLE_TERMS {
                    return Err(bad("documents do not cover the passages in order".into()));
                }
                next += u64::from(count);
                for _ in 0..k {
                    let len = u16_at(&take(&mut r, &mut left, 2, path, "document table")?, 0);
                    let bytes = take(&mut r, &mut left, u64::from(len), path, "document table")?;
                    let word = String::from_utf8(bytes).map_err(|_| bad("a title word is not UTF-8".into()))?;
                    let term = self::terms(&word, prefix);
                    if term.len() != 1 || word.chars().any(|c| !c.is_alphanumeric()) || word.to_lowercase() != word {
                        return Err(bad(format!("{word:?} is not a lower-case title word")));
                    }
                    let list = titled.entry(term.into_iter().next().expect("one")).or_default();
                    if list.iter().any(|(d, w)| *d == doc && *w == word) {
                        return Err(bad("a title word is repeated".into()));
                    }
                    list.push((doc, word));
                }
                documents.push((first, count, k));
            }
            if next != n || left != 0 {
                return Err(bad("documents do not cover the passages in order".into()));
            }
        }
        drop(r);
        let average = (total as f64 / n as f64).max(1.0);
        Ok(Self {
            file: Mutex::new(file),
            prefix,
            title_weight,
            terms,
            lengths,
            average,
            postings_at,
            offsets_at,
            text_at,
            text_len,
            documents,
            titled,
            title_boost: TITLE_BOOST,
            min_match: MIN_MATCH,
        })
    }

    /// Documents in the table (0 for a version 1 file, which has none).
    pub fn documents(&self) -> usize {
        self.documents.len()
    }

    /// The weight of a named document's title idf sum ([`TITLE_BOOST`] by default; 0 = off).
    pub fn title_boost(&self) -> f64 {
        self.title_boost
    }

    /// Sets the title boost (see the module docs). A version 1 file has no titles: no effect.
    ///
    /// # Errors
    /// [`Error::Config`] for a negative or non-finite weight.
    pub fn set_title_boost(&mut self, boost: f64) -> Result<()> {
        if !(boost.is_finite() && boost >= 0.0) {
            return Err(Error::Config(format!("the title boost must be ≥ 0, not {boost}")));
        }
        self.title_boost = boost;
        Ok(())
    }

    /// The lowest [`Hit::matched`] a passage may have ([`MIN_MATCH`] by default; 0 = keep all).
    pub fn min_match(&self) -> f64 {
        self.min_match
    }

    /// Sets the lowest match: [`Index::search`] leaves out those of its `top` passages that are below it.
    ///
    /// # Errors
    /// [`Error::Config`] unless `0 ≤ min ≤ 1`.
    pub fn set_min_match(&mut self, min: f64) -> Result<()> {
        if !(0.0..=1.0).contains(&min) {
            return Err(Error::Config(format!("the lowest match must be from 0 to 1, not {min}")));
        }
        self.min_match = min;
        Ok(())
    }

    /// Passages in the index.
    pub fn passages(&self) -> usize {
        self.lengths.len()
    }

    /// Distinct terms in the index.
    pub fn terms(&self) -> usize {
        self.terms.len()
    }

    /// The term prefix length the index was built with.
    pub fn prefix(&self) -> usize {
        self.prefix
    }

    /// The weight of title terms the index was built with.
    pub fn title_weight(&self) -> usize {
        self.title_weight
    }

    fn read_at(&self, at: u64, len: u64) -> Result<Vec<u8>> {
        let mut f = self.file.lock().map_err(|_| Error::Io("index file lock poisoned".into()))?;
        f.seek(SeekFrom::Start(at))?;
        let mut buf = vec![0; len as usize];
        f.read_exact(&mut buf)?;
        Ok(buf)
    }

    /// The text of passage `p` (title line, then the passage).
    ///
    /// # Errors
    /// [`Error::Config`] for a passage number out of range; [`Error::Io`]; [`Error::Format`] for a
    /// passage that is not UTF-8.
    pub fn passage(&self, p: u32) -> Result<String> {
        if p as usize >= self.lengths.len() {
            return Err(Error::Config(format!("passage {p} of {}", self.lengths.len())));
        }
        let raw = self.read_at(self.offsets_at + 8 * u64::from(p), 16)?;
        let (start, end) = (u64_at(&raw, 0), u64_at(&raw, 8));
        debug_assert!(end <= self.text_len);
        String::from_utf8(self.read_at(self.text_at + start, end - start)?).map_err(|_| Error::Format(format!("passage {p} is not UTF-8")))
    }

    /// The `top` best passages for `query`, best first (fewer if fewer contain a
    /// query term or some are below [`Index::min_match`]; none take their place).
    ///
    /// # Errors
    /// [`Error::Io`] while reading; [`Error::Format`] for a posting that names a passage out of range.
    pub fn search(&self, query: &str, top: usize) -> Result<Vec<Hit>> {
        let mut seen = std::collections::HashSet::new();
        let n = self.lengths.len() as f64;
        let idf = |df: u32| (1.0 + (n - f64::from(df) + 0.5) / (f64::from(df) + 0.5)).ln();
        // passage → (score, idf sum of the query terms it holds)
        let mut scores: HashMap<u32, (f64, f64)> = HashMap::new();
        let mut whole = 0.0;
        // (document, title word) pairs that some query word begins with, with the word's term idf
        let mut named: HashMap<u32, (u16, f64)> = HashMap::new();
        if self.title_boost > 0.0 {
            let words = terms(query, 0);
            let mut matched = std::collections::HashSet::new();
            for word in &words {
                let Some(term) = terms(word, self.prefix).into_iter().next() else { continue };
                let Some(t) = self.terms.get(&term) else { continue };
                for (d, w) in self.titled.get(&term).map_or(&[][..], Vec::as_slice) {
                    if word.starts_with(w.as_str()) && matched.insert((*d, w.as_str())) {
                        let e = named.entry(*d).or_insert((0, 0.0));
                        e.0 += 1;
                        e.1 += idf(t.df);
                    }
                }
            }
        }
        for term in terms(query, self.prefix) {
            if !seen.insert(term.clone()) {
                continue;
            }
            let Some(t) = self.terms.get(&term) else {
                whole += idf(0);
                continue;
            };
            let idf = idf(t.df);
            whole += idf;
            let raw = self.read_at(self.postings_at + POSTING_BYTES * t.first, POSTING_BYTES * u64::from(t.df))?;
            for e in raw.chunks_exact(POSTING_BYTES as usize) {
                let (p, f) = (u32_at(e, 0), f64::from(u16_at(e, 4)));
                let len = *self.lengths.get(p as usize).ok_or_else(|| Error::Format(format!("posting names passage {p} of {}", self.lengths.len())))?;
                let norm = K1 * (1.0 - B + B * f64::from(len) / self.average);
                let e = scores.entry(p).or_insert((0.0, 0.0));
                e.0 += idf * f * (K1 + 1.0) / (f + norm);
                e.1 += idf;
            }
        }
        // documents whose every title word the query names, in document order (sums are then
        // added in a fixed order)
        let mut named: Vec<(u32, f64)> = named.into_iter().filter(|(d, (k, _))| *k == self.documents[*d as usize].2).map(|(d, (_, s))| (d, s)).collect();
        named.sort_unstable_by_key(|&(d, _)| d);
        for (d, idf_sum) in named {
            let (first, count, _) = self.documents[d as usize];
            for p in first..first + count {
                scores.entry(p).or_insert((0.0, 0.0)).0 += self.title_boost * idf_sum;
            }
        }
        let mut ranked: Vec<(u32, (f64, f64))> = scores.into_iter().collect();
        ranked.sort_unstable_by(|a, b| b.1.0.total_cmp(&a.1.0).then(a.0.cmp(&b.0)));
        ranked
            .into_iter()
            .take(top)
            // every term's sum in the same order, so a passage with all terms gives exactly 1
            .map(|(passage, (score, held))| (passage, score, held / whole))
            .filter(|&(_, _, matched)| matched >= self.min_match)
            .map(|(passage, score, matched)| {
                let full = self.passage(passage)?;
                let (title, text) = full.split_once('\n').unwrap_or(("", full.as_str()));
                Ok(Hit { passage, score, matched, title: title.to_string(), text: text.to_string() })
            })
            .collect()
    }
}

/// The user message with retrieved passages in front of the question (Kazakh instructions).
pub fn with_passages(question: &str, hits: &[Hit]) -> String {
    if hits.is_empty() {
        return question.to_string();
    }
    let mut s = String::from("Төмендегі мәтіндер сұраққа жауап беруге көмектесуі мүмкін (олар Уикипедиядан алынды, сұраққа қатысы болмауы да мүмкін).\n\n");
    for (i, h) in hits.iter().enumerate() {
        s.push_str(&format!("[{}] {}: {}\n\n", i + 1, h.title, h.text));
    }
    s.push_str("Сұрақ: ");
    s.push_str(question);
    s
}
