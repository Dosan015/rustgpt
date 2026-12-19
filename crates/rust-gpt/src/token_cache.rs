//! A cache of tokenized corpora, so that repeated runs on the same text skip tokenizer
//! training and encoding.
//!
//! A cache is a directory (by default `<corpus>.cache` next to the corpus file) with two
//! kinds of entries, both named after a hash of the loaded corpus text:
//!
//! | File | Contents |
//! |---|---|
//! | `<text>-<kind>.json` | the tokenizer trained on the text (`kind`: `char`, `bpe-N`, `byte-bpe-N`, with `-words` for [`Pretokenizer::Words`]) |
//! | `<text>-<tokenizer>.tokens` | the text's token ids under that tokenizer |
//!
//! `.tokens` layout (little-endian): `RGTK`, `u32` version 1, `u64` text hash, `u64` text
//! length in bytes, `u64` tokenizer hash, `u64` token count, then the ids as `u32`.
//!
//! Everything read from the cache is checked against the text and tokenizer it is meant
//! for (hashes, length, ids below the vocabulary size); an entry that does not match or
//! is damaged is rebuilt and overwritten. Writing is best effort: a cache that cannot be
//! written (e.g. a read-only directory) is reported, not fatal.

use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};

use crate::cli::{build_tokenizer, TokenizerKind};
use crate::tokenizer::special::{encode_corpus, without_marks};
use crate::tokenizer::{encode_parallel, AnyTokenizer, Case, Pretokenizer, Tokenizer};
use crate::Result;

const MAGIC: &[u8; 4] = b"RGTK";
const VERSION: u32 = 1;
const HEADER: usize = 4 + 4 + 8 * 4;
/// Text is hashed in pieces of this size (in parallel); the hash does not depend on threads.
const HASH_CHUNK: usize = 1 << 24;

/// Where an entry came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Source {
    /// Read from the cache.
    Cached,
    /// Computed and stored in the cache.
    Stored,
    /// Computed; there is no cache, or storing it failed (see [`Prepared::warning`]).
    Computed,
}

/// A tokenizer and the corpus tokens, with where each came from.
#[derive(Debug, Clone)]
pub struct Prepared {
    /// The tokenizer (trained on the text, or read from the cache).
    pub tokenizer: AnyTokenizer,
    /// The text's token ids.
    pub tokens: Vec<usize>,
    /// Where the tokenizer came from.
    pub tokenizer_source: Source,
    /// Where the tokens came from.
    pub tokens_source: Source,
    /// Why a cache entry could not be written, if it could not.
    pub warning: Option<String>,
}

impl Prepared {
    /// A short note for the log, e.g. "tokenizer and tokens from the cache".
    pub fn summary(&self) -> String {
        let s = |x: Source| match x {
            Source::Cached => "from the cache",
            Source::Stored => "built and cached",
            Source::Computed => "built",
        };
        let mut note = if self.tokenizer_source == self.tokens_source {
            format!("tokenizer and tokens {}", s(self.tokens_source))
        } else {
            format!("tokenizer {}, tokens {}", s(self.tokenizer_source), s(self.tokens_source))
        };
        if let Some(w) = &self.warning {
            note.push_str(&format!(" (cache not written: {w})"));
        }
        note
    }
}

/// The default cache directory of a corpus file: `<file>.cache` beside it.
pub fn default_dir(data: &Path) -> PathBuf {
    let mut name = data.file_name().map(|n| n.to_os_string()).unwrap_or_default();
    name.push(".cache");
    data.with_file_name(name)
}

/// FNV-1a over `bytes`, continuing from `h`.
fn fnv(mut h: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

const FNV_START: u64 = 0xcbf2_9ce4_8422_2325;

/// A 64-bit hash of `text`: FNV-1a of its length and of the FNV-1a hashes of its 16 MiB
/// pieces (computed in parallel).
pub fn text_hash(text: &str) -> u64 {
    let bytes = text.as_bytes();
    let pieces: Vec<&[u8]> = bytes.chunks(HASH_CHUNK).collect();
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get()).min(pieces.len()).max(1);
    let per = pieces.len().div_ceil(threads).max(1);
    let hashes: Vec<u64> = std::thread::scope(|s| {
        let handles: Vec<_> = pieces.chunks(per).map(|group| s.spawn(move || group.iter().map(|p| fnv(FNV_START, p)).collect::<Vec<_>>())).collect();
        handles.into_iter().flat_map(|h| h.join().expect("hash worker panicked")).collect()
    });
    let mut h = fnv(FNV_START, &(bytes.len() as u64).to_le_bytes());
    for x in hashes {
        h = fnv(h, &x.to_le_bytes());
    }
    h
}

fn kind_name(kind: TokenizerKind) -> String {
    match kind {
        TokenizerKind::Char => "char".into(),
        TokenizerKind::Bpe(n, pre) => format!("bpe-{n}{}", pre_suffix(pre)),
        TokenizerKind::ByteBpe(n, pre, case) => format!("byte-bpe-{n}{}{}", pre_suffix(pre), case_suffix(case)),
        TokenizerKind::UnigramPhrases(n, phrases) => format!("unigram-{n}-words-phrases-{phrases}"),
        TokenizerKind::Unigram(n, pre, case) => format!("unigram-{n}{}{}", pre_suffix(pre), case_suffix(case)),
    }
}

/// `""` for the original pre-tokenizer, so existing cache entries keep their names.
fn pre_suffix(pre: Pretokenizer) -> String {
    match pre {
        Pretokenizer::Space => String::new(),
        p => format!("-{}", p.name()),
    }
}

/// `""` without case markers, so existing cache entries keep their names.
fn case_suffix(case: Case) -> String {
    match case {
        Case::Keep => String::new(),
        c => format!("-case-{}", c.name()),
    }
}

fn same_kind(t: &AnyTokenizer, kind: TokenizerKind) -> bool {
    match (t, kind) {
        (AnyTokenizer::Char(_), TokenizerKind::Char) => true,
        (AnyTokenizer::Bpe(t), TokenizerKind::Bpe(_, pre)) => t.pretokenizer() == pre,
        (AnyTokenizer::ByteBpe(t), TokenizerKind::ByteBpe(_, pre, case)) => t.pretokenizer() == pre && t.case() == case,
        (AnyTokenizer::Unigram(t), TokenizerKind::Unigram(_, pre, case)) => t.pretokenizer() == pre && t.case() == case && !t.joins_words(),
        (AnyTokenizer::Unigram(t), TokenizerKind::UnigramPhrases(_, n)) => t.pretokenizer() == Pretokenizer::Words && t.case() == Case::Keep && t.phrase_ids().len() <= n,
        _ => false,
    }
}

/// Writes `bytes` to `path` through a temporary file and a rename.
fn write_atomic(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    if let Some(dir) = path.parent() {
        fs::create_dir_all(dir)?;
    }
    let mut tmp = path.as_os_str().to_os_string();
    tmp.push(".tmp");
    let tmp = PathBuf::from(tmp);
    let result = (|| {
        let mut file = fs::File::create(&tmp)?;
        file.write_all(bytes)?;
        file.sync_all()?;
        fs::rename(&tmp, path)
    })();
    if result.is_err() {
        let _ = fs::remove_file(&tmp);
    }
    result
}

/// Trains (or reads from `cache`) the tokenizer `kind` builds from `text`, and encodes
/// `text` with it (or reads the tokens from `cache`). Without a cache this is
/// `build_tokenizer` followed by [`encode_parallel`].
///
/// # Errors
/// The errors of tokenizer training and encoding. Cache problems are not errors: a
/// damaged entry is rebuilt, a failed write is reported in [`Prepared::warning`].
pub fn prepare(text: &str, kind: TokenizerKind, cache: Option<&Path>) -> Result<Prepared> {
    prepare_with(text, kind, cache, false)
}

/// [`prepare`] for the text of [`crate::dataset::load_special_corpus`]: the tokenizer is
/// trained on the text without marks and gets the special tokens.
///
/// # Errors
/// As [`prepare`].
pub fn prepare_special(text: &str, kind: TokenizerKind, cache: Option<&Path>) -> Result<Prepared> {
    prepare_with(text, kind, cache, true)
}

fn encode_text(tokenizer: &AnyTokenizer, text: &str) -> Result<Vec<usize>> {
    match tokenizer {
        AnyTokenizer::Special(_) => encode_corpus(tokenizer, text),
        t => encode_parallel(t, text),
    }
}

fn prepare_with(text: &str, kind: TokenizerKind, cache: Option<&Path>, special: bool) -> Result<Prepared> {
    let build = || if special { build_tokenizer(&without_marks(text), kind)?.with_special_tokens() } else { build_tokenizer(text, kind) };
    let Some(dir) = cache else {
        let tokenizer = build()?;
        let tokens = encode_text(&tokenizer, text)?;
        return Ok(Prepared { tokenizer, tokens, tokenizer_source: Source::Computed, tokens_source: Source::Computed, warning: None });
    };
    let hash = text_hash(text);
    let path = dir.join(format!("{hash:016x}-{}{}.json", kind_name(kind), if special { "-special" } else { "" }));
    let cached = fs::read_to_string(&path).ok().and_then(|s| AnyTokenizer::from_json(&s).ok()).filter(|t| matches!(t, AnyTokenizer::Special(_)) == special && same_kind(t.base(), kind));
    let mut warning = None;
    let (tokenizer, tokenizer_source) = match cached {
        Some(t) => (t, Source::Cached),
        None => {
            let t = build()?;
            match write_atomic(&path, t.to_json().as_bytes()) {
                Ok(()) => (t, Source::Stored),
                Err(e) => {
                    warning = Some(format!("{}: {e}", path.display()));
                    (t, Source::Computed)
                }
            }
        }
    };
    let (tokens, tokens_source, w) = tokens_with(text, hash, &tokenizer, dir)?;
    Ok(Prepared { tokenizer, tokens, tokenizer_source, tokens_source, warning: warning.or(w) })
}

/// Encodes `text` with `tokenizer` (e.g. a saved run's; the text of
/// [`crate::dataset::load_special_corpus`] if it has special tokens), reading or storing the tokens in
/// `cache` if given. Returns the ids, where they came from and a failed write's message.
///
/// # Errors
/// The errors of encoding.
pub fn encode(text: &str, tokenizer: &AnyTokenizer, cache: Option<&Path>) -> Result<(Vec<usize>, Source, Option<String>)> {
    match cache {
        None => Ok((encode_text(tokenizer, text)?, Source::Computed, None)),
        Some(dir) => tokens_with(text, text_hash(text), tokenizer, dir),
    }
}

fn tokens_with(text: &str, hash: u64, tokenizer: &AnyTokenizer, dir: &Path) -> Result<(Vec<usize>, Source, Option<String>)> {
    let tok_hash = fnv(FNV_START, tokenizer.to_json().as_bytes());
    let path = dir.join(format!("{hash:016x}-{tok_hash:016x}.tokens"));
    let header = [hash, text.len() as u64, tok_hash];
    if let Some(ids) = fs::read(&path).ok().and_then(|b| read_tokens(&b, header, tokenizer.vocab_size())) {
        return Ok((ids, Source::Cached, None));
    }
    let ids = encode_text(tokenizer, text)?;
    let Ok(narrow) = ids.iter().map(|&i| u32::try_from(i)).collect::<std::result::Result<Vec<u32>, _>>() else {
        return Ok((ids, Source::Computed, Some("token ids do not fit in 32 bits".into())));
    };
    let mut bytes = Vec::with_capacity(HEADER + 4 * narrow.len());
    bytes.extend_from_slice(MAGIC);
    bytes.extend_from_slice(&VERSION.to_le_bytes());
    for v in header.into_iter().chain([narrow.len() as u64]) {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    for id in narrow {
        bytes.extend_from_slice(&id.to_le_bytes());
    }
    Ok(match write_atomic(&path, &bytes) {
        Ok(()) => (ids, Source::Stored, None),
        Err(e) => (ids, Source::Computed, Some(format!("{}: {e}", path.display()))),
    })
}

/// The ids of a `.tokens` file, if its header is `header` (text hash, text length,
/// tokenizer hash), its length matches its count and every id is below `vocab`.
fn read_tokens(b: &[u8], header: [u64; 3], vocab: usize) -> Option<Vec<usize>> {
    let u64_at = |o: usize| u64::from_le_bytes(b[o..o + 8].try_into().expect("8 bytes"));
    if b.len() < HEADER || &b[..4] != MAGIC || b[4..8] != VERSION.to_le_bytes() {
        return None;
    }
    if [u64_at(8), u64_at(16), u64_at(24)] != header {
        return None;
    }
    let count = usize::try_from(u64_at(32)).ok()?;
    if count.checked_mul(4)?.checked_add(HEADER)? != b.len() {
        return None;
    }
    let ids: Vec<usize> = b[HEADER..].chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().expect("4 bytes")) as usize).collect();
    ids.iter().all(|&i| i < vocab).then_some(ids)
}
