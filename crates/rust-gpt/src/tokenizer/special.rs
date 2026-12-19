//! Special tokens for base models: document starts, text sources and chat roles, part of the
//! vocabulary from the first training step ([`AnyTokenizer::Special`]).
//!
//! A structured corpus ([`crate::dataset::load_special_corpus`]) carries them in its text as
//! private-use characters (the marks of this module). Only [`encode_corpus`] turns marks into token ids;
//! [`Tokenizer::encode`] never produces a special token, so text cannot inject one.

use super::parallel::{run_chunks, split_where, workers};
use super::{AnyTokenizer, Tokenizer};
use crate::{Error, Result};

/// The special tokens, in id order after the base vocabulary. The reserved ones leave room for
/// later uses without resizing a trained model. Saved models depend on names and order.
pub const SPECIAL_TOKENS: [&str; 16] = [
    "<|doc|>",
    "<|wiki|>",
    "<|web|>",
    "<|chat|>",
    "<|system|>",
    "<|user|>",
    "<|assistant|>",
    "<|end|>",
    "<|reserved_0|>",
    "<|reserved_1|>",
    "<|reserved_2|>",
    "<|reserved_3|>",
    "<|reserved_4|>",
    "<|reserved_5|>",
    "<|reserved_6|>",
    "<|reserved_7|>",
];

/// The mark of the first special token; the others follow.
const FIRST_MARK: u32 = 0xE010;

/// Position of `name` in [`SPECIAL_TOKENS`].
pub(crate) fn index(name: &str) -> Option<usize> {
    SPECIAL_TOKENS.iter().position(|&t| t == name)
}

/// The character that stands for `<|name|>` in corpus text.
pub(crate) fn mark(name: &str) -> Option<char> {
    index(&format!("<|{name}|>")).and_then(|i| char::from_u32(FIRST_MARK + i as u32))
}

/// The special token a mark stands for.
fn mark_index(c: char) -> Option<usize> {
    (c as u32).checked_sub(FIRST_MARK).map(|i| i as usize).filter(|&i| i < SPECIAL_TOKENS.len())
}

/// Whether `c` is a mark (documents must not contain any).
pub(crate) fn is_mark(c: char) -> bool {
    mark_index(c).is_some()
}

/// Marked text with every run of marks replaced by a line break: what tokenizers train on.
pub(crate) fn without_marks(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for part in text.split(is_mark).filter(|p| !p.is_empty()) {
        if !out.is_empty() {
            out.push('\n');
        }
        out.push_str(part);
    }
    out
}

fn encode_marked(base: &AnyTokenizer, text: &str) -> Result<Vec<usize>> {
    let n = base.vocab_size();
    let mut ids = Vec::new();
    let mut rest = text;
    while let Some((at, c)) = rest.char_indices().find(|&(_, c)| is_mark(c)) {
        ids.extend(base.encode(&rest[..at])?);
        ids.extend(mark_index(c).map(|i| n + i));
        rest = &rest[at + c.len_utf8()..];
    }
    ids.extend(base.encode(rest)?);
    Ok(ids)
}

/// Encodes the text of [`crate::dataset::load_special_corpus`] on all cores, its marks as the
/// special tokens. The ids do not depend on the number of threads.
///
/// # Errors
/// [`Error::Config`] if `tokenizer` has no special tokens; encoding errors.
pub fn encode_corpus(tokenizer: &AnyTokenizer, text: &str) -> Result<Vec<usize>> {
    encode_corpus_in(tokenizer, text, workers(text.len()))
}

pub(crate) fn encode_corpus_in(tokenizer: &AnyTokenizer, text: &str, parts: usize) -> Result<Vec<usize>> {
    let AnyTokenizer::Special(base) = tokenizer else {
        return Err(Error::Config("the tokenizer has no special tokens".into()));
    };
    // every chunk starts at a mark: the text between two marks is encoded as one piece of text
    let chunks = split_where(text, parts, |_, c| is_mark(c));
    let mut ids = Vec::new();
    for p in run_chunks(chunks, |c| encode_marked(base, c)) {
        ids.extend(p?);
    }
    Ok(ids)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tokenizer::{Case, Pretokenizer, UnigramTokenizer};

    #[test]
    fn marked_text_has_the_same_ids_for_any_thread_count() {
        let (doc, web, end) = (mark("doc").unwrap(), mark("web").unwrap(), mark("end").unwrap());
        let text: String = (0..60).map(|i| format!("{doc}{web}бір екі  үш {i}\n\nекі үш.{end}")).collect();
        let plain = without_marks(&text);
        assert!(!plain.contains(is_mark) && plain.starts_with("бір екі") && plain.contains("екі үш.\nбір"));
        let base = AnyTokenizer::Unigram(UnigramTokenizer::train(&plain, 280, Pretokenizer::Words, Case::Keep).unwrap());
        let t = base.clone().with_special_tokens().unwrap();
        let one = encode_corpus_in(&t, &text, 1).unwrap();
        let n = base.vocab_size();
        assert_eq!(one[..2], [n, n + 2]);
        assert_eq!(one.iter().filter(|&&i| i == n + 7).count(), 60);
        for parts in [2, 3, 7, 50] {
            assert_eq!(encode_corpus_in(&t, &text, parts).unwrap(), one);
        }
        // ordinary encoding knows no marks
        assert!(t.encode(&text).unwrap().iter().all(|&i| i < n));
        assert!(encode_corpus(&base, &text).is_err());
    }
}
