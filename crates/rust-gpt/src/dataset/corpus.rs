//! Structured corpora for models with special tokens (`rustgpt train --special on`).

use std::collections::HashMap;
use std::path::Path;

use super::json::{self, Json};
use super::load_txt;
use crate::tokenizer::special::{is_mark, mark};
use crate::{Error, Result};

/// One document in this many, per source, goes without its source token, so the model also
/// learns text of an unnamed source.
const UNNAMED: usize = 10;

/// Parses a structured corpus: JSON lines, each `{"source": "wiki" | "web", "text": "…"}` or
/// `{"source": "chat", "messages": [{"role": "system" | "user" | "assistant", "content": "…"}, …]}`.
/// Returns one text whose documents read
///
/// ```text
/// <|doc|><|wiki|>text…   <|doc|><|chat|><|user|>question<|end|><|assistant|>reply<|end|>
/// ```
///
/// with the tokens as private-use characters for [`crate::tokenizer::special::encode_corpus`]; such
/// characters inside the documents are removed. Every tenth document of a source has no source
/// token. Blank lines are skipped.
///
/// # Errors
/// [`Error::Parse`] with the line number for malformed JSON, an unknown source or role, or a
/// missing text; [`Error::Data`] for a corpus without documents.
pub fn parse_special_corpus(content: &str) -> Result<String> {
    let mut out = String::with_capacity(content.len());
    let mut seen: HashMap<String, usize> = HashMap::new();
    let mark = |name: &str| mark(name).expect("a known special token");
    for (i, line) in content.lines().enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        let bad = |reason: String| Error::Parse { line: i + 1, reason };
        let value = json::parse(line).map_err(&bad)?;
        let source = value.get("source").and_then(Json::as_str).ok_or_else(|| bad("missing \"source\"".into()))?;
        if !["wiki", "web", "chat"].contains(&source) {
            return Err(bad(format!("unknown source {source:?} (wiki, web or chat)")));
        }
        out.push(mark("doc"));
        let n = seen.entry(source.to_string()).or_default();
        *n += 1;
        if !n.is_multiple_of(UNNAMED) {
            out.push(mark(source));
        }
        let text = |v: &Json, key: &str| -> Result<String> {
            let t = v.get(key).and_then(Json::as_str).filter(|t| !t.is_empty()).ok_or_else(|| bad(format!("missing or empty {key:?}")))?;
            Ok(t.chars().filter(|&c| !is_mark(c)).collect())
        };
        if source != "chat" {
            out.push_str(&text(&value, "text")?);
            continue;
        }
        let messages = value.get("messages").and_then(Json::as_array).filter(|m| !m.is_empty()).ok_or_else(|| bad("missing \"messages\" array".into()))?;
        for m in messages {
            let role = m.get("role").and_then(Json::as_str).unwrap_or_default();
            if !["system", "user", "assistant"].contains(&role) {
                return Err(bad(format!("unknown role {role:?}")));
            }
            out.push(mark(role));
            out.push_str(&text(m, "content")?);
            out.push(mark("end"));
        }
    }
    if out.is_empty() {
        return Err(Error::Data("the corpus has no documents".into()));
    }
    Ok(out)
}

/// Reads a structured corpus file (see [`parse_special_corpus`]).
///
/// # Errors
/// [`Error::Io`] and the errors of [`parse_special_corpus`].
pub fn load_special_corpus(path: impl AsRef<Path>) -> Result<String> {
    parse_special_corpus(&load_txt(path)?)
}
