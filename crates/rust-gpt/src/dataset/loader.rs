use std::fs;
use std::path::Path;

use super::{csv, json};
use crate::{Error, Result};

/// Reads a UTF-8 text file.
///
/// # Errors
/// [`Error::Io`] if the file cannot be read.
pub fn load_txt(path: impl AsRef<Path>) -> Result<String> {
    Ok(fs::read_to_string(path)?)
}

/// Extracts `field` (a string) from every non-blank line of JSON Lines content.
///
/// # Errors
/// [`Error::Parse`] for invalid JSON, a missing field, or a non-string field.
pub fn parse_jsonl(content: &str, field: &str) -> Result<Vec<String>> {
    let mut out = Vec::new();
    for (i, line) in content.lines().enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        let parse_err = |reason: String| Error::Parse { line: i + 1, reason };
        let value = json::parse(line).map_err(parse_err)?;
        let text = value
            .get(field)
            .ok_or_else(|| parse_err(format!("missing field {field:?}")))?
            .as_str()
            .ok_or_else(|| parse_err(format!("field {field:?} is not a string")))?;
        out.push(text.to_string());
    }
    Ok(out)
}

/// Extracts the column named `column` (from the header row) from CSV content.
///
/// # Errors
/// [`Error::Parse`] for malformed CSV, an empty file, a missing column, or a short row.
pub fn parse_csv(content: &str, column: &str) -> Result<Vec<String>> {
    let records = csv::parse(content).map_err(|(line, reason)| Error::Parse { line, reason })?;
    let mut rows = records.into_iter();
    let header = rows.next().ok_or(Error::Parse { line: 1, reason: "empty CSV".into() })?;
    let col = header.iter().position(|h| h == column).ok_or_else(|| Error::Parse {
        line: 1,
        reason: format!("no column {column:?} in header {header:?}"),
    })?;
    rows.enumerate()
        .map(|(i, mut row)| {
            if col < row.len() {
                Ok(row.swap_remove(col))
            } else {
                Err(Error::Parse { line: i + 2, reason: format!("record has no column {col}") })
            }
        })
        .collect()
}

/// Reads a JSON Lines file (see [`parse_jsonl`]).
///
/// # Errors
/// [`Error::Io`] or [`Error::Parse`].
pub fn load_jsonl(path: impl AsRef<Path>, field: &str) -> Result<Vec<String>> {
    parse_jsonl(&load_txt(path)?, field)
}

/// Reads a CSV file (see [`parse_csv`]).
///
/// # Errors
/// [`Error::Io`] or [`Error::Parse`].
pub fn load_csv(path: impl AsRef<Path>, column: &str) -> Result<Vec<String>> {
    parse_csv(&load_txt(path)?, column)
}

/// Loads a corpus by file extension and joins the documents with newlines:
/// `.txt` as is, `.jsonl` using `key` as the field, `.csv` using `key` as the column.
///
/// # Errors
/// [`Error::Config`] for an unsupported extension, plus the loaders' errors.
pub fn load_corpus(path: impl AsRef<Path>, key: &str) -> Result<String> {
    let path = path.as_ref();
    match path.extension().and_then(|e| e.to_str()) {
        Some("txt") => load_txt(path),
        Some("jsonl") => Ok(load_jsonl(path, key)?.join("\n")),
        Some("csv") => Ok(load_csv(path, key)?.join("\n")),
        _ => Err(Error::Config(format!("unsupported corpus file {}", path.display()))),
    }
}

/// Loads separate documents by file extension: `.txt` split at blank lines (each part
/// trimmed of surrounding newlines; empty parts are skipped), `.jsonl` records (`key` is
/// the field) or `.csv` rows (`key` is the column).
///
/// # Errors
/// [`Error::Config`] for an unsupported extension or a file without documents, plus the
/// loaders' errors.
pub fn load_documents(path: impl AsRef<Path>, key: &str) -> Result<Vec<String>> {
    let path = path.as_ref();
    let docs: Vec<String> = match path.extension().and_then(|e| e.to_str()) {
        Some("txt") => load_txt(path)?.replace("\r\n", "\n").split("\n\n").map(|d| d.trim_matches('\n')).filter(|d| !d.is_empty()).map(str::to_string).collect(),
        Some("jsonl") => load_jsonl(path, key)?.into_iter().filter(|d| !d.is_empty()).collect(),
        Some("csv") => load_csv(path, key)?.into_iter().filter(|d| !d.is_empty()).collect(),
        _ => return Err(Error::Config(format!("unsupported corpus file {}", path.display()))),
    };
    if docs.is_empty() {
        return Err(Error::Config(format!("{}: no documents", path.display())));
    }
    Ok(docs)
}
