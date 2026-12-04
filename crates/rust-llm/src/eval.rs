//! Question-answer evaluation: a fixed set of questions with accepted answers, scored
//! automatically, so that models and adapters can be compared by a number.
//!
//! A reply is **correct** if it contains one of the item's `answers` and none of its
//! `reject` words (a reply that lists several cities is not an answer). Words are found
//! with [`contains_word`]: case-insensitively, starting at a word boundary, so Kazakh
//! suffixes are allowed (`Париж` is found in `Парижде`).
//!
//! The **language** check ([`is_kazakh`]) counts replies written in Kazakh: they contain a
//! Kazakh letter that Russian does not have, and neither a Ukrainian-only letter nor Arabic
//! script.

use std::fmt;

use rust_gpt::dataset::json::{self, Json};

use crate::{Error, Result};

/// One question.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EvalItem {
    /// Group shown in the summary, e.g. `география`.
    pub category: String,
    /// The question, sent as one user message.
    pub question: String,
    /// Words of which one must appear in the reply.
    pub answers: Vec<String>,
    /// Words that make the reply wrong when they appear.
    pub reject: Vec<String>,
    /// Whether the reply should be in Kazakh (`false` for translations into other languages).
    pub kazakh: bool,
}

/// Reads items, one JSON object per line (JSONL); empty lines are skipped. An item is
/// `{"category": …, "question": …, "answers": [ … ], "reject": [ … ], "kazakh": false}`;
/// `reject` (default none) and `kazakh` (default `true`) may be left out.
///
/// # Errors
/// [`Error::Format`] (`line N: …`) for invalid JSON, a missing or empty `category`,
/// `question` or `answers`, an empty word, an unknown field, or a value of the wrong type;
/// [`Error::Format`] if there are no items.
pub fn parse_items(text: &str) -> Result<Vec<EvalItem>> {
    let mut items = Vec::new();
    for (n, line) in text.lines().enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        let bad = |what: &str| Error::Format(format!("line {}: {what}", n + 1));
        let record = json::parse(line).map_err(|e| bad(&e))?;
        let Json::Object(fields) = &record else {
            return Err(bad("not an object"));
        };
        if let Some((key, _)) = fields.iter().find(|(k, _)| !["category", "question", "answers", "reject", "kazakh"].contains(&k.as_str())) {
            return Err(bad(&format!("unknown field {key:?}")));
        }
        let text_field = |key: &str| match record.get(key) {
            Some(Json::String(s)) if !s.trim().is_empty() => Ok(s.clone()),
            Some(Json::String(_)) => Err(bad(&format!("{key} is empty"))),
            Some(_) => Err(bad(&format!("{key} must be a string"))),
            None => Err(bad(&format!("{key} is missing"))),
        };
        let words = |key: &str| -> Result<Vec<String>> {
            let Some(value) = record.get(key) else {
                return Ok(Vec::new());
            };
            let list = value.as_array().ok_or_else(|| bad(&format!("{key} must be an array of strings")))?;
            list.iter()
                .map(|w| match w {
                    Json::String(s) if !s.trim().is_empty() => Ok(s.trim().to_string()),
                    Json::String(_) => Err(bad(&format!("{key} contains an empty word"))),
                    _ => Err(bad(&format!("{key} must be an array of strings"))),
                })
                .collect()
        };
        let answers = words("answers")?;
        if answers.is_empty() {
            return Err(bad("answers is missing or empty"));
        }
        let kazakh = match record.get("kazakh") {
            None => true,
            Some(Json::Bool(b)) => *b,
            Some(_) => return Err(bad("kazakh must be true or false")),
        };
        items.push(EvalItem { category: text_field("category")?, question: text_field("question")?, answers, reject: words("reject")?, kazakh });
    }
    if items.is_empty() {
        return Err(Error::Format("no questions".into()));
    }
    Ok(items)
}

/// Whether `word` occurs in `text`, ignoring case, at the start of a word: the character
/// before it is not a letter or digit. Anything may follow (Kazakh suffixes), except that a
/// word ending in a digit must not be followed by another digit (`12` is not in `120`).
pub fn contains_word(text: &str, word: &str) -> bool {
    let (text, word) = (text.to_lowercase(), word.to_lowercase());
    if word.is_empty() {
        return false;
    }
    let ends_in_digit = word.ends_with(|c: char| c.is_ascii_digit());
    text.char_indices().any(|(i, _)| {
        text[i..].starts_with(&word)
            && !text[..i].chars().next_back().is_some_and(char::is_alphanumeric)
            && !(ends_in_digit && text[i + word.len()..].starts_with(|c: char| c.is_ascii_digit()))
    })
}

/// Letters of Kazakh that Russian does not have. `і` is Ukrainian too, but short Kazakh
/// replies often have no other (`Бір жылда 12 ай бар.`).
const KAZAKH_LETTERS: [char; 9] = ['ә', 'ғ', 'қ', 'ң', 'ө', 'ұ', 'ү', 'һ', 'і'];

/// Letters of Ukrainian that Kazakh does not have.
const UKRAINIAN_LETTERS: [char; 3] = ['ї', 'є', 'ґ'];

/// Whether `text` is in Kazakh: it has one of `ә ғ қ ң ө ұ ү һ і`, and no `ї є ґ`
/// (Ukrainian) or Arabic script. `None` if it has no letters at all (e.g. only `42`), so
/// that the language cannot be told. A Kazakh reply without these letters (`Абай жолы`)
/// counts as not Kazakh.
pub fn is_kazakh(text: &str) -> Option<bool> {
    if !text.chars().any(char::is_alphabetic) {
        return None;
    }
    let arabic = |c: char| matches!(c, '\u{0600}'..='\u{06FF}' | '\u{0750}'..='\u{077F}' | '\u{08A0}'..='\u{08FF}' | '\u{FB50}'..='\u{FDFF}' | '\u{FE70}'..='\u{FEFF}');
    let lower = text.to_lowercase();
    Some(lower.chars().any(|c| KAZAKH_LETTERS.contains(&c)) && !lower.chars().any(|c| arabic(c) || UKRAINIAN_LETTERS.contains(&c)))
}

/// How a reply was judged.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Verdict {
    /// The first accepted answer found in the reply.
    pub matched: Option<String>,
    /// The first rejected word found in the reply.
    pub rejected: Option<String>,
    /// [`is_kazakh`] of the reply; `None` also if the item does not ask for Kazakh.
    pub kazakh: Option<bool>,
}

impl Verdict {
    /// An accepted answer and no rejected word.
    pub fn correct(&self) -> bool {
        self.matched.is_some() && self.rejected.is_none()
    }
}

impl fmt::Display for Verdict {
    /// `ok (Астана)`, `wrong`, or `rejected (Алматы)`.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match (&self.matched, &self.rejected) {
            (_, Some(r)) => write!(f, "rejected ({r})"),
            (Some(m), None) => write!(f, "ok ({m})"),
            (None, None) => write!(f, "wrong"),
        }
    }
}

impl EvalItem {
    /// Judges `reply`.
    pub fn judge(&self, reply: &str) -> Verdict {
        let first = |words: &[String]| words.iter().find(|w| contains_word(reply, w)).cloned();
        Verdict { matched: first(&self.answers), rejected: first(&self.reject), kazakh: if self.kazakh { is_kazakh(reply) } else { None } }
    }
}

/// Counts of correct replies, per category and in total, and of replies in Kazakh.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Tally {
    /// `(category, correct, questions)` in order of first appearance.
    pub categories: Vec<(String, usize, usize)>,
    /// Replies in Kazakh, among those that should be and have letters.
    pub kazakh: usize,
    /// Replies that should be in Kazakh and have letters.
    pub kazakh_total: usize,
    /// Replies that should be in Kazakh but have no letters (not counted).
    pub no_letters: usize,
}

impl Tally {
    /// Adds one judged item.
    pub fn add(&mut self, item: &EvalItem, verdict: &Verdict) {
        let i = match self.categories.iter().position(|(c, ..)| *c == item.category) {
            Some(i) => i,
            None => {
                self.categories.push((item.category.clone(), 0, 0));
                self.categories.len() - 1
            }
        };
        self.categories[i].1 += usize::from(verdict.correct());
        self.categories[i].2 += 1;
        match verdict.kazakh {
            Some(k) => {
                self.kazakh += usize::from(k);
                self.kazakh_total += 1;
            }
            None if item.kazakh => self.no_letters += 1,
            None => {}
        }
    }

    /// `(correct, questions)` over all categories.
    pub fn total(&self) -> (usize, usize) {
        self.categories.iter().fold((0, 0), |(c, n), (_, ci, ni)| (c + ci, n + ni))
    }
}

/// `part/whole (pp.p%)`.
fn ratio(part: usize, whole: usize) -> String {
    format!("{part}/{whole} ({:.1}%)", 100.0 * part as f64 / whole.max(1) as f64)
}

impl fmt::Display for Tally {
    /// The summary: facts in total and per category, then the language.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let (correct, total) = self.total();
        writeln!(f, "correct: {}", ratio(correct, total))?;
        for (category, c, n) in &self.categories {
            writeln!(f, "  {category}: {}", ratio(*c, *n))?;
        }
        write!(f, "in Kazakh: {}", ratio(self.kazakh, self.kazakh_total))?;
        if self.no_letters > 0 {
            write!(f, "; {} without letters not counted", self.no_letters)?;
        }
        writeln!(f)
    }
}
