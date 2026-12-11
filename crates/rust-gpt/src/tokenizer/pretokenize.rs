//! Pre-tokenizers: how text is cut into pieces before BPE. Merges never cross a piece.

use crate::{Error, Result};

/// How BPE tokenizers cut text into pieces before merging.
///
/// Every rule keeps a cut before whitespace that follows non-whitespace, so a large text
/// can be split there for several threads without changing the result.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum Pretokenizer {
    /// A new piece starts at whitespace after non-whitespace: `"the cat, 1945"` →
    /// `["the", " cat,", " 1945"]`. The original rule; saved tokenizers without a
    /// `"pretokenizer"` field use it.
    #[default]
    Space,
    /// Letters, single ASCII digits and runs of other symbols are separate pieces, each
    /// with at most one leading space (as in GPT-2, with digits split as in Llama 2):
    /// `"Қазақ тілі, 1945"` → `["Қазақ", " тілі", ",", " 1", "9", "4", "5"]`. A whitespace
    /// run before a piece gives its last space to that piece if it is `' '`.
    ///
    /// The case markers U+E000–U+E002 ([`super::Case::Marker`]) are always a piece of their
    /// own, without a leading space.
    ///
    /// Letters are `char::is_alphabetic` plus the combining marks U+0300–U+036F. Only
    /// characters added to Unicode after the saving toolchain can change class, which
    /// does not happen in Kazakh, Russian or English text.
    Words,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Class {
    Space,
    Letter,
    Digit,
    Marker,
    Other,
}

fn class(c: char) -> Class {
    if c.is_whitespace() {
        Class::Space
    } else if c.is_ascii_digit() {
        Class::Digit
    } else if super::case::is_marker(c) {
        Class::Marker
    } else if super::case::is_letter(c) {
        Class::Letter
    } else {
        Class::Other
    }
}

impl Pretokenizer {
    /// The name used in `vocab.json` and on the command line (`space`, `words`).
    pub fn name(self) -> &'static str {
        match self {
            Self::Space => "space",
            Self::Words => "words",
        }
    }

    /// Parses [`Pretokenizer::name`].
    ///
    /// # Errors
    /// [`Error::Config`] for an unknown name.
    pub fn from_name(name: &str) -> Result<Self> {
        match name {
            "space" => Ok(Self::Space),
            "words" => Ok(Self::Words),
            other => Err(Error::Config(format!("unknown pre-tokenizer {other:?} (space or words)"))),
        }
    }

    /// Cuts `text` into pieces; they concatenate to `text`.
    pub fn split(self, text: &str) -> Vec<&str> {
        match self {
            Self::Space => split_space(text),
            Self::Words => split_words(text),
        }
    }
}

fn split_space(text: &str) -> Vec<&str> {
    let mut pieces = Vec::new();
    let mut start = 0;
    let mut prev_space = true;
    for (i, c) in text.char_indices() {
        let space = c.is_whitespace();
        if space && !prev_space && i > start {
            pieces.push(&text[start..i]);
            start = i;
        }
        prev_space = space;
    }
    if start < text.len() {
        pieces.push(&text[start..]);
    }
    pieces
}

fn split_words(text: &str) -> Vec<&str> {
    let chars: Vec<(usize, char)> = text.char_indices().collect();
    let at = |k: usize| chars.get(k).map_or(text.len(), |&(i, _)| i);
    let mut pieces = Vec::new();
    let mut k = 0;
    while k < chars.len() {
        let start = k;
        if class(chars[k].1) == Class::Space {
            let mut e = k;
            while e < chars.len() && class(chars[e].1) == Class::Space {
                e += 1;
            }
            // the last space goes to the following piece (not to a marker)
            let end = if e < chars.len() && chars[e - 1].1 == ' ' && class(chars[e].1) != Class::Marker { e - 1 } else { e };
            if end > start {
                pieces.push(&text[at(start)..at(end)]);
                k = end;
                continue;
            }
            k += 1; // a single ' ' before a piece: its prefix
        }
        let kind = class(chars[k].1);
        k += 1;
        if kind != Class::Digit && kind != Class::Marker {
            while k < chars.len() && class(chars[k].1) == kind {
                k += 1;
            }
        }
        pieces.push(&text[at(start)..at(k)]);
    }
    pieces
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn space_keeps_leading_space() {
        let p = Pretokenizer::Space;
        assert_eq!(p.split("the cat  sat"), ["the", " cat", "  sat"]);
        assert_eq!(p.split(" a\nb "), [" a", "\nb", " "]);
        assert!(p.split("").is_empty());
    }

    #[test]
    fn words_split_classes() {
        let p = Pretokenizer::Words;
        assert_eq!(p.split("Қазақ тілі, 1945 ж."), ["Қазақ", " тілі", ",", " 1", "9", "4", "5", " ж", "."]);
        assert_eq!(p.split("ата-ана  «Абай»\n\nкітап "), ["ата", "-", "ана", " ", " «", "Абай", "»", "\n\n", "кітап", " "]);
        assert_eq!(p.split(" \n a"), [" \n", " a"]);
        assert_eq!(p.split("x\t y"), ["x", "\t", " y"]);
        assert_eq!(p.split("а\u{301}б ?!"), ["а\u{301}б", " ?!"]);
        assert_eq!(p.split("ab12"), ["ab", "1", "2"]);
        assert_eq!(p.split("😀😀 x"), ["😀😀", " x"]);
        assert_eq!(p.split("сөз\u{E000} қазақ\u{E001}\u{E001}x"), ["сөз", "\u{E000}", " қазақ", "\u{E001}", "\u{E001}", "x"]);
        assert_eq!(p.split("a \u{E000}b"), ["a", " ", "\u{E000}", "b"]);
        assert_eq!(p.split(" "), [" "]);
        assert_eq!(p.split("  "), ["  "]);
        assert!(p.split("").is_empty());
    }

    #[test]
    fn names_round_trip() {
        for p in [Pretokenizer::Space, Pretokenizer::Words] {
            assert_eq!(Pretokenizer::from_name(p.name()).unwrap(), p);
        }
        assert!(matches!(Pretokenizer::from_name("x"), Err(Error::Config(_))));
        assert_eq!(Pretokenizer::default(), Pretokenizer::Space);
    }
}
