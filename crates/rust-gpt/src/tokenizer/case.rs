//! Case markers: capitalised and all-capital words are written in lower case after a marker,
//! so `"Қазақ"`, `"қазақ"` and `"ҚАЗАҚ"` share one word token.
//!
//! [`fold`] rewrites text before tokenization and [`unfold`] restores it after decoding;
//! `unfold(fold(s)) == s` for every string. A word is a maximal run of letters (as in
//! [`super::Pretokenizer::Words`]). It is folded only when the round trip is exact:
//!
//! * `Қазақ` (first letter upper case, the rest unchanged by lower-casing) → `CAP` + `қазақ`;
//! * `ҚАЗАҚ` (at least two cased letters, all upper case) → `ALL` + `қазақ`;
//! * anything else (`McDonald`, `қазақ`, letters whose lower case is not one character or
//!   does not turn back into the same letter) is left as it is.
//!
//! The marker goes before the word's leading space, if it has one (`"сөз Қазақ"` →
//! `"сөз⟨CAP⟩ қазақ"`), so the word keeps the token it has inside a sentence. Marker
//! characters already in the text are escaped with `ESC`. The three markers are private-use
//! characters U+E000–U+E002; [`super::Pretokenizer::Words`] makes each its own piece.
//!
//! Lower and upper case come from `char::to_lowercase`/`to_uppercase` (locale-free). Only
//! letters added to Unicode after the toolchain that saved a tokenizer could fold
//! differently, which does not happen in Kazakh, Russian or English text.

use std::borrow::Cow;

use crate::{Error, Result};

/// Marks a capitalised word.
pub const CAP: char = '\u{E000}';
/// Marks an all-capital word.
pub const ALL: char = '\u{E001}';
/// Escapes a marker character that was in the original text.
pub const ESC: char = '\u{E002}';

/// Whether a tokenizer folds case.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum Case {
    /// Text is tokenized as it is.
    #[default]
    Keep,
    /// Text is [`fold`]ed before tokenization and [`unfold`]ed after decoding.
    Marker,
}

impl Case {
    /// The name used in `vocab.json` and on the command line (`keep`, `marker`).
    pub fn name(self) -> &'static str {
        match self {
            Self::Keep => "keep",
            Self::Marker => "marker",
        }
    }

    /// Parses [`Case::name`].
    ///
    /// # Errors
    /// [`Error::Config`] for an unknown name.
    pub fn from_name(name: &str) -> Result<Self> {
        match name {
            "keep" => Ok(Self::Keep),
            "marker" => Ok(Self::Marker),
            other => Err(Error::Config(format!("unknown case mode {other:?} (keep or marker)"))),
        }
    }

    /// The text to tokenize.
    pub fn apply(self, text: &str) -> Cow<'_, str> {
        match self {
            Self::Keep => Cow::Borrowed(text),
            Self::Marker => fold(text),
        }
    }

    /// The decoded bytes with the original case restored.
    pub fn restore(self, bytes: Vec<u8>) -> Vec<u8> {
        match self {
            Self::Keep => bytes,
            Self::Marker => unfold(&bytes),
        }
    }
}

pub(crate) fn is_marker(c: char) -> bool {
    matches!(c, CAP | ALL | ESC)
}

/// A letter in the sense of the `Words` pre-tokenizer.
pub(crate) fn is_letter(c: char) -> bool {
    c.is_alphabetic() || ('\u{300}'..='\u{36f}').contains(&c)
}

fn single(mut it: impl Iterator<Item = char>) -> Option<char> {
    let c = it.next()?;
    it.next().is_none().then_some(c)
}

fn lower(c: char) -> Option<char> {
    single(c.to_lowercase())
}

fn upper(c: char) -> Option<char> {
    single(c.to_uppercase())
}

/// `c` is an upper-case letter that lower-cases to one character and back to itself.
fn foldable_upper(c: char) -> Option<char> {
    let l = lower(c)?;
    (l != c && upper(l) == Some(c)).then_some(l)
}

/// `c` is unchanged by lower-casing (lower-case or caseless).
fn stays_lower(c: char) -> bool {
    lower(c) == Some(c)
}

/// The marker and lower-cased form of a word, if it folds.
fn fold_word(word: &[char]) -> Option<(char, Vec<char>)> {
    let first = foldable_upper(word[0])?;
    if word[1..].iter().all(|&c| stays_lower(c)) {
        // decoding upper-cases the first letter only
        let mut w = word.to_vec();
        w[0] = first;
        return Some((CAP, w));
    }
    // all capitals: every letter either folds exactly or is caseless (upper(c) == c too)
    let mut cased = 0;
    let mut w = Vec::with_capacity(word.len());
    for &c in word {
        if let Some(l) = foldable_upper(c) {
            cased += 1;
            w.push(l);
        } else if stays_lower(c) && upper(c) == Some(c) {
            w.push(c);
        } else {
            return None;
        }
    }
    (cased >= 2).then_some((ALL, w))
}

/// Writes capitalised and all-capital words in lower case after a marker (see the module).
pub fn fold(text: &str) -> Cow<'_, str> {
    if !text.chars().any(|c| foldable_upper(c).is_some() || is_marker(c)) {
        return Cow::Borrowed(text);
    }
    let chars: Vec<char> = text.chars().collect();
    let mut out = String::with_capacity(text.len() + text.len() / 8);
    let mut i = 0;
    while i < chars.len() {
        let c = chars[i];
        if is_marker(c) {
            out.push(ESC);
            out.push(c);
            i += 1;
        } else if is_letter(c) {
            let mut e = i;
            while e < chars.len() && is_letter(chars[e]) {
                e += 1;
            }
            match fold_word(&chars[i..e]) {
                Some((marker, w)) => {
                    // the marker goes before the word's leading space
                    if out.ends_with(' ') {
                        out.pop();
                        out.push(marker);
                        out.push(' ');
                    } else {
                        out.push(marker);
                    }
                    out.extend(w);
                }
                None => out.extend(&chars[i..e]),
            }
            i = e;
        } else {
            out.push(c);
            i += 1;
        }
    }
    Cow::Owned(out)
}

/// What the marker before the current position asks for.
#[derive(Clone, Copy, PartialEq)]
enum Pending {
    None,
    /// A marker was seen: the next letter run gets this case (a single space may come first).
    Marker(char),
    /// A marker and one space were seen.
    MarkerSpace(char),
    /// Inside an all-capital word.
    Capitals,
    /// An escape: the next character is literal.
    Literal,
}

/// Restores the case [`fold`] removed. Works on bytes (a decoded token sequence may hold
/// incomplete UTF-8 sequences, which pass through unchanged). Markers that do not precede
/// a word (possible in generated text) are dropped.
pub fn unfold(bytes: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(bytes.len());
    let mut state = Pending::None;
    let mut buf = [0u8; 4];
    let mut push = |out: &mut Vec<u8>, c: char| out.extend_from_slice(c.encode_utf8(&mut buf).as_bytes());
    for chunk in bytes.utf8_chunks() {
        for c in chunk.valid().chars() {
            state = match (state, c) {
                (Pending::Literal, c) => {
                    push(&mut out, c);
                    Pending::None
                }
                (Pending::Capitals, c) if is_letter(c) => {
                    push(&mut out, upper(c).unwrap_or(c));
                    Pending::Capitals
                }
                (Pending::Marker(m), ' ') => Pending::MarkerSpace(m),
                (Pending::Marker(m) | Pending::MarkerSpace(m), c) if is_letter(c) => {
                    if matches!(state, Pending::MarkerSpace(_)) {
                        out.push(b' ');
                    }
                    push(&mut out, upper(c).unwrap_or(c));
                    if m == ALL { Pending::Capitals } else { Pending::None }
                }
                (s, c) => {
                    if matches!(s, Pending::MarkerSpace(_)) {
                        out.push(b' ');
                    }
                    match c {
                        ESC => Pending::Literal,
                        CAP | ALL => Pending::Marker(c),
                        c => {
                            push(&mut out, c);
                            Pending::None
                        }
                    }
                }
            };
        }
        if !chunk.invalid().is_empty() {
            if matches!(state, Pending::MarkerSpace(_)) {
                out.push(b' ');
            }
            out.extend_from_slice(chunk.invalid());
            state = Pending::None;
        }
    }
    if matches!(state, Pending::MarkerSpace(_)) {
        out.push(b' ');
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use rust_math::Rng;

    fn shown(s: &str) -> String {
        s.replace(CAP, "^").replace(ALL, "#").replace(ESC, "\\")
    }

    #[test]
    fn folds_capitalised_and_capital_words() {
        let cases = [
            ("сөз Қазақ тілі", "сөз^ қазақ тілі"),
            ("Қазақ", "^қазақ"),
            ("ҚАЗАҚСТАН мен ҚР.", "#қазақстан мен# қр."),
            ("«Абай» және McDonald", "«^абай» және McDonald"),
            ("A b", "^a b"),
            ("I", "^i"),
            ("x  Ы\nЖ", "x ^ ы\n^ж"),
            ("COVID19", "#covid19"),
            ("İstanbul", "İstanbul"), // İ lower-cases to two characters
            ("\u{E000}a\u{E002}", "\\^a\\\\"),
        ];
        for (text, folded) in cases {
            assert_eq!(shown(&fold(text)), folded, "{text:?}");
            assert_eq!(String::from_utf8(unfold(fold(text).as_bytes())).unwrap(), text);
        }
        assert!(matches!(fold("қазақ тілі 12"), Cow::Borrowed(_)));
    }

    #[test]
    fn round_trip_on_random_text() {
        let alphabet: Vec<char> = "аАқҚәӘiIİ ß\nҰұ.,-1ǅǆ\u{301}\u{E000}\u{E001}\u{E002}xX  Ω".chars().collect();
        let mut rng = Rng::new(3);
        for _ in 0..3000 {
            let n = rng.gen_range(30).unwrap();
            let s: String = (0..n).map(|_| alphabet[rng.gen_range(alphabet.len()).unwrap()]).collect();
            assert_eq!(String::from_utf8(unfold(fold(&s).as_bytes())).unwrap(), s, "{s:?} → {:?}", shown(&fold(&s)));
        }
    }

    #[test]
    fn unfold_tolerates_generated_text() {
        assert_eq!(unfold("a\u{E000}, b\u{E000}".as_bytes()), b"a, b");
        assert_eq!(unfold("\u{E000} ".as_bytes()), b" ");
        assert_eq!(unfold("\u{E001} ab".as_bytes()), "\u{20}AB".as_bytes());
        // incomplete UTF-8 passes through
        let mut bytes = "\u{E000}".as_bytes().to_vec();
        bytes.extend_from_slice(&"қ".as_bytes()[..1]);
        assert_eq!(unfold(&bytes), &"қ".as_bytes()[..1]);
        assert_eq!(Case::from_name("marker").unwrap(), Case::Marker);
        assert!(Case::from_name("x").is_err());
    }
}
