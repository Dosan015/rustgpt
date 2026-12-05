//! The pre-tokenizers of Qwen2/Qwen3, Llama 3 and Qwen3.5 (GPT-4-style), written out by hand
//! instead of with a regex engine. Qwen's pattern is
//!
//! ```text
//! (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
//! ```
//!
//! Llama 3's differs only in `\p{N}{1,3}`: up to three digits per piece, and Qwen3.5's
//! counts marks (`\p{M}`) as letters: `[\p{L}\p{M}]+` and `[^\s\p{L}\p{M}\p{N}]` ([`Pattern`]).
//!
//! At each position the alternatives are tried in order and the first that matches wins
//! (leftmost-first, as in Oniguruma, which Hugging Face uses), with the same greedy
//! backtracking as the regex. Every character is matched by some alternative, so the
//! pieces cover the text exactly.

use crate::unicode::{is_letter, is_mark, is_number, is_white_space};

/// The exact pattern string this module implements, as it appears in `tokenizer.json`.
pub const QWEN_PATTERN: &str =
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// The exact Llama 3 pattern string, as it appears in `tokenizer.json`.
pub const LLAMA3_PATTERN: &str =
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// The exact Qwen3.5 pattern string, as it appears in `tokenizer.json`.
pub const QWEN35_PATTERN: &str =
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// A supported pre-tokenizer pattern.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Pattern {
    /// [`QWEN_PATTERN`]: one digit per piece.
    #[default]
    Qwen,
    /// [`LLAMA3_PATTERN`]: up to three digits per piece.
    Llama3,
    /// [`QWEN35_PATTERN`]: marks belong to words.
    Qwen35,
}

impl Pattern {
    /// The pattern whose regex source is exactly `source`.
    pub fn from_regex(source: &str) -> Option<Self> {
        match source {
            QWEN_PATTERN => Some(Self::Qwen),
            LLAMA3_PATTERN => Some(Self::Llama3),
            QWEN35_PATTERN => Some(Self::Qwen35),
            _ => None,
        }
    }

    /// The longest run of digits in one piece.
    const fn max_digits(self) -> usize {
        match self {
            Self::Qwen | Self::Qwen35 => 1,
            Self::Llama3 => 3,
        }
    }

    /// What counts as a word character: `\p{L}`, or `[\p{L}\p{M}]` in Qwen3.5.
    fn word(self) -> fn(char) -> bool {
        match self {
            Self::Qwen35 => |c| is_letter(c) || is_mark(c),
            _ => is_letter,
        }
    }
}

/// Splits `text` into pre-tokens with Qwen's pattern. The pieces are contiguous and
/// concatenate to `text`.
pub fn split(text: &str) -> Vec<&str> {
    split_with(text, Pattern::Qwen)
}

/// Splits `text` into pre-tokens with `pattern`. The pieces are contiguous and
/// concatenate to `text`.
pub fn split_with(text: &str, pattern: Pattern) -> Vec<&str> {
    let chars: Vec<(usize, char)> = text.char_indices().collect();
    let byte = |i: usize| chars.get(i).map_or(text.len(), |&(b, _)| b);
    let only: Vec<char> = chars.iter().map(|&(_, c)| c).collect();
    let mut pieces = Vec::new();
    let mut i = 0;
    while i < only.len() {
        let j = match_at(&only, i, pattern.max_digits(), pattern.word());
        debug_assert!(j > i);
        pieces.push(&text[byte(i)..byte(j)]);
        i = j;
    }
    pieces
}

fn is_newline(c: char) -> bool {
    c == '\r' || c == '\n'
}


/// End of the run of characters satisfying `pred` that starts at `i`.
fn run(chars: &[char], mut i: usize, pred: impl Fn(char) -> bool) -> usize {
    while i < chars.len() && pred(chars[i]) {
        i += 1;
    }
    i
}

/// Length of a contraction (`s`, `t`, `re`, `ve`, `m`, `ll`, `d`, case-insensitive) at the
/// start of `rest`, in the pattern's order. `ſ` (U+017F) case-folds to `s`.
fn contraction(rest: &[char]) -> Option<usize> {
    let is = |k: usize, lower: char| {
        rest.get(k).is_some_and(|&c| c.to_ascii_lowercase() == lower || (lower == 's' && c == '\u{17F}'))
    };
    if is(0, 's') || is(0, 't') {
        Some(1)
    } else if (is(0, 'r') || is(0, 'v')) && is(1, 'e') {
        Some(2)
    } else if is(0, 'm') {
        Some(1)
    } else if is(0, 'l') && is(1, 'l') {
        Some(2)
    } else if is(0, 'd') {
        Some(1)
    } else {
        None
    }
}

/// End (exclusive, in chars) of the match starting at `i`.
fn match_at(chars: &[char], i: usize, max_digits: usize, word: fn(char) -> bool) -> usize {
    let n = chars.len();
    // Neither white space, word character nor number: `[^\s\p{L}\p{N}]`.
    let is_other = |c: char| !is_white_space(c) && !word(c) && !is_number(c);
    let c = chars[i];
    // (?i:'s|'t|'re|'ve|'m|'ll|'d)
    if c == '\'' {
        if let Some(len) = contraction(&chars[i + 1..]) {
            return i + 1 + len;
        }
    }
    // [^\r\n\p{L}\p{N}]?\p{L}+  (the optional prefix is tried first, greedily). In Qwen3.5
    // a mark may be the prefix, then it starts the word anyway: the end is the same.
    if word(c) {
        return run(chars, i, word);
    }
    if !is_newline(c) && !is_number(c) && i + 1 < n && word(chars[i + 1]) {
        return run(chars, i + 1, word);
    }
    // \p{N} or \p{N}{1,3}
    if is_number(c) {
        return run(chars, i, is_number).min(i + max_digits);
    }
    // ' ?[^\s\p{L}\p{N}]+[\r\n]*'
    let start = if c == ' ' && i + 1 < n && is_other(chars[i + 1]) {
        Some(i + 1)
    } else if is_other(c) {
        Some(i)
    } else {
        None
    };
    if let Some(s) = start {
        let end = run(chars, s, is_other);
        return run(chars, end, is_newline);
    }
    // Only white space is left. `w` is the end of the white-space run.
    let w = run(chars, i, is_white_space);
    // \s*[\r\n]+: backtracks to just after the last newline of the run
    if let Some(last) = (i..w).rev().find(|&k| is_newline(chars[k])) {
        return last + 1;
    }
    // \s+(?!\S): the whole run at the end of the text, else all but its last character
    if w == n {
        return w;
    }
    if w - i >= 2 {
        return w - 1;
    }
    // \s+
    w
}
