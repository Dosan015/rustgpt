//! The Unicode properties a Hugging Face tokenizer needs: letters (`\p{L}`), numbers
//! (`\p{N}`), white space (`\s`) and NFC normalisation.
//!
//! The tables come from the Unicode Character Database ([`UNICODE_VERSION`]) via
//! `examples/gen_unicode_tables.rs`; the tests check them against Python's
//! `unicodedata` for every code point.

mod tables;

use std::borrow::Cow;

pub use tables::UNICODE_VERSION;
use tables::{COMBINING_CLASS, COMPOSITION, DECOMPOSITION, LETTERS, MARKS, NUMBERS};

/// Whether `c` has general category L (`\p{L}`: Lu, Ll, Lt, Lm or Lo).
pub fn is_letter(c: char) -> bool {
    let cp = c as u32;
    if cp < 0x80 {
        return c.is_ascii_alphabetic();
    }
    in_ranges(LETTERS, cp)
}

/// Whether `c` has general category M (`\p{M}`: Mn, Mc or Me).
pub fn is_mark(c: char) -> bool {
    let cp = c as u32;
    cp >= 0x300 && in_ranges(MARKS, cp)
}

fn in_ranges(ranges: &[(u32, u32)], cp: u32) -> bool {
    ranges.binary_search_by(|&(lo, hi)| if hi < cp { std::cmp::Ordering::Less } else if lo > cp { std::cmp::Ordering::Greater } else { std::cmp::Ordering::Equal }).is_ok()
}

/// Whether `c` has general category N (`\p{N}`: Nd, Nl or No).
///
/// From the tables, not `char::is_numeric`, which follows the Unicode version of the
/// Rust toolchain (Rust 1.100 has Unicode 17 and 336 more numbers).
pub fn is_number(c: char) -> bool {
    let cp = c as u32;
    if cp < 0x80 {
        return c.is_ascii_digit();
    }
    in_ranges(NUMBERS, cp)
}

/// Whether `c` has the White_Space property (`\s` in Unicode regular expressions).
pub fn is_white_space(c: char) -> bool {
    c.is_whitespace()
}

/// The canonical combining class of `c` (0 for starters).
pub fn combining_class(c: char) -> u8 {
    let cp = c as u32;
    if cp < 0x300 {
        return 0;
    }
    COMBINING_CLASS
        .binary_search_by(|&(lo, hi, _)| if hi < cp { std::cmp::Ordering::Less } else if lo > cp { std::cmp::Ordering::Greater } else { std::cmp::Ordering::Equal })
        .map_or(0, |i| COMBINING_CLASS[i].2)
}

// Hangul syllables are composed and decomposed algorithmically (Unicode §3.12).
const S_BASE: u32 = 0xAC00;
const L_BASE: u32 = 0x1100;
const V_BASE: u32 = 0x1161;
const T_BASE: u32 = 0x11A7;
const L_COUNT: u32 = 19;
const V_COUNT: u32 = 21;
const T_COUNT: u32 = 28;
const N_COUNT: u32 = V_COUNT * T_COUNT;
const S_COUNT: u32 = L_COUNT * N_COUNT;

/// Appends the full canonical decomposition of `c` to `out`.
fn decompose(c: char, out: &mut Vec<char>) {
    let cp = c as u32;
    if (S_BASE..S_BASE + S_COUNT).contains(&cp) {
        let s = cp - S_BASE;
        let ch = |v: u32| char::from_u32(v).expect("Hangul jamo are valid");
        out.push(ch(L_BASE + s / N_COUNT));
        out.push(ch(V_BASE + (s % N_COUNT) / T_COUNT));
        if !s.is_multiple_of(T_COUNT) {
            out.push(ch(T_BASE + s % T_COUNT));
        }
        return;
    }
    match DECOMPOSITION.binary_search_by_key(&cp, |&(c, _, _)| c) {
        Ok(i) => {
            let (_, a, b) = DECOMPOSITION[i];
            decompose(char::from_u32(a).expect("table holds valid code points"), out);
            if b != 0 {
                decompose(char::from_u32(b).expect("table holds valid code points"), out);
            }
        }
        Err(_) => out.push(c),
    }
}

/// The primary composite of `a` followed by `b`, if NFC composes them.
fn compose(a: char, b: char) -> Option<char> {
    let (a, b) = (a as u32, b as u32);
    if (L_BASE..L_BASE + L_COUNT).contains(&a) && (V_BASE..V_BASE + V_COUNT).contains(&b) {
        return char::from_u32(S_BASE + ((a - L_BASE) * V_COUNT + (b - V_BASE)) * T_COUNT);
    }
    if (S_BASE..S_BASE + S_COUNT).contains(&a) && (a - S_BASE).is_multiple_of(T_COUNT) && (T_BASE + 1..T_BASE + T_COUNT).contains(&b) {
        return char::from_u32(a + (b - T_BASE));
    }
    COMPOSITION
        .binary_search_by_key(&(a, b), |&(x, y, _)| (x, y))
        .ok()
        .map(|i| char::from_u32(COMPOSITION[i].2).expect("table holds valid code points"))
}

/// Normalises `text` to Unicode Normalization Form C (canonical decomposition, canonical
/// ordering, canonical composition). Text below U+0300 is always in NFC and is returned
/// unchanged without copying.
pub fn nfc(text: &str) -> Cow<'_, str> {
    if text.chars().all(|c| (c as u32) < 0x300) {
        return Cow::Borrowed(text);
    }
    let mut chars = Vec::with_capacity(text.len());
    for c in text.chars() {
        decompose(c, &mut chars);
    }
    // Canonical ordering: stable sort of every run of non-starters by combining class.
    let mut i = 0;
    while i < chars.len() {
        if combining_class(chars[i]) == 0 {
            i += 1;
            continue;
        }
        let start = i;
        while i < chars.len() && combining_class(chars[i]) != 0 {
            i += 1;
        }
        chars[start..i].sort_by_key(|&c| combining_class(c));
    }
    // Canonical composition.
    let mut out: Vec<char> = Vec::with_capacity(chars.len());
    let mut starter: Option<usize> = None;
    let mut last_class = 0u8;
    for c in chars {
        let class = combining_class(c);
        if let Some(s) = starter {
            let adjacent = out.len() == s + 1;
            // `c` is blocked if something between it and the starter has class 0 or ≥ its own.
            let blocked = !adjacent && (last_class == 0 || last_class >= class);
            if !blocked {
                if let Some(composite) = compose(out[s], c) {
                    out[s] = composite;
                    continue;
                }
            }
        }
        if class == 0 {
            starter = Some(out.len());
        }
        out.push(c);
        last_class = class;
    }
    let result: String = out.into_iter().collect();
    if result == text { Cow::Borrowed(text) } else { Cow::Owned(result) }
}
