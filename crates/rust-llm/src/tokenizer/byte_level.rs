//! GPT-2's byte-level alphabet: each of the 256 byte values is written as one printable
//! character, so that BPE can run on strings. Printable bytes (`!`..`~`, `¡`..`¬`,
//! `®`..`ÿ`) stand for themselves; the other 68 bytes map to U+0100 and up, in order.

/// The character that stands for each byte.
pub fn byte_to_char() -> [char; 256] {
    let mut table = ['\0'; 256];
    let mut next = 256u32;
    for (b, slot) in table.iter_mut().enumerate() {
        let printable = (0x21..=0x7E).contains(&b) || (0xA1..=0xAC).contains(&b) || (0xAE..=0xFF).contains(&b);
        let cp = if printable {
            b as u32
        } else {
            next += 1;
            next - 1
        };
        *slot = char::from_u32(cp).expect("below U+0200");
    }
    table
}

/// Every character of the alphabet is below this code point (256 + 68 = U+0144).
pub const ALPHABET_END: u32 = 0x144;

/// The inverse of [`byte_to_char`]: index by code point (below [`ALPHABET_END`]).
pub fn char_to_byte() -> [Option<u8>; ALPHABET_END as usize] {
    let mut table = [None; ALPHABET_END as usize];
    for (b, c) in byte_to_char().into_iter().enumerate() {
        table[c as usize] = Some(b as u8);
    }
    table
}
