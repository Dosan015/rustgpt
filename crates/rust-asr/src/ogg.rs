//! The Ogg container (RFC 3533): pages with checksums → the packets of its first stream.

use crate::{Error, Result};

/// A packet, with what its page says about time.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Packet {
    /// The packet's bytes.
    pub data: Vec<u8>,
    /// Set on the last packet that ends on a page: the page's position (for Opus: 48 kHz samples up to its end).
    pub position: Option<u64>,
    /// Is this the last packet of the stream?
    pub last: bool,
}

/// The packets of the first stream in the file; pages of streams that run beside it are left out.
///
/// # Errors
/// [`Error::Format`] if the bytes are not Ogg pages, a page is cut short, fails its checksum or is missing, or another
/// stream follows the first.
pub fn packets(bytes: &[u8]) -> Result<Vec<Packet>> {
    let bad = |at: usize, m: &str| Error::Format(format!("Ogg page at byte {at}: {m}"));
    let (mut out, mut open, mut stream) = (Vec::<Packet>::new(), Vec::new(), None);
    let (mut at, mut next, mut ended) = (0, 0u32, false);
    while at < bytes.len() {
        let page = &bytes[at..];
        if !page.starts_with(b"OggS") {
            return Err(bad(at, "no OggS signature"));
        }
        let sizes = page.get(27..).and_then(|t| t.get(..usize::from(page[26]))).ok_or_else(|| bad(at, "cut short"))?;
        let head = 27 + sizes.len();
        let length = head + sizes.iter().map(|&s| usize::from(s)).sum::<usize>();
        let page = page.get(..length).ok_or_else(|| bad(at, "cut short"))?;
        let number = |i: usize| u32::from_le_bytes([page[i], page[i + 1], page[i + 2], page[i + 3]]);
        if page[4] != 0 || checksum(page) != number(22) {
            return Err(bad(at, "damaged (wrong version or checksum)"));
        }
        let (flags, serial, sequence) = (page[5], number(14), number(18));
        if *stream.get_or_insert(serial) == serial && !ended {
            if sequence != next && !out.is_empty() {
                return Err(bad(at, "pages are missing before it"));
            }
            next = sequence.wrapping_add(1);
            if (flags & 1 == 1) == open.is_empty() {
                return Err(bad(at, "does not continue the packet before it"));
            }
            let (mut from, mut finished) = (head, false);
            for &s in sizes {
                open.extend_from_slice(&page[from..from + usize::from(s)]);
                from += usize::from(s);
                if s < 255 {
                    out.push(Packet { data: std::mem::take(&mut open), position: None, last: false });
                    finished = true;
                }
            }
            ended = flags & 4 != 0;
            if let Some(p) = out.last_mut() {
                if finished {
                    p.position = Some(u64::from(number(6)) | u64::from(number(10)) << 32);
                }
                p.last = ended;
            }
        } else if ended && flags & 2 != 0 {
            return Err(bad(at, "a second stream follows the first: split the file"));
        }
        at += length;
    }
    if !open.is_empty() {
        return Err(bad(bytes.len(), "the last packet is cut short"));
    }
    Ok(out)
}

/// CRC-32 with polynomial 0x04C11DB7, no reflection, over the page with its checksum field as zero.
fn checksum(page: &[u8]) -> u32 {
    const TABLE: [u32; 256] = {
        let mut table = [0; 256];
        let mut i = 0;
        while i < 256 {
            let mut c = (i as u32) << 24;
            let mut bit = 0;
            while bit < 8 {
                c = if c >> 31 == 1 { c << 1 ^ 0x04C1_1DB7 } else { c << 1 };
                bit += 1;
            }
            table[i] = c;
            i += 1;
        }
        table
    };
    page.iter().enumerate().fold(0, |c, (i, &b)| {
        let b = if (22..26).contains(&i) { 0 } else { b };
        c << 8 ^ TABLE[(c >> 24) as usize ^ usize::from(b)]
    })
}
