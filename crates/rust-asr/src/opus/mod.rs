//! Opus voice messages (Telegram's `.ogg`, WhatsApp's `.opus`; RFC 6716, RFC 7845) → 16 kHz mono samples.
//!
//! Speech is coded by SILK up to 8 kHz; the hybrid mode adds the band above 8 kHz with CELT. The speech model hears
//! nothing above 8 kHz, so only SILK is decoded, straight at 16 kHz, and the CELT part is left unread. Packets coded by
//! CELT alone (music, very low delay) are refused.

mod range;
mod silk;
mod tables;

use crate::wav::Audio;
use crate::{Error, Result, ogg};

/// What the first byte of a packet says.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Kind {
    /// The SILK rate in kHz.
    khz: usize,
    /// Milliseconds per frame.
    ms: usize,
    stereo: bool,
}

/// Splits a packet into its frames (RFC 6716 §3.2).
fn frames(packet: &[u8]) -> Result<(Kind, Vec<&[u8]>)> {
    let bad = |m: &str| Error::Format(format!("Opus packet: {m}"));
    let (&toc, mut rest) = packet.split_first().ok_or_else(|| bad("empty"))?;
    let config = usize::from(toc >> 3);
    let (khz, ms) = match config {
        0..12 => (8 + 4 * (config / 4), [10, 20, 40, 60][config % 4]),
        12..16 => (16, [10, 20][config % 2]),
        _ => return Err(bad("coded by CELT alone (music or very low delay), which this decoder does not read")),
    };
    let kind = Kind { khz, ms, stereo: toc >> 2 & 1 == 1 };
    let take = |rest: &mut &[u8]| -> Result<usize> {
        let (&a, tail) = rest.split_first().ok_or_else(|| bad("cut short"))?;
        *rest = tail;
        if a < 252 {
            return Ok(usize::from(a));
        }
        let (&b, tail) = rest.split_first().ok_or_else(|| bad("cut short"))?;
        *rest = tail;
        Ok(usize::from(a) + 4 * usize::from(b))
    };
    let mut sizes = Vec::new();
    match toc & 3 {
        0 => {}
        1 if rest.len() % 2 == 0 => sizes.push(rest.len() / 2),
        1 => return Err(bad("two equal frames of an odd length")),
        2 => sizes.push(take(&mut rest)?),
        _ => {
            let (&head, tail) = rest.split_first().ok_or_else(|| bad("cut short"))?;
            rest = tail;
            let count = usize::from(head & 63);
            if count == 0 || count * ms > 120 {
                return Err(bad("wrong number of frames"));
            }
            if head & 64 != 0 {
                let mut padding = 0;
                loop {
                    let (&p, tail) = rest.split_first().ok_or_else(|| bad("cut short"))?;
                    rest = tail;
                    padding += usize::from(p.min(254));
                    if p < 255 {
                        break;
                    }
                }
                rest = rest.len().checked_sub(padding).map(|n| &rest[..n]).ok_or_else(|| bad("cut short"))?;
            }
            if head & 128 != 0 {
                for _ in 1..count {
                    sizes.push(take(&mut rest)?);
                }
            } else if rest.len() % count == 0 {
                sizes = vec![rest.len() / count; count - 1];
            } else {
                return Err(bad("equal frames of a wrong length"));
            }
        }
    }
    let mut out = Vec::with_capacity(sizes.len() + 1);
    for s in sizes {
        let (frame, tail) = rest.split_at_checked(s).ok_or_else(|| bad("cut short"))?;
        out.push(frame);
        rest = tail;
    }
    out.push(rest);
    if out.iter().any(|f| f.len() > 1275) {
        return Err(bad("a frame is too long"));
    }
    Ok((kind, out))
}

/// Decodes an Opus stream packet by packet into 16-bit samples at 16 kHz, mono.
pub struct Decoder {
    silk: silk::Silk,
}

impl Default for Decoder {
    fn default() -> Self {
        Self::new()
    }
}

impl Decoder {
    /// A decoder at the start of a stream.
    pub fn new() -> Self {
        Self { silk: silk::Silk::new() }
    }

    /// Appends the packet's samples to `out`. Frames that were not sent (silence, DTX) give silence.
    ///
    /// # Errors
    /// [`Error::Format`] for a malformed packet or one coded by CELT alone; `out` is unchanged then.
    pub fn decode(&mut self, packet: &[u8], out: &mut Vec<i16>) -> Result<()> {
        let (kind, frames) = frames(packet)?;
        for frame in frames {
            self.silk.decode((frame.len() > 1).then_some(frame), kind.khz, kind.ms, kind.stereo, out);
        }
        Ok(())
    }
}

/// Decodes the bytes of an Ogg/Opus file.
///
/// # Errors
/// As [`ogg::packets`]; [`Error::Format`] if the stream is not Opus with one or two channels, or as [`Decoder::decode`]
/// (the message says at which second).
pub fn parse(bytes: &[u8]) -> Result<Audio> {
    let bad = |m: String| Err(Error::Format(m));
    let packets = ogg::packets(bytes)?;
    let head = packets.first().map_or(&[][..], |p| &p.data);
    if head.len() < 19 || !head.starts_with(b"OpusHead") {
        return bad("an Ogg file, but not Opus (Vorbis, Speex and FLAC are not read)".into());
    }
    if head[8] >> 4 != 0 || head[18] != 0 || !(1..=2).contains(&head[9]) {
        return bad(format!("Opus with {} channels, mapping {}, version {}: only plain mono and stereo are read", head[9], head[18], head[8]));
    }
    let skip = usize::from(u16::from_le_bytes([head[10], head[11]])) / 3;
    let gain = 10f32.powf(f32::from(i16::from_le_bytes([head[16], head[17]])) / (20.0 * 256.0));
    let (mut decoder, mut pcm) = (Decoder::new(), Vec::new());
    // where the page before ended: in the file's count and in ours
    let (mut position, mut length) = (0u64, 0usize);
    for packet in packets.iter().skip(2) {
        if let Err(Error::Format(m)) = decoder.decode(&packet.data, &mut pcm) {
            return bad(format!("{m} (at {:.1} s)", pcm.len() as f64 / 16000.0));
        }
        if let Some(end) = packet.position {
            // the last page may end before its last frame does
            let said = (end.saturating_sub(position) / 3) as usize;
            if packet.last && end != u64::MAX {
                pcm.truncate(length.saturating_add(said).min(pcm.len()));
            }
            (position, length) = (end, pcm.len());
        }
    }
    let samples = pcm.iter().skip(skip).map(|&s| f32::from(s) / 32768.0 * gain).collect();
    Ok(Audio { sample_rate: 16000, samples })
}
