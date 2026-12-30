//! WAV files: RIFF/WAVE with a `fmt ` chunk of 16-bit integer PCM (format 1) or 32-bit float
//! (format 3), also inside `WAVE_FORMAT_EXTENSIBLE` (0xFFFE). Channels are averaged to mono.
//! Samples come out as `f32` in [−1, 1) (integers divided by 32768).

use std::path::Path;

use crate::{Error, Result};

/// Mono audio.
#[derive(Debug, Clone, PartialEq)]
pub struct Audio {
    /// Samples per second.
    pub sample_rate: u32,
    /// Samples in [−1, 1) for integer files (float files are passed through).
    pub samples: Vec<f32>,
}

impl Audio {
    /// Duration in seconds.
    pub fn seconds(&self) -> f64 {
        self.samples.len() as f64 / f64::from(self.sample_rate)
    }
}

/// Reads a WAV file.
///
/// # Errors
/// [`Error::Io`] if it cannot be read; as [`parse`] (the message starts with the path).
pub fn read(path: impl AsRef<Path>) -> Result<Audio> {
    let path = path.as_ref();
    let bytes = std::fs::read(path).map_err(|e| std::io::Error::new(e.kind(), format!("{}: {e}", path.display())))?;
    parse(&bytes).map_err(|e| match e {
        Error::Format(m) => Error::Format(format!("{}: {m}", path.display())),
        other => other,
    })
}

/// Parses the bytes of a WAV file.
///
/// # Errors
/// [`Error::Format`] for a missing RIFF/WAVE signature, a chunk that runs past the end, a
/// missing `fmt ` or `data` chunk, an unsupported encoding (only 16-bit PCM and 32-bit float),
/// zero channels or sample rate, or a `data` length that is not a whole number of frames.
pub fn parse(bytes: &[u8]) -> Result<Audio> {
    let bad = |m: &str| Error::Format(m.to_string());
    if bytes.len() < 12 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err(bad("not a WAV file (no RIFF/WAVE signature)"));
    }
    let mut pos = 12;
    let mut format: Option<(u16, u16, u32, u16)> = None;
    while pos + 8 <= bytes.len() {
        let id = &bytes[pos..pos + 4];
        let len = u32::from_le_bytes(bytes[pos + 4..pos + 8].try_into().expect("4 bytes")) as usize;
        let body = pos + 8;
        let end = body.checked_add(len).filter(|&e| e <= bytes.len()).ok_or_else(|| bad("a chunk runs past the end of the file"))?;
        let d = &bytes[body..end];
        if id == b"fmt " {
            if d.len() < 16 {
                return Err(bad("fmt chunk too short"));
            }
            let u16_at = |i: usize| u16::from_le_bytes([d[i], d[i + 1]]);
            let mut tag = u16_at(0);
            if tag == 0xFFFE {
                if d.len() < 26 {
                    return Err(bad("WAVE_FORMAT_EXTENSIBLE fmt chunk too short"));
                }
                tag = u16_at(24); // first two bytes of the sub-format GUID
            }
            let rate = u32::from_le_bytes(d[4..8].try_into().expect("4 bytes"));
            format = Some((tag, u16_at(2), rate, u16_at(14)));
        } else if id == b"data" {
            let (tag, channels, rate, bits) = format.ok_or_else(|| bad("data chunk before the fmt chunk"))?;
            if channels == 0 || rate == 0 {
                return Err(bad("zero channels or sample rate"));
            }
            let width = match (tag, bits) {
                (1, 16) => 2,
                (3, 32) => 4,
                _ => return Err(Error::Format(format!("unsupported encoding (format {tag}, {bits} bits): use 16-bit PCM or 32-bit float"))),
            };
            let frame = width * usize::from(channels);
            if !d.len().is_multiple_of(frame) {
                return Err(bad("data length is not a whole number of frames"));
            }
            let sample = |s: &[u8]| -> f32 {
                if width == 2 { f32::from(i16::from_le_bytes([s[0], s[1]])) / 32768.0 } else { f32::from_le_bytes([s[0], s[1], s[2], s[3]]) }
            };
            let samples = d
                .chunks_exact(frame)
                .map(|f| {
                    if channels == 1 {
                        sample(f)
                    } else {
                        let sum: f64 = f.chunks_exact(width).map(|s| f64::from(sample(s))).sum();
                        (sum / f64::from(channels)) as f32
                    }
                })
                .collect();
            return Ok(Audio { sample_rate: rate, samples });
        }
        pos = end + (len & 1); // chunks are padded to an even length
    }
    Err(bad(if format.is_some() { "no data chunk" } else { "no fmt chunk" }))
}

/// The bytes of a 16-bit PCM mono WAV file of `audio` (samples clamped to [−1, 1], rounded).
pub fn encode_pcm16(audio: &Audio) -> Vec<u8> {
    let data_len = audio.samples.len() * 2;
    let mut b = Vec::with_capacity(44 + data_len);
    b.extend_from_slice(b"RIFF");
    b.extend_from_slice(&((36 + data_len) as u32).to_le_bytes());
    b.extend_from_slice(b"WAVEfmt ");
    b.extend_from_slice(&16u32.to_le_bytes());
    b.extend_from_slice(&1u16.to_le_bytes());
    b.extend_from_slice(&1u16.to_le_bytes());
    b.extend_from_slice(&audio.sample_rate.to_le_bytes());
    b.extend_from_slice(&(audio.sample_rate * 2).to_le_bytes());
    b.extend_from_slice(&2u16.to_le_bytes());
    b.extend_from_slice(&16u16.to_le_bytes());
    b.extend_from_slice(b"data");
    b.extend_from_slice(&(data_len as u32).to_le_bytes());
    for &s in &audio.samples {
        let v = (f64::from(s.clamp(-1.0, 1.0)) * 32768.0).round().clamp(-32768.0, 32767.0) as i16;
        b.extend_from_slice(&v.to_le_bytes());
    }
    b
}
