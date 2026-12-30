//! Audio files by content, whatever they are called: WAV ([`wav`]) and Ogg/Opus voice messages ([`opus`]).

use std::path::Path;

use crate::wav::{self, Audio};
use crate::{Error, Result, opus};

/// Reads an audio file as mono samples: a WAV file at its own rate, an Opus file at 16 kHz.
///
/// # Errors
/// [`Error::Io`] if it cannot be read, [`Error::Format`] (the message starts with the path) for another format or as
/// [`wav::parse`] and [`opus::parse`].
pub fn read(path: impl AsRef<Path>) -> Result<Audio> {
    let path = path.as_ref();
    let bytes = std::fs::read(path).map_err(|e| std::io::Error::new(e.kind(), format!("{}: {e}", path.display())))?;
    let audio = match bytes.get(..4) {
        Some(b"RIFF") => wav::parse(&bytes),
        Some(b"OggS") => opus::parse(&bytes),
        _ => Err(Error::Format("neither WAV nor Ogg/Opus, the formats read here".into())),
    };
    audio.map_err(|e| match e {
        Error::Format(m) => Error::Format(format!("{}: {m}", path.display())),
        other => other,
    })
}
