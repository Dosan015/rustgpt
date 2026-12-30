//! Errors of `rust-asr`.

use std::fmt;

/// Everything that can go wrong in `rust-asr`.
#[derive(Debug)]
pub enum Error {
    /// Reading a file failed.
    Io(std::io::Error),
    /// A malformed or unsupported file; the message starts with the path when there is one.
    Format(String),
    /// Bad arguments or settings.
    Config(String),
}

/// `Result` with [`Error`].
pub type Result<T> = std::result::Result<T, Error>;

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(e) => write!(f, "I/O error: {e}"),
            Self::Format(m) => write!(f, "format error: {m}"),
            Self::Config(m) => write!(f, "configuration error: {m}"),
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(e) => Some(e),
            _ => None,
        }
    }
}

impl From<std::io::Error> for Error {
    fn from(e: std::io::Error) -> Self {
        Self::Io(e)
    }
}

impl From<rust_llm::Error> for Error {
    fn from(e: rust_llm::Error) -> Self {
        match e {
            rust_llm::Error::Io(e) => Self::Io(std::io::Error::other(e)),
            rust_llm::Error::Config(m) => Self::Config(m),
            other => Self::Format(other.to_string()),
        }
    }
}
