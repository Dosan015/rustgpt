use std::fmt;

use rust_math::MathError;

/// Errors from `rust-gpt`.
#[derive(Debug, Clone, PartialEq)]
pub enum Error {
    /// A tensor/shape error from `rust-math` or `rust-grad`.
    Math(MathError),
    /// Text contains a token the vocabulary does not know.
    UnknownToken(String),
    /// An id is outside the vocabulary.
    UnknownId(usize),
    /// A file could not be read.
    Io(String),
    /// A data file is malformed (`line` is 1-based).
    Parse {
        /// Line where the problem was found.
        line: usize,
        /// What went wrong.
        reason: String,
    },
    /// Not enough data for the requested operation.
    Data(String),
    /// An invalid configuration or argument.
    Config(String),
    /// A saved model file is corrupt or does not match the model.
    Format(String),
}

/// `Result<T, rust_gpt::Error>`.
pub type Result<T> = std::result::Result<T, Error>;

impl From<MathError> for Error {
    fn from(e: MathError) -> Self {
        Self::Math(e)
    }
}

impl From<std::io::Error> for Error {
    fn from(e: std::io::Error) -> Self {
        Self::Io(e.to_string())
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Math(e) => write!(f, "{e}"),
            Self::UnknownToken(t) => write!(f, "unknown token {t:?}"),
            Self::UnknownId(id) => write!(f, "unknown token id {id}"),
            Self::Io(e) => write!(f, "I/O error: {e}"),
            Self::Parse { line, reason } => write!(f, "parse error on line {line}: {reason}"),
            Self::Data(msg) => write!(f, "data error: {msg}"),
            Self::Config(msg) => write!(f, "invalid configuration: {msg}"),
            Self::Format(msg) => write!(f, "invalid model file: {msg}"),
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Math(e) => Some(e),
            _ => None,
        }
    }
}
