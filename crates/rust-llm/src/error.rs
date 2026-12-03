use std::fmt;

/// Errors from `rust-llm`.
#[derive(Debug, Clone, PartialEq)]
pub enum Error {
    /// A file could not be read or written.
    Io(String),
    /// A weight or model file is malformed or corrupt.
    Format(String),
    /// An invalid argument, option or request (e.g. a tensor that does not exist).
    Config(String),
}

/// `Result<T, rust_llm::Error>`.
pub type Result<T> = std::result::Result<T, Error>;

impl From<std::io::Error> for Error {
    fn from(e: std::io::Error) -> Self {
        Self::Io(e.to_string())
    }
}

impl From<rust_math::MathError> for Error {
    fn from(e: rust_math::MathError) -> Self {
        Self::Config(e.to_string())
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(e) => write!(f, "I/O error: {e}"),
            Self::Format(msg) => write!(f, "invalid file: {msg}"),
            Self::Config(msg) => write!(f, "invalid argument: {msg}"),
        }
    }
}

impl std::error::Error for Error {}
