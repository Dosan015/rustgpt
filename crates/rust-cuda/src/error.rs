use std::fmt;

/// Errors from `rust-cuda`.
#[derive(Debug, Clone, PartialEq)]
pub enum Error {
    /// CUDA cannot be used here: the driver or NVRTC library is missing, lacks a needed
    /// symbol, or there is no GPU.
    Unavailable(String),
    /// A CUDA driver or NVRTC call failed.
    Driver {
        /// The C function that failed, e.g. `cuMemAlloc_v2`.
        call: &'static str,
        /// Its result code (`CUresult` or `nvrtcResult`).
        code: i32,
        /// The library's name and description of the code.
        message: String,
    },
    /// NVRTC rejected a kernel source; `log` is its compiler output.
    Compile {
        /// The compiler log.
        log: String,
    },
    /// An invalid argument: wrong length, empty buffer, wrong kernel arguments.
    Config(String),
    /// An error from `rust-gpt` (data, tokenizer, checkpoint files).
    Gpt(rust_gpt::Error),
    /// An error of rust-llm (model files, options, tokenizer) in `rustllm-gpu`.
    Llm(rust_llm::Error),
}

/// `Result<T, rust_cuda::Error>`.
pub type Result<T> = std::result::Result<T, Error>;

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unavailable(msg) => write!(f, "CUDA is not available: {msg}"),
            Self::Driver { call, code, message } => write!(f, "{call} failed ({code}): {message}"),
            Self::Compile { log } => write!(f, "kernel compilation failed:\n{log}"),
            Self::Config(msg) => write!(f, "invalid argument: {msg}"),
            Self::Gpt(e) => write!(f, "{e}"),
            Self::Llm(e) => write!(f, "{e}"),
        }
    }
}

impl std::error::Error for Error {}

impl From<rust_gpt::Error> for Error {
    fn from(e: rust_gpt::Error) -> Self {
        Self::Gpt(e)
    }
}

impl From<rust_llm::Error> for Error {
    fn from(e: rust_llm::Error) -> Self {
        Self::Llm(e)
    }
}

impl From<std::io::Error> for Error {
    fn from(e: std::io::Error) -> Self {
        Self::Gpt(e.into())
    }
}
