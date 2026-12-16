use std::fmt;

/// Errors from `rust-vulkan`.
#[derive(Debug, Clone, PartialEq)]
pub enum Error {
    /// Vulkan compute cannot be used here: `libvulkan` or `libshaderc` is missing or lacks a
    /// needed symbol, there is no suitable device, or the device lacks a required feature.
    Unavailable(String),
    /// A Vulkan call failed.
    Vulkan {
        /// The C function that failed, e.g. `vkAllocateMemory`.
        call: &'static str,
        /// Its `VkResult`.
        code: i32,
        /// The result's name, e.g. `VK_ERROR_OUT_OF_DEVICE_MEMORY`.
        message: String,
    },
    /// shaderc rejected a kernel source, or its SPIR-V uses a layout this crate does not
    /// support; `log` says why.
    Compile {
        /// The compiler's or reflection's message.
        log: String,
    },
    /// An invalid argument: wrong length, empty buffer, wrong kernel arguments, a buffer of
    /// another device.
    Config(String),
    /// An error from `rust-gpt` (data, tokenizer, checkpoint files, I/O).
    Gpt(rust_gpt::Error),
    /// An error from `rust-llm` (model files, tokenizer, options of `rustllm-vk`).
    Llm(rust_llm::Error),
}

/// `Result<T, rust_vulkan::Error>`.
pub type Result<T> = std::result::Result<T, Error>;

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unavailable(msg) => write!(f, "Vulkan compute is not available: {msg}"),
            Self::Vulkan { call, code, message } => write!(f, "{call} failed ({code}): {message}"),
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

impl From<rust_math::MathError> for Error {
    fn from(e: rust_math::MathError) -> Self {
        Self::Gpt(e.into())
    }
}
