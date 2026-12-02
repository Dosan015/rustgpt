//! The GPT model and its configuration.

mod config;
mod gpt;

pub use config::{GptConfig, NormPosition};
pub use gpt::{Gpt, KvCache};
