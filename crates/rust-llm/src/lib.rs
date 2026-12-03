//! # rust-llm
//!
//! Runs open-weight language models (Qwen3 first) in pure Rust, **std only**.
//! See SPEC §5c for the plan.
//!
//! v0.1.0 (stage L1) reads the weights:
//! * [`safetensors`] parses and validates Hugging Face `.safetensors` files;
//! * [`checkpoint`] opens a model directory, single-file or sharded
//!   (`model.safetensors.index.json`);
//! * [`rglm`] is this crate's own single-file weight format, and [`convert`] streams a
//!   checkpoint into it in constant memory (a 4 GB model does not fit a phone's RAM);
//! * [`dtype`] converts between `bf16`, `f16` and `f32`.
//!
//! v0.2.0 (stage L2) adds the tokenizer:
//! * [`unicode`]: `\p{L}`, `\p{N}`, `\s` and NFC from Unicode 16.0.0 tables;
//! * [`tokenizer`]: Hugging Face `tokenizer.json` (byte-level BPE, the Qwen pre-tokenizer,
//!   added tokens) and the Qwen3 chat format ([`tokenizer::chat`]).
//!
//! v0.3.0 (stage L3) runs the model: [`qwen3`] is the Qwen3 decoder with a KV cache,
//! `bf16` or `f32` weights and `f32` arithmetic.
//!
//! v0.4.0 (stage L4) makes it fast: matrix products run on several threads
//! (`rust_math::parallel`), prompts go through blocked GEMM, and weights can be stored as
//! 8-bit (`Q8`) or 4-bit (`Q4`) blocks.
//!
//! The `rustllm` binary exposes `convert`, `inspect`, `tokenize`, `generate` and
//! `perplexity` ([`cli`]).

#![warn(missing_docs)]

pub mod checkpoint;
pub mod cli;
pub mod convert;
pub mod dtype;
mod error;
mod hash;
pub mod rglm;
pub mod qwen3;
pub mod safetensors;
pub mod tokenizer;
pub mod unicode;

pub use error::{Error, Result};
