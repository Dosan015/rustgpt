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
//! The `rustllm` binary exposes `convert` and `inspect` ([`cli`]).

#![warn(missing_docs)]

pub mod checkpoint;
pub mod cli;
pub mod convert;
pub mod dtype;
mod error;
mod hash;
pub mod rglm;
pub mod safetensors;

pub use error::{Error, Result};
