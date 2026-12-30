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
//! (`rust_math::parallel`), long prompts go through blocked GEMM, and weights can be stored as
//! 8-bit (`Q8`) or 4-bit (`Q4`) blocks.
//!
//! v0.5.0 (stage L5) holds conversations: [`session`] keeps the messages and reuses the
//! KV cache between turns, [`generation`] reads `generation_config.json` and applies the
//! repetition penalty, and [`tokenizer::chat`] knows the Qwen3 and farabi templates.
//!
//! v0.6.0 (stage L7) fine-tunes: [`finetune`] trains LoRA adapters on the frozen, quantised
//! weights with `rust-grad`.
//!
//! v0.7.0 measures: [`eval`] scores a model on a question set with accepted answers.
//!
//! v0.8.0 mixes precisions: [`mix`] selects matrices to store in 4 bits (`convert --dtype
//! mixed`) and builds such a file from existing `Q8` and `Q4` conversions.
//!
//! v0.9.0 calibrates: [`calibrate`] learns from a text how much each weight matters and
//! re-quantises matrices to `Q4` with each block's scale fitted to that (same format).
//! Since v0.13.0 this covers Qwen3.5's DeltaNet matrices too ([`mix::MatrixKind`]).
//!
//! v0.10.0 limits the output: [`vocab`] chooses the tokens a corpus uses, and
//! [`qwen3::Qwen3::set_output_vocab`] multiplies only their rows of the output table.
//!
//! v0.18.0 measures speed: [`bench`](mod@bench) times prefill, decode and sampling (`rustllm bench`).
//!
//! v0.20.0 adds [`speculative`] decoding with drafts looked up in the context (`--draft N`):
//! on `Q8`/`Q4` weights the output equals plain decoding.
//!
//! The `rustllm` binary exposes `bench`, `convert`, `mix`, `calibrate`, `quantize`, `vocab`,
//! `inspect`, `tokenize`, `generate`, `chat`, `perplexity`, `finetune` and `eval` ([`cli`]).

#![warn(missing_docs)]
#![deny(unsafe_code)]

pub mod bench;
pub mod calibrate;
pub mod checkpoint;
pub mod cli;
pub mod convert;
pub mod dtype;
mod error;
pub mod eval;
pub mod finetune;
pub mod generation;
pub mod graph;
mod hash;
pub mod mix;
#[allow(unsafe_code)]
pub mod mmap;
pub mod rglm;
pub mod qwen3;
pub mod retrieve;
pub mod safetensors;
pub mod session;
pub mod speculative;
pub mod tokenizer;
pub mod tools;
pub mod unicode;
pub mod vocab;

pub use error::{Error, Result};
