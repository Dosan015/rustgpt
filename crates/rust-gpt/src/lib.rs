//! # rust-gpt — v0.7.0 Tokenizer, Dataset, Model (GPT-2 or Llama), Training, Inference, CLI
//!
//! A GPT written from scratch on top of `rust-math` and `rust-grad`, standard
//! library only.
//!
//! | Module | Contents |
//! |---|---|
//! | [`tokenizer`] | [`Tokenizer`](tokenizer::Tokenizer) trait, [`Vocab`](tokenizer::Vocab), character and BPE tokenizers |
//! | [`dataset`] | `.txt` / `.jsonl` / `.csv` loading, token datasets, batches |
//! | [`attention`] | Causal multi-head self-attention (with RoPE for Llama) |
//! | [`transformer`] | Feed-forward network (GELU or SwiGLU), norm (LayerNorm or RMSNorm) and the transformer block |
//! | [`model`] | [`GptConfig`](model::GptConfig), [`Architecture`](model::Architecture) and the [`Gpt`](model::Gpt) model |
//! | [`trainer`] | Training loop with warm-up + cosine schedule, gradient clipping, validation |
//! | [`sampling`] | [`Sampler`](sampling::Sampler): greedy, temperature, top-k, top-p |
//! | [`inference`] | Autoregressive [`generate`](inference::generate) through the allocation-free [`Decoder`](inference::Decoder) |
//! | [`checkpoint`] | `config.json` + `vocab.json` + `weights.bin` save/load, `train_state.bin` for resuming |
//! | [`cli`] | The `rustgpt` command line (`train`, `generate`, `tokenize`, `benchmark`) |
//!
//! ```
//! use rust_gpt::model::{Gpt, GptConfig};
//! use rust_gpt::tokenizer::{CharTokenizer, Tokenizer};
//!
//! let tok = CharTokenizer::from_text("hello world");
//! let ids = tok.encode("hello")?;
//! let gpt = Gpt::<f32>::new(GptConfig::tiny(tok.vocab_size(), 8))?;
//! let logits = gpt.forward(&ids, 1)?;           // [batch = 1, T = 5, vocab]
//! assert_eq!(logits.shape().dims(), vec![1, 5, tok.vocab_size()]);
//! # Ok::<(), rust_gpt::Error>(())
//! ```

#![warn(missing_docs)]

pub mod attention;
pub mod chat;
pub mod checkpoint;
pub mod cli;
pub mod dataset;
pub mod eval;
mod decoder;
mod error;
pub mod inference;
pub mod model;
pub mod sampling;
pub mod token_cache;
pub mod tokenizer;
pub mod trainer;
pub mod transformer;

pub use error::{Error, Result};
