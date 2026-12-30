//! `rust-asr`: speech recognition in pure Rust, std only (SPEC §5j).
//!
//! Stage S3: audio input. [`wav`] reads WAV files (16-bit PCM or 32-bit float, any channel
//! count, mixed down to mono), [`resample`] converts the sample rate, and [`fbank`] computes
//! Kaldi-style log mel filterbank features (the input of transducer encoders such as
//! icefall's Zipformer), using our own [`fft`].
//!
//! Stage S5: [`model::Model`] reads a checkpoint directory and turns audio into text with [`embed`] (convolutional
//! subsampling), [`encoder`] (Zapformer), [`decoder`] and [`joiner`] (a token-and-duration transducer), [`mod@search`]
//! (greedy, beam) and [`vocabulary`]. [`audio`] opens WAV files and Opus voice messages ([`ogg`], [`opus`]), [`segment`] cuts long audio, [`cli`] is the `rustasr` command.
//!
//! ```
//! use rust_asr::fbank::{Fbank, FbankConfig};
//!
//! let audio: Vec<f32> = (0..16000).map(|i| (i as f32 * 0.05).sin() * 0.1).collect();
//! let fbank = Fbank::new(FbankConfig::default()).unwrap();
//! let features = fbank.compute(&audio).unwrap();
//! assert_eq!(features.bins, 80);
//! assert_eq!(features.frames, 98); // 1 + (16000 − 400) / 160
//! ```

#![warn(missing_docs)]
#![forbid(unsafe_code)]

pub mod audio;
pub mod cli;
pub mod decoder;
pub mod embed;
pub mod encoder;
pub mod fbank;
pub mod fft;
pub mod joiner;
pub mod model;
pub mod nn;
pub mod ogg;
pub mod opus;
pub mod resample;
pub mod search;
pub mod segment;
pub mod vocabulary;
pub mod wav;
pub mod weights;

mod error;

pub use error::{Error, Result};
