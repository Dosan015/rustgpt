//! Saving and loading models (stage 19).
//!
//! A checkpoint is a directory with three files:
//!
//! | File | Contents |
//! |---|---|
//! | `config.json` | [`GptConfig`] |
//! | `vocab.json` | the tokenizer ([`AnyTokenizer::to_json`]) |
//! | `weights.bin` | all parameters, in [`Module::parameters`] order |
//!
//! `weights.bin` layout (all integers little-endian):
//!
//! ```text
//! magic "RGPT" | version u32 = 1 | dtype u8 (0 = f32, 1 = f64) | count u32
//! per tensor:  rank u32 | dims u64 × rank | elements (f32 or f64) × Π dims
//! ```

use std::fs;
use std::path::Path;

use rust_grad::nn::Module;
use rust_math::{DType, Float, Tensor};

use crate::model::{Gpt, GptConfig};
use crate::tokenizer::AnyTokenizer;
use crate::{Error, Result};

const MAGIC: &[u8; 4] = b"RGPT";
const VERSION: u32 = 1;

/// Serialises all parameters of `gpt` into the `weights.bin` format.
pub fn weights_to_bytes<T: Float>(gpt: &Gpt<T>) -> Vec<u8> {
    let params = gpt.parameters();
    let mut out = Vec::new();
    out.extend_from_slice(MAGIC);
    out.extend_from_slice(&VERSION.to_le_bytes());
    let f64_file = T::DTYPE == DType::F64;
    out.push(u8::from(f64_file));
    out.extend_from_slice(&(params.len() as u32).to_le_bytes());
    for p in &params {
        let value = p.value();
        let dims = value.shape().dims();
        out.extend_from_slice(&(dims.len() as u32).to_le_bytes());
        for d in dims {
            out.extend_from_slice(&(d as u64).to_le_bytes());
        }
        for &x in value.iter() {
            if f64_file {
                out.extend_from_slice(&x.to_f64().to_le_bytes());
            } else {
                out.extend_from_slice(&(x.to_f64() as f32).to_le_bytes());
            }
        }
    }
    out
}

struct Reader<'a> {
    bytes: &'a [u8],
}

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        if self.bytes.len() < n {
            return Err(Error::Format("weights.bin is truncated".into()));
        }
        let (head, rest) = self.bytes.split_at(n);
        self.bytes = rest;
        Ok(head)
    }

    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().expect("4 bytes")))
    }

    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().expect("8 bytes")))
    }
}

/// Loads parameters from `weights.bin` bytes into `gpt`. The file may be `f32` or
/// `f64` regardless of `T`. Nothing is changed unless the whole file is valid.
///
/// # Errors
/// [`Error::Format`] for a bad header, truncation, trailing bytes, or a tensor count
/// or shape that does not match the model.
pub fn load_weights_from_bytes<T: Float>(gpt: &Gpt<T>, bytes: &[u8]) -> Result<()> {
    let mut r = Reader { bytes };
    if r.take(4)? != MAGIC {
        return Err(Error::Format("not a weights.bin file (bad magic)".into()));
    }
    let version = r.u32()?;
    if version != VERSION {
        return Err(Error::Format(format!("unsupported weights.bin version {version}")));
    }
    let f64_file = match r.take(1)?[0] {
        0 => false,
        1 => true,
        d => return Err(Error::Format(format!("unknown dtype tag {d}"))),
    };
    let params = gpt.parameters();
    let count = r.u32()? as usize;
    if count != params.len() {
        return Err(Error::Format(format!("file has {count} tensors, model has {}", params.len())));
    }
    let mut tensors = Vec::with_capacity(count);
    for (i, p) in params.iter().enumerate() {
        let rank = r.u32()? as usize;
        let dims = (0..rank).map(|_| r.u64().map(|d| d as usize)).collect::<Result<Vec<_>>>()?;
        let expected = p.shape().dims();
        if dims != expected {
            return Err(Error::Format(format!("tensor {i} has shape {dims:?}, model expects {expected:?}")));
        }
        let n: usize = dims.iter().product();
        let width = if f64_file { 8 } else { 4 };
        let raw = r.take(n * width)?;
        let data: Vec<T> = raw
            .chunks_exact(width)
            .map(|c| {
                T::from_f64(if f64_file {
                    f64::from_le_bytes(c.try_into().expect("8 bytes"))
                } else {
                    f32::from_le_bytes(c.try_into().expect("4 bytes")) as f64
                })
            })
            .collect();
        tensors.push(Tensor::new(dims, data)?);
    }
    if !r.bytes.is_empty() {
        return Err(Error::Format(format!("{} unexpected trailing bytes", r.bytes.len())));
    }
    for (p, t) in params.iter().zip(tensors) {
        p.set_value(t)?;
    }
    Ok(())
}

/// Writes `config.json`, `vocab.json` and `weights.bin` into `dir` (created if needed).
///
/// # Errors
/// [`Error::Io`] on write failure; [`Error::Config`] if the config cannot be stored
/// or the tokenizer's vocabulary size differs from the model's.
pub fn save<T: Float>(dir: impl AsRef<Path>, gpt: &Gpt<T>, tokenizer: &AnyTokenizer) -> Result<()> {
    use crate::tokenizer::Tokenizer;
    if tokenizer.vocab_size() != gpt.config().vocab_size {
        return Err(Error::Config(format!(
            "tokenizer has {} tokens, model expects {}",
            tokenizer.vocab_size(),
            gpt.config().vocab_size
        )));
    }
    let dir = dir.as_ref();
    fs::create_dir_all(dir)?;
    fs::write(dir.join("config.json"), gpt.config().to_json()?)?;
    fs::write(dir.join("vocab.json"), tokenizer.to_json())?;
    fs::write(dir.join("weights.bin"), weights_to_bytes(gpt))?;
    Ok(())
}

/// Loads a checkpoint written by [`save`].
///
/// # Errors
/// [`Error::Io`] for missing files, [`Error::Format`] for corrupt ones, and
/// [`Error::Format`] if the tokenizer and config disagree on the vocabulary size.
pub fn load<T: Float>(dir: impl AsRef<Path>) -> Result<(Gpt<T>, AnyTokenizer)> {
    use crate::tokenizer::Tokenizer;
    let dir = dir.as_ref();
    let config = GptConfig::from_json(&fs::read_to_string(dir.join("config.json"))?)?;
    let tokenizer = AnyTokenizer::from_json(&fs::read_to_string(dir.join("vocab.json"))?)?;
    if tokenizer.vocab_size() != config.vocab_size {
        return Err(Error::Format(format!(
            "vocab.json has {} tokens, config.json says {}",
            tokenizer.vocab_size(),
            config.vocab_size
        )));
    }
    let gpt = Gpt::new(config)?;
    load_weights_from_bytes(&gpt, &fs::read(dir.join("weights.bin"))?)?;
    Ok((gpt, tokenizer))
}
