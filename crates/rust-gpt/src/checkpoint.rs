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
//!
//! A mixture-of-experts model is written as version 2: the same, then its routing biases
//! (not parameters, see `MoeConfig::bias_rate`): `layers u32 | experts u32 | f32 × layers ·
//! experts`. Version 1 files of such a model load with zero biases; dense models stay version 1.

//!
//! While a run is in progress, [`save_training`] adds `train_state.bin`, which holds
//! everything needed to continue it (including its own copy of the other files, so one
//! atomic rename publishes a consistent state). [`save`] removes it: the run is complete.
//!
//! ```text
//! magic "RGTS" | version u32 = 3 | dtype u8
//! config.json, vocab.json, weights.bin   (u64 length + bytes, each)
//! TrainConfig | data length, fingerprint u64 | step u64 | batch RNG
//! dropout RNG count u32, RNGs | optimiser steps u32
//! per parameter: kind u8 | buffers
//! FNV-1a u64 checksum of everything above
//! ```
//!
//! `TrainConfig` is steps, batch size, warm-up, evaluation interval and batches, save
//! interval (0 = none), then in version 2 the gradient accumulation, then the seed (u64 each)
//! and the learning rates, weight decay and clipping (f64 bits), then in version 3 the
//! optimiser (u8: 0 = AdamW, 1 = Muon) and the Muon momentum (f64 bits, 0 for AdamW).
//! A parameter's kind is 0 (no state yet), 1 (AdamW: m elements, v elements) or, in
//! version 3 Muon runs, 2 (the Muon momentum buffer's elements).
//! Version 1 files (before gradient accumulation) load with `grad_accum = 1`, versions 1
//! and 2 with AdamW.

use std::fs;
use std::io::Write;
use std::path::Path;

use rust_grad::nn::Module;
use rust_grad::optim::{AdamWState, MuonState, OptimizerState};
use rust_math::{DType, Float, RngState, Tensor};

use crate::model::{Gpt, GptConfig};
use crate::tokenizer::AnyTokenizer;
use crate::trainer::{OptimizerKind, TrainConfig, TrainState};
use crate::{Error, Result};

const MAGIC: &[u8; 4] = b"RGPT";
const VERSION: u32 = 1;
/// `weights.bin` of a mixture of experts: version 1 plus the routing biases.
const VERSION_BIASES: u32 = 2;
const STATE_MAGIC: &[u8; 4] = b"RGTS";
const STATE_VERSION: u32 = 3;
const STATE_FILE: &str = "train_state.bin";

/// Serialises all parameters of `gpt` into the `weights.bin` format.
pub fn weights_to_bytes<T: Float>(gpt: &Gpt<T>) -> Vec<u8> {
    let params = gpt.parameters();
    let biases = gpt.expert_biases();
    let mut out = Vec::new();
    out.extend_from_slice(MAGIC);
    out.extend_from_slice(&(if biases.is_empty() { VERSION } else { VERSION_BIASES }).to_le_bytes());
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
        put_elements(&mut out, &value);
    }
    if !biases.is_empty() {
        out.extend_from_slice(&(biases.len() as u32).to_le_bytes());
        out.extend_from_slice(&(biases[0].len() as u32).to_le_bytes());
        for b in biases.iter().flatten() {
            out.extend_from_slice(&b.to_le_bytes());
        }
    }
    out
}

fn put_elements<T: Float>(out: &mut Vec<u8>, t: &Tensor<T>) {
    for &x in t.iter() {
        if T::DTYPE == DType::F64 {
            out.extend_from_slice(&x.to_f64().to_le_bytes());
        } else {
            out.extend_from_slice(&(x.to_f64() as f32).to_le_bytes());
        }
    }
}

struct Reader<'a> {
    bytes: &'a [u8],
}

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        if self.bytes.len() < n {
            return Err(Error::Format("file is truncated".into()));
        }
        let (head, rest) = self.bytes.split_at(n);
        self.bytes = rest;
        Ok(head)
    }

    fn u8(&mut self) -> Result<u8> {
        Ok(self.take(1)?[0])
    }

    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().expect("4 bytes")))
    }

    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().expect("8 bytes")))
    }

    fn f64(&mut self) -> Result<f64> {
        Ok(f64::from_bits(self.u64()?))
    }

    fn flag(&mut self) -> Result<bool> {
        match self.take(1)?[0] {
            0 => Ok(false),
            1 => Ok(true),
            b => Err(Error::Format(format!("invalid flag byte {b}"))),
        }
    }

    fn blob(&mut self) -> Result<&'a [u8]> {
        let n = usize::try_from(self.u64()?).map_err(|_| Error::Format("file is truncated".into()))?;
        self.take(n)
    }

    fn text(&mut self) -> Result<&'a str> {
        std::str::from_utf8(self.blob()?).map_err(|_| Error::Format("embedded text is not UTF-8".into()))
    }

    fn rng(&mut self) -> Result<RngState> {
        let words = [self.u64()?, self.u64()?, self.u64()?, self.u64()?];
        let pending = self.flag()?;
        let z = self.f64()?;
        Ok(RngState { words, spare_normal: pending.then_some(z) })
    }

    fn elements<T: Float>(&mut self, n: usize, f64_file: bool) -> Result<Vec<T>> {
        let width = if f64_file { 8 } else { 4 };
        Ok(self
            .take(n * width)?
            .chunks_exact(width)
            .map(|c| {
                T::from_f64(if f64_file {
                    f64::from_le_bytes(c.try_into().expect("8 bytes"))
                } else {
                    f32::from_le_bytes(c.try_into().expect("4 bytes")) as f64
                })
            })
            .collect())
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
    if version != VERSION && version != VERSION_BIASES {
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
        let data = r.elements(n, f64_file)?;
        tensors.push(Tensor::new(dims, data)?);
    }
    let layers = gpt.moe_layers().len();
    let experts = gpt.config().moe.map_or(0, |m| m.experts);
    let biases = if version == VERSION_BIASES {
        let (l, e) = (r.u32()? as usize, r.u32()? as usize);
        if (l, e) != (layers, experts) {
            return Err(Error::Format(format!("file has routing biases for {l} layers of {e} experts, the model has {layers} of {experts}")));
        }
        let values = r.elements::<f32>(l * e, false)?;
        if !values.iter().all(|v| v.is_finite()) {
            return Err(Error::Format("a routing bias is not finite".into()));
        }
        values.chunks_exact(e.max(1)).map(<[f32]>::to_vec).collect()
    } else {
        vec![vec![0.0f32; experts]; layers]
    };
    if !r.bytes.is_empty() {
        return Err(Error::Format(format!("{} unexpected trailing bytes", r.bytes.len())));
    }
    for (p, t) in params.iter().zip(tensors) {
        p.set_value(t)?;
    }
    gpt.set_expert_biases(&biases)
}

/// Writes `config.json`, `vocab.json` and `weights.bin` into `dir` (created if needed),
/// and removes the `train_state.bin` of an unfinished run.
///
/// # Errors
/// [`Error::Io`] on write failure; [`Error::Config`] if the config cannot be stored
/// or the tokenizer's vocabulary size differs from the model's.
pub fn save<T: Float>(dir: impl AsRef<Path>, gpt: &Gpt<T>, tokenizer: &AnyTokenizer) -> Result<()> {
    write_model(dir.as_ref(), gpt, tokenizer)?;
    match fs::remove_file(dir.as_ref().join(STATE_FILE)) {
        Err(e) if e.kind() != std::io::ErrorKind::NotFound => Err(e.into()),
        _ => Ok(()),
    }
}

/// Writes `bytes` to a temporary file and renames it, so that a crash leaves either the
/// old or the new contents.
fn write_atomic(path: &Path, bytes: &[u8]) -> Result<()> {
    let tmp = path.with_extension("tmp");
    let mut file = fs::File::create(&tmp)?;
    file.write_all(bytes)?;
    file.sync_all()?;
    fs::rename(&tmp, path)?;
    Ok(())
}

fn check_vocab<T: Float>(gpt: &Gpt<T>, tokenizer: &AnyTokenizer) -> Result<()> {
    use crate::tokenizer::Tokenizer;
    if tokenizer.vocab_size() != gpt.config().vocab_size {
        return Err(Error::Config(format!(
            "tokenizer has {} tokens, model expects {}",
            tokenizer.vocab_size(),
            gpt.config().vocab_size
        )));
    }
    Ok(())
}

fn write_model<T: Float>(dir: &Path, gpt: &Gpt<T>, tokenizer: &AnyTokenizer) -> Result<()> {
    check_vocab(gpt, tokenizer)?;
    let config = gpt.config().to_json()?;
    fs::create_dir_all(dir)?;
    write_atomic(&dir.join("config.json"), config.as_bytes())?;
    write_atomic(&dir.join("vocab.json"), tokenizer.to_json().as_bytes())?;
    write_atomic(&dir.join("weights.bin"), &weights_to_bytes(gpt))
}

/// Identifies a training corpus, so that a run is not continued on different data.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DataFingerprint {
    /// Number of tokens.
    pub len: u64,
    /// FNV-1a hash of the token ids.
    pub hash: u64,
}

impl DataFingerprint {
    /// Fingerprint of a token sequence.
    pub fn new(tokens: &[usize]) -> Self {
        let hash = tokens.iter().fold(FNV_OFFSET, |h, &t| fnv1a(h, &(t as u64).to_le_bytes()));
        Self { len: tokens.len() as u64, hash }
    }
}

const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;

fn fnv1a(hash: u64, bytes: &[u8]) -> u64 {
    bytes.iter().fold(hash, |h, &b| (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3))
}

/// An unfinished training run, as restored by [`load_training`].
#[derive(Debug)]
pub struct TrainingRun<T: Float> {
    /// The model with the weights at [`TrainState::step`].
    pub gpt: Gpt<T>,
    /// The tokenizer the corpus was encoded with.
    pub tokenizer: AnyTokenizer,
    /// Training hyper-parameters.
    pub config: TrainConfig,
    /// The corpus the run was started on.
    pub data: DataFingerprint,
    /// Optimiser and generators.
    pub state: TrainState<T>,
}

/// Returns `true` if `dir` holds an unfinished training run.
pub fn has_training(dir: impl AsRef<Path>) -> bool {
    dir.as_ref().join(STATE_FILE).exists()
}

fn put_blob(out: &mut Vec<u8>, bytes: &[u8]) {
    put_u64(out, bytes.len() as u64);
    out.extend_from_slice(bytes);
}

fn put_u64(out: &mut Vec<u8>, x: u64) {
    out.extend_from_slice(&x.to_le_bytes());
}

fn put_rng(out: &mut Vec<u8>, s: &RngState) {
    for w in s.words {
        put_u64(out, w);
    }
    out.push(u8::from(s.spare_normal.is_some()));
    put_u64(out, s.spare_normal.unwrap_or(0.0).to_bits());
}

/// Saves an unfinished run: `train_state.bin` first, then the files of [`save`] so that
/// the current weights can already be used for generation.
///
/// # Errors
/// As [`save`].
pub fn save_training<T: Float>(
    dir: impl AsRef<Path>,
    gpt: &Gpt<T>,
    tokenizer: &AnyTokenizer,
    config: &TrainConfig,
    data: DataFingerprint,
    state: &TrainState<T>,
) -> Result<()> {
    check_vocab(gpt, tokenizer)?;
    let mut out = Vec::new();
    out.extend_from_slice(STATE_MAGIC);
    out.extend_from_slice(&STATE_VERSION.to_le_bytes());
    out.push(u8::from(T::DTYPE == DType::F64));
    put_blob(&mut out, gpt.config().to_json()?.as_bytes());
    put_blob(&mut out, tokenizer.to_json().as_bytes());
    put_blob(&mut out, &weights_to_bytes(gpt));
    for n in [config.steps, config.batch_size, config.warmup_steps, config.eval_interval, config.eval_batches] {
        put_u64(&mut out, n as u64);
    }
    put_u64(&mut out, config.save_interval.unwrap_or(0) as u64);
    put_u64(&mut out, config.grad_accum as u64);
    put_u64(&mut out, config.seed);
    // 0 stands for "no clipping"; `validate` rejects it as a real threshold
    for x in [config.learning_rate, config.min_learning_rate, config.weight_decay, config.grad_clip.unwrap_or(0.0)] {
        put_u64(&mut out, x.to_bits());
    }
    let (kind, momentum) = match config.optimizer {
        OptimizerKind::AdamW => (0, 0.0),
        OptimizerKind::Muon { momentum } => (1, momentum),
    };
    out.push(kind);
    put_u64(&mut out, f64::to_bits(momentum));
    put_u64(&mut out, data.len);
    put_u64(&mut out, data.hash);
    put_u64(&mut out, state.step as u64);
    put_rng(&mut out, &state.rng);
    out.extend_from_slice(&(state.dropout.len() as u32).to_le_bytes());
    for s in &state.dropout {
        put_rng(&mut out, s);
    }
    out.extend_from_slice(&(state.optimizer.steps() as u32).to_le_bytes());
    let put_moments = |out: &mut Vec<u8>, moments: &Option<(Tensor<T>, Tensor<T>)>| {
        out.push(u8::from(moments.is_some()));
        if let Some((m, v)) = moments {
            put_elements(out, m);
            put_elements(out, v);
        }
    };
    match &state.optimizer {
        OptimizerState::AdamW(s) => s.moments.iter().for_each(|m| put_moments(&mut out, m)),
        OptimizerState::Muon(s) => {
            for (buffer, moments) in s.momentum.iter().zip(&s.moments) {
                match buffer {
                    Some(b) => {
                        out.push(2);
                        put_elements(&mut out, b);
                    }
                    None => put_moments(&mut out, moments),
                }
            }
        }
    }
    let sum = fnv1a(FNV_OFFSET, &out);
    put_u64(&mut out, sum);
    let dir = dir.as_ref();
    fs::create_dir_all(dir)?;
    write_atomic(&dir.join(STATE_FILE), &out)?;
    write_model(dir, gpt, tokenizer)
}

/// Restores a run saved by [`save_training`]. Only `train_state.bin` is read.
///
/// # Errors
/// [`Error::Io`] if the file cannot be read, [`Error::Format`] if it is corrupt or of a
/// different element type, [`Error::Config`] for invalid stored hyper-parameters.
pub fn load_training<T: Float>(dir: impl AsRef<Path>) -> Result<TrainingRun<T>> {
    let bytes = fs::read(dir.as_ref().join(STATE_FILE))?;
    let Some((body, sum)) = bytes.split_last_chunk::<8>() else {
        return Err(Error::Format("file is truncated".into()));
    };
    let mut r = Reader { bytes: body };
    if r.take(4)? != STATE_MAGIC {
        return Err(Error::Format("not a train_state.bin file (bad magic)".into()));
    }
    let version = r.u32()?;
    if !(1..=STATE_VERSION).contains(&version) {
        return Err(Error::Format(format!("unsupported train_state.bin version {version}")));
    }
    if fnv1a(FNV_OFFSET, body) != u64::from_le_bytes(*sum) {
        return Err(Error::Format("train_state.bin is corrupt (checksum mismatch)".into()));
    }
    let f64_file = r.flag()?;
    if f64_file != (T::DTYPE == DType::F64) {
        return Err(Error::Format("train_state.bin has a different element type".into()));
    }
    let gpt = Gpt::new(GptConfig::from_json(r.text()?)?)?;
    let tokenizer = AnyTokenizer::from_json(r.text()?)?;
    check_vocab(&gpt, &tokenizer)?;
    load_weights_from_bytes(&gpt, r.blob()?)?;
    let mut size = || r.u64().map(|n| n as usize);
    let (steps, batch_size, warmup_steps, eval_interval, eval_batches) = (size()?, size()?, size()?, size()?, size()?);
    let save_interval = Some(size()?).filter(|&n| n > 0);
    let grad_accum = if version >= 2 { size()? } else { 1 };
    let mut config = TrainConfig {
        steps,
        batch_size,
        grad_accum,
        warmup_steps,
        eval_interval,
        eval_batches,
        save_interval,
        seed: r.u64()?,
        learning_rate: r.f64()?,
        min_learning_rate: r.f64()?,
        weight_decay: r.f64()?,
        grad_clip: Some(r.f64()?).filter(|&c| c != 0.0),
        optimizer: OptimizerKind::AdamW,
    };
    if version >= 3 {
        let (kind, momentum) = (r.u8()?, r.f64()?);
        config.optimizer = match kind {
            0 => OptimizerKind::AdamW,
            1 => OptimizerKind::Muon { momentum },
            k => return Err(Error::Format(format!("unknown optimiser {k} in train_state.bin"))),
        };
    }
    config.validate()?;
    let data = DataFingerprint { len: r.u64()?, hash: r.u64()? };
    let step = r.u64()? as usize;
    let rng = r.rng()?;
    let dropout = (0..r.u32()?).map(|_| r.rng()).collect::<Result<Vec<_>>>()?;
    let opt_steps = r.u32()? as i32;
    let muon = matches!(config.optimizer, OptimizerKind::Muon { .. });
    let (mut momentum, mut moments) = (Vec::new(), Vec::new());
    for p in gpt.parameters() {
        let dims = p.shape().dims();
        let n = dims.iter().product();
        let (buffer, pair) = match r.u8()? {
            0 => (None, None),
            1 => {
                let m = Tensor::new(dims.clone(), r.elements(n, f64_file)?)?;
                let v = Tensor::new(dims, r.elements(n, f64_file)?)?;
                (None, Some((m, v)))
            }
            2 if muon => (Some(Tensor::new(dims, r.elements(n, f64_file)?)?), None),
            k => return Err(Error::Format(format!("bad optimiser state kind {k} in train_state.bin"))),
        };
        momentum.push(buffer);
        moments.push(pair);
    }
    if !r.bytes.is_empty() {
        return Err(Error::Format(format!("{} unexpected trailing bytes", r.bytes.len())));
    }
    let optimizer = if muon {
        OptimizerState::Muon(MuonState { steps: opt_steps, momentum, moments })
    } else {
        OptimizerState::AdamW(AdamWState { steps: opt_steps, moments })
    };
    Ok(TrainingRun { gpt, tokenizer, config, data, state: TrainState { step, rng, optimizer, dropout } })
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
