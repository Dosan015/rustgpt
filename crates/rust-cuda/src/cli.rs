//! The `rustgpt-gpu` command line (stage G4): `rustgpt train` on a GPU. Options and
//! checkpoint files are those of `rustgpt` (`rust_gpt::cli`); generation and tokenization
//! stay with `rustgpt`.

use std::io::Write;
use std::path::PathBuf;
use std::time::Instant;

use rust_gpt::checkpoint::{self, DataFingerprint};
use rust_gpt::cli::{build_tokenizer, Command, ResumeArgs, TrainArgs};
use rust_gpt::dataset::{load_corpus, TokenDataset};
use rust_gpt::model::{Architecture, Gpt, GptConfig, NormPosition};
use rust_gpt::tokenizer::{AnyTokenizer, Tokenizer};
use rust_gpt::trainer::{TrainConfig, TrainState};
use rust_grad::nn::Module;

use crate::train::train_resumable;
use crate::{Device, Error, GpuModel, Result};

/// Help text (followed by `rust_gpt::cli::USAGE` for the options).
pub const USAGE: &str = "\
rustgpt-gpu — trains RustGPT models on an NVIDIA GPU

USAGE:
  rustgpt-gpu train --data FILE --arch llama [options]   options and files as `rustgpt train`
  rustgpt-gpu train --resume DIR --data FILE [--key --save-interval --log]
  rustgpt-gpu help

Only the Llama architecture (--arch llama, pre-norm) runs on the GPU. --device N picks the
GPU (default 0). --precision bf16|f32: matrix products on the bf16 tensor cores with fused
attention (default where the GPU has them, compute capability 8.0+), or in f32 (matches the
CPU to rounding). Weights, gradients and optimiser state are f32 either way; a run resumes
bit for bit with the same precision. Generate and tokenize with `rustgpt`: the checkpoint files are the same, and
`rustgpt train --resume` can continue a GPU run (and the other way round).";

/// A parsed `rustgpt-gpu` command line.
#[derive(Debug, Clone, PartialEq)]
pub struct Invocation {
    /// `Command::Train`, `Command::Resume` or `Command::Help`.
    pub command: Command,
    /// GPU ordinal.
    pub device: usize,
    /// `Some(true)`: bf16 products, `Some(false)`: f32, `None`: bf16 where supported.
    pub bf16: Option<bool>,
}

/// Parses arguments (without the program name): `--device N` and `--precision bf16|f32`
/// anywhere, the rest as `rust_gpt::cli::parse`.
///
/// # Errors
/// `Error::Gpt(rust_gpt::Error::Config)` for anything `rust_gpt::cli::parse` rejects, a bad
/// `--device` or `--precision`, a command other than `train` and `help`, or a training architecture other
/// than pre-norm Llama.
pub fn parse(args: &[String]) -> Result<Invocation> {
    let config = |msg: String| Error::Gpt(rust_gpt::Error::Config(msg));
    let mut device = None;
    let mut bf16 = None;
    let mut rest = Vec::with_capacity(args.len());
    let mut it = args.iter();
    while let Some(a) = it.next() {
        if a == "--device" {
            let v = it.next().ok_or_else(|| config("--device needs a value".into()))?;
            let n = v.parse().map_err(|_| config(format!("invalid value {v:?} for --device")))?;
            if device.replace(n).is_some() {
                return Err(config("--device given twice".into()));
            }
        } else if a == "--precision" {
            let on = match it.next().map(String::as_str) {
                Some("bf16") => true,
                Some("f32") => false,
                Some(v) => return Err(config(format!("--precision must be bf16 or f32, got {v:?}"))),
                None => return Err(config("--precision needs a value".into())),
            };
            if bf16.replace(on).is_some() {
                return Err(config("--precision given twice".into()));
            }
        } else {
            rest.push(a.clone());
        }
    }
    let command = rust_gpt::cli::parse(&rest)?;
    match &command {
        Command::Train(a) if a.model.arch != Architecture::Llama || a.model.norm != NormPosition::Pre => {
            return Err(config("the GPU trains the pre-norm Llama architecture only: add --arch llama".into()));
        }
        Command::Train(_) | Command::Resume(_) => {}
        Command::Help if device.is_none() && bf16.is_none() => {}
        Command::Help => return Err(config("--device and --precision need a command".into())),
        _ => return Err(config("rustgpt-gpu only trains; use rustgpt to generate, tokenize or benchmark".into())),
    }
    Ok(Invocation { command, device: device.unwrap_or(0), bf16 })
}

/// Runs a parsed command, writing progress to `out`.
///
/// # Errors
/// Any error of the run: CUDA, data, checkpoint files, I/O.
pub fn run(invocation: Invocation, out: &mut dyn Write) -> Result<()> {
    match invocation.command {
        Command::Train(a) => run_train(a, invocation.device, invocation.bf16, out),
        Command::Resume(a) => run_resume(a, invocation.device, invocation.bf16, out),
        _ => {
            writeln!(out, "{USAGE}\n\nOPTIONS (as rustgpt):\n{}", rust_gpt::cli::USAGE)?;
            Ok(())
        }
    }
}

fn run_train(a: TrainArgs, device: usize, bf16: Option<bool>, out: &mut dyn Write) -> Result<()> {
    if checkpoint::has_training(&a.out) {
        return Err(Error::Gpt(rust_gpt::Error::Config(format!(
            "{0} holds an unfinished run: continue it with --resume {0}, or choose another --out",
            a.out.display()
        ))));
    }
    let device = Device::new(device)?;
    let text = load_corpus(&a.data, &a.key)?;
    let tokenizer = build_tokenizer(&text, a.tokenizer)?;
    let data = TokenDataset::new(tokenizer.encode(&text)?);
    let config = GptConfig { vocab_size: tokenizer.vocab_size(), ..a.model };
    let gpt = Gpt::<f32>::new(config)?;
    writeln!(
        out,
        "corpus: {} chars → {} tokens (vocab {}), model: {} parameters, GPU: {}",
        text.chars().count(),
        data.len(),
        tokenizer.vocab_size(),
        gpt.num_parameters(),
        device.info().name
    )?;
    let job = TrainJob { gpt, tokenizer, data, config: a.train, dir: a.out, log_interval: a.log_interval };
    job.run(&device, bf16, None, out)
}

fn run_resume(a: ResumeArgs, device: usize, bf16: Option<bool>, out: &mut dyn Write) -> Result<()> {
    let device = Device::new(device)?;
    let run = checkpoint::load_training::<f32>(&a.dir)?;
    let data = TokenDataset::new(run.tokenizer.encode(&load_corpus(&a.data, &a.key)?)?);
    if DataFingerprint::new(data.tokens()) != run.data {
        return Err(Error::Gpt(rust_gpt::Error::Data(format!("{} is not the corpus this run was started on", a.data.display()))));
    }
    let mut config = run.config;
    if let Some(n) = a.save_interval {
        config.save_interval = Some(n).filter(|&n| n > 0);
    }
    writeln!(
        out,
        "resuming at step {} of {}, model: {} parameters, GPU: {}",
        run.state.step,
        config.steps,
        run.gpt.num_parameters(),
        device.info().name
    )?;
    let job = TrainJob { gpt: run.gpt, tokenizer: run.tokenizer, data, config, dir: a.dir, log_interval: a.log_interval };
    job.run(&device, bf16, Some(run.state), out)
}

/// A training run, fresh or resumed. `gpt` is the host copy used for checkpoints.
struct TrainJob {
    gpt: Gpt<f32>,
    tokenizer: AnyTokenizer,
    data: TokenDataset,
    config: TrainConfig,
    dir: PathBuf,
    log_interval: usize,
}

impl TrainJob {
    fn run(&self, device: &Device, bf16: Option<bool>, resume: Option<TrainState<f32>>, out: &mut dyn Write) -> Result<()> {
        let mut model = GpuModel::new(device, &self.gpt)?;
        model.set_bf16(bf16.unwrap_or(device.info().compute_capability.0 >= 8))?;
        writeln!(
            out,
            "products: {}, attention: {}",
            if model.bf16() { "bf16 tensor cores" } else { "f32" },
            if model.uses_flash() { "fused" } else { "unfused" }
        )?;
        let (train_set, val_set) = self.data.split(0.9)?;
        let fingerprint = DataFingerprint::new(self.data.tokens());
        let tokens_per_step = (self.config.batch_size * self.config.grad_accum * self.gpt.config().block_size) as f64;
        let start = Instant::now();
        let mut last_log = (start, resume.as_ref().map_or(0, |s| s.step));
        let mut write_err = None;
        let on_save = |model: &GpuModel, state: &TrainState<f32>| {
            model.copy_to(&self.gpt)?;
            checkpoint::save_training(&self.dir, &self.gpt, &self.tokenizer, &self.config, fingerprint, state)?;
            Ok(())
        };
        let on_step = |log: &rust_gpt::trainer::StepLog| {
            if log.step.is_multiple_of(self.log_interval) || log.val_loss.is_some() {
                let now = Instant::now();
                let steps = log.step + 1 - last_log.1;
                let rate = steps as f64 * tokens_per_step / now.duration_since(last_log.0).as_secs_f64();
                last_log = (now, log.step + 1);
                let val = log.val_loss.map_or(String::new(), |v| format!("  val {v:.4}"));
                if let Err(e) = writeln!(
                    out,
                    "step {:>5}  loss {:.4}{val}  lr {:.2e}  |g| {:.3}  {rate:.0} tok/s",
                    log.step, log.train_loss, log.learning_rate, log.grad_norm
                ) {
                    write_err.get_or_insert(e);
                }
            }
        };
        let logs = train_resumable(&mut model, &train_set, Some(&val_set), &self.config, resume, on_step, on_save)?;
        if let Some(e) = write_err {
            return Err(e.into());
        }
        model.copy_to(&self.gpt)?;
        checkpoint::save(&self.dir, &self.gpt, &self.tokenizer)?;
        let last = logs.last().expect("at least one step");
        writeln!(
            out,
            "done in {:.1?}: final loss {:.4}{}; saved to {}",
            start.elapsed(),
            last.train_loss,
            last.val_loss.map_or(String::new(), |v| format!(", val {v:.4}")),
            self.dir.display()
        )?;
        Ok(())
    }
}
