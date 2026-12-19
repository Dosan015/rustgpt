//! The `rustgpt-vk` command line (stage V4): `rustgpt train` and `rustgpt sft` on a Vulkan
//! GPU (the laptop's integrated GPU too). Options and checkpoint files are those of `rustgpt`
//! (`rust_gpt::cli`); generation and tokenization stay with `rustgpt`.

use std::io::Write;
use std::path::PathBuf;
use std::time::Instant;

use rust_gpt::checkpoint::{self, DataFingerprint};
use rust_gpt::cli::{fingerprint, prepare_sft, Command, ResumeArgs, SftArgs, SftRun, TrainArgs};
use rust_gpt::dataset::{load_corpus, TokenDataset};
use rust_gpt::model::{Architecture, Gpt, GptConfig, NormPosition};
use rust_gpt::tokenizer::{AnyTokenizer, Tokenizer};
use rust_gpt::trainer::{OptimizerKind, TrainConfig, TrainState};
use rust_grad::nn::Module;

use crate::train::train_resumable_until;
use crate::{Device, Error, GpuModel, Result};

/// Help text (followed by `rust_gpt::cli::USAGE` for the options).
pub const USAGE: &str = "\
rustgpt-vk — trains RustGPT models on a Vulkan GPU (integrated GPUs too)

USAGE:
  rustgpt-vk train --data FILE --arch llama [options]   options and files as `rustgpt train`
  rustgpt-vk train --resume DIR --data FILE [--key --save-interval --log --cache]
  rustgpt-vk sft --model DIR --data FILE.jsonl [options]  fine-tune for chat, as `rustgpt sft`
  rustgpt-vk sft --resume DIR --data FILE.jsonl [--save-interval --log]
  rustgpt-vk devices                                     list the Vulkan devices
  rustgpt-vk help

Only the dense Llama architecture (--arch llama, pre-norm, no --experts) with AdamW runs on
Vulkan. --device N picks the device by its number in `rustgpt-vk devices` (default: the
best one, a discrete GPU before an integrated one before a CPU implementation). Products
and all arithmetic are f32: the CPU's results to rounding. Dropout masks are rust-cuda's,
not the CPU's. A run resumes bit for bit on the same device; generate and tokenize with
`rustgpt` (the checkpoint files are the same), talk to a fine-tuned model with `rustgpt chat`, and
`rustgpt train --resume`, `rustgpt sft --resume` or `rustgpt-gpu train --resume` can
continue a Vulkan run (and the other way round).

To stop a run cleanly, create a file STOP in its --out directory (touch DIR/STOP): after the
current step the training state is saved, STOP is removed and the program exits; continue
with `rustgpt-vk train --resume DIR --data FILE` (or `sft --resume`).";

/// The file that asks a running `rustgpt-vk train` or `sft` to save its state and exit.
pub const STOP_FILE: &str = "STOP";

/// A parsed `rustgpt-vk` command line.
#[derive(Debug, Clone, PartialEq)]
pub struct Invocation {
    /// `Command::Train`, `Command::Resume`, `Command::Sft` or `Command::Help`.
    pub command: Command,
    /// The device number (`None`: [`Device::best`]).
    pub device: Option<usize>,
    /// `rustgpt-vk devices`: list the devices instead.
    pub list_devices: bool,
}

/// Parses arguments (without the program name): `--device N` anywhere, the `devices`
/// command, the rest as `rust_gpt::cli::parse`.
///
/// # Errors
/// [`Error::Gpt`] (`rust_gpt::Error::Config`) for anything `rust_gpt::cli::parse` rejects, a
/// bad or repeated `--device`, a command other than `train`, `sft`, `devices` and `help`, or a
/// training run that is not a dense pre-norm Llama with AdamW.
pub fn parse(args: &[String]) -> Result<Invocation> {
    let config = |msg: String| Error::Gpt(rust_gpt::Error::Config(msg));
    if args.first().map(String::as_str) == Some("devices") {
        if args.len() > 1 {
            return Err(config("devices takes no options".into()));
        }
        return Ok(Invocation { command: Command::Help, device: None, list_devices: true });
    }
    let mut device = None;
    let mut rest = Vec::with_capacity(args.len());
    let mut it = args.iter();
    while let Some(a) = it.next() {
        if a == "--device" {
            let v = it.next().ok_or_else(|| config("--device needs a value".into()))?;
            let n = v.parse::<usize>().map_err(|_| config(format!("invalid value {v:?} for --device: give a device number from `rustgpt-vk devices`")))?;
            if device.replace(n).is_some() {
                return Err(config("--device given twice".into()));
            }
        } else {
            rest.push(a.clone());
        }
    }
    let command = rust_gpt::cli::parse(&rest)?;
    match &command {
        Command::Train(a) if a.model.arch != Architecture::Llama || a.model.norm != NormPosition::Pre => {
            return Err(config("Vulkan trains the pre-norm Llama architecture only: add --arch llama".into()));
        }
        Command::Train(a) if a.model.moe.is_some() => return Err(config("Vulkan trains dense models only: drop --experts".into())),
        Command::Train(a) if a.train.optimizer != OptimizerKind::AdamW => {
            return Err(config("Vulkan trains with AdamW only: drop --optimizer muon".into()));
        }
        Command::Sft(SftArgs { train: Some(t), .. }) if t.optimizer != OptimizerKind::AdamW => {
            return Err(config("Vulkan trains with AdamW only: drop --optimizer muon".into()));
        }
        Command::Train(_) | Command::Resume(_) | Command::Sft(_) => {}
        Command::Help if device.is_none() => {}
        Command::Help => return Err(config("--device needs a command".into())),
        _ => return Err(config("rustgpt-vk only trains (train, sft); use rustgpt to generate, chat, tokenize or benchmark".into())),
    }
    Ok(Invocation { command, device, list_devices: false })
}

/// Runs a parsed command, writing progress to `out`.
///
/// # Errors
/// Any error of the run: Vulkan, data, checkpoint files, I/O.
pub fn run(invocation: Invocation, out: &mut dyn Write) -> Result<()> {
    if invocation.list_devices {
        for d in Device::list()? {
            let status = d.unsupported.as_deref().map_or(String::new(), |why| format!(" — unsupported: {why}"));
            writeln!(out, "{}: {} ({:?}){status}", d.index, d.name, d.kind)?;
        }
        return Ok(());
    }
    match invocation.command.clone() {
        Command::Train(a) => run_train(a, &invocation, out),
        Command::Resume(a) => run_resume(a, &invocation, out),
        Command::Sft(a) => run_sft(a, &invocation, out),
        _ => {
            writeln!(out, "{USAGE}\n\nOPTIONS (as rustgpt):\n{}", rust_gpt::cli::USAGE)?;
            Ok(())
        }
    }
}

/// Opens the requested device and names it for the log.
fn open(device: Option<usize>) -> Result<(Device, String)> {
    let dev = match device {
        Some(n) => Device::new(n)?,
        None => Device::best()?,
    };
    let label = format!("{} (Vulkan)", dev.info().name);
    Ok((dev, label))
}

fn run_train(a: TrainArgs, inv: &Invocation, out: &mut dyn Write) -> Result<()> {
    if checkpoint::has_training(&a.out) {
        return Err(Error::Gpt(rust_gpt::Error::Config(format!(
            "{0} holds an unfinished run: continue it with --resume {0}, or choose another --out",
            a.out.display()
        ))));
    }
    let (device, label) = open(inv.device)?;
    let text = load_corpus(&a.data, &a.key)?;
    let prepared = rust_gpt::token_cache::prepare(&text, a.tokenizer, a.cache.as_deref())?;
    writeln!(out, "{}", prepared.summary())?;
    let (tokenizer, data) = (prepared.tokenizer, TokenDataset::new(prepared.tokens));
    let config = GptConfig { vocab_size: tokenizer.vocab_size(), ..a.model };
    let gpt = Gpt::<f32>::new(config)?;
    writeln!(
        out,
        "corpus: {} chars → {} tokens (vocab {}), model: {} parameters, GPU: {}",
        text.chars().count(),
        data.len(),
        tokenizer.vocab_size(),
        gpt.num_parameters(),
        label
    )?;
    let job = TrainJob { gpt, tokenizer, data, config: a.train, dir: a.out, log_interval: a.log_interval };
    job.run(&device, None, out)
}

fn run_resume(a: ResumeArgs, inv: &Invocation, out: &mut dyn Write) -> Result<()> {
    let (device, label) = open(inv.device)?;
    let run = checkpoint::load_training::<f32>(&a.dir)?;
    let data = TokenDataset::new(rust_gpt::cli::resume_tokens(&a, &run.tokenizer, out)?);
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
        label
    )?;
    let job = TrainJob { gpt: run.gpt, tokenizer: run.tokenizer, data, config, dir: a.dir, log_interval: a.log_interval };
    job.run(&device, Some(run.state), out)
}

fn run_sft(a: SftArgs, inv: &Invocation, out: &mut dyn Write) -> Result<()> {
    let (device, label) = open(inv.device)?;
    let SftRun { gpt, tokenizer, data, config, state } = prepare_sft(&a, out)?;
    writeln!(out, "GPU: {label}")?;
    let job = TrainJob { gpt, tokenizer, data, config, dir: a.out, log_interval: a.log_interval };
    job.run(&device, state, out)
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
    fn run(&self, device: &Device, resume: Option<TrainState<f32>>, out: &mut dyn Write) -> Result<()> {
        let mut model = GpuModel::new(device, &self.gpt)?;
        if self.config.optimizer != OptimizerKind::AdamW {
            return Err(Error::Config("this run uses Muon, which the Vulkan trainer does not have: continue it with rustgpt or rustgpt-gpu".into()));
        }
        writeln!(out, "products: f32, optimizer: AdamW")?;
        let (train_set, val_set) = self.data.split(0.9)?;
        let fingerprint = fingerprint(&self.data);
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
        // one stat per step: negligible next to a GPU step
        let stop_file = self.dir.join(STOP_FILE);
        let stop = || stop_file.exists();
        let logs = train_resumable_until(&mut model, &train_set, Some(&val_set), &self.config, resume, on_step, on_save, stop)?;
        if let Some(e) = write_err {
            return Err(e.into());
        }
        let last = logs.last().expect("at least one step");
        // STOP is removed after the state is saved (also when it came during the last step)
        let removed = match std::fs::remove_file(&stop_file) {
            Ok(()) => true,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => false,
            Err(e) => return Err(e.into()),
        };
        if last.step + 1 < self.config.steps {
            writeln!(
                out,
                "STOP: training state saved after step {} of {} in {:.1?}; continue with: rustgpt-vk {} --resume {} --data FILE",
                last.step + 1,
                self.config.steps,
                start.elapsed(),
                // only fine-tuning has a mask
                if self.data.mask().is_some() { "sft" } else { "train" },
                self.dir.display()
            )?;
            return Ok(());
        }
        if removed {
            writeln!(out, "STOP came with the last step: the run is complete")?;
        }
        model.copy_to(&self.gpt)?;
        checkpoint::save(&self.dir, &self.gpt, &self.tokenizer)?;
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
