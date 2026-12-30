//! The `rustgpt-gpu` command line (stage G4; several GPUs since G6): `rustgpt train`, `rustgpt sft` and `rustgpt eval` on GPUs.
//! Options and checkpoint files are those of `rustgpt` (`rust_gpt::cli`); generation and tokenization
//! stay with `rustgpt`.

use std::io::Write;
use std::path::PathBuf;
use std::time::Instant;

use rust_gpt::checkpoint::{self, DataFingerprint};
use rust_gpt::cli::{fingerprint, prepare_sft, Command, EvalArgs, ResumeArgs, SftArgs, SftRun, TrainArgs};
use rust_gpt::dataset::TokenDataset;
use rust_gpt::model::{Architecture, Gpt, GptConfig, NormPosition};
use rust_gpt::tokenizer::{AnyTokenizer, Tokenizer};
use rust_gpt::trainer::{OptimizerKind, TrainConfig, TrainState};
use rust_grad::nn::Module;

use crate::train::train_data_parallel_until;
use crate::{DataParallel, Device, Error, GpuModel, Result};

/// Help text (followed by `rust_gpt::cli::USAGE` for the options).
pub const USAGE: &str = "\
rustgpt-gpu — trains RustGPT models on NVIDIA GPUs

USAGE:
  rustgpt-gpu train --data FILE --arch llama [options]   options and files as `rustgpt train`
  rustgpt-gpu train --resume DIR --data FILE [--key --save-interval --log --cache]
  rustgpt-gpu sft --model DIR --data FILE.jsonl [options]  fine-tune for chat, as `rustgpt sft`
  rustgpt-gpu sft --resume DIR --data FILE.jsonl [--save-interval --log --replay …]
  rustgpt-gpu eval --model DIR [--text FILE] [--belebele FILE] [--sib200 FILE] [--limit N]
                                                         as `rustgpt eval`, on one GPU
  rustgpt-gpu help

Only the Llama architecture (--arch llama, pre-norm) runs on the GPU. --device N picks the
GPU (default 0); --device 0,1 trains on several, each with a copy of the model: the
--grad-accum micro-batches of a step are shared by them, so --grad-accum must be a multiple
of the number of GPUs (--batch 16 --grad-accum 2 on two GPUs: 16 sequences on each, 32 per
step). --precision bf16|f32|fp8: matrix products on the bf16 tensor cores with fused
attention (default where the GPU has them, compute capability 8.0+), or in f32 (matches the
CPU to rounding), or bf16 with the blocks' forward and input-gradient products on the FP8
tensor cores (compute capability 8.9+; e4m3 with a scale per 64 values). Weights, gradients and optimiser state are f32 either way; a run resumes
bit for bit with the same precision; eval takes --device N and --precision bf16|f32 (not
--weights or --kv-cache). --grad-exchange bf16|f32 (several GPUs): send the
gradients between GPUs as bf16 (half the bytes, each GPU rounds its own too) or f32
(default, exact sums); resume with the same choice to stay bit for bit. Generate and tokenize with `rustgpt`: the checkpoint files are the same, and
`rustgpt train --resume` can continue a GPU run (and the other way round).

To stop a run cleanly, create a file STOP in its --out directory (touch DIR/STOP): after the
current step the training state is saved, STOP is removed and the program exits; continue
with `rustgpt-gpu train --resume DIR --data FILE` (or `sft --resume`).";

/// The file that asks a running `rustgpt-gpu train` or `sft` to save its state and exit.
pub const STOP_FILE: &str = "STOP";

/// A parsed `rustgpt-gpu` command line.
#[derive(Debug, Clone, PartialEq)]
pub struct Invocation {
    /// `Command::Train`, `Command::Resume`, `Command::Sft`, `Command::Eval` or `Command::Help`.
    pub command: Command,
    /// GPU ordinals (one or more, no repeats).
    pub devices: Vec<usize>,
    /// `Some(true)`: bf16 products, `Some(false)`: f32, `None`: bf16 where supported.
    pub bf16: Option<bool>,
    /// FP8 block products (`--precision fp8`, with `bf16` set).
    pub fp8: bool,
    /// Gradients exchanged between GPUs as bf16 (`--grad-exchange bf16`).
    pub bf16_gradients: bool,
}

/// Parses arguments (without the program name): `--device N[,M…]`, `--precision bf16|f32|fp8`
/// and `--grad-exchange bf16|f32` anywhere, the rest as `rust_gpt::cli::parse`.
///
/// # Errors
/// `Error::Gpt(rust_gpt::Error::Config)` for anything `rust_gpt::cli::parse` rejects, a bad
/// `--device` (also a repeated ordinal), `--precision` or `--grad-exchange`, a command other than `train`, `sft`, `eval` and `help`,
/// `eval` with several devices, `--precision fp8`, `--grad-exchange`, `--weights` or `--kv-cache`, a training
/// architecture other than pre-norm Llama, or a `--grad-accum` that is not a multiple of the number of devices.
pub fn parse(args: &[String]) -> Result<Invocation> {
    let config = |msg: String| Error::Gpt(rust_gpt::Error::Config(msg));
    let mut device = None;
    let mut bf16 = None;
    let mut fp8 = false;
    let mut exchange = None;
    let mut rest = Vec::with_capacity(args.len());
    let mut it = args.iter();
    while let Some(a) = it.next() {
        if a == "--device" {
            let v = it.next().ok_or_else(|| config("--device needs a value".into()))?;
            let list = v.split(',').map(|n| n.parse::<usize>()).collect::<std::result::Result<Vec<_>, _>>();
            let list = list.map_err(|_| config(format!("invalid value {v:?} for --device: give GPU numbers such as 0 or 0,1")))?;
            if (1..list.len()).any(|i| list[..i].contains(&list[i])) {
                return Err(config(format!("--device {v} names a GPU twice")));
            }
            if device.replace(list).is_some() {
                return Err(config("--device given twice".into()));
            }
        } else if a == "--precision" {
            let on = match it.next().map(String::as_str) {
                Some("bf16") => true,
                Some("f32") => false,
                Some("fp8") => {
                    fp8 = true;
                    true
                }
                Some(v) => return Err(config(format!("--precision must be bf16, f32 or fp8, got {v:?}"))),
                None => return Err(config("--precision needs a value".into())),
            };
            if bf16.replace(on).is_some() {
                return Err(config("--precision given twice".into()));
            }
        } else if a == "--grad-exchange" {
            let on = match it.next().map(String::as_str) {
                Some("bf16") => true,
                Some("f32") => false,
                Some(v) => return Err(config(format!("--grad-exchange must be bf16 or f32, got {v:?}"))),
                None => return Err(config("--grad-exchange needs a value".into())),
            };
            if exchange.replace(on).is_some() {
                return Err(config("--grad-exchange given twice".into()));
            }
        } else {
            rest.push(a.clone());
        }
    }
    let command = rust_gpt::cli::parse(&rest)?;
    let explicit = device.is_some();
    let devices = device.unwrap_or_else(|| vec![0]);
    match &command {
        Command::Train(a) if a.model.arch != Architecture::Llama || a.model.norm != NormPosition::Pre => {
            return Err(config("the GPU trains the pre-norm Llama architecture only: add --arch llama".into()));
        }
        Command::Train(a) if !a.train.grad_accum.is_multiple_of(devices.len()) => {
            return Err(config(format!(
                "--grad-accum {} cannot be shared by {} GPUs: give a multiple of {}",
                a.train.grad_accum,
                devices.len(),
                devices.len()
            )));
        }
        Command::Sft(SftArgs { train: Some(t), .. }) if !t.grad_accum.is_multiple_of(devices.len()) => {
            return Err(config(format!(
                "--grad-accum {} cannot be shared by {} GPUs: give a multiple of {}",
                t.grad_accum,
                devices.len(),
                devices.len()
            )));
        }
        Command::Train(_) | Command::Resume(_) | Command::Sft(_) => {}
        Command::Eval(a) => {
            if devices.len() > 1 {
                return Err(config("eval runs on one GPU: give --device N".into()));
            }
            if fp8 || exchange.is_some() {
                return Err(config("eval takes --precision bf16|f32 only (no fp8, no --grad-exchange)".into()));
            }
            if a.bf16 || a.kv_cache.is_some() {
                return Err(config("eval on the GPU has no --weights or --kv-cache: use rustgpt eval for those".into()));
            }
        }
        Command::Help if !explicit && bf16.is_none() && exchange.is_none() => {}
        Command::Help => return Err(config("--device, --precision and --grad-exchange need a command".into())),
        _ => return Err(config("rustgpt-gpu trains (train, sft) and evaluates (eval); use rustgpt to generate, chat, tokenize or benchmark".into())),
    }
    Ok(Invocation { command, devices, bf16, fp8, bf16_gradients: exchange.unwrap_or(false) })
}

/// Runs a parsed command, writing progress to `out`.
///
/// # Errors
/// Any error of the run: CUDA, data, checkpoint files, I/O.
pub fn run(invocation: Invocation, out: &mut dyn Write) -> Result<()> {
    match invocation.command.clone() {
        Command::Train(a) => run_train(a, &invocation, out),
        Command::Resume(a) => run_resume(a, &invocation, out),
        Command::Sft(a) => run_sft(a, &invocation, out),
        Command::Eval(a) => run_eval(&a, &invocation, out),
        _ => {
            writeln!(out, "{USAGE}\n\nOPTIONS (as rustgpt):\n{}", rust_gpt::cli::USAGE)?;
            Ok(())
        }
    }
}

/// Opens the devices and names them for the log, e.g. "NVIDIA L40S × 2".
fn open(ordinals: &[usize]) -> Result<(Vec<Device>, String)> {
    let devices = ordinals.iter().map(|&n| Device::new(n)).collect::<Result<Vec<_>>>()?;
    let mut names: Vec<String> = Vec::new();
    for d in &devices {
        if names.last().is_none_or(|n| *n != d.info().name) {
            names.push(d.info().name.clone());
        }
    }
    let label = if names.len() == 1 && devices.len() > 1 { format!("{} × {}", names[0], devices.len()) } else { names.join(", ") };
    Ok((devices, label))
}

fn run_train(a: TrainArgs, inv: &Invocation, out: &mut dyn Write) -> Result<()> {
    if checkpoint::has_training(&a.out) {
        return Err(Error::Gpt(rust_gpt::Error::Config(format!(
            "{0} holds an unfinished run: continue it with --resume {0}, or choose another --out",
            a.out.display()
        ))));
    }
    let (devices, label) = open(&inv.devices)?;
    let (tokenizer, data, chars) = rust_gpt::cli::training_corpus(&a, out)?;
    let config = GptConfig { vocab_size: tokenizer.vocab_size(), ..a.model };
    let gpt = Gpt::<f32>::new(config)?;
    writeln!(
        out,
        "corpus: {} chars → {} tokens (vocab {}), model: {} parameters, GPU: {}",
        chars,
        data.len(),
        tokenizer.vocab_size(),
        gpt.num_parameters(),
        label
    )?;
    let job = TrainJob { gpt, tokenizer, data, config: a.train, dir: a.out, log_interval: a.log_interval };
    job.run(&devices, inv, None, out)
}

fn run_resume(a: ResumeArgs, inv: &Invocation, out: &mut dyn Write) -> Result<()> {
    let (devices, label) = open(&inv.devices)?;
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
    job.run(&devices, inv, Some(run.state), out)
}

fn run_sft(a: SftArgs, inv: &Invocation, out: &mut dyn Write) -> Result<()> {
    let (devices, label) = open(&inv.devices)?;
    let SftRun { gpt, tokenizer, data, config, state } = prepare_sft(&a, out)?;
    writeln!(out, "GPU: {label}")?;
    let job = TrainJob { gpt, tokenizer, data, config, dir: a.out, log_interval: a.log_interval };
    job.run(&devices, inv, state, out)
}

fn run_eval(a: &EvalArgs, inv: &Invocation, out: &mut dyn Write) -> Result<()> {
    let (devices, _) = open(&inv.devices)?;
    let device = &devices[0];
    let (gpt, tokenizer) = checkpoint::load::<f32>(&a.model)?;
    if gpt.config().arch != Architecture::Llama {
        return Err(Error::Gpt(rust_gpt::Error::Config(format!("{} is not a Llama model: evaluate it with rustgpt eval", a.model.display()))));
    }
    let mut model = GpuModel::new(device, &gpt)?;
    drop(gpt);
    model.set_bf16(inv.bf16.unwrap_or(device.info().compute_capability.0 >= 8))?;
    writeln!(
        out,
        "device: {} ({}), precision: {}, GEMM: {}, attention: {}",
        device.info().name,
        device.info().sm(),
        if model.bf16() { "bf16" } else { "f32" },
        model.gemm_kernel(),
        model.attention_kernel()
    )?;
    rust_gpt::cli::run_eval(a, &tokenizer, &mut crate::eval::GpuScorer::new(&mut model), out)?;
    Ok(())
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
    fn run(&self, devices: &[Device], inv: &Invocation, resume: Option<TrainState<f32>>, out: &mut dyn Write) -> Result<()> {
        if !self.config.grad_accum.is_multiple_of(devices.len()) {
            return Err(Error::Gpt(rust_gpt::Error::Config(format!(
                "this run accumulates {} micro-batches per step, which {} GPUs cannot share: use a number of GPUs that divides it",
                self.config.grad_accum,
                devices.len()
            ))));
        }
        let mut model = DataParallel::new(devices, &self.gpt)?;
        model.set_bf16(inv.bf16.unwrap_or_else(|| devices.iter().all(|d| d.info().compute_capability.0 >= 8)))?;
        if inv.fp8 {
            model.set_fp8(true)?;
            if !model.replicas()[0].uses_fp8() {
                return Err(Error::Config(
                    "--precision fp8 needs the bf16 path: head size 64, a dense MLP, vocabulary and MLP width multiples of 8, model and MLP width multiples of 16".into(),
                ));
            }
        }
        model.set_bf16_gradients(inv.bf16_gradients)?;
        let first = &model.replicas()[0];
        let mut kinds: Vec<String> = devices.iter().map(|d| format!("{} ({})", d.info().name, d.info().sm())).collect();
        kinds.dedup();
        writeln!(
            out,
            "device: {}, precision: {}, GEMM: {}, attention: {}",
            kinds.join(", "),
            if first.uses_fp8() { "fp8" } else if first.bf16() { "bf16" } else { "f32" },
            first.gemm_kernel(),
            first.attention_kernel()
        )?;
        writeln!(
            out,
            "products: {}, attention: {}, optimizer: {}{}",
            if first.uses_fp8() {
                "FP8 (e4m3, 1 × 64 scales) blocks, bf16 lm_head, weight gradients and attention"
            } else if first.bf16() {
                "bf16 tensor cores"
            } else {
                "f32"
            },
            if first.uses_flash() { "fused" } else { "unfused" },
            match self.config.optimizer {
                OptimizerKind::AdamW => "AdamW".to_string(),
                OptimizerKind::Muon { momentum } => format!("Muon (momentum {momentum}, f32 Newton–Schulz)"),
            },
            match (devices.len() > 1, model.bf16_gradients()) {
                (false, _) => "",
                (true, true) => ", gradients between GPUs: bf16",
                (true, false) => ", gradients between GPUs: f32",
            }
        )?;
        let (train_set, val_set) = self.data.split(0.9)?;
        // the fine-tuning mask, conversation starts and replay are part of it (rust_gpt::cli)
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
                let moe = log.expert_imbalance.map_or(String::new(), |m| format!("  experts max/mean {m:.2}"));
                if let Err(e) = writeln!(
                    out,
                    "step {:>5}  loss {:.4}{val}  lr {:.2e}  |g| {:.3}{moe}  {rate:.0} tok/s",
                    log.step, log.train_loss, log.learning_rate, log.grad_norm
                ) {
                    write_err.get_or_insert(e);
                }
            }
        };
        // one stat per step: negligible next to a GPU step
        let stop_file = self.dir.join(STOP_FILE);
        let stop = || stop_file.exists();
        let logs = train_data_parallel_until(&mut model, &train_set, Some(&val_set), &self.config, resume, on_step, on_save, stop)?;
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
                "STOP: training state saved after step {} of {} in {:.1?}; continue with: rustgpt-gpu {} --resume {} --data FILE",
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
        model.replicas()[0].copy_to(&self.gpt)?;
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
