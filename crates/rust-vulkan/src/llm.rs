//! The `rustllm-vk` command line (stage D2): `rustllm generate`, `chat`, `eval` and `bench` with
//! the model on a Vulkan GPU ([`crate::GpuDecoder`], or with `--engine graph` the graph executor
//! [`crate::VkGraph`], SPEC §5i E6). Options and model files are those of `rustllm`
//! (`rust_llm::cli`); tokenization, sampling and the chat loop are rust-llm's own, only the
//! model's forward pass runs on the device ([`Gpu`] is a `rust_llm::session::Backend`).

use std::io::Write;
use std::path::Path;

use rust_llm::cli::{Command, EngineChoice};
use rust_llm::qwen3::Qwen3Config;
use rust_llm::rglm::Rglm;
use rust_llm::session::{Backend, Model};
use rust_llm::vocab::OutputVocab;

use crate::decode::to_llm;
use crate::{Device, Error, GpuQwen3, Ops, Result, VkGraph};

/// Help text (the options are `rustllm`'s: `rustllm help`).
pub const USAGE: &str = "\
rustllm-vk — runs open-weight models on a Vulkan GPU (integrated GPUs too)

USAGE:
  rustllm-vk generate --model FILE.rglm --prompt TEXT [options]   options as `rustllm generate`
  rustllm-vk chat --model FILE.rglm [options]                     options as `rustllm chat`
  rustllm-vk eval --model FILE.rglm --file Q.jsonl [options]      options as `rustllm eval`
  rustllm-vk bench --model FILE.rglm [options]                    options as `rustllm bench`
  rustllm-vk devices                                              list the Vulkan devices
  rustllm-vk help

--device N picks the device by its number in `rustllm-vk devices` (default: the best one, a
discrete GPU before an integrated one before a CPU implementation). By default the model must
be a Qwen3 or Llama model whose layer matrices and output head are Q8 (`rustllm convert --dtype
q8`). --engine graph runs the model as a graph of operations instead: Qwen3, Llama, Qwen3.5,
Mistral and Gemma 3, with Q8, Q4, bf16, f32 or mixed matrices; Mistral and Gemma 3 always run
on the graph. LoRA adapters (--adapter) run only with `rustllm`. --vocab works. The weights are read one tensor at a time and copied to the device; the
host keeps only the embedding table (one row is read per token), so memory is about the
file's size on the device plus the embedding table on the host.

The prompt goes through token by token, with the Q8 products `rustllm` uses for generated
tokens; the logits equal that path's up to rounding (≈ 3e-7 of the largest; an activation
that rounds to the neighbouring quant moves a step by up to ≈ 1e-2). `rustllm` runs a
prompt in one batch of f32 products instead, which moves its logits by ≈ 1e-2, so
replies can differ from `rustllm`'s after a near tie: both are the model's.";

/// A parsed `rustllm-vk` command line.
#[derive(Debug, Clone, PartialEq)]
pub struct Invocation {
    /// `Command::Generate`, `Command::Chat`, `Command::Bench` or `Command::Help`.
    pub command: Command,
    /// The device number (`None`: [`Device::best`]).
    pub device: Option<usize>,
    /// `--engine default|graph`.
    pub engine: EngineChoice,
    /// `rustllm-vk devices`: list the devices instead.
    pub list_devices: bool,
}

/// Parses arguments (without the program name): `--device N` and `--engine default|graph`
/// anywhere, the `devices` command, the rest as `rust_llm::cli::parse`.
///
/// # Errors
/// [`Error::Llm`] (`rust_llm::Error::Config`) for anything `rust_llm::cli::parse` rejects, a
/// bad or repeated `--device` or `--engine`, a command other than `generate`, `chat`, `eval`,
/// `bench`, `devices` and `help`, or an `--adapter`.
pub fn parse(args: &[String]) -> Result<Invocation> {
    let config = |msg: String| Error::Llm(rust_llm::Error::Config(msg));
    if args.first().map(String::as_str) == Some("devices") {
        if args.len() > 1 {
            return Err(config("devices takes no options".into()));
        }
        return Ok(Invocation { command: Command::Help, device: None, engine: EngineChoice::Default, list_devices: true });
    }
    let (args, engine) = rust_llm::cli::split_engine(args)?;
    let mut device = None;
    let mut rest = Vec::with_capacity(args.len());
    let mut it = args.iter();
    while let Some(a) = it.next() {
        if a == "--device" {
            let v = it.next().ok_or_else(|| config("--device needs a value".into()))?;
            let n = v.parse::<usize>().map_err(|_| config(format!("invalid value {v:?} for --device: give a device number from `rustllm-vk devices`")))?;
            if device.replace(n).is_some() {
                return Err(config("--device given twice".into()));
            }
        } else {
            rest.push(a.clone());
        }
    }
    let command = rust_llm::cli::parse(&rest)?;
    let adapter = match &command {
        Command::Generate(a) => a.adapter.is_some(),
        Command::Chat(a) => a.adapter.is_some(),
        Command::Eval(a) => a.adapter.is_some(),
        Command::Bench(_) => false,
        Command::Help if device.is_none() => false,
        Command::Help => return Err(config("--device needs a command".into())),
        _ => return Err(config("rustllm-vk only generates, chats, evaluates and benchmarks; use rustllm for the other commands".into())),
    };
    if adapter {
        return Err(config("LoRA adapters run only on the CPU: use rustllm for --adapter".into()));
    }
    Ok(Invocation { command, device, engine, list_devices: false })
}

/// The Vulkan backend: models load as [`GpuQwen3`] on one device (their engines are
/// [`crate::GpuDecoder`]s), or as [`VkGraph`]s.
pub struct Gpu {
    ops: Ops,
    label: String,
    graph: bool,
}

impl std::fmt::Debug for Gpu {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Gpu").field("device", &self.label).finish_non_exhaustive()
    }
}

impl Gpu {
    /// Opens device `device` (`None`: [`Device::best`]) and compiles the kernels.
    ///
    /// # Errors
    /// [`Error::Unavailable`] without Vulkan, shaderc or a usable device; [`Error::Vulkan`] and
    /// [`Error::Compile`] from the device.
    pub fn new(device: Option<usize>) -> Result<Self> {
        Self::with_engine(device, EngineChoice::Default)
    }

    /// Opens device `device` with models running as [`GpuQwen3`] (`EngineChoice::Default`) or
    /// as graphs ([`VkGraph`], `EngineChoice::Graph`). Mistral and Gemma 3 run as graphs either
    /// way.
    ///
    /// # Errors
    /// As [`Gpu::new`].
    pub fn with_engine(device: Option<usize>, engine: EngineChoice) -> Result<Self> {
        let dev = match device {
            Some(n) => Device::new(n)?,
            None => Device::best()?,
        };
        let graph = engine == EngineChoice::Graph;
        let label = format!("{} (Vulkan{})", dev.info().name, if graph { ", graph engine" } else { "" });
        Ok(Self { ops: Ops::new(&dev)?, label, graph })
    }

    /// The device's kernels.
    pub fn ops(&self) -> &Ops {
        &self.ops
    }
}

impl Backend for Gpu {
    fn load<'a>(&'a self, file: &Rglm, adapter: Option<&Path>, vocab: Option<&Path>) -> rust_llm::Result<Box<dyn Model + 'a>> {
        if adapter.is_some() {
            return Err(rust_llm::Error::Config("LoRA adapters run only on the CPU: use rustllm for --adapter".into()));
        }
        let ids = vocab.map(OutputVocab::load_ids).transpose()?;
        // the families only the graph engine runs go to it without --engine graph
        if self.graph || Qwen3Config::from_rglm(file)?.architecture.graph_only() {
            return Ok(Box::new(VkGraph::load(&self.ops, file, ids.as_deref()).map_err(to_llm)?));
        }
        Ok(Box::new(GpuQwen3::load(&self.ops, file, ids.as_deref()).map_err(to_llm)?))
    }

    fn describe(&self) -> String {
        self.label.clone()
    }
}

/// Runs a parsed command, writing the text to `out` (status lines go to standard error).
///
/// # Errors
/// [`Error::Unavailable`], [`Error::Vulkan`], [`Error::Compile`] when the device cannot be
/// opened; [`Error::Llm`] for everything `rustllm` reports (files, options, a model the
/// device cannot run, device failures during the run).
pub fn run(invocation: Invocation, out: &mut dyn Write) -> Result<()> {
    if invocation.list_devices {
        for d in Device::list()? {
            let status = d.unsupported.as_deref().map_or(String::new(), |why| format!(" — unsupported: {why}"));
            writeln!(out, "{}: {} ({:?}){status}", d.index, d.name, d.kind)?;
        }
        return Ok(());
    }
    match invocation.command {
        command @ (Command::Generate(_) | Command::Chat(_) | Command::Eval(_) | Command::Bench(_)) => {
            let gpu = Gpu::with_engine(invocation.device, invocation.engine)?;
            Ok(rust_llm::cli::run_with(command, out, &gpu)?)
        }
        _ => {
            writeln!(out, "{USAGE}")?;
            Ok(())
        }
    }
}
