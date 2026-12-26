//! `rustllm-vk` (stage D2): argument parsing, and `generate`/`chat` on the GPU backend against
//! the same commands on the CPU, on rust-llm's tiny random Q8 model and test tokenizer
//! (shared with rust-llm's tests through `#[path]`). Skips the device tests without Vulkan or
//! shaderc unless `RUST_VULKAN_REQUIRED=1`.
//!
//! The GPU runs a prompt token by token, as the CPU runs generated tokens: Q8 products on
//! quantised activations. The CPU's batched prompt (`Qwen3::forward` on several tokens) uses
//! f32 GEMMs on dequantised weights instead, which moves the logits by ≈ 2e-2 of the largest
//! (measured on this model), so the commands are compared with a CPU backend that also feeds
//! one token at a time ([`OneByOne`]).

#[path = "../../rust-llm/tests/common/mod.rs"]
mod common;

use std::path::Path;

use common::{random_qwen3, TempDir};
use rust_llm::cli::{chat_with, run_with, ChatArgs, Command, EngineChoice};
use rust_llm::convert::Target;
use rust_llm::qwen3::{Qwen3, Qwen3Config};
use rust_llm::rglm::Rglm;
use rust_llm::session::{load_qwen3, Backend, CpuEngine, Engine, Model};
use rust_vulkan::llm::{self, Gpu, Invocation};
use rust_vulkan::Error;

fn gpu() -> Option<Gpu> {
    let required = std::env::var("RUST_VULKAN_REQUIRED").as_deref() == Ok("1");
    match Gpu::new(None) {
        Ok(g) => Some(g),
        Err(Error::Unavailable(msg)) if !required => {
            eprintln!("skipped: {msg}");
            None
        }
        Err(e) => panic!("{e}"),
    }
}

/// The CPU engine, fed one token at a time.
struct OneByOne;

struct Sequential<'a>(CpuEngine<'a>);

impl Engine for Sequential<'_> {
    fn forward(&mut self, tokens: &[u32]) -> rust_llm::Result<Vec<f32>> {
        let mut logits = Vec::new();
        for &t in tokens {
            logits = self.0.forward(&[t])?;
        }
        Ok(logits)
    }

    fn truncate(&mut self, len: usize) -> usize {
        self.0.truncate(len)
    }
}

/// A CPU model whose engines are [`Sequential`].
struct OneByOneModel(Qwen3);

impl Model for OneByOneModel {
    fn config(&self) -> &Qwen3Config {
        self.0.config()
    }

    fn engine(&self, _context: usize) -> rust_llm::Result<Box<dyn Engine + '_>> {
        Ok(Box::new(Sequential(CpuEngine::new(&self.0))))
    }
}

impl Backend for OneByOne {
    fn load<'a>(&'a self, file: &Rglm, adapter: Option<&Path>, vocab: Option<&Path>) -> rust_llm::Result<Box<dyn Model + 'a>> {
        Ok(Box::new(OneByOneModel(load_qwen3(file, adapter, vocab)?)))
    }

    fn describe(&self) -> String {
        "CPU, one token at a time".into()
    }
}

fn args(s: &str) -> Vec<String> {
    s.split_whitespace().map(String::from).collect()
}

fn config_error(s: &str) -> String {
    match llm::parse(&args(s)) {
        Err(Error::Llm(rust_llm::Error::Config(m))) => m,
        other => panic!("{s}: expected a config error, got {other:?}"),
    }
}

#[test]
fn parses_the_command_line() {
    let inv = llm::parse(&args("generate --model m.rglm --prompt hi --device 1 --tokens 5")).unwrap();
    assert_eq!(inv.device, Some(1));
    assert!(!inv.list_devices);
    assert_eq!(inv.command, rust_llm::cli::parse(&args("generate --model m.rglm --prompt hi --tokens 5")).unwrap());
    let inv = llm::parse(&args("chat --model m --vocab v.json")).unwrap();
    assert!(matches!(inv, Invocation { command: Command::Chat(_), device: None, engine: EngineChoice::Default, list_devices: false, integer_dot: None }));
    let inv = llm::parse(&args("bench --model m --prompts 8 --device 0")).unwrap();
    assert!(matches!(inv, Invocation { command: Command::Bench(_), device: Some(0), list_devices: false, .. }));
    let inv = llm::parse(&args("eval --model m --file q.jsonl --engine graph")).unwrap();
    assert!(matches!(inv, Invocation { command: Command::Eval(_), engine: EngineChoice::Graph, .. }));
    assert!(config_error("chat --model m --engine x").contains("default or graph"));
    assert!(config_error("chat --model m --engine graph --engine graph").contains("twice"));
    assert!(llm::USAGE.contains("--engine graph"));
    assert!(llm::parse(&args("devices")).unwrap().list_devices);
    assert_eq!(llm::parse(&args("help")).unwrap().command, Command::Help);
    assert_eq!(llm::parse(&[]).unwrap().command, Command::Help);
    assert!(config_error("devices --device 0").contains("no options"));
    assert!(config_error("chat --model m --device").contains("needs a value"));
    assert!(config_error("chat --model m --device x").contains("device number"));
    assert!(config_error("chat --model m --device 0 --device 1").contains("twice"));
    assert!(config_error("help --device 0").contains("need a command"));
    let inv = llm::parse(&args("bench --model m --int-dot off --engine graph")).unwrap();
    assert!(matches!(inv, Invocation { command: Command::Bench(_), integer_dot: Some(false), engine: EngineChoice::Graph, .. }));
    assert_eq!(llm::parse(&args("chat --model m --int-dot on")).unwrap().integer_dot, Some(true));
    assert_eq!(llm::parse(&args("chat --model m")).unwrap().integer_dot, None);
    assert!(config_error("chat --model m --int-dot maybe").contains("on or off"));
    assert!(config_error("chat --model m --int-dot").contains("on or off"));
    assert!(config_error("chat --model m --int-dot on --int-dot off").contains("twice"));
    assert!(config_error("help --int-dot on").contains("need a command"));
    assert!(config_error("perplexity --model m --file f").contains("only generates, chats, evaluates and benchmarks"));
    assert!(config_error("generate --model m --prompt p --adapter a").contains("adapter"));
    assert!(config_error("chat --model m --adapter a").contains("adapter"));
    assert!(config_error("chat --model m --fast").contains("unknown flag"));
    let mut out = Vec::new();
    llm::run(llm::parse(&args("help")).unwrap(), &mut out).unwrap();
    assert!(String::from_utf8(out).unwrap().starts_with("rustllm-vk"));
}

#[test]
fn generate_and_chat_match_the_cpu() {
    let Some(gpu) = gpu() else { return };
    let dir = TempDir::new("vk-llm");
    for tied in [true, false] {
        let m = random_qwen3(&dir, if tied { "tied.rglm" } else { "untied.rglm" }, Target::Q8, tied);
        // the logits agree to rounding (≈ 2e-7 here), so greedy and seeded sampling pick the
        // same tokens (no near ties in these runs)
        for extra in ["", "--temperature 1 --seed 3"] {
            let cmd = format!("generate --model {} --prompt hello --tokens 12 {extra}", m.display());
            let (mut on_gpu, mut on_cpu) = (Vec::new(), Vec::new());
            run_with(rust_llm::cli::parse(&args(&cmd)).unwrap(), &mut on_gpu, &gpu).unwrap();
            run_with(rust_llm::cli::parse(&args(&cmd)).unwrap(), &mut on_cpu, &OneByOne).unwrap();
            assert_eq!(String::from_utf8(on_gpu).unwrap(), String::from_utf8(on_cpu).unwrap(), "tied {tied} {extra}");
        }
        // a chat of two turns (the second reuses the cache) and /clear, sampled with a seed
        let a = ChatArgs { tokens: 6, context: 120, ..ChatArgs::new(&m) };
        let input = b"hello\nhi there\n/clear\nhello\n";
        let (mut on_gpu, mut on_cpu) = (Vec::new(), Vec::new());
        chat_with(&a, &mut &input[..], &mut on_gpu, &gpu).unwrap();
        chat_with(&a, &mut &input[..], &mut on_cpu, &OneByOne).unwrap();
        assert_eq!(String::from_utf8(on_gpu).unwrap(), String::from_utf8(on_cpu).unwrap(), "tied {tied}");
    }
}

/// `bench` runs on the device (rows for every setting), and refuses a bf16 cache there.
#[test]
fn bench_runs_on_the_gpu() {
    let Some(gpu) = gpu() else { return };
    let dir = TempDir::new("vk-bench");
    let m = random_qwen3(&dir, "m.rglm", Target::Q8, false);
    let cmd = format!("bench --model {} --prompts 3 --contexts 0,4 --tokens 2 --repeat 1 --threads 1", m.display());
    let mut out = Vec::new();
    run_with(rust_llm::cli::parse(&args(&cmd)).unwrap(), &mut out, &gpu).unwrap();
    let text = String::from_utf8(out).unwrap();
    assert_eq!(text.lines().filter(|l| l.starts_with("prefill\t1\t1\t") || l.starts_with("decode\t1\t1\t")).count(), 3, "{text}");
    let r = run_with(rust_llm::cli::parse(&args(&format!("{cmd} --kv-cache bf16"))).unwrap(), &mut Vec::new(), &gpu);
    assert!(matches!(&r, Err(rust_llm::Error::Config(e)) if e.contains("f32 KV cache")), "{r:?}");
}

#[test]
fn the_gpu_engine_follows_the_cpu_engine() {
    let Some(gpu) = gpu() else { return };
    let dir = TempDir::new("vk-engine");
    let m = random_qwen3(&dir, "m.rglm", Target::Q8, false);
    let file = Rglm::open(&m).unwrap();
    let (on_gpu, on_cpu) = (gpu.load(&file, None, None).unwrap(), OneByOne.load(&file, None, None).unwrap());
    assert_eq!(on_gpu.config(), on_cpu.config());
    let mut engine = on_gpu.engine(16).unwrap();
    let mut cpu = on_cpu.engine(16).unwrap();
    let close = |g: &[f32], c: &[f32]| {
        let scale = c.iter().fold(0f32, |m, v| m.max(v.abs()));
        let err = g.iter().zip(c).fold(0f32, |m, (a, b)| m.max((a - b).abs()));
        assert!(err <= 1e-5 * scale, "{err} vs {scale}");
    };
    // several tokens at once give the logits of the last
    close(&engine.forward(&[1, 2, 3, 4, 5]).unwrap(), &cpu.forward(&[1, 2, 3, 4, 5]).unwrap());
    assert_eq!((engine.truncate(9), cpu.truncate(9)), (5, 5));
    assert_eq!((engine.truncate(2), cpu.truncate(2)), (2, 2));
    close(&engine.forward(&[7]).unwrap(), &cpu.forward(&[7]).unwrap());
    // errors: nothing to run, more than fits (the cache is unchanged), a token outside the table
    let config = |r: rust_llm::Result<Vec<f32>>| matches!(r, Err(rust_llm::Error::Config(_)));
    assert!(config(engine.forward(&[])));
    assert!(config(engine.forward(&[1; 14])));
    assert_eq!(engine.truncate(100), 3);
    assert!(config(engine.forward(&[264])));
    assert!(config(on_gpu.engine(257).map(|_| Vec::new())), "longer than max_position_embeddings");
    assert!(matches!(gpu.load(&file, Some(Path::new("a")), None).map(|_| ()), Err(rust_llm::Error::Config(m)) if m.contains("adapter")));
    assert!(matches!(gpu.load(&file, None, Some(&m.with_extension("nope"))).map(|_| ()), Err(rust_llm::Error::Io(_))), "a missing vocabulary file");
    // a model the decoder cannot run is reported by the commands
    let bf16 = random_qwen3(&dir, "bf16.rglm", Target::BF16, false);
    let cmd = format!("generate --model {} --prompt hello --tokens 2", bf16.display());
    let r = run_with(rust_llm::cli::parse(&args(&cmd)).unwrap(), &mut Vec::new(), &gpu);
    assert!(matches!(&r, Err(rust_llm::Error::Config(m)) if m.contains("Q8")), "{r:?}");
}
