//! Where one decoded token's GPU time goes: runs `--tokens N` one-token steps after a context of
//! `--context C` tokens with per-dispatch timestamps (`Device::set_profiling`) and prints, per
//! kernel, the dispatches and time per token. Also the token's wall time with and without the
//! timestamps (their cost), and the host's share (submit, embedding row, logits read-back).
//!
//! `cargo run -p rust-vulkan --release --example vk_decode_profile -- MODEL.rglm [--context C]
//! [--tokens N] [--decoder] [--kv-cache bf16]`
//!
//! The graph engine by default; `--decoder` profiles `GpuDecoder` (Qwen3/Llama Q8 only).

use std::collections::HashMap;
use std::time::{Duration, Instant};

use rust_llm::qwen3::KvPrecision;
use rust_llm::rglm::Rglm;
use rust_vulkan::{Device, GpuDecoder, GpuQwen3, Ops, VkGraph, VkGraphEngine};

/// One token step of whichever engine is profiled.
trait Step {
    fn step(&mut self, token: u32) -> rust_vulkan::Result<Vec<f32>>;
}

impl Step for VkGraphEngine<'_> {
    fn step(&mut self, token: u32) -> rust_vulkan::Result<Vec<f32>> {
        self.forward(token)
    }
}

impl Step for GpuDecoder<'_> {
    fn step(&mut self, token: u32) -> rust_vulkan::Result<Vec<f32>> {
        self.forward(token)
    }
}

/// Wall time of `n` steps (tokens from `start`).
fn run(e: &mut dyn Step, start: u32, n: usize, vocab: u32) -> rust_vulkan::Result<Duration> {
    let t = Instant::now();
    for i in 0..n {
        e.step((start + 7 * i as u32) % vocab)?;
    }
    Ok(t.elapsed())
}

fn profile(dev: &Device, e: &mut dyn Step, tokens: usize, vocab: u32) -> rust_vulkan::Result<()> {
    run(e, 11, 4, vocab)?; // warm-up: clocks up, everything compiled
    let plain = run(e, 101, tokens, vocab)?;
    dev.set_profiling(true)?;
    dev.take_profile();
    let profiled = run(e, 301, tokens, vocab)?;
    dev.set_profiling(false)?;
    let times = dev.take_profile();
    let per = |d: Duration| d.as_secs_f64() * 1e3 / tokens as f64;
    let mut by_kernel: HashMap<String, (usize, Duration)> = HashMap::new();
    for (name, d) in &times {
        let e = by_kernel.entry(name.clone()).or_default();
        e.0 += 1;
        e.1 += *d;
    }
    let gpu: Duration = times.iter().map(|t| t.1).sum();
    let mut rows: Vec<_> = by_kernel.into_iter().collect();
    rows.sort_by_key(|r| std::cmp::Reverse(r.1 .1));
    println!("{:<44} {:>12} {:>12} {:>10} {:>7}", "kernel", "dispatches", "ms/token", "µs/disp.", "share");
    for (name, (n, d)) in &rows {
        println!(
            "{name:<44} {:>12.1} {:>12.3} {:>10.1} {:>6.1}%",
            *n as f64 / tokens as f64,
            per(*d),
            d.as_secs_f64() * 1e6 / *n as f64,
            100.0 * d.as_secs_f64() / gpu.as_secs_f64()
        );
    }
    println!(
        "{:<44} {:>12.1} {:>12.3}",
        "all dispatches (GPU, from timestamps)",
        times.len() as f64 / tokens as f64,
        per(gpu)
    );
    // every token runs the same dispatches: their mean times in order, for the first layer and
    // the end (with --sequence)
    if std::env::var("SEQUENCE").is_ok() && times.len().is_multiple_of(tokens) {
        let per_token = times.len() / tokens;
        let mean = |k: usize| (0..tokens).map(|t| times[t * per_token + k].1.as_secs_f64()).sum::<f64>() * 1e6 / tokens as f64;
        for k in (0..per_token.min(30)).chain(per_token.saturating_sub(6)..per_token) {
            println!("  #{k:<4} {:<44} {:>9.1} µs", times[k].0, mean(k));
        }
    }
    println!("wall per token: {:.3} ms without timestamps ({:.2} tokens/s), {:.3} ms with them", per(plain), tokens as f64 / plain.as_secs_f64(), per(profiled));
    println!("host share with timestamps (wall − GPU): {:.3} ms/token", per(profiled) - per(gpu));
    Ok(())
}

fn main() -> rust_vulkan::Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut path = None;
    let (mut context, mut tokens, mut decoder, mut kv) = (0usize, 32usize, false, KvPrecision::F32);
    let mut it = args.iter();
    while let Some(a) = it.next() {
        let mut value = || it.next().cloned().unwrap_or_else(|| panic!("{a} needs a value"));
        match a.as_str() {
            "--context" => context = value().parse().expect("--context N"),
            "--tokens" => tokens = value().parse().expect("--tokens N"),
            "--decoder" => decoder = true,
            "--kv-cache" => kv = if value() == "bf16" { KvPrecision::Bf16 } else { KvPrecision::F32 },
            other => path = Some(other.to_string()),
        }
    }
    let path = path.expect("usage: vk_decode_profile MODEL.rglm [--context C] [--tokens N] [--decoder] [--kv-cache bf16]");
    let dev = Device::best()?;
    let ops = Ops::new(&dev)?;
    let file = Rglm::open(&path).map_err(rust_vulkan::Error::Llm)?;
    let positions = context + 2 * tokens + 8; // warm-up, plain and profiled steps
    let filler: Vec<u32> = (0..context as u32).map(|i| (i * 37 + 11) % 1000).collect();
    println!("# {path} on {}; context {context}, {tokens} tokens, {}", dev.info().name, if decoder { "GpuDecoder" } else { "graph engine" });
    if decoder {
        let model = GpuQwen3::load(&ops, &file, None)?;
        let vocab = model.config().vocab_size as u32;
        let mut e = GpuDecoder::new(&model, positions)?;
        for &t in &filler {
            e.advance(t)?;
        }
        profile(&dev, &mut e, tokens, vocab)
    } else {
        let mut graph = VkGraph::load(&ops, &file, None)?;
        graph.set_kv_precision(kv)?;
        let vocab = graph.config().vocab_size as u32;
        let mut e = VkGraphEngine::new(&graph, positions)?;
        if !filler.is_empty() {
            e.forward_all(&filler)?;
        }
        profile(&dev, &mut e, tokens, vocab)
    }
}
