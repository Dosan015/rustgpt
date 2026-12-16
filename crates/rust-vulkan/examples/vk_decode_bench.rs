//! Generation speed of [`GpuDecoder`] against rust-llm's CPU `Qwen3::forward`, token by
//! token on a real `--dtype q8` model, interleaved (CPU step, GPU step, …), and how far the
//! GPU's logits are from the CPU's. Both are fed the CPU's greedy tokens (the GPU's with
//! `--gpu-only`), starting from token `--start`.
//!
//! `cargo run -p rust-vulkan --release --example vk_decode_bench -- MODEL.rglm [--tokens N] [--threads T] [--start ID] [--gpu-only]`
//!
//! Memory: the CPU model and the device copy of its weights are both held (≈ 2 × the file;
//! on an integrated GPU both are system RAM), plus a KV cache of `N` positions.

use std::time::Instant;

use rust_llm::qwen3::Qwen3;
use rust_llm::rglm::Rglm;
use rust_math::parallel;
use rust_vulkan::{Device, GpuDecoder, GpuQwen3, Ops};

fn argmax(v: &[f32]) -> u32 {
    v.iter().enumerate().fold((0, f32::NEG_INFINITY), |b, (i, &x)| if x > b.1 { (i, x) } else { b }).0 as u32
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let (mut path, mut tokens, mut threads, mut start, mut gpu_only) = (None, 64usize, 4usize, 9707u32, false);
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        let mut value = |name: &str| args.next().and_then(|v| v.parse::<usize>().ok()).ok_or(format!("{name} needs a number"));
        match a.as_str() {
            "--tokens" => tokens = value("--tokens")?,
            "--threads" => threads = value("--threads")?,
            "--start" => start = value("--start")? as u32,
            "--gpu-only" => gpu_only = true,
            _ if path.is_none() => path = Some(a),
            _ => return Err(format!("unexpected argument {a}").into()),
        }
    }
    let path = path.ok_or("usage: vk_decode_bench MODEL.rglm [--tokens N] [--threads T] [--start ID] [--gpu-only]")?;
    parallel::set_num_threads(threads);

    let t = Instant::now();
    let model = Qwen3::load(&Rglm::open(&path)?)?;
    println!("loaded {path} in {:.1} s", t.elapsed().as_secs_f64());
    let dev = Device::best()?;
    println!("{dev:?}");
    let ops = Ops::new(&dev)?;
    let t = Instant::now();
    let weights = GpuQwen3::load(&ops, &Rglm::open(&path)?, None)?;
    let mut gpu = GpuDecoder::new(&weights, tokens + 1)?;
    println!("uploaded in {:.1} s ({:.2} GB on the device)", t.elapsed().as_secs_f64(), weights.device_bytes() as f64 / 1e9);
    let mut cache = model.new_cache();

    let (mut gpu_s, mut cpu_s) = (Vec::new(), Vec::new());
    let (mut worst, mut same, mut tok) = (0.0f64, 0usize, start);
    for i in 0..tokens {
        let t = Instant::now();
        let got = gpu.forward(tok)?;
        gpu_s.push(t.elapsed().as_secs_f64());
        let next = if gpu_only {
            argmax(&got)
        } else {
            let t = Instant::now();
            let want = model.forward(&[tok], &mut cache)?;
            cpu_s.push(t.elapsed().as_secs_f64());
            let scale = want.iter().filter(|v| v.is_finite()).fold(0.0f64, |m, &v| m.max(f64::from(v).abs()));
            let err = got.iter().zip(&want).filter(|(_, c)| c.is_finite()).map(|(&g, &c)| f64::from(g - c).abs() / scale).fold(0.0, f64::max);
            worst = worst.max(err);
            same += usize::from(argmax(&got) == argmax(&want));
            argmax(&want)
        };
        if i == 0 || (i + 1) % 16 == 0 {
            println!("token {:>4}: GPU {:>7.1} ms{}", i + 1, gpu_s[i] * 1e3, cpu_s.get(i).map_or(String::new(), |c| format!(", CPU {:>7.1} ms", c * 1e3)));
        }
        tok = next;
    }
    // the first token warms up both (clocks, page faults)
    let mean = |v: &[f64]| v[1..].iter().sum::<f64>() / (v.len() - 1).max(1) as f64;
    let report = |name: &str, v: &[f64]| {
        let mut s = v[1..].to_vec();
        s.sort_by(f64::total_cmp);
        let m = mean(v);
        println!("{name}: mean {:.1} ms ({:.2} tokens/s), median {:.1} ms", m * 1e3, 1.0 / m, s.get(s.len() / 2).copied().unwrap_or(m) * 1e3);
    };
    if tokens > 1 {
        report("GPU", &gpu_s);
        if !gpu_only {
            report(&format!("CPU {threads} threads"), &cpu_s);
            println!("largest logit error {worst:.2e} of the largest logit; same greedy token {same}/{tokens}");
        }
    }
    Ok(())
}
