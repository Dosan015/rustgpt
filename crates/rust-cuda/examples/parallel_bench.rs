//! Training-step speed of the L8 model (Llama, 12 layers, D = 512, T = 512, vocabulary
//! 8192 ≈ 46M parameters, bf16) on several GPUs with `DataParallel`: forward + backward of
//! every micro-batch, the gradient sum across GPUs and AdamW.
//!
//! ```sh
//! cargo run -p rust-cuda --release --example parallel_bench -- [GPUS] [BATCH] [MICRO_PER_GPU] [BF16_GRADS]
//! ```
//!
//! `BF16_GRADS` 1 exchanges the gradients as bf16 (`DataParallel::set_bf16_gradients`).

use rust_cuda::train::GpuAdamW;
use rust_cuda::{DataParallel, Device, MicroBatch, Result};
use rust_gpt::model::{Architecture, Gpt, GptConfig, NormPosition};
use std::time::Instant;

fn main() -> Result<()> {
    let args: Vec<usize> = std::env::args().skip(1).map(|a| a.parse().expect("a number")).collect();
    let gpus = args.first().copied().unwrap_or(Device::count()?);
    let b = args.get(1).copied().unwrap_or(16);
    let per_gpu = args.get(2).copied().unwrap_or(1);
    let t = 512;
    let config = GptConfig { vocab_size: 8192, block_size: t, n_layer: 12, n_head: 8, n_embd: 512, dropout: 0.1, norm: NormPosition::Pre, arch: Architecture::Llama, seed: 1, moe: None };
    let gpt = Gpt::<f32>::new(config).expect("model");
    let devices = (0..gpus).map(Device::new).collect::<Result<Vec<_>>>()?;
    let mut dp = DataParallel::new(&devices, &gpt)?;
    dp.set_bf16(true)?;
    dp.set_bf16_gradients(args.get(3) == Some(&1))?;
    let mut opts = dp.replicas().iter().map(GpuAdamW::new).collect::<Result<Vec<_>>>()?;
    let micro = gpus * per_gpu;
    let data: Vec<(Vec<usize>, Vec<usize>)> = (0..micro)
        .map(|j| ((0..b * t).map(|i| (i * 7919 + j) % 8192).collect(), (0..b * t).map(|i| (i * 104_729 + j + 1) % 8192).collect()))
        .collect();
    let mut step = |s: u64| -> Result<()> {
        let batches: Vec<MicroBatch<'_>> = data.iter().enumerate().map(|(j, (ids, targets))| MicroBatch { ids, targets, batch: b, seed: s * 1000 + j as u64 }).collect();
        dp.forward_backward(&batches, 1.0 / micro as f32)?;
        dp.replicas()[0].gradient_norm()?;
        for (r, o) in dp.replicas_mut().iter_mut().zip(&mut opts) {
            o.step(r, 1e-4, 0.01)?;
            r.zero_grad()?;
        }
        Ok(())
    };
    step(0)?; // warm-up and allocation
    let steps = 10;
    let start = Instant::now();
    for s in 1..=steps {
        step(s)?;
    }
    for d in &devices {
        d.synchronize()?;
    }
    let secs = start.elapsed().as_secs_f64() / steps as f64;
    let tokens = micro * b * t;
    let grads = if dp.bf16_gradients() { "bf16" } else { "f32" };
    println!("{gpus} GPU(s), {per_gpu} micro-batch(es) of {b} × {t} each: {tokens} tokens per step, {grads} gradients");
    println!("step {:.1} ms → {:.0} tokens/s", secs * 1e3, tokens as f64 / secs);
    Ok(())
}
