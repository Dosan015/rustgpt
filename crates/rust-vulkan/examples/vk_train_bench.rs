//! Training-step speed of the Vulkan Llama (`GpuModel::forward_backward`) against the CPU
//! model (`Gpt::loss` + `backward`, 2 threads), interleaved: GPU, CPU, GPU, … (the CPU and
//! an integrated GPU share one power budget). No optimiser step on either side.
//!
//! `cargo run -p rust-vulkan --release --example vk_train_bench [-- --gpu-only]`

use std::time::Instant;

use rust_gpt::model::{Architecture, Gpt, GptConfig, NormPosition};
use rust_grad::nn::Module;
use rust_math::parallel;
use rust_vulkan::{Device, GpuModel};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let gpu_only = std::env::args().any(|a| a == "--gpu-only");
    let dev = Device::best()?;
    println!("{}", dev.info().name);
    parallel::set_num_threads(2);
    // (name, layers, d, heads, t, batch, vocab)
    let shapes = [("4L D128 T128 B16 V4096", 4, 128, 4, 128, 16, 4096), ("8L D256 T256 B8 V8192", 8, 256, 4, 256, 8, 8192), ("L8: 12L D512 T512 B2 V8192", 12, 512, 8, 512, 2, 8192)];
    println!("{:>28} | {:>8} | {:>12} {:>12} | {:>12} | {:>6}", "model", "params", "GPU tok/s", "(GPU time)", "CPU tok/s", "GPU/CPU");
    for (name, layers, d, heads, t, b, vocab) in shapes {
        let cfg = GptConfig { vocab_size: vocab, block_size: t, n_layer: layers, n_head: heads, n_embd: d, dropout: 0.0, norm: NormPosition::Pre, arch: Architecture::Llama, seed: 1, moe: None };
        let gpt = Gpt::<f32>::new(cfg)?;
        let params: usize = gpt.parameters().iter().map(|p| p.value().len()).sum();
        let mut gpu = GpuModel::new(&dev, &gpt)?;
        let n = b * t;
        let ids: Vec<usize> = (0..n).map(|i| (i * 7919 + 13) % vocab).collect();
        let targets: Vec<usize> = (0..n).map(|i| (i * 104_729 + 5) % vocab).collect();
        gpu.forward_backward(&ids, &targets, b, 1.0, 0)?; // warm-up (allocations, first submit)
        let (mut gpu_wall, mut gpu_time, mut cpu_wall) = (f64::MAX, f64::MAX, f64::MAX);
        for _ in 0..3 {
            let start = Instant::now();
            gpu.forward_backward(&ids, &targets, b, 1.0, 0)?;
            gpu_wall = gpu_wall.min(start.elapsed().as_secs_f64());
            gpu_time = gpu_time.min(gpu.last_gpu_time().as_secs_f64());
            if !gpu_only {
                let start = Instant::now();
                let loss = gpt.loss(&ids, &targets, b)?;
                loss.backward()?;
                cpu_wall = cpu_wall.min(start.elapsed().as_secs_f64());
                gpt.parameters().iter().for_each(|p| p.zero_grad());
            }
        }
        let tps = |s: f64| n as f64 / s;
        let cpu = if gpu_only { "-".to_string() } else { format!("{:.0}", tps(cpu_wall)) };
        let ratio = if gpu_only { "-".to_string() } else { format!("{:.1}×", cpu_wall / gpu_wall) };
        println!("{name:>28} | {:>7.1}M | {:>12.0} {:>9.0} ms | {cpu:>12} | {ratio:>6}", params as f64 / 1e6, tps(gpu_wall), gpu_time * 1e3);
    }
    Ok(())
}
