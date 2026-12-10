//! Forward + backward speed of the L8 model (Llama, 12 layers, D = 512, 8 heads,
//! T = 512, vocabulary 8192 ≈ 46M parameters) on the GPU.
//!
//! ```sh
//! cargo run -p rust-cuda --release --example model_bench -- [BATCH] [LAYERS] [EMBD] [bf16|fp8]
//! ```

use rust_cuda::{Device, GpuModel, Result};
use rust_gpt::model::{Architecture, Gpt, GptConfig, NormPosition};
use rust_grad::nn::Module;
use std::time::Instant;

fn main() -> Result<()> {
    let fp8 = std::env::args().any(|a| a == "fp8");
    let bf16 = fp8 || std::env::args().any(|a| a == "bf16");
    let args: Vec<usize> = std::env::args().skip(1).filter(|a| a != "bf16" && a != "fp8").map(|a| a.parse().expect("a number")).collect();
    let b = args.first().copied().unwrap_or(16);
    let layers = args.get(1).copied().unwrap_or(12);
    let d = args.get(2).copied().unwrap_or(512);
    let t = 512;
    let config = GptConfig { vocab_size: 8192, block_size: t, n_layer: layers, n_head: d / 64, n_embd: d, dropout: 0.1, norm: NormPosition::Pre, arch: Architecture::Llama, seed: 1, moe: None };
    let gpt = Gpt::<f32>::new(config).expect("model");
    let params: usize = gpt.parameters().iter().map(|p| p.value().len()).sum();
    let dev = Device::new(0)?;
    let mut gpu = GpuModel::new(&dev, &gpt)?;
    gpu.set_bf16(bf16)?;
    gpu.set_fp8(fp8)?;
    let ids: Vec<usize> = (0..b * t).map(|i| (i * 7919) % 8192).collect();
    let targets: Vec<usize> = (0..b * t).map(|i| (i * 104_729 + 1) % 8192).collect();
    gpu.forward_backward(&ids, &targets, b, 1.0, 0)?; // warm-up and allocation
    let (free, total) = dev.memory_info()?;
    let steps = 10;
    let start = Instant::now();
    let mut loss = 0.0;
    for s in 0..steps {
        loss = gpu.forward_backward(&ids, &targets, b, 1.0, s as u64)?;
    }
    gpu.ops().device().synchronize()?;
    let secs = start.elapsed().as_secs_f64() / steps as f64;
    println!("{} layers, D {d}, {:.1}M parameters, batch {b} × {t} = {} tokens, products {}", layers, params as f64 / 1e6, b * t, if gpu.uses_fp8() { "fp8" } else if bf16 { "bf16" } else { "f32" });
    println!("forward + backward {:.1} ms → {:.0} tokens/s (loss {loss:.3}), GPU memory used {:.1} GB", secs * 1e3, (b * t) as f64 / secs, (total - free) as f64 / 1e9);
    Ok(())
}
