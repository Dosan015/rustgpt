//! Forward + backward speed of the L8 model (Llama, 12 layers, D = 512, 8 heads,
//! T = 512, vocabulary 8192 ≈ 46M parameters) on the GPU.
//!
//! ```sh
//! cargo run -p rust-cuda --release --example model_bench -- [BATCH] [LAYERS] [EMBD] [T] [VOCAB] [bf16|fp8] [moe|moe-f32]
//! ```
//!
//! `T` (default 512) and `VOCAB` (default 8192) give other shapes, e.g. sozkz50:
//! `-- 16 8 576 1024 16384 bf16`.
//!
//! `moe`: 8 experts, top-2, each `ffn_hidden / 2` wide (rounded up to 32), on the bf16 path
//! with `bf16`; `moe-f32`: the same 4 columns narrower, which keeps it on the f32-activation
//! path (an expert width that is not a multiple of 8).

use rust_cuda::{Device, GpuModel, Result};
use rust_gpt::model::{Architecture, Gpt, GptConfig, MoeConfig, NormPosition};
use rust_grad::nn::Module;
use std::time::Instant;

fn main() -> Result<()> {
    let fp8 = std::env::args().any(|a| a == "fp8");
    let bf16 = fp8 || std::env::args().any(|a| a == "bf16");
    let moe = std::env::args().find(|a| a.starts_with("moe"));
    let args: Vec<usize> = std::env::args().skip(1).filter(|a| a != "bf16" && a != "fp8" && !a.starts_with("moe")).map(|a| a.parse().expect("a number")).collect();
    let b = args.first().copied().unwrap_or(16);
    let layers = args.get(1).copied().unwrap_or(12);
    let d = args.get(2).copied().unwrap_or(512);
    let t = args.get(3).copied().unwrap_or(512);
    let vocab = args.get(4).copied().unwrap_or(8192);
    let mut config = GptConfig { vocab_size: vocab, block_size: t, n_layer: layers, n_head: d / 64, n_embd: d, dropout: 0.1, norm: NormPosition::Pre, arch: Architecture::Llama, seed: 1, moe: None };
    if let Some(kind) = &moe {
        let hidden = config.ffn_hidden().div_ceil(2).next_multiple_of(32) - if kind == "moe-f32" { 4 } else { 0 };
        config.moe = Some(MoeConfig { experts: 8, top_k: 2, hidden, aux_weight: 0.01, bias_rate: 0.0, shared: 0 });
    }
    let gpt = Gpt::<f32>::new(config).expect("model");
    let params: usize = gpt.parameters().iter().map(|p| p.value().len()).sum();
    let dev = Device::new(0)?;
    let mut gpu = GpuModel::new(&dev, &gpt)?;
    gpu.set_bf16(bf16)?;
    gpu.set_fp8(fp8)?;
    // STAGED=1: f32 products on gemm.cu's register-staged kernel instead of the cp.async ones
    gpu.ops().set_f32_pipeline(std::env::var("STAGED").as_deref() != Ok("1"));
    let ids: Vec<usize> = (0..b * t).map(|i| (i * 7919) % vocab).collect();
    let targets: Vec<usize> = (0..b * t).map(|i| (i * 104_729 + 1) % vocab).collect();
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
    if let Some(m) = gpt.config().moe {
        println!("mixture of experts: top-{} of {}, width {}, bf16 activations: {}", m.top_k, m.experts, m.hidden, gpu.uses_bf16_activations());
    }
    println!("forward + backward {:.1} ms → {:.0} tokens/s (loss {loss:.3}), GPU memory used {:.1} GB", secs * 1e3, (b * t) as f64 / secs, (total - free) as f64 / 1e9);
    Ok(())
}
