//! The L8 training step of `rustgpt-gpu` (forward + backward, gradient norm, clipping at
//! 1.0, AdamW lr 6e-4 wd 0.01, zero_grad), timed step by step, for the PyTorch comparison.
//!
//! ```sh
//! rust-step dump DIR          # weights (raw f32, parameters() order), batch, GPU f32 loss
//! rust-step bench f32|bf16 [STEPS] [WARMUP] [NVTX-free profile: PROFILE=1 runs STEPS only]
//! ```
//!
//! Model: 12 layers, D 512, 8 heads, T 512, vocabulary 8192, SwiGLU 1376, no tying,
//! dropout 0 (both sides), batch 16 × 512.

use rust_cuda::train::GpuAdamW;
use rust_cuda::{Device, GpuModel, Result};
use rust_gpt::model::{Architecture, Gpt, GptConfig, NormPosition};
use rust_grad::nn::Module;
use std::io::Write;
use std::time::Instant;

const B: usize = 16;
const T: usize = 512;
const V: usize = 8192;

fn batch() -> (Vec<usize>, Vec<usize>) {
    // a fixed pseudo-random stream (splitmix64), the same in bench.py's loader (read from file)
    let mut s: u64 = 12345;
    let mut next = || {
        s = s.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = s;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        ((z ^ (z >> 31)) % V as u64) as usize
    };
    let seq: Vec<usize> = (0..B * (T + 1)).map(|_| next()).collect();
    let mut ids = Vec::with_capacity(B * T);
    let mut targets = Vec::with_capacity(B * T);
    for b in 0..B {
        ids.extend_from_slice(&seq[b * (T + 1)..b * (T + 1) + T]);
        targets.extend_from_slice(&seq[b * (T + 1) + 1..(b + 1) * (T + 1)]);
    }
    (ids, targets)
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let config = GptConfig { vocab_size: V, block_size: T, n_layer: 12, n_head: 8, n_embd: 512, dropout: 0.0, norm: NormPosition::Pre, arch: Architecture::Llama, seed: 1, moe: None };
    let dev = Device::new(0)?;
    let (free0, total) = dev.memory_info()?;
    let gpt = Gpt::<f32>::new(config).expect("model");
    let params = gpt.parameters();
    let count: usize = params.iter().map(|p| p.value().len()).sum();
    let mut gpu = GpuModel::new(&dev, &gpt)?;
    let (ids, targets) = batch();
    match args.first().map(String::as_str) {
        Some("dump") => {
            let dir = std::path::PathBuf::from(&args[1]);
            std::fs::create_dir_all(&dir).expect("dir");
            let mut w = std::fs::File::create(dir.join("weights.f32")).expect("file");
            let mut shapes = String::new();
            for p in &params {
                let v = p.value();
                shapes += &format!("{:?}\n", v.shape().dims());
                let bytes: Vec<u8> = v.as_slice().iter().flat_map(|x| x.to_le_bytes()).collect();
                w.write_all(&bytes).expect("write");
            }
            std::fs::write(dir.join("shapes.txt"), shapes).expect("write");
            let tok: Vec<u8> = ids.iter().chain(&targets).flat_map(|&x| (x as u32).to_le_bytes()).collect();
            std::fs::write(dir.join("batch.u32"), tok).expect("write");
            gpu.set_bf16(false)?;
            gpu.set_training(true);
            let loss = gpu.forward_backward(&ids, &targets, B, 1.0, 0)?;
            let norm = gpu.gradient_norm()?;
            std::fs::write(dir.join("loss.txt"), format!("{loss:.9}\n{norm:.9}\n{count}\n")).expect("write");
            println!("parameters {count}, GPU f32 loss {loss:.9}, grad norm {norm:.9}");
        }
        Some("bench") => {
            let bf16 = args.get(1).map(String::as_str) == Some("bf16");
            let steps: usize = args.get(2).map_or(100, |s| s.parse().expect("steps"));
            let warmup: usize = args.get(3).map_or(10, |s| s.parse().expect("warmup"));
            gpu.set_bf16(bf16)?;
            gpu.set_training(true);
            let mut opt = GpuAdamW::new(&gpu)?;
            gpu.zero_grad()?;
            let mut times = Vec::with_capacity(steps);
            let mut peak = 0usize;
            let mut loss = 0.0;
            for s in 0..warmup + steps {
                let start = Instant::now();
                loss = gpu.forward_backward(&ids, &targets, B, 1.0, s as u64)?;
                let total_norm = gpu.gradient_norm()?; // downloads: synchronises
                if total_norm > 1.0 {
                    gpu.scale_gradients((1.0 / (total_norm + 1e-12)) as f32)?;
                }
                opt.step(&mut gpu, 6e-4, 0.01)?;
                gpu.zero_grad()?;
                dev.synchronize()?;
                let el = start.elapsed().as_secs_f64() * 1e3;
                let (free, _) = dev.memory_info()?;
                peak = peak.max(free0 - free);
                if s >= warmup {
                    times.push(el);
                }
            }
            let mut sorted = times.clone();
            sorted.sort_by(f64::total_cmp);
            let median = sorted[sorted.len() / 2];
            println!(
                "RESULT precision={} params={count} median_ms={median:.3} min_ms={:.3} tokens_per_s={:.0} vram_gb={:.3} total_gb={:.1} loss={loss:.4}",
                if bf16 { "bf16" } else { "f32" },
                sorted[0],
                (B * T) as f64 / (median / 1e3),
                peak as f64 / 1e9,
                total as f64 / 1e9
            );
        }
        Some("train") => {
            // rust-step train DATA f32|bf16: the 1000-step quality run (same weights as dump,
            // DATA/steps.u32 windows in order, warm-up 100 + cosine 6e-4 → 6e-5), loss every
            // 100 steps and the validation loss over DATA/val.u32 at the end
            let dir = std::path::PathBuf::from(&args[1]);
            let bf16 = args.get(2).map(String::as_str) == Some("bf16");
            let read = |name: &str| -> Vec<usize> {
                std::fs::read(dir.join(name)).expect("data").chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap()) as usize).collect()
            };
            let (steps_data, val) = (read("steps.u32"), read("val.u32"));
            let split = |w: &[usize]| -> (Vec<usize>, Vec<usize>) {
                let (mut i, mut t) = (Vec::new(), Vec::new());
                for row in w.chunks_exact(T + 1) {
                    i.extend_from_slice(&row[..T]);
                    t.extend_from_slice(&row[1..]);
                }
                (i, t)
            };
            let steps = steps_data.len() / (B * (T + 1));
            gpu.set_bf16(bf16)?;
            let mut opt = GpuAdamW::new(&gpu)?;
            gpu.zero_grad()?;
            gpu.set_training(true);
            let mut window = 0.0;
            for s in 0..steps {
                let lr = if s < 100 { 6e-4 * (s + 1) as f64 / 100.0 } else { 6e-5 + 0.5 * (6e-4 - 6e-5) * (1.0 + (std::f64::consts::PI * (s - 100) as f64 / (steps - 100) as f64).cos()) };
                let (i, t) = split(&steps_data[s * B * (T + 1)..(s + 1) * B * (T + 1)]);
                let loss = gpu.forward_backward(&i, &t, B, 1.0, s as u64)?;
                let n = gpu.gradient_norm()?;
                if n > 1.0 {
                    gpu.scale_gradients((1.0 / (n + 1e-12)) as f32)?;
                }
                opt.step(&mut gpu, lr as f32, 0.01)?;
                gpu.zero_grad()?;
                window += loss;
                if (s + 1) % 100 == 0 {
                    println!("STEP {} loss {loss:.4} mean100 {:.4}", s + 1, window / 100.0);
                    window = 0.0;
                }
            }
            gpu.set_training(false);
            let (mut sum, mut count) = (0.0, 0);
            for w in val.chunks_exact(B * (T + 1)) {
                let (i, t) = split(w);
                sum += gpu.forward_backward(&i, &t, B, 1.0, 0)?;
                gpu.zero_grad()?;
                count += 1;
            }
            println!("VAL {:.4}", sum / count as f64);
        }
        _ => eprintln!("usage: rust-step dump DIR | bench f32|bf16 [STEPS] [WARMUP]"),
    }
    Ok(())
}
