//! `f32` GEMM on the GPU ([`Ops::gemm`]) against rust-math's CPU gemm with 1 and 2 threads,
//! interleaved per shape (GPU, CPU 1, CPU 2; best of the rounds). Also reports how many
//! elements of the GPU's result have the CPU's exact bits.
//!
//! `cargo run -p rust-vulkan --release --example vk_gemm_bench [-- [--gpu-only] M K N ...]` (triples;
//! default: squares and the products of a D = 512 model with 2048 tokens, plus ragged shapes).
//! The CPU and an integrated GPU share one power budget: `--gpu-only` measures the GPU alone.

use rust_math::{parallel, Matrix};
use rust_vulkan::{Device, Gemm, Ops};
use std::time::Instant;

fn main() -> rust_vulkan::Result<()> {
    let mut gpu_only = false;
    let args: Vec<usize> = std::env::args()
        .skip(1)
        .filter(|a| if a == "--gpu-only" { gpu_only = true; false } else { true })
        .map(|a| a.parse().expect("dimensions are integers"))
        .collect();
    let shapes: Vec<(usize, usize, usize)> = if args.is_empty() {
        vec![(256, 256, 256), (512, 512, 512), (1024, 1024, 1024), (2048, 2048, 2048), (2048, 512, 1536), (2048, 512, 2048), (2048, 2048, 512), (1000, 700, 300), (2048, 512, 65)]
    } else {
        assert!(args.len().is_multiple_of(3), "give M K N triples");
        args.chunks(3).map(|c| (c[0], c[1], c[2])).collect()
    };
    let dev = Device::best()?;
    let ops = Ops::new(&dev)?;
    ops.compile_all()?; // not inside the first measurement
    println!("{dev:?}");
    println!("{:>16} | {:>9} {:>9} {:>9} | {:>7} | GPU = CPU bits", "M×K×N", "GPU", "CPU 1", "CPU 2", "GPU/CPU2");
    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    let mut rnd = move || {
        seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        ((seed >> 40) as f32 / (1u64 << 24) as f32) - 0.5
    };
    for (m, k, n) in shapes {
        let flops = 2.0 * (m * k * n) as f64;
        let a: Vec<f32> = (0..m * k).map(|_| rnd()).collect();
        let b: Vec<f32> = (0..k * n).map(|_| rnd()).collect();
        let (ga, gb, gc) = (dev.upload(&a)?, dev.upload(&b)?, dev.alloc::<f32>(m * n)?);
        let (ma, mb) = (Matrix::new(m, k, a).unwrap(), Matrix::new(k, n, b).unwrap());
        let reps = ((2e9 / flops) as usize).clamp(1, 200);
        let (mut gpu, mut cpu1, mut cpu2) = (f64::MAX, f64::MAX, f64::MAX);
        let mut cpu_out = Vec::new();
        for _ in 0..3 {
            let mut cmd = dev.commands()?;
            for _ in 0..reps {
                ops.gemm(&mut cmd, &Gemm::new(m, n, k), &ga, &gb, &gc)?;
            }
            gpu = gpu.min(cmd.submit()?.as_secs_f64() / reps as f64);
            for (threads, best) in [(1, &mut cpu1), (2, &mut cpu2)] {
                if gpu_only && cpu_out.len() == m * n {
                    break;
                }
                parallel::set_num_threads(threads);
                let t = Instant::now();
                for _ in 0..reps {
                    cpu_out = ma.matmul(&mb).unwrap().as_slice().to_vec();
                }
                *best = best.min(t.elapsed().as_secs_f64() / reps as f64);
            }
        }
        parallel::set_num_threads(parallel::DEFAULT_THREADS);
        let out = gc.download()?;
        let same = out.iter().zip(&cpu_out).filter(|(x, y)| x.to_bits() == y.to_bits()).count();
        let g = |t: f64| if t == f64::MAX || gpu_only && t != gpu { "-".to_string() } else { format!("{:.1}", flops / t / 1e9) };
        let ratio = if gpu_only { "-".to_string() } else { format!("{:.2}×", cpu2 / gpu) };
        println!("{:>16} | {:>9} {:>9} {:>9} | {:>7} | {:.2}%", format!("{m}×{k}×{n}"), g(gpu), g(cpu1), g(cpu2), ratio, 100.0 * same as f64 / out.len() as f64);
    }
    println!("(GFLOP/s; GPU time from timestamps, CPU = rust_math::Matrix::matmul)");
    Ok(())
}
