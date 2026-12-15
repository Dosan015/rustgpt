//! Times rustgpt's current f32 GEMM (`rust_cuda::Ops::gemm`, CUDA C compiled by NVRTC,
//! split-K chosen by `Ops::gemm_splits`) exactly like `oxide-matmul bench`: square N × N,
//! one warm-up (+1), then 20 runs of launch → synchronise on the host clock (fewer, at
//! least 3, when 20 would take over 60 s); copies of A + B to the device and of C back,
//! pageable memory; medians in ms.
//!
//! Each N is timed twice, interleaved: `gemm.cu-staged` (`Ops::set_f32_pipeline(false)`,
//! the register-staged kernel of `gemm.cu`) and `gemm.cu-pipe` (the default: the cp.async
//! kernels of `gemm_pipe.cu`, 64 × 64 or 128 × 128 tiles).
//!
//! ```sh
//! cargo run --release [-- N ...]
//! NT=1 cargo run --release [-- N ...]          # C = A · Bᵀ (B stored n × k)
//! PIPE=0 cargo run --release -- dump N FILE   # dump with the staged kernel
//! ```

use rust_cuda::{Device, Gemm, Ops};
use std::time::Instant;

type Res<T> = Result<T, Box<dyn std::error::Error>>;

const REPS: usize = 20;

fn random(len: usize, seed: &mut u64) -> Vec<f32> {
    (0..len)
        .map(|_| {
            *seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
            (*seed >> 40) as f32 / (1u64 << 23) as f32 - 1.0
        })
        .collect()
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(|x, y| x.total_cmp(y));
    let h = v.len() / 2;
    if v.len() % 2 == 1 { v[h] } else { (v[h - 1] + v[h]) / 2.0 }
}

fn reps_for(ms: f64) -> usize {
    if ms * REPS as f64 <= 60_000.0 { REPS } else { ((60_000.0 / ms) as usize).max(3) }
}

/// ‖got − want‖_F / ‖want‖_F against a CPU f64 product.
fn check(dev: &Device, ops: &Ops, n: usize) -> Res<f64> {
    let mut seed = 99;
    let (a, b) = (random(n * n, &mut seed), random(n * n, &mut seed));
    let mut c = dev.alloc::<f32>(n * n)?;
    ops.gemm(&Gemm::new(n, n, n), &dev.upload(&a)?, &dev.upload(&b)?, &mut c)?;
    let got = c.download()?;
    let (mut d2, mut w2) = (0.0f64, 0.0f64);
    for r in 0..n {
        for j in 0..n {
            let w: f64 = (0..n).map(|i| a[r * n + i] as f64 * b[i * n + j] as f64).sum();
            d2 += (got[r * n + j] as f64 - w).powi(2);
            w2 += w * w;
        }
    }
    Ok((d2 / w2).sqrt())
}

fn main() -> Res<()> {
    let raw: Vec<String> = std::env::args().skip(1).collect();
    if raw.first().map(String::as_str) == Some("dump") && raw.len() == 3 {
        // dump N FILE: C = A·B for the bench's N × N inputs, raw little-endian f32
        let n: usize = raw[1].parse()?;
        let dev = Device::new(0)?;
        let ops = Ops::new(&dev)?;
        ops.set_f32_pipeline(std::env::var("PIPE").as_deref() != Ok("0"));
        let mut seed = n as u64;
        let (a, b) = (random(n * n, &mut seed), random(n * n, &mut seed));
        let mut c = dev.alloc::<f32>(n * n)?;
        let g = Gemm::new(n, n, n);
        eprintln!("split_k = {}", ops.gemm_splits(&g));
        ops.gemm(&g, &dev.upload(&a)?, &dev.upload(&b)?, &mut c)?;
        std::fs::write(&raw[2], c.download()?.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>())?;
        return Ok(());
    }
    let args: Vec<usize> = raw.iter().map(|s| s.parse()).collect::<Result<_, _>>()?;
    let sizes = if args.is_empty() { vec![256, 512, 1024, 2048, 4096, 8192] } else { args };
    let dev = Device::new(0)?;
    let ops = Ops::new(&dev)?;
    for on in [false, true] {
        ops.set_f32_pipeline(on);
        eprintln!("check (pipeline {on}): N=512 frobenius relative error vs CPU f64 = {:.3e}", check(&dev, &ops, 512)?);
    }
    println!("impl\tN\treps\tkernel_ms\th2d_ms\td2h_ms\tgflops\tsplit_k");
    for n in sizes {
        let mut seed = n as u64;
        let (a, b) = (random(n * n, &mut seed), random(n * n, &mut seed));
        let mut a_dev = dev.alloc::<f32>(n * n)?;
        let mut b_dev = dev.alloc::<f32>(n * n)?;
        let mut c_dev = dev.alloc::<f32>(n * n)?;
        let mut c_host = vec![0.0f32; n * n];
        let time = |f: &mut dyn FnMut() -> Res<()>| -> Res<f64> {
            f()?;
            let mut t = Vec::with_capacity(REPS);
            for _ in 0..REPS {
                let s = Instant::now();
                f()?;
                dev.synchronize()?;
                t.push(s.elapsed().as_secs_f64() * 1e3);
            }
            Ok(median(t))
        };
        let h2d = time(&mut || {
            a_dev.copy_from_host(&a)?;
            b_dev.copy_from_host(&b)?;
            Ok(())
        })?;
        let d2h = time(&mut || Ok(c_dev.copy_to_host(&mut c_host)?))?;
        // NT=1: B is read as stored transposed (n × k), the backward products' layout
        let g = if std::env::var("NT").as_deref() == Ok("1") { Gemm::new(n, n, n).trans_b() } else { Gemm::new(n, n, n) };
        let mut once = |pipe: bool| -> Res<f64> {
            ops.set_f32_pipeline(pipe);
            let s = Instant::now();
            ops.gemm(&g, &a_dev, &b_dev, &mut c_dev)?;
            dev.synchronize()?;
            Ok(s.elapsed().as_secs_f64() * 1e3)
        };
        let warm = once(false)?.max(once(true)?);
        once(false)?;
        once(true)?;
        let reps = reps_for(warm);
        // interleaved: staged, pipe, staged, pipe, …
        let (mut staged, mut pipe) = (Vec::with_capacity(reps), Vec::with_capacity(reps));
        for _ in 0..reps {
            staged.push(once(false)?);
            pipe.push(once(true)?);
        }
        for (name, on, t) in [("gemm.cu-staged", false, staged), ("gemm.cu-pipe", true, pipe)] {
            let ms = median(t);
            let gflops = 2.0 * (n as f64).powi(3) / (ms * 1e-3) / 1e9;
            ops.set_f32_pipeline(on);
            println!("{name}\t{n}\t{reps}\t{ms:.4}\t{h2d:.4}\t{d2h:.4}\t{gflops:.1}\t{}", ops.gemm_splits(&g));
        }
    }
    Ok(())
}
