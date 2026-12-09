//! GEMM speed on the shapes of a 50M Llama step (L8: 8192 tokens, D = 512, FFN 1376,
//! vocabulary 8192, 8 heads of 64) and a square reference.
//!
//! ```sh
//! cargo run -p rust-cuda --release --example gemm_bench
//! ```

use rust_cuda::{Device, Gemm, Ops, Result};

fn main() -> Result<()> {
    let dev = Device::new(0)?;
    let ops = Ops::new(&dev)?;
    let (n, d, f, v, bh, t, hd) = (8192, 512, 1376, 8192, 128, 512, 64);
    let shapes = [
        ("square 4096", Gemm::new(4096, 4096, 4096)),
        ("x·Wqkvo  NN", Gemm::new(n, d, d)),
        ("x·Wup    NN", Gemm::new(n, f, d)),
        ("h·Wdown  NN", Gemm::new(n, d, f)),
        ("x·Whead  NN", Gemm::new(n, v, d)),
        ("dy·Wᵀ    NT", Gemm::new(n, d, f).trans_b()),
        ("dlogits·Wᵀ NT", Gemm::new(n, d, v).trans_b()),
        ("xᵀ·dy    TN", Gemm::new(d, f, n).trans_a()),
        ("xᵀ·dlogits TN", Gemm::new(d, v, n).trans_a()),
        ("q·kᵀ   batch NT", Gemm::new(t, t, hd).trans_b().batched(bh)),
        ("p·v    batch NN", Gemm::new(t, hd, t).batched(bh)),
        ("pᵀ·dy  batch TN", Gemm::new(t, hd, t).trans_a().batched(bh)),
    ];
    println!("{} ({} SMs); bf16 error: max |bf16 − f32| / max |f32| on uniform ±1 inputs", dev.info().name, dev.info().multiprocessors);
    let mut seed = 1u64;
    let mut random = |n: usize| -> Vec<f32> {
        (0..n)
            .map(|_| {
                seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
                (seed >> 40) as f32 / (1u64 << 23) as f32 - 1.0
            })
            .collect()
    };
    for (name, g) in shapes {
        let (ar, ac) = if g.trans_a { (g.k, g.m) } else { (g.m, g.k) };
        let (br, bc) = if g.trans_b { (g.n, g.k) } else { (g.k, g.n) };
        let a = dev.upload(&random(g.batch * ar * ac))?;
        let b = dev.upload(&random(g.batch * br * bc))?;
        let mut c = dev.alloc::<f32>(g.batch * g.m * g.n)?;
        let time = |g: &Gemm, c: &mut rust_cuda::DeviceBuffer<f32>| -> Result<f64> {
            ops.gemm(g, &a, &b, c)?; // warm-up
            let (start, end) = (dev.event()?, dev.event()?);
            let mut best = f32::MAX;
            for _ in 0..5 {
                start.record()?;
                for _ in 0..5 {
                    ops.gemm(g, &a, &b, c)?;
                }
                end.record()?;
                best = best.min(end.elapsed_ms(&start)? / 5.0);
            }
            Ok(g.flops() / (best as f64 * 1e-3) / 1e12)
        };
        let f32_rate = time(&g, &mut c)?;
        let exact = c.download()?;
        let tc = g.bf16();
        let bf16_rate = time(&tc, &mut c)?;
        let approx = c.download()?;
        let scale = exact.iter().fold(0.0f32, |m, x| m.max(x.abs()));
        let err = exact.iter().zip(&approx).fold(0.0f32, |m, (x, y)| m.max((x - y).abs())) / scale;
        println!("{name:<16} {:>5}×{:<5}×{:<5} ×{:<3} split {:<2} f32 {f32_rate:>6.2}  bf16 {bf16_rate:>6.2} TFLOP/s  err {err:.1e}", g.m, g.n, g.k, g.batch, ops.gemm_splits(&tc));
    }
    Ok(())
}
