//! f32 GEMM A/B in one process: `gemm.cu`'s staged kernel vs the cp.async kernels
//! (`Ops::set_f32_pipeline`), interleaved for 9 rounds of 5 launches each (random ±1
//! inputs), with median TFLOP/s and the median, min and max staged/pipe time ratio.
//! Back-to-back launches on random data run slower than single synchronised launches (the
//! square bench), so compare ratios only within one method.
//!
//! ```sh
//! cargo run -p rust-cuda --release --example gemm_ab
//! ```
use rust_cuda::{Device, Gemm, Ops, Result};
fn main() -> Result<()> {
    let dev = Device::new(0)?;
    let ops = Ops::new(&dev)?;
    let shapes = [
        ("NT 8192x512x8192", Gemm::new(8192, 512, 8192).trans_b()),
        ("NN 8192x512x8192", Gemm::new(8192, 512, 8192)),
        ("NN 8192x2048x8192", Gemm::new(8192, 2048, 8192)),
        ("NT 8192x2048x8192", Gemm::new(8192, 2048, 8192).trans_b()),
        ("NT 4096x4096x4096", Gemm::new(4096, 4096, 4096).trans_b()),
        ("NN 4096x4096x4096", Gemm::new(4096, 4096, 4096)),
    ];
    for (name, g) in shapes {
        let mut seed = 1u64;
        let mut random = |n: usize| -> Vec<f32> { (0..n).map(|_| { seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407); (seed >> 40) as f32 / (1u64 << 23) as f32 - 1.0 }).collect() };
        let a = dev.upload(&random(g.m * g.k))?;
        let b = dev.upload(&random(g.k * g.n))?;
        let mut c = dev.alloc::<f32>(g.m * g.n)?;
        let mut time = |on: bool| -> Result<f32> {
            ops.set_f32_pipeline(on);
            let (s, e) = (dev.event()?, dev.event()?);
            s.record()?; for _ in 0..5 { ops.gemm(&g, &a, &b, &mut c)?; } e.record()?;
            Ok(e.elapsed_ms(&s)? / 5.0)
        };
        time(false)?; time(true)?;
        let (mut st, mut pi, mut ratio) = (vec![], vec![], vec![]);
        for _ in 0..9 {
            let (x, y) = (time(false)?, time(true)?);
            st.push(x); pi.push(y); ratio.push(x / y);
        }
        let med = |v: &mut Vec<f32>| { v.sort_by(|a, b| a.total_cmp(b)); v[v.len() / 2] };
        let tf = |ms: f32| g.flops() / (ms as f64 * 1e-3) / 1e12;
        println!("{name:<22} split {:>2} staged {:6.2} pipe {:6.2} TFLOP/s, median ratio {:.3} (min {:.3} max {:.3})", ops.gemm_splits(&g), tf(med(&mut st)), tf(med(&mut pi)), med(&mut ratio), ratio[0], ratio[8]);
    }
    Ok(())
}
