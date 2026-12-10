//! FP8 against bf16 tensor-core GEMMs (stage A2, SPEC §5e) on the products of a training step,
//! with every operand K-major as `Ops::gemm_fp8` needs it (`A·Bᵀ`): forward `x·Wᵀ`, input
//! gradient `dy·W` and weight gradient `dyᵀ·x` all become `m × n × k` products of K-major
//! copies. Shapes: sozkz50 (16384 tokens, D = 576, FFN 1536, vocabulary 16384), and an 8B
//! Llama layer (8192 tokens, D = 4096, FFN 14336), or L8 (8192 tokens, D = 512, FFN 1376,
//! vocabulary 8192). Also the cost of converting an operand
//! (`fp8_scale` + `fp8_cast`, transposed or not), A in 1 × 64 groups (`fp8_quantize_groups`,
//! the product with `Fp8Scale::Groups`) and the error against f32 products.
//!
//! ```sh
//! cargo run -p rust-cuda --release --example fp8_bench [-- sozkz|l8|8b]
//! ```

use rust_cuda::{Bf16, Device, DeviceBuffer, Epilogue, Fp8Format, Fp8Operand, Fp8Scale, Gemm, Ops, Output, GroupScales, Result, FP8_SCALE_LEN};

/// Best of 5 × 5 runs of `f`, in milliseconds per run.
fn time(dev: &Device, mut f: impl FnMut() -> Result<()>) -> Result<f64> {
    f()?; // warm-up
    let (start, end) = (dev.event()?, dev.event()?);
    let mut best = f32::MAX;
    for _ in 0..5 {
        start.record()?;
        for _ in 0..5 {
            f()?;
        }
        end.record()?;
        best = best.min(end.elapsed_ms(&start)? / 5.0);
    }
    Ok(f64::from(best))
}

fn main() -> Result<()> {
    let dev = Device::new(0)?;
    let ops = Ops::new(&dev)?;
    if !ops.has_fp8() {
        println!("{}: compute capability {:?} has no FP8 tensor cores", dev.info().name, dev.info().compute_capability);
        return Ok(());
    }
    let which = std::env::args().nth(1).unwrap_or_else(|| "sozkz".into());
    let (t, d, f, v) = match which.as_str() {
        "8b" => (8192, 4096, 14336, 128_256),
        "l8" => (8192, 512, 1376, 8192),
        _ => (16384, 576, 1536, 16384),
    };
    // (name, m, n, k) of A·Bᵀ
    let shapes = [
        ("square 4096", 4096, 4096, 4096),
        ("fwd  x·Wupᵀ", t, f, d),
        ("fwd  h·Wdownᵀ", t, d, f),
        ("fwd  x·Wheadᵀ", t, v.min(32768), d),
        ("dx   dy·W (up)", t, d, f),
        ("dW   dyᵀ·x (up)", f, d, t),
        ("dW   dyᵀ·x (down)", d, f, t),
    ];
    println!("{} ({} SMs), {which}: TFLOP/s; err = max |fp8 − f32| / max |f32| (uniform ±1, per-tensor scales)", dev.info().name, dev.info().multiprocessors);
    let mut seed = 1u64;
    let mut random = |n: usize| -> Vec<f32> {
        (0..n)
            .map(|_| {
                seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
                (seed >> 40) as f32 / (1u64 << 23) as f32 - 1.0
            })
            .collect()
    };
    for (name, m, n, k) in shapes {
        let g = Gemm::new(m, n, k).trans_b();
        let flops = g.flops();
        let rate = |ms: f64| flops / (ms * 1e-3) / 1e12;
        let a = dev.upload(&random(m * k))?;
        let b = dev.upload(&random(n * k))?;
        // reference f32 product (A·Bᵀ)
        let mut c = dev.alloc::<f32>(m * n)?;
        ops.gemm(&g, &a, &b, &mut c)?;
        let exact = c.download()?;
        // bf16 cp.async
        let (mut ab, mut bb) = (dev.alloc::<Bf16>(a.len())?, dev.alloc::<Bf16>(b.len())?);
        ops.to_bf16(&a, &mut ab)?;
        ops.to_bf16(&b, &mut bb)?;
        let mut c16 = dev.alloc::<Bf16>(m * n)?;
        let bf16 = time(&dev, || ops.gemm_bf16(&g, &ab, &bb, Output::Bf16(&mut c16), Epilogue::Plain))?;
        // fp8: scales and codes
        let (mut sa, mut sb) = (dev.alloc::<f32>(FP8_SCALE_LEN)?, dev.alloc::<f32>(FP8_SCALE_LEN)?);
        let (mut a8, mut b8) = (dev.alloc::<u8>(a.len())?, dev.alloc::<u8>(b.len())?);
        let cast = time(&dev, || {
            ops.fp8_scale(&a, Fp8Format::E4M3, &mut sa)?;
            ops.fp8_cast(&a, k, &sa, Fp8Format::E4M3, &mut a8, false)
        })?;
        let cast_t = time(&dev, || ops.fp8_cast(&a, k, &sa, Fp8Format::E4M3, &mut a8, true))?;
        ops.fp8_cast(&a, k, &sa, Fp8Format::E4M3, &mut a8, false)?;
        ops.fp8_scale(&b, Fp8Format::E4M3, &mut sb)?;
        ops.fp8_cast(&b, k, &sb, Fp8Format::E4M3, &mut b8, false)?;
        let fp8 = time(&dev, || ops.gemm_fp8(&g, e4m3(&a8, &sa), e4m3(&b8, &sb), Output::Bf16(&mut c16), Epilogue::Plain))?;
        ops.gemm_fp8(&g, e4m3(&a8, &sa), e4m3(&b8, &sb), Output::F32(&mut c), Epilogue::Plain)?;
        let approx = c.download()?;
        let scale = exact.iter().fold(0.0f32, |acc, x| acc.max(x.abs()));
        let max_err = |approx: &[f32]| exact.iter().zip(approx).fold(0.0f32, |acc, (x, y)| acc.max((x - y).abs())) / scale;
        let err = max_err(&approx);
        // A in 1 × 64 groups
        let mut ga = dev.alloc::<u8>(GroupScales { rows: m, cols: k }.len())?;
        let quant = time(&dev, || ops.fp8_quantize_groups(&a, k, Fp8Format::E4M3, &mut a8, &mut ga))?;
        let grouped = Fp8Operand { data: &a8, format: Fp8Format::E4M3, scale: Fp8Scale::Groups(&ga) };
        let fp8g = time(&dev, || ops.gemm_fp8(&g, grouped, e4m3(&b8, &sb), Output::Bf16(&mut c16), Epilogue::Plain))?;
        ops.gemm_fp8(&g, grouped, e4m3(&b8, &sb), Output::F32(&mut c), Epilogue::Plain)?;
        let err_g = max_err(&c.download()?);
        println!(
            "{name:<18} {m:>6}×{n:<6}×{k:<6} bf16 {:>6.1}  fp8 {:>6.1} ({:.2}×) groups {:>6.1} ({:.2}×)  cast A {cast:.3} ms (transposed {cast_t:.3}, groups {quant:.3}), product {:.3} ms  err {err:.1e} groups {err_g:.1e}",
            rate(bf16),
            rate(fp8),
            bf16 / fp8,
            rate(fp8g),
            bf16 / fp8g,
            fp8
        );
    }
    Ok(())
}

/// An e4m3 operand with its scale.
fn e4m3<'a>(data: &'a DeviceBuffer<u8>, scale: &'a DeviceBuffer<f32>) -> Fp8Operand<'a> {
    Fp8Operand { data, format: Fp8Format::E4M3, scale: Fp8Scale::Tensor(scale) }
}
