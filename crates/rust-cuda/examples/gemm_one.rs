//! Runs one f32 product three times (warm-up, then two) for a profiler such as Nsight
//! Compute: `M N K [nt|tn|tt] [staged]` on random ±1 inputs.
//!
//! ```sh
//! ncu --kernel-name regex:gemm --launch-skip 1 --launch-count 1 --set full \
//!     target/release/examples/gemm_one 4096 4096 4096 nt
//! ```

use rust_cuda::{Device, Gemm, Ops, Result};

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let dims: Vec<usize> = args.iter().filter_map(|a| a.parse().ok()).collect();
    let (m, n, k) = match dims[..] {
        [m, n, k] => (m, n, k),
        _ => (4096, 4096, 4096),
    };
    let has = |s: &str| args.iter().any(|a| a == s);
    let mut g = Gemm::new(m, n, k);
    if has("tn") || has("tt") {
        g = g.trans_a();
    }
    if has("nt") || has("tt") {
        g = g.trans_b();
    }
    let dev = Device::new(0)?;
    let ops = Ops::new(&dev)?;
    ops.set_f32_pipeline(!has("staged"));
    let mut seed = 1u64;
    let mut random = |len: usize| -> Vec<f32> {
        (0..len)
            .map(|_| {
                seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
                (seed >> 40) as f32 / (1u64 << 23) as f32 - 1.0
            })
            .collect()
    };
    let (a, b) = (dev.upload(&random(m * k))?, dev.upload(&random(k * n))?);
    let mut c = dev.alloc::<f32>(m * n)?;
    for _ in 0..3 {
        ops.gemm(&g, &a, &b, &mut c)?;
    }
    dev.synchronize()?;
    eprintln!("{m}×{n}×{k} trans_a {} trans_b {} split {} pipeline {}", g.trans_a, g.trans_b, ops.gemm_splits(&g), !has("staged"));
    Ok(())
}
