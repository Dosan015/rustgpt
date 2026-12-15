//! f32 matrix products written in Rust and compiled to PTX by NVIDIA cuda-oxide.
//!
//! `C = A · B`, row-major, A `m × k`, B `k × n`, C `m × n`.
//!
//! * `naive`: one thread per element of C, reading A and B from global memory.
//! * `tiled`: 16 × 16 thread blocks; each step loads a 16 × 16 tile of A and of B into
//!   shared memory and the block reuses it 16 times.
//!
//! ```sh
//! cargo oxide run -- check                 # compare with a CPU f64 product
//! cargo oxide run -- bench [N ...]          # timings (release build)
//! cargo oxide test                          # the same check as a #[test]
//! ```

use cuda_core::{CudaContext, DeviceBuffer, LaunchConfig, Stream};
use cuda_device::{DisjointSlice, SharedArray, kernel, thread};
use cuda_host::cuda_module;
use std::sync::Arc;
use std::time::Instant;

/// Side of the square tile (and of the thread block) of the tiled kernel.
const TILE: usize = 16;

#[cuda_module]
mod kernels {
    use super::*;

    /// One thread per element of C: `c[row, col] = Σ_i a[row, i] · b[i, col]`.
    /// Launch with a 2-D grid covering `n` columns (x) and `m` rows (y).
    #[kernel]
    pub fn matmul_naive(m: u32, n: u32, k: u32, a: &[f32], b: &[f32], mut c: DisjointSlice<f32, thread::Runtime2DIndex>) {
        let row = thread::index_2d_row();
        let col = thread::index_2d_col();
        // `Some` only for col < n (the row width bound to `c` on the host).
        if let Some(c_idx) = thread::index_2d_runtime(&c)
            && row < m as usize
        {
            let (n, k) = (n as usize, k as usize);
            let mut sum = 0.0f32;
            let mut i = 0usize;
            while i < k {
                sum += a[row * k + i] * b[i * n + col];
                i += 1;
            }
            if let Some(out) = c.get_mut(c_idx) {
                *out = sum;
            }
        }
    }

    /// Shared-memory tiling. Launch with `TILE × TILE` threads per block and a grid of
    /// `ceil(n / TILE) × ceil(m / TILE)` blocks. Out-of-range tile entries are zero, so any
    /// `m`, `n`, `k` work.
    #[kernel]
    pub fn matmul_tiled(m: u32, n: u32, k: u32, a: &[f32], b: &[f32], mut c: DisjointSlice<f32, thread::Runtime2DIndex>) {
        static mut TILE_A: SharedArray<f32, { TILE * TILE }> = SharedArray::UNINIT;
        static mut TILE_B: SharedArray<f32, { TILE * TILE }> = SharedArray::UNINIT;

        let tx = thread::threadIdx_x() as usize;
        let ty = thread::threadIdx_y() as usize;
        let row = thread::blockIdx_y() as usize * TILE + ty;
        let col = thread::blockIdx_x() as usize * TILE + tx;
        let (m, n, k) = (m as usize, n as usize, k as usize);
        let own = ty * TILE + tx;

        let mut sum = 0.0f32;
        let mut start = 0usize;
        while start < k {
            let a_col = start + tx;
            let b_row = start + ty;
            let a_val = if row < m && a_col < k { a[row * k + a_col] } else { 0.0 };
            let b_val = if b_row < k && col < n { b[b_row * n + col] } else { 0.0 };
            // SAFETY: TILE_A/TILE_B are block-shared arrays of TILE² elements and the block
            // has exactly TILE × TILE threads, so `own` < TILE² and every thread writes only
            // its own slot. No thread reads the tiles before the barrier below, and the
            // barrier at the end of the previous step ensured all reads of the old values
            // finished, so these writes race with nothing.
            unsafe {
                TILE_A[own] = a_val;
                TILE_B[own] = b_val;
            }
            thread::sync_threads();
            // SAFETY: after the barrier all TILE² entries are written and no thread writes
            // the tiles until the next barrier, so these are plain shared reads; the indices
            // are < TILE² because ty, tx, i < TILE.
            unsafe {
                let mut i = 0usize;
                while i < TILE {
                    sum += TILE_A[ty * TILE + i] * TILE_B[i * TILE + tx];
                    i += 1;
                }
            }
            thread::sync_threads();
            start += TILE;
        }

        if let Some(c_idx) = thread::index_2d_runtime(&c)
            && row < m
            && let Some(out) = c.get_mut(c_idx)
        {
            *out = sum;
        }
    }
}

/// The two kernels of this crate.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Kind {
    Naive,
    Tiled,
}

impl Kind {
    fn name(self) -> &'static str {
        match self {
            Kind::Naive => "oxide-naive",
            Kind::Tiled => "oxide-tiled",
        }
    }
}

type Module = kernels::LoadedModule;

/// Loads the PTX embedded in this binary.
fn load(ctx: &Arc<CudaContext>) -> Result<Module, Box<dyn std::error::Error>> {
    // At this cuda-oxide commit `load` is safe: it reads the bundle that cuda-oxide embedded
    // for the `kernels` module of this very binary.
    Ok(kernels::load(ctx)?)
}

/// Launches `kind` for `C = A · B` (no synchronisation).
fn launch(module: &Module, stream: &Arc<Stream>, kind: Kind, (m, n, k): (usize, usize, usize), a: &DeviceBuffer<f32>, b: &DeviceBuffer<f32>, c: &mut DeviceBuffer<f32>) -> Result<(), Box<dyn std::error::Error>> {
    assert!(a.len() >= m * k && b.len() >= k * n && c.len() == m * n, "buffers do not match {m}×{k}·{k}×{n}");
    assert!(m < 1 << 24 && n < 1 << 24 && k < 1 << 24, "dimension too large for u32 indices");
    let t = TILE as u32;
    let cfg = LaunchConfig { grid_dim: ((n as u32).div_ceil(t), (m as u32).div_ceil(t), 1), block_dim: (t, t, 1), shared_mem_bytes: 0 };
    let (m32, n32, k32) = (m as u32, n as u32, k as u32);
    match kind {
        // SAFETY: a 2-D launch whose x extent covers n columns and y extent covers m rows,
        // as both kernels expect; `c` is bound with row width n and holds m·n elements, A and
        // B hold m·k and k·n elements (asserted above), so every access stays in bounds
        // (the kernels also bounds-check their slices). The tiled kernel's static shared
        // memory (2 KiB) needs no dynamic bytes, and its block is exactly TILE × TILE.
        Kind::Naive => unsafe { module.matmul_naive(stream.as_ref(), cfg, m32, n32, k32, a, b, cuda_host::RowWidth::new(c, n32)) }?,
        // SAFETY: as above.
        Kind::Tiled => unsafe { module.matmul_tiled(stream.as_ref(), cfg, m32, n32, k32, a, b, cuda_host::RowWidth::new(c, n32)) }?,
    }
    Ok(())
}

/// Uniform values in [-1, 1) from a fixed LCG (same generator as rust-cuda's gemm_bench).
fn random(len: usize, seed: &mut u64) -> Vec<f32> {
    (0..len)
        .map(|_| {
            *seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
            (*seed >> 40) as f32 / (1u64 << 23) as f32 - 1.0
        })
        .collect()
}

/// The CPU product in f64.
fn cpu_product(m: usize, n: usize, k: usize, a: &[f32], b: &[f32]) -> Vec<f64> {
    let mut c = vec![0.0f64; m * n];
    for r in 0..m {
        let row = &mut c[r * n..(r + 1) * n];
        for i in 0..k {
            let x = a[r * k + i] as f64;
            for (out, &y) in row.iter_mut().zip(&b[i * n..(i + 1) * n]) {
                *out += x * y as f64;
            }
        }
    }
    c
}

/// Relative errors of `got` against `want`: (‖got − want‖_F / ‖want‖_F,
/// max |got − want| / max |want|).
fn relative_errors(got: &[f32], want: &[f64]) -> (f64, f64) {
    let (mut diff2, mut norm2, mut max_diff, mut max_abs) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
    for (&g, &w) in got.iter().zip(want) {
        let d = (g as f64 - w).abs();
        diff2 += d * d;
        norm2 += w * w;
        max_diff = max_diff.max(if d.is_nan() { f64::INFINITY } else { d });
        max_abs = max_abs.max(w.abs());
    }
    ((diff2 / norm2).sqrt(), max_diff / max_abs)
}

/// The shapes of the correctness check (m, n, k): square 64, 256, 512 and 128×256 · 256×64.
const CHECK_SHAPES: [(usize, usize, usize); 4] = [(64, 64, 64), (256, 256, 256), (512, 512, 512), (128, 64, 256)];

/// Tolerance of the check (both relative errors).
const CHECK_TOLERANCE: f64 = 1e-4;

/// Runs both kernels on [`CHECK_SHAPES`] and returns whether all errors are below
/// [`CHECK_TOLERANCE`].
fn check() -> Result<bool, Box<dyn std::error::Error>> {
    let ctx = CudaContext::new(0)?;
    let stream = ctx.default_stream();
    let module = load(&ctx)?;
    let mut seed = 7u64;
    let mut ok = true;
    println!("kernel\tm×k · k×n\tfrobenius_rel\tmax_rel\tresult");
    for (m, n, k) in CHECK_SHAPES {
        let a = random(m * k, &mut seed);
        let b = random(k * n, &mut seed);
        let want = cpu_product(m, n, k, &a, &b);
        let a_dev = DeviceBuffer::from_host(&stream, &a)?;
        let b_dev = DeviceBuffer::from_host(&stream, &b)?;
        for kind in [Kind::Naive, Kind::Tiled] {
            // NaN-filled output: a kernel that skips an element cannot pass by accident.
            let mut c_dev = DeviceBuffer::from_host(&stream, &vec![f32::NAN; m * n])?;
            launch(&module, &stream, kind, (m, n, k), &a_dev, &b_dev, &mut c_dev)?;
            let got = c_dev.to_host_vec(&stream)?;
            let (fro, max) = relative_errors(&got, &want);
            let pass = fro < CHECK_TOLERANCE && max < CHECK_TOLERANCE;
            ok &= pass;
            println!("{}\t{m}×{k} · {k}×{n}\t{fro:.3e}\t{max:.3e}\t{}", kind.name(), if pass { "ok" } else { "FAIL" });
        }
    }
    Ok(ok)
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(|x, y| x.total_cmp(y));
    let h = v.len() / 2;
    if v.len() % 2 == 1 { v[h] } else { (v[h - 1] + v[h]) / 2.0 }
}

/// Repetitions per measurement, unless one run is slow (see [`reps_for`]).
const REPS: usize = 20;

/// 20 repetitions, fewer (at least 3) when 20 runs of `ms` would take over 60 s.
fn reps_for(ms: f64) -> usize {
    if ms * REPS as f64 <= 60_000.0 { REPS } else { ((60_000.0 / ms) as usize).max(3) }
}

/// Times both kernels on square `N × N` products. Prints one tab-separated row per kernel:
/// kernel time (launch → synchronise, host clock), host → device copy of A and B,
/// device → host copy of C (pageable memory), all medians in ms.
fn bench(sizes: &[usize]) -> Result<(), Box<dyn std::error::Error>> {
    let ctx = CudaContext::new(0)?;
    let stream = ctx.default_stream();
    let module = load(&ctx)?;
    println!("impl\tN\treps\tkernel_ms\th2d_ms\td2h_ms\tgflops");
    for &n in sizes {
        let mut seed = n as u64;
        let a = random(n * n, &mut seed);
        let b = random(n * n, &mut seed);
        let mut a_dev = DeviceBuffer::<f32>::zeroed(&stream, n * n)?;
        let mut b_dev = DeviceBuffer::<f32>::zeroed(&stream, n * n)?;
        let mut c_dev = DeviceBuffer::<f32>::zeroed(&stream, n * n)?;
        let mut c_host = vec![0.0f32; n * n];
        // copies: one warm-up, then REPS timed (copy_from_host/copy_to_host are synchronous)
        let time_copy = |f: &mut dyn FnMut() -> Result<(), Box<dyn std::error::Error>>| -> Result<f64, Box<dyn std::error::Error>> {
            f()?;
            let mut t = Vec::with_capacity(REPS);
            for _ in 0..REPS {
                let s = Instant::now();
                f()?;
                stream.synchronize()?;
                t.push(s.elapsed().as_secs_f64() * 1e3);
            }
            Ok(median(t))
        };
        let h2d = time_copy(&mut || {
            a_dev.copy_from_host(&stream, &a)?;
            b_dev.copy_from_host(&stream, &b)?;
            Ok(())
        })?;
        let d2h = time_copy(&mut || Ok(c_dev.copy_to_host(&stream, &mut c_host)?))?;
        for kind in [Kind::Naive, Kind::Tiled] {
            let mut once = || -> Result<f64, Box<dyn std::error::Error>> {
                let s = Instant::now();
                launch(&module, &stream, kind, (n, n, n), &a_dev, &b_dev, &mut c_dev)?;
                stream.synchronize()?;
                Ok(s.elapsed().as_secs_f64() * 1e3)
            };
            let warm = once()?;
            once()?;
            let reps = reps_for(warm);
            let t = (0..reps).map(|_| once()).collect::<Result<Vec<_>, _>>()?;
            let ms = median(t);
            let gflops = 2.0 * (n as f64).powi(3) / (ms * 1e-3) / 1e9;
            println!("{}\t{n}\t{reps}\t{ms:.4}\t{h2d:.4}\t{d2h:.4}\t{gflops:.1}", kind.name());
        }
    }
    Ok(())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("check") | None => {
            if !check()? {
                eprintln!("FAILED: an error is ≥ {CHECK_TOLERANCE:e}");
                std::process::exit(1);
            }
            println!("PASSED");
        }
        Some("bench") => {
            let sizes: Vec<usize> = if args.len() > 1 { args[1..].iter().map(|s| s.parse()).collect::<Result<_, _>>()? } else { vec![256, 512, 1024, 2048, 4096, 8192] };
            bench(&sizes)?;
        }
        Some(other) => return Err(format!("unknown command {other:?} (check | bench [N ...])").into()),
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    #[test]
    fn kernels_match_the_cpu_product() {
        assert!(super::check().expect("GPU run failed"), "relative error ≥ 1e-4");
    }
}
