//! Why `Matrix::transpose` costs what it does: interleaved A/B of tile sizes and of a
//! fresh output buffer against a reused one, best of several rounds, with the minor page
//! faults per call (Linux and Android, from `/proc/self/stat`).
//!
//! ```sh
//! cargo run -p rust-math --release --example transpose_tiles [ROUNDS]
//! ```

use rust_math::Matrix;
use std::hint::black_box;
use std::time::Instant;

/// Minor page faults of this process so far (0 where `/proc` is not readable).
fn minor_faults() -> u64 {
    let Ok(stat) = std::fs::read_to_string("/proc/self/stat") else { return 0 };
    // field 10; fields after the command name (which may hold spaces) start at 3
    stat.rfind(')').and_then(|i| stat[i + 2..].split(' ').nth(7)).and_then(|f| f.parse().ok()).unwrap_or(0)
}

/// The tiled copy of `Matrix::transpose` with tile `T`, into an existing buffer.
fn tiled<const T: usize>(src: &[f32], rows: usize, cols: usize, dst: &mut [f32]) {
    for r0 in (0..rows).step_by(T) {
        for c0 in (0..cols).step_by(T) {
            for r in r0..(r0 + T).min(rows) {
                for c in c0..(c0 + T).min(cols) {
                    dst[c * rows + r] = src[r * cols + c];
                }
            }
        }
    }
}

fn main() {
    let rounds: usize = std::env::args().nth(1).and_then(|s| s.parse().ok()).unwrap_or(15);
    let names = [
        "Matrix::transpose (fresh buffer)",
        "fresh buffer + plain copy",
        "tile 32, reused buffer",
        "tile 16, reused buffer",
        "tile 8, reused buffer",
    ];
    for (rows, cols) in [(512, 768), (500, 700), (64, 64)] {
        let n = rows * cols;
        let data: Vec<f32> = (0..n).map(|i| i as f32).collect();
        let m = Matrix::new(rows, cols, data.clone()).expect("valid shape");
        let reference = m.transpose();
        let mut dst = vec![0.0f32; n];
        let iters = (4_000_000 / n).max(5);
        let mut best = [f64::INFINITY; 5];
        let mut faults = [0u64; 5];
        for _ in 0..rounds {
            for (v, (best, faults)) in best.iter_mut().zip(&mut faults).enumerate() {
                let f0 = minor_faults();
                let start = Instant::now();
                for _ in 0..iters {
                    match v {
                        0 => drop(black_box(black_box(&m).transpose())),
                        1 => {
                            let mut d = vec![0.0f32; n];
                            d.copy_from_slice(black_box(&data));
                            black_box(d);
                        }
                        2 => tiled::<32>(black_box(&data), rows, cols, &mut dst),
                        3 => tiled::<16>(black_box(&data), rows, cols, &mut dst),
                        _ => tiled::<8>(black_box(&data), rows, cols, &mut dst),
                    }
                    black_box(&dst);
                }
                *best = best.min(start.elapsed().as_nanos() as f64 / (iters * n) as f64);
                *faults = (minor_faults() - f0) / iters as u64;
                if v >= 2 {
                    assert_eq!(dst, reference.as_slice(), "{}", names[v]);
                }
            }
        }
        println!("{rows}×{cols} ({iters} calls per round, best of {rounds} rounds)");
        for v in 0..5 {
            println!("  {:<34} {:6.2} ns/element  {:4} page faults/call", names[v], best[v], faults[v]);
        }
    }
}
