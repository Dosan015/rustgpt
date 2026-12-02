//! Foundation and v0.2.0 operation benchmarks (std only, no criterion).
//!
//! Run with `cargo bench -p rust-math`.

use std::hint::black_box;
use std::time::{Duration, Instant};

use rust_math::{Matrix, Tensor, Vector};

fn bench(name: &str, iters: u32, mut f: impl FnMut()) {
    f(); // warm-up
    let start = Instant::now();
    for _ in 0..iters {
        f();
    }
    let per_iter: Duration = start.elapsed() / iters;
    println!("{name:<40} {per_iter:>12.2?} / iter");
}

fn main() {
    bench("Vector::<f32>::zeros(768)", 10_000, || {
        black_box(Vector::<f32>::zeros(black_box(768)).unwrap());
    });
    bench("Matrix::<f32>::zeros(512, 768)", 200, || {
        black_box(Matrix::<f32>::zeros(black_box(512), black_box(768)).unwrap());
    });
    bench("Tensor::<f32>::zeros([2, 8, 512, 768])", 20, || {
        black_box(Tensor::<f32>::zeros(black_box([2, 8, 512, 768])).unwrap());
    });

    let t = Tensor::<f32>::zeros([8, 64, 64]).unwrap();
    bench("Tensor::get × 32768 (rank 3)", 100, || {
        let mut acc = 0.0;
        for i in 0..8 {
            for j in 0..64 {
                for k in 0..64 {
                    acc += t.get(&[i, j, k]).unwrap();
                }
            }
        }
        black_box(acc);
    });
    bench("Tensor::reshape([512, 64])", 1_000, || {
        black_box(t.reshape(black_box([512, 64])).unwrap());
    });

    // ---- v0.2.0 operations ----
    let a = Matrix::<f32>::ones(256, 256).unwrap();
    let flops = 2.0 * 256f64.powi(3);
    let start = Instant::now();
    let iters = 20;
    for _ in 0..iters {
        black_box(a.matmul(black_box(&a)).unwrap());
    }
    let secs = start.elapsed().as_secs_f64() / iters as f64;
    println!("{:<40} {:>12.2?} / iter  ({:.2} GFLOP/s)", "Matrix::matmul 256×256·256×256",
        Duration::from_secs_f64(secs), flops / secs / 1e9);

    let x = Matrix::<f32>::ones(512, 768).unwrap();
    let bias = Matrix::<f32>::ones(1, 768).unwrap();
    bench("Matrix (512×768) + bias (1×768)", 200, || {
        black_box((&x + &bias).unwrap());
    });
    bench("Matrix::transpose 512×768", 200, || {
        black_box(x.transpose());
    });

    let q = Tensor::<f32>::ones([1, 4, 64, 32]).unwrap();
    let kt = q.transpose(2, 3).unwrap();
    bench("Tensor::transpose(2,3) [1,4,64,32]", 1_000, || {
        black_box(q.transpose(2, 3).unwrap());
    });
    bench("Q·Kᵀ [1,4,64,32]·[1,4,32,64]", 200, || {
        black_box(q.matmul(&kt).unwrap());
    });
}
