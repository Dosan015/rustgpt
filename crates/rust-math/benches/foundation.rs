//! Foundation and v0.2.0 operation benchmarks (std only, no criterion).
//!
//! Run with `cargo bench -p rust-math`.

use std::hint::black_box;
use std::time::{Duration, Instant};

use rust_math::{Matrix, Rng, Tensor, Vector};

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

    // ---- v0.3.0 reductions ----
    bench("Matrix 512×768 sum_axis(1)", 200, || {
        black_box(x.sum_axis(1).unwrap());
    });
    bench("Matrix 512×768 variance_axis(1)", 200, || {
        black_box(x.variance_axis(1).unwrap());
    });
    bench("Matrix 512×768 sum_axis(0)", 200, || {
        black_box(x.sum_axis(0).unwrap());
    });
    let scores = q.matmul(&kt).unwrap();
    bench("softmax [1,4,64,64] (max, sub, exp, sum, div)", 200, || {
        let shifted = scores.sub(&scores.max_axis(3, true).unwrap()).unwrap();
        let e = shifted.exp();
        black_box(e.div(&e.sum_axis(3, true).unwrap()).unwrap());
    });

    // ---- v0.4.0 random & layout ----
    let mut rng = Rng::new(0);
    bench("Rng::next_u64 × 1e6", 10, || {
        let mut acc = 0u64;
        for _ in 0..1_000_000 {
            acc ^= rng.next_u64();
        }
        black_box(acc);
    });
    bench("Matrix::<f32>::xavier_uniform(512, 768)", 20, || {
        black_box(Matrix::<f32>::xavier_uniform(512, 768, &mut rng).unwrap());
    });
    bench("Matrix::<f32>::kaiming_normal(512, 768)", 20, || {
        black_box(Matrix::<f32>::kaiming_normal(512, 768, &mut rng).unwrap());
    });
    let heads: Vec<Tensor<f32>> = (0..8).map(|_| Tensor::zeros([64, 96]).unwrap()).collect();
    let refs: Vec<&Tensor<f32>> = heads.iter().collect();
    bench("Tensor::concat 8 × [64,96] on axis 1", 500, || {
        black_box(Tensor::concat(&refs, 1).unwrap());
    });
    let qkv = Tensor::<f32>::zeros([64, 3 * 768]).unwrap();
    bench("Tensor::chunk [64, 2304] → 3 on axis 1", 500, || {
        black_box(qkv.chunk(1, 3).unwrap());
    });
}
