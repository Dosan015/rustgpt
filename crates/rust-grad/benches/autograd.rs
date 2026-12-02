//! `cargo bench -p rust-grad` (std only).

use std::hint::black_box;
use std::time::Instant;

use rust_grad::Var;
use rust_math::{Rng, Tensor};

fn bench(name: &str, iters: u32, mut f: impl FnMut()) {
    f();
    let start = Instant::now();
    for _ in 0..iters {
        f();
    }
    println!("{name:<50} {:>12.2?} / iter", start.elapsed() / iters);
}

fn main() {
    let mut rng = Rng::new(0);
    // One GPT-ish MLP block: [64, 128] → GELU([64, 512]) → [64, 128]
    let x = Var::constant(Tensor::<f32>::randn([64, 128], 0.0, 1.0, &mut rng).unwrap());
    let w1 = Var::param(Tensor::xavier_uniform([128, 512], 128, 512, &mut rng).unwrap());
    let b1 = Var::param(Tensor::zeros([512]).unwrap());
    let w2 = Var::param(Tensor::xavier_uniform([512, 128], 512, 128, &mut rng).unwrap());
    let forward = || x.matmul(&w1).unwrap().add(&b1).unwrap().gelu().matmul(&w2).unwrap().powf(2.0).mean().unwrap();

    bench("MLP [64,128]→[64,512]→[64,128] forward", 20, || {
        black_box(forward());
    });
    bench("MLP forward + backward", 20, || {
        let loss = forward();
        loss.backward().unwrap();
        for p in [&w1, &b1, &w2] {
            p.zero_grad();
        }
    });
    let chain = || {
        let mut y = Var::param(Tensor::<f32>::ones([1]).unwrap());
        for _ in 0..1000 {
            y = y.scale(1.0);
        }
        y
    };
    bench("graph of 1000 tiny ops: build + backward", 20, || {
        chain().backward().unwrap();
    });
}
