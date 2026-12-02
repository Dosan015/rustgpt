//! Times the individual operations of a transformer layer (forward and backward).
//! Use it to see where time goes before optimising.
//!
//! `cargo run -p rust-gpt --release --example profile_ops`
//!
//! On a phone, run a warm-up first and compare numbers only within one run: CPU
//! frequency scaling and swapping make separate runs drift.

use rust_grad::nn::functional::{layer_norm, layer_norm_reference};
use rust_grad::Var;
use rust_math::{Rng, Tensor};
use std::time::Instant;
/// Best of five runs after one warm-up.
fn t(name: &str, f: &dyn Fn()) { f(); let mut best = f64::MAX; for _ in 0..5 { let s = Instant::now(); f(); best = best.min(s.elapsed().as_secs_f64()); } println!("{name:<44} {:>8.2} ms", best * 1e3); }
fn main() {
    let mut rng = Rng::new(0);
    let x = Var::param(Tensor::<f32>::randn([4, 128, 128], 0.0, 1.0, &mut rng).unwrap());
    let w = Var::param(Tensor::<f32>::randn([128, 512], 0.0, 0.1, &mut rng).unwrap());
    let b = Var::param(Tensor::<f32>::zeros([512]).unwrap());
    let g = Var::param(Tensor::<f32>::ones([128]).unwrap());
    let be = Var::param(Tensor::<f32>::zeros([128]).unwrap());
    let h = Var::param(Tensor::<f32>::randn([4, 128, 512], 0.0, 1.0, &mut rng).unwrap());
    let s = Var::param(Tensor::<f32>::randn([4, 4, 128, 128], 0.0, 1.0, &mut rng).unwrap());
    t("matmul [4,128,128]x[128,512] (33M MAC)", &|| { x.matmul(&w).unwrap(); });
    t("add bias [4,128,512]+[512]", &|| { h.add(&b).unwrap(); });
    t("gelu [4,128,512]", &|| { h.gelu(); });
    t("layer_norm [4,128,128] (fused)", &|| { layer_norm(&x, &g, &be, 1e-5).unwrap(); });
    t("bwd: layer_norm reference (composite)", &|| { layer_norm_reference(&x, &g, &be, 1e-5).unwrap().sum().unwrap().backward().unwrap(); });
    t("softmax [4,4,128,128] axis 3", &|| { s.softmax(3).unwrap(); });
    t("transpose(1,2) [4,128,4,32]", &|| { x.reshape([4, 128, 4, 32]).unwrap().transpose(1, 2).unwrap(); });
    t("bwd: layer_norm fused", &|| { layer_norm(&x, &g, &be, 1e-5).unwrap().sum().unwrap().backward().unwrap(); });
    t("bwd: softmax", &|| { s.softmax(3).unwrap().sum().unwrap().backward().unwrap(); });
    t("bwd: matmul", &|| { x.matmul(&w).unwrap().sum().unwrap().backward().unwrap(); });
}
