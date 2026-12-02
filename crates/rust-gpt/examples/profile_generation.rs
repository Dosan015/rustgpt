//! Times the small operations of one generation step (a single token with a KV cache).
//! Generation is dominated by per-op overhead and matrix–vector products, unlike training.
//!
//! `cargo run -p rust-gpt --release --example profile_generation`

use rust_grad::nn::Module;
use rust_grad::{no_grad, Var};
use rust_gpt::attention::{CausalSelfAttention, LayerCache};
use rust_gpt::model::GptConfig;
use rust_gpt::transformer::FeedForward;
use rust_math::{Rng, Tensor};
use std::time::Instant;
/// Best of five batches of `n` calls, after 50 warm-up calls.
fn t(name: &str, n: usize, f: &mut dyn FnMut()) { for _ in 0..50 { f(); } let mut best = f64::MAX; for _ in 0..5 { let s = Instant::now(); for _ in 0..n { f(); } best = best.min(s.elapsed().as_secs_f64() / n as f64); } println!("{name:<46} {:>8.1} µs", best * 1e6); }
fn main() {
    let cfg = GptConfig { n_layer: 4, n_head: 4, n_embd: 128, dropout: 0.0, ..GptConfig::tiny(256, 128) };
    let mut rng = Rng::new(0);
    let x = Var::constant(Tensor::<f32>::randn([1, 1, 128], 0.0, 1.0, &mut rng).unwrap());
    let b = Var::constant(Tensor::<f32>::randn([128], 0.0, 1.0, &mut rng).unwrap());
    let w = Var::constant(Tensor::<f32>::randn([128, 128], 0.0, 1.0, &mut rng).unwrap());
    let attn = CausalSelfAttention::<f32>::new(&cfg, &mut rng).unwrap();
    let ff = FeedForward::<f32>::new(&cfg, &mut rng).unwrap();
    ff.set_training(false);
    let past = Tensor::<f32>::randn([1, 4, 64, 32], 0.0, 1.0, &mut rng).unwrap();
    let one = Tensor::<f32>::randn([1, 4, 1, 32], 0.0, 1.0, &mut rng).unwrap();
    let mut cache = LayerCache::default();
    no_grad(|| attn.forward_cached(&Var::constant(Tensor::<f32>::randn([1, 64, 128], 0.0, 1.0, &mut rng).unwrap()), &mut cache).unwrap());
    no_grad(|| {
        t("x·W  [1,1,128]x[128,128]", 2000, &mut || { x.matmul(&w).unwrap(); });
        t("bias add [1,1,128]+[128] (broadcast)", 2000, &mut || { x.add(&b).unwrap(); });
        t("same-shape add [1,1,128]", 2000, &mut || { x.add(&x).unwrap(); });
        t("reshape+transpose [1,1,4,32]", 2000, &mut || { x.reshape([1, 1, 4, 32]).unwrap().transpose(1, 2).unwrap(); });
        t("Tensor::concat cache [1,4,64,32]+[1,4,1,32]", 2000, &mut || { Tensor::concat(&[&past, &one], 2).unwrap(); });
        t("attention forward_cached (64 past)", 300, &mut || { let mut c = cache.clone(); attn.forward_cached(&x, &mut c).unwrap(); });
        t("  ... of which cache.clone()", 300, &mut || { std::hint::black_box(cache.clone()); });
        t("feed-forward [1,1,128]", 500, &mut || { ff.forward(&x).unwrap(); });
    });
    let _ = ff.parameters();
}
