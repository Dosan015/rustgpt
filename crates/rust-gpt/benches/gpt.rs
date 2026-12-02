//! `cargo bench -p rust-gpt` (std only).

use std::hint::black_box;
use std::time::Instant;

use rust_grad::nn::Module;
use rust_gpt::model::{Gpt, GptConfig};
use rust_gpt::tokenizer::{BpeTokenizer, Tokenizer};

fn bench(name: &str, iters: u32, mut f: impl FnMut()) {
    f();
    let start = Instant::now();
    for _ in 0..iters {
        f();
    }
    println!("{name:<50} {:>12.2?} / iter", start.elapsed() / iters);
}

fn main() {
    let config = GptConfig { n_layer: 4, n_head: 4, n_embd: 64, ..GptConfig::tiny(64, 32) };
    let gpt = Gpt::<f32>::new(config).unwrap();
    println!("model: {} parameters", gpt.num_parameters());
    let ids: Vec<usize> = (0..4 * 32).map(|i| i % 64).collect();
    let targets: Vec<usize> = ids.iter().map(|i| (i + 1) % 64).collect();
    bench("GPT forward [B=4, T=32] (4 layers, D=64)", 5, || {
        black_box(gpt.forward(&ids, 4).unwrap());
    });
    bench("GPT forward + backward", 5, || {
        gpt.loss(&ids, &targets, 4).unwrap().backward().unwrap();
        gpt.zero_grad();
    });

    let text = "the quick brown fox jumps over the lazy dog. ".repeat(200);
    bench("BPE train (9 KB, vocab 128)", 3, || {
        black_box(BpeTokenizer::train(&text, 128).unwrap());
    });
    let bpe = BpeTokenizer::train(&text, 128).unwrap();
    bench("BPE encode 9 KB", 10, || {
        black_box(bpe.encode(&text).unwrap());
    });
}
