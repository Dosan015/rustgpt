//! Train a tiny character-level GPT and let it write.
//!
//! `cargo run -p rust-gpt --release --example tiny_gpt [path/to/corpus.txt]`
//!
//! Without an argument it trains on a short built-in text. Training and
//! sampling here are hand-written; stages 16–18 will turn them into a library API.

use rust_grad::nn::Module;
use rust_grad::optim::{AdamW, Optimizer};
use rust_gpt::dataset::{load_corpus, TokenDataset};
use rust_gpt::model::{Gpt, GptConfig};
use rust_gpt::tokenizer::{CharTokenizer, Tokenizer};
use rust_math::Rng;

const BUILT_IN: &str = "Rust is a language empowering everyone to build reliable and efficient software. \
It is fast, memory efficient, and has no runtime or garbage collector. \
Its rich type system and ownership model guarantee memory safety and thread safety. ";

fn main() -> rust_gpt::Result<()> {
    let text = match std::env::args().nth(1) {
        Some(path) => load_corpus(&path, "text")?,
        None => BUILT_IN.repeat(8),
    };
    let tok = CharTokenizer::from_text(&text);
    let data = TokenDataset::new(tok.encode(&text)?);
    let (train, val) = data.split(0.9)?;

    let block = 32;
    let config = GptConfig { n_layer: 2, n_head: 4, n_embd: 64, dropout: 0.0, ..GptConfig::tiny(tok.vocab_size(), block) };
    let gpt = Gpt::<f32>::new(config)?;
    println!("corpus {} chars, vocab {}, model {} parameters", text.chars().count(), tok.vocab_size(), gpt.num_parameters());

    let mut opt = AdamW::new(gpt.parameters(), 3e-3)?;
    let mut rng = Rng::new(0);
    for step in 0..=300 {
        let b = train.random_batch(16, block, &mut rng)?;
        let loss = gpt.loss(&b.inputs, &b.targets, b.batch_size)?;
        loss.backward()?;
        opt.step()?;
        opt.zero_grad();
        if step % 50 == 0 {
            let vb = val.random_batch(8, block, &mut rng)?;
            let val_loss = gpt.loss(&vb.inputs, &vb.targets, vb.batch_size)?.item()?;
            println!("step {step:>3}  train {:.3}  val {val_loss:.3}", loss.item()?);
        }
    }

    // Sample with temperature 0.8 from the prompt.
    gpt.set_training(false);
    let mut ids = tok.encode("Rust ")?;
    for _ in 0..120 {
        let window = &ids[ids.len().saturating_sub(block)..];
        let logits = gpt.forward(window, 1)?.value().clone();
        let vocab = tok.vocab_size();
        let last = &logits.as_slice()[(window.len() - 1) * vocab..];
        let max = last.iter().fold(f32::NEG_INFINITY, |m, &x| m.max(x));
        let weights: Vec<f32> = last.iter().map(|&x| ((x - max) / 0.8).exp()).collect();
        let total: f32 = weights.iter().sum();
        let mut r = rng.next_f64() as f32 * total;
        let next = weights.iter().position(|&w| { r -= w; r <= 0.0 }).unwrap_or(vocab - 1);
        ids.push(next);
    }
    println!("\n{}", tok.decode(&ids)?);
    Ok(())
}
