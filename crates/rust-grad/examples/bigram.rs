//! A character-level bigram language model: Embedding → Linear → cross-entropy,
//! trained with AdamW, then sampled. The smallest ancestor of GPT.
//!
//! `cargo run -p rust-grad --release --example bigram`

use rust_grad::loss::cross_entropy;
use rust_grad::nn::{Embedding, Linear, Module};
use rust_grad::optim::{AdamW, Optimizer};
use rust_math::{MathError, Rng};

const TEXT: &str = "the cat sat on the mat. the dog sat on the log. \
                    the cat and the dog are friends. a rat sat on a hat.";

fn main() -> Result<(), MathError> {
    let mut vocab: Vec<char> = TEXT.chars().collect();
    vocab.sort_unstable();
    vocab.dedup();
    let encode = |c: char| vocab.iter().position(|&v| v == c).expect("char in vocab");
    let ids: Vec<usize> = TEXT.chars().map(encode).collect();
    let (inputs, targets) = (&ids[..ids.len() - 1], &ids[1..]);
    println!("vocab {} chars, {} training pairs", vocab.len(), inputs.len());

    let mut rng = Rng::new(42);
    let emb = Embedding::<f32>::new(vocab.len(), 16, &mut rng)?;
    let head = Linear::<f32>::new(16, vocab.len(), true, &mut rng)?;
    let params: Vec<_> = emb.parameters().into_iter().chain(head.parameters()).collect();
    println!("{} parameters", params.iter().map(|p| p.value().len()).sum::<usize>());
    let mut opt = AdamW::new(params, 0.05)?;

    for step in 0..=300 {
        let loss = cross_entropy(&head.forward(&emb.forward(inputs)?)?, targets)?;
        loss.backward()?;
        opt.step()?;
        opt.zero_grad();
        if step % 50 == 0 {
            println!("step {step:>3}  loss {:.4}", loss.item()?);
        }
    }

    // Sample: feed the last character, draw the next from softmax(logits).
    let mut current = encode('t');
    let mut out = String::from("t");
    for _ in 0..60 {
        let probs = head.forward(&emb.forward(&[current])?)?.softmax(1)?;
        let p = probs.value();
        let r = rng.next_f64() as f32;
        let mut acc = 0.0;
        current = p.iter().position(|&q| { acc += q; acc > r }).unwrap_or(vocab.len() - 1);
        out.push(vocab[current]);
    }
    println!("sample: {out}");
    Ok(())
}
