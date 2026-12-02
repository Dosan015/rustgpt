use rust_grad::nn::Module;
use rust_grad::optim::{AdamW, Optimizer};
use rust_gpt::dataset::TokenDataset;
use rust_gpt::model::{Gpt, GptConfig};
use rust_gpt::tokenizer::{CharTokenizer, Tokenizer};
use rust_math::Rng;

/// A tiny GPT memorises a short text that a bigram model cannot predict:
/// after "l" comes "l", "o" or "d" depending on the context.
#[test]
fn gpt_overfits_a_small_text() {
    let text = "hello world, hello rust. ".repeat(4);
    let tok = CharTokenizer::from_text(&text);
    let data = TokenDataset::new(tok.encode(&text).unwrap());
    let config = GptConfig { n_embd: 32, ..GptConfig::tiny(tok.vocab_size(), 16) };
    let gpt = Gpt::<f32>::new(config).unwrap();
    let mut opt = AdamW::new(gpt.parameters(), 1e-2).unwrap().with_weight_decay(0.0).unwrap();
    let mut rng = Rng::new(0);

    let mut losses = Vec::new();
    // 150 steps sufficed for most seeds only: 1–3 of 40 missed the greedy check with or
    // without SIMD, so any change in rounding could flip the pinned seed.
    for _ in 0..300 {
        let batch = data.random_batch(8, 16, &mut rng).unwrap();
        let loss = gpt.loss(&batch.inputs, &batch.targets, batch.batch_size).unwrap();
        losses.push(loss.item().unwrap());
        loss.backward().unwrap();
        opt.step().unwrap();
        opt.zero_grad();
    }
    let (first, last) = (losses[0], *losses.last().unwrap());
    assert!(first > 2.0, "starts near ln(vocab): {first}");
    assert!(last < 0.3, "loss {first} → {last}");

    // Greedy continuation of "hello " reproduces the memorised text.
    gpt.set_training(false);
    let mut ids = tok.encode("hello ").unwrap();
    for _ in 0..10 {
        let start = ids.len().saturating_sub(16);
        let window = &ids[start..];
        let logits = gpt.forward(window, 1).unwrap();
        let next = logits.value().argmax_axis(2).unwrap()[window.len() - 1];
        ids.push(next);
    }
    let out = tok.decode(&ids).unwrap();
    assert!(out == "hello world, hel" || out == "hello rust. hell", "{out:?}");
}
