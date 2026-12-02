//! End-to-end: gradient descent actually learns.

use rust_grad::Var;
use rust_math::{MathError, Rng, Tensor};

/// Plain SGD step on every parameter, then clear its gradient.
fn sgd(params: &[&Var<f64>], lr: f64) -> Result<(), MathError> {
    for p in params {
        let g = p.grad().expect("parameter received a gradient");
        let updated = p.value().sub(&g.scale(lr))?;
        p.set_value(updated)?;
        p.zero_grad();
    }
    Ok(())
}

#[test]
fn linear_regression_recovers_weights() -> Result<(), MathError> {
    // y = x·[2, −3]ᵀ + 0.5
    let mut rng = Rng::new(1);
    let x = Tensor::randn([64, 2], 0.0, 1.0, &mut rng)?;
    let true_w = Tensor::new([2, 1], vec![2.0, -3.0])?;
    let y = x.matmul(&true_w)?.add(&Tensor::new([1], vec![0.5])?)?;
    let (x, y) = (Var::constant(x), Var::constant(y));

    let w = Var::param(Tensor::zeros([2, 1])?);
    let b = Var::param(Tensor::zeros([1])?);
    for _ in 0..300 {
        let loss = x.matmul(&w)?.add(&b)?.sub(&y)?.powf(2.0).mean()?;
        loss.backward()?;
        sgd(&[&w, &b], 0.1)?;
    }
    let w = w.value();
    assert!((w.as_slice()[0] - 2.0).abs() < 1e-6, "{w}");
    assert!((w.as_slice()[1] + 3.0).abs() < 1e-6, "{w}");
    assert!((b.item()? - 0.5).abs() < 1e-6);
    Ok(())
}

#[test]
fn mlp_learns_xor() -> Result<(), MathError> {
    let x = Var::constant(Tensor::new([4, 2], vec![0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0])?);
    let y = Var::constant(Tensor::new([4, 1], vec![0.0, 1.0, 1.0, 0.0])?);
    let mut rng = Rng::new(7);
    let w1 = Var::param(Tensor::xavier_uniform([2, 8], 2, 8, &mut rng)?);
    let b1 = Var::param(Tensor::zeros([8])?);
    let w2 = Var::param(Tensor::xavier_uniform([8, 1], 8, 1, &mut rng)?);
    let b2 = Var::param(Tensor::zeros([1])?);

    let forward = || -> Result<Var<f64>, MathError> {
        let h = x.matmul(&w1)?.add(&b1)?.tanh();
        h.matmul(&w2)?.add(&b2)
    };
    let mut first = None;
    for _ in 0..2000 {
        let loss = forward()?.sub(&y)?.powf(2.0).mean()?;
        first.get_or_insert(loss.item()?);
        loss.backward()?;
        sgd(&[&w1, &b1, &w2, &b2], 0.1)?;
    }
    let pred = forward()?;
    let final_loss = pred.sub(&y)?.powf(2.0).mean()?.item()?;
    assert!(final_loss < 1e-3, "loss {} → {final_loss}", first.unwrap());
    for (p, t) in pred.value().iter().zip([0.0, 1.0, 1.0, 0.0]) {
        assert!((p - t).abs() < 0.1, "prediction {p} for target {t}");
    }
    Ok(())
}

#[test]
fn bigram_language_model_learns_next_character() -> Result<(), MathError> {
    use rust_grad::loss::cross_entropy;
    use rust_grad::nn::{Embedding, Linear, Module};
    use rust_grad::optim::{AdamW, Optimizer};

    // Each character determines the next one: "rust" repeated.
    let text = "rustrustrustrustrust";
    let vocab: Vec<char> = {
        let mut v: Vec<char> = text.chars().collect();
        v.sort_unstable();
        v.dedup();
        v
    };
    let ids: Vec<usize> = text.chars().map(|c| vocab.iter().position(|&v| v == c).unwrap()).collect();
    let (inputs, targets) = (&ids[..ids.len() - 1], &ids[1..]);

    let mut rng = Rng::new(3);
    let emb = Embedding::<f32>::new(vocab.len(), 8, &mut rng)?;
    let head = Linear::<f32>::new(8, vocab.len(), true, &mut rng)?;
    let params: Vec<_> = emb.parameters().into_iter().chain(head.parameters()).collect();
    let mut opt = AdamW::new(params, 0.05)?;

    let mut first = None;
    let mut last = 0.0;
    for _ in 0..200 {
        let logits = head.forward(&emb.forward(inputs)?)?;
        let loss = cross_entropy(&logits, targets)?;
        last = loss.item()?;
        first.get_or_insert(last);
        loss.backward()?;
        opt.step()?;
        opt.zero_grad();
    }
    assert!(last < 0.05, "loss {} → {last}", first.unwrap());

    // greedy prediction after each character of "rust"
    let logits = head.forward(&emb.forward(&ids[..4])?)?;
    let next: String = logits.value().argmax_axis(1)?.into_iter().map(|i| vocab[i]).collect();
    assert_eq!(next, "ustr");
    Ok(())
}
