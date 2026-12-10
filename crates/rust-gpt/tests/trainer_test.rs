use rust_gpt::dataset::TokenDataset;
use rust_gpt::model::{Architecture, Gpt, GptConfig};
use rust_gpt::trainer::{evaluate, orthogonal_parameters, train, OptimizerKind, TrainConfig};
use rust_grad::nn::Module;
use rust_gpt::Error;
use rust_math::Rng;

#[test]
fn learning_rate_schedule() {
    let c = TrainConfig { steps: 110, warmup_steps: 10, learning_rate: 1.0, min_learning_rate: 0.1, ..TrainConfig::default() };
    assert!((c.learning_rate_at(0) - 0.1).abs() < 1e-12, "warm-up starts at lr/warmup");
    assert!((c.learning_rate_at(9) - 1.0).abs() < 1e-12, "peak at the end of warm-up");
    assert!((c.learning_rate_at(10) - 1.0).abs() < 1e-12);
    assert!((c.learning_rate_at(60) - 0.55).abs() < 1e-12, "halfway: midpoint");
    assert!((c.learning_rate_at(110) - 0.1).abs() < 1e-12, "ends at min");
    assert!((c.learning_rate_at(500) - 0.1).abs() < 1e-12, "clamped after the end");
    let lrs: Vec<f64> = (10..110).map(|s| c.learning_rate_at(s)).collect();
    assert!(lrs.windows(2).all(|w| w[1] <= w[0]), "monotone decay");
    let no_warmup = TrainConfig { warmup_steps: 0, steps: 1, ..c };
    assert!((no_warmup.learning_rate_at(0) - 1.0).abs() < 1e-12);
}

#[test]
fn config_validation() {
    let ok = TrainConfig::default();
    assert!(ok.validate().is_ok());
    for bad in [
        TrainConfig { steps: 0, ..ok.clone() },
        TrainConfig { batch_size: 0, ..ok.clone() },
        TrainConfig { grad_accum: 0, ..ok.clone() },
        TrainConfig { eval_interval: 0, ..ok.clone() },
        TrainConfig { eval_batches: 0, ..ok.clone() },
        TrainConfig { learning_rate: -1.0, ..ok.clone() },
        TrainConfig { min_learning_rate: 1.0, learning_rate: 0.1, ..ok.clone() },
        TrainConfig { weight_decay: f64::NAN, ..ok.clone() },
        TrainConfig { grad_clip: Some(0.0), ..ok.clone() },
        TrainConfig { optimizer: OptimizerKind::Muon { momentum: 1.0 }, ..ok.clone() },
        TrainConfig { optimizer: OptimizerKind::Muon { momentum: f64::NAN }, ..ok.clone() },
    ] {
        assert!(matches!(bad.validate(), Err(Error::Config(_))), "{bad:?}");
    }
}

#[test]
fn training_reduces_loss_with_logs() {
    // a cyclic sequence: every next token is determined by the current one
    let data = TokenDataset::new((0..400).map(|i| i % 7).collect());
    let (tr, val) = data.split(0.8).unwrap();
    let gpt = Gpt::<f32>::new(GptConfig { dropout: 0.1, ..GptConfig::tiny(7, 8) }).unwrap();
    let config = TrainConfig {
        steps: 60,
        batch_size: 8,
        learning_rate: 1e-2,
        min_learning_rate: 1e-3,
        warmup_steps: 5,
        eval_interval: 20,
        eval_batches: 2,
        grad_clip: Some(1.0),
        ..TrainConfig::default()
    };
    let mut seen = 0;
    let logs = train(&gpt, &tr, Some(&val), &config, |_| seen += 1).unwrap();
    assert_eq!((logs.len(), seen), (60, 60));
    let evals: Vec<usize> = logs.iter().filter(|l| l.val_loss.is_some()).map(|l| l.step).collect();
    assert_eq!(evals, [19, 39, 59]);
    assert!(logs.iter().all(|l| l.grad_norm.is_finite() && l.grad_norm > 0.0));
    assert!((logs[0].learning_rate - config.learning_rate_at(0)).abs() < 1e-12);
    let (first, last) = (logs[0].train_loss, logs[59].train_loss);
    assert!(last < first / 4.0, "loss {first} → {last}");
    assert!(logs[59].val_loss.unwrap() < 0.5);
    assert!(gpt.is_training());

    // without clipping or validation
    let no_clip = TrainConfig { grad_clip: None, steps: 3, ..config };
    let logs = train(&gpt, &tr, None, &no_clip, |_| {}).unwrap();
    assert!(logs.iter().all(|l| l.val_loss.is_none() && l.grad_norm > 0.0));
}

#[test]
fn evaluate_restores_mode_and_reports_errors() {
    let gpt = Gpt::<f32>::new(GptConfig::tiny(5, 4)).unwrap();
    let data = TokenDataset::new((0..50).map(|i| i % 5).collect());
    let loss = evaluate(&gpt, &data, 2, 3, &mut Rng::new(0)).unwrap();
    assert!(loss > 0.0 && loss.is_finite());
    assert!(gpt.is_training());
    let short = TokenDataset::new(vec![1, 2]);
    assert!(matches!(evaluate(&gpt, &short, 2, 1, &mut Rng::new(0)), Err(Error::Data(_))));
    assert!(gpt.is_training());
    assert!(matches!(train(&gpt, &short, None, &TrainConfig::default(), |_| {}), Err(Error::Data(_))));
    assert!(matches!(train(&gpt, &data, None, &TrainConfig { steps: 0, ..TrainConfig::default() }, |_| {}), Err(Error::Config(_))));
}

#[test]
fn gradient_accumulation_matches_one_large_batch() {
    use rust_grad::nn::Module;
    // `random_batch` draws its windows one after another, so 3 batches of 2 hold the same
    // sequences as one batch of 6; only the rounding of the sums differs (f64, no dropout)
    let data = TokenDataset::new((0..300).map(|i| (i * i + i / 5) % 7).collect());
    let config = TrainConfig { steps: 4, batch_size: 6, warmup_steps: 1, eval_interval: 100, ..TrainConfig::default() };
    let accumulated = TrainConfig { batch_size: 2, grad_accum: 3, ..config.clone() };
    let run = |c: &TrainConfig| {
        let gpt = Gpt::<f64>::new(GptConfig { dropout: 0.0, ..GptConfig::tiny(7, 8) }).unwrap();
        let logs = train(&gpt, &data, None, c, |_| {}).unwrap();
        let weights: Vec<f64> = gpt.parameters().iter().flat_map(|p| p.value().iter().copied().collect::<Vec<_>>()).collect();
        (logs, weights)
    };
    let (big, w_big) = run(&config);
    let (acc, w_acc) = run(&accumulated);
    for (a, b) in big.iter().zip(&acc) {
        assert!((a.train_loss - b.train_loss).abs() < 1e-12, "loss {} vs {}", a.train_loss, b.train_loss);
        assert!((a.grad_norm - b.grad_norm).abs() < 1e-12 * a.grad_norm.max(1.0), "norm {} vs {}", a.grad_norm, b.grad_norm);
    }
    let diff = w_big.iter().zip(&w_acc).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
    assert!(diff < 1e-12, "weights differ by {diff}");
    // and it is not a no-op: a single batch of 2 trains differently
    let (_, w_small) = run(&TrainConfig { batch_size: 2, ..config });
    assert!(w_small.iter().zip(&w_big).any(|(a, b)| (a - b).abs() > 1e-6));
}

#[test]
fn muon_orthogonalises_the_block_matrices() {
    for (arch, embeddings) in [(Architecture::Gpt2, 2), (Architecture::Llama, 1)] {
        let config = GptConfig { arch, ..GptConfig::tiny(7, 8) };
        let gpt = Gpt::<f32>::new(config.clone()).unwrap();
        let shapes: Vec<Vec<usize>> = gpt.parameters().iter().map(|p| p.shape().dims()).collect();
        let mask = orthogonal_parameters(&config, &shapes);
        // embeddings and lm_head (the last matrix) stay with AdamW
        assert!(mask[..embeddings].iter().all(|&m| !m), "{arch:?}");
        let last = shapes.iter().rposition(|s| s.len() == 2).unwrap();
        assert!(!mask[last]);
        assert_eq!(shapes[last], [32, 7], "lm_head");
        let picked: Vec<&Vec<usize>> = shapes.iter().zip(&mask).filter(|(_, m)| **m).map(|(s, _)| s).collect();
        // per layer: q, k, v, the attention projection and two (GPT-2) or three (SwiGLU) MLP matrices
        let per_layer = if arch == Architecture::Gpt2 { 6 } else { 7 };
        assert_eq!(picked.len(), 2 * per_layer, "{arch:?}");
        assert!(picked.iter().all(|s| s.len() == 2));
    }
}

#[test]
fn muon_training_reduces_loss() {
    let data = TokenDataset::new((0..400).map(|i| i % 7).collect());
    let (tr, val) = data.split(0.8).unwrap();
    for arch in [Architecture::Gpt2, Architecture::Llama] {
        let gpt = Gpt::<f32>::new(GptConfig { arch, ..GptConfig::tiny(7, 8) }).unwrap();
        let config = TrainConfig {
            steps: 60,
            batch_size: 8,
            learning_rate: 1e-2,
            min_learning_rate: 1e-3,
            warmup_steps: 5,
            eval_interval: 60,
            eval_batches: 2,
            optimizer: OptimizerKind::Muon { momentum: 0.95 },
            ..TrainConfig::default()
        };
        let logs = train(&gpt, &tr, Some(&val), &config, |_| {}).unwrap();
        let (first, last) = (logs[0].train_loss, logs[59].train_loss);
        assert!(last < first / 4.0, "{arch:?}: loss {first} → {last}");
        assert!(logs[59].val_loss.unwrap() < 0.5, "{arch:?}");
    }
}
