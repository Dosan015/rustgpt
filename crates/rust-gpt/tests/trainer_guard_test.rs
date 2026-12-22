//! The trainer's guard against non-finite steps, and how gradient accumulation weights
//! masked micro-batches.

use rust_gpt::dataset::{TokenDataset, IGNORE};
use rust_gpt::model::{Architecture, Gpt, GptConfig, NormPosition};
use rust_gpt::trainer::{train_resumable, StepLog, TrainConfig, TrainState, MAX_NON_FINITE_STEPS};
use rust_gpt::Error;
use rust_grad::nn::Module;
use rust_grad::optim::{clip_grad_norm, OptimizerState};
use rust_math::{MathError, Rng, Tensor};

fn model_config(block_size: usize) -> GptConfig {
    GptConfig { vocab_size: 16, block_size, n_layer: 1, n_head: 2, n_embd: 8, dropout: 0.0, norm: NormPosition::Pre, arch: Architecture::Llama, seed: 3, moe: None }
}

fn bits<T: rust_math::Float>(gpt: &Gpt<T>) -> Vec<Vec<u64>> {
    gpt.parameters().iter().map(|p| p.value().as_slice().iter().map(|v| v.to_f64().to_bits()).collect()).collect()
}

/// NaN/±∞ gradients: `clip_grad_norm` refuses them, and the trainer skips such steps without
/// touching the parameters or AdamW's m/v, then stops after `MAX_NON_FINITE_STEPS` in a row
/// without handing out a training state for that end.
#[test]
fn non_finite_gradient_rejected() {
    // clip_grad_norm: an error, and the gradient is left as it was
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let p = rust_grad::Var::param(Tensor::new([3], vec![1.0f64, 2.0, 3.0]).unwrap());
        p.set_grad(Some(Tensor::new([3], vec![0.1, bad, 0.2]).unwrap())).unwrap();
        assert!(matches!(clip_grad_norm(std::slice::from_ref(&p), 1.0), Err(MathError::InvalidArgument { .. })), "{bad}");
        let g = p.grad().unwrap();
        assert_eq!(g.as_slice()[0], 0.1);
        assert_eq!(g.as_slice()[1].to_bits(), bad.to_bits());
        assert_eq!(p.value().as_slice(), &[1.0, 2.0, 3.0]);
    }

    let tokens: Vec<usize> = (0..400).map(|i| (i * 7 + i / 5) % 16).collect();
    let data = TokenDataset::new(tokens);
    for clip in [Some(1.0), None] {
        let gpt = Gpt::<f32>::new(model_config(8)).unwrap();
        let config = TrainConfig { steps: 40, batch_size: 2, learning_rate: 1e-2, warmup_steps: 0, grad_clip: clip, save_interval: Some(3), ..TrainConfig::default() };
        // three ordinary steps, then stop at the first save
        let mut saved: Option<TrainState<f32>> = None;
        let first = train_resumable(&gpt, &data, None, &config, None, |_| {}, |s| {
            saved = Some(s.clone());
            Err(Error::Data("stop here".into()))
        });
        assert!(matches!(first, Err(Error::Data(m)) if m == "stop here"));
        let state = saved.unwrap();
        let OptimizerState::AdamW(adam) = &state.optimizer else { panic!("AdamW expected") };
        assert_eq!(adam.steps, 3);
        assert!(adam.moments.iter().all(Option::is_some), "every parameter has m and v");

        // poison one output weight: every later loss is NaN
        let head = gpt.parameters().last().unwrap().clone();
        let mut w = head.value().as_slice().to_vec();
        w[5] = f32::NAN;
        head.set_value(Tensor::new(head.shape(), w).unwrap()).unwrap();
        let before = bits(&gpt);

        let config = TrainConfig { save_interval: Some(1), ..config };
        let mut logs: Vec<StepLog> = Vec::new();
        let mut states: Vec<TrainState<f32>> = Vec::new();
        let result = train_resumable(&gpt, &data, None, &config, Some(state.clone()), |l| logs.push(l.clone()), |s| {
            states.push(s.clone());
            Ok(())
        });
        let Err(Error::Data(msg)) = result else { panic!("{clip:?}: expected a data error, got {result:?}") };
        assert!(msg.contains("non-finite"), "{msg}");
        assert_eq!(logs.len(), MAX_NON_FINITE_STEPS, "{clip:?}");
        assert!(logs.iter().all(|l| l.skipped && !l.train_loss.is_finite()), "{clip:?}");
        assert_eq!(logs.iter().map(|l| l.step).collect::<Vec<_>>(), (3..3 + MAX_NON_FINITE_STEPS).collect::<Vec<_>>());
        // a state after each skipped step but the last: none for the stop itself
        assert_eq!(states.len(), MAX_NON_FINITE_STEPS - 1, "{clip:?}");
        for s in &states {
            assert_eq!(s.optimizer, state.optimizer, "{clip:?}: AdamW step count and m/v must not change");
        }
        assert_eq!(bits(&gpt), before, "{clip:?}: parameters must not change");
        assert!(gpt.parameters().iter().all(|p| p.grad().is_none_or(|g| g.iter().all(|&v| v == 0.0))), "{clip:?}: gradients cleared");
    }
}

/// With `grad_accum = 2`, one micro-batch holding 100 trained (unmasked) targets and the
/// other 10: the accumulated gradient is that of one batch of all 110 targets (every token
/// weighted 1/110). Averaging the micro-batch means instead would weigh the 10 targets 1/20
/// each and the 100 targets 1/200 (gradient norm 1.089 instead of 0.423 here).
#[test]
fn trainer_masked_accum_weighting() {
    let block = 128;
    let (a_kept, b_kept) = (100, 10);
    // windows A at 0 and B at block + 1, each block + 1 tokens long
    let tokens: Vec<usize> = (0..2 * (block + 1)).map(|i| (i * 7 + i * i / 11) % 16).collect();
    let mut mask = vec![false; tokens.len()];
    // a window starting at s trains the targets at s + 1 ..= s + block
    mask[1..=a_kept].fill(true);
    mask[block + 2..=block + 1 + b_kept].fill(true);
    let data = TokenDataset::with_mask(tokens, mask).unwrap().with_starts(vec![0, block + 1]).unwrap();

    // a seed whose two micro-batches are A and B (in some order), as the trainer draws them
    let seed = (0..100u64)
        .find(|&s| {
            let mut rng = Rng::new(s);
            let x = data.random_batch(1, block, &mut rng).unwrap();
            let y = data.random_batch(1, block, &mut rng).unwrap();
            x.inputs != y.inputs
        })
        .unwrap();
    let mut rng = Rng::new(seed);
    let micro = [data.random_batch(1, block, &mut rng).unwrap(), data.random_batch(1, block, &mut rng).unwrap()];
    let kept = |b: &rust_gpt::dataset::Batch| b.targets.iter().filter(|&&t| t != IGNORE).count();
    let mut counts = [kept(&micro[0]), kept(&micro[1])];
    counts.sort();
    assert_eq!(counts, [b_kept, a_kept]);

    let norm = |gpt: &Gpt<f64>| {
        gpt.parameters().iter().filter_map(|p| p.grad()).map(|g| g.iter().map(|v| v * v).sum::<f64>()).sum::<f64>().sqrt()
    };
    // reference: one batch of both windows, the mean over all 110 targets
    let one = Gpt::<f64>::new(model_config(block)).unwrap();
    let inputs = [micro[0].inputs.clone(), micro[1].inputs.clone()].concat();
    let targets = [micro[0].targets.clone(), micro[1].targets.clone()].concat();
    one.loss(&inputs, &targets, 2).unwrap().backward().unwrap();
    let per_token = norm(&one);
    // what averaging the micro-batch means gives
    let avg = Gpt::<f64>::new(model_config(block)).unwrap();
    for b in &micro {
        avg.loss(&b.inputs, &b.targets, 1).unwrap().scale(0.5).backward().unwrap();
    }
    let per_micro = norm(&avg);

    // the trainer: one step, no clipping, so the log holds the accumulated gradient's norm
    let gpt = Gpt::<f64>::new(model_config(block)).unwrap();
    let config = TrainConfig { steps: 1, batch_size: 1, grad_accum: 2, grad_clip: None, warmup_steps: 0, seed, ..TrainConfig::default() };
    let mut logs = Vec::new();
    train_resumable(&gpt, &data, None, &config, None, |l| logs.push(l.clone()), |_| Ok(())).unwrap();
    let trainer = logs[0].grad_norm;
    eprintln!("gradient norm: trainer {trainer:.9}, one 110-target batch {per_token:.9}, mean of micro-batch means {per_micro:.9}");
    assert!(
        (trainer - per_token).abs() <= 1e-9 * per_token,
        "grad_accum weights tokens unequally: trainer |g| {trainer:.9} vs one batch of 110 targets {per_token:.9} \
         (mean of micro-batch means {per_micro:.9})"
    );
}

/// With the same number of trained targets in every micro-batch (here: no mask) the
/// token-weighted accumulation is the old plain averaging bit for bit: an independent copy of
/// the old loop (each micro-batch's loss back-propagated with seed 1 / grad_accum) gives the
/// same weights and logs.
#[test]
fn equal_counts_keep_plain_averaging_bits() {
    use rust_grad::optim::{AdamW, Optimizer};
    let tokens: Vec<usize> = (0..600).map(|i| (i * 7 + i * i / 11) % 16).collect();
    let data = TokenDataset::new(tokens);
    for (grad_accum, clip) in [(2, Some(0.5)), (3, None), (1, Some(1.0))] {
        let config = TrainConfig { steps: 4, batch_size: 2, grad_accum, learning_rate: 1e-2, warmup_steps: 1, grad_clip: clip, seed: 7, ..TrainConfig::default() };
        let new = Gpt::<f32>::new(model_config(8)).unwrap();
        let logs = train_resumable(&new, &data, None, &config, None, |_| {}, |_| Ok(())).unwrap();

        let old = Gpt::<f32>::new(model_config(8)).unwrap();
        let params = old.parameters();
        let mut opt = AdamW::new(params.clone(), config.learning_rate as f32).unwrap().with_weight_decay(config.weight_decay as f32).unwrap();
        let mut rng = Rng::new(config.seed);
        for (step, log) in logs.iter().enumerate() {
            opt.set_learning_rate(config.learning_rate_at(step) as f32).unwrap();
            let mut loss_sum = 0.0;
            for _ in 0..grad_accum {
                let b = data.random_batch(config.batch_size, 8, &mut rng).unwrap();
                let loss = old.loss(&b.inputs, &b.targets, b.batch_size).unwrap();
                if grad_accum == 1 {
                    loss.backward().unwrap();
                } else {
                    loss.backward_with(Tensor::filled(loss.shape(), (1.0 / grad_accum as f64) as f32).unwrap()).unwrap();
                }
                loss_sum += f64::from(loss.item().unwrap());
            }
            assert_eq!(log.train_loss.to_bits(), (loss_sum / grad_accum as f64).to_bits(), "accum {grad_accum} step {step}: loss");
            if let Some(c) = clip {
                assert_eq!(log.grad_norm.to_bits(), f64::from(clip_grad_norm(&params, c as f32).unwrap()).to_bits(), "accum {grad_accum} step {step}: norm");
            }
            opt.step().unwrap();
            opt.zero_grad();
        }
        assert_eq!(bits(&new), bits(&old), "accum {grad_accum}: weights");
    }
}
