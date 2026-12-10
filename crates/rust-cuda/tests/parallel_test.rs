//! Data parallelism (`rust_cuda::DataParallel`, `train::train_data_parallel`, `rustgpt-gpu
//! --device 0,1`). With one GPU the replicas share it, which exercises the same streams,
//! staging buffers and sums. Without CUDA the tests print "skipped" and pass, unless
//! `RUST_CUDA_REQUIRED=1`.

use std::path::PathBuf;

use rust_cuda::train::{train_data_parallel, train_resumable};
use rust_cuda::{cli, DataParallel, Device, Error, GpuModel, MicroBatch};
use rust_gpt::checkpoint;
use rust_gpt::cli::Command;
use rust_gpt::dataset::{Batch, TokenDataset};
use rust_gpt::model::{Architecture, Gpt, GptConfig, NormPosition};
use rust_gpt::trainer::{OptimizerKind, StepLog, TrainConfig, TrainState};
use rust_grad::nn::Module;
use rust_math::Rng;

/// Devices 0 and 1, or device 0 twice on a machine with one GPU.
fn devices() -> Option<(Device, Device)> {
    match Device::new(0) {
        Ok(d) => {
            let other = if Device::count().unwrap() > 1 { Device::new(1).unwrap() } else { d.clone() };
            Some((d, other))
        }
        Err(Error::Unavailable(msg)) if std::env::var("RUST_CUDA_REQUIRED").as_deref() != Ok("1") => {
            eprintln!("skipped: {msg}");
            None
        }
        Err(e) => panic!("{e}"),
    }
}

fn model_config(dropout: f64) -> GptConfig {
    GptConfig { vocab_size: 24, block_size: 16, n_layer: 2, n_head: 2, n_embd: 32, dropout, norm: NormPosition::Pre, arch: Architecture::Llama, seed: 3, moe: None }
}

fn train_config(steps: usize, grad_accum: usize) -> TrainConfig {
    TrainConfig {
        steps,
        batch_size: 4,
        grad_accum,
        learning_rate: 3e-3,
        min_learning_rate: 3e-4,
        warmup_steps: 2,
        weight_decay: 0.01,
        grad_clip: Some(0.5),
        eval_interval: 3,
        eval_batches: 2,
        seed: 11,
        save_interval: None,
        optimizer: OptimizerKind::AdamW,
    }
}

/// A learnable sequence: mostly `t + 1 mod 24`, with random jumps.
fn data() -> (TokenDataset, TokenDataset) {
    let mut rng = Rng::new(5);
    let mut t = 0usize;
    let tokens: Vec<usize> = (0..4000)
        .map(|_| {
            t = if rng.next_u64().is_multiple_of(8) { (rng.next_u64() % 24) as usize } else { (t + 1) % 24 };
            t
        })
        .collect();
    TokenDataset::new(tokens).split(0.9).unwrap()
}

fn weights(gpu: &GpuModel) -> Vec<Vec<f32>> {
    gpu.parameters().iter().map(|p| p.download().unwrap()).collect()
}

fn gradients(gpu: &GpuModel) -> Vec<Vec<f32>> {
    gpu.gradients().iter().map(|p| p.download().unwrap()).collect()
}

fn micro(batches: &[(Batch, u64)]) -> Vec<MicroBatch<'_>> {
    batches.iter().map(|(b, seed)| MicroBatch { ids: &b.inputs, targets: &b.targets, batch: b.batch_size, seed: *seed }).collect()
}

#[test]
fn every_replica_gets_the_ordered_sum_of_all_gradients() {
    let Some((d0, d1)) = devices() else { return };
    let gpt = Gpt::<f32>::new(model_config(0.1)).unwrap();
    // three replicas fix the order of the sum: ((g0 + g1) + g2) on every device
    let mut dp = DataParallel::new(&[d0.clone(), d1, d0.clone()], &gpt).unwrap();
    assert_eq!(dp.len(), 3);
    dp.set_training(true);
    let (train, _) = data();
    let mut rng = Rng::new(9);
    let mut reference = GpuModel::new(&d0, &gpt).unwrap();
    for round in 0..2 {
        // two micro-batches per replica: replica k runs batches k and k + 3
        let batches: Vec<(Batch, u64)> = (0..6).map(|j| (train.random_batch(4, 16, &mut rng).unwrap(), 100 * round + j)).collect();
        dp.zero_grad().unwrap();
        let losses = dp.forward_backward(&micro(&batches), 0.25).unwrap();
        let mut expected_losses = vec![0.0; 6];
        let mut parts = Vec::new();
        for k in 0..3 {
            reference.zero_grad().unwrap();
            for j in [k, k + 3] {
                let (b, seed) = &batches[j];
                expected_losses[j] = reference.forward_backward(&b.inputs, &b.targets, 4, 0.25, *seed).unwrap();
            }
            parts.push(gradients(&reference));
        }
        assert_eq!(losses, expected_losses);
        let mut sum = parts[0].clone();
        for part in &parts[1..] {
            for (s, g) in sum.iter_mut().zip(part) {
                s.iter_mut().zip(g).for_each(|(a, b)| *a += b);
            }
        }
        for replica in dp.replicas() {
            assert_eq!(gradients(replica), sum, "round {round}");
        }
    }
}

/// `x` rounded to bf16 (to nearest, ties to even), as f32.
fn round_bf16(x: f32) -> f32 {
    rust_cuda::Bf16::from_f32(x).to_f32()
}

#[test]
fn bf16_gradients_are_the_ordered_sums_of_rounded_gradients() {
    let Some((d0, d1)) = devices() else { return };
    let gpt = Gpt::<f32>::new(model_config(0.1)).unwrap();
    let mut dp = DataParallel::new(&[d0.clone(), d1, d0.clone()], &gpt).unwrap();
    assert!(!dp.bf16_gradients());
    dp.set_bf16_gradients(true).unwrap();
    assert!(dp.bf16_gradients());
    dp.set_training(true);
    let (train, _) = data();
    let mut rng = Rng::new(9);
    let mut reference = GpuModel::new(&d0, &gpt).unwrap();
    for round in 0..2 {
        let batches: Vec<(Batch, u64)> = (0..6).map(|j| (train.random_batch(4, 16, &mut rng).unwrap(), 100 * round + j)).collect();
        dp.zero_grad().unwrap();
        dp.forward_backward(&micro(&batches), 0.25).unwrap();
        let mut parts = Vec::new();
        for k in 0..3 {
            reference.zero_grad().unwrap();
            for j in [k, k + 3] {
                let (b, seed) = &batches[j];
                reference.forward_backward(&b.inputs, &b.targets, 4, 0.25, *seed).unwrap();
            }
            parts.push(gradients(&reference));
        }
        // ((r(g0) + r(g1)) + r(g2)) on every replica
        let mut sum: Vec<Vec<f32>> = parts[0].iter().map(|g| g.iter().map(|&v| round_bf16(v)).collect()).collect();
        for part in &parts[1..] {
            for (s, g) in sum.iter_mut().zip(part) {
                s.iter_mut().zip(g).for_each(|(a, &b)| *a += round_bf16(b));
            }
        }
        for (k, replica) in dp.replicas().iter().enumerate() {
            assert_eq!(gradients(replica), sum, "round {round}, replica {k}");
        }
    }
    // and back to f32 sums
    dp.set_bf16_gradients(false).unwrap();
    let batches: Vec<(Batch, u64)> = (0..3).map(|j| (train.random_batch(4, 16, &mut rng).unwrap(), j)).collect();
    dp.zero_grad().unwrap();
    dp.forward_backward(&micro(&batches), 1.0).unwrap();
    let mut sum: Option<Vec<Vec<f32>>> = None;
    for (b, seed) in &batches {
        reference.zero_grad().unwrap();
        reference.forward_backward(&b.inputs, &b.targets, 4, 1.0, *seed).unwrap();
        let g = gradients(&reference);
        match &mut sum {
            None => sum = Some(g),
            Some(s) => s.iter_mut().zip(&g).for_each(|(s, g)| s.iter_mut().zip(g).for_each(|(a, b)| *a += b)),
        }
    }
    assert_eq!(gradients(&dp.replicas()[2]), sum.unwrap());
}

#[test]
fn shares_must_be_equal() {
    let Some((d0, d1)) = devices() else { return };
    let gpt = Gpt::<f32>::new(model_config(0.0)).unwrap();
    assert!(matches!(DataParallel::new(&[], &gpt), Err(Error::Config(_))));
    let mut dp = DataParallel::new(&[d0, d1], &gpt).unwrap();
    assert!(!dp.is_empty() && format!("{dp:?}").contains("DataParallel"));
    let (train, val) = data();
    let b = train.random_batch(4, 16, &mut Rng::new(1)).unwrap();
    let mb = MicroBatch { ids: &b.inputs, targets: &b.targets, batch: 4, seed: 0 };
    assert!(matches!(dp.forward_backward(&[mb; 3], 1.0), Err(Error::Config(_))));
    assert!(matches!(dp.forward_backward(&[], 1.0), Err(Error::Config(_))));
    let r = train_data_parallel(&mut dp, &train, Some(&val), &train_config(2, 3), None, |_| {}, |_, _| Ok(()));
    assert!(matches!(r, Err(Error::Config(_))));
    // a replica's own errors come through
    let bad = MicroBatch { ids: &b.inputs[1..], ..mb };
    assert!(matches!(dp.forward_backward(&[mb, bad], 1.0), Err(Error::Config(_))));
}

#[test]
fn two_gpus_train_like_one() {
    let Some((d0, d1)) = devices() else { return };
    let (train, val) = data();
    // without dropout the runs differ only in the order of the gradient sums
    let gpt = Gpt::<f32>::new(model_config(0.0)).unwrap();
    let config = train_config(6, 4);
    let mut one = GpuModel::new(&d0, &gpt).unwrap();
    let one_logs = train_resumable(&mut one, &train, Some(&val), &config, None, |_| {}, |_, _| Ok(())).unwrap();
    let mut dp = DataParallel::new(&[d0, d1], &gpt).unwrap();
    let dp_logs = train_data_parallel(&mut dp, &train, Some(&val), &config, None, |_| {}, |_, _| Ok(())).unwrap();
    assert_eq!(one_logs.len(), dp_logs.len());
    // the first step starts from the same weights: identical losses
    assert_eq!(one_logs[0].train_loss, dp_logs[0].train_loss);
    for (a, b) in one_logs.iter().zip(&dp_logs) {
        assert_eq!((a.step, a.learning_rate), (b.step, b.learning_rate));
        assert!((a.train_loss - b.train_loss).abs() < 1e-5, "{a:?} vs {b:?}");
        assert!((a.grad_norm - b.grad_norm).abs() < 1e-5 * a.grad_norm.max(1.0), "{a:?} vs {b:?}");
        assert!(a.val_loss.zip(b.val_loss).is_none_or(|(x, y)| (x - y).abs() < 1e-5), "{a:?} vs {b:?}");
    }
    assert!(one_logs[0].grad_norm > 0.5, "clipping was not exercised");
    let [r0, r1] = dp.replicas() else { panic!() };
    assert_eq!(weights(r0), weights(r1), "the replicas must stay identical");
    let worst = weights(&one).iter().zip(weights(r0)).flat_map(|(a, b)| a.iter().zip(b).map(|(x, y)| (x - y).abs()).collect::<Vec<_>>()).fold(0.0f32, f32::max);
    assert!(worst < 1e-5, "largest weight difference {worst}");
}

type Saved = (Vec<Vec<f32>>, TrainState<f32>);

/// Runs `config` on two replicas (from `resume`, if given) and returns the logs, the final
/// weights of both replicas, and the weights and state saved after step 3.
fn run(devices: &[Device], config: &TrainConfig, resume: Option<Saved>) -> (Vec<StepLog>, Vec<Vec<Vec<f32>>>, Option<Saved>) {
    let (train, val) = data();
    let gpt = Gpt::<f32>::new(model_config(0.1)).unwrap();
    let state = resume.map(|(w, s)| {
        for (p, w) in gpt.parameters().iter().zip(w) {
            let shape = p.value().shape().clone();
            p.set_value(rust_math::Tensor::new(shape, w).unwrap()).unwrap();
        }
        s
    });
    let mut dp = DataParallel::new(devices, &gpt).unwrap();
    let mut saved = None;
    let logs = train_data_parallel(&mut dp, &train, Some(&val), config, state, |_| {}, |m, s| {
        if s.step == 3 {
            saved = Some((weights(m), s.clone()));
        }
        Ok(())
    })
    .unwrap();
    (logs, dp.replicas().iter().map(weights).collect(), saved)
}

#[test]
fn data_parallel_training_resumes_bit_for_bit() {
    resumes_bit_for_bit(OptimizerKind::AdamW);
}

#[test]
fn data_parallel_muon_resumes_bit_for_bit() {
    resumes_bit_for_bit(OptimizerKind::Muon { momentum: 0.95 });
}

fn resumes_bit_for_bit(optimizer: OptimizerKind) {
    let Some((d0, d1)) = devices() else { return };
    let devices = [d0, d1];
    let config = TrainConfig { save_interval: Some(3), optimizer, ..train_config(7, 4) };
    let (full_logs, full_weights, state) = run(&devices, &config, None);
    assert_eq!(full_weights[0], full_weights[1]);
    let (at3, state) = state.expect("saved at step 3");
    let (again_logs, again_weights, _) = run(&devices, &config, None);
    assert_eq!(full_logs, again_logs);
    assert_eq!(full_weights, again_weights);
    let (rest_logs, rest_weights, _) = run(&devices, &config, Some((at3.clone(), state.clone())));
    assert_eq!(rest_logs[..], full_logs[3..]);
    assert_eq!(rest_weights, full_weights);
    // one GPU can continue the run (equal to rounding: the sums are ordered differently)
    let (one_logs, one_weights, _) = run(&devices[..1], &config, Some((at3, state)));
    for (a, b) in one_logs.iter().zip(&full_logs[3..]) {
        assert!((a.train_loss - b.train_loss).abs() < 1e-3, "{a:?} vs {b:?}");
    }
    let worst = one_weights[0].iter().zip(&full_weights[0]).flat_map(|(a, b)| a.iter().zip(b).map(|(x, y)| (x - y).abs()).collect::<Vec<_>>()).fold(0.0f32, f32::max);
    assert!(worst < 1e-3, "largest weight difference {worst}");
}

fn args(s: &str) -> Vec<String> {
    s.split_whitespace().map(String::from).collect()
}

fn temp_dir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("rustgpt-gpu-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

const TRAIN_FLAGS: &str = "--arch llama --block 16 --layers 2 --heads 2 --embd 128 --steps 6 --batch 4 --grad-accum 2 --warmup 2 --eval-interval 3 --log 1";

#[test]
fn command_line_trains_on_two_gpus_and_resumes_bit_for_bit() {
    let Some((d0, _)) = devices() else { return };
    if Device::count().unwrap() < 2 {
        eprintln!("skipped: one GPU (the command line does not take a GPU twice)");
        return;
    }
    let dir = temp_dir("dp-cli");
    let corpus = dir.join("corpus.txt");
    std::fs::write(&corpus, "абв гд ежз ий кл мн оп рст уф хцч шщ ".repeat(80)).unwrap();
    let full = dir.join("full");
    let mut out = Vec::new();
    let flags = format!("{TRAIN_FLAGS} --data {} --out {} --device 0,1", corpus.display(), full.display());
    cli::run(cli::parse(&args(&format!("train {flags}"))).unwrap(), &mut out).unwrap();
    let out = String::from_utf8(out).unwrap();
    assert!(out.contains(&format!("GPU: {} × 2", d0.info().name)) && out.contains("step     5"), "{out}");
    assert!(out.contains("gradients between GPUs: f32"), "{out}");
    let (finished, _) = checkpoint::load::<f32>(&full).unwrap();
    // with bf16 gradients the run trains too
    let mut out = Vec::new();
    let half = format!("{TRAIN_FLAGS} --data {} --out {} --device 0,1 --grad-exchange bf16", corpus.display(), dir.join("half").display());
    cli::run(cli::parse(&args(&format!("train {half}"))).unwrap(), &mut out).unwrap();
    let out = String::from_utf8(out).unwrap();
    assert!(out.contains("gradients between GPUs: bf16") && out.contains("step     5"), "{out}");

    // the same run stopped after step 3, then continued by the command line
    let part = dir.join("part");
    let Command::Train(a) = rust_gpt::cli::parse(&args(&format!("train {TRAIN_FLAGS} --data {} --out x", corpus.display()))).unwrap() else { panic!() };
    let text = rust_gpt::dataset::load_corpus(&corpus, "text").unwrap();
    let tokenizer = rust_gpt::cli::build_tokenizer(&text, a.tokenizer).unwrap();
    use rust_gpt::tokenizer::Tokenizer;
    let data = TokenDataset::new(tokenizer.encode(&text).unwrap());
    let gpt = Gpt::<f32>::new(GptConfig { vocab_size: tokenizer.vocab_size(), ..a.model }).unwrap();
    let mut dp = DataParallel::new(&[Device::new(0).unwrap(), Device::new(1).unwrap()], &gpt).unwrap();
    dp.set_bf16(d0.info().compute_capability.0 >= 8).unwrap(); // the command line's default
    let (train, val) = data.split(0.9).unwrap();
    let config = TrainConfig { save_interval: Some(3), ..a.train.clone() };
    let fingerprint = checkpoint::DataFingerprint::new(data.tokens());
    let stop = train_data_parallel(&mut dp, &train, Some(&val), &config, None, |_| {}, |m, s| {
        m.copy_to(&gpt)?;
        checkpoint::save_training(&part, &gpt, &tokenizer, &a.train, fingerprint, s)?;
        Err(Error::Config("stop".into()))
    });
    assert_eq!(stop.unwrap_err(), Error::Config("stop".into()));
    let mut out = Vec::new();
    let resume = format!("train --resume {} --data {} --device 0,1", part.display(), corpus.display());
    cli::run(cli::parse(&args(&resume)).unwrap(), &mut out).unwrap();
    assert!(String::from_utf8(out).unwrap().contains("resuming at step 3 of 6"));
    let (resumed, _) = checkpoint::load::<f32>(&part).unwrap();
    let w = |g: &Gpt<f32>| g.parameters().iter().map(|p| p.value().as_slice().to_vec()).collect::<Vec<_>>();
    assert_eq!(w(&resumed), w(&finished));
    // three GPUs cannot share this run's two micro-batches
    let r = cli::parse(&args(&format!("train {TRAIN_FLAGS} --data {} --out {} --device 0,1,2", corpus.display(), dir.join("x").display())));
    assert!(matches!(r, Err(Error::Gpt(rust_gpt::Error::Config(_)))));
    let _ = std::fs::remove_dir_all(&dir);
}
