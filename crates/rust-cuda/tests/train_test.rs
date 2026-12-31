//! GPU training (`rust_cuda::train`) against the CPU trainer, bit-identical resumption, and
//! the `rustgpt-gpu` command line. Without CUDA the GPU tests print "skipped" and pass,
//! unless `RUST_CUDA_REQUIRED=1`.

use std::path::PathBuf;

use rust_cuda::train::{dropout_count, train_resumable, train_resumable_until, GpuAdamW, GpuMuon};
use rust_cuda::{cli, Device, Error, GpuModel};
use rust_gpt::checkpoint;
use rust_gpt::cli::Command;
use rust_gpt::dataset::TokenDataset;
use rust_gpt::model::{Architecture, Gpt, GptConfig, MoeConfig, NormPosition};
use rust_gpt::trainer::{self, OptimizerKind, StepLog, TrainConfig, TrainState};
use rust_grad::optim::OptimizerState;
use rust_grad::nn::Module;
use rust_math::Rng;

fn device() -> Option<Device> {
    match Device::new(0) {
        Ok(d) => Some(d),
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

fn train_config(steps: usize, clip: Option<f64>) -> TrainConfig {
    TrainConfig {
        steps,
        batch_size: 4,
        grad_accum: 2,
        learning_rate: 3e-3,
        min_learning_rate: 3e-4,
        warmup_steps: 2,
        weight_decay: 0.01,
        grad_clip: clip,
        eval_interval: 3,
        eval_batches: 2,
        seed: 11,
        save_interval: None,
        optimizer: OptimizerKind::AdamW,
    }
}

const MUON: OptimizerKind = OptimizerKind::Muon { momentum: 0.95 };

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

fn cpu_weights(gpt: &Gpt<f32>) -> Vec<Vec<f32>> {
    gpt.parameters().iter().map(|p| p.value().as_slice().to_vec()).collect()
}

/// Trains the same model with `config` on the CPU and the GPU (f32, no dropout) and checks
/// that the logs and weights agree to `tolerance`.
fn follows_the_cpu_trainer(dev: &Device, config: &TrainConfig, tolerance: f32) {
    follows_the_cpu_trainer_with(dev, model_config(0.0), config, tolerance);
}

fn follows_the_cpu_trainer_with(dev: &Device, model: GptConfig, config: &TrainConfig, tolerance: f32) {
    let (train, val) = data();
    let cpu = Gpt::<f32>::new(model).unwrap();
    let mut gpu = GpuModel::new(dev, &cpu).unwrap();
    let cpu_logs = trainer::train(&cpu, &train, Some(&val), config, |_| {}).unwrap();
    let gpu_logs = train_resumable(&mut gpu, &train, Some(&val), config, None, |_| {}, |_, _| Ok(())).unwrap();
    assert_eq!(cpu_logs.len(), gpu_logs.len());
    for (c, g) in cpu_logs.iter().zip(&gpu_logs) {
        assert_eq!((c.step, c.learning_rate, c.expert_imbalance), (g.step, g.learning_rate, g.expert_imbalance));
        assert!((c.train_loss - g.train_loss).abs() < 1e-4, "{c:?} vs {g:?}");
        assert!((c.grad_norm - g.grad_norm).abs() < 1e-4 * c.grad_norm.max(1.0), "{c:?} vs {g:?}");
        assert_eq!(c.val_loss.is_some(), g.val_loss.is_some());
        if let (Some(a), Some(b)) = (c.val_loss, g.val_loss) {
            assert!((a - b).abs() < 1e-4, "{c:?} vs {g:?}");
        }
    }
    assert!(gpu_logs[0].grad_norm > 0.5, "clipping was not exercised");
    let mut worst: f32 = 0.0;
    for (c, g) in cpu_weights(&cpu).iter().zip(weights(&gpu)) {
        for (a, b) in c.iter().zip(g) {
            worst = worst.max((a - b).abs());
        }
    }
    assert!(worst < tolerance, "largest weight difference {worst}");
    assert_eq!(cpu.expert_biases(), gpu.expert_biases());
}

#[test]
fn gpu_training_follows_the_cpu_trainer() {
    let Some(dev) = device() else { return };
    // without dropout the two runs differ only by rounding; clipping is active (max 0.5).
    // Six AdamW steps move a weight by at most ~6 · lr; rounding must stay far below
    follows_the_cpu_trainer(&dev, &train_config(6, Some(0.5)), 1e-4);
}

#[test]
fn gpu_muon_follows_the_cpu_trainer() {
    let Some(dev) = device() else { return };
    // Newton–Schulz runs as f32 GEMMs on both sides, in different orders
    follows_the_cpu_trainer(&dev, &TrainConfig { optimizer: MUON, ..train_config(6, Some(0.5)) }, 2e-4);
}

#[test]
fn gpu_training_learns() {
    let Some(dev) = device() else { return };
    let (train, val) = data();
    let config = TrainConfig { steps: 60, eval_interval: 60, ..train_config(60, Some(1.0)) };
    let mut gpu = GpuModel::new(&dev, &Gpt::<f32>::new(model_config(0.1)).unwrap()).unwrap();
    let logs = train_resumable(&mut gpu, &train, Some(&val), &config, None, |_| {}, |_, _| Ok(())).unwrap();
    let val = logs.last().unwrap().val_loss.unwrap();
    // ln 24 = 3.18 at the start; the sequence is 7/8 predictable
    assert!(logs[0].train_loss > 2.8 && val < 1.5, "first {} final val {val}", logs[0].train_loss);
}

fn moe_config(dropout: f64) -> GptConfig {
    GptConfig { moe: Some(MoeConfig { experts: 4, top_k: 2, hidden: 32, aux_weight: 0.01, bias_rate: 0.0, shared: 0 }), ..model_config(dropout) }
}

/// The loss-free balancing (A3.5) instead of the balancing loss.
fn biased_moe_config(dropout: f64) -> GptConfig {
    GptConfig { moe: Some(MoeConfig { experts: 4, top_k: 2, hidden: 32, aux_weight: 0.0, bias_rate: 0.02, shared: 0 }), ..model_config(dropout) }
}

/// A mixture of experts (stage A3.2) trains on the GPU as on the CPU, with AdamW and Muon
/// (every expert gets tokens in every micro-batch here: the CPU skips the update of an expert
/// without tokens, the GPU applies a zero gradient).
#[test]
fn gpu_moe_training_follows_the_cpu_trainer() {
    let Some(dev) = device() else { return };
    follows_the_cpu_trainer_with(&dev, moe_config(0.0), &train_config(6, Some(0.5)), 1e-4);
    follows_the_cpu_trainer_with(&dev, moe_config(0.0), &TrainConfig { optimizer: MUON, ..train_config(6, Some(0.5)) }, 2e-4);
    // the routing biases move as on the CPU (the same loads, so the same biases)
    follows_the_cpu_trainer_with(&dev, biased_moe_config(0.0), &train_config(6, Some(0.5)), 1e-4);
    // a shared expert (A3.5 step 3), with AdamW and Muon (its matrices are Muon's too)
    let shared = GptConfig { moe: moe_config(0.0).moe.map(|m| MoeConfig { shared: 24, ..m }), ..moe_config(0.0) };
    follows_the_cpu_trainer_with(&dev, shared.clone(), &train_config(6, Some(0.5)), 1e-4);
    follows_the_cpu_trainer_with(&dev, shared, &TrainConfig { optimizer: MUON, ..train_config(6, Some(0.5)) }, 2e-4);
}

/// Weights, routing biases and training state saved mid-run.
type SavedWithBiases = (Vec<Vec<f32>>, Vec<Vec<f32>>, TrainState<f32>);

/// With the loss-free balancing the biases move every step and a resumed run (weights,
/// biases and state saved at step 3) continues bit for bit.
#[test]
fn gpu_moe_bias_training_resumes_bit_for_bit() {
    let Some(dev) = device() else { return };
    let (train, val) = data();
    let config = TrainConfig { save_interval: Some(3), ..train_config(7, Some(0.5)) };
    let run = |resume: Option<SavedWithBiases>| {
        let mut gpu = GpuModel::new(&dev, &Gpt::<f32>::new(biased_moe_config(0.1)).unwrap()).unwrap();
        let state = resume.map(|(w, b, s)| {
            for (i, w) in w.iter().enumerate() {
                gpu.set_parameter(i, w).unwrap();
            }
            gpu.set_expert_biases(&b).unwrap();
            s
        });
        let mut saved = None;
        let logs = train_resumable(&mut gpu, &train, Some(&val), &config, state, |_| {}, |m, s| {
            if s.step == 3 {
                saved = Some((weights(m), m.expert_biases().to_vec(), s.clone()));
            }
            Ok(())
        })
        .unwrap();
        (logs, weights(&gpu), gpu.expert_biases().to_vec(), saved)
    };
    let (full_logs, full_weights, full_biases, saved) = run(None);
    assert!(full_logs.iter().all(|l| l.expert_imbalance.is_some()));
    assert!(full_biases.iter().flatten().any(|&b| b != 0.0), "the biases moved");
    let (rest_logs, rest_weights, rest_biases, _) = run(Some(saved.expect("saved at step 3")));
    assert_eq!(full_logs[3..], rest_logs[..]);
    assert_eq!(full_weights, rest_weights);
    assert_eq!(full_biases, rest_biases);
}

#[test]
fn gpu_moe_training_learns_and_resumes_bit_for_bit() {
    let Some(dev) = device() else { return };
    let (train, val) = data();
    let config = TrainConfig { steps: 60, eval_interval: 60, ..train_config(60, Some(1.0)) };
    let mut gpu = GpuModel::new(&dev, &Gpt::<f32>::new(moe_config(0.1)).unwrap()).unwrap();
    let logs = train_resumable(&mut gpu, &train, Some(&val), &config, None, |_| {}, |_, _| Ok(())).unwrap();
    let final_val = logs.last().unwrap().val_loss.unwrap();
    assert!(logs[0].train_loss > 2.8 && final_val < 1.5, "first {} final val {final_val}", logs[0].train_loss);
    let config = TrainConfig { save_interval: Some(3), ..train_config(7, Some(0.5)) };
    let (full_logs, full_weights, state) = run_with(&dev, moe_config(0.1), &config, None);
    let (rest_logs, rest_weights, _) = run_with(&dev, moe_config(0.1), &config, Some(state.expect("saved at step 3")));
    assert_eq!(full_logs[3..], rest_logs[..]);
    assert_eq!(full_weights, rest_weights);
}

type Saved = (Vec<Vec<f32>>, TrainState<f32>);

/// Runs `config` (from `resume`, if given) and returns the logs, the final weights, and
/// the weights and state saved after step 3.
fn run(dev: &Device, config: &TrainConfig, resume: Option<Saved>) -> (Vec<StepLog>, Vec<Vec<f32>>, Option<Saved>) {
    run_with(dev, model_config(0.1), config, resume)
}

fn run_with(dev: &Device, model: GptConfig, config: &TrainConfig, resume: Option<Saved>) -> (Vec<StepLog>, Vec<Vec<f32>>, Option<Saved>) {
    let (train, val) = data();
    let mut gpu = GpuModel::new(dev, &Gpt::<f32>::new(model).unwrap()).unwrap();
    let state = resume.map(|(w, s)| {
        for (i, w) in w.iter().enumerate() {
            gpu.set_parameter(i, w).unwrap();
        }
        s
    });
    let mut saved = None;
    let logs = train_resumable(&mut gpu, &train, Some(&val), config, state, |_| {}, |m, s| {
        if s.step == 3 {
            saved = Some((weights(m), s.clone()));
        }
        Ok(())
    })
    .unwrap();
    (logs, weights(&gpu), saved)
}

#[test]
fn resumed_gpu_training_is_bit_identical() {
    let Some(dev) = device() else { return };
    let config = TrainConfig { save_interval: Some(3), ..train_config(7, Some(0.5)) };
    let (full_logs, full_weights, state) = run(&dev, &config, None);
    let (at3, state) = state.expect("saved at step 3");
    assert_eq!(state.step, 3);
    assert_eq!(state.dropout.len(), dropout_count(&model_config(0.1)));
    assert_eq!(state.optimizer.steps(), 3);
    // the same run again is bit-identical (deterministic kernels, dropout included)
    let (again_logs, again_weights, _) = run(&dev, &config, None);
    assert_eq!(full_logs, again_logs);
    assert_eq!(full_weights, again_weights);
    let (rest_logs, rest_weights, _) = run(&dev, &config, Some((at3, state)));
    assert_eq!(rest_logs[..], full_logs[3..]);
    assert_eq!(rest_weights, full_weights);
}

#[test]
fn an_early_stop_saves_the_state_and_resumes_bit_identically() {
    let Some(dev) = device() else { return };
    let config = train_config(7, Some(0.5));
    let (full_logs, full_weights, none) = run(&dev, &config, None);
    assert!(none.is_none(), "no save interval: nothing saved");
    let (train, val) = data();
    let mut gpu = GpuModel::new(&dev, &Gpt::<f32>::new(model_config(0.1)).unwrap()).unwrap();
    let (mut asked, mut saved) = (0, None);
    let logs = train_resumable_until(&mut gpu, &train, Some(&val), &config, None, |_| {}, |m, s| {
        saved = Some((weights(m), s.clone()));
        Ok(())
    }, || {
        asked += 1;
        asked == 3
    })
    .unwrap();
    assert_eq!(logs[..], full_logs[..3]);
    let (at3, state) = saved.expect("saved when stopping");
    assert_eq!(state.step, 3);
    let (rest_logs, rest_weights, _) = run(&dev, &config, Some((at3, state)));
    assert_eq!(rest_logs[..], full_logs[3..]);
    assert_eq!(rest_weights, full_weights);
    // the last step is not asked about: the run completes
    let mut asked = 0;
    let mut gpu = GpuModel::new(&dev, &Gpt::<f32>::new(model_config(0.1)).unwrap()).unwrap();
    let logs = train_resumable_until(&mut gpu, &train, Some(&val), &config, None, |_| {}, |_, _| Ok(()), || {
        asked += 1;
        false
    })
    .unwrap();
    assert_eq!((logs.len(), asked), (7, 6));
}

#[test]
fn resumed_gpu_muon_training_is_bit_identical() {
    let Some(dev) = device() else { return };
    let config = TrainConfig { save_interval: Some(3), optimizer: MUON, ..train_config(7, Some(0.5)) };
    let (full_logs, full_weights, state) = run(&dev, &config, None);
    let (at3, state) = state.expect("saved at step 3");
    assert!(matches!(&state.optimizer, OptimizerState::Muon(s) if s.steps == 3));
    let (again_logs, again_weights, _) = run(&dev, &config, None);
    assert_eq!((full_logs.clone(), full_weights.clone()), (again_logs, again_weights));
    let (rest_logs, rest_weights, _) = run(&dev, &config, Some((at3.clone(), state.clone())));
    assert_eq!(rest_logs[..], full_logs[3..]);
    assert_eq!(rest_weights, full_weights);
    // an AdamW run cannot take a Muon state
    let adamw = TrainConfig { save_interval: Some(3), ..train_config(7, Some(0.5)) };
    let (train, val) = data();
    let mut gpu = GpuModel::new(&dev, &Gpt::<f32>::new(model_config(0.1)).unwrap()).unwrap();
    let r = train_resumable(&mut gpu, &train, Some(&val), &adamw, Some(state), |_| {}, |_, _| Ok(()));
    assert!(matches!(r, Err(Error::Config(_))));
}

#[test]
fn gpu_muon_learns_and_its_state_round_trips() {
    let Some(dev) = device() else { return };
    let (train, val) = data();
    let config = TrainConfig { steps: 60, eval_interval: 60, optimizer: MUON, ..train_config(60, Some(1.0)) };
    let mut gpu = GpuModel::new(&dev, &Gpt::<f32>::new(model_config(0.1)).unwrap()).unwrap();
    let logs = train_resumable(&mut gpu, &train, Some(&val), &config, None, |_| {}, |_, _| Ok(())).unwrap();
    let val = logs.last().unwrap().val_loss.unwrap();
    assert!(logs[0].train_loss > 2.8 && val < 1.5, "first {} final val {val}", logs[0].train_loss);

    let b = train.random_batch(4, 16, &mut Rng::new(1)).unwrap();
    gpu.forward_backward(&b.inputs, &b.targets, 4, 1.0, 0).unwrap();
    let mut opt = GpuMuon::new(&gpu, 0.9).unwrap();
    // 2 layers × 7 matrices (q, k, v, o, gate, up, down)
    assert_eq!(opt.orthogonal().iter().filter(|&&m| m).count(), 14);
    opt.step(&mut gpu, 1e-3, 0.01).unwrap();
    let state = opt.state(&gpu).unwrap();
    assert_eq!(state.steps, 1);
    assert!(state.momentum.iter().zip(&state.moments).all(|(b, m)| b.is_some() != m.is_some()));
    let back = GpuMuon::from_state(&gpu, 0.9, &state).unwrap();
    assert_eq!(back.state(&gpu).unwrap(), state);
    let mut short = state.clone();
    short.momentum.pop();
    assert!(matches!(GpuMuon::from_state(&gpu, 0.9, &short), Err(Error::Config(_))));
    let mut swapped = state.clone();
    let i = swapped.momentum.iter().position(Option::is_some).unwrap();
    swapped.moments[i] = swapped.moments.iter().flatten().next().cloned();
    assert!(matches!(GpuMuon::from_state(&gpu, 0.9, &swapped), Err(Error::Config(_))));
    assert!(matches!(GpuMuon::new(&gpu, 1.0), Err(Error::Config(_))));
}

#[test]
fn optimizer_state_round_trips_and_rejects_misfits() {
    let Some(dev) = device() else { return };
    let mut gpu = GpuModel::new(&dev, &Gpt::<f32>::new(model_config(0.0)).unwrap()).unwrap();
    let (train, _) = data();
    let b = train.random_batch(4, 16, &mut Rng::new(1)).unwrap();
    gpu.forward_backward(&b.inputs, &b.targets, 4, 1.0, 0).unwrap();
    let mut opt = GpuAdamW::new(&gpu).unwrap();
    opt.step(&mut gpu, 1e-3, 0.01).unwrap();
    let state = opt.state(&gpu).unwrap();
    assert_eq!(state.steps, 1);
    assert!(state.moments.iter().all(|m| m.as_ref().is_some_and(|(m, _)| m.as_slice().iter().any(|&x| x != 0.0))));
    let back = GpuAdamW::from_state(&gpu, &state).unwrap();
    assert_eq!(back.state(&gpu).unwrap(), state);
    let mut short = state.clone();
    short.moments.pop();
    assert!(matches!(GpuAdamW::from_state(&gpu, &short), Err(Error::Config(_))));
    let mut negative = state.clone();
    negative.steps = -1;
    assert!(matches!(GpuAdamW::from_state(&gpu, &negative), Err(Error::Config(_))));
    let mut swapped = state;
    swapped.moments.swap(0, 1);
    assert!(matches!(GpuAdamW::from_state(&gpu, &swapped), Err(Error::Config(_))));
    // a complete or misfitting training state
    let config = train_config(3, None);
    let (train, val) = data();
    let done = TrainState { step: 3, rng: Rng::new(0).state(), optimizer: OptimizerState::AdamW(opt.state(&gpu).unwrap()), dropout: vec![Rng::new(0).state(); 5] };
    let r = train_resumable(&mut gpu, &train, Some(&val), &config, Some(done.clone()), |_| {}, |_, _| Ok(()));
    assert!(matches!(r, Err(Error::Config(_))));
    let misfit = TrainState { step: 1, dropout: vec![Rng::new(0).state(); 4], ..done };
    let r = train_resumable(&mut gpu, &train, Some(&val), &config, Some(misfit), |_| {}, |_, _| Ok(()));
    assert!(matches!(r, Err(Error::Config(_))));
}

fn args(s: &str) -> Vec<String> {
    s.split_whitespace().map(String::from).collect()
}

#[test]
fn parses_the_command_line() {
    // a mixture of experts trains on the GPU too (stage A3.2)
    let Command::Train(t) = cli::parse(&args("train --data d.txt --arch llama --experts 4")).unwrap().command else { panic!() };
    assert_eq!(t.model.moe.map(|m| m.experts), Some(4));
    let inv = cli::parse(&args("train --data d.txt --arch llama --steps 5 --device 1 --precision f32")).unwrap();
    assert_eq!((inv.devices, inv.bf16), (vec![1], Some(false)));
    let bf16 = cli::parse(&args("train --precision bf16 --data d.txt --arch llama")).unwrap();
    assert_eq!((bf16.bf16, bf16.fp8), (Some(true), false));
    let fp8 = cli::parse(&args("train --precision fp8 --data d.txt --arch llama")).unwrap();
    assert_eq!((fp8.bf16, fp8.fp8), (Some(true), true));
    assert!(!inv.fp8);
    let Command::Train(t) = inv.command else { panic!() };
    assert_eq!((t.train.steps, t.model.arch), (5, Architecture::Llama));
    let inv = cli::parse(&args("train --resume m --data d.txt")).unwrap();
    assert!(matches!(inv.command, Command::Resume(_)));
    assert_eq!((inv.devices, inv.bf16), (vec![0], None));
    assert_eq!(cli::parse(&[]).unwrap().command, Command::Help);
    let config_error = |s: &str| matches!(cli::parse(&args(s)), Err(Error::Gpt(rust_gpt::Error::Config(_))));
    assert!(config_error("train --data d.txt")); // GPT-2 is CPU only
    assert!(config_error("train --data d.txt --arch llama --norm post"));
    assert!(config_error("generate --model m --prompt x"));
    assert!(config_error("tokenize --model m --text x"));
    assert!(config_error("train --data d.txt --arch llama --device"));
    assert!(config_error("train --data d.txt --arch llama --device x"));
    assert!(config_error("train --data d.txt --arch llama --device 0 --device 0"));
    // several GPUs share the micro-batches of a step
    let inv = cli::parse(&args("train --data d.txt --arch llama --device 1,0 --grad-accum 4")).unwrap();
    assert_eq!(inv.devices, [1, 0]);
    assert_eq!(cli::parse(&args("train --resume m --data d.txt --device 0,1")).unwrap().devices, [0, 1]);
    assert!(config_error("train --data d.txt --arch llama --device 0,1")); // --grad-accum 1
    assert!(config_error("train --data d.txt --arch llama --device 0,1,2 --grad-accum 4"));
    assert!(config_error("train --data d.txt --arch llama --device 0,0 --grad-accum 2"));
    assert!(config_error("train --data d.txt --arch llama --device 0, --grad-accum 2"));
    assert!(config_error("train --data d.txt --arch llama --device ,1"));
    assert!(config_error("--device 0"));
    assert!(config_error("--precision f32"));
    assert!(config_error("train --data d.txt --arch llama --precision f16"));
    assert!(config_error("train --data d.txt --arch llama --precision"));
    assert!(config_error("train --data d.txt --arch llama --precision f32 --precision f32"));
    assert!(config_error("train --data d.txt --arch llama --precision fp8 --precision bf16"));
    assert!(config_error("train --data d.txt --arch llama --threads 2"));
    // the gradient exchange between GPUs
    assert!(!cli::parse(&args("train --data d.txt --arch llama")).unwrap().bf16_gradients);
    let inv = cli::parse(&args("train --data d.txt --arch llama --device 0,1 --grad-accum 2 --grad-exchange bf16")).unwrap();
    assert!(inv.bf16_gradients);
    assert!(!cli::parse(&args("train --resume m --data d.txt --grad-exchange f32")).unwrap().bf16_gradients);
    assert!(config_error("train --data d.txt --arch llama --grad-exchange"));
    assert!(config_error("train --data d.txt --arch llama --grad-exchange f16"));
    assert!(config_error("train --data d.txt --arch llama --grad-exchange f32 --grad-exchange bf16"));
    assert!(config_error("--grad-exchange bf16"));
    let mut help = Vec::new();
    cli::run(cli::parse(&args("help")).unwrap(), &mut help).unwrap();
    let help = String::from_utf8(help).unwrap();
    assert!(help.contains("rustgpt-gpu train") && help.contains("rustgpt-gpu sft") && help.contains("rustgpt-gpu eval") && help.contains("--grad-accum") && help.contains("--precision") && help.contains("--grad-exchange"));
    // chat fine-tuning: sft with the GPU options; its --grad-accum is shared like train's
    let inv = cli::parse(&args("sft --model m --data c.jsonl --device 0,1 --grad-accum 2 --precision f32 --replay base.txt")).unwrap();
    assert_eq!((inv.devices, inv.bf16), (vec![0, 1], Some(false)));
    let Command::Sft(a) = inv.command else { panic!() };
    assert_eq!(a.train.map(|t| t.grad_accum), Some(2));
    assert!(a.replay.is_some());
    assert!(matches!(cli::parse(&args("sft --resume m --data c.jsonl --device 0,1")).unwrap().command, Command::Sft(_)));
    assert!(config_error("sft --model m --data c.jsonl --device 0,1"));
    assert!(config_error("chat --model m"));
    // evaluation on one GPU
    let inv = cli::parse(&args("eval --model m --text t.txt --device 1 --precision f32")).unwrap();
    assert_eq!((inv.devices, inv.bf16), (vec![1], Some(false)));
    assert!(matches!(inv.command, Command::Eval(_)));
    assert!(config_error("eval --model m --text t.txt --device 0,1"));
    assert!(config_error("eval --model m --text t.txt --precision fp8"));
    assert!(config_error("eval --model m --text t.txt --grad-exchange f32"));
    assert!(config_error("eval --model m --text t.txt --weights bf16"));
    assert!(config_error("eval --model m --text t.txt --kv-cache f32"));
    assert!(config_error("eval --model m"));
}

fn temp_dir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("rustgpt-gpu-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

// head size 64: the default bf16 precision runs the fused attention
const TRAIN_FLAGS: &str = "--arch llama --block 16 --layers 2 --heads 2 --embd 128 --steps 6 --batch 4 --grad-accum 2 --warmup 2 --eval-interval 3 --log 1";

#[test]
fn command_line_trains_saves_and_resumes_bit_identically() {
    let Some(dev) = device() else { return };
    let dir = temp_dir("cli");
    let corpus = dir.join("corpus.txt");
    std::fs::write(&corpus, "абв гд ежз ий кл мн оп рст уф хцч шщ ".repeat(80)).unwrap();
    let full = dir.join("full");
    let flags = format!("{TRAIN_FLAGS} --data {} --out {}", corpus.display(), full.display());
    let mut out = Vec::new();
    cli::run(cli::parse(&args(&format!("train {flags}"))).unwrap(), &mut out).unwrap();
    let out = String::from_utf8(out).unwrap();
    assert!(out.contains("GPU:") && out.contains("products:") && out.contains("step     5") && out.contains("val") && out.contains("tok/s"), "{out}");
    assert!(!checkpoint::has_training(&full));
    let (finished, _) = checkpoint::load::<f32>(&full).unwrap();

    // the same run, interrupted after step 3: the training state goes through the files
    let part = dir.join("part");
    let Command::Train(a) = rust_gpt::cli::parse(&args(&format!("train {TRAIN_FLAGS} --data {} --out x", corpus.display()))).unwrap() else { panic!() };
    let text = rust_gpt::dataset::load_corpus(&corpus, "text").unwrap();
    let tokenizer = rust_gpt::cli::build_tokenizer(&text, a.tokenizer).unwrap();
    use rust_gpt::tokenizer::Tokenizer;
    let data = TokenDataset::new(tokenizer.encode(&text).unwrap());
    let gpt = Gpt::<f32>::new(GptConfig { vocab_size: tokenizer.vocab_size(), ..a.model }).unwrap();
    let mut gpu = GpuModel::new(&dev, &gpt).unwrap();
    gpu.set_bf16(dev.info().compute_capability.0 >= 8).unwrap(); // the command line's default
    let (train, val) = data.split(0.9).unwrap();
    let config = TrainConfig { save_interval: Some(3), ..a.train.clone() };
    let fingerprint = checkpoint::DataFingerprint::new(data.tokens());
    let stop = train_resumable(&mut gpu, &train, Some(&val), &config, None, |_| {}, |m, s| {
        m.copy_to(&gpt)?;
        checkpoint::save_training(&part, &gpt, &tokenizer, &a.train, fingerprint, s)?;
        Err(Error::Config("stop".into()))
    });
    assert_eq!(stop.unwrap_err(), Error::Config("stop".into()));
    assert!(checkpoint::has_training(&part));
    // the CPU binary can continue a GPU run (not bit for bit)…
    let cpu_copy = dir.join("cpu");
    std::fs::create_dir_all(&cpu_copy).unwrap();
    for f in ["config.json", "vocab.json", "weights.bin", "train_state.bin"] {
        std::fs::copy(part.join(f), cpu_copy.join(f)).unwrap();
    }
    let resume = format!("train --resume {} --data {}", cpu_copy.display(), corpus.display());
    rust_gpt::cli::run(rust_gpt::cli::parse(&args(&resume)).unwrap(), &mut Vec::new()).unwrap();
    assert!(!checkpoint::has_training(&cpu_copy));
    // …and the GPU binary continues it exactly
    let mut out = Vec::new();
    cli::run(cli::parse(&args(&format!("train --resume {} --data {}", part.display(), corpus.display()))).unwrap(), &mut out).unwrap();
    assert!(String::from_utf8(out).unwrap().contains("resuming at step 3 of 6"));
    let (resumed, _) = checkpoint::load::<f32>(&part).unwrap();
    assert_eq!(cpu_weights(&resumed), cpu_weights(&finished));
    // an unfinished run is not overwritten, and the corpus must be the same
    let mut again = Vec::new();
    checkpoint::save_training(&part, &gpt, &tokenizer, &a.train, fingerprint, &TrainState { step: 3, ..dummy_state(&gpt) }).unwrap();
    let r = cli::run(cli::parse(&args(&format!("train {TRAIN_FLAGS} --data {} --out {}", corpus.display(), part.display()))).unwrap(), &mut again);
    assert!(matches!(r, Err(Error::Gpt(rust_gpt::Error::Config(_)))));
    // a STOP file ends a run after its current step, with the state saved; resuming finishes it
    let stopped = dir.join("stopped");
    std::fs::create_dir_all(&stopped).unwrap();
    std::fs::write(stopped.join(cli::STOP_FILE), "").unwrap();
    let mut out = Vec::new();
    cli::run(cli::parse(&args(&format!("train {TRAIN_FLAGS} --data {} --out {}", corpus.display(), stopped.display()))).unwrap(), &mut out).unwrap();
    let out = String::from_utf8(out).unwrap();
    assert!(out.contains("STOP: training state saved after step 1 of 6"), "{out}");
    assert!(!stopped.join(cli::STOP_FILE).exists());
    assert!(checkpoint::has_training(&stopped));
    cli::run(cli::parse(&args(&format!("train --resume {} --data {}", stopped.display(), corpus.display()))).unwrap(), &mut Vec::new()).unwrap();
    assert!(!checkpoint::has_training(&stopped));
    let (resumed, _) = checkpoint::load::<f32>(&stopped).unwrap();
    assert_eq!(cpu_weights(&resumed), cpu_weights(&finished));
    std::fs::write(&corpus, "другой текст ".repeat(100)).unwrap();
    let r = cli::run(cli::parse(&args(&format!("train --resume {} --data {}", part.display(), corpus.display()))).unwrap(), &mut again);
    assert!(matches!(r, Err(Error::Gpt(_))));
    let _ = std::fs::remove_dir_all(&dir);
}

fn dummy_state(gpt: &Gpt<f32>) -> TrainState<f32> {
    TrainState {
        step: 0,
        rng: Rng::new(0).state(),
        optimizer: OptimizerState::AdamW(rust_grad::optim::AdamWState { steps: 0, moments: vec![None; gpt.parameters().len()] }),
        dropout: vec![Rng::new(0).state(); dropout_count(gpt.config())],
    }
}

/// As the CPU trainer: after three real steps (non-zero m/v), a NaN loss/gradient skips the
/// step (weights, AdamW's step count and moments stay), and `MAX_NON_FINITE_STEPS` in a row
/// end training without a state for that end.
#[test]
fn non_finite_steps_are_skipped_and_stop_training() {
    let Some(dev) = device() else { return };
    let (train, val) = data();
    let bits = |gpu: &GpuModel| -> Vec<Vec<u32>> { weights(gpu).iter().map(|p| p.iter().map(|v| v.to_bits()).collect()).collect() };
    for clip in [Some(1.0), None] {
        let mut gpu = GpuModel::new(&dev, &Gpt::<f32>::new(model_config(0.0)).unwrap()).unwrap();
        // three ordinary steps, stopped at the first save
        let config = TrainConfig { save_interval: Some(3), ..train_config(30, clip) };
        let mut saved = None;
        let r = train_resumable(&mut gpu, &train, Some(&val), &config, None, |_| {}, |_, s| {
            saved = Some(s.clone());
            Err(Error::Config("stop here".into()))
        });
        assert!(matches!(r, Err(Error::Config(m)) if m == "stop here"), "{clip:?}");
        let state = saved.unwrap();
        let OptimizerState::AdamW(a) = &state.optimizer else { panic!("AdamW expected") };
        assert_eq!(a.steps, 3);
        assert!(a.moments.iter().all(|m| m.as_ref().is_some_and(|(m, v)| m.iter().any(|&x| x != 0.0) && v.iter().any(|&x| x != 0.0))), "{clip:?}: m and v set");

        // poison one output weight: every later loss is NaN
        let last = gpu.parameters().len() - 1;
        let mut w = gpu.parameters()[last].download().unwrap();
        w[3] = f32::NAN;
        gpu.set_parameter(last, &w).unwrap();
        let before = bits(&gpu);
        let config = TrainConfig { save_interval: Some(1), ..config };
        let (mut logs, mut states) = (Vec::<StepLog>::new(), Vec::<TrainState<f32>>::new());
        let r = train_resumable(&mut gpu, &train, Some(&val), &config, Some(state.clone()), |l| logs.push(l.clone()), |_, s| {
            states.push(s.clone());
            Ok(())
        });
        let Err(Error::Gpt(rust_gpt::Error::Data(msg))) = r else { panic!("{clip:?}: {r:?}") };
        assert!(msg.contains("non-finite") && msg.contains("was not saved"), "{msg}");
        assert_eq!(logs.len(), trainer::MAX_NON_FINITE_STEPS);
        assert!(logs.iter().all(|l| l.skipped && !l.train_loss.is_finite()), "{clip:?}");
        assert_eq!(states.len(), trainer::MAX_NON_FINITE_STEPS - 1, "no state for the stop itself");
        for (i, s) in states.iter().enumerate() {
            // the schedule position moves on (on purpose); the optimiser does not
            assert_eq!(s.step, 4 + i);
            assert_eq!(s.optimizer, state.optimizer, "{clip:?}: AdamW step count and m/v must not change");
        }
        assert_eq!(bits(&gpu), before, "{clip:?}: parameters must not change");
    }
}

// ------------------------------------------------------------------ fine-tuning (masked targets)

fn poison_head(gpu: &mut GpuModel) {
    let last = gpu.parameters().len() - 1;
    let mut w = gpu.parameters()[last].download().unwrap();
    w[3] = f32::NAN;
    gpu.set_parameter(last, &w).unwrap();
}

fn bits(gpu: &GpuModel) -> Vec<Vec<u32>> {
    weights(gpu).iter().map(|p| p.iter().map(|v| v.to_bits()).collect()).collect()
}

/// Two windows of `block + 1` tokens: A at 0 trains its first `a_kept` targets, B at
/// `block + 1` its first `b_kept`.
fn two_windows(block: usize, a_kept: usize, b_kept: usize) -> TokenDataset {
    let tokens: Vec<usize> = (0..2 * (block + 1)).map(|i| (i * 7 + i * i / 11) % 24).collect();
    let mut mask = vec![false; tokens.len()];
    mask[1..=a_kept].fill(true);
    mask[block + 2..=block + 1 + b_kept].fill(true);
    TokenDataset::with_mask(tokens, mask).unwrap().with_starts(vec![0, block + 1]).unwrap()
}

/// The first seed whose draws (`draws` batches of `batch_size`, in the trainer's order) hold
/// both windows.
fn seed_drawing_both(data: &TokenDataset, block: usize, batch_size: usize, draws: usize) -> u64 {
    (0..1000u64)
        .find(|&s| {
            let mut rng = Rng::new(s);
            let firsts: Vec<usize> = (0..draws).flat_map(|_| data.random_batch(batch_size, block, &mut rng).unwrap().inputs.chunks(block).map(|w| w[0]).collect::<Vec<_>>()).collect();
            firsts.contains(&data.tokens()[0]) && firsts.contains(&data.tokens()[block + 1])
        })
        .unwrap()
}

type Tensors = Vec<Vec<f32>>;

/// One AdamW step of the GPU trainer (f32, no clipping): its log, weights and AdamW's m/v.
fn one_step(dev: &Device, gpt: &Gpt<f32>, data: &TokenDataset, batch_size: usize, grad_accum: usize, seed: u64) -> (StepLog, Tensors, Tensors, Tensors) {
    let mut gpu = GpuModel::new(dev, gpt).unwrap();
    let config = TrainConfig { batch_size, grad_accum, warmup_steps: 0, seed, save_interval: Some(1), ..train_config(2, None) };
    let (mut logs, mut state) = (Vec::new(), None);
    let r = train_resumable(&mut gpu, data, None, &config, None, |l| logs.push(l.clone()), |_, s| {
        state = Some(s.clone());
        Err(Error::Config("stop".into()))
    });
    assert!(matches!(r, Err(Error::Config(m)) if m == "stop"));
    let OptimizerState::AdamW(adam) = state.unwrap().optimizer else { panic!("AdamW expected") };
    assert_eq!(adam.steps, 1);
    let (m, v) = adam.moments.iter().map(|x| {
        let (m, v) = x.as_ref().expect("moments");
        (m.as_slice().to_vec(), v.as_slice().to_vec())
    }).unzip();
    (logs.remove(0), weights(&gpu), m, v)
}

/// Element-wise `|a - b| <= rel · max |a|` per tensor.
fn assert_close(what: &str, a: &[Vec<f32>], b: &[Vec<f32>], rel: f32) {
    for (i, (x, y)) in a.iter().zip(b).enumerate() {
        let scale = x.iter().fold(0.0f32, |m, v| m.max(v.abs())).max(f32::MIN_POSITIVE);
        for (j, (p, q)) in x.iter().zip(y).enumerate() {
            assert!((p - q).abs() <= rel * scale, "{what} {i}[{j}]: {p:e} vs {q:e} (scale {scale:e})");
        }
    }
}

/// As the CPU's `trainer_masked_accum_weighting`: micro-batches of 100 and 10 trained targets
/// make the AdamW step of one batch of all 110 (weights, m, v, loss, gradient norm), each
/// target weighted 1/110.
#[test]
fn masked_accum_weighs_every_target_equally() {
    let Some(dev) = device() else { return };
    let block = 128;
    let data = two_windows(block, 100, 10);
    let gpt = Gpt::<f32>::new(GptConfig { block_size: block, ..model_config(0.0) }).unwrap();
    let (one_log, one_w, one_m, one_v) = one_step(&dev, &gpt, &data, 2, 1, seed_drawing_both(&data, block, 2, 1));
    let (acc_log, acc_w, acc_m, acc_v) = one_step(&dev, &gpt, &data, 1, 2, seed_drawing_both(&data, block, 1, 2));
    eprintln!("one batch: loss {} norm {}; accumulated: loss {} norm {}", one_log.train_loss, one_log.grad_norm, acc_log.train_loss, acc_log.grad_norm);
    assert!((acc_log.train_loss - one_log.train_loss).abs() <= 1e-5 * one_log.train_loss, "{acc_log:?} vs {one_log:?}");
    assert!((acc_log.grad_norm - one_log.grad_norm).abs() <= 1e-4 * one_log.grad_norm, "{acc_log:?} vs {one_log:?}");
    assert_close("m", &acc_m, &one_m, 1e-4);
    assert_close("v", &acc_v, &one_v, 1e-4);
    // AdamW's first step is ≈ lr · g / (|g| + ε): where |g| ≈ ε an f32 rounding difference of g
    // moves the weight by a visible part of lr, so weights get 1e-2 · lr
    let lr = train_config(2, None).learning_rate as f32;
    for (i, (x, y)) in acc_w.iter().zip(&one_w).enumerate() {
        for (j, (p, q)) in x.iter().zip(y).enumerate() {
            assert!((p - q).abs() <= 1e-2 * lr, "weight {i}[{j}]: {p:e} vs {q:e}");
        }
    }
}

/// A masked fine-tuning run (unequal trained counts per micro-batch, dropout off) follows the
/// CPU trainer: the same steps, losses, norms and weights to f32 rounding; with a mixture of
/// experts too (its balancing loss keeps the weight 1 / grad_accum whatever the mask).
#[test]
fn masked_training_follows_the_cpu_trainer() {
    let Some(dev) = device() else { return };
    // windows of 17 tokens start at multiples of 17; each trains a different number of targets
    let tokens: Vec<usize> = (0..17 * 40).map(|i| (i * 5 + i / 17) % 24).collect();
    let mask: Vec<bool> = (0..tokens.len()).map(|i| i % 17 != 0 && i % 17 <= 3 + (i / 17) % 13).collect();
    let data = TokenDataset::with_mask(tokens, mask).unwrap().with_starts((0..40).map(|w| 17 * w).collect()).unwrap();
    let config = TrainConfig { grad_accum: 2, ..train_config(8, Some(1.0)) };
    // a strong balancing loss, so that a wrong weight under the mask would show
    let moe = GptConfig { moe: moe_config(0.0).moe.map(|m| MoeConfig { aux_weight: 0.5, ..m }), ..model_config(0.0) };
    for model in [model_config(0.0), moe] {
        let cpu = Gpt::<f32>::new(model).unwrap();
        let mut gpu = GpuModel::new(&dev, &cpu).unwrap();
        let cpu_logs = trainer::train(&cpu, &data, None, &config, |_| {}).unwrap();
        let gpu_logs = train_resumable(&mut gpu, &data, None, &config, None, |_| {}, |_, _| Ok(())).unwrap();
        assert_eq!(cpu_logs.len(), gpu_logs.len());
        for (c, g) in cpu_logs.iter().zip(&gpu_logs) {
            assert_eq!((c.step, c.skipped), (g.step, g.skipped));
            assert!((c.train_loss - g.train_loss).abs() < 1e-4, "{c:?} vs {g:?}");
            assert!((c.grad_norm - g.grad_norm).abs() < 1e-4 * c.grad_norm.max(1.0), "{c:?} vs {g:?}");
        }
        let worst = cpu_weights(&cpu).iter().zip(weights(&gpu)).flat_map(|(c, g)| c.iter().zip(g).map(|(a, b)| (a - b).abs()).collect::<Vec<_>>()).fold(0.0f32, f32::max);
        assert!(worst < 1e-4, "largest weight difference {worst}");
    }
}

/// With equal trained-target counts (no mask) the token-weighted loop is the old one bit for
/// bit: an independent copy of the old loop (grad_scale 1 / grad_accum, mean of micro-batch
/// means) gives the same logs and weights, dropout included.
#[test]
fn equal_counts_keep_the_old_bits() {
    let Some(dev) = device() else { return };
    // rust_cuda::train's seed of the dropout-mask generator (part of the saved-state format)
    const DROPOUT_STREAM: u64 = 0x6a09_e667_f3bc_c908;
    let (train, _) = data();
    let gpt = Gpt::<f32>::new(model_config(0.1)).unwrap();
    for (grad_accum, clip) in [(2, Some(0.5)), (3, None), (1, Some(1.0))] {
        let config = TrainConfig { grad_accum, ..train_config(4, clip) };
        let mut new = GpuModel::new(&dev, &gpt).unwrap();
        let logs = train_resumable(&mut new, &train, None, &config, None, |_| {}, |_, _| Ok(())).unwrap();

        let mut old = GpuModel::new(&dev, &gpt).unwrap();
        let mut opt = GpuAdamW::new(&old).unwrap();
        let mut rng = Rng::new(config.seed);
        let mut masks = Rng::new(gpt.config().seed ^ DROPOUT_STREAM);
        let scale = if grad_accum == 1 { 1.0 } else { (1.0 / grad_accum as f64) as f32 };
        old.set_training(true);
        old.zero_grad().unwrap();
        for (step, log) in logs.iter().enumerate() {
            let lr = config.learning_rate_at(step);
            let batches: Vec<_> = (0..grad_accum).map(|_| (train.random_batch(config.batch_size, 16, &mut rng).unwrap(), masks.next_u64())).collect();
            let mut loss = 0.0;
            for (b, seed) in &batches {
                loss += old.forward_backward(&b.inputs, &b.targets, b.batch_size, scale, *seed).unwrap();
            }
            assert_eq!(log.train_loss.to_bits(), (loss / grad_accum as f64).to_bits(), "accum {grad_accum} step {step}: loss");
            let total = old.gradient_norm().unwrap();
            let norm = match clip {
                Some(c) => {
                    let max = f64::from(c as f32);
                    if total > max {
                        old.scale_gradients((max / (total + 1e-12)) as f32).unwrap();
                    }
                    f64::from(total as f32)
                }
                None => total,
            };
            assert_eq!(log.grad_norm.to_bits(), norm.to_bits(), "accum {grad_accum} step {step}: norm");
            opt.step(&mut old, lr as f32, config.weight_decay as f32).unwrap();
            old.zero_grad().unwrap();
        }
        assert_eq!(bits(&new), bits(&old), "accum {grad_accum}: weights");
    }
}

/// Only a finite step resets the count of non-finite steps in a row: 5 NaN steps, a step
/// without trained targets (skipped, but finite), then 5 more NaN steps do not stop training.
#[test]
fn a_finite_masked_step_resets_the_non_finite_count() {
    let Some(dev) = device() else { return };
    let block = 16;
    let data = two_windows(block, block, 0);
    let pattern: Vec<bool> = (0..11).map(|i| i != 5).collect();
    let seed = (0..1_000_000u64)
        .find(|&s| {
            let mut rng = Rng::new(s);
            pattern.iter().all(|&a| (data.random_batch(1, block, &mut rng).unwrap().inputs[0] == data.tokens()[0]) == a)
        })
        .unwrap();
    let mut gpu = GpuModel::new(&dev, &Gpt::<f32>::new(model_config(0.0)).unwrap()).unwrap();
    poison_head(&mut gpu);
    let config = TrainConfig { batch_size: 1, grad_accum: 1, warmup_steps: 0, seed, ..train_config(pattern.len(), Some(1.0)) };
    let logs = train_resumable(&mut gpu, &data, None, &config, None, |_| {}, |_, _| Ok(())).expect("5 + 5 non-finite steps must not stop training");
    assert_eq!(logs.len(), pattern.len());
    for (l, &a) in logs.iter().zip(&pattern) {
        assert!(l.skipped, "step {}", l.step);
        if a {
            assert!(!l.train_loss.is_finite(), "step {}", l.step);
        } else {
            assert_eq!((l.train_loss, l.grad_norm), (0.0, 0.0), "step {}", l.step);
        }
    }
}

/// `rustgpt-gpu sft` (f32): learns two answers, stops on STOP and resumes bit for bit, refuses
/// another corpus; with `--replay` too (and on the bf16 path where the GPU has it).
#[test]
fn fine_tunes_for_chat_and_resumes_bit_identically() {
    let Some(dev) = device() else { return };
    let dir = temp_dir("sft");
    let gpu = |line: &str| {
        let mut out = Vec::new();
        cli::run(cli::parse(&args(line)).unwrap(), &mut out).map(|()| String::from_utf8(out).unwrap())
    };
    let (corpus, base, data) = (dir.join("corpus.txt"), dir.join("base"), dir.join("chat.jsonl"));
    std::fs::write(&corpus, "ab cd xy zz ".repeat(40)).unwrap();
    gpu(&format!("train --data {} --out {} --arch llama --steps 20 --batch 4 --block 32 --layers 1 --heads 2 --embd 32 --dropout 0 --warmup 2 --lr 0.01 --precision f32", corpus.display(), base.display())).unwrap();
    let lines = [("ab", "cd"), ("xy", "zz")].map(|(q, a)| format!(r#"{{"messages":[{{"role":"user","content":"{q}"}},{{"role":"assistant","content":"{a}"}}]}}"#));
    std::fs::write(&data, format!("{}\n", lines.join("\n")).repeat(30)).unwrap();
    let sft = |out: &std::path::Path, extra: &str| {
        format!("sft --model {} --data {} --out {} --steps 150 --batch 8 --lr 0.01 --min-lr 0.001 --warmup 10 --eval-interval 50 --log 50 {extra}", base.display(), data.display(), out.display())
    };
    let full = dir.join("full");
    let log = gpu(&sft(&full, "--precision f32")).unwrap();
    assert!(log.contains("60 conversations →") && log.contains("GPU:") && log.contains("saved to"), "{log}");
    let chat = rust_gpt::cli::ChatArgs { model: full.clone(), tokens: 6, sampler: rust_gpt::sampling::Sampler::greedy(), penalties: rust_gpt::sampling::Penalties::NONE, seed: 1, bf16: false, kv_bf16: false };
    let mut out = Vec::new();
    rust_gpt::cli::run_chat(chat, &mut std::io::Cursor::new("ab\n/clear\nxy\n/exit\n"), &mut out).unwrap();
    let transcript = String::from_utf8(out).unwrap();
    assert!(transcript.contains("> cd\n") && transcript.contains("> zz\n"), "{transcript}");

    let load = |d: &std::path::Path| cpu_weights(&checkpoint::load::<f32>(d).unwrap().0);
    let precisions: &[&str] = if dev.info().compute_capability >= (8, 0) { &["f32", "bf16"] } else { &["f32"] };
    for (i, precision) in precisions.iter().enumerate() {
        for replay in ["", &format!("--replay {} --replay-ratio 0.3 --cache off", corpus.display())] {
            let extra = format!("--precision {precision} {replay}");
            let whole = dir.join(format!("whole-{i}-{}", replay.len()));
            gpu(&sft(&whole, &extra)).unwrap();
            let stopped = dir.join(format!("stopped-{i}-{}", replay.len()));
            std::fs::create_dir_all(&stopped).unwrap();
            std::fs::write(stopped.join(cli::STOP_FILE), "").unwrap();
            let log = gpu(&sft(&stopped, &extra)).unwrap();
            assert!(log.contains("after step 1 of 150") && log.contains("rustgpt-gpu sft --resume"), "{log}");
            assert!(matches!(gpu(&sft(&stopped, &extra)), Err(Error::Gpt(rust_gpt::Error::Config(_)))), "an unfinished run is not overwritten");
            let log = gpu(&format!("sft --resume {} --data {} --precision {precision} {replay}", stopped.display(), data.display())).unwrap();
            assert!(log.contains("resuming at step 1 of 150"), "{log}");
            assert_eq!(load(&stopped), load(&whole), "{extra}");
            if replay.is_empty() && *precision == "f32" {
                assert_eq!(load(&whole), load(&full));
            }
        }
    }
    let other = dir.join("other.jsonl");
    std::fs::write(&other, lines[0].clone() + "\n").unwrap();
    let stopped = dir.join("stopped-other");
    std::fs::create_dir_all(&stopped).unwrap();
    std::fs::write(stopped.join(cli::STOP_FILE), "").unwrap();
    gpu(&sft(&stopped, "--precision f32")).unwrap();
    assert!(matches!(gpu(&format!("sft --resume {} --data {}", stopped.display(), other.display())), Err(Error::Gpt(rust_gpt::Error::Data(_)))));
    std::fs::remove_dir_all(&dir).unwrap();
}
