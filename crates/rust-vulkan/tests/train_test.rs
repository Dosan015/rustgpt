//! Vulkan training (`rust_vulkan::train`) against the CPU trainer, bit-identical resumption,
//! and the `rustgpt-vk` command line. Skips without Vulkan or shaderc unless
//! `RUST_VULKAN_REQUIRED=1`.

use std::path::PathBuf;

use rust_gpt::checkpoint;
use rust_gpt::cli::Command;
use rust_gpt::dataset::TokenDataset;
use rust_gpt::model::{Architecture, Gpt, GptConfig, NormPosition};
use rust_gpt::trainer::{self, OptimizerKind, StepLog, TrainConfig, TrainState};
use rust_grad::nn::Module;
use rust_grad::optim::OptimizerState;
use rust_math::Rng;
use rust_vulkan::train::{dropout_count, train_resumable, train_resumable_until, GpuAdamW};
use rust_vulkan::{cli, Device, Error, GpuModel};

fn device() -> Option<Device> {
    match Device::best() {
        Ok(d) => Some(d),
        Err(Error::Unavailable(msg)) if std::env::var("RUST_VULKAN_REQUIRED").as_deref() != Ok("1") => {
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

#[test]
fn gpu_training_follows_the_cpu_trainer() {
    let Some(dev) = device() else { return };
    // without dropout the two runs differ only by rounding; clipping is active (max 0.5).
    // Six AdamW steps move a weight by at most ~6 · lr; rounding must stay far below
    let config = train_config(6, Some(0.5));
    let (train, val) = data();
    let cpu = Gpt::<f32>::new(model_config(0.0)).unwrap();
    let mut gpu = GpuModel::new(&dev, &cpu).unwrap();
    let cpu_logs = trainer::train(&cpu, &train, Some(&val), &config, |_| {}).unwrap();
    let gpu_logs = train_resumable(&mut gpu, &train, Some(&val), &config, None, |_| {}, |_, _| Ok(())).unwrap();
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
    let worst = cpu_weights(&cpu).iter().flatten().zip(weights(&gpu).iter().flatten()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    assert!(worst < 1e-4, "largest weight difference {worst}");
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

type Saved = (Vec<Vec<f32>>, TrainState<f32>);

/// Runs `config` (from `resume`, if given) with dropout and returns the logs, the final
/// weights, and the weights and state saved after step 3.
fn run(dev: &Device, config: &TrainConfig, resume: Option<Saved>) -> (Vec<StepLog>, Vec<Vec<f32>>, Option<Saved>) {
    let (train, val) = data();
    let mut gpu = GpuModel::new(dev, &Gpt::<f32>::new(model_config(0.1)).unwrap()).unwrap();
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
fn optimizer_state_round_trips_and_rejects_misfits() {
    let Some(dev) = device() else { return };
    let mut gpu = GpuModel::new(&dev, &Gpt::<f32>::new(model_config(0.0)).unwrap()).unwrap();
    let (train, val) = data();
    let b = train.random_batch(4, 16, &mut Rng::new(1)).unwrap();
    gpu.forward_backward(&b.inputs, &b.targets, 4, 1.0, 0).unwrap();
    let mut opt = GpuAdamW::new(&gpu).unwrap();
    opt.step(&gpu, 1e-3, 0.01).unwrap();
    assert_eq!(opt.steps(), 1);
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
    let other = GpuModel::new(&dev, &Gpt::<f32>::new(GptConfig { n_layer: 1, ..model_config(0.0) }).unwrap()).unwrap();
    assert!(matches!(opt.step(&other, 1e-3, 0.0), Err(Error::Config(_))));
    // a complete or misfitting training state, Muon
    let config = train_config(3, None);
    let done = TrainState { step: 3, rng: Rng::new(0).state(), optimizer: OptimizerState::AdamW(opt.state(&gpu).unwrap()), dropout: vec![Rng::new(0).state(); 7] };
    let r = train_resumable(&mut gpu, &train, Some(&val), &config, Some(done.clone()), |_| {}, |_, _| Ok(()));
    assert!(matches!(r, Err(Error::Config(_))));
    let misfit = TrainState { step: 1, dropout: vec![Rng::new(0).state(); 4], ..done };
    let r = train_resumable(&mut gpu, &train, Some(&val), &config, Some(misfit), |_| {}, |_, _| Ok(()));
    assert!(matches!(r, Err(Error::Config(_))));
    let muon = TrainConfig { optimizer: OptimizerKind::Muon { momentum: 0.95 }, ..config };
    let r = train_resumable(&mut gpu, &train, Some(&val), &muon, None, |_| {}, |_, _| Ok(()));
    assert!(matches!(r, Err(Error::Config(_))));
}

fn args(s: &str) -> Vec<String> {
    s.split_whitespace().map(String::from).collect()
}

#[test]
fn parses_the_command_line() {
    let inv = cli::parse(&args("train --data d.txt --arch llama --steps 5 --device 1")).unwrap();
    assert_eq!((inv.device, inv.list_devices), (Some(1), false));
    let Command::Train(t) = inv.command else { panic!() };
    assert_eq!((t.train.steps, t.model.arch), (5, Architecture::Llama));
    let inv = cli::parse(&args("train --resume m --data d.txt")).unwrap();
    assert!(matches!(inv.command, Command::Resume(_)));
    assert_eq!(inv.device, None);
    assert_eq!(cli::parse(&[]).unwrap().command, Command::Help);
    assert!(cli::parse(&args("devices")).unwrap().list_devices);
    let config_error = |s: &str| matches!(cli::parse(&args(s)), Err(Error::Gpt(rust_gpt::Error::Config(_))));
    assert!(config_error("train --data d.txt")); // GPT-2 is CPU only
    assert!(config_error("train --data d.txt --arch llama --norm post"));
    assert!(config_error("train --data d.txt --arch llama --experts 4"));
    assert!(config_error("train --data d.txt --arch llama --optimizer muon"));
    let inv = cli::parse(&args("sft --model m --data c.jsonl --steps 7 --device 1")).unwrap();
    assert_eq!(inv.device, Some(1));
    let Command::Sft(a) = inv.command else { panic!() };
    assert_eq!(a.train.unwrap().steps, 7);
    assert!(matches!(cli::parse(&args("sft --resume m --data c.jsonl")).unwrap().command, Command::Sft(_)));
    assert!(config_error("sft --model m --data c.jsonl --optimizer muon"));
    assert!(config_error("chat --model m"));
    assert!(config_error("generate --model m --prompt x"));
    assert!(config_error("tokenize --model m --text x"));
    assert!(config_error("train --data d.txt --arch llama --device"));
    assert!(config_error("train --data d.txt --arch llama --device x"));
    assert!(config_error("train --data d.txt --arch llama --device 0 --device 0"));
    assert!(config_error("--device 0"));
    assert!(config_error("devices --device 0"));
    assert!(config_error("train --data d.txt --arch llama --precision f32"));
    let mut help = Vec::new();
    cli::run(cli::parse(&args("help")).unwrap(), &mut help).unwrap();
    let help = String::from_utf8(help).unwrap();
    assert!(help.contains("rustgpt-vk train") && help.contains("--grad-accum") && help.contains("devices"));
}

fn temp_dir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("rustgpt-vk-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

const TRAIN_FLAGS: &str = "--arch llama --block 16 --layers 2 --heads 2 --embd 64 --steps 6 --batch 4 --grad-accum 2 --warmup 2 --eval-interval 3 --log 1";

#[test]
fn command_line_trains_saves_and_resumes_bit_identically() {
    let Some(dev) = device() else { return };
    let mut listed = Vec::new();
    cli::run(cli::parse(&args("devices")).unwrap(), &mut listed).unwrap();
    assert!(String::from_utf8(listed).unwrap().contains(&dev.info().name));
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
    // the CPU binary can continue a Vulkan run (not bit for bit)…
    let cpu_copy = dir.join("cpu");
    std::fs::create_dir_all(&cpu_copy).unwrap();
    for f in ["config.json", "vocab.json", "weights.bin", "train_state.bin"] {
        std::fs::copy(part.join(f), cpu_copy.join(f)).unwrap();
    }
    let resume = format!("train --resume {} --data {}", cpu_copy.display(), corpus.display());
    rust_gpt::cli::run(rust_gpt::cli::parse(&args(&resume)).unwrap(), &mut Vec::new()).unwrap();
    assert!(!checkpoint::has_training(&cpu_copy));
    // …and the Vulkan binary continues it exactly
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

/// train → sft on the GPU → chat on the CPU: the model answers what it was taught; a stopped
/// run resumes bit for bit, and only on the same conversations.
#[test]
fn fine_tunes_for_chat_and_resumes_bit_identically() {
    if device().is_none() {
        return;
    }
    let dir = temp_dir("sft");
    let vk = |line: &str| {
        let mut out = Vec::new();
        cli::run(cli::parse(&args(line)).unwrap(), &mut out).map(|()| String::from_utf8(out).unwrap())
    };
    let (corpus, base, data) = (dir.join("corpus.txt"), dir.join("base"), dir.join("chat.jsonl"));
    std::fs::write(&corpus, "ab cd xy zz ".repeat(40)).unwrap();
    vk(&format!("train --data {} --out {} --arch llama --steps 20 --batch 4 --block 32 --layers 1 --heads 2 --embd 32 --dropout 0 --warmup 2 --lr 0.01", corpus.display(), base.display())).unwrap();
    let lines = [("ab", "cd"), ("xy", "zz")].map(|(q, a)| format!(r#"{{"messages":[{{"role":"user","content":"{q}"}},{{"role":"assistant","content":"{a}"}}]}}"#));
    std::fs::write(&data, format!("{}\n", lines.join("\n")).repeat(30)).unwrap();
    let sft = |out: &std::path::Path| {
        format!("sft --model {} --data {} --out {} --steps 150 --batch 8 --lr 0.01 --min-lr 0.001 --warmup 10 --eval-interval 50 --log 50", base.display(), data.display(), out.display())
    };
    let full = dir.join("full");
    let log = vk(&sft(&full)).unwrap();
    assert!(log.contains("60 conversations →") && log.contains("GPU:") && log.contains("saved to"), "{log}");
    let chat = rust_gpt::cli::ChatArgs { model: full.clone(), tokens: 6, sampler: rust_gpt::sampling::Sampler::greedy(), penalties: rust_gpt::sampling::Penalties::NONE, seed: 1, bf16: false, kv_bf16: false };
    let mut out = Vec::new();
    rust_gpt::cli::run_chat(chat, &mut std::io::Cursor::new("ab\n/clear\nxy\n/exit\n"), &mut out).unwrap();
    let transcript = String::from_utf8(out).unwrap();
    assert!(transcript.contains("> cd\n") && transcript.contains("> zz\n"), "{transcript}");

    let stopped = dir.join("stopped");
    std::fs::create_dir_all(&stopped).unwrap();
    std::fs::write(stopped.join(cli::STOP_FILE), "").unwrap();
    let log = vk(&sft(&stopped)).unwrap();
    assert!(log.contains("after step 1 of 150") && log.contains("rustgpt-vk sft --resume"), "{log}");
    assert!(matches!(vk(&sft(&stopped)), Err(Error::Gpt(rust_gpt::Error::Config(_)))), "an unfinished run is not overwritten");
    let other = dir.join("other.jsonl");
    std::fs::write(&other, lines[0].clone() + "\n").unwrap();
    assert!(matches!(vk(&format!("sft --resume {} --data {}", stopped.display(), other.display())), Err(Error::Gpt(rust_gpt::Error::Data(_)))));
    let log = vk(&format!("sft --resume {} --data {}", stopped.display(), data.display())).unwrap();
    assert!(log.contains("resuming at step 1 of 150"), "{log}");
    let load = |d: &std::path::Path| cpu_weights(&checkpoint::load::<f32>(d).unwrap().0);
    assert_eq!(load(&stopped), load(&full));
    std::fs::remove_dir_all(&dir).unwrap();
}

fn dummy_state(gpt: &Gpt<f32>) -> TrainState<f32> {
    TrainState {
        step: 0,
        rng: Rng::new(0).state(),
        optimizer: OptimizerState::AdamW(rust_grad::optim::AdamWState { steps: 0, moments: vec![None; gpt.parameters().len()] }),
        dropout: vec![Rng::new(0).state(); dropout_count(gpt.config())],
    }
}

fn poison_head(gpu: &mut GpuModel) {
    let last = gpu.parameters().len() - 1;
    let mut w = gpu.parameters()[last].download().unwrap();
    w[3] = f32::NAN;
    gpu.set_parameter(last, &w).unwrap();
}

fn bits(gpu: &GpuModel) -> Vec<Vec<u32>> {
    weights(gpu).iter().map(|p| p.iter().map(|v| v.to_bits()).collect()).collect()
}

/// As the CPU trainer: after three real steps (non-zero m/v), a NaN loss/gradient skips the
/// step (weights, AdamW's step count and moments stay), and `MAX_NON_FINITE_STEPS` in a row
/// end training without a state for that end.
#[test]
fn non_finite_steps_are_skipped_and_stop_training() {
    let Some(dev) = device() else { return };
    let (train, val) = data();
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

        poison_head(&mut gpu);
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
        assert_eq!(logs.iter().map(|l| l.step).collect::<Vec<_>>(), (3..3 + trainer::MAX_NON_FINITE_STEPS).collect::<Vec<_>>());
        assert_eq!(states.len(), trainer::MAX_NON_FINITE_STEPS - 1, "no state for the stop itself");
        for (i, s) in states.iter().enumerate() {
            // the schedule position moves on (on purpose); the optimiser does not
            assert_eq!(s.step, 4 + i);
            assert_eq!(s.optimizer, state.optimizer, "{clip:?}: AdamW step count and m/v must not change");
        }
        assert_eq!(bits(&gpu), before, "{clip:?}: parameters must not change");
    }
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

/// One AdamW step of the Vulkan trainer (no clipping): its log, weights and AdamW's m/v.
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
    // moves the weight by a visible part of lr (Adreno: 4e-4 · lr), so weights get 1e-2 · lr
    let lr = train_config(2, None).learning_rate as f32;
    for (i, (x, y)) in acc_w.iter().zip(&one_w).enumerate() {
        for (j, (p, q)) in x.iter().zip(y).enumerate() {
            assert!((p - q).abs() <= 1e-2 * lr, "weight {i}[{j}]: {p:e} vs {q:e}");
        }
    }
}

/// With equal trained-target counts (no mask) the token-weighted loop is the old one bit for
/// bit: an independent copy of the old loop (grad_scale 1 / grad_accum, mean of micro-batch
/// means) gives the same logs and weights, dropout included.
#[test]
fn equal_counts_keep_the_old_bits() {
    let Some(dev) = device() else { return };
    // rust_vulkan::train's seed of the dropout-mask generator (part of the saved-state format)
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
            let mut loss = 0.0;
            for _ in 0..grad_accum {
                let b = train.random_batch(config.batch_size, 16, &mut rng).unwrap();
                loss += old.forward_backward(&b.inputs, &b.targets, b.batch_size, scale, masks.next_u64()).unwrap();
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
            opt.step(&old, lr as f32, config.weight_decay as f32).unwrap();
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
