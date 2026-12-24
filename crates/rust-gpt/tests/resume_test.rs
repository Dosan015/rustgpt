//! Interrupted training must continue bit-identically.

use std::cell::RefCell;
use std::path::PathBuf;

use rust_gpt::checkpoint::{
    has_training, load, load_training, save, save_training, weights_to_bytes, DataFingerprint,
};
use rust_gpt::cli::{parse, run, Command};
use rust_gpt::dataset::TokenDataset;
use rust_gpt::model::{Gpt, GptConfig};
use rust_gpt::tokenizer::{AnyTokenizer, CharTokenizer};
use rust_gpt::trainer::{train, train_resumable, OptimizerKind, StepLog, TrainConfig, TrainState};
use rust_grad::optim::OptimizerState;
use rust_gpt::Error;
use rust_math::{Float, RngState};

const STEPS: usize = 12;

fn temp_dir(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("rustgpt-resume-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn tokenizer() -> AnyTokenizer {
    AnyTokenizer::Char(CharTokenizer::from_text("abcdefg"))
}

fn model<T: Float>() -> Gpt<T> {
    // dropout on: its generators are part of the state
    Gpt::new(GptConfig { dropout: 0.2, ..GptConfig::tiny(7, 8) }).unwrap()
}

fn sets() -> (TokenDataset, TokenDataset) {
    TokenDataset::new((0..400).map(|i| (i * i + i / 3) % 7).collect()).split(0.8).unwrap()
}

fn config() -> TrainConfig {
    TrainConfig { steps: STEPS, batch_size: 4, warmup_steps: 3, eval_interval: 4, eval_batches: 2, save_interval: Some(5), ..TrainConfig::default() }
}

fn print() -> DataFingerprint {
    DataFingerprint::new(&[1, 2, 3])
}

/// Saves at step 5, then fails like a crash would.
fn interrupted<T: Float>(dir: &PathBuf, config: &TrainConfig) -> Vec<StepLog> {
    interrupted_on::<T>(dir, config, sets())
}

fn interrupted_on<T: Float>(dir: &PathBuf, config: &TrainConfig, (tr, val): (TokenDataset, TokenDataset)) -> Vec<StepLog> {
    let gpt = model::<T>();
    let logs = RefCell::new(Vec::new());
    let result = train_resumable(&gpt, &tr, Some(&val), config, None, |l| logs.borrow_mut().push(l.clone()), |s| {
        save_training(dir, &gpt, &tokenizer(), config, print(), s)?;
        Err(Error::Io("power cut".into()))
    });
    assert_eq!(result, Err(Error::Io("power cut".into())));
    logs.into_inner()
}

fn check_exact<T: Float>(name: &str, config: &TrainConfig) {
    check_exact_on::<T>(name, config, sets());
}

fn check_exact_on<T: Float>(name: &str, config: &TrainConfig, (tr, val): (TokenDataset, TokenDataset)) {
    let reference = model::<T>();
    let full = train(&reference, &tr, Some(&val), config, |_| {}).unwrap();

    let dir = temp_dir(name);
    let mut logs = interrupted_on::<T>(&dir, config, (tr.clone(), val.clone()));
    assert_eq!(logs.len(), 5);
    let run = load_training::<T>(&dir).unwrap();
    assert_eq!((&run.config, run.data, run.state.step), (config, print(), 5));
    assert_eq!(run.tokenizer, tokenizer());
    // the plain checkpoint holds the same weights
    let (plain, _) = load::<T>(&dir).unwrap();
    assert_eq!(weights_to_bytes(&plain), weights_to_bytes(&run.gpt));

    let mut saves = Vec::new();
    let rest = train_resumable(&run.gpt, &tr, Some(&val), &run.config, Some(run.state), |_| {}, |s| {
        saves.push(s.step);
        Ok(())
    })
    .unwrap();
    assert_eq!(saves, [10]);
    logs.extend(rest);
    assert_eq!(logs, full, "losses, learning rates and norms are bit-identical");
    assert_eq!(weights_to_bytes(&run.gpt), weights_to_bytes(&reference));
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn resumed_runs_are_bit_identical() {
    check_exact::<f32>("f32", &config());
    check_exact::<f64>("f64", &TrainConfig { grad_clip: None, ..config() });
    check_exact::<f32>("accum", &TrainConfig { batch_size: 2, grad_accum: 3, ..config() });
    let muon = OptimizerKind::Muon { momentum: 0.9 };
    check_exact::<f32>("muon", &TrainConfig { optimizer: muon, ..config() });
    check_exact::<f64>("muon64", &TrainConfig { optimizer: muon, grad_clip: None, ..config() });
}

/// Fine-tuning with replay windows (masked, window starts, a replay stream) also resumes
/// bit-identically: the replay draws come from the saved generator.
#[test]
fn resumed_replay_runs_are_bit_identical() {
    let tokens: Vec<usize> = (0..400).map(|i| (i * i + i / 3) % 7).collect();
    let mask: Vec<bool> = (0..400).map(|i| i % 4 != 0).collect();
    let starts: Vec<usize> = (0..400).step_by(20).collect();
    let replay: Vec<usize> = (0..300).map(|i| (i * 5 + 1) % 7).collect();
    let data = TokenDataset::with_mask(tokens, mask).unwrap().with_starts(starts).unwrap().with_replay(replay, 0.3).unwrap();
    check_exact_on::<f32>("replay", &config(), data.split(0.8).unwrap());
}

/// FNV-1a, written independently of the crate's.
fn fnv(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325, |h, &b| (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3))
}

#[test]
fn older_versions_load_with_defaults() {
    let dir = temp_dir("v1");
    interrupted::<f32>(&dir, &config());
    let path = dir.join("train_state.bin");
    let v3 = std::fs::read(&path).unwrap();
    assert_eq!(&v3[4..8], &3u32.to_le_bytes());
    // skip magic, version, dtype and three length-prefixed blobs, then 6 sizes: the 7th u64
    // is the accumulation that version 1 lacks; after it come the seed and four f64, then
    // the optimiser byte and the Muon momentum that versions 1 and 2 lack
    let mut at = 9;
    for _ in 0..3 {
        at += 8 + u64::from_le_bytes(v3[at..at + 8].try_into().unwrap()) as usize;
    }
    at += 6 * 8;
    assert_eq!(&v3[at..at + 8], &1u64.to_le_bytes());
    let opt = at + 6 * 8;
    assert_eq!(&v3[opt..opt + 9], &[0; 9], "AdamW, momentum 0");
    let with_sum = |version: u32, mut body: Vec<u8>| {
        body[4..8].copy_from_slice(&version.to_le_bytes());
        let sum = fnv(&body);
        body.extend_from_slice(&sum.to_le_bytes());
        body
    };
    let v2 = with_sum(2, [&v3[..opt], &v3[opt + 9..v3.len() - 8]].concat());
    let v1 = with_sum(1, [&v3[..at], &v3[at + 8..opt], &v3[opt + 9..v3.len() - 8]].concat());
    for old in [v2, v1] {
        std::fs::write(&path, &old).unwrap();
        let run = load_training::<f32>(&dir).unwrap();
        assert_eq!((run.config, run.state.step), (config(), 5));
        assert!(matches!(run.state.optimizer, OptimizerState::AdamW(_)));
    }
    // a version from the future is refused
    let mut v4 = v3.clone();
    v4[4..8].copy_from_slice(&4u32.to_le_bytes());
    std::fs::write(&path, &v4).unwrap();
    assert!(matches!(load_training::<f32>(&dir), Err(Error::Format(_))));
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn muon_states_are_validated() {
    let dir = temp_dir("muon");
    let c = TrainConfig { optimizer: OptimizerKind::Muon { momentum: 0.95 }, ..config() };
    interrupted::<f32>(&dir, &c);
    let run = load_training::<f32>(&dir).unwrap();
    assert_eq!(run.config, c);
    let OptimizerState::Muon(state) = &run.state.optimizer else { panic!("a Muon state") };
    // the block matrices have momentum buffers, everything else AdamW moments
    let buffers = state.momentum.iter().filter(|b| b.is_some()).count();
    assert_eq!(buffers, 2 * 6, "q, k, v, proj, fc, fc_proj per layer");
    assert!(state.momentum.iter().zip(&state.moments).all(|(b, m)| b.is_some() != m.is_some()));
    // an AdamW run cannot continue from it, nor a Muon run from an AdamW state
    let (tr, _) = sets();
    let adamw = train_resumable(&run.gpt, &tr, None, &config(), Some(run.state.clone()), |_| {}, |_| Ok(()));
    assert!(matches!(adamw, Err(Error::Config(_))));
    interrupted::<f32>(&dir, &config());
    let plain = load_training::<f32>(&dir).unwrap();
    assert!(matches!(train_resumable(&plain.gpt, &tr, None, &c, Some(plain.state), |_| {}, |_| Ok(())), Err(Error::Config(_))));
    // a bad optimiser byte or momentum is a format or configuration error
    save_training(&dir, &run.gpt, &tokenizer(), &c, print(), &run.state).unwrap();
    let path = dir.join("train_state.bin");
    let good = std::fs::read(&path).unwrap();
    let mut at = 9;
    for _ in 0..3 {
        at += 8 + u64::from_le_bytes(good[at..at + 8].try_into().unwrap()) as usize;
    }
    let opt = at + 12 * 8;
    assert_eq!(good[opt], 1);
    let resealed = |edit: &dyn Fn(&mut Vec<u8>)| {
        let mut body = good[..good.len() - 8].to_vec();
        edit(&mut body);
        let sum = fnv(&body);
        body.extend_from_slice(&sum.to_le_bytes());
        std::fs::write(&path, &body).unwrap();
        load_training::<f32>(&dir)
    };
    assert!(matches!(resealed(&|b| b[opt] = 7), Err(Error::Format(_))));
    assert!(matches!(resealed(&|b| b[opt + 1..opt + 9].copy_from_slice(&1.5f64.to_le_bytes())), Err(Error::Config(_))));
    // AdamW runs never hold Muon buffers
    assert!(matches!(resealed(&|b| b[opt] = 0), Err(Error::Format(_))));
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn train_state_is_validated() {
    let dir = temp_dir("validate");
    let c = config();
    interrupted::<f32>(&dir, &c);
    let (tr, _) = sets();
    let run = load_training::<f32>(&dir).unwrap();
    let before = weights_to_bytes(&run.gpt);
    let go = |state: TrainState<f32>| train_resumable(&run.gpt, &tr, None, &c, Some(state), |_| {}, |_| Ok(()));
    let complete = TrainState { step: STEPS, ..run.state.clone() };
    assert!(matches!(go(complete), Err(Error::Config(_))));
    let dropout = TrainState { dropout: Vec::new(), ..run.state.clone() };
    assert!(matches!(go(dropout), Err(Error::Config(_))));
    let stuck = TrainState { rng: RngState { words: [0; 4], spare_normal: None }, ..run.state.clone() };
    assert!(matches!(go(stuck), Err(Error::Math(_))));
    let mut opt = run.state.clone();
    let OptimizerState::AdamW(adamw) = &mut opt.optimizer else { panic!("an AdamW state") };
    adamw.moments.pop();
    assert!(matches!(go(opt), Err(Error::Math(_))));
    assert_eq!(weights_to_bytes(&run.gpt), before);
    assert!(matches!(TrainConfig { save_interval: Some(0), ..c }.validate(), Err(Error::Config(_))));
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn corrupt_state_files_are_rejected() {
    let dir = temp_dir("corrupt");
    assert!(matches!(load_training::<f32>(&dir), Err(Error::Io(_))));
    interrupted::<f32>(&dir, &config());
    let path = dir.join("train_state.bin");
    let good = std::fs::read(&path).unwrap();
    assert!(matches!(load_training::<f64>(&dir), Err(Error::Format(_))), "element type");
    let mut cases = vec![Vec::new(), good[..20].to_vec(), good[..good.len() - 1].to_vec(), [good.as_slice(), &[0]].concat()];
    for at in [0, 4, 8, 12, 40, good.len() / 2, good.len() - 1] {
        let mut bad = good.clone();
        bad[at] ^= 0x55;
        cases.push(bad);
    }
    for (i, bad) in cases.iter().enumerate() {
        std::fs::write(&path, bad).unwrap();
        assert!(matches!(load_training::<f32>(&dir), Err(Error::Format(_))), "case {i}");
    }
    // a final save ends the run
    std::fs::write(&path, &good).unwrap();
    assert!(has_training(&dir));
    save(&dir, &model::<f32>(), &tokenizer()).unwrap();
    assert!(!has_training(&dir));
    assert!(!std::fs::read_dir(&dir).unwrap().any(|e| e.unwrap().path().extension().is_some_and(|x| x == "tmp")));
    std::fs::remove_dir_all(&dir).unwrap();
}

/// A log sink that fails nothing but copies the model directory once a save has happened.
struct Snapshot {
    from: PathBuf,
    to: PathBuf,
}

impl std::io::Write for Snapshot {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        if has_training(&self.from) && !self.to.exists() {
            std::fs::create_dir_all(&self.to)?;
            for f in std::fs::read_dir(&self.from)? {
                let f = f?;
                std::fs::copy(f.path(), self.to.join(f.file_name()))?;
            }
        }
        Ok(buf.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

fn args(s: &str) -> Vec<String> {
    s.split_whitespace().map(String::from).collect()
}

#[test]
fn cli_resume_end_to_end() {
    let dir = temp_dir("cli");
    let corpus = dir.join("c.txt");
    std::fs::write(&corpus, "abcdefgh".repeat(40)).unwrap();
    let (model, copy) = (dir.join("model"), dir.join("copy"));
    let train_line = format!(
        "train --data {} --out {} --steps 9 --batch 2 --block 8 --layers 1 --heads 2 --embd 16 --warmup 2 --eval-interval 3 --log 1 --save-interval 4",
        corpus.display(),
        model.display()
    );
    run(parse(&args(&train_line)).unwrap(), &mut Snapshot { from: model.clone(), to: copy.clone() }).unwrap();
    assert!(!has_training(&model) && has_training(&copy));

    // an unfinished run is not overwritten by accident
    let mut out = Vec::new();
    let again = train_line.replace(&model.display().to_string(), &copy.display().to_string());
    assert!(matches!(run(parse(&args(&again)).unwrap(), &mut out), Err(Error::Config(_))));
    // nor continued on other data
    let other = dir.join("other.txt");
    std::fs::write(&other, "hgfedcba".repeat(40)).unwrap();
    let resume = |data: &PathBuf| parse(&args(&format!("train --resume {} --data {} --log 1 --save-interval 0", copy.display(), data.display()))).unwrap();
    assert!(matches!(run(resume(&other), &mut out), Err(Error::Data(_))));

    out.clear();
    run(resume(&corpus), &mut out).unwrap();
    let text = String::from_utf8(out).unwrap();
    assert!(text.contains("resuming at step 4 of 9") && text.contains("step     4") && text.contains("saved to"), "{text}");
    assert!(text.contains("tokens from the cache"), "{text}"); // stored by the first run, beside the corpus
    assert!(dir.join("c.txt.cache").is_dir());
    let weights = |d: &PathBuf| std::fs::read(d.join("weights.bin")).unwrap();
    assert_eq!(weights(&model), weights(&copy));
    assert!(matches!(run(resume(&corpus), &mut Vec::new()), Err(Error::Io(_))), "the run is complete");
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn parse_resume_flags() {
    let Command::Resume(r) = parse(&args("train --resume m --data c.csv --key k --save-interval 7 --log 3")).unwrap() else { panic!() };
    assert_eq!((r.dir, r.data, r.key.as_str()), (PathBuf::from("m"), PathBuf::from("c.csv"), "k"));
    assert_eq!((r.save_interval, r.log_interval), (Some(7), 3));
    for (line, expected) in [("", Some(500)), (" --save-interval 20", Some(20)), (" --save-interval 0", None)] {
        let Command::Train(t) = parse(&args(&format!("train --data c.txt{line}"))).unwrap() else { panic!() };
        assert_eq!(t.train.save_interval, expected);
    }
    // the token cache: beside the corpus by default, a directory, or off
    assert_eq!(r.cache, Some(PathBuf::from("c.csv.cache")));
    let Command::Resume(r) = parse(&args("train --resume m --data d/c.txt --cache off")).unwrap() else { panic!() };
    assert_eq!(r.cache, None);
    let Command::Train(t) = parse(&args("train --data d/c.txt")).unwrap() else { panic!() };
    assert_eq!(t.cache, Some(PathBuf::from("d/c.txt.cache")));
    let Command::Train(t) = parse(&args("train --data c.txt --cache /tmp/x")).unwrap() else { panic!() };
    assert_eq!(t.cache, Some(PathBuf::from("/tmp/x")));
    let Command::Train(t) = parse(&args("train --data c.txt --cache off")).unwrap() else { panic!() };
    assert_eq!(t.cache, None);
    assert!(matches!(parse(&args("train --data c.txt --cache")), Err(Error::Config(_))));
    for bad in ["train --resume m", "train --resume m --data c --lr 1", "train --resume m --data c --out x", "train --data c --save-interval x", "train --resume m --data c --grad-accum 2"] {
        assert!(matches!(parse(&args(bad)), Err(Error::Config(_))), "{bad}");
    }
}
