//! Qwen3.5-4B-Kazakh against the independent f64 numpy reference (gen_qwen3_forward.py).
//!
//! In bf16 the 4B model needs more RAM than the 8 GB machine it was written on, so the exact
//! check runs on its first 8 layers (6 DeltaNet, 2 attention; make_slice.py, converted with
//! `--dtype keep`), and the whole model is checked in Q8 with tolerances for quantisation:
//! `RUSTLLM_QWEN35_SLICE_RGLM=slice8.rglm RUSTLLM_QWEN35_RGLM=qwen3.5-4b-q8.rglm
//! cargo test -p rust-llm --release -- --ignored`

use rust_gpt::dataset::json::{self, Json};
use rust_llm::qwen3::{Architecture, Qwen3};
use rust_llm::rglm::Rglm;
use rust_llm::tokenizer::chat::{ChatTemplate, Message, Role};
use rust_llm::tokenizer::Tokenizer;

const SLICE: &str = include_str!("fixtures/qwen35_slice8_logits.json");
const FULL: &str = include_str!("fixtures/qwen35_4b_logits.json");

fn ids(v: &Json) -> Vec<u32> {
    v.as_array().unwrap().iter().map(|x| x.as_usize().unwrap() as u32).collect()
}

fn pairs(v: &Json) -> Vec<(usize, f64)> {
    v.as_array().unwrap().iter().map(|p| (p.as_array().unwrap()[0].as_usize().unwrap(), p.as_array().unwrap()[1].as_f64().unwrap())).collect()
}

fn argmax(logits: &[f32]) -> u32 {
    logits.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0 as u32
}

/// Largest gap at the reference's top and probe ids, and the log-sum-exp error.
fn errors(logits: &[f32], reference: &Json) -> (f64, f64) {
    let worst = pairs(reference.get("top").unwrap())
        .into_iter()
        .chain(pairs(reference.get("probe").unwrap()))
        .map(|(id, want)| (f64::from(logits[id]) - want).abs())
        .fold(0.0, f64::max);
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
    let lse = max + logits.iter().map(|&l| (l as f64 - max).exp()).sum::<f64>().ln();
    (worst, (lse - reference.get("logsumexp").unwrap().as_f64().unwrap()).abs())
}

fn load(var: &str) -> (Qwen3, Tokenizer) {
    let path = std::env::var(var).unwrap_or_else(|_| panic!("set {var}"));
    let file = Rglm::open(&path).unwrap();
    let model = Qwen3::load(&file).unwrap();
    assert_eq!(model.config().architecture, Architecture::Qwen35);
    (model, Tokenizer::from_model_path(&path).unwrap())
}

/// The prompt is the chat template's encoding of the question (thinking off).
fn check_prompt(tok: &Tokenizer, prompt: &[u32]) {
    let question = [Message::new(Role::User, "Қазақстанның астанасы қай қала? Бір сөйлеммен жауап бер.")];
    assert_eq!(ChatTemplate::Qwen35.encode(tok, &question, true, false), prompt);
}

#[test]
#[ignore = "needs RUSTLLM_QWEN35_SLICE_RGLM"]
fn first_layers_match_the_f64_reference() {
    let (model, tok) = load("RUSTLLM_QWEN35_SLICE_RGLM");
    assert_eq!(model.config().num_layers, 8);
    let reference = json::parse(SLICE).unwrap();
    let prompt = ids(reference.get("prompt").unwrap());
    check_prompt(&tok, &prompt);

    let mut cache = model.new_cache();
    let logits = model.forward(&prompt, &mut cache).unwrap();
    let (worst, lse_error) = errors(&logits, &reference);
    eprintln!("8 layers, bf16: max |logit − reference| = {worst:.2e}, log-sum-exp error {lse_error:.2e}");
    assert!(worst < 1e-3 && lse_error < 1e-3, "{worst} {lse_error}");

    // token by token gives the same logits as the batch
    let mut one_by_one = model.new_cache();
    let mut last = Vec::new();
    for &t in &prompt {
        last = model.forward(&[t], &mut one_by_one).unwrap();
    }
    let gap = last.iter().zip(&logits).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    assert!(gap < 1e-3, "batched and incremental logits differ by {gap}");

    let expected = ids(reference.get("greedy").unwrap());
    let mut next = logits;
    let mut got = Vec::new();
    for _ in 0..expected.len() {
        got.push(argmax(&next));
        next = model.forward(&[*got.last().unwrap()], &mut cache).unwrap();
    }
    assert_eq!(got, expected);
}

#[test]
#[ignore = "needs RUSTLLM_QWEN35_RGLM"]
fn quantised_model_follows_the_f64_reference() {
    let (model, tok) = load("RUSTLLM_QWEN35_RGLM");
    let reference = json::parse(FULL).unwrap();
    let prompt = ids(reference.get("prompt").unwrap());
    check_prompt(&tok, &prompt);
    let mut cache = model.new_cache();
    let logits = model.forward(&prompt, &mut cache).unwrap();
    let (worst, lse_error) = errors(&logits, &reference);
    eprintln!("32 layers, Q8: max |logit − reference| = {worst:.2e}, log-sum-exp error {lse_error:.2e}");
    assert!(worst < 1.0 && lse_error < 0.5, "{worst} {lse_error}");
    // the same answer, greedily
    let expected = ids(reference.get("greedy").unwrap());
    let mut next = logits;
    let mut got = Vec::new();
    for _ in 0..expected.len() {
        got.push(argmax(&next));
        next = model.forward(&[*got.last().unwrap()], &mut cache).unwrap();
    }
    eprintln!("greedy: {:?}", tok.decode(&got, false).unwrap());
    assert_eq!(got, expected);
}
