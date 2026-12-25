//! A real Gemma 3 model (gemma-3-1b-it, bf16: sliding window 512 on five layers of six, the two
//! RoPE bases) on the graph engine against the independent f64 numpy reference
//! (tests/fixtures/gemma3_1b_logits.json, from gen_qwen3_forward.py). The prompt is a 703-token
//! conversation in the model's chat format, so the window cuts off keys.
//!
//! Needs the model converted to `.rglm` (`rustllm convert --input unsloth/gemma-3-1b-it`), which
//! is not in the repository:
//! `RUSTLLM_GEMMA3_RGLM=/path/gemma3-1b.rglm cargo test -p rust-llm --release -- --ignored`

use rust_gpt::dataset::json::{self, Json};
use rust_llm::graph::Graph;
use rust_llm::qwen3::{Architecture, Qwen3Config};
use rust_llm::rglm::Rglm;

const FIXTURE: &str = include_str!("fixtures/gemma3_1b_logits.json");

fn ids(v: &Json) -> Vec<u32> {
    v.as_array().unwrap().iter().map(|x| x.as_usize().unwrap() as u32).collect()
}

fn pairs(v: &Json) -> Vec<(usize, f64)> {
    v.as_array().unwrap().iter().map(|p| (p.as_array().unwrap()[0].as_usize().unwrap(), p.as_array().unwrap()[1].as_f64().unwrap())).collect()
}

#[test]
#[ignore = "needs RUSTLLM_GEMMA3_RGLM"]
fn matches_the_f64_reference() {
    let path = std::env::var("RUSTLLM_GEMMA3_RGLM").expect("set RUSTLLM_GEMMA3_RGLM");
    let file = Rglm::open(path).unwrap();
    let c = Qwen3Config::from_rglm(&file).unwrap();
    assert_eq!((c.architecture, c.windows[0], c.windows[5]), (Architecture::Gemma3, Some(512), None));
    let graph = Graph::load(&file, None).unwrap();
    let reference = json::parse(FIXTURE).unwrap();
    let prompt = ids(reference.get("prompt").unwrap());
    assert!(prompt.len() > 512);

    let mut state = graph.new_state();
    let logits = graph.run_cpu(&prompt, &mut state).unwrap();
    let mut worst = 0.0f64;
    for (id, want) in pairs(reference.get("top").unwrap()).into_iter().chain(pairs(reference.get("probe").unwrap())) {
        worst = worst.max((f64::from(logits[id]) - want).abs());
    }
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
    let lse = max + logits.iter().map(|&l| (l as f64 - max).exp()).sum::<f64>().ln();
    let lse_error = (lse - reference.get("logsumexp").unwrap().as_f64().unwrap()).abs();
    eprintln!("max |logit − reference| = {worst:.2e}, log-sum-exp error {lse_error:.2e}");
    assert!(worst < 1e-3, "logits differ by {worst}");
    assert!(lse_error < 1e-3);

    // token by token gives the same logits as the whole prompt
    let mut one_by_one = graph.new_state();
    let mut last = Vec::new();
    for &t in &prompt {
        last = graph.run_cpu(&[t], &mut one_by_one).unwrap();
    }
    let gap = last.iter().zip(&logits).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    assert!(gap < 1e-3, "whole-prompt and incremental logits differ by {gap}");

    // greedy continuation
    let expected = ids(reference.get("greedy").unwrap());
    let mut next = logits;
    let mut got = Vec::new();
    for _ in 0..expected.len() {
        let id = next.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0 as u32;
        got.push(id);
        next = graph.run_cpu(&[id], &mut state).unwrap();
    }
    assert_eq!(got, expected);
    assert_eq!(state.len(), prompt.len() + expected.len());
}
