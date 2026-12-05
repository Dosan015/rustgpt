//! The Llama 3.2 1B forward pass against an independent f64 numpy reference
//! (tests/fixtures/llama3_1b_logits.json, from gen_qwen3_forward.py).
//!
//! Needs Llama-3.2-1B-Instruct converted to `.rglm` (bf16), which is not in the repository:
//! `RUSTLLM_LLAMA3_RGLM=/path/llama3.2-1b.rglm cargo test -p rust-llm --release -- --ignored`

use rust_gpt::dataset::json::{self, Json};
use rust_llm::qwen3::{Architecture, Qwen3};
use rust_llm::rglm::Rglm;

const FIXTURE: &str = include_str!("fixtures/llama3_1b_logits.json");

fn ids(v: &Json) -> Vec<u32> {
    v.as_array().unwrap().iter().map(|x| x.as_usize().unwrap() as u32).collect()
}

fn pairs(v: &Json) -> Vec<(usize, f64)> {
    v.as_array().unwrap().iter().map(|p| (p.as_array().unwrap()[0].as_usize().unwrap(), p.as_array().unwrap()[1].as_f64().unwrap())).collect()
}

#[test]
#[ignore = "needs RUSTLLM_LLAMA3_RGLM"]
fn matches_the_f64_reference() {
    let path = std::env::var("RUSTLLM_LLAMA3_RGLM").expect("set RUSTLLM_LLAMA3_RGLM");
    let model = Qwen3::load(&Rglm::open(path).unwrap()).unwrap();
    assert_eq!(model.config().architecture, Architecture::Llama);
    assert!(model.config().rope_scaling.is_some());
    let reference = json::parse(FIXTURE).unwrap();
    let prompt = ids(reference.get("prompt").unwrap());

    // the whole prompt at once (batched prefill)
    let mut cache = model.new_cache();
    let logits = model.forward(&prompt, &mut cache).unwrap();
    let mut worst = 0.0f64;
    for (id, want) in pairs(reference.get("top").unwrap()).into_iter().chain(pairs(reference.get("probe").unwrap())) {
        worst = worst.max((f64::from(logits[id]) - want).abs());
    }
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
    let lse = max + logits.iter().map(|&l| (l as f64 - max).exp()).sum::<f64>().ln();
    let lse_error = (lse - reference.get("logsumexp").unwrap().as_f64().unwrap()).abs();
    eprintln!("max |logit − reference| = {worst:.2e}, log-sum-exp error {lse_error:.2e}");
    assert!(worst < 1e-3, "logits differ by {worst} (measured 2.3e-5 when written, bf16 weights)");
    assert!(lse_error < 1e-3);

    // token by token gives the same logits as the batch
    let mut one_by_one = model.new_cache();
    let mut last = Vec::new();
    for &t in &prompt {
        last = model.forward(&[t], &mut one_by_one).unwrap();
    }
    let gap = last.iter().zip(&logits).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    assert!(gap < 1e-3, "batched and incremental logits differ by {gap}");

    // greedy continuation, with the KV cache
    let expected = ids(reference.get("greedy").unwrap());
    let mut next = logits;
    let mut got = Vec::new();
    for _ in 0..expected.len() {
        let id = next.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0 as u32;
        got.push(id);
        next = model.forward(&[id], &mut cache).unwrap();
    }
    assert_eq!(got, expected);
    assert_eq!(cache.len(), prompt.len() + expected.len());
}
