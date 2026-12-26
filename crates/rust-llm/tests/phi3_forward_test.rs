//! A real Phi-3 model (microsoft/Phi-3-mini-4k-instruct, bf16 weights) on the graph engine against
//! the independent f64 numpy reference (tests/fixtures/phi3_mini_logits.json, from
//! gen_qwen3_forward.py with qwen3_reference.py, whose Phi-3 path agrees with transformers on the
//! tiny fixture). The prompt is a question in Phi-3's chat format.
//!
//! Needs the model converted to `.rglm` (`rustllm convert --input microsoft/Phi-3-mini-4k-instruct`),
//! which is not in the repository:
//! `RUSTLLM_PHI3_RGLM=/path/phi3.rglm cargo test -p rust-llm --release -- --ignored`

use rust_gpt::dataset::json::{self, Json};
use rust_llm::graph::Graph;
use rust_llm::qwen3::{Architecture, Qwen3Config};
use rust_llm::rglm::Rglm;

const FIXTURE: &str = include_str!("fixtures/phi3_mini_logits.json");

fn ids(v: &Json) -> Vec<u32> {
    v.as_array().unwrap().iter().map(|x| x.as_usize().unwrap() as u32).collect()
}

fn pairs(v: &Json) -> Vec<(usize, f64)> {
    v.as_array().unwrap().iter().map(|p| (p.as_array().unwrap()[0].as_usize().unwrap(), p.as_array().unwrap()[1].as_f64().unwrap())).collect()
}

#[test]
#[ignore = "needs RUSTLLM_PHI3_RGLM"]
fn matches_the_f64_reference() {
    let path = std::env::var("RUSTLLM_PHI3_RGLM").expect("set RUSTLLM_PHI3_RGLM");
    let file = Rglm::open(path).unwrap();
    let c = Qwen3Config::from_rglm(&file).unwrap();
    assert_eq!((c.architecture, c.windows[0], c.head_dim), (Architecture::Phi3, Some(2047), 96));
    let graph = Graph::load(&file, None).unwrap();
    let reference = json::parse(FIXTURE).unwrap();
    let prompt = ids(reference.get("prompt").unwrap());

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
}
