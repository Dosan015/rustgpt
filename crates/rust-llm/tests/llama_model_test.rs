//! The Llama architecture on a tiny random checkpoint (tests/fixtures/llama_tiny, from
//! gen_llama_tiny.py: tied embeddings, no head_dim, Llama 3 RoPE scaling) against the f64
//! numpy reference, plus Llama-specific configuration cases.

mod common;

use common::TempDir;
use rust_gpt::dataset::json::{self, Json};
use rust_llm::checkpoint::Checkpoint;
use rust_llm::convert::{convert, Options, Target};
use rust_llm::qwen3::{Architecture, Qwen3, Qwen3Config, RopeScaling};
use rust_llm::rglm::Rglm;
use rust_llm::Error;

const TINY: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/llama_tiny");
const EXPECTED: &str = include_str!("fixtures/llama_tiny/expected.json");
const CONFIG: &str = include_str!("fixtures/llama_tiny/config.json");

fn floats(v: &Json) -> Vec<f64> {
    v.as_array().unwrap().iter().map(|x| x.as_f64().unwrap()).collect()
}

fn tiny(dir: &TempDir, target: Target) -> Qwen3 {
    let out = dir.join("tiny.rglm");
    let metadata = vec![("config.json".to_string(), CONFIG.to_string())];
    convert(&Checkpoint::open(TINY).unwrap(), &out, &Options { target, metadata, ..Options::default() }).unwrap();
    Qwen3::load(&Rglm::open(&out).unwrap()).unwrap()
}

fn max_gap(got: &[f32], want: &[f64]) -> f64 {
    assert_eq!(got.len(), want.len());
    got.iter().zip(want).map(|(&g, &w)| (f64::from(g) - w).abs()).fold(0.0, f64::max)
}

fn prompt(expected: &Json) -> Vec<u32> {
    expected.get("prompt").unwrap().as_array().unwrap().iter().map(|v| v.as_usize().unwrap() as u32).collect()
}

#[test]
fn matches_the_reference() {
    let expected = json::parse(EXPECTED).unwrap();
    let prompt = prompt(&expected);
    let want = floats(expected.get("logits").unwrap());
    let want_prefix = floats(expected.get("prefix_logits").unwrap());
    // logits reach ±15 after 80 positions: 5e-5 is a few f32 roundings
    let tolerance = 5e-5;
    for target in [Target::Keep, Target::F32] {
        let dir = TempDir::new("llama-tiny");
        let model = tiny(&dir, target);
        let c = model.config();
        assert_eq!((c.architecture, c.head_dim, c.tie_word_embeddings), (Architecture::Llama, 8, true));
        let logits = model.forward(&prompt, &mut model.new_cache()).unwrap();
        assert!(max_gap(&logits, &want) < tolerance, "{target:?}: {}", max_gap(&logits, &want));
        // prefix, then one token at a time past the original context of 64
        let mut cache = model.new_cache();
        assert!(max_gap(&model.forward(&prompt[..3], &mut cache).unwrap(), &want_prefix) < tolerance);
        let mut last = Vec::new();
        for &t in &prompt[3..] {
            last = model.forward(&[t], &mut cache).unwrap();
        }
        assert!(max_gap(&last, &want) < tolerance, "incremental {target:?}: {}", max_gap(&last, &want));
    }
}

#[test]
fn rope_scaling_matters() {
    // Without the scaling the long prompt gives clearly different logits.
    let expected = json::parse(EXPECTED).unwrap();
    let dir = TempDir::new("llama-unscaled");
    let out = dir.join("tiny.rglm");
    let unscaled = CONFIG.replace("\"rope_type\": \"llama3\"", "\"rope_type\": \"llama3\", \"factor\": 1.0, \"x\": 0").replace("\"factor\": 8.0,", "");
    let metadata = vec![("config.json".to_string(), unscaled)];
    convert(&Checkpoint::open(TINY).unwrap(), &out, &Options { target: Target::Keep, metadata, ..Options::default() }).unwrap();
    let model = Qwen3::load(&Rglm::open(&out).unwrap()).unwrap();
    assert_eq!(model.config().rope_scaling.unwrap().factor, 1.0);
    let logits = model.forward(&prompt(&expected), &mut model.new_cache()).unwrap();
    assert!(max_gap(&logits, &floats(expected.get("logits").unwrap())) > 1e-3);
}

#[test]
fn scaled_frequencies() {
    let s = RopeScaling { factor: 8.0, low_freq_factor: 1.0, high_freq_factor: 4.0, original_max_position_embeddings: 64.0 };
    let mut f = vec![1.0, 0.1, 0.01, 0.001];
    s.apply(&mut f);
    // from tests/fixtures/qwen3_reference.py (llama3_scaled), an independent numpy version
    let want = [1.0, 0.013_042_256_043_820_465, 0.001_25, 0.000_125];
    for (g, w) in f.iter().zip(want) {
        assert!((g - w).abs() < 1e-15 * w.max(1e-3), "{g} vs {w}");
    }
    let c = Qwen3Config::from_json(CONFIG).unwrap();
    assert_eq!(c.inv_freq().len(), 4);
    assert_eq!(c.inv_freq()[2], 0.001_25);
}

fn config_with(edit: &str, value: &str) -> String {
    let mut root = json::parse(CONFIG).unwrap();
    let Json::Object(fields) = &mut root else { panic!() };
    let parsed = json::parse(value).unwrap();
    match fields.iter_mut().find(|(k, _)| k == edit) {
        Some((_, v)) => *v = parsed,
        None => fields.push((edit.to_string(), parsed)),
    }
    root.to_string()
}

#[test]
fn config_validation() {
    let c = Qwen3Config::from_json(CONFIG).unwrap();
    assert_eq!((c.architecture, c.hidden_size, c.num_heads, c.head_dim), (Architecture::Llama, 32, 4, 8));
    // an explicit head_dim wins
    assert_eq!(Qwen3Config::from_json(&config_with("head_dim", "16")).unwrap().head_dim, 16);
    assert_eq!(Qwen3Config::from_json(&config_with("rope_scaling", "null")).unwrap().rope_scaling, None);
    let config_errors = [
        ("mlp_bias", "true", "mlp_bias"),
        ("attention_bias", "true", "attention_bias"),
        ("rope_scaling", "{\"rope_type\":\"yarn\",\"factor\":4.0}", "rope_scaling"),
        ("rope_scaling", "{\"rope_type\":\"llama3\",\"factor\":8.0,\"low_freq_factor\":4.0,\"high_freq_factor\":1.0,\"original_max_position_embeddings\":64}", "high_freq_factor"),
        ("num_attention_heads", "3", "multiple"),
        ("head_dim", "7", "even"),
    ];
    for (key, value, needle) in config_errors {
        match Qwen3Config::from_json(&config_with(key, value)) {
            Err(Error::Config(m)) => assert!(m.contains(needle), "{key}: {m}"),
            other => panic!("{key}: {other:?}"),
        }
    }
    let format_errors = [("rope_scaling", "{\"rope_type\":\"llama3\",\"factor\":8.0}"), ("head_dim", "0")];
    for (key, value) in format_errors {
        assert!(matches!(Qwen3Config::from_json(&config_with(key, value)), Err(Error::Format(_))), "{key}: {value}");
    }
    // Qwen3 still needs head_dim and accepts no RoPE scaling
    let qwen = config_with_text(&CONFIG.replace("\"llama\"", "\"qwen3\""), "rope_scaling", "null");
    assert!(matches!(Qwen3Config::from_json(&qwen), Err(Error::Format(m)) if m.contains("head_dim")));
    let qwen_scaled = config_with_text(&qwen, "rope_scaling", &config_text_field(CONFIG, "rope_scaling"));
    assert!(matches!(Qwen3Config::from_json(&qwen_scaled), Err(Error::Config(m)) if m.contains("rope_scaling")));
}

fn config_text_field(text: &str, key: &str) -> String {
    json::parse(text).unwrap().get(key).unwrap().to_string()
}

#[test]
fn qwen3_needs_its_norms_llama_ignores_them() {
    // A Llama checkpoint lacks q_norm/k_norm: loading it as Qwen3 reports the missing tensor.
    let dir = TempDir::new("llama-as-qwen");
    let out = dir.join("tiny.rglm");
    let qwen = CONFIG.replace("\"llama\"", "\"qwen3\"").replace("\"mlp_bias\"", "\"head_dim\": 8, \"mlp_bias\"");
    let qwen = config_with_text(&qwen, "rope_scaling", "null");
    let metadata = vec![("config.json".to_string(), qwen)];
    convert(&Checkpoint::open(TINY).unwrap(), &out, &Options { target: Target::Keep, metadata, ..Options::default() }).unwrap();
    assert!(matches!(Qwen3::load(&Rglm::open(&out).unwrap()), Err(Error::Config(m)) if m.contains("q_norm")));
}

fn config_with_text(text: &str, edit: &str, value: &str) -> String {
    let mut root = json::parse(text).unwrap();
    let Json::Object(fields) = &mut root else { panic!() };
    fields.iter_mut().find(|(k, _)| k == edit).unwrap().1 = json::parse(value).unwrap();
    root.to_string()
}
