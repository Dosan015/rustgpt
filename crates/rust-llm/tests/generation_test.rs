use rust_llm::generation::{penalize_presence, penalize_repetition, GenerationConfig};
use rust_llm::Error;

mod common;

#[test]
fn parses_generation_config() {
    // Qwen3-1.7B's file
    let text = r#"{"bos_token_id":151643,"do_sample":true,"eos_token_id":[151645,151643],"pad_token_id":151643,
                   "temperature":0.6,"top_k":20,"top_p":0.95,"transformers_version":"4.51.0"}"#;
    let expected = GenerationConfig {
        temperature: Some(0.6),
        top_k: Some(20),
        top_p: Some(0.95),
        repetition_penalty: None,
        eos_token_ids: vec![151645, 151643],
    };
    assert_eq!(GenerationConfig::from_json(text).unwrap(), expected);
    assert_eq!(GenerationConfig::from_json("{}").unwrap(), GenerationConfig::default());
    let c = GenerationConfig::from_json(r#"{"do_sample":false,"temperature":0.6,"top_k":0,"top_p":null,"eos_token_id":7,"repetition_penalty":1.1}"#).unwrap();
    assert_eq!((c.temperature, c.top_k, c.top_p), (Some(0.0), None, None));
    assert_eq!((c.repetition_penalty, c.eos_token_ids), (Some(1.1), vec![7]));
    for bad in [
        "{",
        r#"{"temperature":-1}"#,
        r#"{"temperature":"hot"}"#,
        r#"{"top_k":1.5}"#,
        r#"{"top_p":0}"#,
        r#"{"top_p":1.1}"#,
        r#"{"repetition_penalty":0}"#,
        r#"{"eos_token_id":-1}"#,
        r#"{"eos_token_id":["x"]}"#,
        r#"{"eos_token_id":4294967296}"#,
    ] {
        assert!(matches!(GenerationConfig::from_json(bad), Err(Error::Format(m)) if m.starts_with("generation_config.json")), "{bad}");
    }
}

#[test]
fn stop_tokens() {
    let mut spec = common::Spec::new();
    let config = GenerationConfig { eos_token_ids: vec![9, 262, 9], ..Default::default() };
    assert_eq!(config.stop_tokens(&spec.load().unwrap()), [9, 262]);
    spec.added = r#"[{"id":261,"content":"<|endoftext|>"},{"id":262,"content":"<|im_end|>"}]"#.into();
    assert_eq!(config.stop_tokens(&spec.load().unwrap()), [9, 261, 262]);
}

#[test]
fn repetition_penalty() {
    let original = [2.0f32, -1.0, 0.0, 3.0];
    let mut l = original;
    penalize_repetition(&mut l, &[0, 1, 0, 2, 99], 2.0);
    assert_eq!(l, [1.0, -2.0, 0.0, 3.0], "once per token, unknown ids ignored");
    let mut l = original;
    penalize_repetition(&mut l, &[0, 1], 1.0);
    assert_eq!(l, original);
}

#[test]
fn presence_penalty() {
    let original = [2.0f32, -1.0, 0.0, 3.0, f32::NEG_INFINITY];
    let mut l = original;
    penalize_presence(&mut l, &[0, 1, 0, 2, 4, 99], 1.5);
    assert_eq!(l, [0.5, -2.5, -1.5, 3.0, f32::NEG_INFINITY], "once per token, −∞ stays, unknown ids ignored");
    let mut l = original;
    penalize_presence(&mut l, &[3], -1.0);
    assert_eq!(l[3], 4.0, "a negative penalty favours repeats");
    let mut l = original;
    penalize_presence(&mut l, &[0, 1], 0.0);
    assert_eq!(l, original);
}
