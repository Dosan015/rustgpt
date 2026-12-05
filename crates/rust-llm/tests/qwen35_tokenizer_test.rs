//! The real Qwen3.5-Kazakh tokenizer (16 000 Kazakh words added as `normalized` tokens)
//! against a plain-Python reimplementation of the Hugging Face pipeline, which agrees with
//! the `tokenizers` package (tests/fixtures/qwen35_tokens.jsonl, from gen_qwen35_fixtures.py),
//! and its chat template's recognition.
//!
//! Needs the model files, which are not in the repository:
//! `RUSTLLM_QWEN35_DIR=/path/to/Qwen3.5-4B-Kazakh cargo test -p rust-llm --release -- --ignored`

use std::path::PathBuf;
use std::time::Instant;

use rust_gpt::dataset::json::{self, Json};
use rust_llm::tokenizer::chat::{ChatTemplate, Message, Role};
use rust_llm::tokenizer::{AddedTokens, Tokenizer};

const FIXTURE: &str = include_str!("fixtures/qwen35_tokens.jsonl");

fn dir() -> PathBuf {
    PathBuf::from(std::env::var("RUSTLLM_QWEN35_DIR").expect("set RUSTLLM_QWEN35_DIR to a Qwen3.5-Kazakh model directory"))
}

fn load() -> Tokenizer {
    Tokenizer::from_model_path(dir()).unwrap()
}

#[test]
#[ignore = "needs RUSTLLM_QWEN35_DIR"]
fn matches_the_python_reference() {
    let t = load();
    assert_eq!(t.len(), 264_077);
    let mut lines = 0;
    for line in FIXTURE.lines() {
        let Json::Array(items) = json::parse(line).unwrap() else { panic!() };
        let text = items[0].as_str().unwrap();
        let mode = if items[1].as_str() == Some("recognise") { AddedTokens::Recognise } else { AddedTokens::AsText };
        let expected: Vec<u32> = items[2..].iter().map(|v| v.as_usize().unwrap() as u32).collect();
        assert_eq!(t.encode(text, mode), expected, "{text:?} ({mode:?})");
        lines += 1;
    }
    assert_eq!(lines, 36);
}

#[test]
#[ignore = "needs RUSTLLM_QWEN35_DIR"]
fn special_tokens_and_chat() {
    let t = load();
    assert_eq!(t.bos_token(), None);
    assert_eq!(t.added_token_id("<|im_end|>"), Some(248_046));
    assert_eq!(t.added_token_id(" бойынша"), Some(248_080));
    assert!(t.is_special(248_046) && !t.is_special(248_080));
    let source = std::fs::read_to_string(dir().join("chat_template.jinja")).unwrap();
    assert_eq!(ChatTemplate::from_jinja(&source).unwrap(), ChatTemplate::Qwen35);
    let messages = [Message::new(Role::User, "Абай кім?")];
    for think in [false, true] {
        let text = ChatTemplate::Qwen35.render(&messages, true, think);
        assert_eq!(ChatTemplate::Qwen35.encode(&t, &messages, true, think), t.encode(&text, AddedTokens::Recognise), "{text}");
    }
}

/// Matching 16 000 added words must not make encoding slow.
#[test]
#[ignore = "needs RUSTLLM_QWEN35_DIR"]
fn encoding_stays_fast() {
    let t = load();
    let text = "Қазақстан Республикасы — Орталық Азиядағы мемлекет. Заң бойынша білім туралы. ".repeat(2000);
    let start = Instant::now();
    let ids = t.encode(&text, AddedTokens::AsText);
    let took = start.elapsed();
    eprintln!("{} chars → {} tokens in {took:?}", text.chars().count(), ids.len());
    assert_eq!(t.decode(&ids, false).unwrap(), text);
    assert!(took.as_secs_f64() < 2.0, "{took:?}");
}
