//! The real Llama 2 SentencePiece tokenizer (from llama2.c's stories15M, `Xenova/llama2.c-stories15M`),
//! against a plain-Python reimplementation of the Hugging Face pipeline
//! (tests/fixtures/llama2_tokens.jsonl, from gen_llama2_fixtures.py).
//!
//! Needs the model files, which are not in the repository:
//! `RUSTLLM_LLAMA2_DIR=/path/to/llama2.c-stories15M cargo test -p rust-llm --release -- --ignored`

use std::path::PathBuf;

use rust_gpt::dataset::json::{self, Json};
use rust_llm::tokenizer::{AddedTokens, Tokenizer};

const FIXTURE: &str = include_str!("fixtures/llama2_tokens.jsonl");

fn load() -> Tokenizer {
    let dir = PathBuf::from(std::env::var("RUSTLLM_LLAMA2_DIR").expect("set RUSTLLM_LLAMA2_DIR to a Llama 2 tokenizer directory"));
    Tokenizer::from_model_path(dir).unwrap()
}

#[test]
#[ignore = "needs RUSTLLM_LLAMA2_DIR"]
fn matches_the_python_reference() {
    let t = load();
    assert!(t.is_sentencepiece());
    assert_eq!(t.len(), 32_000);
    assert_eq!(t.bos_token(), Some(1));
    for line in FIXTURE.lines() {
        let Json::Array(items) = json::parse(line).unwrap() else { panic!() };
        let text = items[0].as_str().unwrap();
        let mode = if items[1].as_str() == Some("recognise") { AddedTokens::Recognise } else { AddedTokens::AsText };
        let expected: Vec<u32> = items[2..].iter().map(|v| v.as_usize().unwrap() as u32).collect();
        let ids = t.encode(text, mode);
        assert_eq!(ids, expected, "{text:?} ({mode:?})");
        // Recognised added tokens give the next piece its own "▁" (Hugging Face's legacy
        // Llama behaviour), and a "▁" in the text decodes as a space, so only plain text
        // without "▁" comes back unchanged.
        if mode == AddedTokens::AsText && !text.contains('\u{2581}') {
            assert_eq!(t.decode(&ids, false).unwrap(), text, "round trip of {text:?}");
        }
    }
}
