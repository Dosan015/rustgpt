//! The real Qwen3 tokenizer, against a plain-Python reimplementation of the Hugging Face
//! pipeline (tests/fixtures/qwen3_tokens.jsonl, from gen_qwen3_fixtures.py).
//!
//! Needs the model files, which are not in the repository:
//! `RUSTLLM_QWEN3_DIR=/path/to/Qwen3-0.6B cargo test -p rust-llm --release -- --ignored`

use rust_gpt::dataset::json::{self, Json};
use rust_llm::tokenizer::chat::{qwen3_prompt, Message, Role};
use rust_llm::tokenizer::{AddedTokens, Tokenizer};

const FIXTURE: &str = include_str!("fixtures/qwen3_tokens.jsonl");

fn load() -> Tokenizer {
    let dir = std::env::var("RUSTLLM_QWEN3_DIR").expect("set RUSTLLM_QWEN3_DIR to a Qwen3 model directory");
    Tokenizer::from_file(std::path::Path::new(&dir).join("tokenizer.json")).unwrap()
}

#[test]
#[ignore = "needs RUSTLLM_QWEN3_DIR"]
fn matches_the_python_reference() {
    let t = load();
    assert_eq!(t.len(), 151_669);
    for line in FIXTURE.lines() {
        let Json::Array(items) = json::parse(line).unwrap() else { panic!() };
        let text = items[0].as_str().unwrap();
        let mode = if items[1].as_str() == Some("recognise") { AddedTokens::Recognise } else { AddedTokens::AsText };
        let expected: Vec<u32> = items[2..].iter().map(|v| v.as_usize().unwrap() as u32).collect();
        let ids = t.encode(text, mode);
        assert_eq!(ids, expected, "{text:?} ({mode:?})");
        let nfc = rust_llm::unicode::nfc(text);
        assert_eq!(t.decode(&ids, false).unwrap(), nfc, "round trip of {text:?}");
    }
}

#[test]
#[ignore = "needs RUSTLLM_QWEN3_DIR"]
fn special_tokens_and_chat() {
    let t = load();
    assert_eq!(t.added_token_id("<|im_start|>"), Some(151_644));
    assert_eq!(t.added_token_id("<|im_end|>"), Some(151_645));
    assert_eq!(t.added_token_id("<think>"), Some(151_667));
    let prompt = qwen3_prompt(&[Message::new(Role::User, "Сәлем")], true, false);
    let ids = t.encode(&prompt, AddedTokens::Recognise);
    assert_eq!(ids[0], 151_644);
    assert_eq!(t.decode(&ids, true).unwrap(), "user\nСәлем\nassistant\n<think>\n\n</think>\n\n", "only control tokens are skipped");
}

/// Every BPE token, encoded on its own, should come back as itself: a check of the merge
/// order over the whole vocabulary. Tokens that the pre-tokenizer splits (e.g. "a b") or
/// that NFC changes are skipped.
#[test]
#[ignore = "needs RUSTLLM_QWEN3_DIR"]
fn every_token_encodes_to_itself() {
    let t = load();
    let (mut checked, mut failed) = (0, Vec::new());
    for id in 0..151_643u32 {
        let bytes = t.token_bytes(id).unwrap();
        let Ok(text) = std::str::from_utf8(bytes) else { continue };
        if rust_llm::tokenizer::pretokenize::split(text).len() != 1 || rust_llm::unicode::nfc(text) != text {
            continue;
        }
        checked += 1;
        if t.encode(text, AddedTokens::AsText) != [id] {
            failed.push(id);
        }
    }
    eprintln!("{checked} tokens checked, {} do not encode to themselves", failed.len());
    assert!(checked > 100_000);
    assert!(failed.is_empty(), "{:?}", &failed[..failed.len().min(20)]);
}
