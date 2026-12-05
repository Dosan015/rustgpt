//! The real Llama 3.2 tokenizer, against a plain-Python reimplementation of the Hugging Face
//! pipeline (tests/fixtures/llama3_tokens.jsonl, from gen_llama3_fixtures.py), and its chat
//! template's recognition.
//!
//! Needs the model files, which are not in the repository:
//! `RUSTLLM_LLAMA3_DIR=/path/to/Llama-3.2-1B-Instruct cargo test -p rust-llm --release -- --ignored`

use std::path::PathBuf;

use rust_gpt::dataset::json::{self, Json};
use rust_llm::tokenizer::chat::{ChatTemplate, Message, Role};
use rust_llm::tokenizer::pretokenize::{split_with, Pattern};
use rust_llm::tokenizer::{AddedTokens, Tokenizer};

const FIXTURE: &str = include_str!("fixtures/llama3_tokens.jsonl");

fn dir() -> PathBuf {
    PathBuf::from(std::env::var("RUSTLLM_LLAMA3_DIR").expect("set RUSTLLM_LLAMA3_DIR to a Llama 3.2 Instruct model directory"))
}

fn load() -> Tokenizer {
    Tokenizer::from_model_path(dir()).unwrap()
}

#[test]
#[ignore = "needs RUSTLLM_LLAMA3_DIR"]
fn matches_the_python_reference() {
    let t = load();
    assert_eq!(t.len(), 128_256);
    for line in FIXTURE.lines() {
        let Json::Array(items) = json::parse(line).unwrap() else { panic!() };
        let text = items[0].as_str().unwrap();
        let mode = if items[1].as_str() == Some("recognise") { AddedTokens::Recognise } else { AddedTokens::AsText };
        let expected: Vec<u32> = items[2..].iter().map(|v| v.as_usize().unwrap() as u32).collect();
        let ids = t.encode(text, mode);
        assert_eq!(ids, expected, "{text:?} ({mode:?})");
        assert_eq!(t.decode(&ids, false).unwrap(), text, "round trip of {text:?} (no normalizer)");
    }
}

#[test]
#[ignore = "needs RUSTLLM_LLAMA3_DIR"]
fn special_tokens_and_chat() {
    let t = load();
    assert_eq!(t.bos_token(), Some(128_000));
    assert_eq!(t.added_token_id("<|eot_id|>"), Some(128_009));
    assert_eq!(t.encode_document("Hi")[0], 128_000);
    let source = std::fs::read_to_string(dir().join("chat_template.jinja")).unwrap();
    let template = ChatTemplate::from_jinja(&source).unwrap();
    assert_eq!(template, ChatTemplate::Llama3);
    let ids = template.encode_on("05 Dec 2026", &t, &[Message::new(Role::User, "Сәлем")], true, false);
    assert_eq!(ids[..2], [128_000, 128_006], "<|begin_of_text|><|start_header_id|>");
    assert_eq!(ids[ids.len() - 2..], [128_007, 271], "<|end_header_id|> then \"\\n\\n\"");
    let text = t.decode(&ids, true).unwrap();
    assert_eq!(text, "system\n\nCutting Knowledge Date: December 2023\nToday Date: 05 Dec 2026\n\nuser\n\nСәлемassistant\n\n");
}

/// Every BPE token, encoded on its own, comes back as itself (with ignore_merges this
/// checks the vocabulary lookup); tokens the pre-tokenizer splits are skipped.
#[test]
#[ignore = "needs RUSTLLM_LLAMA3_DIR"]
fn every_token_encodes_to_itself() {
    let t = load();
    let (mut checked, mut failed) = (0, Vec::new());
    for id in 0..128_000u32 {
        let Ok(text) = std::str::from_utf8(t.token_bytes(id).unwrap()) else { continue };
        if split_with(text, Pattern::Llama3).len() != 1 {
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
