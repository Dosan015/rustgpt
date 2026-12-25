//! The real Mistral v0.3 tokenizer (SentencePiece as Hugging Face's `Metaspace` pre-tokenizer
//! with `prepend_scheme: "first"`) and its chat template, against a plain-Python reimplementation
//! of the Hugging Face pipeline (tests/fixtures/mistral_tokens.jsonl, from
//! gen_mistral_fixtures.py, which agrees with the `tokenizers` package).
//!
//! Needs the tokenizer, which is not in the repository (`unsloth/mistral-7b-instruct-v0.3`):
//! `RUSTLLM_MISTRAL_DIR=/path/to/mistral-7b-instruct-v0.3 cargo test -p rust-llm --release -- --ignored`

use std::path::PathBuf;

use rust_gpt::dataset::json::{self, Json};
use rust_llm::tokenizer::chat::{ChatTemplate, Message, Role};
use rust_llm::tokenizer::{AddedTokens, Tokenizer};

const TOKENS: &str = include_str!("fixtures/mistral_tokens.jsonl");
const CHAT: &str = include_str!("fixtures/mistral_chat.jsonl");

fn load() -> Tokenizer {
    let dir = PathBuf::from(std::env::var("RUSTLLM_MISTRAL_DIR").expect("set RUSTLLM_MISTRAL_DIR to a Mistral v0.3 tokenizer directory"));
    Tokenizer::from_model_path(dir).unwrap()
}

fn ids(items: &[Json]) -> Vec<u32> {
    items.iter().map(|v| v.as_usize().unwrap() as u32).collect()
}

#[test]
#[ignore = "needs RUSTLLM_MISTRAL_DIR"]
fn matches_the_python_reference() {
    let t = load();
    assert!(t.is_sentencepiece());
    assert_eq!((t.len(), t.bos_token()), (32_768, Some(1)));
    let conversations: Vec<Vec<Message>> = CHAT
        .lines()
        .map(|line| {
            let Json::Array(items) = json::parse(line).unwrap() else { panic!() };
            let role = |r: &str| match r {
                "system" => Role::System,
                "user" => Role::User,
                _ => Role::Assistant,
            };
            items[0].as_array().unwrap().iter().map(|m| Message::new(role(m.get("role").unwrap().as_str().unwrap()), m.get("content").unwrap().as_str().unwrap())).collect()
        })
        .collect();
    let mut chats = 0;
    for line in TOKENS.lines() {
        let Json::Array(items) = json::parse(line).unwrap() else { panic!() };
        if items[0].as_str() == Some("chat") {
            let i = items[1].as_usize().unwrap();
            let messages = &conversations[i];
            let got = ChatTemplate::Mistral.encode(&t, messages, true, false);
            if messages.iter().any(|m| m.content.contains("[INST]")) {
                // transformers recognises control tokens inside messages; here they stay text
                assert_eq!(got.iter().filter(|&&id| id == 3).count(), 1, "one [INST]: the template's");
            } else {
                assert_eq!(got, ids(&items[2..]), "conversation {i}");
            }
            chats += 1;
            continue;
        }
        let text = items[0].as_str().unwrap();
        let mode = if items[1].as_str() == Some("recognise") { AddedTokens::Recognise } else { AddedTokens::AsText };
        let got = t.encode(text, mode);
        assert_eq!(got, ids(&items[2..]), "{text:?} ({mode:?})");
        // one "▁" goes in front unless the text starts with a space, and the decoder strips one
        // leading space (Hugging Face too: " leading space" decodes as "leading space"); a "▁"
        // in the text decodes as a space
        if mode == AddedTokens::AsText && !text.contains('\u{2581}') {
            let want = text.strip_prefix(' ').unwrap_or(text);
            assert_eq!(t.decode(&got, false).unwrap(), want, "round trip of {text:?}");
        }
    }
    assert_eq!(chats, conversations.len());
    // a continuation gets no "▁" of its own; at the start the text does
    assert_eq!(t.encode_continued("Hello", AddedTokens::AsText).len(), t.encode("Hello", AddedTokens::AsText).len());
    assert_ne!(t.encode_continued("Hello", AddedTokens::AsText), t.encode("Hello", AddedTokens::AsText));
}
