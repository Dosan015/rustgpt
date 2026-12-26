//! The real Phi-3 tokenizer (Llama 2's SentencePiece with added tokens that take the white space
//! after them along: `rstrip`) and its chat template, against a plain-Python reimplementation of
//! the Hugging Face pipeline (tests/fixtures/phi3_tokens.jsonl, from gen_phi3_fixtures.py, which
//! agrees with the `tokenizers` package).
//!
//! Needs the tokenizer, which is not in the repository (`microsoft/Phi-3-mini-4k-instruct`):
//! `RUSTLLM_PHI3_DIR=/path/to/Phi-3-mini-4k-instruct cargo test -p rust-llm --release -- --ignored`

use std::path::PathBuf;

use rust_gpt::dataset::json::{self, Json};
use rust_llm::tokenizer::chat::{ChatTemplate, Message, Role};
use rust_llm::tokenizer::{AddedTokens, Tokenizer};

const TOKENS: &str = include_str!("fixtures/phi3_tokens.jsonl");
const CHAT: &str = include_str!("fixtures/phi3_chat.jsonl");

fn load() -> Tokenizer {
    let dir = PathBuf::from(std::env::var("RUSTLLM_PHI3_DIR").expect("set RUSTLLM_PHI3_DIR to a Phi-3 tokenizer directory"));
    Tokenizer::from_model_path(dir).unwrap()
}

fn ids(items: &[Json]) -> Vec<u32> {
    items.iter().map(|v| v.as_usize().unwrap() as u32).collect()
}

#[test]
#[ignore = "needs RUSTLLM_PHI3_DIR"]
fn matches_the_python_reference() {
    let t = load();
    assert!(t.is_sentencepiece());
    // no first token: Phi-3's post-processor adds none
    assert_eq!((t.len(), t.bos_token()), (32_011, None));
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
    let end = t.added_token_id("<|end|>").unwrap();
    let mut chats = 0;
    for line in TOKENS.lines() {
        let Json::Array(items) = json::parse(line).unwrap() else { panic!() };
        if items[0].as_str() == Some("chat") {
            let i = items[1].as_usize().unwrap();
            let messages = &conversations[i];
            let got = ChatTemplate::Phi3.encode(&t, messages, true, false);
            if messages.iter().any(|m| m.content.contains("<|end|>")) {
                // transformers recognises control tokens inside messages; here they stay text
                assert_eq!(got.iter().filter(|&&id| id == end).count(), messages.len(), "one <|end|> per message: the template's");
            } else {
                assert_eq!(got, ids(&items[2..]), "conversation {i}");
            }
            chats += 1;
            continue;
        }
        let text = items[0].as_str().unwrap();
        let mode = if items[1].as_str() == Some("recognise") { AddedTokens::Recognise } else { AddedTokens::AsText };
        assert_eq!(t.encode(text, mode), ids(&items[2..]), "{text:?} ({mode:?})");
    }
    // the last conversation (without a generation prompt) is rendered only
    assert_eq!(chats, conversations.len() - 1);
}
