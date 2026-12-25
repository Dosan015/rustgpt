//! The real Gemma 3 tokenizer (SentencePiece as Hugging Face converts it: spaces replaced by `▁`,
//! nothing put in front, no space stripped when decoding; 6406 non-special added tokens that are
//! also vocabulary entries) and its chat template, against a plain-Python reimplementation of the
//! Hugging Face pipeline (tests/fixtures/gemma3_tokens.jsonl, from gen_gemma3_fixtures.py, which
//! agrees with the `tokenizers` package).
//!
//! Needs the model directory, which is not in the repository (`unsloth/gemma-3-1b-it`:
//! tokenizer.json, tokenizer_config.json):
//! `RUSTLLM_GEMMA3_DIR=/path/to/gemma-3-1b-it cargo test -p rust-llm --release -- --ignored`

use std::path::PathBuf;

use rust_gpt::dataset::json::{self, Json};
use rust_llm::tokenizer::chat::{ChatTemplate, Message, Role};
use rust_llm::tokenizer::{AddedTokens, Tokenizer};

const TOKENS: &str = include_str!("fixtures/gemma3_tokens.jsonl");
const CHAT: &str = include_str!("fixtures/gemma3_chat.jsonl");

fn dir() -> PathBuf {
    PathBuf::from(std::env::var("RUSTLLM_GEMMA3_DIR").expect("set RUSTLLM_GEMMA3_DIR to a Gemma 3 model directory"))
}

fn ids(items: &[Json]) -> Vec<u32> {
    items.iter().map(|v| v.as_usize().unwrap() as u32).collect()
}

#[test]
#[ignore = "needs RUSTLLM_GEMMA3_DIR"]
fn matches_the_python_reference() {
    let t = Tokenizer::from_model_path(dir()).unwrap();
    assert!(t.is_sentencepiece());
    // `<image_soft_token>` (262144) is added after the 262 144 BPE entries
    assert_eq!((t.len(), t.bos_token()), (262_145, Some(2)));
    // the model's own template is recognised by its hash
    let config = std::fs::read_to_string(dir().join("tokenizer_config.json")).unwrap();
    assert_eq!(ChatTemplate::detect(|name| (name == "tokenizer_config.json").then_some(config.as_str())).unwrap(), ChatTemplate::Gemma3);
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
    let start_of_turn = t.added_token_id("<start_of_turn>").unwrap();
    let mut chats = 0;
    for line in TOKENS.lines() {
        let Json::Array(items) = json::parse(line).unwrap() else { panic!() };
        if items[0].as_str() == Some("chat") {
            let i = items[1].as_usize().unwrap();
            let messages = &conversations[i];
            let got = ChatTemplate::Gemma3.encode(&t, messages, true, false);
            if messages.iter().any(|m| m.content.contains("<start_of_turn>")) {
                // transformers recognises control tokens inside messages; here they stay text
                let turns = messages.len() + 1; // one per message and the generation prompt
                assert_eq!(got.iter().filter(|&&id| id == start_of_turn).count(), turns, "only the template's turns");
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
        // nothing is put in front and nothing stripped: text decodes as itself (a "▁" in the
        // text decodes as a space)
        assert_eq!(t.decode(&got, false).unwrap(), text.replace('\u{2581}', " "), "round trip of {text:?}");
        assert_eq!(t.encode_continued(text, mode), got, "no first-piece rule");
    }
    assert_eq!(chats, conversations.len());
}
