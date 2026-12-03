//! The Qwen3 chat format against jinja2 rendering the real `chat_template`
//! (tests/fixtures/qwen3_chat.jsonl, from gen_qwen3_fixtures.py).

use rust_gpt::dataset::json::{self, Json};
use rust_llm::tokenizer::chat::{qwen3_prompt, Message, Role};

const FIXTURE: &str = include_str!("fixtures/qwen3_chat.jsonl");

fn role(name: &str) -> Role {
    match name {
        "system" => Role::System,
        "user" => Role::User,
        "assistant" => Role::Assistant,
        "tool" => Role::Tool,
        other => panic!("{other}"),
    }
}

#[test]
fn matches_jinja2() {
    let mut n = 0;
    for line in FIXTURE.lines() {
        let Json::Array(items) = json::parse(line).unwrap() else { panic!() };
        let messages: Vec<Message> = items[0]
            .as_array()
            .unwrap()
            .iter()
            .map(|m| {
                let pair = m.as_array().unwrap();
                Message::new(role(pair[0].as_str().unwrap()), pair[1].as_str().unwrap())
            })
            .collect();
        let (add, think) = (items[1] == Json::Bool(true), items[2] == Json::Bool(true));
        assert_eq!(qwen3_prompt(&messages, add, think), items[3].as_str().unwrap(), "{line}");
        n += 1;
    }
    assert_eq!(n, 30);
}

#[test]
fn simple_prompt() {
    let p = qwen3_prompt(&[Message::new(Role::User, "Сәлем")], true, false);
    assert_eq!(p, "<|im_start|>user\nСәлем<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n");
    assert_eq!(qwen3_prompt(&[], true, true), "<|im_start|>assistant\n");
    assert_eq!(Role::Tool.name(), "tool");
}
