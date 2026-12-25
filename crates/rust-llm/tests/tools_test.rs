//! Tools (SPEC §5h P2-8): the calculator, the Hermes tool-call parser, tool definitions and
//! calls in the Qwen3 and farabi templates against jinja2 (tests/fixtures/qwen3_tools_chat.jsonl,
//! from gen_qwen3_tool_fixtures.py), and a conversation with tool rounds on a scripted engine.

mod common;

use rust_gpt::dataset::json::{self, Json};
use rust_gpt::sampling::Sampler;
use rust_llm::qwen3::Qwen3Config;
use rust_llm::session::{ChatOptions, ChatSession, Engine, ToolUse, MAX_TOOL_ROUNDS};
use rust_llm::tokenizer::chat::{ChatTemplate, Message, Role};
use rust_llm::tokenizer::{AddedTokens, Tokenizer};
use rust_llm::tools::{calculate, parse_tool_calls, py_json, Tool, ToolCall};
use rust_llm::{Error, Result};

const FIXTURE: &str = include_str!("fixtures/qwen3_tools_chat.jsonl");
const CONFIG: &str = include_str!("fixtures/qwen3_tiny/config.json");

#[test]
fn exact_results() {
    for (expression, expected) in [
        ("123 * 456", "56088"),
        ("0.1 + 0.2", "0.3"),
        ("1/3", "1/3 ≈ 0.333333333333"),
        ("2/3", "2/3 ≈ 0.666666666667"),
        ("22/7", "22/7 ≈ 3.14285714286"),
        ("-2^2", "-4"),
        ("2^3^2", "512"),
        ("(-2)^3", "-8"),
        ("2^-2", "0.25"),
        ("2 ** 10", "1024"),
        ("2^100", "1267650600228229401496703205376"),
        ("sqrt(144)", "12"),
        ("√(9/4)", "1.5"),
        ("√16 + 1", "5"),
        ("15% * 80", "12"),
        ("12 : 4", "3"),
        ("3,5 × 2", "7"),
        ("7 ÷ 2", "3.5"),
        ("6 · 7", "42"),
        ("10 − 4", "6"),
        ("[1+2]*3", "9"),
        ("1e3 + 1", "1001"),
        ("2.5e-1", "0.25"),
        (".5 * 4", "2"),
        ("10/4", "2.5"),
        ("1/8", "0.125"),
        ("-7/2", "-3.5"),
        ("1/7 * 7", "1"),
        ("0.000001234", "0.000001234"),
        ("+5 - -3", "8"),
        ("  42  ", "42"),
        ("SQRT(49)", "7"),
        ("0^0", "1"),
    ] {
        assert_eq!(calculate(expression).as_deref(), Ok(expected), "{expression}");
    }
}

/// Irrational results and overflow: f64 with 12 significant digits (values checked with
/// Python's `'%.12g' % x`).
#[test]
fn approximate_results() {
    for (expression, expected) in [
        ("sqrt(2)", "≈ 1.41421356237"),
        ("2^0.5", "≈ 1.41421356237"),
        ("2^200", "≈ 1.60693804426e60"),
        ("99999999999999999999 * 99999999999999999999", "≈ 1e40"),
        ("sqrt(2) * sqrt(2)", "≈ 2"),
        ("1 / (2^0.5 * 1000000000)", "≈ 7.07106781187e-10"),
        ("10^50 / 3", "≈ 3.33333333333e49"),
    ] {
        assert_eq!(calculate(expression).as_deref(), Ok(expected), "{expression}");
    }
}

#[test]
fn errors() {
    let deep = format!("{}1{}", "(".repeat(100), ")".repeat(100));
    let long = "1+".repeat(600) + "1";
    for (expression, part) in [
        ("", "empty expression"),
        ("   ", "empty expression"),
        ("(1+2", "expected ')' at the end"),
        ("[1+2)", "expected ']', found ')' at position 5"),
        ("1/0", "division by zero"),
        ("1/(2-2)", "division by zero"),
        ("0^-1", "division by zero"),
        ("sqrt(-1)", "negative number is not a real number"),
        ("(-8)^(1/3)", "fractional power is not a real number"),
        ("abc", "unknown name (only sqrt is known), found 'a' at position 1"),
        ("sqrt 4", "expected '(' after sqrt, found '4' at position 6"),
        ("2 3", "unexpected '3' at position 3"),
        ("1 +", "expected a number at the end"),
        ("* 2", "expected a number, found '*' at position 1"),
        ("2^99999^99", "too large"),
        (deep.as_str(), "nested deeper than 64"),
        (long.as_str(), "longer than 1000 characters"),
    ] {
        let e = calculate(expression).unwrap_err();
        assert!(e.contains(part), "{expression:?}: {e}");
    }
}

#[test]
fn tool_names_definitions_and_runs() {
    assert_eq!(Tool::from_name("calc").unwrap(), Tool::Calculator);
    assert_eq!(Tool::from_name("calculator").unwrap(), Tool::Calculator);
    let Err(Error::Config(e)) = Tool::from_name("search") else { panic!() };
    assert!(e.contains("calc"), "{e}");
    assert_eq!(Tool::Calculator.name(), "calculator");
    // the definition is valid JSON naming the function
    let def = json::parse(Tool::Calculator.definition()).unwrap();
    assert_eq!(def.get("function").and_then(|f| f.get("name")).and_then(Json::as_str), Some("calculator"));
    let run = |args: &str| Tool::Calculator.run(args);
    assert_eq!(run(r#"{"expression": "123 * 456"}"#), "56088");
    assert_eq!(run(r#"{"expression": 7}"#), "7");
    assert_eq!(run(r#"{"expression": "1/0"}"#), "error: division by zero");
    for bad in [r#"{"expr": "1"}"#, "[1]", "not json", r#"{"expression": null}"#] {
        assert_eq!(run(bad), "error: the arguments need an \"expression\" string", "{bad}");
    }
}

#[test]
fn python_json() {
    let j = json::parse(r#"{"a":1,"b":[true,false,null,1.5,-2],"c":"q\"\\\n\t\u0001ә","d":{}}"#).unwrap();
    assert_eq!(py_json(&j), r#"{"a": 1, "b": [true, false, null, 1.5, -2], "c": "q\"\\\n\t\u0001ә", "d": {}}"#);
}

#[test]
fn tool_calls_are_parsed_like_vllm_hermes() {
    let call = |n: &str, a: &str| ToolCall { name: n.into(), arguments: a.into() };
    let one = "<tool_call>\n{\"name\": \"calculator\", \"arguments\": {\"expression\":\"1+1\"}}\n</tool_call>";
    assert_eq!(parse_tool_calls(one), Some((String::new(), vec![call("calculator", r#"{"expression": "1+1"}"#)])));
    let two = "Санайын.\n\n<tool_call>{\"name\": \"a\", \"arguments\": {}}</tool_call>\n<tool_call>\n{\"name\": \"b\"}";
    assert_eq!(parse_tool_calls(two), Some(("Санайын.".into(), vec![call("a", "{}"), call("b", "{}")])));
    for not_a_call in [
        "just text",
        "<tool_call>not json</tool_call>",
        "<tool_call>{\"arguments\": {}}</tool_call>",
        "<tool_call>{\"name\": 1}</tool_call>",
        "<tool_call>{\"name\": \"a\", \"arguments\": \"1+1\"}</tool_call>",
        "<tool_call>[1]</tool_call>",
        "<tool_call>{\"name\": \"a\"}</tool_call><tool_call>bad</tool_call>",
    ] {
        assert_eq!(parse_tool_calls(not_a_call), None, "{not_a_call}");
    }
}

fn role(name: &str) -> Role {
    match name {
        "system" => Role::System,
        "user" => Role::User,
        "assistant" => Role::Assistant,
        "tool" => Role::Tool,
        other => panic!("{other}"),
    }
}

/// `(template, messages, add_generation_prompt, enable_thinking, text)` per fixture line.
fn cases() -> Vec<(ChatTemplate, Vec<Message>, bool, bool, String)> {
    FIXTURE
        .lines()
        .map(|line| {
            let Json::Array(items) = json::parse(line).unwrap() else { panic!() };
            let template = ChatTemplate::from_name(items[0].as_str().unwrap()).unwrap();
            let messages = items[1]
                .as_array()
                .unwrap()
                .iter()
                .map(|m| {
                    let m = m.as_array().unwrap();
                    let calls: Vec<ToolCall> = m[2]
                        .as_array()
                        .unwrap()
                        .iter()
                        .map(|c| {
                            let c = c.as_array().unwrap();
                            ToolCall { name: c[0].as_str().unwrap().into(), arguments: c[1].as_str().unwrap().into() }
                        })
                        .collect();
                    let mut message = Message::new(role(m[0].as_str().unwrap()), m[1].as_str().unwrap());
                    message.tool_calls = calls;
                    message
                })
                .collect();
            (template, messages, items[2] == Json::Bool(true), items[3] == Json::Bool(true), items[4].as_str().unwrap().to_string())
        })
        .collect()
}

#[test]
fn templates_with_tools_match_jinja2() {
    let cases = cases();
    assert_eq!(cases.len(), 42);
    for (template, messages, add, think, text) in cases {
        assert_eq!(template.render_with_tools(&messages, &[Tool::Calculator.definition()], add, think).unwrap(), text, "{template:?} {messages:?}");
    }
}

/// A tokenizer with every control token the templates write (ids 261…).
fn tokenizer() -> Tokenizer {
    let controls = ["<|im_start|>", "<|im_end|>", "<think>", "</think>", "<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>"];
    let mut spec = common::Spec::new();
    let added: Vec<String> = controls.iter().enumerate().map(|(i, t)| format!(r#"{{"id":{},"content":"{t}"}}"#, 261 + i)).collect();
    spec.added = format!("[{}]", added.join(","));
    spec.load().unwrap()
}

#[test]
fn encoding_with_tools_equals_encoding_the_rendered_text() {
    let tok = tokenizer();
    let mut compared = 0;
    for (template, messages, add, think, text) in cases() {
        // tags inside a message are plain text for `encode`
        if messages.iter().any(|m| m.role != Role::Assistant && m.content.contains('<')) {
            continue;
        }
        let ids = template.encode_with_tools(&tok, &messages, &[Tool::Calculator.definition()], add, think).unwrap();
        assert_eq!(ids, tok.encode(&text, AddedTokens::Recognise), "{text}");
        compared += 1;
    }
    assert_eq!(compared, 42);
    // without tools, `encode_with_tools` is `encode`
    let m = [Message::new(Role::User, "hi")];
    assert_eq!(ChatTemplate::Qwen3.encode_with_tools(&tok, &m, &[], true, false).unwrap(), ChatTemplate::Qwen3.encode(&tok, &m, true, false));
}

#[test]
fn other_templates_refuse_tools() {
    let tok = tokenizer();
    let plain = [Message::new(Role::User, "q")];
    let called = [Message::new(Role::User, "q"), Message::tool_calls("", vec![ToolCall { name: "calculator".into(), arguments: "{}".into() }])];
    for template in [ChatTemplate::Llama3, ChatTemplate::Qwen35] {
        assert!(!template.supports_tools());
        let e = template.render_with_tools(&plain, &[Tool::Calculator.definition()], true, false).unwrap_err();
        assert!(matches!(&e, Error::Config(m) if m.contains("qwen3 and farabi")), "{e}");
        assert!(template.encode_with_tools(&tok, &called, &[], true, false).is_err());
        // without tools nothing changes
        assert_eq!(template.encode_with_tools(&tok, &plain, &[], true, false).unwrap(), template.encode(&tok, &plain, true, false));
    }
    assert!(ChatTemplate::Qwen3.supports_tools() && ChatTemplate::Farabi.supports_tools());
}

/// An engine that "generates" fixed replies: every call returns logits that make the greedy
/// sampler pick the next token of the current reply; a call after a finished reply starts the
/// next one. It records the tokens in its cache.
struct Script {
    replies: Vec<Vec<u32>>,
    round: usize,
    pos: usize,
    vocab: usize,
    fed: Vec<u32>,
}

impl Engine for Script {
    fn forward(&mut self, tokens: &[u32]) -> Result<Vec<f32>> {
        self.fed.extend_from_slice(tokens);
        if self.pos == self.replies[self.round].len() {
            self.round = (self.round + 1).min(self.replies.len() - 1);
            self.pos = 0;
        }
        let mut logits = vec![0.0; self.vocab];
        logits[self.replies[self.round][self.pos] as usize] = 1.0;
        self.pos += 1;
        Ok(logits)
    }

    fn truncate(&mut self, len: usize) -> usize {
        self.fed.truncate(len);
        len
    }
}

fn options(template: ChatTemplate, end: u32) -> ChatOptions {
    ChatOptions {
        template,
        system: None,
        think: false,
        max_reply: 200,
        context: 3000,
        sampler: Sampler::greedy(),
        repetition_penalty: 1.0,
        penalty_window: 0,
        presence_penalty: 0.0,
        stops: vec![end],
        seed: 1,
        draft: 0,
        tools: vec![Tool::Calculator],
    }
}

fn config(tok: &Tokenizer) -> Qwen3Config {
    let c = CONFIG.replace("\"max_position_embeddings\": 64", "\"max_position_embeddings\": 4000");
    Qwen3Config::from_json(&c.replace("\"vocab_size\": 264", &format!("\"vocab_size\": {}", tok.len()))).unwrap()
}

/// Runs one message against scripted replies (each ended by `<|im_end|>`); returns the
/// session's messages, the reply, what was streamed and the engine's cache.
fn converse(replies: &[&str], template: ChatTemplate) -> (Vec<Message>, rust_llm::session::Reply, String, Vec<u32>, Vec<Vec<u32>>) {
    let tok = tokenizer();
    let end = tok.added_token_id("<|im_end|>").unwrap();
    let scripted: Vec<Vec<u32>> = replies.iter().map(|r| tok.encode(r, AddedTokens::Recognise).into_iter().chain([end]).collect()).collect();
    let (fed_out, reply, streamed, messages);
    {
        let script = Script { replies: scripted.clone(), round: 0, pos: 0, vocab: tok.len(), fed: Vec::new() };
        let c = config(&tok);
        let mut s = ChatSession::with_engine(&c, &tok, options(template, end), Box::new(script)).unwrap();
        let mut text = String::new();
        reply = s
            .reply("123 × 456 неше?", &mut |p| {
                text.push_str(p);
                Ok(())
            })
            .unwrap();
        streamed = text;
        messages = s.messages().to_vec();
        fed_out = ChatTemplate::encode_with_tools(template, &tok, &messages, &[Tool::Calculator.definition()], false, false).unwrap();
    }
    (messages, reply, streamed, fed_out, scripted)
}

#[test]
fn a_tool_round_runs_the_calculator_and_continues() {
    let call = "<tool_call>\n{\"name\": \"calculator\", \"arguments\": {\"expression\": \"123 * 456\"}}\n</tool_call>";
    for template in [ChatTemplate::Qwen3, ChatTemplate::Farabi] {
        let (messages, r, streamed, history, _) = converse(&[call, "Жауабы: 56088."], template);
        assert_eq!(r.text, "Жауабы: 56088.");
        let used = ToolUse { call: ToolCall { name: "calculator".into(), arguments: r#"{"expression": "123 * 456"}"#.into() }, result: "56088".into() };
        assert_eq!(r.tool_calls, vec![used.clone()]);
        assert_eq!(
            messages,
            vec![
                Message::new(Role::User, "123 × 456 неше?"),
                Message::tool_calls("", vec![used.call]),
                Message::new(Role::Tool, "56088"),
                Message::new(Role::Assistant, "Жауабы: 56088."),
            ]
        );
        assert_eq!(streamed, format!("{call}\n→ 56088\nЖауабы: 56088."));
        assert!(r.reused_tokens > 0, "the second round reuses the cache");
        assert!(r.tokens > 0 && !history.is_empty());
    }
}

/// With thinking on, the history the template renders after a tool round starts with the
/// prompt and exactly what the model wrote, so the cache is kept. (With thinking off the
/// generation prompt's empty `<think>` block is not rendered again, as in Hugging Face.)
#[test]
fn the_rendered_tool_call_equals_the_generated_tokens() {
    let tok = tokenizer();
    let end = tok.added_token_id("<|im_end|>").unwrap();
    let call = "<tool_call>\n{\"name\": \"calculator\", \"arguments\": {\"expression\": \"2^10\"}}\n</tool_call>";
    let generated: Vec<u32> = tok.encode(call, AddedTokens::Recognise);
    let user = [Message::new(Role::User, "q")];
    let mut with_call = user.to_vec();
    with_call.push(Message::tool_calls("", vec![ToolCall { name: "calculator".into(), arguments: r#"{"expression": "2^10"}"#.into() }]));
    with_call.push(Message::new(Role::Tool, "1024"));
    let defs = [Tool::Calculator.definition()];
    let prompt = ChatTemplate::Qwen3.encode_with_tools(&tok, &user, &defs, true, true).unwrap();
    let history = ChatTemplate::Qwen3.encode_with_tools(&tok, &with_call, &defs, false, true).unwrap();
    let mut expected = prompt.clone();
    expected.extend(&generated);
    expected.push(end);
    assert!(history.starts_with(&expected), "the history starts with the prompt and the generated call");
}

#[test]
fn unknown_tools_get_an_error_and_rounds_are_limited() {
    let other = "<tool_call>\n{\"name\": \"search\", \"arguments\": {\"q\": \"x\"}}\n</tool_call>";
    let (messages, r, _, _, _) = converse(&[other, "Білмеймін."], ChatTemplate::Qwen3);
    assert_eq!(r.tool_calls[0].result, "error: there is no tool \"search\"");
    assert_eq!(messages[2], Message::new(Role::Tool, "error: there is no tool \"search\""));
    assert_eq!(r.text, "Білмеймін.");

    // a model that calls the tool every time: after MAX_TOOL_ROUNDS the call is the answer
    let call = "<tool_call>\n{\"name\": \"calculator\", \"arguments\": {\"expression\": \"1+1\"}}\n</tool_call>";
    let (messages, r, _, _, _) = converse(&[call], ChatTemplate::Qwen3);
    assert_eq!(r.tool_calls.len(), MAX_TOOL_ROUNDS);
    assert_eq!(r.text, call);
    assert_eq!(messages.len(), 2 + 2 * MAX_TOOL_ROUNDS);
    assert_eq!(messages.last().unwrap(), &Message::new(Role::Assistant, call));

    // a malformed call is an ordinary answer
    let bad = "<tool_call>\n{\"name\": \"calculator\", \"arguments\": \n</tool_call>";
    let (messages, r, _, _, _) = converse(&[bad], ChatTemplate::Qwen3);
    assert!(r.tool_calls.is_empty());
    assert_eq!(messages.len(), 2);
}

#[test]
fn sessions_refuse_tools_with_other_templates() {
    let tok = tokenizer();
    let end = tok.added_token_id("<|im_end|>").unwrap();
    for template in [ChatTemplate::Llama3, ChatTemplate::Qwen35] {
        let script = Script { replies: vec![vec![end]], round: 0, pos: 0, vocab: tok.len(), fed: Vec::new() };
        let e = ChatSession::with_engine(&config(&tok), &tok, options(template, end), Box::new(script)).err().unwrap();
        assert!(matches!(&e, Error::Config(m) if m.contains("qwen3 and farabi")), "{e}");
    }
}
