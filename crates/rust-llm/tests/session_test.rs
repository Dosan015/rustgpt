//! Conversations on the tiny random model.

mod common;

use common::TempDir;
use rust_gpt::sampling::Sampler;
use rust_llm::checkpoint::Checkpoint;
use rust_llm::convert::{convert, Options};
use rust_llm::generation::penalize_presence;
use rust_llm::qwen3::Qwen3;
use rust_llm::rglm::Rglm;
use rust_llm::session::{ChatOptions, ChatSession, Finish, Reply};
use rust_llm::tokenizer::chat::{ChatTemplate, Message, Role};
use rust_llm::tokenizer::Tokenizer;
use rust_llm::Error;

const TINY: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/qwen3_tiny");
const CONFIG: &str = include_str!("fixtures/qwen3_tiny/config.json");

/// The tiny model with room for long conversations, and a 264-token tokenizer.
fn setup(name: &str) -> (Qwen3, Tokenizer) {
    let dir = TempDir::new(name);
    let out = dir.join("m.rglm");
    let config = CONFIG.replace("\"max_position_embeddings\": 64", "\"max_position_embeddings\": 2000");
    convert(&Checkpoint::open(TINY).unwrap(), &out, &Options { metadata: vec![("config.json".into(), config)], ..Options::default() }).unwrap();
    let mut spec = common::Spec::new();
    spec.added = r#"[{"id":261,"content":"<|im_start|>"},{"id":262,"content":"<think>"},{"id":263,"content":"<|im_end|>"}]"#.into();
    (Qwen3::load(&Rglm::open(&out).unwrap()).unwrap(), spec.load().unwrap())
}

fn options() -> ChatOptions {
    ChatOptions {
        template: ChatTemplate::Qwen3,
        system: Some("be kind".into()),
        think: false,
        max_reply: 12,
        context: 1000,
        sampler: Sampler::greedy(),
        repetition_penalty: 1.0,
        penalty_window: 256,
        presence_penalty: 0.0,
        stops: Vec::new(),
        seed: 1,
        draft: 0,
        tools: Vec::new(),
    }
}

fn say(s: &mut ChatSession<'_>, text: &str) -> Reply {
    let mut streamed = String::new();
    let r = s
        .reply(text, &mut |p| {
            streamed.push_str(p);
            Ok(())
        })
        .unwrap();
    assert_eq!(streamed, r.text, "the streamed text is the reply");
    r
}

#[test]
fn reuses_the_cache_without_changing_the_answers() {
    let (model, tok) = setup("session-cache");
    for template in [ChatTemplate::Qwen3, ChatTemplate::Farabi] {
        let mut s = ChatSession::new(&model, &tok, ChatOptions { template, ..options() }).unwrap();
        let mut history = vec![Message::new(Role::System, "be kind")];
        for (turn, text) in ["hello", "world?", "hello again"].into_iter().enumerate() {
            let r = say(&mut s, text);
            assert_eq!((r.finish, r.tokens, r.dropped_messages), (Finish::Length, 12, 0));
            if turn > 0 {
                assert!(r.reused_tokens > 20 && r.reused_tokens < r.prompt_tokens, "{r:?}");
            }
            // reference: no cache, the whole prompt every step
            history.push(Message::new(Role::User, text));
            let mut ids = template.encode(&tok, &history, true, false);
            assert_eq!(ids.len(), r.prompt_tokens);
            let prompt = ids.len();
            for _ in 0..12 {
                let logits = model.forward(&ids, &mut model.new_cache()).unwrap();
                ids.push((0..tok.len()).fold(0, |b, i| if logits[i] > logits[b] { i } else { b }) as u32);
            }
            assert_eq!(r.text, tok.decode(&ids[prompt..], false).unwrap());
            history.push(Message::new(Role::Assistant, r.text));
            assert_eq!(s.messages(), history);
        }
        // a new conversation reuses the system message
        s.clear();
        assert_eq!(s.messages().len(), 1);
        let mut fresh = ChatSession::new(&model, &tok, ChatOptions { template, ..options() }).unwrap();
        let (a, b) = (say(&mut s, "hello"), say(&mut fresh, "hello"));
        assert_eq!(a.text, b.text);
        assert!(a.reused_tokens > 0 && b.reused_tokens == 0);
        // the same message again: all but the last token is cached
        s.clear();
        let again = say(&mut s, "hello");
        assert_eq!((again.reused_tokens, &again.text), (again.prompt_tokens - 1, &b.text));
    }
}

#[test]
fn stops_and_penalties() {
    let (model, tok) = setup("session-stop");
    let text = say(&mut ChatSession::new(&model, &tok, options()).unwrap(), "hello").text;
    // every token a stop token: the reply is empty
    let stops = (0..264).collect();
    let mut s = ChatSession::new(&model, &tok, ChatOptions { stops, ..options() }).unwrap();
    let r = say(&mut s, "hello");
    assert_eq!((r.finish, r.tokens, r.text.as_str()), (Finish::Stop, 0, ""));
    // a huge penalty forbids repetition within the reply; a window of 0 disables it
    let strong = ChatOptions { repetition_penalty: 1e6, max_reply: 40, ..options() };
    let mut s = ChatSession::new(&model, &tok, strong.clone()).unwrap();
    let r = say(&mut s, "hello");
    let mut plain = ChatSession::new(&model, &tok, ChatOptions { max_reply: 40, ..options() }).unwrap();
    assert_ne!(r.text, say(&mut plain, "hello").text);
    let mut off = ChatSession::new(&model, &tok, ChatOptions { penalty_window: 0, max_reply: 12, ..strong }).unwrap();
    assert_eq!(say(&mut off, "hello").text, text);
    // the presence penalty is the reference loop: greedy over penalised logits, whole reply
    let present = ChatOptions { presence_penalty: 1e6, penalty_window: 0, max_reply: 40, ..options() };
    let r = say(&mut ChatSession::new(&model, &tok, present).unwrap(), "hello");
    let messages = [Message::new(Role::System, "be kind"), Message::new(Role::User, "hello")];
    let prompt = ChatTemplate::Qwen3.encode(&tok, &messages, true, false);
    let mut cache = model.new_cache();
    let mut logits = model.forward(&prompt, &mut cache).unwrap();
    let mut produced = Vec::new();
    let mut rng = rust_math::random::Rng::new(1);
    for _ in 0..40 {
        let l = &mut logits[..tok.len()];
        penalize_presence(l, &produced, 1e6);
        let next = Sampler::greedy().sample(l, &mut rng).unwrap() as u32;
        produced.push(next);
        logits = model.forward(&[next], &mut cache).unwrap();
    }
    let mut distinct = produced.clone();
    distinct.sort_unstable();
    distinct.dedup();
    assert_eq!(distinct.len(), 40, "never repeats: {produced:?}");
    let bytes: Vec<u8> = produced.iter().flat_map(|&t| tok.token_bytes(t).unwrap().to_vec()).collect();
    assert_eq!((r.tokens, r.text.as_str()), (40, String::from_utf8_lossy(&bytes).as_ref()));
    assert_ne!(r.text, say(&mut ChatSession::new(&model, &tok, ChatOptions { max_reply: 40, ..options() }).unwrap(), "hello").text);
    for bad in [f32::NAN, f32::INFINITY] {
        let e = ChatSession::new(&model, &tok, ChatOptions { presence_penalty: bad, ..options() }).err().unwrap();
        assert!(matches!(e, rust_llm::Error::Config(m) if m.contains("presence penalty")));
    }
    // sampling is reproducible
    let sampled = ChatOptions { sampler: Sampler::temperature(1.0), think: true, ..options() };
    let run = || say(&mut ChatSession::new(&model, &tok, sampled.clone()).unwrap(), "hello").text;
    assert_eq!(run(), run());
}

#[test]
fn drops_the_oldest_exchanges() {
    let (model, tok) = setup("session-drop");
    let mut s = ChatSession::new(&model, &tok, ChatOptions { context: 220, ..options() }).unwrap();
    let mut dropped = 0;
    for i in 0..8 {
        let r = say(&mut s, &format!("message number {i}"));
        assert!(r.prompt_tokens + 12 <= 220);
        dropped += r.dropped_messages;
        assert_eq!(s.messages()[0].role, Role::System, "the system message stays");
        assert_eq!(s.messages().len(), 1 + 2 * (i + 1) - dropped);
        assert_eq!(s.messages()[s.messages().len() - 2].content, format!("message number {i}"));
    }
    assert!(dropped > 0);
    // a message that cannot fit changes nothing
    let before = s.messages().to_vec();
    let r = s.reply(&"x".repeat(300), &mut |_| Ok(()));
    assert!(matches!(&r, Err(Error::Config(m)) if m.contains("context")), "{r:?}");
    assert_eq!(s.messages(), before);
}

#[test]
fn a_failing_callback_leaves_the_conversation_unchanged() {
    let (model, tok) = setup("session-callback");
    let mut s = ChatSession::new(&model, &tok, options()).unwrap();
    let r = s.reply("hello", &mut |_| Err(Error::Config("stop".into())));
    assert!(matches!(r, Err(Error::Config(m)) if m == "stop"));
    assert_eq!(s.messages().len(), 1);
    let fresh = say(&mut ChatSession::new(&model, &tok, options()).unwrap(), "hello").text;
    assert_eq!(say(&mut s, "hello").text, fresh, "the cache still matches");
}

#[test]
fn option_errors() {
    let (model, tok) = setup("session-options");
    let cases: [(ChatOptions, &str); 7] = [
        (ChatOptions { sampler: Sampler::temperature(-1.0), ..options() }, "temperature"),
        (ChatOptions { repetition_penalty: 0.0, ..options() }, "penalty"),
        (ChatOptions { repetition_penalty: f32::NAN, ..options() }, "penalty"),
        (ChatOptions { max_reply: 0, ..options() }, "reply"),
        (ChatOptions { context: 12, ..options() }, "context"),
        (ChatOptions { context: 2001, ..options() }, "2000"),
        (ChatOptions { max_reply: 2000, context: 2000, ..options() }, "context"),
    ];
    for (o, needle) in cases {
        match ChatSession::new(&model, &tok, o) {
            Err(Error::Config(m)) => assert!(m.contains(needle), "{m}"),
            other => panic!("{needle}: {:?}", other.map(|_| ())),
        }
    }
    let mut spec = common::Spec::new();
    spec.added = r#"[{"id":261,"content":"a1"},{"id":262,"content":"a2"},{"id":263,"content":"a3"},{"id":264,"content":"a4"}]"#.into();
    assert!(matches!(ChatSession::new(&model, &spec.load().unwrap(), options()), Err(Error::Config(m)) if m.contains("embeddings")));
}

#[test]
fn truncated_cache_continues_correctly() {
    let (model, _) = setup("session-truncate");
    let tokens: Vec<u32> = (10..30).collect();
    let mut cache = model.new_cache();
    model.forward(&tokens, &mut cache).unwrap();
    cache.truncate(50);
    assert_eq!(cache.len(), 20, "longer than the cache: no effect");
    cache.truncate(8);
    assert_eq!(cache.len(), 8);
    let resumed = model.forward(&[200, 201], &mut cache).unwrap();
    let mut clean = model.new_cache();
    model.forward(&tokens[..8], &mut clean).unwrap();
    let expected = model.forward(&[200, 201], &mut clean).unwrap();
    let gap = resumed.iter().zip(&expected).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
    assert!(gap < 1e-5, "{gap}");
    cache.truncate(0);
    assert!(cache.is_empty());
}

/// The Qwen3.5 hybrid: DeltaNet states cannot be cut back token by token, so each turn
/// returns to the state saved at the end of the previous turn's history.
#[test]
fn hybrid_model_returns_to_the_saved_history() {
    let dir = TempDir::new("session-qwen35");
    let out = dir.join("m.rglm");
    let config = include_str!("fixtures/qwen35_tiny/config.json").replace("\"max_position_embeddings\": 256", "\"max_position_embeddings\": 2000");
    let src = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/qwen35_tiny");
    let convert_options = Options { metadata: vec![("config.json".into(), config)], skip_prefixes: vec!["model.visual.".into()], ..Options::default() };
    convert(&Checkpoint::open(src).unwrap(), &out, &convert_options).unwrap();
    let model = Qwen3::load(&Rglm::open(&out).unwrap()).unwrap();
    let (_, tok) = setup("session-qwen35-tok");
    let template = ChatTemplate::Qwen35;
    for think in [false, true] {
        let mut s = ChatSession::new(&model, &tok, ChatOptions { template, think, ..options() }).unwrap();
        let mut history = vec![Message::new(Role::System, "be kind")];
        for (turn, text) in ["hello", "world?", "hello again"].into_iter().enumerate() {
            let r = say(&mut s, text);
            history.push(Message::new(Role::User, text));
            // the end of the previous history: system, earlier questions and answers
            let previous = template.encode(&tok, &history[..history.len() - 1], false, think).len();
            assert_eq!(r.reused_tokens, if turn == 0 { 0 } else { template.encode(&tok, &history[..history.len() - 2], false, think).len() }, "turn {turn}");
            assert!(turn == 0 || r.reused_tokens > 20, "{r:?}");
            assert!(r.reused_tokens < previous);
            // reference: no cache, the whole prompt every step
            let mut ids = template.encode(&tok, &history, true, think);
            assert_eq!(ids.len(), r.prompt_tokens);
            let prompt = ids.len();
            for _ in 0..r.tokens {
                let logits = model.forward(&ids, &mut model.new_cache()).unwrap();
                ids.push((0..tok.len()).fold(0, |b, i| if logits[i] > logits[b] { i } else { b }) as u32);
            }
            assert_eq!(r.text, tok.decode(&ids[prompt..], false).unwrap(), "turn {turn}");
            history.push(Message::new(Role::Assistant, r.text));
        }
    }
}
