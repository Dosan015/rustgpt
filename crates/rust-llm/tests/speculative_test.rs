//! Speculative decoding with drafts from the context: the lookup, and replies that equal
//! plain decoding on quantised weights.

mod common;

use common::TempDir;
use rust_gpt::sampling::Sampler;
use rust_llm::checkpoint::Checkpoint;
use rust_llm::convert::{convert, Options, Target};
use rust_llm::qwen3::Qwen3;
use rust_llm::rglm::Rglm;
use rust_llm::session::{ChatOptions, ChatSession, CpuEngine, Engine, Reply};
use rust_llm::speculative::{Drafter, ModelDraft, PromptLookup, MAX_DRAFT};
use rust_llm::tokenizer::chat::ChatTemplate;
use rust_llm::tokenizer::Tokenizer;
use rust_llm::Error;

fn tokenizer() -> Tokenizer {
    let mut spec = common::Spec::new();
    spec.added = r#"[{"id":261,"content":"<|im_start|>"},{"id":262,"content":"<think>"},{"id":263,"content":"<|im_end|>"}]"#.into();
    spec.load().unwrap()
}

fn options() -> ChatOptions {
    ChatOptions {
        template: ChatTemplate::Qwen3,
        system: Some("be kind".into()),
        think: false,
        max_reply: 40,
        context: 250,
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
fn lookup_proposes_what_followed_the_latest_match() {
    let l = PromptLookup::new(4);
    let mut out = vec![99];
    // suffix [1, 2] occurred at 0 and 4; the latest earlier one (4) is followed by 7, 1, 2
    l.propose(&[1, 2, 3, 5, 1, 2, 7, 1, 2], 10, &mut out);
    assert_eq!(out, [7, 1, 2]);
    // the 3-token suffix [5, 1, 2] wins over the 2-token one
    l.propose(&[5, 1, 2, 8, 9, 1, 2, 6, 5, 1, 2], 10, &mut out);
    assert_eq!(out, [8, 9, 1, 2]);
    // at most `draft` and at most `limit` tokens
    l.propose(&[1, 2, 3, 4, 5, 6, 7, 1, 2], 10, &mut out);
    assert_eq!(out, [3, 4, 5, 6]);
    l.propose(&[1, 2, 3, 4, 5, 6, 7, 1, 2], 2, &mut out);
    assert_eq!(out, [3, 4]);
    l.propose(&[1, 2, 3, 1, 2], 0, &mut out);
    assert!(out.is_empty());
    // a one-token match is not enough by default; with min_ngram 1 it is
    l.propose(&[4, 5, 6, 4], 10, &mut out);
    assert!(out.is_empty());
    PromptLookup { min_ngram: 1, ..l }.propose(&[4, 5, 6, 4], 10, &mut out);
    assert_eq!(out, [5, 6, 4]);
    // nothing to match in short or new histories
    for h in [&[][..], &[1], &[1, 2], &[1, 2, 3, 4]] {
        l.propose(h, 10, &mut out);
        assert!(out.is_empty(), "{h:?}");
    }
    // overlapping repeats: [7, 7] at 1 is followed by the last 7
    l.propose(&[7, 7, 7], 10, &mut out);
    assert_eq!(out, [7]);
}

#[test]
fn lookup_settings_are_checked() {
    assert!(PromptLookup::new(1).validate().is_ok());
    assert!(PromptLookup::new(MAX_DRAFT).validate().is_ok());
    for bad in [PromptLookup::new(0), PromptLookup::new(MAX_DRAFT + 1), PromptLookup { min_ngram: 0, ..PromptLookup::new(4) }, PromptLookup { min_ngram: 4, ..PromptLookup::new(4) }] {
        assert!(matches!(bad.validate(), Err(Error::Config(_))), "{bad:?}");
    }
}

/// A conversation of three turns, with every reply and its statistics.
fn conversation(model: &Qwen3, tok: &Tokenizer, options: ChatOptions) -> Vec<Reply> {
    let mut s = ChatSession::new(model, tok, options).unwrap();
    ["hello hello hello", "again: hello hello", "abc abc abc abc"].iter().map(|t| say(&mut s, t)).collect()
}

/// On `Q8`/`Q4` weights the verifying call has the bits of one token at a time, so every
/// reply equals plain decoding, for greedy and sampled replies, with penalties and stop
/// tokens, over several turns (the cache stays consistent). Drafts are proposed and kept.
#[test]
fn replies_equal_plain_decoding_on_quantised_weights() {
    let tok = tokenizer();
    for target in [Target::Q8, Target::Q4] {
        let dir = TempDir::new("speculative");
        let model = Qwen3::load(&Rglm::open(common::random_qwen3(&dir, "m", target, false)).unwrap()).unwrap();
        let settings = [
            options(),
            ChatOptions { sampler: Sampler::temperature(1.0), seed: 7, ..options() },
            ChatOptions { sampler: Sampler::top_p(0.9, 0.7), repetition_penalty: 1.3, penalty_window: 8, presence_penalty: 0.5, ..options() },
            ChatOptions { stops: vec![b'o' as u32, b' ' as u32, 263], ..options() },
        ];
        let mut kept = 0;
        for (n, base) in settings.into_iter().enumerate() {
            let plain = conversation(&model, &tok, base.clone());
            for draft in [1, 4, MAX_DRAFT] {
                let fast = conversation(&model, &tok, ChatOptions { draft, ..base.clone() });
                for (turn, (a, b)) in plain.iter().zip(&fast).enumerate() {
                    let what = format!("{target:?}, setting {n}, draft {draft}, turn {turn}");
                    assert_eq!((&a.text, a.finish, a.tokens, a.reused_tokens), (&b.text, b.finish, b.tokens, b.reused_tokens), "{what}");
                    assert_eq!(a.drafts.drafted, 0);
                    assert!(b.drafts.accepted <= b.drafts.drafted && b.drafts.calls <= b.tokens, "{what}: {:?}", b.drafts);
                    kept += b.drafts.accepted;
                }
            }
        }
        assert!(kept > 0, "{target:?}: some drafts are kept");
    }
}

/// An engine without its own `forward_all` (the default runs the tokens one at a time).
struct OneByOne<'m>(CpuEngine<'m>);

impl Engine for OneByOne<'_> {
    fn forward(&mut self, tokens: &[u32]) -> rust_llm::Result<Vec<f32>> {
        self.0.forward(tokens)
    }

    fn truncate(&mut self, len: usize) -> usize {
        self.0.truncate(len)
    }
}

#[test]
fn the_default_forward_all_gives_the_same_replies() {
    let tok = tokenizer();
    let dir = TempDir::new("speculative-default");
    let model = Qwen3::load(&Rglm::open(common::random_qwen3(&dir, "m", Target::Q8, false)).unwrap()).unwrap();
    let plain = conversation(&model, &tok, options());
    let opts = ChatOptions { draft: 6, ..options() };
    let mut s = ChatSession::with_engine(model.config(), &tok, opts, Box::new(OneByOne(CpuEngine::new(&model)))).unwrap();
    for (text, want) in ["hello hello hello", "again: hello hello", "abc abc abc abc"].iter().zip(&plain) {
        assert_eq!(say(&mut s, text).text, want.text);
    }
}

#[test]
fn drafts_are_refused_where_they_cannot_work() {
    let tok = tokenizer();
    let dir = TempDir::new("speculative-errors");
    let model = Qwen3::load(&Rglm::open(common::random_qwen3(&dir, "m", Target::Q8, false)).unwrap()).unwrap();
    let e = ChatSession::new(&model, &tok, ChatOptions { draft: MAX_DRAFT + 1, ..options() }).err().unwrap();
    assert!(matches!(e, Error::Config(m) if m.contains("draft")));
    // DeltaNet states cannot be cut back token by token
    let out = dir.join("q35.rglm");
    let src = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/qwen35_tiny");
    let config = include_str!("fixtures/qwen35_tiny/config.json").to_string();
    let convert_options = Options { metadata: vec![("config.json".into(), config)], skip_prefixes: vec!["model.visual.".into()], ..Options::default() };
    convert(&Checkpoint::open(src).unwrap(), &out, &convert_options).unwrap();
    let hybrid = Qwen3::load(&Rglm::open(&out).unwrap()).unwrap();
    let e = ChatSession::new(&hybrid, &tok, ChatOptions { template: ChatTemplate::Qwen35, draft: 4, ..options() }).err().unwrap();
    assert!(matches!(e, Error::Config(m) if m.contains("DeltaNet")));
    assert!(ChatSession::new(&hybrid, &tok, ChatOptions { template: ChatTemplate::Qwen35, ..options() }).is_ok());
}

/// The tiny Qwen3.5 hybrid (DeltaNet layers: its cache cannot go back token by token).
fn hybrid(dir: &TempDir) -> Qwen3 {
    let out = dir.join("q35.rglm");
    let src = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/qwen35_tiny");
    let config = include_str!("fixtures/qwen35_tiny/config.json").to_string();
    let convert_options = Options { metadata: vec![("config.json".into(), config)], skip_prefixes: vec!["model.visual.".into()], ..Options::default() };
    convert(&Checkpoint::open(src).unwrap(), &out, &convert_options).unwrap();
    Qwen3::load(&Rglm::open(&out).unwrap()).unwrap()
}

/// A draft model proposes its greedy continuation, and follows the history it is given:
/// a history that leaves its cache's path goes back to the shared part.
#[test]
fn a_draft_model_proposes_its_greedy_choices() {
    let dir = TempDir::new("speculative-model-draft");
    let model = Qwen3::load(&Rglm::open(common::random_qwen3(&dir, "m", Target::Q8, false)).unwrap()).unwrap();
    let greedy = |history: &[u32], n: usize| -> Vec<u32> {
        let mut cache = model.new_cache();
        let mut logits = model.forward(history, &mut cache).unwrap();
        let mut out = Vec::new();
        for _ in 0..n {
            let best = logits.iter().enumerate().fold((0, f32::NEG_INFINITY), |(bi, bv), (i, &v)| if v > bv { (i, v) } else { (bi, bv) }).0 as u32;
            out.push(best);
            logits = model.forward(&[best], &mut cache).unwrap();
        }
        out
    };
    let mut d = ModelDraft::new(Box::new(CpuEngine::new(&model)), 5, 264).unwrap();
    let mut out = Vec::new();
    let a: Vec<u32> = (0..20u32).map(|i| (i * 31 + 7) % 264).collect();
    d.propose(&a, 10, &mut out).unwrap();
    assert_eq!(out, greedy(&a, 5));
    // a limit, a longer history on the same path, and a different one
    d.propose(&a[..12], 3, &mut out).unwrap();
    assert_eq!(out, greedy(&a[..12], 3));
    let mut b = a.clone();
    b.extend([1, 2, 3]);
    d.propose(&b, 10, &mut out).unwrap();
    assert_eq!(out, greedy(&b, 5));
    b[5] = 99;
    d.propose(&b, 10, &mut out).unwrap();
    assert_eq!(out, greedy(&b, 5));
    d.propose(&b, 0, &mut out).unwrap();
    assert!(out.is_empty());
    d.propose(&[], 4, &mut out).unwrap();
    assert!(out.is_empty());
    // a DeltaNet draft model is fed again from the state it can return to
    let q35 = hybrid(&dir);
    let mut h = ModelDraft::new(Box::new(CpuEngine::new(&q35)), 4, 264).unwrap();
    let plain = |history: &[u32]| {
        let mut fresh = ModelDraft::new(Box::new(CpuEngine::new(&q35)), 4, 264).unwrap();
        let mut out = Vec::new();
        fresh.propose(history, 4, &mut out).unwrap();
        out
    };
    for history in [&a[..], &a[..15], &b[..], &a[..18]] {
        h.propose(history, 4, &mut out).unwrap();
        assert_eq!(out, plain(history));
    }
    for (draft, vocab) in [(0, 264), (MAX_DRAFT + 1, 264), (4, 0)] {
        assert!(matches!(ModelDraft::new(Box::new(CpuEngine::new(&model)), draft, vocab), Err(Error::Config(_))));
    }
}

/// Drafts from a model (the Q4 copy of the checked model, so many are kept, or a DeltaNet
/// model) leave every reply as plain decoding gives it, over several turns.
#[test]
fn replies_with_a_draft_model_equal_plain_decoding() {
    let tok = tokenizer();
    let dir = TempDir::new("speculative-model");
    let model = Qwen3::load(&Rglm::open(common::random_qwen3(&dir, "m", Target::Q8, false)).unwrap()).unwrap();
    let small = Qwen3::load(&Rglm::open(common::random_qwen3(&dir, "s", Target::Q4, false)).unwrap()).unwrap();
    let q35 = hybrid(&dir);
    for base in [options(), ChatOptions { sampler: Sampler::top_p(0.9, 0.8), presence_penalty: 0.5, seed: 3, ..options() }] {
        let plain = conversation(&model, &tok, base.clone());
        for (drafter, draft) in [(&small, 4), (&small, MAX_DRAFT), (&q35, 3)] {
            let mut s = ChatSession::new(&model, &tok, ChatOptions { draft, ..base.clone() }).unwrap();
            s.set_draft_engine(Box::new(CpuEngine::with_context(drafter, 250))).unwrap();
            let mut kept = 0;
            for (turn, (text, want)) in ["hello hello hello", "again: hello hello", "abc abc abc abc"].iter().zip(&plain).enumerate() {
                let r = say(&mut s, text);
                assert_eq!((&r.text, r.tokens, r.finish), (&want.text, want.tokens, want.finish), "draft {draft}, turn {turn}");
                assert!(r.drafts.drafted > 0 && r.drafts.accepted <= r.drafts.drafted);
                kept += r.drafts.accepted;
            }
            if std::ptr::eq(drafter, &small) {
                assert!(kept > 0, "the Q4 copy agrees often");
            }
        }
    }
    let mut s = ChatSession::new(&model, &tok, options()).unwrap();
    let e = s.set_draft_engine(Box::new(CpuEngine::new(&small))).err().unwrap();
    assert!(matches!(e, Error::Config(m) if m.contains("draft length")));
}
