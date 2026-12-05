//! A limited output vocabulary: choosing it, and the model with it.

mod common;

use common::{random_qwen3, Spec, TempDir};
use rust_llm::cli::{parse, run, Command};
use rust_llm::convert::Target;
use rust_llm::qwen3::Qwen3;
use rust_llm::rglm::Rglm;
use rust_llm::vocab::{choose, Limit, OutputVocab, TokenCounts};
use rust_llm::Error;

const TOKENS: [u32; 9] = [5, 200, 17, 99, 3, 250, 120, 64, 7];

/// Ids kept by the tests: some low, some high, the last one of the table.
fn kept() -> Vec<u32> {
    vec![263, 3, 7, 7, 100, 200, 250, 17]
}

#[test]
fn limits_the_output() {
    let dir = TempDir::new("vocab-model");
    for (target, tied) in [(Target::F32, false), (Target::Q8, true), (Target::Q4, false), (Target::BF16, true)] {
        let path = random_qwen3(&dir, &format!("{target:?}.rglm"), target, tied);
        let mut m = Qwen3::load(&Rglm::open(&path).unwrap()).unwrap();
        let full_last = m.forward(&TOKENS, &mut m.new_cache()).unwrap();
        let full_all = m.forward_all(&TOKENS, &mut m.new_cache()).unwrap();
        let mut one = m.new_cache();
        m.forward(&TOKENS[..8], &mut one).unwrap();
        let full_step = m.forward(&TOKENS[8..], &mut one).unwrap();
        assert_eq!(m.output_vocab(), None);
        m.set_output_vocab(Some(&kept())).unwrap();
        assert_eq!(m.output_vocab().unwrap(), [3, 7, 17, 100, 200, 250, 263], "sorted, without repeats");
        let v = m.config().vocab_size;
        let check = |full: &[f32], limited: &[f32], what: &str| {
            assert_eq!(full.len(), limited.len());
            for (row_f, row_l) in full.chunks_exact(v).zip(limited.chunks_exact(v)) {
                for (id, (&f, &l)) in row_f.iter().zip(row_l).enumerate() {
                    if kept().contains(&(id as u32)) {
                        // one token: the same bits; a prompt goes through blocked GEMM, whose
                        // rounding may depend on where a row falls in a tile
                        assert!((f - l).abs() <= 1e-5 * f.abs().max(1.0), "{target:?} {what} {id}: {f} vs {l}");
                    } else {
                        assert_eq!(l, f32::NEG_INFINITY, "{target:?} {what} {id}");
                    }
                }
            }
        };
        check(&full_last, &m.forward(&TOKENS, &mut m.new_cache()).unwrap(), "last");
        check(&full_all, &m.forward_all(&TOKENS, &mut m.new_cache()).unwrap(), "all");
        let mut one = m.new_cache();
        m.forward(&TOKENS[..8], &mut one).unwrap();
        let step = m.forward(&TOKENS[8..], &mut one).unwrap();
        check(&full_step, &step, "step");
        for id in kept() {
            assert_eq!(step[id as usize].to_bits(), full_step[id as usize].to_bits(), "{target:?}: one token is exact");
        }
        // removing the limit restores everything
        m.set_output_vocab(None).unwrap();
        assert_eq!(m.forward_all(&TOKENS, &mut m.new_cache()).unwrap(), full_all);
        // errors change nothing
        assert!(matches!(m.set_output_vocab(Some(&[])), Err(Error::Config(e)) if e.contains("empty")));
        assert!(matches!(m.set_output_vocab(Some(&[3, 264])), Err(Error::Config(e)) if e.contains("264 is outside")));
        assert_eq!(m.output_vocab(), None);
    }
}

#[test]
fn chooses_frequent_tokens() {
    let tok = Spec::new().load().unwrap();
    // ids: 0..256 bytes, he 256, ll 257, hell 258, Ġw 259, aa 260, added 261 and 262
    let required = 258;
    let mut counts = TokenCounts::new(tok.len());
    assert!(matches!(choose(&tok, &counts, Limit::Size(300)), Err(Error::Config(e)) if e.contains("no tokens")));
    counts.add_text(&tok, "hello hello hello aa aa he");
    let ids = tok.encode("hello hello hello aa aa he", rust_llm::tokenizer::AddedTokens::AsText);
    assert_eq!(counts.total(), ids.len() as u64);
    assert_eq!((counts.count(258), counts.count(260), counts.count(256), counts.count(259)), (3, 2, 1, 0));
    // only the required tokens: the merged ones are not covered
    let v = choose(&tok, &counts, Limit::Size(required)).unwrap();
    assert_eq!(v.ids.len(), required);
    assert!(v.ids.contains(&261) && v.ids.contains(&262) && v.ids.contains(&0) && v.ids.contains(&255));
    let bytes: u64 = (0..256).map(|b| counts.count(b)).sum();
    assert_eq!(v.coverage, bytes as f64 / counts.total() as f64);
    // the most frequent first: hell (3), then aa (2), then he (1); never unseen ones
    assert_eq!(choose(&tok, &counts, Limit::Size(required + 1)).unwrap().ids.last(), Some(&262));
    let v = choose(&tok, &counts, Limit::Size(required + 2)).unwrap();
    assert!(v.ids.contains(&258) && v.ids.contains(&260) && !v.ids.contains(&256));
    let all = choose(&tok, &counts, Limit::Size(1000)).unwrap();
    assert_eq!((all.ids.len(), all.coverage), (required + 3, 1.0));
    assert!(!all.ids.contains(&257) && !all.ids.contains(&259), "unseen tokens are not added");
    // by coverage
    let v = choose(&tok, &counts, Limit::Coverage(1.0)).unwrap();
    assert_eq!(v.ids, all.ids);
    let v = choose(&tok, &counts, Limit::Coverage(0.01)).unwrap();
    assert_eq!(v.ids.len(), required, "the required tokens already cover 1%");
    // errors
    assert!(matches!(choose(&tok, &counts, Limit::Size(10)), Err(Error::Config(e)) if e.contains("at least 258")));
    for f in [0.0, 1.5, f64::NAN] {
        assert!(matches!(choose(&tok, &counts, Limit::Coverage(f)), Err(Error::Config(e)) if e.contains("coverage")), "{f}");
    }
}

/// Added *words* (normalized, not special: Qwen3.5-Kazakh's 16 000 Kazakh words) are ordinary
/// vocabulary, chosen by frequency; only control tokens are always kept.
#[test]
fn added_words_are_chosen_by_frequency() {
    let mut spec = Spec::new();
    spec.added = concat!(
        r#"[{"id":261,"content":"<|im_start|>","special":true,"normalized":false},{"id":262,"content":"<think>","special":false},"#,
        r#"{"id":263,"content":"wor","special":false,"normalized":true},{"id":264,"content":"bye","special":false,"normalized":true},"#,
        r#"{"id":265,"content":"<sp>","special":true,"normalized":true}]"#
    )
    .into();
    let tok = spec.load().unwrap();
    let mut counts = TokenCounts::new(tok.len());
    counts.add_text(&tok, "world world aa");
    assert_eq!((counts.count(263), counts.count(264), counts.count(260)), (2, 0, 1));
    // bytes, <|im_start|>, <think> (raw-text match) and <sp> (special); not the words
    let required = 259;
    let v = choose(&tok, &counts, Limit::Size(required)).unwrap();
    assert_eq!(v.ids.len(), required);
    assert!(v.ids.contains(&261) && v.ids.contains(&262) && v.ids.contains(&265));
    assert!(!v.ids.contains(&263) && !v.ids.contains(&264));
    // the frequent word comes first; the unseen one never
    let v = choose(&tok, &counts, Limit::Size(required + 1)).unwrap();
    assert!(v.ids.contains(&263) && !v.ids.contains(&260), "{:?}", &v.ids[256..]);
    let all = choose(&tok, &counts, Limit::Coverage(1.0)).unwrap();
    assert!(all.ids.contains(&263) && all.ids.contains(&260) && !all.ids.contains(&264));
}

#[test]
fn vocab_files() {
    let dir = TempDir::new("vocab-file");
    let v = OutputVocab { ids: vec![1, 5, 4_000_000_000], tokens: 9, coverage: 0.5 };
    let path = dir.join("v.json");
    std::fs::write(&path, v.to_json()).unwrap();
    assert_eq!(v.to_json(), "{\"tokens\":9,\"coverage\":0.5,\"ids\":[1,5,4000000000]}\n");
    assert_eq!(OutputVocab::load_ids(&path).unwrap(), v.ids);
    for (text, needle) in [("{", "not valid JSON"), ("{}", "needs an \"ids\" array"), (r#"{"ids":[1,-2]}"#, "whole numbers"), (r#"{"ids":[5000000000]}"#, "whole numbers"), (r#"{"ids":[1.5]}"#, "whole numbers")] {
        std::fs::write(&path, text).unwrap();
        match OutputVocab::load_ids(&path) {
            Err(Error::Format(m)) => assert!(m.starts_with(&format!("{}: ", path.display())) && m.contains(needle), "{m}"),
            other => panic!("{text}: {other:?}"),
        }
    }
    assert!(matches!(OutputVocab::load_ids(&dir.join("nope.json")), Err(Error::Io(_))));
}

fn args(s: &str) -> Vec<String> {
    s.split_whitespace().map(String::from).collect()
}

#[test]
fn vocab_commands() {
    assert_eq!(
        parse(&args("vocab --model m --file a --file b --size 300 --output v.json")).unwrap(),
        Command::Vocab { model: "m".into(), files: vec!["a".into(), "b".into()], limit: Limit::Size(300), output: "v.json".into() }
    );
    let Command::Vocab { limit, .. } = parse(&args("vocab --model m --file a --coverage 0.999 --output v")).unwrap() else { panic!() };
    assert_eq!(limit, Limit::Coverage(0.999));
    for (cmd, needle) in [
        ("vocab --file a --size 3 --output v", "vocab needs --model"),
        ("vocab --model m --size 3 --output v", "vocab needs --file"),
        ("vocab --model m --file a --output v", "vocab needs --size or --coverage"),
        ("vocab --model m --file a --size 3", "vocab needs --output"),
        ("vocab --model m --file a --size x --output v", "whole number"),
        ("vocab --model m --file a --coverage x --output v", "needs a number"),
        ("vocab --model m --file a --coverage 0 --output v", "(0, 1]"),
        ("vocab --model m --file a --coverage 2 --output v", "(0, 1]"),
        ("vocab --model m --fast", "unknown flag"),
        ("vocab --model", "needs a value"),
    ] {
        match parse(&args(cmd)) {
            Err(Error::Config(m)) => assert!(m.contains(needle), "{cmd}: {m}"),
            other => panic!("{cmd}: {other:?}"),
        }
    }
    // --vocab on the commands that run a model
    let Command::Generate(g) = parse(&args("generate --model m --prompt p --vocab v")).unwrap() else { panic!() };
    let Command::Chat(c) = parse(&args("chat --model m --vocab v")).unwrap() else { panic!() };
    let Command::Eval(e) = parse(&args("eval --model m --file f --vocab v")).unwrap() else { panic!() };
    let Command::Perplexity { vocab, .. } = parse(&args("perplexity --model m --file f --vocab v")).unwrap() else { panic!() };
    assert_eq!([g.vocab, c.vocab, e.vocab, vocab], [Some("v".into()), Some("v".into()), Some("v".into()), Some("v".into())]);

    // end to end
    let dir = TempDir::new("vocab-cli");
    let model = random_qwen3(&dir, "m.rglm", Target::Q8, true);
    let text = dir.join("t.txt");
    std::fs::write(&text, "hello hello aa he ").unwrap();
    let out = dir.join("v.json");
    let go = |s: String| -> rust_llm::Result<String> {
        let mut o = Vec::new();
        run(parse(&args(&s))?, &mut o)?;
        Ok(String::from_utf8(o).unwrap())
    };
    let log = go(format!("vocab --model {} --file {} --file {} --size 259 --output {}", model.display(), text.display(), text.display(), out.display())).unwrap();
    assert!(log.starts_with(&format!("wrote {}: 259 of 263 tokens, covering ", out.display())), "{log}");
    assert!(!dir.join("v.json.tmp").exists());
    let ids = OutputVocab::load_ids(&out).unwrap();
    assert!(ids.contains(&258), "hell is the most frequent merge");
    // the text has merges outside the vocabulary: they are not scored
    let ppl = go(format!("perplexity --model {} --file {} --context 16 --vocab {}", model.display(), text.display(), out.display())).unwrap();
    assert!(ppl.contains("outside the output vocabulary, not scored"), "{ppl}");
    let full = go(format!("perplexity --model {} --file {} --context 16", model.display(), text.display())).unwrap();
    assert!(!full.contains("outside"), "{full}");
    // generation only produces kept tokens
    let generated = go(format!("generate --model {} --prompt hello --tokens 12 --vocab {}", model.display(), out.display())).unwrap();
    let tok = Spec::new().load().unwrap();
    let back = tok.encode(generated.trim_end_matches('\n'), rust_llm::tokenizer::AddedTokens::AsText);
    assert!(back.iter().all(|id| ids.contains(id) || (256..261).contains(id)), "{generated:?} {back:?}");
    // a vocabulary file for another model
    std::fs::write(&out, r#"{"ids":[1,9999]}"#).unwrap();
    let r = go(format!("generate --model {} --prompt hello --vocab {}", model.display(), out.display()));
    assert!(matches!(&r, Err(Error::Config(e)) if e.contains("9999 is outside")), "{r:?}");
}
