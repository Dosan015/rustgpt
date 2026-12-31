use std::io::Cursor;

use rust_gpt::chat::{chat_dataset, encode_conversation, parse_conversations, reply, reply_penalized, reply_prompt, Message, Role};
use rust_gpt::checkpoint::DataFingerprint;
use rust_gpt::cli::{fingerprint, parse, run, run_chat, ChatArgs, Command, ReplayArgs, SftStart};
use rust_gpt::dataset::{TokenDataset, IGNORE};
use rust_gpt::model::{Architecture, Gpt, GptConfig};
use rust_gpt::inference::Decoder;
use rust_gpt::sampling::{Penalties, Sampler};
use rust_gpt::tokenizer::{AnyTokenizer, CharTokenizer, Tokenizer, CHAT_TOKENS};
use rust_gpt::Error;
use rust_grad::nn::Module;
use rust_math::Rng;

fn chat_tokenizer() -> AnyTokenizer {
    AnyTokenizer::Char(CharTokenizer::from_text("abc <|>")).with_chat_tokens()
}

#[test]
fn chat_tokens_follow_the_base_vocabulary() {
    let base = AnyTokenizer::Char(CharTokenizer::from_text("abc <|>"));
    assert_eq!(base.chat_ids(), None);
    let t = base.clone().with_chat_tokens();
    assert_eq!(t.vocab_size(), base.vocab_size() + 3);
    let ids = t.chat_ids().unwrap();
    assert_eq!((ids.user, ids.assistant, ids.end), (7, 8, 9));
    assert_eq!(t.clone().with_chat_tokens(), t, "adding twice changes nothing");
    assert_eq!(t.base(), &base);
    // text never becomes a chat token, even when it spells one
    let lookalike = AnyTokenizer::Char(CharTokenizer::from_text("<|end>")).with_chat_tokens();
    assert_eq!(lookalike.encode("<|end|>").unwrap().len(), 7);
    assert!(lookalike.encode("<|end|>").unwrap().iter().all(|&id| id < lookalike.base().vocab_size()));
    let abc = t.encode("abc").unwrap();
    assert_eq!(t.decode(&[abc[0], ids.user, abc[1], abc[2], ids.end, ids.assistant]).unwrap(), "a<|user|>bc<|end|><|assistant|>");
    assert!(matches!(t.decode(&[10]), Err(Error::UnknownId(10))));
    // saved and loaded; the format nests the base tokenizer
    let json = t.to_json();
    assert!(json.starts_with(r#"{"type":"chat","base":{"type":"char""#), "{json}");
    assert_eq!(AnyTokenizer::from_json(&json).unwrap(), t);
    assert_eq!(AnyTokenizer::from_json(&base.to_json()).unwrap(), base, "files without chat tokens are unchanged");
    let nested = format!(r#"{{"type":"chat","base":{json}}}"#);
    assert!(matches!(AnyTokenizer::from_json(&nested), Err(Error::Format(_))));
    assert!(matches!(AnyTokenizer::from_json(r#"{"type":"chat"}"#), Err(Error::Format(_))));
    assert_eq!(CHAT_TOKENS, ["<|user|>", "<|assistant|>", "<|end|>"]);
}

#[test]
fn conversations_are_masked_to_the_replies() {
    let t = chat_tokenizer();
    let ids = t.chat_ids().unwrap();
    let (a, b, c) = (t.encode("a").unwrap()[0], t.encode("b").unwrap()[0], t.encode("c").unwrap()[0]);
    let conv = [Message::user("ab"), Message::assistant("c"), Message::user("a"), Message::assistant("bb")];
    let (tokens, mask) = encode_conversation(&t, &conv).unwrap();
    assert_eq!(tokens, [ids.user, a, b, ids.end, ids.assistant, c, ids.end, ids.user, a, ids.end, ids.assistant, b, b, ids.end]);
    assert_eq!(mask, [false, false, false, false, false, true, true, false, false, false, false, true, true, true]);
    let prompt = reply_prompt(&t, &conv[..1]).unwrap();
    assert_eq!(prompt, [ids.user, a, b, ids.end, ids.assistant]);
    let plain = AnyTokenizer::Char(CharTokenizer::from_text("ab"));
    assert!(matches!(encode_conversation(&plain, &conv), Err(Error::Config(_))));

    // the dataset is the conversations back to back; masked positions become IGNORE targets
    let data = chat_dataset(&t, &[conv.to_vec(), conv[..2].to_vec()]).unwrap();
    assert_eq!(data.len(), tokens.len() + 7);
    let batch = data.epoch(1, 13, None).unwrap().remove(0);
    let want: Vec<usize> = tokens[1..].iter().zip(&mask[1..]).map(|(&t, &m)| if m { t } else { IGNORE }).collect();
    assert_eq!(batch.inputs, tokens[..13]);
    assert_eq!(batch.targets, want);
    let (first, rest) = data.split(0.5).unwrap();
    assert_eq!(first.mask().unwrap(), &data.mask().unwrap()[..first.len()]);
    assert_eq!(rest.mask().unwrap(), &data.mask().unwrap()[first.len()..]);
    assert!(matches!(TokenDataset::with_mask(vec![1, 2], vec![true]), Err(Error::Config(_))));
    assert_eq!(TokenDataset::new(vec![1, 2]).mask(), None);
}

#[test]
fn conversations_parse_from_json_lines() {
    let text = r#"{"messages":[{"role":"user","content":"сәлем"},{"role":"assistant","content":"сәлеметсіз бе"}],"topic":"x"}

{"messages":[{"role":"user","content":"a"}]}"#;
    let convs = parse_conversations(text).unwrap();
    assert_eq!(convs.len(), 2);
    assert_eq!(convs[0], [Message::user("сәлем"), Message::assistant("сәлеметсіз бе")]);
    assert_eq!(convs[1][0].role, Role::User);
    for (bad, line) in [
        ("{\"messages\":[]}", 1),
        ("\n{\"x\":1}", 2),
        ("{\"messages\":[{\"role\":\"system\",\"content\":\"a\"}]}", 1),
        ("{\"messages\":[{\"role\":\"user\",\"content\":1}]}", 1),
        ("{", 1),
    ] {
        assert!(matches!(parse_conversations(bad), Err(Error::Parse { line: l, .. }) if l == line), "{bad:?}");
    }
}

#[test]
fn growing_the_vocabulary_keeps_the_model_and_adds_mean_tokens() {
    for arch in [Architecture::Gpt2, Architecture::Llama] {
        let config = GptConfig { arch, ..GptConfig::tiny(6, 8) };
        let gpt = Gpt::<f64>::new(config).unwrap();
        let grown = gpt.with_vocab_size(9).unwrap();
        assert_eq!(grown.config().vocab_size, 9);
        let ids = [0, 3, 5, 1];
        let a = gpt.forward(&ids, 1).unwrap().value().as_slice().to_vec();
        let b = grown.forward(&ids, 1).unwrap().value().as_slice().to_vec();
        for (p, row) in a.chunks(6).zip(b.chunks(9)) {
            for (x, y) in p.iter().zip(row) {
                assert!((x - y).abs() < 1e-12, "{arch:?}: old logits change {x} {y}");
            }
            // a new output column is the mean column: its logit is the mean of the old ones
            let mean = p.iter().sum::<f64>() / 6.0;
            assert!(row[6..].iter().all(|v| (v - mean).abs() < 1e-12), "{arch:?}");
        }
        // a new token's embedding is the mean row: it behaves like that input
        let emb = grown.parameters()[0].value().as_slice().to_vec();
        let d = emb.len() / 9;
        for j in 0..d {
            let mean = (0..6).map(|i| emb[i * d + j]).sum::<f64>() / 6.0;
            assert!((emb[7 * d + j] - mean).abs() < 1e-12);
        }
        assert!(matches!(gpt.with_vocab_size(5), Err(Error::Config(_))));
    }
}

/// Every trained target must have its whole question in the window, however long the replies.
#[test]
fn chat_windows_always_contain_the_question() {
    let t = chat_tokenizer();
    let ids = t.chat_ids().unwrap();
    let conversations: Vec<_> = (0..40).map(|i| vec![Message::user("ab"), Message::assistant("ca ".repeat(1 + i % 30))]).collect();
    let data = chat_dataset(&t, &conversations).unwrap();
    assert_eq!(data.starts().unwrap().len(), 40);
    let (train, val) = data.split(0.8).unwrap();
    let mut rng = Rng::new(3);
    for part in [&data, &train, &val] {
        assert!(part.starts().unwrap().iter().all(|&s| part.tokens()[s] == ids.user));
        for _ in 0..50 {
            let b = part.random_batch(4, 16, &mut rng).unwrap();
            for (x, y) in b.inputs.chunks(16).zip(b.targets.chunks(16)) {
                assert_eq!(x[0], ids.user, "windows begin at a conversation");
                assert!(y.iter().any(|&t| t != IGNORE));
            }
        }
    }
    let plain = || TokenDataset::new((0..10).collect());
    for bad in [vec![], vec![3, 3], vec![4, 2], vec![10]] {
        assert!(matches!(plain().with_starts(bad), Err(Error::Config(_))));
    }
    let late = plain().with_starts(vec![8]).unwrap();
    assert!(matches!(late.random_batch(1, 4, &mut rng), Err(Error::Data(_))));
    assert_eq!(late.random_batch(2, 1, &mut rng).unwrap().inputs, [8, 8]);
}

#[test]
fn the_loss_skips_ignored_targets() {
    let gpt = Gpt::<f64>::new(GptConfig { arch: Architecture::Llama, ..GptConfig::tiny(6, 8) }).unwrap();
    gpt.set_training(false);
    let ids = [0, 3, 5, 1, 2, 4];
    let targets = [3, 5, 1, 2, 4, 0];
    let full = gpt.forward(&ids, 1).unwrap().value().as_slice().to_vec();
    let nll = |r: usize, t: usize| {
        let row = &full[r * 6..(r + 1) * 6];
        let max = row.iter().cloned().fold(f64::MIN, f64::max);
        max + row.iter().map(|v| (v - max).exp()).sum::<f64>().ln() - row[t]
    };
    let masked = [3, IGNORE, 1, IGNORE, IGNORE, 0];
    let loss = gpt.loss(&ids, &masked, 1).unwrap().item().unwrap();
    let want = (nll(0, 3) + nll(2, 1) + nll(5, 0)) / 3.0;
    assert!((loss - want).abs() < 1e-12, "{loss} {want}");
    let all = gpt.loss(&ids, &targets, 1).unwrap().item().unwrap();
    assert!((all - (0..6).map(|r| nll(r, targets[r])).sum::<f64>() / 6.0).abs() < 1e-12);
}

#[test]
fn replies_stop_at_the_end_token() {
    let t = chat_tokenizer();
    let ids = t.chat_ids().unwrap();
    let gpt = Gpt::<f32>::new(GptConfig { arch: Architecture::Llama, ..GptConfig::tiny(t.vocab_size(), 16) }).unwrap();
    let prompt = reply_prompt(&t, &[Message::user("ab")]).unwrap();
    let mut seen = Vec::new();
    let out = reply(&gpt, ids, &prompt, 5, &Sampler::greedy(), &mut Rng::new(1), |id| seen.push(id)).unwrap();
    assert_eq!(out, seen);
    assert!(out.len() <= 5 && !out.contains(&ids.end));
    // a prompt longer than the context keeps its end
    let long: Vec<usize> = (0..40).map(|i| i % 7).collect();
    assert!(reply(&gpt, ids, &long, 3, &Sampler::greedy(), &mut Rng::new(1), |_| {}).unwrap().len() <= 3);
    assert!(matches!(reply(&gpt, ids, &[], 3, &Sampler::greedy(), &mut Rng::new(1), |_| {}), Err(Error::Config(_))));
}

/// Without penalties the reply is `reply`'s; a large presence penalty forbids repeats.
#[test]
fn penalized_replies_follow_the_penalties() {
    let t = chat_tokenizer();
    let ids = t.chat_ids().unwrap();
    let gpt = Gpt::<f32>::new(GptConfig { arch: Architecture::Llama, ..GptConfig::tiny(t.vocab_size(), 32) }).unwrap();
    let prompt = reply_prompt(&t, &[Message::user("ab")]).unwrap();
    let sampler = Sampler::temperature(1.0);
    for seed in 0..8 {
        let plain = reply(&gpt, ids, &prompt, 12, &sampler, &mut Rng::new(seed), |_| {}).unwrap();
        let mut d = Decoder::new(&gpt);
        let none = reply_penalized(&mut d, ids, &prompt, 12, &sampler, &Penalties::NONE, &mut Rng::new(seed), |_| {}).unwrap();
        assert_eq!(plain, none, "seed {seed}");
        // fewer tokens than the vocabulary: a huge presence penalty leaves only unused ones
        let strict = Penalties { presence: 1e6, ..Penalties::NONE };
        let out = reply_penalized(&mut d, ids, &prompt, 4, &Sampler::greedy(), &strict, &mut Rng::new(seed), |_| {}).unwrap();
        let mut distinct = out.clone();
        distinct.sort_unstable();
        distinct.dedup();
        assert_eq!(distinct.len(), out.len(), "seed {seed}: {out:?}");
    }
    let bad = Penalties { repetition: 0.0, ..Penalties::NONE };
    assert!(matches!(reply_penalized(&mut Decoder::new(&gpt), ids, &prompt, 3, &sampler, &bad, &mut Rng::new(1), |_| {}), Err(Error::Config(_))));
}

#[test]
fn parse_sft_and_chat() {
    let args = |s: &str| s.split_whitespace().map(String::from).collect::<Vec<_>>();
    let Command::Sft(a) = parse(&args("sft --model m/ --data c.jsonl")).unwrap() else { panic!() };
    assert_eq!(a.start, SftStart::Model("m/".into()));
    assert_eq!(a.out, std::path::PathBuf::from("m-chat"));
    let train = a.train.unwrap();
    assert_eq!((train.learning_rate, train.min_learning_rate, train.warmup_steps, train.batch_size), (1e-3, 1e-4, 50, 8));
    let Command::Sft(a) = parse(&args("sft --model m --data c.jsonl --out o --steps 7 --lr 0.01 --seed 3 --log 2")).unwrap() else { panic!() };
    let train = a.train.unwrap();
    assert_eq!((a.out.to_str(), train.steps, train.learning_rate, train.seed, a.log_interval), (Some("o"), 7, 0.01, 3, 2));
    let Command::Sft(a) = parse(&args("sft --resume r --data c.jsonl --save-interval 0")).unwrap() else { panic!() };
    assert_eq!((a.start, a.train, a.save_interval), (SftStart::Resume("r".into()), None, Some(0)));
    for bad in ["sft --data c.jsonl", "sft --model m", "sft --model m --resume r --data c", "sft --resume r --data c --lr 1", "sft --model m --data c --layers 2"] {
        assert!(matches!(parse(&args(bad)), Err(Error::Config(_))), "{bad}");
    }
    let Command::Chat(c) = parse(&args("chat --model m")).unwrap() else { panic!() };
    assert_eq!(c, ChatArgs { model: "m".into(), tokens: 200, sampler: Sampler { temperature: 0.7, top_k: None, top_p: Some(0.9) }, penalties: Penalties { presence: 1.0, ..Penalties::NONE }, seed: 42, bf16: false, kv_bf16: false });
    let Command::Chat(c) = parse(&args("chat --model m --repeat-penalty 1.3 --repeat-window 64 --presence-penalty 0.5")).unwrap() else { panic!() };
    assert_eq!(c.penalties, Penalties { repetition: 1.3, window: 64, presence: 0.5 });
    for bad in ["--repeat-penalty 0", "--repeat-penalty -1", "--repeat-penalty x", "--repeat-window 0", "--presence-penalty NaN", "--presence-penalty inf"] {
        assert!(matches!(parse(&args(&format!("chat --model m {bad}"))), Err(Error::Config(_))), "{bad}");
    }
    let Command::Chat(c) = parse(&args("chat --model m --tokens 5 --temperature 0 --top-k 3 --top-p 1 --seed 1")).unwrap() else { panic!() };
    assert_eq!((c.tokens, c.sampler.temperature, c.sampler.top_k, c.seed), (5, 0.0, Some(3), 1));
    assert!(matches!(parse(&args("chat")), Err(Error::Config(_))));
    assert!(matches!(parse(&args("chat --model m --temperature -1")), Err(Error::Config(_))));
}

/// train → sft → chat: the fine-tuned model answers the two questions it was taught.
#[test]
fn train_sft_chat_end_to_end() {
    let dir = std::env::temp_dir().join(format!("rustgpt-chat-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let corpus = dir.join("corpus.txt");
    std::fs::write(&corpus, "ab cd xy zz ".repeat(40)).unwrap();
    let base = dir.join("base");
    let mut out = Vec::new();
    let train = format!(
        "train --data {} --out {} --arch llama --steps 20 --batch 4 --block 32 --layers 1 --heads 2 --embd 32 --dropout 0 --warmup 2 --lr 0.01",
        corpus.display(),
        base.display()
    );
    run(parse(&train.split_whitespace().map(String::from).collect::<Vec<_>>()).unwrap(), &mut out).unwrap();

    let data = dir.join("chat.jsonl");
    let lines = [("ab", "cd"), ("xy", "zz")].map(|(q, a)| format!(r#"{{"messages":[{{"role":"user","content":"{q}"}},{{"role":"assistant","content":"{a}"}}]}}"#));
    let mut many = String::new();
    for _ in 0..30 {
        many.push_str(&lines.join("\n"));
        many.push('\n');
    }
    std::fs::write(&data, many).unwrap();
    let chat_model = dir.join("chat");
    let sft = format!(
        "sft --model {} --data {} --out {} --steps 150 --batch 8 --lr 0.01 --min-lr 0.001 --warmup 10 --eval-interval 50 --log 50",
        base.display(),
        data.display(),
        chat_model.display()
    );
    let mut out = Vec::new();
    run(parse(&sft.split_whitespace().map(String::from).collect::<Vec<_>>()).unwrap(), &mut out).unwrap();
    let log = String::from_utf8(out).unwrap();
    assert!(log.contains("60 conversations →") && log.contains("saved to"), "{log}");

    let args = ChatArgs { model: chat_model.clone(), tokens: 6, sampler: Sampler::greedy(), penalties: Penalties::NONE, seed: 1, bf16: false, kv_bf16: false };
    for bf16 in [false, true] {
        let mut out = Vec::new();
        run_chat(ChatArgs { bf16, kv_bf16: bf16, ..args.clone() }, &mut Cursor::new("ab\n/clear\nxy\n/exit\nignored\n"), &mut out).unwrap();
        let transcript = String::from_utf8(out).unwrap();
        assert!(transcript.contains("> cd\n") && transcript.contains("> zz\n") && transcript.contains("(cleared)"), "bf16 {bf16}: {transcript}");
        assert!(!transcript.contains("ignored"));
    }
    // a model without chat tokens is refused
    let err = run_chat(ChatArgs { model: base, ..args }, &mut Cursor::new(""), &mut Vec::new()).unwrap_err();
    assert!(matches!(err, Error::Config(_)), "{err}");
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn parse_sft_replay() {
    let args = |s: &str| s.split_whitespace().map(String::from).collect::<Vec<_>>();
    let Command::Sft(a) = parse(&args("sft --model m --data c.jsonl")).unwrap() else { panic!() };
    assert_eq!(a.replay, None);
    let Command::Sft(a) = parse(&args("sft --model m --data c.jsonl --replay base.txt")).unwrap() else { panic!() };
    assert_eq!(a.replay, Some(ReplayArgs { data: "base.txt".into(), ratio: 0.25, cache: Some(rust_gpt::token_cache::default_dir(std::path::Path::new("base.txt"))) }));
    let Command::Sft(a) = parse(&args("sft --resume r --data c.jsonl --replay b.jsonl --replay-ratio 0.3 --cache off")).unwrap() else { panic!() };
    assert_eq!(a.replay, Some(ReplayArgs { data: "b.jsonl".into(), ratio: 0.3, cache: None }));
    let Command::Sft(a) = parse(&args("sft --model m --data c --replay b --cache cdir")).unwrap() else { panic!() };
    assert_eq!(a.replay.unwrap().cache, Some("cdir".into()));
    for bad in [
        "sft --model m --data c --replay-ratio 0.3",
        "sft --model m --data c --cache off",
        "sft --model m --data c --replay b --replay-ratio 0",
        "sft --model m --data c --replay b --replay-ratio 1",
        "sft --model m --data c --replay b --replay-ratio x",
    ] {
        assert!(matches!(parse(&args(bad)), Err(Error::Config(_))), "{bad}");
    }
}

/// Datasets without a mask or replay keep the old fingerprint; the replay's tokens and
/// ratio both change it.
#[test]
fn replay_is_part_of_the_fingerprint() {
    let plain = TokenDataset::new(vec![3, 1, 4, 1, 5]);
    assert_eq!(fingerprint(&plain), DataFingerprint::new(&[3, 1, 4, 1, 5]));
    let chat = TokenDataset::with_mask(vec![3, 1, 4, 1, 5], vec![false, true, true, false, true]).unwrap().with_starts(vec![0, 3]).unwrap();
    let base = fingerprint(&chat);
    let a = fingerprint(&chat.clone().with_replay(vec![7, 8, 9], 0.25).unwrap());
    let b = fingerprint(&chat.clone().with_replay(vec![7, 8, 9], 0.3).unwrap());
    let c = fingerprint(&chat.clone().with_replay(vec![7, 8, 6], 0.25).unwrap());
    let d = fingerprint(&plain.clone().with_replay(vec![7, 8, 9], 0.25).unwrap());
    let all = [base, a, b, c, d, fingerprint(&plain)];
    for i in 0..all.len() {
        for j in i + 1..all.len() {
            assert_ne!(all[i], all[j], "{i} vs {j}");
        }
    }
    assert_eq!(a, fingerprint(&chat.with_replay(vec![7, 8, 9], 0.25).unwrap()));
}

/// sft with --replay: the base corpus is encoded (and cached), half of the windows come
/// from it, and validation stays on the conversations.
#[test]
fn sft_with_replay_end_to_end() {
    let dir = std::env::temp_dir().join(format!("rustgpt-replay-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let corpus = dir.join("corpus.txt");
    std::fs::write(&corpus, "ab cd xy zz ".repeat(40)).unwrap();
    let base = dir.join("base");
    let train = format!(
        "train --data {} --out {} --arch llama --steps 10 --batch 4 --block 32 --layers 1 --heads 2 --embd 32 --dropout 0 --warmup 2 --lr 0.01",
        corpus.display(),
        base.display()
    );
    run(parse(&train.split_whitespace().map(String::from).collect::<Vec<_>>()).unwrap(), &mut Vec::new()).unwrap();
    let data = dir.join("chat.jsonl");
    let line = r#"{"messages":[{"role":"user","content":"ab"},{"role":"assistant","content":"cd"}]}"#;
    std::fs::write(&data, format!("{line}\n").repeat(200)).unwrap();
    let sft = |out: &std::path::Path| {
        format!(
            "sft --model {} --data {} --out {} --steps 12 --batch 4 --warmup 2 --eval-interval 6 --log 6 --replay {} --replay-ratio 0.5",
            base.display(),
            data.display(),
            out.display(),
            corpus.display()
        )
    };
    let mut logs = Vec::new();
    for name in ["first", "second"] {
        let mut out = Vec::new();
        run(parse(&sft(&dir.join(name)).split_whitespace().map(String::from).collect::<Vec<_>>()).unwrap(), &mut out).unwrap();
        logs.push(String::from_utf8(out).unwrap());
    }
    assert!(logs[0].contains("replay: ") && logs[0].contains("50% of the training windows") && logs[0].contains("saved to"), "{}", logs[0]);
    assert!(!logs[0].contains("(cached)") && logs[1].contains("(cached)"), "the second run reads the replay tokens from the cache: {}", logs[1]);
    std::fs::remove_dir_all(&dir).unwrap();
}
