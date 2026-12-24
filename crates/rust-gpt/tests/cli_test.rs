use std::path::PathBuf;

use rust_gpt::tokenizer::{Case, Pretokenizer};
use rust_gpt::cli::{parse, parse_invocation, run, run_invocation, Command, TokenizerKind, TokenizerSource, USAGE};
use rust_gpt::model::{Architecture, NormPosition};
use rust_gpt::trainer::OptimizerKind;
use rust_gpt::Error;

fn args(s: &str) -> Vec<String> {
    s.split_whitespace().map(String::from).collect()
}

fn output(cmd: Command) -> String {
    let mut out = Vec::new();
    run(cmd, &mut out).unwrap();
    String::from_utf8(out).unwrap()
}

#[test]
fn parse_commands() {
    assert_eq!(parse(&[]).unwrap(), Command::Help);
    assert_eq!(parse(&args("--help")).unwrap(), Command::Help);
    assert!(output(Command::Help).contains("rustgpt train"));
    assert!(USAGE.contains("--top-p"));

    let Command::Train(t) = parse(&args(
        "train --data c.jsonl --key body --tokenizer bpe --vocab-size 100 --layers 3 --heads 2 --embd 16 \
         --block 32 --dropout 0 --norm post --steps 10 --batch 4 --lr 0.01 --min-lr 0.001 --warmup 2 \
         --weight-decay 0 --clip 0 --eval-interval 5 --log 1 --seed 9 --out m --grad-accum 3",
    ))
    .unwrap() else { panic!() };
    assert_eq!((t.data, t.key, t.out), (PathBuf::from("c.jsonl"), "body".to_string(), PathBuf::from("m")));
    assert_eq!(t.tokenizer, TokenizerKind::Bpe(100, Pretokenizer::Space));
    let Command::Train(b) = parse(&args("train --data c.txt --tokenizer byte-bpe")).unwrap() else { panic!() };
    assert_eq!(b.tokenizer, TokenizerKind::ByteBpe(512, Pretokenizer::Space, Case::Keep));
    let Command::Train(w) = parse(&args("train --data c.txt --tokenizer byte-bpe --pretokenizer words")).unwrap() else { panic!() };
    assert_eq!(w.tokenizer, TokenizerKind::ByteBpe(512, Pretokenizer::Words, Case::Keep));
    let Command::Train(u) = parse(&args("train --data c.txt --tokenizer unigram --vocab-size 4096 --pretokenizer words --case marker")).unwrap() else { panic!() };
    assert_eq!(u.tokenizer, TokenizerKind::Unigram(4096, Pretokenizer::Words, Case::Marker));
    let Command::Train(u) = parse(&args("train --data c.txt --tokenizer byte-bpe --pretokenizer words --case keep")).unwrap() else { panic!() };
    assert_eq!(u.tokenizer, TokenizerKind::ByteBpe(512, Pretokenizer::Words, Case::Keep));
    assert!(!u.special, "default: plain text");
    let Command::Train(u) = parse(&args("train --data c.jsonl --tokenizer unigram --vocab-size 4096 --pretokenizer words --phrases 512 --special on")).unwrap() else { panic!() };
    assert_eq!((u.tokenizer, u.special), (TokenizerKind::UnigramPhrases(4096, 512), true));
    let Command::Train(u) = parse(&args("train --data c.jsonl --tokenizer unigram --pretokenizer words --phrases 0 --special off")).unwrap() else { panic!() };
    assert_eq!((u.tokenizer, u.special), (TokenizerKind::Unigram(512, Pretokenizer::Words, Case::Keep), false));
    let Command::Tokenize(k) = parse(&args("tokenize --data c.txt --tokenizer bpe --vocab-size 90 --pretokenizer space --text a")).unwrap() else { panic!() };
    assert!(matches!(k.source, TokenizerSource::Data { kind: TokenizerKind::Bpe(90, Pretokenizer::Space), .. }));
    for bad in [
        "train --data c.txt --pretokenizer words",
        "train --data c.txt --tokenizer char --pretokenizer words",
        "train --data c.txt --tokenizer bpe --pretokenizer x",
        "train --data c.txt --tokenizer byte-bpe --case marker",
        "train --data c.txt --tokenizer bpe --pretokenizer words --case marker",
        "train --data c.txt --tokenizer unigram --pretokenizer words --case upper",
        "train --data c.txt --tokenizer wordpiece",
        "train --data c.txt --tokenizer byte-bpe --pretokenizer words --phrases 5",
        "train --data c.txt --tokenizer unigram --phrases 5",
        "train --data c.txt --tokenizer unigram --pretokenizer words --case marker --phrases 5",
        "train --data c.txt --special yes",
    ] {
        assert!(matches!(parse(&args(bad)), Err(Error::Config(_))), "{bad}");
    }
    assert_eq!((t.model.n_layer, t.model.n_head, t.model.n_embd, t.model.block_size), (3, 2, 16, 32));
    assert_eq!((t.model.norm, t.model.seed), (NormPosition::Post, 9));
    assert_eq!((t.train.steps, t.train.batch_size, t.train.grad_clip, t.train.seed), (10, 4, None, 9));
    assert_eq!((t.log_interval, t.train.grad_accum), (1, 3));
    assert_eq!(b.train.grad_accum, 1, "default: no accumulation");
    assert_eq!((t.model.arch, b.model.arch), (Architecture::Gpt2, Architecture::Gpt2), "default: gpt2");
    let Command::Train(l) = parse(&args("train --data c.txt --arch llama --embd 16 --heads 2")).unwrap() else { panic!() };
    assert_eq!(l.model.arch, Architecture::Llama);
    assert_eq!(t.train.optimizer, OptimizerKind::AdamW, "default: AdamW");
    let Command::Train(m) = parse(&args("train --data c.txt --optimizer muon")).unwrap() else { panic!() };
    assert_eq!(m.train.optimizer, OptimizerKind::Muon { momentum: 0.95 });
    let Command::Train(m) = parse(&args("train --data c.txt --optimizer muon --muon-momentum 0.9")).unwrap() else { panic!() };
    assert_eq!(m.train.optimizer, OptimizerKind::Muon { momentum: 0.9 });
    let Command::Train(m) = parse(&args("train --data c.txt --optimizer adamw")).unwrap() else { panic!() };
    assert_eq!(m.train.optimizer, OptimizerKind::AdamW);
    let Command::Benchmark(lb) = parse(&args("benchmark --arch llama")).unwrap() else { panic!() };
    assert_eq!(lb.model.arch, Architecture::Llama);

    let Command::Generate(g) = parse(&args("generate --model m --prompt hi --tokens 5 --temperature 0 --top-k 3 --top-p 0.9")).unwrap() else { panic!() };
    assert_eq!((g.prompt.as_str(), g.tokens, g.sampler.temperature, g.sampler.top_k, g.sampler.top_p), ("hi", 5, 0.0, Some(3), Some(0.9)));
    assert!(!g.bf16);
    // --weights f32|bf16 on generate, chat and eval
    for (line, want) in [("generate --model m --prompt hi --weights bf16", true), ("generate --model m --prompt hi --weights f32", false)] {
        let Command::Generate(g) = parse(&args(line)).unwrap() else { panic!() };
        assert_eq!(g.bf16, want, "{line}");
    }
    let Command::Chat(c) = parse(&args("chat --model m --weights bf16")).unwrap() else { panic!() };
    assert!(c.bf16 && !c.kv_bf16);
    let Command::Eval(e) = parse(&args("eval --model m --text t --weights bf16")).unwrap() else { panic!() };
    assert!(e.bf16 && e.kv_cache.is_none());
    // --kv-cache f32|bf16; on eval it selects the decoder scorer
    let Command::Generate(g) = parse(&args("generate --model m --prompt hi --kv-cache bf16")).unwrap() else { panic!() };
    assert!(g.kv_bf16 && !g.bf16);
    let Command::Chat(c) = parse(&args("chat --model m --kv-cache bf16 --weights bf16")).unwrap() else { panic!() };
    assert!(c.kv_bf16 && c.bf16);
    let Command::Eval(e) = parse(&args("eval --model m --text t --kv-cache f32")).unwrap() else { panic!() };
    assert_eq!(e.kv_cache, Some(false));
    let Command::Eval(e) = parse(&args("eval --model m --text t --kv-cache bf16")).unwrap() else { panic!() };
    assert_eq!(e.kv_cache, Some(true));
    for bad in ["generate --model m --prompt hi --kv-cache f16", "eval --model m --text t --kv-cache", "train --data d --kv-cache bf16"] {
        assert!(matches!(parse(&args(bad)), Err(Error::Config(_))), "{bad}");
    }
    for bad in ["generate --model m --prompt hi --weights f16", "chat --model m --weights", "eval --model m --text t --weights q8", "train --data d --weights bf16"] {
        assert!(matches!(parse(&args(bad)), Err(Error::Config(_))), "{bad}");
    }

    let Command::Eval(e) = parse(&args("eval --model m --belebele b.jsonl --limit 5")).unwrap() else { panic!() };
    assert_eq!((e.model, e.belebele, e.sib200, e.limit), (PathBuf::from("m"), Some(PathBuf::from("b.jsonl")), None, Some(5)));
    let Command::Eval(e) = parse(&args("eval --model m --sib200 s.tsv")).unwrap() else { panic!() };
    assert_eq!((e.belebele, e.sib200, e.limit, e.text), (None, Some(PathBuf::from("s.tsv")), None, None));
    let Command::Eval(e) = parse(&args("eval --model m --text v.jsonl --key body")).unwrap() else { panic!() };
    assert_eq!((e.text, e.key.as_str()), (Some(PathBuf::from("v.jsonl")), "body"));
    for bad in ["eval --model m", "eval --belebele b", "eval --model m --sib200 s --limit 0", "eval --model m --sib200 s --steps 3"] {
        assert!(matches!(parse(&args(bad)), Err(Error::Config(_))), "{bad}");
    }

    let Command::Tokenize(k) = parse(&args("tokenize --data x.txt --text abc")).unwrap() else { panic!() };
    assert_eq!(k.source, TokenizerSource::Data { path: "x.txt".into(), key: "text".into(), kind: TokenizerKind::Char });
    let Command::Tokenize(k) = parse(&args("tokenize --model m --text abc")).unwrap() else { panic!() };
    assert_eq!(k.source, TokenizerSource::Model("m".into()));

    let Command::Benchmark(b) = parse(&args("benchmark --layers 1 --batch 2 --iters 1")).unwrap() else { panic!() };
    assert_eq!((b.model.n_layer, b.batch_size, b.iters), (1, 2, 1));
}

#[test]
fn parse_errors() {
    for bad in [
        "fly",
        "train",
        "train --data",
        "train --data a.txt --data b.txt",
        "train --data a.txt --colour red",
        "train --data a.txt extra",
        "train --data a.txt --steps many",
        "train --data a.txt --heads 3",
        "train --data a.txt --norm sideways",
        "train --data a.txt --arch gpt5",
        "train --data a.txt --arch llama --norm post",
        "train --data a.txt --tokenizer words",
        "train --data a.txt --steps 0",
        "train --data a.txt --grad-accum 0",
        "train --data a.txt --grad-accum x",
        "train --data a.txt --optimizer sgd",
        "train --data a.txt --muon-momentum 0.9",
        "train --data a.txt --optimizer adamw --muon-momentum 0.9",
        "train --data a.txt --optimizer muon --muon-momentum 1",
        "train --data a.txt --optimizer muon --muon-momentum -0.1",
        "train --resume m --data a.txt --optimizer muon",
        "generate --model m",
        "generate --prompt x",
        "generate --model m --prompt x --top-p 2",
        "tokenize --text x",
        "tokenize --model m --data d --text x",
        "tokenize --model m",
        "benchmark --iters 0",
        "benchmark --data x",
    ] {
        assert!(matches!(parse(&args(bad)), Err(Error::Config(_))), "{bad:?} should be rejected");
    }
}

#[test]
fn train_generate_tokenize_end_to_end() {
    let dir = std::env::temp_dir().join(format!("rustgpt-cli-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let corpus = dir.join("corpus.txt");
    std::fs::write(&corpus, "abcdefgh".repeat(40)).unwrap();
    let model = dir.join("model");

    let train = output(
        parse(&args(&format!(
            "train --data {} --out {} --steps 40 --batch 4 --block 8 --layers 1 --heads 2 --embd 16 \
             --dropout 0 --warmup 4 --lr 0.02 --log 10 --eval-interval 20",
            corpus.display(),
            model.display()
        )))
        .unwrap(),
    );
    assert!(train.contains("parameters") && train.contains("step     0") && train.contains("val"), "{train}");
    assert!(train.contains("saved to"), "{train}");

    let generated = output(parse(&args(&format!("generate --model {} --prompt abc --tokens 8 --temperature 0", model.display()))).unwrap());
    assert_eq!(generated.trim_end(), "abcdefghabc", "the cyclic pattern was learned");
    let generated = output(parse(&args(&format!("generate --model {} --prompt abc --tokens 8 --temperature 0 --weights bf16", model.display()))).unwrap());
    assert_eq!(generated.trim_end(), "abcdefghabc", "bf16 weights keep the learned pattern");
    let generated = output(parse(&args(&format!("generate --model {} --prompt abc --tokens 8 --temperature 0 --weights bf16 --kv-cache bf16", model.display()))).unwrap());
    assert_eq!(generated.trim_end(), "abcdefghabc", "a bf16 cache keeps the learned pattern");

    let tok = output(parse(&args(&format!("tokenize --model {} --text cab", model.display()))).unwrap());
    assert!(tok.contains("ids:     [2, 0, 1]") && tok.contains("decoded: cab"), "{tok}");
    let bpe = output(parse(&args(&format!("tokenize --data {} --tokenizer bpe --vocab-size 12 --text abcd", corpus.display()))).unwrap());
    assert!(bpe.contains("vocab:   12"), "{bpe}");
    let byte = output(parse(&args(&format!("tokenize --data {} --tokenizer byte-bpe --vocab-size 260 --text zә", corpus.display()))).unwrap());
    assert!(byte.contains("vocab:   260") && byte.contains("decoded: zә"), "unseen characters encode: {byte}");

    // a byte-level model streams split characters correctly
    let byte_model = dir.join("byte-model");
    output(parse(&args(&format!(
        "train --data {} --out {} --tokenizer byte-bpe --vocab-size 258 --steps 2 --batch 2 --block 8 --layers 1 --heads 2 --embd 16",
        corpus.display(),
        byte_model.display()
    )))
    .unwrap());
    let streamed = output(parse(&args(&format!("generate --model {} --prompt ә --tokens 5 --temperature 0", byte_model.display()))).unwrap());
    assert!(streamed.starts_with('ә'), "{streamed:?}");

    // zero-shot benchmarks run end to end (a byte-level model encodes the Kazakh prompts)
    let eval_model = dir.join("eval-model");
    let long = dir.join("long.txt");
    std::fs::write(&long, "abcdefgh ".repeat(100)).unwrap();
    output(parse(&args(&format!(
        "train --data {} --out {} --tokenizer byte-bpe --vocab-size 256 --steps 1 --batch 1 --block 64 --layers 1 --heads 2 --embd 16",
        long.display(),
        eval_model.display()
    )))
    .unwrap());
    let bb = dir.join("bb.jsonl");
    std::fs::write(&bb, r#"{"flores_passage":"abc","question":"q","mc_answer1":"a","mc_answer2":"b","mc_answer3":"c","mc_answer4":"d","correct_answer_num":"3"}"#).unwrap();
    let sib = dir.join("sib.tsv");
    std::fs::write(&sib, "index_id\tcategory\ttext\n1\tsports\tabc\n2\thealth\tdef\n").unwrap();
    let report = output(parse(&args(&format!("eval --model {} --belebele {} --sib200 {}", eval_model.display(), bb.display(), sib.display()))).unwrap());
    assert!(report.contains("Belebele passages (FLORES): 1 texts, 3 chars") && report.contains("Belebele: 1 items"), "{report}");
    assert!(report.contains("SIB-200: 2 items, chance 14.3%") && report.contains("per char"), "{report}");
    // held-out documents: a .txt file is split at blank lines
    let held = dir.join("held.txt");
    std::fs::write(&held, "\nabc def\n\n\n\ngh\n").unwrap();
    let report = output(parse(&args(&format!("eval --model {} --text {}", eval_model.display(), held.display()))).unwrap());
    assert!(report.contains(": 2 texts, 9 chars, 9 tokens: ") && report.contains("1.000 chars/token"), "{report}");
    let rounded = output(parse(&args(&format!("eval --model {} --text {} --weights bf16", eval_model.display(), held.display()))).unwrap());
    let nats = |r: &str| r.split(" nats/char").next().unwrap().rsplit(' ').next().unwrap().to_string();
    assert!(rounded.contains(": 2 texts, 9 chars, 9 tokens: ") && nats(&rounded) != nats(&report), "{report}\n{rounded}");
    // the decoder scorer agrees with the batched forward pass (to f32 rounding)
    let through = output(parse(&args(&format!("eval --model {} --text {} --kv-cache f32", eval_model.display(), held.display()))).unwrap());
    let value = |r: &str| nats(r).parse::<f64>().unwrap();
    assert!((value(&through) - value(&report)).abs() < 2e-4, "{report}\n{through}");
    let half = output(parse(&args(&format!("eval --model {} --text {} --kv-cache bf16", eval_model.display(), held.display()))).unwrap());
    assert!((value(&half) - value(&report)).abs() < 0.05, "{report}\n{half}");
    std::fs::write(&held, "\n\n").unwrap();
    assert!(matches!(run(parse(&args(&format!("eval --model {} --text {}", eval_model.display(), held.display()))).unwrap(), &mut Vec::new()), Err(Error::Config(_))));
    // a words pre-tokenizer is kept in the saved model
    let words_model = dir.join("words-model");
    output(parse(&args(&format!(
        "train --data {} --out {} --tokenizer byte-bpe --vocab-size 260 --pretokenizer words --steps 1 --batch 1 --block 8 --layers 1 --heads 2 --embd 16 --cache off",
        long.display(),
        words_model.display()
    )))
    .unwrap());
    assert!(std::fs::read_to_string(words_model.join("vocab.json")).unwrap().contains(r#""pretokenizer":"words""#));
    // case markers and unigram: generation writes restored (capitalised) text
    let cased = dir.join("cased.txt");
    std::fs::write(&cased, "Абай Құнанбаев ақын. Абай ҚАЗАҚ ақыны. ".repeat(40)).unwrap();
    for tok in ["byte-bpe --vocab-size 300", "unigram --vocab-size 300"] {
        let m = dir.join("cased-model");
        let _ = std::fs::remove_dir_all(&m);
        output(parse(&args(&format!(
            "train --data {} --out {} --tokenizer {tok} --pretokenizer words --case marker --steps 30 --batch 4 --block 16 --layers 1 --heads 2 --embd 16 --lr 0.02 --cache off",
            cased.display(),
            m.display()
        )))
        .unwrap());
        let vocab = std::fs::read_to_string(m.join("vocab.json")).unwrap();
        assert!(vocab.contains(r#""case":"marker""#), "{tok}");
        let text = output(parse(&args(&format!("generate --model {} --prompt Абай --tokens 40 --temperature 0", m.display()))).unwrap());
        assert!(text.starts_with("Абай") && !text.contains('\u{E000}') && !text.contains('\u{E001}'), "{tok}: {text:?}");
        assert!(text.chars().skip(4).any(char::is_uppercase), "{tok}: the markers were not applied: {text:?}");
        let t = output(parse(&args(&format!("tokenize --model {} --text {}", m.display(), "ҚАЗАҚ"))).unwrap());
        assert!(t.contains("decoded: ҚАЗАҚ"), "{t}");
    }

    // a Llama model learns the pattern too; config.json keeps the architecture
    let llama = dir.join("llama");
    output(parse(&args(&format!(
        "train --data {} --out {} --arch llama --steps 40 --batch 4 --block 8 --layers 1 --heads 2 --embd 16 \
         --dropout 0 --warmup 4 --lr 0.02 --log 10 --eval-interval 20",
        corpus.display(),
        llama.display()
    )))
    .unwrap());
    assert!(std::fs::read_to_string(llama.join("config.json")).unwrap().contains("\"arch\":\"llama\""));
    let generated = output(parse(&args(&format!("generate --model {} --prompt abc --tokens 8 --temperature 0", llama.display()))).unwrap());
    assert_eq!(generated.trim_end(), "abcdefghabc", "llama learned the cyclic pattern");

    let bench = output(parse(&args("benchmark --layers 1 --heads 2 --embd 16 --block 8 --batch 2 --iters 1")).unwrap());
    assert!(bench.contains("forward+backward") && bench.contains("tokens/s"), "{bench}");

    // runtime errors surface as Err
    let mut sink = Vec::new();
    assert!(matches!(run(parse(&args("generate --model /nonexistent --prompt a")).unwrap(), &mut sink), Err(Error::Io(_))));
    assert!(matches!(
        run(parse(&args(&format!("generate --model {} --prompt xyz", model.display()))).unwrap(), &mut sink),
        Err(Error::UnknownToken(_))
    ));
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn threads_option() {
    let inv = parse_invocation(&args("benchmark --threads 1 --layers 1")).unwrap();
    assert_eq!(inv.threads, Some(1));
    assert!(matches!(inv.command, Command::Benchmark(_)));
    assert_eq!(parse_invocation(&args("benchmark")).unwrap().threads, None);
    for bad in ["benchmark --threads", "benchmark --threads x", "benchmark --threads 1 --threads 2", "--threads 2"] {
        assert!(matches!(parse_invocation(&args(bad)), Err(Error::Config(_))), "{bad}");
    }
    let mut out = Vec::new();
    run_invocation(parse_invocation(&args("benchmark --threads 1 --layers 1 --heads 2 --embd 16 --block 8 --batch 1 --iters 1")).unwrap(), &mut out).unwrap();
    rust_math::parallel::set_num_threads(rust_math::parallel::DEFAULT_THREADS);
    assert!(String::from_utf8(out).unwrap().contains("matmul threads: 1"));
}

#[test]
fn a_special_corpus_trains_generates_chats_and_evaluates() {
    let dir = std::env::temp_dir().join(format!("rustgpt-cli-special-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let (data, model, val) = (dir.join("c.jsonl"), dir.join("m"), dir.join("v.txt"));
    let lines = "{\"source\":\"wiki\",\"text\":\"бір екі үш\"}\n{\"source\":\"chat\",\"messages\":[{\"role\":\"user\",\"content\":\"бір\"},{\"role\":\"assistant\",\"content\":\"екі\"}]}\n";
    std::fs::write(&data, lines.repeat(60)).unwrap();
    std::fs::write(&val, "бір екі").unwrap();
    let (d, m) = (data.display(), model.display());
    let train = format!("train --data {d} --special on --tokenizer unigram --vocab-size 280 --pretokenizer words --arch llama --layers 1 --embd 16 --heads 2 --block 16 --dropout 0 --batch 8 --steps 150 --lr 1e-2 --out {m}");
    let text = output(parse(&args(&train)).unwrap());
    assert!(text.contains("tokenizer and tokens built"), "{text}");
    // the model has learnt where a document ends: generation stops there
    let text = output(parse(&["generate", "--model", &m.to_string(), "--prompt", "бір екі", "--tokens", "30", "--temperature", "0"].map(String::from)).unwrap());
    assert!(text.contains("бір екі үш\n") && !text.contains("<|"), "{text:?}");
    let mut out = Vec::new();
    let Command::Chat(c) = parse(&args(&format!("chat --model {m} --temperature 0 --tokens 8"))).unwrap() else { panic!() };
    rust_gpt::cli::run_chat(c, &mut "бір\n".as_bytes(), &mut out).unwrap();
    let text = String::from_utf8(out).unwrap();
    assert!(text.contains("> екі\n"), "{text:?}");
    assert!(output(parse(&args(&format!("eval --model {m} --text {}", val.display()))).unwrap()).contains("nats/char"));
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn parse_clean() {
    let Command::Clean(c) = parse(&args("clean --data a.jsonl --out b.jsonl")).unwrap() else { panic!() };
    assert_eq!((c.data, c.out), (PathBuf::from("a.jsonl"), PathBuf::from("b.jsonl")));
    assert!(c.exclude.is_empty() && c.val.is_none());
    assert_eq!((c.threshold, c.ngram), (0.8, 13));
    let Command::Clean(c) = parse(&args("clean --data a.txt --out b.txt --exclude x.jsonl,y.tsv, --threshold 0.6 --ngram 8 --val v.txt --val-fraction 0.1")).unwrap() else {
        panic!()
    };
    assert_eq!(c.exclude, [PathBuf::from("x.jsonl"), PathBuf::from("y.tsv")]);
    assert_eq!((c.threshold, c.ngram), (0.6, 8));
    assert_eq!(c.val, Some((PathBuf::from("v.txt"), 0.1)));
    let Command::Clean(c) = parse(&args("clean --data a.txt --out b.txt --val v.txt")).unwrap() else { panic!() };
    assert_eq!(c.val, Some((PathBuf::from("v.txt"), 0.02)));
    for bad in [
        "clean --data a.txt",
        "clean --out b.txt",
        "clean --data a.csv --out b.csv",
        "clean --data a.txt --out b.jsonl",
        "clean --data a.txt --out a.txt",
        "clean --data a.txt --out b.txt --val a.txt",
        "clean --data a.txt --out b.txt --val v.jsonl",
        "clean --data a.txt --out b.txt --val-fraction 0.1",
        "clean --data a.txt --out b.txt --val v.txt --val-fraction 1",
        "clean --data a.txt --out b.txt --threshold 0",
        "clean --data a.txt --out b.txt --threshold 1.1",
        "clean --data a.txt --out b.txt --ngram 7",
        "clean --data a.txt --out b.txt --key text",
    ] {
        assert!(matches!(parse(&args(bad)), Err(Error::Config(_))), "{bad}");
    }
    assert!(USAGE.contains("rustgpt clean"));
}

#[test]
fn clean_end_to_end() {
    let dir = std::env::temp_dir().join(format!("rustgpt-clean-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let words = |from: usize, n: usize| (from..from + n).map(|i| format!("сөз{i}")).collect::<Vec<_>>().join(" ");
    let line = |q: &str, a: &str| format!(r#"{{"messages": [{{"role": "user", "content": "{q}"}}, {{"role": "assistant", "content": "{a}"}}]}}"#);
    let mut lines: Vec<String> = (0..60).map(|i| line(&words(i * 1000, 8), &words(i * 1000 + 500, 30))).collect();
    lines.push(lines[3].replace("сөз3000", "СӨЗ3000")); // the same words
    lines.push(line(&words(90_000, 8), &format!("{} {}", words(77_000, 5), words(88_000, 20)))); // overlaps the benchmark
    std::fs::write(dir.join("chat.jsonl"), lines.join("\n") + "\n").unwrap();
    std::fs::write(dir.join("bench.jsonl"), format!("{{\"question\": \"{}\", \"answers\": [\"иә\"]}}\n", words(88_000, 15))).unwrap();
    let p = |name: &str| dir.join(name).display().to_string();
    let cmd = format!("clean --data {} --out {} --val {} --val-fraction 0.3 --exclude {}", p("chat.jsonl"), p("train.jsonl"), p("val.jsonl"), p("bench.jsonl"));
    let log = output(parse(&args(&cmd)).unwrap());
    assert!(log.contains("62 documents"), "{log}");
    assert!(log.contains("1 overlapping an --exclude text, 1 repeats"), "{log}");
    let read = |name: &str| std::fs::read_to_string(dir.join(name)).unwrap();
    let (train, val) = (read("train.jsonl"), read("val.jsonl"));
    assert_eq!(train.lines().count() + val.lines().count(), 60);
    assert!(!val.is_empty() && !train.is_empty());
    // lines are written back unchanged, in input order
    let order: Vec<usize> = train.lines().map(|l| lines.iter().position(|x| x == l).unwrap()).collect();
    assert!(order.windows(2).all(|w| w[0] < w[1]));
    // the same input gives the same files
    output(parse(&args(&cmd)).unwrap());
    assert_eq!((read("train.jsonl"), read("val.jsonl")), (train, val));
    assert!(!dir.join("train.jsonl.tmp").exists());
    std::fs::remove_dir_all(&dir).unwrap();
}
