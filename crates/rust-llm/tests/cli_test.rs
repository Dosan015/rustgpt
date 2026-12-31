mod common;

use std::path::PathBuf;

use common::{f32s, u16s, write_safetensors, TempDir, T};
use rust_llm::cli::{parse, run, Command, USAGE};
use rust_llm::convert::Target;
use rust_llm::qwen3::KvPrecision;
use rust_llm::rglm::Rglm;
use rust_llm::Error;

fn args(s: &str) -> Vec<String> {
    s.split_whitespace().map(String::from).collect()
}

fn config_error(s: &str) -> String {
    match parse(&args(s)) {
        Err(Error::Config(m)) => m,
        other => panic!("{s}: expected a config error, got {other:?}"),
    }
}

#[test]
fn parses_commands() {
    assert_eq!(parse(&[]).unwrap(), Command::Help);
    for h in ["help", "--help", "-h"] {
        assert_eq!(parse(&args(h)).unwrap(), Command::Help);
    }
    assert_eq!(
        parse(&args("convert --input in --output out.rglm --dtype bf16 --skip visual. --skip mtp.")).unwrap(),
        Command::Convert {
            input: PathBuf::from("in"),
            output: PathBuf::from("out.rglm"),
            target: Target::BF16,
            skip: vec!["visual.".into(), "mtp.".into()],
            q4: Default::default(),
        }
    );
    let Command::Convert { target, q4, .. } = parse(&args("convert --input a --output b --dtype mixed --q4 gate,up:0-3")).unwrap() else { panic!() };
    assert_eq!((target, q4.to_string().as_str()), (Target::Mixed, "gate,up:0-3"));
    assert_eq!(
        parse(&args("mix --base a.rglm --with b.rglm --take down --output c.rglm")).unwrap(),
        Command::Mix { base: "a.rglm".into(), with: "b.rglm".into(), take: rust_llm::mix::Selection::parse("down").unwrap(), output: "c.rglm".into() }
    );
    for (flag, target) in [("keep", Target::Keep), ("f32", Target::F32)] {
        let Command::Convert { target: t, .. } = parse(&args(&format!("convert --input a --output b --dtype {flag}"))).unwrap() else {
            panic!()
        };
        assert_eq!(t, target);
    }
    assert_eq!(parse(&args("inspect m.rglm")).unwrap(), Command::Inspect { path: "m.rglm".into(), tensors: false });
    assert_eq!(parse(&args("inspect --tensors m.rglm")).unwrap(), Command::Inspect { path: "m.rglm".into(), tensors: true });
}

#[test]
fn parse_errors() {
    assert!(config_error("convert --output o").contains("--input"));
    assert!(config_error("convert --input i").contains("--output"));
    assert!(config_error("convert --input i --output o --dtype f16").contains("--dtype"));
    for (flag, target) in [("q8", Target::Q8), ("q4", Target::Q4)] {
        let Command::Convert { target: t, .. } = parse(&args(&format!("convert --input a --output b --dtype {flag}"))).unwrap() else { panic!() };
        assert_eq!(t, target);
    }
    assert!(config_error("convert --input").contains("needs a value"));
    assert!(config_error("convert --input i --output o --dtype mixed").contains("--dtype mixed needs --q4"));
    assert!(config_error("convert --input i --output o --q4 up").contains("--q4 needs --dtype mixed"));
    assert!(config_error("convert --input i --output o --dtype mixed --q4 upp").contains("unknown kind"));
    for (cmd, needle) in [
        ("mix --with b --take up --output o", "mix needs --base"),
        ("mix --base a --take up --output o", "mix needs --with"),
        ("mix --base a --with b --output o", "mix needs --take"),
        ("mix --base a --with b --take up", "mix needs --output"),
        ("mix --base a --with b --take up:9-1 --output o", "is empty"),
        ("mix --base", "needs a value"),
        ("mix --base a --fast", "unknown flag"),
    ] {
        assert!(config_error(cmd).contains(needle), "{cmd}");
    }
    assert!(config_error("convert --input i --output o --fast").contains("unknown flag"));
    assert!(config_error("inspect").contains("PATH"));
    assert!(config_error("inspect a b").contains("unexpected argument"));
    assert!(config_error("inspect a --all").contains("unknown flag"));
    assert!(config_error("train").contains("unknown command"));
}

#[test]
fn convert_and_inspect_end_to_end() {
    let dir = TempDir::new("cli");
    let model = dir.join("model");
    std::fs::create_dir(&model).unwrap();
    std::fs::write(model.join("config.json"), "{\"hidden_size\":4}").unwrap();
    write_safetensors(
        &model.join("model.safetensors"),
        &[
            T { name: "lm_head.weight", dtype: "BF16", shape: vec![2, 2], data: u16s(&[0x3F80, 0, 0, 0x3F80]) },
            T { name: "norm.weight", dtype: "F32", shape: vec![2], data: f32s(&[1.0, 1.0]) },
            T { name: "visual.w", dtype: "F32", shape: vec![1], data: f32s(&[0.0]) },
        ],
        &[],
    );
    let out_file = dir.join("m.rglm");
    let mut out = Vec::new();
    let cmd = format!("convert --input {} --output {} --skip visual.", model.display(), out_file.display());
    run(parse(&args(&cmd)).unwrap(), &mut out).unwrap();
    let text = String::from_utf8(out).unwrap();
    assert!(text.contains("2 tensors (1 skipped), 6 parameters"), "{text}");
    let m = Rglm::open(&out_file).unwrap();
    assert_eq!(m.meta("config.json"), Some("{\"hidden_size\":4}"));
    assert_eq!(m.read_f32("lm_head.weight").unwrap(), [1.0, 0.0, 0.0, 1.0]);

    let mut out = Vec::new();
    run(parse(&args(&format!("inspect --tensors {}", out_file.display()))).unwrap(), &mut out).unwrap();
    let text = String::from_utf8(out).unwrap();
    assert!(text.contains(".rglm v1"), "{text}");
    assert!(text.contains("metadata config.json: 17 B"), "{text}");
    assert!(text.contains("tensors: 2 (1 BF16, 1 F32), parameters: 6, data: 16 B"), "{text}");
    assert!(text.contains("  lm_head.weight  BF16 [2, 2]"), "{text}");

    let mut out = Vec::new();
    run(parse(&args(&format!("inspect {}", model.display()))).unwrap(), &mut out).unwrap();
    let text = String::from_utf8(out).unwrap();
    assert!(text.contains("safetensors, 1 file(s)"), "{text}");
    assert!(text.contains("tensors: 3 (1 BF16, 2 F32), parameters: 7"), "{text}");
    assert!(!text.contains("norm.weight"), "no listing without --tensors");

    let mut out = Vec::new();
    run(Command::Help, &mut out).unwrap();
    assert_eq!(String::from_utf8(out).unwrap(), USAGE);

    // errors from the files propagate
    let mut out = Vec::new();
    let missing = format!("inspect {}", dir.join("nope").display());
    assert!(run(parse(&args(&missing)).unwrap(), &mut out).is_err());
}

#[test]
fn human_sizes_in_reports() {
    let dir = TempDir::new("cli-size");
    let n = 300_000;
    write_safetensors(&dir.join("model.safetensors"), &[T { name: "big", dtype: "F32", shape: vec![n], data: f32s(&vec![0.5; n]) }], &[]);
    let mut out = Vec::new();
    let cmd = format!("convert --input {} --output {}", dir.path().display(), dir.join("m.rglm").display());
    run(parse(&args(&cmd)).unwrap(), &mut out).unwrap();
    let text = String::from_utf8(out).unwrap();
    assert!(text.contains("1.2 MB"), "{text}");
}

#[test]
fn parses_tokenize() {
    use rust_llm::cli::Input;
    assert_eq!(
        parse(&args("tokenize --tokenizer t.json --text hi --chat --plain --ids")).unwrap(),
        Command::Tokenize { tokenizer: "t.json".into(), input: Input::Text("hi".into()), chat: true, plain: true, ids: true }
    );
    assert_eq!(
        parse(&args("tokenize --tokenizer m.rglm --file in.txt")).unwrap(),
        Command::Tokenize { tokenizer: "m.rglm".into(), input: Input::File("in.txt".into()), chat: false, plain: false, ids: false }
    );
    assert!(config_error("tokenize --text hi").contains("--tokenizer"));
    assert!(config_error("tokenize --tokenizer t").contains("--text or --file"));
    assert!(config_error("tokenize --tokenizer").contains("needs a value"));
    assert!(config_error("tokenize --tokenizer t --text x --fast").contains("unknown flag"));
}

#[test]
fn tokenize_from_json_directory_and_rglm() {
    let dir = TempDir::new("cli-tok");
    let model = dir.join("model");
    std::fs::create_dir(&model).unwrap();
    std::fs::write(model.join("tokenizer.json"), common::Spec::new().json()).unwrap();
    std::fs::write(model.join("tokenizer_config.json"), "{}").unwrap();
    write_safetensors(&model.join("model.safetensors"), &[T { name: "w", dtype: "F32", shape: vec![1], data: f32s(&[1.0]) }], &[]);
    let rglm = dir.join("m.rglm");
    run(parse(&args(&format!("convert --input {} --output {}", model.display(), rglm.display()))).unwrap(), &mut Vec::new()).unwrap();
    let m = Rglm::open(&rglm).unwrap();
    assert!(m.meta("tokenizer.json").is_some() && m.meta("tokenizer_config.json").is_some());
    assert!(m.meta("config.json").is_none(), "only files that exist are stored");
    let input = dir.join("in.txt");
    std::fs::write(&input, "hello world").unwrap();
    for source in [model.join("tokenizer.json"), model.clone(), rglm.clone()] {
        let mut out = Vec::new();
        let cmd = format!("tokenize --tokenizer {} --file {}", source.display(), input.display());
        run(parse(&args(&cmd)).unwrap(), &mut out).unwrap();
        let text = String::from_utf8(out).unwrap();
        assert!(text.starts_with("7 tokens for 11 characters"), "{text}");
        assert!(text.contains("ids: [258, 111, 259, 111, 114, 108, 100]"), "{text}");
        assert!(text.contains("pieces: [\"hell\", \"o\", \" w\""), "{text}");
        assert!(text.contains("decode(encode(text)) == NFC(text): true"), "{text}");
    }
    // --chat recognises the template's control tokens; --plain alone does not
    let mut out = Vec::new();
    run(parse(&args(&format!("tokenize --tokenizer {} --text <|im_start|>", rglm.display()))).unwrap(), &mut out).unwrap();
    assert!(String::from_utf8(out).unwrap().contains("ids: [261]"));
    let mut out = Vec::new();
    run(parse(&args(&format!("tokenize --tokenizer {} --text <|im_start|> --plain", rglm.display()))).unwrap(), &mut out).unwrap();
    assert!(!String::from_utf8(out).unwrap().contains("ids: [261]"));
    let mut out = Vec::new();
    run(parse(&args(&format!("tokenize --tokenizer {} --text hi --chat", rglm.display()))).unwrap(), &mut out).unwrap();
    assert!(String::from_utf8(out).unwrap().contains("ids: [261, 117, 115, 101, 114, 10"), "user turn starts with <|im_start|>user\\n");
    // an .rglm without a tokenizer, and a missing file
    let bare_dir = dir.join("bare");
    std::fs::create_dir(&bare_dir).unwrap();
    std::fs::copy(model.join("model.safetensors"), bare_dir.join("model.safetensors")).unwrap();
    let bare = dir.join("bare.rglm");
    run(parse(&args(&format!("convert --input {} --output {}", bare_dir.display(), bare.display()))).unwrap(), &mut Vec::new()).unwrap();
    let r = run(parse(&args(&format!("tokenize --tokenizer {} --text x", bare.display()))).unwrap(), &mut Vec::new());
    assert!(matches!(r, Err(Error::Config(m)) if m.contains("does not contain tokenizer.json")));
    let r = run(parse(&args(&format!("tokenize --tokenizer {} --file {}", rglm.display(), dir.join("nope").display()))).unwrap(), &mut Vec::new());
    assert!(matches!(r, Err(Error::Io(_))));
}

#[test]
fn parses_draft() {
    let Command::Generate(a) = parse(&args("generate --model m --prompt p")).unwrap() else { panic!() };
    assert_eq!(a.draft, 0);
    let Command::Generate(a) = parse(&args("generate --model m --prompt p --draft 4")).unwrap() else { panic!() };
    assert_eq!(a.draft, 4);
    let Command::Chat(a) = parse(&args("chat --model m --draft 11")).unwrap() else { panic!() };
    assert_eq!(a.draft, 11);
    let Command::Eval(a) = parse(&args("eval --model m --file f --draft 1")).unwrap() else { panic!() };
    assert_eq!(a.draft, 1);
    let Command::Chat(a) = parse(&args("chat --model m --draft 0")).unwrap() else { panic!() };
    assert_eq!(a.draft, 0);
    // a draft model alone drafts 4 tokens; with --draft N it drafts N
    let Command::Chat(a) = parse(&args("chat --model m --draft-model s.rglm")).unwrap() else { panic!() };
    assert_eq!((a.draft, a.draft_model.as_deref()), (rust_llm::cli::DEFAULT_MODEL_DRAFT, Some(std::path::Path::new("s.rglm"))));
    let Command::Generate(a) = parse(&args("generate --model m --prompt p --draft-model s --draft 7")).unwrap() else { panic!() };
    assert_eq!((a.draft, a.draft_model.is_some()), (7, true));
    let Command::Eval(a) = parse(&args("eval --model m --file f --draft-model s")).unwrap() else { panic!() };
    assert_eq!(a.draft, 4);
    assert!(config_error("chat --model m --draft-model").contains("needs a value"));
}

#[test]
fn parses_generate() {
    use rust_llm::cli::GenerateArgs;
    let Command::Generate(a) = parse(&args("generate --model m.rglm --prompt hi")).unwrap() else { panic!() };
    assert_eq!(
        a,
        GenerateArgs {
            model: "m.rglm".into(),
            prompt: "hi".into(),
            chat: false,
            think: false,
            tokens: 200,
            sampler: rust_gpt::sampling::Sampler::greedy(),
            seed: 0,
            threads: 2,
            adapter: None,
            vocab: None,
            draft: 0,
            draft_model: None,
            kv: KvPrecision::F32,
        }
    );
    let cmd = "generate --model m --prompt p --chat --think --tokens 5 --temperature 0.7 --top-k 40 --top-p 0.9 --seed 3 --threads 4";
    let Command::Generate(a) = parse(&args(cmd)).unwrap() else { panic!() };
    assert!(a.chat && a.think);
    assert_eq!(a.threads, 4);
    assert_eq!((a.tokens, a.seed, a.sampler.temperature, a.sampler.top_k, a.sampler.top_p), (5, 3, 0.7, Some(40), Some(0.9)));
    assert!(config_error("generate --prompt p").contains("--model"));
    assert!(config_error("generate --model m").contains("--prompt"));
    assert!(config_error("generate --model m --prompt p --think").contains("--chat"));
    assert!(config_error("generate --model m --prompt p --tokens many").contains("whole number"));
    assert!(config_error("generate --model m --prompt p --temperature hot").contains("number"));
    assert!(config_error("generate --model m --prompt p --seed -1").contains("whole number"));
    assert!(config_error("generate --model m --prompt p --temperature -1").contains("temperature"));
    assert!(config_error("generate --model m --prompt p --fast").contains("unknown flag"));
    assert!(config_error("generate --model").contains("needs a value"));
}

/// The tiny Qwen3 fixture with the 263-token test tokenizer, as one `.rglm`.
fn tiny_model(dir: &TempDir, tokenizer_json: &str) -> PathBuf {
    let src = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/qwen3_tiny");
    let model = dir.join("tiny");
    std::fs::create_dir(&model).unwrap();
    for f in ["config.json", "model.safetensors"] {
        std::fs::copy(format!("{src}/{f}"), model.join(f)).unwrap();
    }
    std::fs::write(model.join("tokenizer.json"), tokenizer_json).unwrap();
    let out = dir.join("tiny.rglm");
    run(parse(&args(&format!("convert --input {} --output {}", model.display(), out.display()))).unwrap(), &mut Vec::new()).unwrap();
    out
}

fn generate(cmd: &str) -> rust_llm::Result<String> {
    let mut out = Vec::new();
    run(parse(&args(cmd))?, &mut out)?;
    Ok(String::from_utf8(out).unwrap())
}

#[test]
fn generate_end_to_end() {
    let dir = TempDir::new("cli-gen");
    let m = tiny_model(&dir, &common::Spec::new().json());
    let greedy = format!("generate --model {} --prompt hello --tokens 8", m.display());
    let a = generate(&greedy).unwrap();
    assert_eq!(a, generate(&greedy).unwrap(), "greedy is deterministic");
    assert!(a.ends_with('\n'));
    let sampled = format!("generate --model {} --prompt hello --tokens 8 --temperature 1.0 --seed 5", m.display());
    assert_eq!(generate(&sampled).unwrap(), generate(&sampled).unwrap(), "same seed, same text");
    let chat = format!("generate --model {} --prompt hello --chat --think --tokens 3", m.display());
    generate(&chat).unwrap();
    // the tiny tokenizer has no <|im_end|>, so generation always runs to --tokens
    let one = format!("generate --model {} --prompt hello --tokens 1", m.display());
    generate(&one).unwrap();
    // speculative decoding runs (this model's f32 weights do not promise the same bits)
    let drafted = format!("generate --model {} --prompt hello --tokens 12 --draft 5", m.display());
    assert!(generate(&drafted).unwrap().ends_with('\n'));
    generate(&format!("{drafted} --tokens 0")).unwrap();
    // an empty prompt, and a tokenizer larger than the model
    let empty = format!("generate --model {} --prompt", m.display());
    assert!(parse(&args(&empty)).is_err());
    let mut big = common::Spec::new();
    big.vocab.push(("zz".into(), 263));
    big.added = r#"[{"id":261,"content":"<|im_start|>","special":true},{"id":262,"content":"<think>"},{"id":264,"content":"<x>"}]"#.into();
    let dir2 = TempDir::new("cli-gen-big");
    let m2 = tiny_model(&dir2, &big.json());
    let r = generate(&format!("generate --model {} --prompt hi", m2.display()));
    assert!(matches!(&r, Err(Error::Config(e)) if e.contains("embeddings")), "{r:?}");
    // a draft model: the same file works; another tokenizer is refused
    let own = format!("generate --model {} --prompt hello --tokens 12 --draft-model {}", m.display(), m.display());
    assert!(generate(&own).unwrap().ends_with('\n'));
    let r = generate(&format!("generate --model {} --prompt hello --draft-model {}", m.display(), m2.display()));
    assert!(matches!(&r, Err(Error::Config(e)) if e.contains("tokenizer")), "{r:?}");
}

/// A backend that counts the tokens its engines run and records the contexts asked for.
#[derive(Default)]
struct Counting {
    tokens: std::cell::Cell<usize>,
    contexts: std::cell::RefCell<Vec<usize>>,
}

struct Counted<'a> {
    inner: rust_llm::session::CpuEngine<'a>,
    tokens: &'a std::cell::Cell<usize>,
}

impl rust_llm::session::Engine for Counted<'_> {
    fn forward(&mut self, tokens: &[u32]) -> rust_llm::Result<Vec<f32>> {
        self.tokens.set(self.tokens.get() + tokens.len());
        self.inner.forward(tokens)
    }

    fn truncate(&mut self, len: usize) -> usize {
        self.inner.truncate(len)
    }
}

/// The CPU model, counting through its backend.
struct CountedModel<'a> {
    model: rust_llm::qwen3::Qwen3,
    backend: &'a Counting,
}

impl rust_llm::session::Model for CountedModel<'_> {
    fn config(&self) -> &rust_llm::qwen3::Qwen3Config {
        self.model.config()
    }

    fn engine(&self, context: usize) -> rust_llm::Result<Box<dyn rust_llm::session::Engine + '_>> {
        self.backend.contexts.borrow_mut().push(context);
        Ok(Box::new(Counted { inner: rust_llm::session::CpuEngine::new(&self.model), tokens: &self.backend.tokens }))
    }
}

impl rust_llm::session::Backend for Counting {
    fn load<'a>(&'a self, file: &Rglm, adapter: Option<&std::path::Path>, vocab: Option<&std::path::Path>) -> rust_llm::Result<Box<dyn rust_llm::session::Model + 'a>> {
        Ok(Box::new(CountedModel { model: rust_llm::session::load_qwen3(file, adapter, vocab)?, backend: self }))
    }

    fn describe(&self) -> String {
        "counting".into()
    }
}

#[test]
fn generate_and_chat_run_on_the_given_backend() {
    use rust_llm::cli::{chat, chat_with, run_with, ChatArgs};
    let dir = TempDir::new("cli-backend");
    let m = tiny_model(&dir, &common::Spec::new().json());
    // "hello" is two tokens (hell + o); the last of 8 produced tokens is not fed back
    let cmd = format!("generate --model {} --prompt hello --tokens 8", m.display());
    let backend = Counting::default();
    let mut out = Vec::new();
    run_with(parse(&args(&cmd)).unwrap(), &mut out, &backend).unwrap();
    assert_eq!(String::from_utf8(out).unwrap(), generate(&cmd).unwrap(), "the same text as on the CPU");
    assert_eq!((backend.tokens.get(), backend.contexts.borrow().clone()), (2 + 7, vec![2 + 8]));
    // chat: the session runs on the backend's engine, with --context
    let a = ChatArgs { tokens: 4, context: 60, ..ChatArgs::new(&m) };
    let backend = Counting::default();
    let (mut on_backend, mut on_cpu) = (Vec::new(), Vec::new());
    chat_with(&a, &mut &b"hi\nhello\n"[..], &mut on_backend, &backend).unwrap();
    chat(&a, &mut &b"hi\nhello\n"[..], &mut on_cpu).unwrap();
    assert_eq!(on_backend, on_cpu);
    assert!(backend.tokens.get() > 8, "{}", backend.tokens.get());
    assert_eq!(*backend.contexts.borrow(), vec![60]);
}

#[test]
fn perplexity_command() {
    let Command::Perplexity { context, max_tokens, threads, .. } = parse(&args("perplexity --model m --file f")).unwrap() else { panic!() };
    assert_eq!((context, max_tokens, threads), (256, None, 1));
    let cmd = "perplexity --model m --file f --context 64 --max-tokens 100 --threads 4";
    let Command::Perplexity { context, max_tokens, threads, .. } = parse(&args(cmd)).unwrap() else { panic!() };
    assert_eq!((context, max_tokens, threads), (64, Some(100), 4));
    assert!(config_error("perplexity --file f").contains("--model"));
    assert!(config_error("perplexity --model m").contains("--file"));
    assert!(config_error("perplexity --model m --file f --context 1").contains("at least 2"));
    assert!(config_error("perplexity --model m --file f --context x").contains("whole number"));
    assert!(config_error("perplexity --model m --file f --fast").contains("unknown flag"));
    assert!(config_error("perplexity --model").contains("needs a value"));
    let Command::Perplexity { documents, .. } = parse(&args("perplexity --model m --file f")).unwrap() else { panic!() };
    assert!(!documents);
    let Command::Perplexity { documents, .. } = parse(&args("perplexity --model m --file f --documents")).unwrap() else { panic!() };
    assert!(documents);
    assert!(config_error("perplexity --model m --file f --documents --max-tokens 5").contains("whole documents"));
    let Command::Perplexity { kv, .. } = parse(&args("perplexity --model m --file f")).unwrap() else { panic!() };
    assert_eq!(kv, KvPrecision::F32);
    let Command::Perplexity { kv, .. } = parse(&args("perplexity --model m --file f --kv-cache bf16")).unwrap() else { panic!() };
    assert_eq!(kv, KvPrecision::Bf16);
    assert!(config_error("perplexity --model m --file f --kv-cache f16").contains("f32 or bf16"));

    let dir = TempDir::new("cli-ppl");
    let m = tiny_model(&dir, &common::Spec::new().json());
    let text = dir.join("t.txt");
    std::fs::write(&text, "hello world, hello world, hello world").unwrap();
    let run_ppl = |extra: &str| generate(&format!("perplexity --model {} --file {} {extra}", m.display(), text.display()));
    let full = run_ppl("--context 8").unwrap();
    assert!(full.contains("perplexity"), "{full}");
    let limited = run_ppl("--context 8 --max-tokens 5").unwrap();
    assert!(limited.starts_with("5 tokens scored"), "{limited}");
    std::fs::write(&text, "h").unwrap();
    assert!(matches!(run_ppl(""), Err(Error::Config(e)) if e.contains("too short")));

    // With a BOS token (Llama) every window starts with it and every text token is scored.
    let words = "hello world, hello world, hello world";
    std::fs::write(&text, words).unwrap();
    let mut spec = common::Spec::new();
    let n = spec.load().unwrap().encode(words, rust_llm::tokenizer::AddedTokens::AsText).len();
    assert!(full.starts_with(&format!("{} tokens scored", n - n.div_ceil(8))), "{full}");
    spec.post = r#"{"type":"TemplateProcessing","single":[{"SpecialToken":{"id":"<|im_start|>","type_id":0}},{"Sequence":{"id":"A","type_id":0}}],"special_tokens":{"<|im_start|>":{"id":"<|im_start|>","ids":[261],"tokens":["<|im_start|>"]}}}"#.into();
    let dir = TempDir::new("cli-ppl-bos");
    let m = tiny_model(&dir, &spec.json());
    let run_ppl = |extra: &str| generate(&format!("perplexity --model {} --file {} {extra}", m.display(), text.display()));
    assert!(run_ppl("--context 8").unwrap().starts_with(&format!("{n} tokens scored")));
    assert!(run_ppl("--context 8 --max-tokens 5").unwrap().starts_with("5 tokens scored"));
    std::fs::write(&text, "h").unwrap();
    assert!(run_ppl("").unwrap().starts_with("1 tokens scored"), "one text token is enough after BOS");

    // --documents: each document after BOS, every token scored, in pieces of context/2.
    let docs = "hello world, hello\n\n\nworld hello\r\n\r\nhello world, hello world, hello world\n";
    std::fs::write(&text, docs).unwrap();
    let t = spec.load().unwrap();
    let parts = ["hello world, hello", "world hello", "hello world, hello world, hello world"];
    let tokens: usize = parts.iter().map(|p| t.encode(p, rust_llm::tokenizer::AddedTokens::AsText).len()).sum();
    let chars: usize = parts.iter().map(|p| p.chars().count()).sum();
    let report = run_ppl("--context 8 --documents").unwrap();
    assert!(report.starts_with(&format!("3 documents, {chars} chars, {tokens} tokens scored")), "{report}");
    assert!(report.contains("nats/char"), "{report}");
    // nats/char is the per-token mean times tokens per char
    let number = |key: &str| -> f64 { report.split(key).next().unwrap().rsplit(' ').next().unwrap().parse().unwrap() };
    let (per_token, per_char) = (number(" nats/token"), number(" nats/char"));
    assert!((per_char - per_token * tokens as f64 / chars as f64).abs() < 1e-3, "{report}");
    std::fs::write(&text, "\n\n\n").unwrap();
    assert!(matches!(run_ppl("--documents"), Err(Error::Config(e)) if e.contains("no tokens")));
}

#[test]
fn parses_chat() {
    use rust_llm::cli::ChatArgs;
    use rust_llm::generation::GenerationConfig;
    use rust_llm::tokenizer::chat::ChatTemplate;
    let Command::Chat(a) = parse(&args("chat --model m.rglm")).unwrap() else { panic!() };
    assert_eq!(a, ChatArgs::new("m.rglm"));
    assert_eq!((a.tokens, a.context, a.repeat_window, a.presence_penalty, a.think), (512, 2048, 256, 1.0, false));
    let Command::Chat(a) = parse(&args("chat --model m --presence-penalty 0")).unwrap() else { panic!() };
    assert_eq!(a.presence_penalty, 0.0, "0 turns it off");
    let cmd = "chat --model m --system Be-kind --think --template farabi --tokens 9 --context 99 --temperature 0.5 \
               --top-k 0 --top-p 0.9 --repeat-penalty 1.1 --repeat-window 64 --presence-penalty 1.5 --seed 3 --threads 4";
    let Command::Chat(a) = parse(&args(cmd)).unwrap() else { panic!() };
    let expected = ChatArgs {
        system: Some("Be-kind".into()),
        think: true,
        template: Some(ChatTemplate::Farabi),
        tokens: 9,
        context: 99,
        temperature: Some(0.5),
        top_k: Some(0),
        top_p: Some(0.9),
        repeat_penalty: Some(1.1),
        repeat_window: 64,
        presence_penalty: 1.5,
        seed: 3,
        threads: 4,
        ..ChatArgs::new("m")
    };
    assert_eq!(a, expected);
    // flags, then the model's settings, then defaults
    let model = GenerationConfig { temperature: Some(0.6), top_k: Some(40), top_p: Some(0.95), repetition_penalty: Some(1.2), ..Default::default() };
    let (s, p) = a.sampling(&model);
    assert_eq!((s.temperature, s.top_k, s.top_p, p), (0.5, None, Some(0.9), 1.1));
    let (s, p) = ChatArgs::new("m").sampling(&model);
    assert_eq!((s.temperature, s.top_k, s.top_p, p), (0.6, Some(40), Some(0.95), 1.2));
    let (s, p) = ChatArgs::new("m").sampling(&GenerationConfig::default());
    assert_eq!((s.temperature, s.top_k, s.top_p, p), (0.7, Some(20), Some(0.8), 1.0));
    for (cmd, needle) in [
        ("chat", "--model"),
        ("chat --model", "needs a value"),
        ("chat --model m --fast", "unknown flag"),
        ("chat --model m --template llama", "template"),
        ("chat --model m --tokens x", "whole number"),
        ("chat --model m --seed x", "whole number"),
        ("chat --model m --temperature hot", "number"),
        ("chat --model m --temperature -1", "temperature"),
        ("chat --model m --top-p 2", "top_p"),
        ("chat --model m --repeat-penalty 0", "positive"),
        ("chat --model m --presence-penalty x", "number"),
        ("chat --model m --presence-penalty inf", "finite"),
        ("chat --model m --tokens 0", "at least 1"),
        ("chat --model m --tokens 50 --context 50", "less than"),
        ("chat --model m --draft x", "whole number"),
        ("chat --model m --draft 12", "draft"),
        ("generate --model m --prompt p --draft 12", "draft"),
        ("eval --model m --file f --draft 99", "draft"),
    ] {
        assert!(config_error(cmd).contains(needle), "{cmd}");
    }
}

#[test]
fn chat_end_to_end() {
    use rust_llm::cli::{chat, ChatArgs};
    let dir = TempDir::new("cli-chat");
    let src = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/qwen3_tiny");
    let model = dir.join("tiny");
    std::fs::create_dir(&model).unwrap();
    std::fs::copy(format!("{src}/model.safetensors"), model.join("model.safetensors")).unwrap();
    let config = std::fs::read_to_string(format!("{src}/config.json")).unwrap();
    assert!(config.contains("\"max_position_embeddings\": 64"), "{config}");
    std::fs::write(model.join("config.json"), config.replace("\"max_position_embeddings\": 64", "\"max_position_embeddings\": 4096")).unwrap();
    std::fs::write(model.join("tokenizer.json"), common::Spec::new().json()).unwrap();
    std::fs::write(model.join("generation_config.json"), r#"{"temperature":1.0,"eos_token_id":999}"#).unwrap();
    std::fs::write(model.join("chat_template.jinja"), include_str!("fixtures/farabi.jinja")).unwrap();
    let file = dir.join("tiny.rglm");
    let convert = || run(parse(&args(&format!("convert --input {} --output {}", model.display(), file.display()))).unwrap(), &mut Vec::new());
    convert().unwrap();
    let talk = |input: &[u8], edit: &dyn Fn(&mut ChatArgs)| {
        let mut a = ChatArgs { tokens: 4, context: 200, ..ChatArgs::new(&file) };
        edit(&mut a);
        let mut out = Vec::new();
        chat(&a, &mut &input[..], &mut out).map(|()| String::from_utf8(out).unwrap())
    };
    let keep = |_: &mut ChatArgs| {};
    let text = talk(b"hello\n\n/help\n/clear\nhel\\\nlo\n/exit\nnot read\n", &keep).unwrap();
    assert_eq!(text.matches("> ").count(), 6, "six prompts, nothing after /exit: {text}");
    assert!(text.contains("/clear  start a new conversation") && text.contains("(new conversation)"), "{text}");
    assert_eq!(text, talk(b"hello\n\n/help\n/clear\nhel\\\nlo\n/exit\n", &keep).unwrap(), "the same seed");
    // the end of the input leaves; invalid UTF-8 is accepted
    assert!(talk(b"h\xff", &keep).unwrap().ends_with("> \n"));
    assert!(talk(b"h\\", &keep).unwrap().ends_with("> \n"), "input ends inside a continued line");
    // a message that is too long is reported, and the chat goes on
    let long = [&[b'x'; 300][..], b"\nhi\n"].concat();
    let text = talk(&long, &keep).unwrap();
    assert!(text.contains("error: the message needs"), "{text}");
    assert_eq!(text.matches("> ").count(), 3);
    // bad options and files
    assert!(matches!(talk(b"", &|a| a.context = 5000), Err(Error::Config(m)) if m.contains("4096")));
    assert!(matches!(talk(b"", &|a| a.model = dir.join("nope")), Err(Error::Io(_))));
    std::fs::write(model.join("chat_template.jinja"), "{{ x }}").unwrap();
    convert().unwrap();
    assert!(matches!(talk(b"", &keep), Err(Error::Config(m)) if m.contains("--template")));
    talk(b"hi\n", &|a| a.template = Some(rust_llm::tokenizer::chat::ChatTemplate::Qwen3)).unwrap();
    std::fs::write(model.join("generation_config.json"), r#"{"top_p":7}"#).unwrap();
    convert().unwrap();
    assert!(matches!(talk(b"", &|a| a.template = Some(Default::default())), Err(Error::Format(m)) if m.contains("top_p")));
    // an output that fails
    struct Broken;
    impl std::io::Write for Broken {
        fn write(&mut self, _: &[u8]) -> std::io::Result<usize> {
            Err(std::io::ErrorKind::BrokenPipe.into())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }
    std::fs::remove_file(model.join("generation_config.json")).unwrap();
    std::fs::remove_file(model.join("chat_template.jinja")).unwrap();
    convert().unwrap();
    assert!(matches!(chat(&ChatArgs::new(&file), &mut &b"hi\n"[..], &mut Broken), Err(Error::Io(_))));
}

#[test]
fn parses_finetune() {
    use rust_llm::qwen3::LoraTarget;
    let Command::Finetune(a) = parse(&args("finetune --model m --data d --out o")).unwrap() else { panic!() };
    assert_eq!((a.resume, a.max_len, a.spec.rank, a.spec.alpha, a.options.steps, a.options.batch), (false, 256, 8, 16.0, 500, 8));
    assert_eq!(a.spec.targets, [LoraTarget::Q, LoraTarget::V]);
    let cmd = "finetune --model m --data d --out o --rank 4 --alpha 8 --targets up,q --steps 9 --batch 2 --micro-tokens 99 --lr 0.001 \
               --warmup 3 --valid 5 --eval-interval 6 --save-interval 7 --seed 8 --max-len 64 --template farabi --threads 4";
    let Command::Finetune(a) = parse(&args(cmd)).unwrap() else { panic!() };
    let o = &a.options;
    assert_eq!((o.steps, o.batch, o.micro_tokens, o.lr, o.warmup, o.valid), (9, 2, 99, 0.001, 3, 5));
    assert_eq!((o.eval_interval, o.save_interval, o.seed, a.max_len, a.threads), (6, 7, 8, 64, 4));
    assert_eq!((a.spec.rank, a.spec.alpha, a.spec.targets.as_slice()), (4, 8.0, &[LoraTarget::Q, LoraTarget::Up][..]));
    let Command::Finetune(a) = parse(&args("finetune --resume o --model m --data d --threads 2")).unwrap() else { panic!() };
    assert!(a.resume && a.out.as_os_str() == "o");
    for (cmd, needle) in [
        ("finetune --data d --out o", "--model"),
        ("finetune --model m --out o", "--data"),
        ("finetune --model m --data d", "--out"),
        ("finetune --model m --data d --resume o --steps 5", "--resume"),
        ("finetune --model m --data d --out o --targets z", "target"),
        ("finetune --model m --data d --out o --rank 0", "rank"),
        ("finetune --model m --data d --out o --lr x", "number"),
        ("finetune --model m --data d --out o --steps 0", "at least 1"),
        ("finetune --model m --data d --out o --fast", "unknown flag"),
        ("finetune --model", "needs a value"),
    ] {
        assert!(config_error(cmd).contains(needle), "{cmd}");
    }
    let Command::Generate(a) = parse(&args("generate --model m --prompt p --adapter x")).unwrap() else { panic!() };
    assert_eq!(a.adapter, Some(PathBuf::from("x")));
    let Command::Chat(a) = parse(&args("chat --model m --adapter x")).unwrap() else { panic!() };
    assert_eq!(a.adapter, Some(PathBuf::from("x")));
    let Command::Perplexity { adapter, .. } = parse(&args("perplexity --model m --file f --adapter x")).unwrap() else { panic!() };
    assert_eq!(adapter, Some(PathBuf::from("x")));
}

#[test]
fn finetune_end_to_end() {
    let dir = TempDir::new("cli-finetune");
    let mut spec = common::Spec::new();
    spec.added = r#"[{"id":261,"content":"<|im_start|>"},{"id":262,"content":"<think>"},{"id":263,"content":"<|im_end|>"}]"#.into();
    let m = tiny_model(&dir, &spec.json());
    let data = dir.join("d.jsonl");
    let lines: String = (0..12).map(|i| format!("{{\"text\":\"abcabcabc{}\"}}\n", "abc".repeat(i % 3))).collect();
    std::fs::write(&data, lines).unwrap();
    let lora = dir.join("a.lora");
    let common = format!("--model {} --data {}", m.display(), data.display());
    let cmd = format!("finetune {common} --out {} --steps 30 --batch 4 --lr 0.01 --valid 2 --eval-interval 10 --targets q,v,down", lora.display());
    let log = generate(&cmd).unwrap();
    assert!(log.starts_with("12 examples (0 too long, 0 empty)\n10 for training, 2 for validation"), "{log}");
    assert!(log.contains("step 30: validation loss") && log.contains("step 25: saved") && log.contains("wrote"), "{log}");
    // the adapter helps on such a text, and generate and chat accept it
    let text = dir.join("t.txt");
    std::fs::write(&text, "abcabcabcabcabc").unwrap();
    let ppl = |extra: &str| {
        let out = generate(&format!("perplexity --model {} --file {} {extra}", m.display(), text.display())).unwrap();
        out.trim().rsplit(' ').next().unwrap().parse::<f64>().unwrap()
    };
    let adapter = format!("--adapter {}", lora.display());
    let (before, after) = (ppl(""), ppl(&adapter));
    assert!(after < 0.7 * before, "{before} → {after}");
    generate(&format!("generate --model {} --prompt abc --tokens 2 {adapter}", m.display())).unwrap();
    // existing output, nothing to resume, a file that is not an adapter
    assert!(matches!(generate(&cmd), Err(Error::Config(e)) if e.contains("already exists")));
    assert!(matches!(generate(&format!("finetune {common} --resume {}", lora.display())), Err(Error::Io(_))));
    let r = generate(&format!("generate --model {} --prompt a --adapter {}", m.display(), m.display()));
    assert!(matches!(r, Err(Error::Config(e)) if e.contains("not a LoRA adapter")));
}

#[test]
fn parses_eval() {
    use rust_llm::cli::{EvalArgs, EVAL_SYSTEM};
    use rust_llm::tokenizer::chat::ChatTemplate;
    let Command::Eval(a) = parse(&args("eval --model m --file q.jsonl")).unwrap() else { panic!() };
    assert_eq!(a, EvalArgs::new("m", "q.jsonl"));
    assert_eq!((a.system.as_str(), a.tokens, a.repeat_penalty, a.presence_penalty, a.verbose), (EVAL_SYSTEM, 64, 1.0, 0.0, false));
    assert_eq!((a.sampler, a.seed), (rust_gpt::sampling::Sampler::greedy(), 0));
    let cmd = "eval --model m --file f --system Be-brief --template farabi --tokens 9 --repeat-penalty 1.1 --presence-penalty -0.5 \
               --temperature 0.7 --top-k 0 --top-p 0.8 --seed 5 --threads 4 --adapter a --verbose";
    let Command::Eval(a) = parse(&args(cmd)).unwrap() else { panic!() };
    let expected = EvalArgs {
        system: "Be-brief".into(),
        template: Some(ChatTemplate::Farabi),
        tokens: 9,
        repeat_penalty: 1.1,
        presence_penalty: -0.5,
        sampler: rust_gpt::sampling::Sampler { temperature: 0.7, top_k: None, top_p: Some(0.8) },
        seed: 5,
        threads: 4,
        adapter: Some("a".into()),
        verbose: true,
        ..EvalArgs::new("m", "f")
    };
    assert_eq!(a, expected);
    let empty = parse(&["eval", "--model", "m", "--file", "f", "--system", ""].map(String::from)).unwrap();
    assert!(matches!(empty, Command::Eval(a) if a.system.is_empty()));
    for (cmd, needle) in [
        ("eval --file f", "--model"),
        ("eval --model m", "--file"),
        ("eval --model", "needs a value"),
        ("eval --model m --file f --fast", "unknown flag"),
        ("eval --model m --file f --template llama", "template"),
        ("eval --model m --file f --tokens x", "whole number"),
        ("eval --model m --file f --tokens 0", "at least 1"),
        ("eval --model m --file f --repeat-penalty x", "number"),
        ("eval --model m --file f --repeat-penalty 0", "positive"),
        ("eval --model m --file f --repeat-penalty NaN", "positive"),
        ("eval --model m --file f --presence-penalty NaN", "finite"),
        ("eval --model m --file f --temperature -1", "temperature"),
        ("eval --model m --file f --top-p 2", "top_p"),
        ("eval --model m --file f --seed x", "whole number"),
    ] {
        assert!(config_error(cmd).contains(needle), "{cmd}");
    }
}

#[test]
fn eval_end_to_end() {
    use rust_llm::cli::{eval, EvalArgs};
    let dir = TempDir::new("cli-eval");
    let m = tiny_model(&dir, &common::Spec::new().json());
    let questions = dir.join("q.jsonl");
    // the tiny model replies with random tokens, never "zzzz"
    std::fs::write(
        &questions,
        "{\"category\": \"x\", \"question\": \"hi\", \"answers\": [\"zzzz\"]}\n{\"category\": \"y\", \"question\": \"ho\", \"answers\": [\"zzzz\"], \"kazakh\": false}\n",
    )
    .unwrap();
    let run_eval = |edit: &dyn Fn(&mut EvalArgs)| {
        // the tiny model allows only 64 positions: no system message, short replies
        let mut a = EvalArgs { system: String::new(), tokens: 4, ..EvalArgs::new(&m, &questions) };
        edit(&mut a);
        let mut out = Vec::new();
        eval(&a, &mut out).map(|()| String::from_utf8(out).unwrap())
    };
    let keep = |_: &mut EvalArgs| {};
    let text = run_eval(&keep).unwrap();
    assert!(text.starts_with("2 questions; loaded in "), "{text}");
    assert!(text.contains("[1/2] wrong") && text.contains("| x | hi\n") && text.contains("[2/2] wrong"), "{text}");
    assert!(text.contains("correct: 0/2 (0.0%)\n  x: 0/1 (0.0%)\n  y: 0/1 (0.0%)\n"), "{text}");
    assert!(text.contains("\ntook "), "{text}");
    let strip_times = |s: &str| s.lines().filter(|l| !l.contains("loaded in") && !l.starts_with("took")).collect::<Vec<_>>().join("\n");
    assert_eq!(strip_times(&text), strip_times(&run_eval(&keep).unwrap()), "greedy is deterministic");
    run_eval(&|a| a.verbose = true).unwrap();
    // through run(), with the default system message, which does not fit 64 positions
    let r = generate(&format!("eval --model {} --file {} --tokens 4", m.display(), questions.display()));
    assert!(matches!(&r, Err(Error::Config(e)) if e.contains("context")), "{r:?}");
    // bad question files carry their path
    std::fs::write(&questions, "{}").unwrap();
    let r = run_eval(&keep);
    assert!(matches!(&r, Err(Error::Format(e)) if e.starts_with(&format!("{}: line 1: ", questions.display()))), "{r:?}");
    assert!(matches!(run_eval(&|a| a.file = dir.join("nope")), Err(Error::Io(_))));
}

#[test]
fn parses_bench() {
    use rust_gpt::sampling::Sampler;
    let Command::Bench(a) = parse(&args("bench --model m")).unwrap() else { panic!() };
    assert_eq!(a.model, PathBuf::from("m"));
    assert_eq!((a.plan.prompts.clone(), a.plan.contexts.clone(), a.plan.tokens, a.plan.repeat, a.plan.threads.clone()), (vec![128, 512], vec![0, 1024], 32, 3, vec![1, 4]));
    assert_eq!(a.plan.sampler, Sampler::top_p(0.8, 0.7));
    assert_eq!((a.text, a.vocab, a.kv), (None, None, KvPrecision::F32));
    let cmd = "bench --model m --prompts 8,16 --contexts 0 --tokens 5 --repeat 2 --threads 2 --text t.txt --temperature 1 --top-k 20 --top-p 0.9 --vocab v.json --kv-cache bf16";
    let Command::Bench(a) = parse(&args(cmd)).unwrap() else { panic!() };
    assert_eq!((a.plan.prompts.clone(), a.plan.contexts.clone(), a.plan.tokens, a.plan.repeat, a.plan.threads.clone()), (vec![8, 16], vec![0], 5, 2, vec![2]));
    assert_eq!(a.plan.sampler, Sampler { temperature: 1.0, top_k: Some(20), top_p: Some(0.9) });
    assert_eq!((a.text, a.vocab, a.kv), (Some(PathBuf::from("t.txt")), Some(PathBuf::from("v.json")), KvPrecision::Bf16));
    // an empty list leaves out that kind of row; --top-k 0 removes the limit
    let empty: Vec<String> = ["bench", "--model", "m", "--prompts", "", "--top-k", "0"].map(String::from).to_vec();
    let Command::Bench(a) = parse(&empty).unwrap() else { panic!() };
    assert!(a.plan.prompts.is_empty());
    assert_eq!(a.plan.sampler.top_k, None);
    assert!(config_error("bench").contains("--model"));
    assert!(config_error("bench --model m --threads 0").contains("--threads"));
    assert!(config_error("bench --model m --prompts 0").contains("at least 1"));
    assert!(config_error("bench --model m --repeat 0").contains("at least 1"));
    assert!(config_error("bench --model m --tokens 0").contains("at least 1"));
    assert!(config_error("bench --model m --prompts 1,x").contains("comma-separated"));
    assert!(config_error("bench --model m --top-p 2").contains("top_p"));
    assert!(config_error("bench --model m --kv-cache f16").contains("f32 or bf16"));
    assert!(config_error("bench --model m --fast").contains("unknown flag"));
    assert!(config_error("bench --model").contains("needs a value"));
}

#[test]
fn bench_end_to_end() {
    let dir = TempDir::new("cli-bench");
    let m = tiny_model(&dir, &common::Spec::new().json());
    for kv in ["f32", "bf16"] {
        let cmd = format!("bench --model {} --prompts 3 --contexts 0,4 --tokens 2 --repeat 2 --threads 1,2 --kv-cache {kv}", m.display());
        let mut out = Vec::new();
        run(parse(&args(&cmd)).unwrap(), &mut out).unwrap();
        let text = String::from_utf8(out).unwrap();
        // 2 rounds × 2 thread counts × (1 prefill + 2 decode rows), then 2 × 3 summary rows
        assert_eq!(text.lines().filter(|l| l.starts_with("prefill\t") || l.starts_with("decode\t")).count(), 12 + 6, "{text}");
        assert!(text.contains(rust_llm::bench::HEADER), "{text}");
        assert!(text.contains(&format!("{} KV cache", if kv == "f32" { "F32" } else { "Bf16" })), "{text}");
    }
    // the GPU-style default refuses a bf16 cache
    let backend = Counting::default();
    let cmd = format!("bench --model {} --prompts 3 --contexts 0 --tokens 1 --repeat 1 --threads 1 --kv-cache bf16", m.display());
    let r = rust_llm::cli::run_with(parse(&args(&cmd)).unwrap(), &mut Vec::new(), &backend);
    assert!(matches!(&r, Err(Error::Config(e)) if e.contains("f32 KV cache")), "{r:?}");
}

#[test]
fn parses_retrieval() {
    use rust_llm::cli::{ChatArgs, EvalArgs};
    assert_eq!(
        parse(&args("index --data w.jsonl --output w.bm25")).unwrap(),
        Command::Index { data: "w.jsonl".into(), output: "w.bm25".into(), prefix: 5, passage_chars: 500, title_weight: 1, key: "text".into(), title_key: "title".into() }
    );
    assert_eq!(
        parse(&args("index --data w.txt --output w.bm25 --prefix 0 --passage-chars 300 --title-weight 4 --key body --title-key name")).unwrap(),
        Command::Index { data: "w.txt".into(), output: "w.bm25".into(), prefix: 0, passage_chars: 300, title_weight: 4, key: "body".into(), title_key: "name".into() }
    );
    assert_eq!(parse(&args("search --docs w.bm25 --query сұрақ")).unwrap(), Command::Search { docs: "w.bm25".into(), query: Some("сұрақ".into()), file: None, top: 3, title_boost: None, docs_min: None });
    assert_eq!(parse(&args("search --docs w.bm25 --file q.jsonl --top 5")).unwrap(), Command::Search { docs: "w.bm25".into(), query: None, file: Some("q.jsonl".into()), top: 5, title_boost: None, docs_min: None });
    assert_eq!(
        parse(&args("search --docs w.bm25 --query q --title-boost 0.5")).unwrap(),
        Command::Search { docs: "w.bm25".into(), query: Some("q".into()), file: None, top: 3, title_boost: Some(0.5), docs_min: None }
    );
    let Command::Chat(a) = parse(&args("chat --model m --docs w.bm25 --docs-top 2")).unwrap() else { panic!() };
    assert_eq!(a, ChatArgs { docs: Some("w.bm25".into()), docs_top: 2, ..ChatArgs::new("m") });
    let Command::Chat(a) = parse(&args("chat --model m --docs w.bm25 --title-boost 0")).unwrap() else { panic!() };
    assert_eq!(a, ChatArgs { docs: Some("w.bm25".into()), title_boost: Some(0.0), ..ChatArgs::new("m") });
    assert_eq!(
        parse(&args("search --docs w.bm25 --query q --docs-min 0.4")).unwrap(),
        Command::Search { docs: "w.bm25".into(), query: Some("q".into()), file: None, top: 3, title_boost: None, docs_min: Some(0.4) }
    );
    let Command::Chat(a) = parse(&args("chat --model m --docs w.bm25 --docs-min 1")).unwrap() else { panic!() };
    assert_eq!(a, ChatArgs { docs: Some("w.bm25".into()), docs_min: Some(1.0), ..ChatArgs::new("m") });
    let Command::Eval(a) = parse(&args("eval --model m --file q --docs w.bm25")).unwrap() else { panic!() };
    assert_eq!(a, EvalArgs { docs: Some("w.bm25".into()), ..EvalArgs::new("m", "q") });
    for (cmd, needle) in [
        ("index --output w.bm25", "--data"),
        ("index --data w.jsonl", "--output"),
        ("index --data w.csv --output w.bm25", ".jsonl or .txt"),
        ("index --data w.txt --output w.bm25 --passage-chars 0", "at least 1"),
        ("index --data w.txt --output w.bm25 --prefix x", "whole number"),
        ("index --data w.txt --output w.bm25 --title-weight 0", "1 to 1000"),
        ("index --data w.txt --output w.bm25 --title-weight 1001", "1 to 1000"),
        ("index --data w.txt --output w.bm25 --top 3", "unknown flag"),
        ("search --query q", "--docs"),
        ("search --docs w.bm25", "one of"),
        ("search --docs w.bm25 --query q --file f", "one of"),
        ("search --docs w.bm25 --query q --top 0", "at least 1"),
        ("search --docs w.bm25 --query q --title-boost x", "needs a number"),
        ("chat --model m --title-boost 1", "needs --docs"),
        ("eval --model m --file q --docs w --title-boost -2", "≥ 0"),
        ("search --docs w.bm25 --query q --title-boost -1", "≥ 0"),
        ("search --docs w.bm25 --query q --title-boost inf", "≥ 0"),
        ("chat --model m --docs-top 2", "needs --docs"),
        ("eval --model m --file q --docs-min 0.5", "needs --docs"),
        ("eval --model m --file q --docs w --docs-min 1.5", "from 0 to 1"),
        ("chat --model m --docs w --docs-min nan", "from 0 to 1"),
        ("search --docs w.bm25 --query q --docs-min x", "needs a number"),
        ("chat --model m --docs w --docs-top 0", "at least 1"),
        ("eval --model m --file q --docs-top 2", "needs --docs"),
    ] {
        assert!(config_error(cmd).contains(needle), "{cmd}");
    }
    assert!(USAGE.contains("rustllm index") && USAGE.contains("--docs FILE.bm25"));
}

#[test]
fn parses_tools() {
    use rust_llm::cli::{ChatArgs, EvalArgs};
    use rust_llm::tools::Tool;
    let Command::Chat(a) = parse(&args("chat --model m --tools calc")).unwrap() else { panic!() };
    assert_eq!(a, ChatArgs { tools: vec![Tool::Calculator], ..ChatArgs::new("m") });
    let Command::Eval(a) = parse(&args("eval --model m --file q --tools calculator,calc")).unwrap() else { panic!() };
    assert_eq!(a, EvalArgs { tools: vec![Tool::Calculator], ..EvalArgs::new("m", "q") });
    assert!(ChatArgs::new("m").tools.is_empty() && EvalArgs::new("m", "q").tools.is_empty());
    for (cmd, needle) in [
        ("chat --model m --tools search", "unknown tool"),
        ("eval --model m --file q --tools ,", "at least one tool"),
        ("chat --model m --tools", "needs a value"),
        ("generate --model m --prompt p --tools calc", "unknown flag"),
    ] {
        assert!(config_error(cmd).contains(needle), "{cmd}: {}", config_error(cmd));
    }
    assert!(USAGE.contains("--tools calc"));
}

#[test]
fn index_and_search_end_to_end() {
    let dir = TempDir::new("cli-rag");
    let data = dir.join("wiki.jsonl");
    std::fs::write(
        &data,
        "{\"title\": \"Франция\", \"text\": \"Франция — Еуропадағы мемлекет. Францияның астанасы — Париж.\"}\n\n{\"title\": \"Жапония\", \"text\": \"Жапонияның астанасы — Токио.\"}\n",
    )
    .unwrap();
    let docs = dir.join("wiki.bm25");
    let log = generate(&format!("index --data {} --output {}", data.display(), docs.display())).unwrap();
    assert!(log.contains("2 documents → 2 passages"), "{log}");
    let found = generate(&format!("search --docs {} --query Францияның_астанасы", docs.display())).unwrap();
    assert!(found.starts_with("[1] ") && found.contains("Франция: Франция — Еуропадағы мемлекет. Францияның астанасы — Париж.\n"), "{found}");
    let questions = dir.join("q.jsonl");
    std::fs::write(
        &questions,
        "{\"category\": \"г\", \"question\": \"Жапонияның астанасы қай қала?\", \"answers\": [\"Токио\"]}\n{\"category\": \"г\", \"question\": \"Ресейдің астанасы?\", \"answers\": [\"Мәскеу\"]}\n",
    )
    .unwrap();
    let report = generate(&format!("search --docs {} --file {} --top 1", docs.display(), questions.display())).unwrap();
    assert!(report.contains("+ Жапонияның астанасы қай қала? | Жапония 0."), "{report}");
    assert!(report.contains("- Ресейдің астанасы? | "), "{report}");
    assert!(report.contains("г: 1/2\nanswer in the top 1 passages: 1 of 2 questions (2 passages, prefix 5, title weight 1, title boost 2, lowest match 0;"), "{report}");
    // «астанасы» alone is a small share of the second question: nothing is left for it
    let strict = generate(&format!("search --docs {} --file {} --top 1 --docs-min 0.15", docs.display(), questions.display())).unwrap();
    assert!(strict.contains("| Жапония 0.") && strict.contains("- Ресейдің астанасы? | \n") && strict.contains("lowest match 0.15;"), "{strict}");
    // .txt documents: title on the first line
    let txt = dir.join("w.txt");
    std::fs::write(&txt, "Алма\nАлма — жеміс.\n\nТокио\nЖапонияның астанасы.\n").unwrap();
    let log = generate(&format!("index --data {} --output {} --prefix 0", txt.display(), docs.display())).unwrap();
    assert!(log.contains("2 documents → 2 passages") && log.contains("(prefix 0, title weight 1)"), "{log}");
    let found = generate(&format!("search --docs {} --query жеміс", docs.display())).unwrap();
    assert!(found.contains("Алма: Алма — жеміс.") && !found.contains("Токио"), "{found}");
    // a line without the text field
    std::fs::write(&data, "{\"title\": \"x\"}\n").unwrap();
    let r = generate(&format!("index --data {} --output {}", data.display(), docs.display()));
    assert!(matches!(&r, Err(Error::Format(m)) if m.contains("line 1") && m.contains("\"text\"")), "{r:?}");
}

#[test]
fn generate_chat_and_eval_take_a_kv_cache_precision() {
    for (cmd, rest) in [("generate", "--prompt p"), ("chat", ""), ("eval", "--file q.jsonl")] {
        let kv_of = |extra: &str| match parse(&args(&format!("{cmd} --model m {rest} {extra}"))).unwrap() {
            Command::Generate(a) => a.kv,
            Command::Chat(a) => a.kv,
            Command::Eval(a) => a.kv,
            other => panic!("{other:?}"),
        };
        assert_eq!(kv_of(""), KvPrecision::F32, "{cmd}");
        assert_eq!(kv_of("--kv-cache f32"), KvPrecision::F32, "{cmd}");
        assert_eq!(kv_of("--kv-cache bf16"), KvPrecision::Bf16, "{cmd}");
        assert!(config_error(&format!("{cmd} --model m {rest} --kv-cache f16")).contains("f32 or bf16"), "{cmd}");
    }
    assert!(USAGE.matches("--kv-cache f32|bf16").count() >= 5);
    // the CPU model takes it; the CPU graph engine keeps an f32 cache and says so
    let dir = TempDir::new("cli-kv16");
    let m = tiny_model(&dir, &common::Spec::new().json());
    let plain = format!("generate --model {} --prompt hello --tokens 8", m.display());
    let text = generate(&format!("{plain} --kv-cache bf16")).unwrap();
    assert!(text.ends_with('\n'));
    assert_eq!(text, generate(&format!("{plain} --kv-cache bf16")).unwrap(), "deterministic");
    let (rest, engine) = rust_llm::cli::split_engine(&args(&format!("{plain} --kv-cache bf16 --engine graph"))).unwrap();
    let r = rust_llm::cli::run_on(parse(&rest).unwrap(), &mut Vec::new(), engine);
    assert!(matches!(&r, Err(Error::Config(m)) if m.contains("f32 KV cache")), "{r:?}");
}
