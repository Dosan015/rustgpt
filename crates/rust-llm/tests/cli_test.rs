mod common;

use std::path::PathBuf;

use common::{f32s, u16s, write_safetensors, TempDir, T};
use rust_llm::cli::{parse, run, Command, USAGE};
use rust_llm::convert::Target;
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
        }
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
            threads: 1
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
}
