use std::path::PathBuf;

use rust_gpt::checkpoint::{load, load_weights_from_bytes, save, weights_to_bytes};
use rust_gpt::dataset::json;
use rust_gpt::model::{Architecture, Gpt, GptConfig, NormPosition};
use rust_gpt::tokenizer::{AnyTokenizer, BpeTokenizer, ByteBpeTokenizer, CharTokenizer, Pretokenizer, Tokenizer};
use rust_gpt::Error;

fn temp_dir(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("rustgpt-ckpt-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    d
}

#[test]
fn json_writer_roundtrips() {
    let text = r#"{"a":[1,-2.5,true,false,null],"s":"q\"\\\n\t\r\u0001 ә 👋","o":{},"big":9007199254740992}"#;
    let v = json::parse(text).unwrap();
    assert_eq!(v.to_string(), text);
    assert_eq!(json::parse(&v.to_string()).unwrap(), v);
    assert_eq!(json::Json::Number(f64::NAN).to_string(), "null");
    assert_eq!(json::Json::Number(0.1).to_string(), "0.1");
    assert_eq!(json::Json::Number(1e300).to_string().parse::<f64>().unwrap(), 1e300);
}

#[test]
fn config_json_roundtrip_and_errors() {
    let c = GptConfig { dropout: 0.25, norm: NormPosition::Post, seed: 7, ..GptConfig::tiny(30, 16) };
    let s = c.to_json().unwrap();
    assert_eq!(GptConfig::from_json(&s).unwrap(), c);
    assert!(matches!(GptConfig { seed: u64::MAX, ..c.clone() }.to_json(), Err(Error::Config(_))));
    for bad in [
        "not json",
        r#"{"vocab_size":1}"#,
        &s.replace("\"post\"", "\"middle\""),
        &s.replace("0.25", "\"x\""),
        &s.replace("\"n_layer\":2", "\"n_layer\":2.5"),
    ] {
        assert!(matches!(GptConfig::from_json(bad), Err(Error::Format(_))), "{bad}");
    }
    assert!(matches!(GptConfig::from_json(&s.replace("\"n_head\":2", "\"n_head\":3")), Err(Error::Config(_))));
}

#[test]
fn config_json_architecture() {
    let llama = GptConfig { arch: Architecture::Llama, ..GptConfig::tiny(30, 16) };
    let s = llama.to_json().unwrap();
    assert!(s.contains("\"arch\":\"llama\""), "{s}");
    assert_eq!(GptConfig::from_json(&s).unwrap(), llama);
    // files from before v0.7.0 have no "arch": GPT-2
    let old = GptConfig::tiny(30, 16).to_json().unwrap().replace(",\"arch\":\"gpt2\"", "");
    assert!(!old.contains("arch"));
    assert_eq!(GptConfig::from_json(&old).unwrap(), GptConfig::tiny(30, 16));
    for bad in [s.replace("\"llama\"", "\"mamba\""), s.replace("\"llama\"", "7")] {
        assert!(matches!(GptConfig::from_json(&bad), Err(Error::Format(_))), "{bad}");
    }
    let post = s.replace("\"pre\"", "\"post\"");
    assert!(matches!(GptConfig::from_json(&post), Err(Error::Config(_))), "llama is pre-norm only");
}

#[test]
fn llama_checkpoint_roundtrip() {
    let tok = AnyTokenizer::Char(CharTokenizer::from_text("hello llama"));
    let config = GptConfig { arch: Architecture::Llama, seed: 3, ..GptConfig::tiny(tok.vocab_size(), 8) };
    let gpt = Gpt::<f32>::new(config).unwrap();
    let dir = temp_dir("llama");
    save(&dir, &gpt, &tok).unwrap();
    let (loaded, _) = load::<f32>(&dir).unwrap();
    assert_eq!(loaded.config().arch, Architecture::Llama);
    let ids = tok.encode("hello").unwrap();
    assert_eq!(*loaded.forward(&ids, 1).unwrap().value(), *gpt.forward(&ids, 1).unwrap().value());
    // GPT-2 weights do not fit a Llama model of the same size
    let gpt2 = Gpt::<f32>::new(GptConfig { arch: Architecture::Gpt2, ..gpt.config().clone() }).unwrap();
    assert!(matches!(load_weights_from_bytes(&gpt, &weights_to_bytes(&gpt2)), Err(Error::Format(_))));
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn tokenizer_json_roundtrip_and_errors() {
    let text = "the cat sat on the mat, the cat 1945";
    let words = Pretokenizer::Words;
    for tok in [
        AnyTokenizer::Char(CharTokenizer::from_text(text)),
        AnyTokenizer::Bpe(BpeTokenizer::train(text, 30).unwrap()),
        AnyTokenizer::Bpe(BpeTokenizer::train_with(text, 30, words).unwrap()),
        AnyTokenizer::ByteBpe(ByteBpeTokenizer::train_with(text, 270, words).unwrap()),
    ] {
        let back = AnyTokenizer::from_json(&tok.to_json()).unwrap();
        assert_eq!(back, tok);
        assert_eq!(back.encode(text).unwrap(), tok.encode(text).unwrap());
        assert_eq!(back.decode(&tok.encode(text).unwrap()).unwrap(), text);
        assert_eq!(back.vocab_size(), tok.vocab_size());
    }
    for bad in [
        "[]",
        r#"{"type":"char"}"#,
        r#"{"type":"char","tokens":[1]}"#,
        r#"{"type":"char","tokens":["a","a"]}"#,
        r#"{"type":"char","tokens":["ab"]}"#,
        r#"{"type":"bpe","tokens":["a","b"]}"#,
        r#"{"type":"bpe","tokens":["a","b","ab"],"merges":[[0,1]]}"#,
        r#"{"type":"bpe","tokens":["a","b","ba"],"merges":[[0,1,2]]}"#,
        r#"{"type":"bpe","tokens":["a","b"],"merges":[[0,1,5]]}"#,
        r#"{"type":"word","tokens":[]}"#,
        r#"{"type":"byte_bpe","merges":[],"pretokenizer":"x"}"#,
        r#"{"type":"byte_bpe","merges":[],"pretokenizer":1}"#,
    ] {
        assert!(matches!(AnyTokenizer::from_json(bad), Err(Error::Format(_))), "{bad}");
    }
    // the original pre-tokenizer is not written, so older files are unchanged and still load
    let space = AnyTokenizer::ByteBpe(ByteBpeTokenizer::train(text, 270).unwrap());
    assert!(!space.to_json().contains("pretokenizer"));
    let AnyTokenizer::ByteBpe(w) = AnyTokenizer::from_json(r#"{"type":"byte_bpe","merges":[],"pretokenizer":"words"}"#).unwrap() else { panic!() };
    assert_eq!(w.pretokenizer(), words);
    assert_eq!(w.encode("ab 12").unwrap(), [97, 98, 32, 49, 50]);
}

#[test]
fn save_and_load_reproduce_the_model() {
    let text = "hello checkpoint world";
    let tok = AnyTokenizer::Char(CharTokenizer::from_text(text));
    let config = GptConfig { seed: 5, ..GptConfig::tiny(tok.vocab_size(), 8) };
    let gpt = Gpt::<f32>::new(config).unwrap();
    // move the weights away from their seeded initialisation
    let other = Gpt::<f32>::new(GptConfig { seed: 6, ..gpt.config().clone() }).unwrap();
    load_weights_from_bytes(&gpt, &weights_to_bytes(&other)).unwrap();

    let dir = temp_dir("roundtrip");
    save(&dir, &gpt, &tok).unwrap();
    for f in ["config.json", "vocab.json", "weights.bin"] {
        assert!(dir.join(f).exists(), "{f}");
    }
    let (loaded, loaded_tok) = load::<f32>(&dir).unwrap();
    assert_eq!(loaded_tok, tok);
    let ids = tok.encode("hello").unwrap();
    assert_eq!(*loaded.forward(&ids, 1).unwrap().value(), *gpt.forward(&ids, 1).unwrap().value());

    // f32 file into an f64 model
    let (wide, _) = load::<f64>(&dir).unwrap();
    let a = wide.forward(&ids, 1).unwrap().value().clone();
    let b = gpt.forward(&ids, 1).unwrap().value().clone();
    assert!(a.iter().zip(b.iter()).all(|(x, y)| (x - *y as f64).abs() < 1e-4));

    // f64 weights round-trip exactly
    let dir64 = temp_dir("f64");
    save(&dir64, &wide, &tok).unwrap();
    let (again, _) = load::<f64>(&dir64).unwrap();
    assert_eq!(*again.forward(&ids, 1).unwrap().value(), a);
    std::fs::remove_dir_all(&dir).unwrap();
    std::fs::remove_dir_all(&dir64).unwrap();
}

#[test]
fn corrupt_weights_are_rejected_without_changes() {
    let gpt = Gpt::<f32>::new(GptConfig::tiny(5, 4)).unwrap();
    let good = weights_to_bytes(&gpt);
    let before = gpt.forward(&[1, 2], 1).unwrap().value().clone();
    let mut cases: Vec<Vec<u8>> = vec![
        b"NOPE".to_vec(),
        good[..good.len() - 1].to_vec(),
        [good.as_slice(), &[0]].concat(),
        Vec::new(),
    ];
    let mut version = good.clone();
    version[4] = 9;
    cases.push(version);
    let mut dtype = good.clone();
    dtype[8] = 7;
    cases.push(dtype);
    let mut count = good.clone();
    count[9] = 0;
    cases.push(count);
    let mut shape = good.clone();
    shape[17] ^= 1; // first dim of the first tensor
    cases.push(shape);
    for bad in cases {
        assert!(matches!(load_weights_from_bytes(&gpt, &bad), Err(Error::Format(_))));
    }
    assert_eq!(*gpt.forward(&[1, 2], 1).unwrap().value(), before, "model untouched");
    // a different architecture
    let bigger = Gpt::<f32>::new(GptConfig { n_layer: 3, ..GptConfig::tiny(5, 4) }).unwrap();
    assert!(matches!(load_weights_from_bytes(&bigger, &good), Err(Error::Format(_))));
}

#[test]
fn checkpoint_consistency_errors() {
    let tok = AnyTokenizer::Char(CharTokenizer::from_text("abc"));
    let gpt = Gpt::<f32>::new(GptConfig::tiny(4, 4)).unwrap();
    let dir = temp_dir("mismatch");
    assert!(matches!(save(&dir, &gpt, &tok), Err(Error::Config(_))));
    assert!(matches!(load::<f32>(&dir), Err(Error::Io(_))));
    let ok = Gpt::<f32>::new(GptConfig::tiny(3, 4)).unwrap();
    save(&dir, &ok, &tok).unwrap();
    let four = AnyTokenizer::Char(CharTokenizer::from_text("abcd"));
    std::fs::write(dir.join("vocab.json"), four.to_json()).unwrap();
    assert!(matches!(load::<f32>(&dir), Err(Error::Format(_))));
    std::fs::remove_dir_all(&dir).unwrap();
}
