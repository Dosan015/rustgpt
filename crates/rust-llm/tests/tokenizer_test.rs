mod common;

use common::Spec;
use rust_llm::tokenizer::byte_level::{byte_to_char, char_to_byte, ALPHABET_END};
use rust_llm::tokenizer::{AddedTokens, Tokenizer};
use rust_llm::Error;

/// A change to the default spec, for error cases.
type Edit = fn(&mut Spec);

fn byte(c: char) -> u32 {
    c as u32 // printable ASCII bytes have ids equal to their value here
}

#[test]
fn byte_level_alphabet() {
    let table = byte_to_char();
    assert_eq!(table[b'!' as usize], '!');
    assert_eq!(table[b' ' as usize], 'Ġ', "space is U+0120");
    assert_eq!(table[b'\n' as usize], 'Ċ', "newline is U+010A");
    assert_eq!(table[0], '\u{100}');
    assert_eq!(table[0x7F], '\u{121}');
    assert_eq!(table[0xAD], '\u{143}', "the last of the 68 remapped bytes");
    assert_eq!(table[0xE9], 'é');
    let inverse = char_to_byte();
    assert_eq!(inverse.len(), ALPHABET_END as usize);
    for (b, c) in table.iter().enumerate() {
        assert_eq!(inverse[*c as usize], Some(b as u8));
    }
    assert_eq!(inverse.iter().flatten().count(), 256);
}

#[test]
fn encodes_with_merges_in_rank_order() {
    let t = Spec::new().load().unwrap();
    assert_eq!((t.len(), t.is_empty()), (263, false));
    assert_eq!(t.encode("hello", AddedTokens::Recognise), [258, byte('o')], "he + ll → hell");
    assert_eq!(t.encode("hello world", AddedTokens::AsText), [258, byte('o'), 259, byte('o'), byte('r'), byte('l'), byte('d')]);
    assert_eq!(t.encode("aaa", AddedTokens::AsText), [260, byte('a')], "leftmost pair first");
    assert_eq!(t.encode("aaaa", AddedTokens::AsText), [260, 260]);
    assert!(t.encode("", AddedTokens::Recognise).is_empty());
    let long = "=".repeat(5000);
    assert_eq!(t.encode(&long, AddedTokens::AsText).len(), 5000, "a long piece without merges");
    // multi-byte characters become several byte symbols
    assert_eq!(t.encode("é", AddedTokens::AsText), [0xC3, 0xA9]);
}

#[test]
fn added_tokens() {
    let t = Spec::new().load().unwrap();
    let text = "<|im_start|>hello<think>";
    assert_eq!(t.encode(text, AddedTokens::Recognise), [261, 258, byte('o'), 262]);
    let as_text = t.encode(text, AddedTokens::AsText);
    assert!(!as_text.contains(&261) && !as_text.contains(&262));
    assert_eq!(t.decode(&as_text, false).unwrap(), text);
    assert_eq!(t.added_token_id("<think>"), Some(262));
    assert_eq!(t.added_token_id("<nope>"), None);
    assert_eq!(t.added_tokens()[0].content, "<|im_start|>", "longest first");
    assert!(t.is_special(261) && !t.is_special(262) && !t.is_special(5) && !t.is_special(9999));
    assert_eq!(t.encode("x<|im_start|><|im_start|>", AddedTokens::Recognise), [byte('x'), 261, 261]);
}

#[test]
fn decode() {
    let t = Spec::new().load().unwrap();
    let ids = t.encode("<|im_start|>hello world", AddedTokens::Recognise);
    assert_eq!(t.decode(&ids, false).unwrap(), "<|im_start|>hello world");
    assert_eq!(t.decode(&ids, true).unwrap(), "hello world", "special tokens skipped");
    assert_eq!(t.decode(&[262], true).unwrap(), "<think>", "non-special added tokens stay");
    assert_eq!(t.token_bytes(258), Some(&b"hell"[..]));
    assert_eq!(t.token_bytes(259), Some(&b" w"[..]));
    assert_eq!(t.token_bytes(263), None);
    assert_eq!(t.decode(&[0xC3], false).unwrap(), "\u{FFFD}", "half a character");
    assert!(matches!(t.decode(&[263], false), Err(Error::Config(_))));
}

#[test]
fn nfc_and_ignore_merges() {
    let t = Spec::new().load().unwrap();
    assert_eq!(t.encode("e\u{301}", AddedTokens::AsText), t.encode("é", AddedTokens::AsText), "NFC");
    let mut spec = Spec::new();
    spec.normalizer = "null".into();
    let raw = spec.load().unwrap();
    assert_eq!(raw.encode("e\u{301}", AddedTokens::AsText), [byte('e'), 0xCC, 0x81]);
    // "xyz" is in the vocabulary but no merge produces it
    let mut spec = Spec::new();
    spec.vocab.push(("xyz".into(), 263));
    spec.added = r#"[{"id":261,"content":"<|im_start|>","special":true},{"id":262,"content":"<think>","special":false}]"#.into();
    assert_eq!(spec.load().unwrap().encode("xyz", AddedTokens::AsText).len(), 3);
    spec.model_extra = r#""ignore_merges":true"#.into();
    assert_eq!(spec.load().unwrap().encode("xyz", AddedTokens::AsText), [263]);
    assert_eq!(spec.load().unwrap().encode("hello", AddedTokens::AsText), [258, byte('o')], "falls back to merges");
}

fn expect_err(spec: &Spec, config: bool, needle: &str) {
    match spec.load() {
        Err(Error::Config(m)) if config => assert!(m.contains(needle), "{m:?} should mention {needle:?}"),
        Err(Error::Format(m)) if !config => assert!(m.contains(needle), "{m:?} should mention {needle:?}"),
        other => panic!("expected a {} error mentioning {needle:?}, got {other:?}", if config { "config" } else { "format" }),
    }
}

#[test]
fn unsupported_configurations() {
    let cases: Vec<(Edit, &str)> = vec![
        (|s| s.normalizer = r#"{"type":"NFKC"}"#.into(), "normalizer"),
        (|s| s.pre = r#"{"type":"ByteLevel","add_prefix_space":false}"#.into(), "pre_tokenizer"),
        (|s| s.pre = s.pre.replace("\\\\s+(?!\\\\S)|", ""), "pre_tokenizer"),
        (|s| s.pre = s.pre.replace("\"Isolated\"", "\"Removed\""), "pre_tokenizer"),
        (|s| s.pre = s.pre.replace("\"add_prefix_space\":false", "\"add_prefix_space\":true"), "pre_tokenizer"),
        (|s| s.decoder = "null".into(), "decoder"),
        (|s| s.post = r#"{"type":"TemplateProcessing"}"#.into(), "post_processor"),
        (|s| s.model_extra = r#""dropout":0.1"#.into(), "dropout"),
        (|s| s.model_extra = r#""unk_token":"<unk>""#.into(), "unk_token"),
        (|s| s.model_extra = r#""continuing_subword_prefix":"@@""#.into(), "continuing_subword_prefix"),
        (|s| s.model_extra = r#""byte_fallback":true"#.into(), "byte_fallback"),
        (|s| s.added = r#"[{"id":261,"content":"<x>","lstrip":true},{"id":262,"content":"<y>"}]"#.into(), "lstrip"),
    ];
    for (edit, needle) in cases {
        let mut spec = Spec::new();
        edit(&mut spec);
        expect_err(&spec, true, needle);
    }
    let mut spec = Spec::new();
    spec.normalizer = "null".into();
    spec.post = "null".into();
    assert!(spec.load().is_ok(), "no normalizer and no post-processor are fine");
    assert!(matches!(Tokenizer::from_json(r#"{"model":{"type":"WordPiece"},"decoder":{"type":"ByteLevel"},"pre_tokenizer":null}"#), Err(Error::Config(_))));
}

#[test]
fn malformed_files() {
    assert!(matches!(Tokenizer::from_json("{"), Err(Error::Format(m)) if m.contains("JSON")));
    let cases: Vec<(Edit, &str)> = vec![
        (|s| s.vocab.push(("zz".into(), 0)), "used twice"),
        (|s| s.vocab.push(("he".into(), 300)), "appears twice"),
        (|s| s.vocab.push(("ŉ".into(), 263)), "byte-level alphabet"),
        (|s| s.vocab.push(("zz".into(), 400)), "not exactly"),
        (|s| s.vocab[32].0 = "ĠĠ".into(), "no token for byte"),
        (|s| s.added = r#"[{"id":261}]"#.into(), "needs an id and a content"),
        (|s| s.added = r#"[{"id":261,"content":""}]"#.into(), "empty"),
        (|s| s.added = r#"[{"id":256,"content":"<x>"},{"id":261,"content":"a"},{"id":262,"content":"b"}]"#.into(), "both"),
        (|s| s.added = r#"[{"id":261,"content":"<x>"},{"id":262,"content":"<x>"}]"#.into(), "appears twice"),
        (|s| s.merges = r#"{"a":1}"#.into(), "merges is not an array"),
        (|s| s.merges = r#"["he"]"#.into(), "is not \"a b\""),
        (|s| s.merges = r#"[["h"]]"#.into(), "pair of strings"),
        (|s| s.merges = "[1]".into(), "string or a pair"),
        (|s| s.merges = r#"[["h","q€"]]"#.into(), "not in the vocabulary"),
        (|s| s.merges = r#"[["h","h"]]"#.into(), "\"hh\" is not in the vocabulary"),
        (|s| s.merges = r#"[["h","e"],["h","e"],"l l",["he","ll"],["Ġ","w"],["a","a"]]"#.into(), "appears twice"),
    ];
    for (i, (edit, needle)) in cases.into_iter().enumerate() {
        let mut spec = Spec::new();
        edit(&mut spec);
        match spec.load() {
            Err(Error::Format(m)) => assert!(m.contains(needle), "case {i}: {m:?} should mention {needle:?}"),
            other => panic!("case {i}: expected a format error mentioning {needle:?}, got {other:?}"),
        }
    }
    let no_vocab = Spec::new().json().replace(r#""vocab":{"#, r#""vocab":[{"#).replace(r#"},"merges""#, r#"}],"merges""#);
    assert!(matches!(Tokenizer::from_json(&no_vocab), Err(Error::Format(m)) if m.contains("vocab is not an object")));
    let bad_id = Spec::new().json().replace(r#""he":256"#, r#""he":-1"#);
    assert!(matches!(Tokenizer::from_json(&bad_id), Err(Error::Format(m)) if m.contains("not a valid id")));
    let no_model = r#"{"decoder":{"type":"ByteLevel"},"pre_tokenizer":PRE}"#.replace("PRE", &Spec::new().pre);
    assert!(matches!(Tokenizer::from_json(&no_model), Err(Error::Format(m)) if m.contains("missing \"model\"")));
}

#[test]
fn from_file() {
    let dir = std::env::temp_dir().join(format!("rust-llm-tok-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("tokenizer.json");
    std::fs::write(&path, Spec::new().json()).unwrap();
    assert_eq!(Tokenizer::from_file(&path).unwrap().len(), 263);
    assert!(matches!(Tokenizer::from_file(dir.join("missing.json")), Err(Error::Io(_))));
    std::fs::remove_dir_all(&dir).unwrap();
}
