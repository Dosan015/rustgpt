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

/// Qwen3.5-Kazakh adds ordinary words as `normalized` added tokens: Hugging Face cuts them out
/// of the NFC-normalised text anywhere, even inside a word, leftmost then longest, also when
/// control tokens are encoded as text.
#[test]
fn normalized_added_tokens() {
    let mut spec = Spec::new();
    spec.added = r#"[{"id":261,"content":"<|im_start|>","special":true,"normalized":false},{"id":262,"content":"<think>","special":false,"normalized":false},
        {"id":263,"content":" бойынша","special":false,"normalized":true},{"id":264,"content":"даса","special":false,"normalized":true},
        {"id":265,"content":"дас","special":false,"normalized":true},{"id":266,"content":"й","special":false,"normalized":true},
        {"id":267,"content":"<ctl>","special":true,"normalized":true}]"#
        .into();
    let t = spec.load().unwrap();
    let bytes = |s: &str| s.bytes().map(u32::from).collect::<Vec<_>>();
    for mode in [AddedTokens::AsText, AddedTokens::Recognise] {
        // inside a word, the longest at the leftmost position
        assert_eq!(t.encode("Адасам", mode), [&bytes("А")[..], &[264], &bytes("м")].concat(), "{mode:?}");
        assert_eq!(t.encode("дасдаса", mode), [265, 264]);
        assert_eq!(t.encode("заң бойынша", mode), [&bytes("заң")[..], &[263]].concat());
        // matched after NFC: и + combining breve is й
        assert_eq!(t.encode("и\u{306}", mode), [266]);
        // the text between added tokens is pre-tokenized on its own
        assert_eq!(t.encode("hello бойынша hello", mode), [&[258, byte('o'), 263, byte(' ')][..], &[258, byte('o')]].concat());
    }
    // control tokens: raw ones and special ones only when recognised
    assert_eq!(t.encode("<think>дас", AddedTokens::Recognise), [262, 265]);
    assert_eq!(t.encode("<think>дас", AddedTokens::AsText), [&bytes("<think>")[..], &[265]].concat());
    assert_eq!(t.encode("<ctl>", AddedTokens::Recognise), [267]);
    assert!(!t.encode("<ctl>", AddedTokens::AsText).contains(&267));
    assert_eq!(t.encode_document("Адас"), [&bytes("А")[..], &[265]].concat());
    // round trip
    assert_eq!(t.decode(&t.encode("Адасам бойынша", AddedTokens::AsText), false).unwrap(), "Адасам бойынша");
    // an added token Hugging Face would normalise to something else
    spec.added = r#"[{"id":261,"content":"и\u0306","special":false,"normalized":true}]"#.into();
    assert!(matches!(spec.load(), Err(Error::Config(m)) if m.contains("NFC")));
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

/// Hugging Face's `lstrip` / `rstrip`: a matched added token takes the white space in front of
/// it / after it along (Phi-3's `<|user|>\n`).
#[test]
fn added_tokens_take_white_space_along() {
    let mut spec = Spec::new();
    spec.added = r#"[{"id":261,"content":"<x>","special":true,"rstrip":true},{"id":262,"content":"<y>","special":true,"lstrip":true}]"#.into();
    let t = spec.load().unwrap();
    let (a, b) = (byte('a'), byte('b'));
    assert_eq!(t.encode("a<x> \n\t b", AddedTokens::Recognise), [a, 261, b]);
    assert_eq!(t.encode("a \n <y> b", AddedTokens::Recognise), [a, 262, byte(' '), b]);
    assert_eq!(t.encode("<x>   ", AddedTokens::Recognise), [261], "only white space after it");
    assert_eq!(t.encode("  <y>", AddedTokens::Recognise), [262], "only white space before it");
    // without the flags the white space stays text
    let mut plain = Spec::new();
    plain.added = r#"[{"id":261,"content":"<x>","special":true},{"id":262,"content":"<y>","special":true}]"#.into();
    assert_ne!(plain.load().unwrap().encode("a<x> \n\t b", AddedTokens::Recognise), [a, 261, b]);
    // as text, special tokens are not matched, so nothing is taken along
    assert!(t.encode("a<x>  b", AddedTokens::AsText).len() > 3);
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
        (|s| s.pre = s.pre.replace("\\\\p{N}|", "\\\\p{N}{1,2}|"), "pre_tokenizer"),
        (|s| s.pre = s.pre.replace("\"Isolated\"", "\"Removed\""), "pre_tokenizer"),
        (|s| s.pre = s.pre.replace("\"add_prefix_space\":false", "\"add_prefix_space\":true"), "pre_tokenizer"),
        (|s| s.decoder = "null".into(), "decoder"),
        (|s| s.post = r#"{"type":"TemplateProcessing"}"#.into(), "post_processor"),
        (|s| s.model_extra = r#""dropout":0.1"#.into(), "dropout"),
        (|s| s.model_extra = r#""unk_token":"<unk>""#.into(), "unk_token"),
        (|s| s.model_extra = r#""continuing_subword_prefix":"@@""#.into(), "continuing_subword_prefix"),
        (|s| s.model_extra = r#""byte_fallback":true"#.into(), "byte_fallback"),
        (|s| s.added = r#"[{"id":261,"content":"<x>","single_word":true},{"id":262,"content":"<y>"}]"#.into(), "single_word"),
        (|s| s.added = r#"[{"id":261,"content":"<x>","rstrip":true,"normalized":true},{"id":262,"content":"<y>"}]"#.into(), "rstrip"),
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

/// Llama 3's post-processor: `Sequence[ByteLevel, TemplateProcessing]` putting `token` first.
fn template_post(token: &str, id: u32) -> String {
    format!(
        r#"{{"type":"Sequence","processors":[{{"type":"ByteLevel","add_prefix_space":true,"trim_offsets":false,"use_regex":true}},{{"type":"TemplateProcessing","single":[{{"SpecialToken":{{"id":{t},"type_id":0}}}},{{"Sequence":{{"id":"A","type_id":0}}}}],"pair":[],"special_tokens":{{{t}:{{"id":{t},"ids":[{id}],"tokens":[{t}]}}}}}}]}}"#,
        t = common::q(token)
    )
}

#[test]
fn llama3_pattern_and_bos() {
    let mut spec = Spec::new();
    spec.vocab.push(("12".into(), 263));
    spec.merges = r#"[["h","e"],"l l",["he","ll"],["Ġ","w"],["a","a"],["1","2"]]"#.into();
    // Qwen: one digit per piece, so "12" is never merged
    let qwen = spec.load().unwrap();
    assert_eq!(qwen.encode("123", AddedTokens::AsText), [byte('1'), byte('2'), byte('3')]);
    assert_eq!(qwen.bos_token(), None);
    assert_eq!(qwen.encode_document("he"), [256]);
    // Llama 3: up to three digits per piece
    spec.pre = spec.pre.replace(r"\\p{N}|", r"\\p{N}{1,3}|");
    spec.post = template_post("<|im_start|>", 261);
    let llama = spec.load().unwrap();
    assert_eq!(llama.encode("123", AddedTokens::AsText), [263, byte('3')]);
    assert_eq!(llama.encode("1234 12", AddedTokens::AsText), [263, byte('3'), byte('4'), byte(' '), 263]);
    assert_eq!(llama.bos_token(), Some(261));
    assert_eq!(llama.encode_document("he<|im_start|>"), [261, 256, byte('<'), byte('|'), byte('i'), byte('m'), byte('_'), byte('s'), byte('t'), byte('a'), byte('r'), byte('t'), byte('|'), byte('>')]);
    assert_eq!(llama.encode("he", AddedTokens::Recognise), [256], "encode never adds the BOS token");
    // a template with only the text adds nothing
    spec.post = r#"{"type":"TemplateProcessing","single":[{"Sequence":{"id":"A","type_id":0}}]}"#.into();
    assert_eq!(spec.load().unwrap().bos_token(), None);
}

#[test]
fn unsupported_post_processors() {
    let post = template_post("<|im_start|>", 261);
    let config_errors = [
        post.replace(r#"{"Sequence":{"id":"A","type_id":0}}"#, r#"{"Sequence":{"id":"A","type_id":0}},{"SpecialToken":{"id":"<|im_start|>","type_id":0}}"#),
        post.replace(r#""ids":[261]"#, r#""ids":[261,262]"#),
        post.replace(r#""ids":[261]"#, r#""ids":["x"]"#),
        post.replace(r#""special_tokens":{"<|im_start|>""#, r#""special_tokens":{"<|other|>""#),
        post.replace("ByteLevel", "RobertaProcessing"),
        format!(r#"{{"type":"Sequence","processors":[{post},{post}]}}"#),
        r#"{"type":"Sequence"}"#.into(),
        r#"{"type":"TemplateProcessing","single":[{"Sequence":{"id":"B","type_id":0}}]}"#.into(),
    ];
    for post in config_errors {
        let mut spec = Spec::new();
        spec.post = post.clone();
        assert!(matches!(spec.load(), Err(Error::Config(m)) if m.contains("post_processor")), "{post}");
    }
    // the token must be the added token of that id
    for post in [template_post("<|im_start|>", 262), template_post("<nope>", 261)] {
        let mut spec = Spec::new();
        spec.post = post;
        expect_err(&spec, false, "is not added token");
    }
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
