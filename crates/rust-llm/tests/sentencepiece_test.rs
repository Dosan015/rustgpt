//! SentencePiece BPE in Hugging Face's form (Llama 2, llama2.c): a small hand-built
//! `tokenizer.json`. The real Llama 2 vocabulary is checked in `llama2_tokenizer_test.rs`.

use rust_llm::tokenizer::{AddedTokens, Tokenizer};
use rust_llm::Error;

const NORMALIZER: &str = r#"{"type":"Sequence","normalizers":[{"type":"Prepend","prepend":"▁"},{"type":"Replace","pattern":{"String":" "},"content":"▁"}]}"#;
const DECODER: &str = r#"{"type":"Sequence","decoders":[{"type":"Replace","pattern":{"String":"▁"},"content":" "},{"type":"ByteFallback"},{"type":"Fuse"},{"type":"Strip","content":" ","start":1,"stop":0}]}"#;
const POST: &str = r#"{"type":"TemplateProcessing","single":[{"SpecialToken":{"id":"<s>","type_id":0}},{"Sequence":{"id":"A","type_id":0}}],"pair":[],"special_tokens":{"<s>":{"id":"<s>","ids":[1],"tokens":["<s>"]}}}"#;

/// The id of byte `b`'s `<0xXX>` token.
fn byte(b: u8) -> u32 {
    3 + b as u32
}

/// Ids after the 256 byte tokens.
const MARK: u32 = 259; // ▁
const A: u32 = 260;
const B: u32 = 261;
const C: u32 = 262;
const MARK_A: u32 = 263; // ▁a
const AB: u32 = 264;
const MARK_AB: u32 = 265; // ▁ab

struct Spec {
    normalizer: String,
    pre_tokenizer: String,
    decoder: String,
    byte_fallback: String,
    skip_byte: Option<u8>,
}

impl Spec {
    fn new() -> Self {
        Self { normalizer: NORMALIZER.into(), pre_tokenizer: "null".into(), decoder: DECODER.into(), byte_fallback: "true".into(), skip_byte: None }
    }

    fn json(&self) -> String {
        let mut vocab = vec![r#""<unk>":0"#.to_string(), r#""<s>":1"#.into(), r#""</s>":2"#.into()];
        for b in 0..=255u8 {
            let name = if Some(b) == self.skip_byte { format!("<x{b:02X}>") } else { format!("<0x{b:02X}>") };
            vocab.push(format!(r#""{name}":{}"#, byte(b)));
        }
        for (t, id) in [("▁", MARK), ("a", A), ("b", B), ("c", C), ("▁a", MARK_A), ("ab", AB), ("▁ab", MARK_AB)] {
            vocab.push(format!(r#""{t}":{id}"#));
        }
        let added: Vec<String> = ["<unk>", "<s>", "</s>"]
            .iter()
            .enumerate()
            .map(|(i, c)| format!(r#"{{"id":{i},"content":"{c}","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true}}"#))
            .collect();
        format!(
            r#"{{"version":"1.0","added_tokens":[{}],"normalizer":{},"pre_tokenizer":{},"post_processor":{POST},"decoder":{},
            "model":{{"type":"BPE","dropout":null,"unk_token":"<unk>","continuing_subword_prefix":null,"end_of_word_suffix":null,"fuse_unk":true,
            "byte_fallback":{},"vocab":{{{}}},"merges":["▁ a","a b","▁a b"]}}}}"#,
            added.join(","),
            self.normalizer,
            self.pre_tokenizer,
            self.decoder,
            self.byte_fallback,
            vocab.join(",")
        )
    }

    fn load(&self) -> rust_llm::Result<Tokenizer> {
        Tokenizer::from_json(&self.json())
    }
}

#[test]
fn spaces_become_marks_and_merge_in_rank_order() {
    let t = Spec::new().load().unwrap();
    assert!(t.is_sentencepiece());
    assert_eq!(t.len(), 266);
    // "▁ab▁c": ▁a (rank 0), then ▁a·b (rank 2): a·b (rank 1) lost its a.
    assert_eq!(t.encode("ab c", AddedTokens::AsText), [MARK_AB, MARK, C]);
    assert_eq!(t.encode("b ab", AddedTokens::AsText), [MARK, B, MARK_AB]);
    assert_eq!(t.encode("bab", AddedTokens::AsText), [MARK, B, AB], "no ▁ inside a word");
    assert_eq!(t.encode("  a", AddedTokens::AsText), [MARK, MARK, MARK_A], "every space is a mark, plus the one in front");
    assert!(t.encode("", AddedTokens::AsText).is_empty(), "nothing is prepended to empty text");
    assert_eq!(t.token_bytes(MARK_AB), Some(&b" ab"[..]));
    assert_eq!(t.token_bytes(byte(0x0A)), Some(&b"\n"[..]));
}

#[test]
fn unknown_characters_fall_back_to_bytes() {
    let t = Spec::new().load().unwrap();
    // ж is D0 B6, \n is a byte token too
    assert_eq!(t.encode("жa\n", AddedTokens::AsText), [MARK, byte(0xD0), byte(0xB6), A, byte(0x0A)]);
    assert_eq!(t.decode(&t.encode("жa\nab c", AddedTokens::AsText), false).unwrap(), "жa\nab c");
}

#[test]
fn added_tokens_split_the_text_before_normalising() {
    let t = Spec::new().load().unwrap();
    assert_eq!(t.bos_token(), Some(1));
    assert_eq!(t.encode_document("ab"), [1, MARK_AB]);
    // each piece around <s> gets its own ▁, as in Hugging Face's legacy Llama tokenizer
    assert_eq!(t.encode("a<s>b", AddedTokens::Recognise), [MARK_A, 1, MARK, B]);
    let as_text = t.encode("a<s>", AddedTokens::AsText);
    assert_eq!(as_text, [MARK_A, byte(b'<'), byte(b's'), byte(b'>')]);
}

#[test]
fn decoding_strips_one_space_and_replaces_bad_bytes_per_token() {
    let t = Spec::new().load().unwrap();
    assert_eq!(t.decode(&[MARK, MARK, MARK_A], false).unwrap(), "  a", "only one leading space is stripped");
    assert_eq!(t.decode(&[1, MARK_AB], true).unwrap(), "ab");
    assert_eq!(t.decode(&[1, MARK_AB], false).unwrap(), "<s> ab", "the space after <s> stays");
    // E2 82 is an unfinished three-byte character: one U+FFFD per byte token (UTF-8 lossy
    // decoding would give one for both)
    assert_eq!(t.decode(&[A, byte(0xE2), byte(0x82), B], false).unwrap(), "a\u{FFFD}\u{FFFD}b");
    assert_eq!(t.decode(&[byte(0xE2), byte(0x82), byte(0xAC)], false).unwrap(), "€");
    assert!(matches!(t.decode(&[266], false), Err(Error::Config(_))));
}

#[test]
fn unsupported_and_malformed_files() {
    let config = |s: Spec, needle: &str| match s.load() {
        Err(Error::Config(m)) => assert!(m.contains(needle), "{m}"),
        other => panic!("expected Config containing {needle:?}, got {other:?}"),
    };
    config(Spec { byte_fallback: "false".into(), ..Spec::new() }, "byte_fallback");
    config(Spec { pre_tokenizer: r#"{"type":"Metaspace"}"#.into(), ..Spec::new() }, "pre_tokenizer");
    config(Spec { decoder: r#"{"type":"ByteLevel"}"#.into(), ..Spec::new() }, "decoder");
    config(Spec { normalizer: NORMALIZER.replace(r#""prepend":"▁""#, r#""prepend":"_""#), ..Spec::new() }, "normalizer");
    config(Spec { decoder: DECODER.replace(r#""start":1"#, r#""start":2"#), ..Spec::new() }, "decoder");
    match (Spec { skip_byte: Some(0x41), ..Spec::new() }).load() {
        Err(Error::Format(m)) => assert!(m.contains("<0x41>"), "{m}"),
        other => panic!("expected Format, got {other:?}"),
    }
}
