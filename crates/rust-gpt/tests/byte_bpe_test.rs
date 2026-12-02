use rust_gpt::tokenizer::{AnyTokenizer, ByteBpeTokenizer, Tokenizer, Utf8Stream};
use rust_gpt::Error;

const CORPUS: &str = "Бір күні бір бала бір кітап оқыды. Бала кітапты жақсы көрді. ";

#[test]
fn base_vocabulary_is_all_bytes() {
    let t = ByteBpeTokenizer::train("", 256).unwrap();
    assert_eq!(t.vocab_size(), 256);
    assert!(t.merges().is_empty());
    for b in 0..=255u8 {
        assert_eq!(t.token_bytes(b as usize), Some(&[b][..]));
    }
    assert_eq!(t.encode("A").unwrap(), [65]);
    assert_eq!(t.encode("ә").unwrap(), [0xD3, 0x99], "two bytes, no merges");
}

#[test]
fn encodes_anything_and_roundtrips() {
    let t = ByteBpeTokenizer::train(&CORPUS.repeat(10), 300).unwrap();
    assert!(t.vocab_size() > 256);
    // characters never seen in training: Chinese, emoji, control characters
    for text in [CORPUS, "Бала 你好 👋🏽 tab\tnewline\n\u{0}", "", " "] {
        let ids = t.encode(text).unwrap();
        assert_eq!(t.decode(&ids).unwrap(), text);
        assert_eq!(t.decode_bytes(&ids).unwrap(), text.as_bytes());
    }
}

#[test]
fn compresses_and_learns_words() {
    let corpus = CORPUS.repeat(20);
    let t = ByteBpeTokenizer::train(&corpus, 400).unwrap();
    let n = t.encode(&corpus).unwrap().len();
    assert!(n * 4 < corpus.len(), "{n} tokens for {} bytes", corpus.len());
    let tokens: Vec<String> = (256..t.vocab_size())
        .map(|i| String::from_utf8_lossy(t.token_bytes(i).unwrap()).into_owned())
        .collect();
    assert!(tokens.iter().any(|s| s == " бір" || s == " бала" || s == "Бала"), "{tokens:?}");
    assert!(tokens.iter().all(|s| !s.trim_start().contains(' ')), "merges never cross words");
}

#[test]
fn deterministic_and_errors() {
    assert_eq!(ByteBpeTokenizer::train(CORPUS, 280).unwrap(), ByteBpeTokenizer::train(CORPUS, 280).unwrap());
    assert!(matches!(ByteBpeTokenizer::train(CORPUS, 255), Err(Error::Config(_))));
    let t = ByteBpeTokenizer::train(CORPUS, 260).unwrap();
    assert_eq!(t.decode(&[9999]), Err(Error::UnknownId(9999)));
    assert_eq!(t.token_bytes(9999), None);
    // a lone token that splits a character decodes lossily
    assert_eq!(t.decode(&[0xD3]).unwrap(), "\u{FFFD}");
}

#[test]
fn rebuild_from_merges_and_json() {
    let t = ByteBpeTokenizer::train(&CORPUS.repeat(5), 320).unwrap();
    assert_eq!(ByteBpeTokenizer::from_merges(t.merges().to_vec()).unwrap(), t);
    let any = AnyTokenizer::ByteBpe(t.clone());
    let json = any.to_json();
    assert!(json.starts_with("{\"type\":\"byte_bpe\",\"merges\":["), "{json}");
    let back = AnyTokenizer::from_json(&json).unwrap();
    assert_eq!(back, any);
    assert_eq!(back.decode_bytes(&back.encode(CORPUS).unwrap()).unwrap(), CORPUS.as_bytes());
    for bad in [
        r#"{"type":"byte_bpe"}"#,
        r#"{"type":"byte_bpe","merges":[[0,300,256]]}"#,
        r#"{"type":"byte_bpe","merges":[[0,1,999]]}"#,
        r#"{"type":"byte_bpe","merges":[[0,1]]}"#,
    ] {
        assert!(matches!(AnyTokenizer::from_json(bad), Err(Error::Format(_))), "{bad}");
    }
    // an id may repeat an existing token (same bytes from a different pair)
    let ok = ByteBpeTokenizer::from_merges(vec![((97, 98), 256), ((256, 99), 257), ((98, 99), 258), ((97, 258), 257)]).unwrap();
    assert_eq!(ok.vocab_size(), 259);
}

#[test]
fn utf8_stream_reassembles_split_characters() {
    let mut s = Utf8Stream::new();
    let text = "ә👋a";
    let bytes = text.as_bytes();
    let mut out = String::new();
    for b in bytes {
        out.push_str(&s.push(&[*b]));
    }
    out.push_str(&s.finish());
    assert_eq!(out, text);
    // output appears as soon as a character is complete
    let mut s = Utf8Stream::new();
    assert_eq!(s.push(&[0xD3]), "");
    assert_eq!(s.push(&[0x99, b'x']), "әx");
    // invalid bytes become U+FFFD; an unfinished tail is flushed by finish()
    assert_eq!(s.push(&[0xFF, b'y']), "\u{FFFD}y");
    assert_eq!(s.push(&[0xF0, 0x9F]), "");
    assert_eq!(s.finish(), "\u{FFFD}");
    assert_eq!(s.finish(), "");
}

#[test]
fn trait_default_decode_bytes() {
    let c = rust_gpt::tokenizer::CharTokenizer::from_text("әb");
    let ids = c.encode("bә").unwrap();
    assert_eq!(c.decode_bytes(&ids).unwrap(), "bә".as_bytes());
    let any = AnyTokenizer::Char(c);
    assert_eq!(any.decode_bytes(&ids).unwrap(), "bә".as_bytes());
    let bpe = AnyTokenizer::Bpe(rust_gpt::tokenizer::BpeTokenizer::train("abab", 3).unwrap());
    assert_eq!(bpe.decode_bytes(&bpe.encode("ab").unwrap()).unwrap(), b"ab");
}
