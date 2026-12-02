use rust_gpt::tokenizer::{BpeTokenizer, CharTokenizer, Tokenizer, Vocab};
use rust_gpt::Error;

#[test]
fn vocab_basics() {
    let mut v = Vocab::new();
    assert!(v.is_empty());
    assert_eq!(v.push("a".into()), 0);
    assert_eq!(v.push("bc".into()), 1);
    assert_eq!(v.push("a".into()), 0, "push is idempotent");
    assert_eq!((v.len(), v.id("bc"), v.token(1), v.token(2)), (2, Some(1), Some("bc"), None));
    assert!(v.contains("a") && !v.contains("z"));
    assert_eq!(v.tokens(), ["a", "bc"]);
    assert_eq!(Vocab::from_tokens(["x".to_string(), "y".to_string()]).unwrap().len(), 2);
    assert!(matches!(Vocab::from_tokens(["x".to_string(), "x".to_string()]), Err(Error::Config(_))));
}

#[test]
fn char_tokenizer_roundtrip() {
    let tok = CharTokenizer::from_text("hello, сәлем! 👋");
    let text = "сәлем hello 👋";
    let ids = tok.encode(text).unwrap();
    assert_eq!(ids.len(), text.chars().count());
    assert_eq!(tok.decode(&ids).unwrap(), text);
    assert_eq!(tok.vocab_size(), tok.vocab().len());
    // sorted, deduplicated
    assert_eq!(CharTokenizer::from_text("cabca").vocab().tokens(), ["a", "b", "c"]);
}

#[test]
fn char_tokenizer_errors() {
    let tok = CharTokenizer::from_text("ab");
    assert_eq!(tok.encode("abc"), Err(Error::UnknownToken("c".into())));
    assert_eq!(tok.decode(&[0, 5]), Err(Error::UnknownId(5)));
}

#[test]
fn bpe_learns_frequent_pairs() {
    // "aa" is the most frequent pair, so it is the first merge.
    let bpe = BpeTokenizer::train("aaabdaaabac", 6).unwrap();
    let base = CharTokenizer::from_text("aaabdaaabac");
    assert_eq!(bpe.vocab().token(base.vocab_size()), Some("aa"));
    let first = bpe.merges()[0];
    assert_eq!(first, ((0, 0), base.vocab_size()));
    assert!(bpe.vocab_size() <= 6);
}

#[test]
fn bpe_roundtrip_and_compression() {
    let corpus = "the cat sat on the mat. the cat ate the rat. ".repeat(20);
    let bpe = BpeTokenizer::train(&corpus, 40).unwrap();
    let chars = CharTokenizer::from_text(&corpus);
    assert!(bpe.vocab_size() > chars.vocab_size());
    for text in [corpus.as_str(), "the rat sat", "  tac  ", ""] {
        let ids = bpe.encode(text).unwrap();
        assert_eq!(bpe.decode(&ids).unwrap(), text);
    }
    let n_bpe = bpe.encode(&corpus).unwrap().len();
    let n_char = corpus.chars().count();
    assert!(n_bpe * 2 < n_char, "BPE {n_bpe} tokens vs {n_char} chars");
    // words learned as single tokens (with their leading space)
    assert!(bpe.vocab().contains(" the") || bpe.vocab().contains("the"));
}

#[test]
fn bpe_is_deterministic_and_stops_early() {
    let text = "abababab cdcd";
    let a = BpeTokenizer::train(text, 50).unwrap();
    let b = BpeTokenizer::train(text, 50).unwrap();
    assert_eq!(a, b);
    // no pair occurs twice any more → stops below the requested size
    assert!(a.vocab_size() < 50);
}

#[test]
fn bpe_merges_never_cross_words() {
    let bpe = BpeTokenizer::train("ab ab ab ab", 10).unwrap();
    assert!(bpe.vocab().tokens().iter().all(|t| !t.contains("b ")), "{:?}", bpe.vocab().tokens());
}

#[test]
fn bpe_errors() {
    assert!(matches!(BpeTokenizer::train("abc", 2), Err(Error::Config(_))));
    let bpe = BpeTokenizer::train("abc", 3).unwrap();
    assert_eq!(bpe.encode("abz"), Err(Error::UnknownToken("z".into())));
    assert_eq!(bpe.decode(&[9]), Err(Error::UnknownId(9)));
}
