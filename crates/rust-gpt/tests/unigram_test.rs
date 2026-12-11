//! Unigram tokenizer and case markers (SPEC §5f K3).

use rust_gpt::tokenizer::{encode_parallel, AnyTokenizer, ByteBpeTokenizer, Case, Pretokenizer, Tokenizer, UnigramTokenizer};
use rust_gpt::Error;

const WORDS: Pretokenizer = Pretokenizer::Words;

fn corpus() -> String {
    "Қазақстан — Орталық Азиядағы мемлекет. Қазақ тілі мемлекеттік тіл. Астана қаласы 1997 жылдан бері ел астанасы. \
     ҚАЗАҚСТАН РЕСПУБЛИКАСЫ. Абай Құнанбаев — қазақ ақыны. The cat sat on the mat.\n"
        .repeat(30)
}

const ODD: &str = "Жаңа сөз: ŋ 😀 \u{E000}x\u{E002} McDonald İstanbul ǅ  \t\n1234 «Ә»";

#[test]
fn unigram_round_trips_any_text() {
    let text = corpus();
    for (pre, case) in [(Pretokenizer::Space, Case::Keep), (WORDS, Case::Keep), (WORDS, Case::Marker)] {
        let t = UnigramTokenizer::train(&text, 400, pre, case).unwrap();
        assert!(t.vocab_size() <= 400 && t.vocab_size() > 300, "{pre:?} {case:?}: {}", t.vocab_size());
        for s in [text.as_str(), ODD, "", "ҚАЗАҚ"] {
            let ids = t.encode(s).unwrap();
            assert_eq!(t.decode(&ids).unwrap(), s, "{pre:?} {case:?}");
        }
        // learned tokens shorten the text
        assert!(t.encode(&text).unwrap().len() * 3 < text.len());
        // deterministic, and large texts encode the same on several threads
        assert_eq!(UnigramTokenizer::train(&text, 400, pre, case).unwrap(), t);
        let big = text.repeat(150);
        assert_eq!(encode_parallel(&t, &big).unwrap(), t.encode(&big).unwrap());
    }
}

#[test]
fn unigram_json_round_trip_and_errors() {
    let t = AnyTokenizer::Unigram(UnigramTokenizer::train(&corpus(), 350, WORDS, Case::Marker).unwrap());
    let json = t.to_json();
    assert!(json.contains(r#""type":"unigram""#) && json.contains(r#""case":"marker""#));
    let back = AnyTokenizer::from_json(&json).unwrap();
    assert_eq!(back, t);
    assert_eq!(back.encode(ODD).unwrap(), t.encode(ODD).unwrap());
    for bad in [
        r#"{"type":"unigram","tokens":[]}"#,
        r#"{"type":"unigram","tokens":[],"scores":[]}"#,
        r#"{"type":"unigram","tokens":[[1]],"scores":[]}"#,
        r#"{"type":"unigram","tokens":[[1,300]],"scores":[]}"#,
        r#"{"type":"unigram","tokens":["ab"],"scores":[]}"#,
        r#"{"type":"unigram","tokens":[],"scores":[0],"case":"marker"}"#,
        r#"{"type":"byte_bpe","merges":[],"case":"marker"}"#,
        r#"{"type":"byte_bpe","merges":[],"pretokenizer":"words","case":"lower"}"#,
    ] {
        assert!(matches!(AnyTokenizer::from_json(bad), Err(Error::Format(_))), "{bad}");
    }
    let scores = |n: usize| vec![-1.0; n];
    assert!(UnigramTokenizer::from_parts(vec![vec![1, 2], vec![1, 2]], scores(258), WORDS, Case::Keep).is_err());
    assert!(UnigramTokenizer::from_parts(vec![], vec![f64::NAN; 256], WORDS, Case::Keep).is_err());
    assert!(UnigramTokenizer::from_parts(vec![vec![1, 2]], scores(257), WORDS, Case::Keep).is_ok());
    assert!(matches!(UnigramTokenizer::train(&corpus(), 256, WORDS, Case::Keep), Err(Error::Config(_))));
    assert!(matches!(UnigramTokenizer::train(&corpus(), 300, Pretokenizer::Space, Case::Marker), Err(Error::Config(_))));
}

#[test]
fn case_markers_share_word_tokens() {
    let text = corpus();
    let t = ByteBpeTokenizer::train_cased(&text, 600, WORDS, Case::Marker).unwrap();
    for s in [text.as_str(), ODD] {
        assert_eq!(t.decode(&t.encode(s).unwrap()).unwrap(), s);
    }
    // the same word token in every case, after a marker
    let lower = t.encode("сөз қазақ").unwrap();
    let cap = t.encode("сөз Қазақ").unwrap();
    let all = t.encode("сөз ҚАЗАҚ").unwrap();
    assert_eq!(cap.len(), lower.len() + 1);
    assert_eq!(cap[cap.len() - 1], lower[lower.len() - 1]);
    assert_eq!(all[all.len() - 1], lower[lower.len() - 1]);
    assert_ne!(cap[cap.len() - 2], all[all.len() - 2]);
    // the marker and the word are separate tokens: decoding one token alone loses the case
    assert_eq!(t.decode(&cap[cap.len() - 1..]).unwrap(), " қазақ");
    let json = AnyTokenizer::ByteBpe(t.clone()).to_json();
    assert_eq!(AnyTokenizer::from_json(&json).unwrap(), AnyTokenizer::ByteBpe(t.clone()));
    assert!(matches!(ByteBpeTokenizer::train_cased(&text, 300, Pretokenizer::Space, Case::Marker), Err(Error::Config(_))));
    assert!(matches!(t.with_case(Case::Marker).unwrap().with_pretokenizer(Pretokenizer::Space).with_case(Case::Marker), Err(Error::Config(_))));
}
