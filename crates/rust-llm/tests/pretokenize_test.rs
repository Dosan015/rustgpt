//! Compares the hand-written Qwen pre-tokenizer with Python's `re` engine running the same
//! pattern (tests/fixtures/pretokenize.jsonl, from gen_pretokenize_fixtures.py).

use rust_gpt::dataset::json::{self, Json};
use rust_llm::tokenizer::pretokenize::split;

const FIXTURE: &str = include_str!("fixtures/pretokenize.jsonl");

#[test]
fn matches_python_re() {
    let mut n = 0;
    for line in FIXTURE.lines() {
        let Json::Array(items) = json::parse(line).unwrap() else { panic!("{line}") };
        let text = items[0].as_str().unwrap();
        let expected: Vec<&str> = items[1..].iter().map(|p| p.as_str().unwrap()).collect();
        assert_eq!(split(text), expected, "{text:?}");
        n += 1;
    }
    assert!(n > 3000);
}

#[test]
fn hand_checked_examples() {
    assert_eq!(split("Hello world"), ["Hello", " world"]);
    assert_eq!(split("it's"), ["it", "'s"]);
    assert_eq!(split("2024"), ["2", "0", "2", "4"], "digits one by one");
    assert_eq!(split("a   b"), ["a", "  ", " b"], "the last space joins the word");
    assert_eq!(split("x\n\n  y"), ["x", "\n\n", " ", " y"]);
    assert_eq!(split("end  "), ["end", "  "]);
    assert_eq!(split("Қазақ тілі!"), ["Қазақ", " тілі", "!"]);
    assert!(split("").is_empty());
}
