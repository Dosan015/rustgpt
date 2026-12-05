//! Compares the hand-written Qwen, Llama 3 and Qwen3.5 pre-tokenizers with Python's `re`
//! engine running the same patterns (tests/fixtures/pretokenize.jsonl, pretokenize_llama3.jsonl
//! and pretokenize_qwen35.jsonl, from gen_pretokenize_fixtures.py).

use rust_gpt::dataset::json::{self, Json};
use rust_llm::tokenizer::pretokenize::{split, split_with, Pattern, LLAMA3_PATTERN, QWEN35_PATTERN, QWEN_PATTERN};

const FIXTURE: &str = include_str!("fixtures/pretokenize.jsonl");
const LLAMA3_FIXTURE: &str = include_str!("fixtures/pretokenize_llama3.jsonl");
const QWEN35_FIXTURE: &str = include_str!("fixtures/pretokenize_qwen35.jsonl");

fn check(fixture: &str, pattern: Pattern) {
    let mut n = 0;
    for line in fixture.lines() {
        let Json::Array(items) = json::parse(line).unwrap() else { panic!("{line}") };
        let text = items[0].as_str().unwrap();
        let expected: Vec<&str> = items[1..].iter().map(|p| p.as_str().unwrap()).collect();
        assert_eq!(split_with(text, pattern), expected, "{text:?}");
        n += 1;
    }
    assert!(n > 3000);
}

#[test]
fn matches_python_re() {
    check(FIXTURE, Pattern::Qwen);
}

#[test]
fn llama3_matches_python_re() {
    check(LLAMA3_FIXTURE, Pattern::Llama3);
    assert_eq!(split_with("2024 1234567", Pattern::Llama3), ["202", "4", " ", "123", "456", "7"]);
    assert_eq!(split_with("x12", Pattern::Llama3), ["x", "12"]);
}

#[test]
fn qwen35_matches_python_re() {
    check(QWEN35_FIXTURE, Pattern::Qwen35);
    // a combining mark stays in the word (Qwen splits it off as punctuation)
    assert_eq!(split_with("Қаза\u{306}қ!", Pattern::Qwen35), ["Қаза\u{306}қ", "!"]);
    assert_eq!(split("Қаза\u{306}қ!"), ["Қаза", "\u{306}қ", "!"]);
}

#[test]
fn patterns_by_source() {
    assert_eq!(Pattern::from_regex(QWEN35_PATTERN), Some(Pattern::Qwen35));
    assert_eq!(Pattern::from_regex(QWEN_PATTERN), Some(Pattern::Qwen));
    assert_eq!(Pattern::from_regex(LLAMA3_PATTERN), Some(Pattern::Llama3));
    assert_eq!(Pattern::from_regex(r"\p{N}"), None);
    assert_eq!(Pattern::default(), Pattern::Qwen);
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
