//! Question sets, answer matching and the summary.

use rust_llm::eval::{contains_word, is_kazakh, parse_items, EvalItem, Tally, Verdict};
use rust_llm::Error;

const KK_EVAL: &str = include_str!("../examples/kk_eval.jsonl");
const KK_EVAL_TEST: &str = include_str!("../examples/kk_eval_test.jsonl");
const KK_EVAL_DEV: &str = include_str!("../examples/kk_eval_dev.jsonl");
const KK_CALC_EVAL: &str = include_str!("../examples/kk_calc_eval.jsonl");

fn item(answers: &[&str], reject: &[&str], kazakh: bool) -> EvalItem {
    EvalItem {
        category: "c".into(),
        question: "q".into(),
        answers: answers.iter().map(|s| s.to_string()).collect(),
        reject: reject.iter().map(|s| s.to_string()).collect(),
        kazakh,
    }
}

#[test]
fn parses_items() {
    let text = "\n{\"category\": \"г\", \"question\": \"Астана?\", \"answers\": [\" Астана \"]}\n\n\
                {\"category\": \"а\", \"question\": \"book?\", \"answers\": [\"book\"], \"reject\": [\"x\"], \"kazakh\": false}\n";
    let items = parse_items(text).unwrap();
    assert_eq!(
        items,
        vec![
            EvalItem { category: "г".into(), question: "Астана?".into(), answers: vec!["Астана".into()], reject: vec![], kazakh: true },
            EvalItem { category: "а".into(), question: "book?".into(), answers: vec!["book".into()], reject: vec!["x".into()], kazakh: false },
        ]
    );
}

#[test]
fn parse_errors() {
    let ok = r#""category": "c", "question": "q", "answers": ["a"]"#;
    for (line, message) in [
        ("{", "line 1: "),
        ("[1]", "line 1: not an object"),
        (&format!("{{{ok}, \"answer\": 1}}"), "line 1: unknown field \"answer\""),
        (r#"{"question": "q", "answers": ["a"]}"#, "line 1: category is missing"),
        (r#"{"category": " ", "question": "q", "answers": ["a"]}"#, "line 1: category is empty"),
        (r#"{"category": "c", "question": 1, "answers": ["a"]}"#, "line 1: question must be a string"),
        (r#"{"category": "c", "question": "q"}"#, "line 1: answers is missing or empty"),
        (r#"{"category": "c", "question": "q", "answers": []}"#, "line 1: answers is missing or empty"),
        (r#"{"category": "c", "question": "q", "answers": "a"}"#, "line 1: answers must be an array of strings"),
        (r#"{"category": "c", "question": "q", "answers": [1]}"#, "line 1: answers must be an array of strings"),
        (r#"{"category": "c", "question": "q", "answers": [""]}"#, "line 1: answers contains an empty word"),
        (&format!("{{{ok}, \"reject\": [\" \"]}}"), "line 1: reject contains an empty word"),
        (&format!("{{{ok}, \"kazakh\": \"no\"}}"), "line 1: kazakh must be true or false"),
        ("", "no questions"),
        (" \n\n", "no questions"),
    ] {
        match parse_items(line) {
            Err(Error::Format(m)) => assert!(m.starts_with(message), "{line}: {m}"),
            other => panic!("{line}: {other:?}"),
        }
    }
    // the line number counts empty lines
    let text = format!("{{{ok}}}\n\n{{");
    assert!(matches!(parse_items(&text), Err(Error::Format(m)) if m.starts_with("line 3: ")));
}

#[test]
fn words_start_at_a_word_boundary() {
    assert!(contains_word("Францияның астанасы - Париж.", "Париж"));
    assert!(contains_word("Парижде тұрамын", "париж"), "suffixes and case");
    assert!(contains_word("ПАРИЖ", "Париж"));
    assert!(!contains_word("Ол секілді", "екі"), "not inside a word");
    assert!(contains_word("Домбыраның екі ішегі бар", "екі"));
    assert!(contains_word("«екі»", "екі"));
    assert!(contains_word("3+9=12.", "12"));
    assert!(!contains_word("120 ай", "12"), "a number does not continue");
    assert!(!contains_word("312 ай", "12"));
    assert!(contains_word("12-ай", "12"));
    assert!(contains_word("1991 жылы", "1991"));
    assert!(contains_word("он екі ай", "он екі"));
    assert!(contains_word("x он екі", "он екі"));
    assert!(!contains_word("ааб", "аб"));
    assert!(contains_word("а аб", "аб"));
    assert!(!contains_word("", "a"));
    assert!(!contains_word("abc", ""));
    // a letter whose lower case is longer (İ → i̇) does not break the byte positions
    assert!(contains_word("İstanbul Париж", "Париж"));
}

#[test]
fn tells_kazakh_replies() {
    assert_eq!(is_kazakh("Қазақстанның астанасы - Астана."), Some(true));
    assert_eq!(is_kazakh("ҮЙ"), Some(true));
    assert_eq!(is_kazakh("Астана — столица Казахстана."), Some(false));
    assert_eq!(is_kazakh("Бір жылда 12 ай бар."), Some(true), "і alone");
    assert_eq!(is_kazakh("Астана є столицею її країни"), Some(false), "Ukrainian letters");
    assert_eq!(is_kazakh("Абай жолы"), Some(false), "Kazakh without its own letters");
    assert_eq!(is_kazakh("Астана - чه امیدوار بودن"), Some(false));
    assert_eq!(is_kazakh("Қазақ - چه"), Some(false), "Kazakh letters with Arabic script");
    assert_eq!(is_kazakh("The capital is Astana."), Some(false));
    assert_eq!(is_kazakh("17 + 25 = 42"), None);
    assert_eq!(is_kazakh(""), None);
}

#[test]
fn judges_replies() {
    let capital = item(&["Астана", "Нұр-Сұлтан"], &["Алматы"], true);
    let v = capital.judge("Қазақстанның астанасы - Астана.");
    assert_eq!(v, Verdict { matched: Some("Астана".into()), rejected: None, kazakh: Some(true) });
    assert!(v.correct());
    assert_eq!(v.to_string(), "ok (Астана)");
    let v = capital.judge("1. Астана 2. Алматы 3. Шымкент");
    assert!(!v.correct());
    assert_eq!(v.to_string(), "rejected (Алматы)");
    let v = capital.judge("Алматы");
    assert_eq!((v.correct(), v.to_string()), (false, "rejected (Алматы)".to_string()));
    let v = capital.judge("Я не знаю");
    assert_eq!((v.correct(), v.to_string(), v.kazakh), (false, "wrong".to_string(), Some(false)));
    let v = item(&["book"], &[], false).judge("book");
    assert_eq!(v.kazakh, None, "not asked for Kazakh");
    assert!(v.correct());
}

#[test]
fn tallies_categories_and_language() {
    let mut t = Tally::default();
    let a = item(&["42"], &[], true);
    let mut b = item(&["book"], &[], false);
    b.category = "аударма".into();
    t.add(&a, &a.judge("42"));
    t.add(&a, &a.judge("Жауабы 41."));
    t.add(&b, &b.judge("book"));
    t.add(&a, &a.judge("Ответ 42"));
    assert_eq!(t.categories, vec![("c".to_string(), 2, 3), ("аударма".to_string(), 1, 1)]);
    assert_eq!(t.total(), (3, 4));
    assert_eq!((t.kazakh, t.kazakh_total, t.no_letters), (0, 2, 1));
    assert_eq!(
        t.to_string(),
        "correct: 3/4 (75.0%)\n  c: 2/3 (66.7%)\n  аударма: 1/1 (100.0%)\nin Kazakh: 0/2 (0.0%); 1 without letters not counted\n"
    );
    assert_eq!(Tally::default().to_string(), "correct: 0/0 (0.0%)\nin Kazakh: 0/0 (0.0%)\n");
}

#[test]
fn the_kazakh_question_set() {
    let items = parse_items(KK_EVAL).unwrap();
    assert_eq!(items.len(), 41);
    let mut t = Tally::default();
    for i in &items {
        t.add(i, &Verdict { matched: None, rejected: None, kazakh: None });
        // repeating the question must not pass
        for w in i.answers.iter().chain(&i.reject) {
            assert!(!contains_word(&i.question, w), "{:?} is in its question {:?}", w, i.question);
        }
    }
    let names: Vec<&str> = t.categories.iter().map(|(c, ..)| c.as_str()).collect();
    assert_eq!(names, ["география", "тарих", "есеп", "аударма", "ғылым", "тіл"]);
    assert_eq!(items.iter().filter(|i| !i.kazakh).count(), 5);
}

/// The arithmetic set for tools (SPEC §5h P2-8): 32 questions, answers computed with Python's
/// `fractions`, none in its own question, every answer a number.
#[test]
fn the_calculator_set() {
    let items = parse_items(KK_CALC_EVAL).unwrap();
    assert_eq!(items.len(), 32);
    let mut questions = std::collections::HashSet::new();
    for i in &items {
        assert!(questions.insert(i.question.as_str()), "{:?} is asked twice", i.question);
        for w in &i.answers {
            assert!(!contains_word(&i.question, w), "{w:?} is in its question {:?}", i.question);
            assert!(w.chars().all(|c| c.is_ascii_digit() || matches!(c, ' ' | '.' | ',')), "{w:?}");
        }
    }
}

#[test]
fn the_test_and_dev_sets() {
    let (test, dev, old) = (parse_items(KK_EVAL_TEST).unwrap(), parse_items(KK_EVAL_DEV).unwrap(), parse_items(KK_EVAL).unwrap());
    assert_eq!((test.len(), dev.len()), (141, 48));
    assert_eq!(&test[..old.len()], &old[..], "the test set starts with the first 41 questions");
    let mut questions = std::collections::HashSet::new();
    for i in test.iter().chain(&dev) {
        assert!(questions.insert(i.question.as_str()), "{:?} is asked twice", i.question);
        for w in i.answers.iter().chain(&i.reject) {
            assert!(!contains_word(&i.question, w), "{:?} is in its question {:?}", w, i.question);
            assert!(!i.answers.iter().any(|a| i.reject.contains(a)), "{:?}", i.question);
        }
    }
    let mut t = Tally::default();
    for i in &test {
        t.add(i, &Verdict { matched: None, rejected: None, kazakh: None });
    }
    let names: Vec<&str> = t.categories.iter().map(|(c, ..)| c.as_str()).collect();
    assert_eq!(names, ["география", "тарих", "есеп", "аударма", "ғылым", "тіл", "мәдениет", "күнделікті", "логика"]);
}
