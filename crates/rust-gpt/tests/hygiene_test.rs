use std::collections::HashSet;

use rust_gpt::dataset::hygiene::{
    band_probability, clean, parse_held_out, parse_records, rows_for, words, NearDuplicates, Overlap, Record, Signature, MIN_OVERLAP_WORDS, QUESTION_THRESHOLD,
    SHINGLE_WORDS,
};
use rust_gpt::Error;

/// `n` distinct words starting at `from`: "сөз{from}" …
fn text(from: usize, n: usize) -> String {
    (from..from + n).map(|i| format!("сөз{i}")).collect::<Vec<_>>().join(" ")
}

fn record(text: &str) -> Record {
    Record { text: text.to_string(), raw: text.to_string(), question: None }
}

/// Exact Jaccard similarity of the word-5-gram sets (independent of the module's hashing).
fn jaccard(a: &str, b: &str) -> f64 {
    let set = |t: &str| -> HashSet<String> {
        let w: Vec<&str> = t.split(' ').collect();
        w.windows(SHINGLE_WORDS).map(|g| g.join(" ")).collect()
    };
    let (a, b) = (set(a), set(b));
    a.intersection(&b).count() as f64 / a.union(&b).count() as f64
}

#[test]
fn words_ignore_case_and_punctuation() {
    assert_eq!(words("Сәлем, ӘЛЕМ!  hello_world 42-ші"), ["сәлем", "әлем", "hello", "world", "42", "ші"]);
    assert!(words(" .,;!? \n").is_empty());
}

#[test]
fn signatures_compare_words_only() {
    let a = Signature::of("Қазақстан — үлкен ел. Оның астанасы Астана.").unwrap();
    let b = Signature::of("қазақстан үлкен ел  оның астанасы астана").unwrap();
    assert_eq!(a, b);
    assert_eq!(a.similarity(&b), 1.0);
    assert_eq!(Signature::of("— … !"), None);
    // a text shorter than a shingle is one shingle: only the same words match it
    let short = Signature::of("бір екі").unwrap();
    assert_eq!(short, Signature::of("Бір, екі.").unwrap());
    assert!(short.similarity(&Signature::of("бір екі үш").unwrap()) < 0.1);
}

#[test]
fn similarity_estimates_the_jaccard_index() {
    for (shift, len) in [(0, 100), (10, 100), (20, 100), (40, 100), (100, 100)] {
        let (a, b) = (text(0, len), text(shift, len));
        let exact = jaccard(&a, &b);
        let estimate = Signature::of(&a).unwrap().similarity(&Signature::of(&b).unwrap());
        // the standard error is at most 0.045
        assert!((estimate - exact).abs() < 0.15, "shift {shift}: estimate {estimate}, exact {exact}");
    }
}

#[test]
fn band_rows_follow_the_threshold() {
    assert_eq!(rows_for(0.95), 16);
    assert_eq!(rows_for(0.9), 8);
    assert_eq!(rows_for(0.8), 4);
    assert_eq!(rows_for(0.7), 4);
    assert_eq!(rows_for(0.6), 2); // r 4 finds a pair at 0.6 with probability 0.988
    assert_eq!(rows_for(0.5), 2);
    for t in [0.5, 0.6, 0.7, 0.8, 0.9, 0.95] {
        assert!(band_probability(t, rows_for(t)) >= 0.99, "{t}");
    }
    assert!((band_probability(0.8, 8) - 0.947).abs() < 1e-3);
}

#[test]
fn near_duplicates_find_the_earliest_similar_document() {
    for bad in [0.0, -0.5, 1.5, f64::NAN] {
        assert!(matches!(NearDuplicates::new(bad), Err(Error::Config(_))), "{bad}");
    }
    let mut index = NearDuplicates::new(0.8).unwrap();
    assert!(index.is_empty());
    let base = text(0, 200);
    // one word changed: 191 of 201 shingles shared (0.95)
    let edited = base.replacen("сөз100 ", "басқа ", 1);
    assert!(jaccard(&base, &edited) > 0.9);
    assert_eq!(index.check_and_insert(Signature::of(&base).unwrap()), None);
    assert_eq!(index.check_and_insert(Signature::of(&text(1000, 200)).unwrap()), None);
    let (i, s) = index.check_and_insert(Signature::of(&edited).unwrap()).unwrap();
    assert_eq!(i, 0);
    assert!(s > 0.8);
    assert_eq!(index.len(), 2);
    // a later copy still points at the earliest
    index.insert(Signature::of(&base).unwrap());
    assert_eq!(index.find(&Signature::of(&base).unwrap()).map(|f| f.0), Some(0));
    assert_eq!(index.find(&Signature::of(&text(5000, 200)).unwrap()), None);
}

#[test]
fn overlap_bans_long_runs_and_whole_short_texts() {
    assert!(matches!(Overlap::new([], MIN_OVERLAP_WORDS - 1), Err(Error::Config(_))));
    let long = text(0, 30);
    let short = text(100, 9); // 8..13 words: banned whole
    let tiny = text(200, 7); // too short to ban
    let o = Overlap::new([long.as_str(), short.as_str(), tiny.as_str(), ""], 13).unwrap();
    assert_eq!(o.too_short(), 1);
    assert_eq!(o.len(), (30 - 13 + 1) + 1);
    // a 13-word run of the long text inside other words, with other case and punctuation
    let inside = format!("басы. {}! соңы", text(5, 13).to_uppercase().replace(' ', ", "));
    assert!(o.overlaps(&inside));
    assert!(!o.overlaps(&text(5, 12)));
    assert!(o.overlaps(&format!("алды {short} арты")));
    assert!(!o.overlaps(&text(100, 8)));
    assert!(!o.overlaps(&tiny));
    assert_eq!(o.overlaps_all(&[&inside, "бөтен мәтін"]), [true, false]);
    let empty = Overlap::new([], 13).unwrap();
    assert!(empty.is_empty() && !empty.overlaps(&long));
}

#[test]
fn records_from_text_and_json_lines() {
    let txt = parse_records("бірінші\nжол\r\n\r\n\n\nекінші\n\n", false).unwrap();
    assert_eq!(txt, [record("бірінші\nжол"), record("екінші")]);

    let line = r#"{"source": "chat", "messages": [{"role": "user", "content": "Сұрақ?"}, {"role": "assistant", "content": "Жауап."}]}"#;
    let jsonl = parse_records(&format!("{line}\n\n{{\"text\": \"мәтін\", \"n\": 3}}\n"), true).unwrap();
    assert_eq!(jsonl[0].text, "Сұрақ?\nЖауап.");
    assert_eq!(jsonl[0].raw, line);
    assert_eq!(jsonl[0].question.as_deref(), Some("Сұрақ?"));
    assert_eq!(jsonl[1], Record { text: "мәтін".into(), raw: r#"{"text": "мәтін", "n": 3}"#.into(), question: None });
    assert!(matches!(parse_records("{\"text\": 1}\n{oops", true), Err(Error::Parse { line: 2, .. })));
    // a first message from the assistant is not a question
    let reply_first = parse_records(r#"{"messages": [{"role": "assistant", "content": "Сәлем"}]}"#, true).unwrap();
    assert_eq!(reply_first[0].question, None);
}

#[test]
fn held_out_texts_by_format() {
    let jsonl = parse_held_out("{\"question\": \"Не?\", \"answers\": [\"А\", \"Б\"], \"n\": 1}\n", "jsonl").unwrap();
    assert_eq!(jsonl, ["Не?", "А", "Б"]);
    assert_eq!(parse_held_out("1\tsport\tМәтін бір\n2\tart\tекі\n", "tsv").unwrap(), ["1", "sport", "Мәтін бір", "2", "art", "екі"]);
    assert_eq!(parse_held_out("бір\n\nекі", "txt").unwrap(), ["бір", "екі"]);
    assert!(matches!(parse_held_out("[", "jsonl"), Err(Error::Parse { line: 1, .. })));
}

#[test]
fn clean_drops_overlaps_repeats_and_near_duplicates() {
    let base = text(0, 200);
    let records: Vec<Record> = [
        base.clone(),                               // 0 kept
        " — ".into(),                               // 1 no words
        format!("Басы. {}", text(500, 20)),         // 2 overlaps the held-out text
        base.to_uppercase().replace(' ', ", "),     // 3 the same words as 0
        base.replacen("сөз100 ", "басқа ", 1),      // 4 near duplicate of 0
        text(1000, 50),                             // 5 kept
    ]
    .iter()
    .map(|t| record(t))
    .collect();
    let held = text(495, 30);
    let overlap = Overlap::new([held.as_str()], 13).unwrap();
    let c = clean(&records, &overlap, 0.8, None).unwrap();
    assert_eq!(c.train, [0, 5]);
    assert!(c.val.is_empty());
    assert_eq!(c.empty, [1]);
    assert_eq!(c.overlapping, [2]);
    assert_eq!(c.repeats, [(3, 0)]);
    assert_eq!(c.near.len(), 1);
    assert_eq!((c.near[0].0, c.near[0].1), (4, 0));
    assert!(matches!(clean(&records, &overlap, 0.0, None), Err(Error::Config(_))));
    for bad in [0.0, 1.0, f64::NAN] {
        assert!(matches!(clean(&records, &overlap, 0.8, Some(bad)), Err(Error::Config(_))), "{bad}");
    }
}

#[test]
fn the_validation_side_depends_on_the_words_only() {
    let docs: Vec<String> = (0..400).map(|i| text(i * 100, 30)).collect();
    let none = Overlap::new([], 13).unwrap();
    let all: Vec<Record> = docs.iter().map(|d| record(d)).collect();
    let c = clean(&all, &none, 0.8, Some(0.25)).unwrap();
    assert_eq!(c.train.len() + c.val.len(), 400);
    assert!((60..140).contains(&c.val.len()), "{} of 400 in validation", c.val.len());
    let in_val: HashSet<&str> = c.val.iter().map(|&i| docs[i].as_str()).collect();
    // another file: every second document, reversed and re-punctuated
    let other: Vec<Record> = docs.iter().step_by(2).rev().map(|d| record(&format!("{}.", d.to_uppercase()))).collect();
    let c2 = clean(&other, &none, 0.8, Some(0.25)).unwrap();
    for (i, r) in other.iter().enumerate() {
        let original = r.text.trim_end_matches('.').to_lowercase();
        assert_eq!(c2.val.contains(&i), in_val.contains(original.as_str()), "{original}");
    }
}

#[test]
fn validation_questions_are_not_asked_in_training() {
    // 40 conversations ask the same question in slightly different words, 40 ask their own
    let conversation = |q: &str, i: usize| {
        let answer = text(10_000 + i * 100, 40);
        Record { text: format!("{q}\n{answer}"), raw: String::new(), question: Some(q.to_string()) }
    };
    let mut records = Vec::new();
    for i in 0..40 {
        records.push(conversation(&format!("Кибербуллинг деген не және оны қалай болдырмауға болады {}", ["аға", "апа", "досым", "мырза"][i % 4]), i));
        records.push(conversation(&text(100_000 + i * 50, 12), 40 + i));
    }
    let c = clean(&records, &Overlap::new([], 13).unwrap(), 0.8, Some(0.3)).unwrap();
    assert!(c.moved > 0);
    assert_eq!(c.train.len() + c.val.len(), records.len());
    let mut asked = NearDuplicates::new(QUESTION_THRESHOLD).unwrap();
    for &i in &c.train {
        asked.insert(Signature::of(records[i].question.as_deref().unwrap()).unwrap());
    }
    assert!(!c.val.is_empty());
    for &i in &c.val {
        assert_eq!(asked.find(&Signature::of(records[i].question.as_deref().unwrap()).unwrap()), None);
    }
}
