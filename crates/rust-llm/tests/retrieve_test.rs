mod common;

use std::collections::HashSet;

use common::TempDir;
use rust_llm::retrieve::{build, passages, terms, with_passages, Hit, Index};
use rust_llm::Error;

fn docs() -> Vec<(String, String)> {
    [
        ("Франция", "Франция — Батыс Еуропадағы мемлекет. Францияның астанасы — Париж. Париж — ең ірі қала."),
        ("Қазақстан", "Қазақстан — Орталық Азиядағы мемлекет. Қазақстанның астанасы — Астана.\nЕң ірі қаласы — Алматы."),
        ("Жапония", "Жапония — Шығыс Азиядағы аралдағы мемлекет. Астанасы — Токио."),
        ("Алма", "Алма — жеміс. Алма ағашы бақта өседі."),
    ]
    .iter()
    .map(|(t, x)| (t.to_string(), x.to_string()))
    .collect()
}

#[test]
fn terms_are_lower_case_prefixes() {
    assert_eq!(terms("Францияның АСТАНАСЫ, Париж!", 5), ["франц", "астан", "париж"]);
    assert_eq!(terms("Францияның астанасы", 0), ["францияның", "астанасы"]);
    assert_eq!(terms("1627 ж. — 12", 3), ["162", "ж", "12"]);
    assert!(terms(" — … ", 5).is_empty());
}

#[test]
fn passages_follow_sentences_and_carry_the_title() {
    let p = passages("Т", "Бір екі.  Үш\nтөрт! Бес? Алты", 12);
    assert_eq!(p, ["Т\nБір екі.", "Т\nҮш төрт!", "Т\nБес? Алты"]);
    // short sentences are joined up to the limit
    assert_eq!(passages("Т", "А. Б. В.", 100), ["Т\nА. Б. В."]);
    // a sentence longer than the limit is cut at spaces, else hard
    let long = passages("Т", "сөз сөз сөз сөз сөз", 8);
    assert_eq!(long, ["Т\nсөз сөз", "Т\nсөз сөз", "Т\nсөз"]);
    assert_eq!(passages("Т", "абвгдеж", 3), ["Т\nабв", "Т\nгде", "Т\nж"]);
    // no dots inside numbers or names are taken for sentence ends
    assert_eq!(passages("Т", "Н.Назарбаев 2.5 мың.", 100), ["Т\nН.Назарбаев 2.5 мың."]);
    assert!(passages("Т", "  \n ", 10).is_empty());
    for p in passages("Т", &"Ұзын сөйлем мұнда жазылған. ".repeat(40), 100) {
        assert!(p.chars().count() <= 2 + 100, "{p}");
    }
}

/// BM25 computed directly from the passages (k1 1.2, b 0.75).
fn reference(texts: &[String], query: &str, prefix: usize) -> Vec<(usize, f64)> {
    let docs: Vec<Vec<String>> = texts.iter().map(|t| terms(t, prefix)).collect();
    let n = docs.len() as f64;
    let avg = docs.iter().map(Vec::len).sum::<usize>() as f64 / n;
    let mut seen = HashSet::new();
    let mut scores = vec![0.0; docs.len()];
    for q in terms(query, prefix) {
        if !seen.insert(q.clone()) {
            continue;
        }
        let df = docs.iter().filter(|d| d.contains(&q)).count() as f64;
        if df == 0.0 {
            continue;
        }
        let idf = (1.0 + (n - df + 0.5) / (df + 0.5)).ln();
        for (i, d) in docs.iter().enumerate() {
            let f = d.iter().filter(|t| **t == q).count() as f64;
            if f > 0.0 {
                scores[i] += idf * f * 2.2 / (f + 1.2 * (0.25 + 0.75 * d.len() as f64 / avg));
            }
        }
    }
    let mut ranked: Vec<(usize, f64)> = scores.into_iter().enumerate().filter(|s| s.1 > 0.0).collect();
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    ranked
}

#[test]
fn search_ranks_passages_by_bm25() {
    let dir = TempDir::new("retrieve");
    let path = dir.join("i.bm25");
    let stats = build(docs(), &path, 5, 60, 1).unwrap();
    let texts: Vec<String> = docs().iter().flat_map(|(t, x)| passages(t, x, 60)).collect();
    assert_eq!((stats.documents, stats.passages), (4, texts.len()));
    let index = Index::open(&path).unwrap();
    assert_eq!((index.passages(), index.prefix()), (texts.len(), 5));
    assert_eq!(index.terms(), texts.iter().flat_map(|t| terms(t, 5)).collect::<HashSet<_>>().len());
    for (p, t) in texts.iter().enumerate() {
        assert_eq!(&index.passage(p as u32).unwrap(), t);
    }
    assert!(matches!(index.passage(texts.len() as u32), Err(Error::Config(_))));
    for query in ["Францияның астанасы қай қала?", "Жапонияның астанасы", "алма ағашы", "мемлекет мемлекет Азия"] {
        let hits = index.search(query, 10).unwrap();
        let expected = reference(&texts, query, 5);
        assert_eq!(hits.len(), expected.len(), "{query}");
        for (h, (p, s)) in hits.iter().zip(&expected) {
            assert_eq!(h.passage as usize, *p, "{query}");
            assert!((h.score - s).abs() < 1e-12, "{query}: {} vs {s}", h.score);
            let (title, text) = texts[*p].split_once('\n').unwrap();
            assert_eq!((h.title.as_str(), h.text.as_str()), (title, text));
        }
    }
    assert_eq!(index.search("Францияның астанасы", 1).unwrap()[0].title, "Франция");
    assert_eq!(index.search("Токио", 3).unwrap()[0].title, "Жапония");
    assert!(index.search("бұлт", 3).unwrap().is_empty());
    assert!(index.search("", 3).unwrap().is_empty());
    assert_eq!(index.search("мемлекет", 2).unwrap().len(), 2);
    assert!(!dir.join("i.bm25.tmp").exists());
}

#[test]
fn title_terms_count_title_weight_times() {
    let dir = TempDir::new("retrieve-title");
    let path = dir.join("i.bm25");
    build(docs(), &path, 5, 60, 3).unwrap();
    let index = Index::open(&path).unwrap();
    assert_eq!(index.title_weight(), 3);
    // the reference sees each passage with its title line written three times
    let texts: Vec<String> = docs().iter().flat_map(|(t, x)| passages(t, x, 60)).collect();
    let weighted: Vec<String> = texts.iter().map(|t| { let (title, text) = t.split_once('\n').unwrap(); format!("{title}\n{title}\n{title}\n{text}") }).collect();
    for query in ["Францияның астанасы қай қала?", "Жапония Токио", "алма ағашы", "мемлекет"] {
        let hits = index.search(query, 10).unwrap();
        let expected = reference(&weighted, query, 5);
        assert_eq!(hits.len(), expected.len(), "{query}");
        for (h, (p, s)) in hits.iter().zip(&expected) {
            assert_eq!(h.passage as usize, *p, "{query}");
            assert!((h.score - s).abs() < 1e-12, "{query}: {} vs {s}", h.score);
        }
        assert_eq!(index.passage(hits[0].passage).unwrap(), texts[hits[0].passage as usize]);
    }
}

#[test]
fn build_refuses_bad_input() {
    let dir = TempDir::new("retrieve-bad");
    assert!(matches!(build(docs(), &dir.join("a"), 5, 0, 1), Err(Error::Config(_))));
    assert!(matches!(build(vec![("Т".to_string(), " ".to_string())], &dir.join("b"), 5, 10, 1), Err(Error::Config(_))));
    assert!(matches!(build(docs(), &dir.join("c"), 5, 10, 0), Err(Error::Config(_))));
    assert!(matches!(build(docs(), &dir.join("c"), 5, 10, 1001), Err(Error::Config(_))));
    assert!(!dir.join("b").exists() && !dir.join("b.tmp").exists() && !dir.join("c").exists());
}

#[test]
fn open_checks_the_file() {
    let dir = TempDir::new("retrieve-open");
    let path = dir.join("i.bm25");
    build(docs(), &path, 0, 40, 1).unwrap();
    let good = std::fs::read(&path).unwrap();
    let check = |bytes: &[u8], needle: &str| {
        let p = dir.join("bad.bm25");
        std::fs::write(&p, bytes).unwrap();
        match Index::open(&p) {
            Err(Error::Format(m)) => assert!(m.starts_with(&p.display().to_string()) && m.contains(needle), "{needle}: {m}"),
            other => panic!("{needle}: {other:?}"),
        }
    };
    let mut b = good.clone();
    b[0] = b'X';
    check(&b, "not a BM25 index");
    let mut b = good.clone();
    b[8] = 2;
    check(&b, "version 2");
    check(&good[..30], "truncated");
    for cut in [100, good.len() / 2, good.len() - 1] {
        check(&good[..cut], "");
    }
    let mut b = good.clone();
    b.push(0);
    check(&b, "do not match the text");
    let mut b = good.clone();
    b[16..20].copy_from_slice(&0u32.to_le_bytes());
    check(&b, "title weight");
    // the first term's df (after header 44 + u16 length + bytes) set to 0
    let len = u16::from_le_bytes([good[44], good[45]]) as usize;
    let mut b = good.clone();
    b[46 + len..50 + len].copy_from_slice(&0u32.to_le_bytes());
    check(&b, "postings do not add up");
    // a wrong passage count
    let mut b = good.clone();
    b[20..28].copy_from_slice(&(u64::MAX).to_le_bytes());
    check(&b, "do not fit");
    assert!(matches!(Index::open(&dir.join("missing")), Err(Error::Io(_))));
}

#[test]
fn passages_go_in_front_of_the_question() {
    assert_eq!(with_passages("Сұрақ?", &[]), "Сұрақ?");
    let hits = [Hit { passage: 3, score: 1.0, title: "А".into(), text: "бір".into() }, Hit { passage: 1, score: 0.5, title: "Б".into(), text: "екі".into() }];
    let m = with_passages("Сұрақ?", &hits);
    assert!(m.contains("\n\n[1] А: бір\n\n[2] Б: екі\n\nСұрақ: Сұрақ?"), "{m}");
    assert!(m.starts_with("Төмендегі мәтіндер"), "{m}");
}
