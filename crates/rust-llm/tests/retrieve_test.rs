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
    let mut index = Index::open(&path).unwrap();
    assert_eq!((index.passages(), index.prefix(), index.documents()), (texts.len(), 5, 4));
    // plain BM25 here; named documents are tested below
    assert_eq!(index.title_boost(), rust_llm::retrieve::TITLE_BOOST);
    index.set_title_boost(0.0).unwrap();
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
    let mut index = Index::open(&path).unwrap();
    index.set_title_boost(0.0).unwrap();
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
    b[8] = 3;
    check(&b, "version 3");
    let mut b = good.clone();
    b[8] = 0;
    check(&b, "version 0");
    check(&good[..30], "truncated");
    for cut in [100, good.len() / 2, good.len() - 1] {
        check(&good[..cut], "");
    }
    let mut b = good.clone();
    b.push(0);
    check(&b, "documents do not cover the passages");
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

/// Where the document table (version 2) starts (the end of the text) and its document count.
fn document_table(bytes: &[u8]) -> (usize, u64) {
    let n = u64::from_le_bytes(bytes[20..28].try_into().unwrap()) as usize;
    // offsets: N + 1 u64 before the text; the last offset is the text length
    let t = u64::from_le_bytes(bytes[28..36].try_into().unwrap()) as usize;
    let mut at = 44;
    let mut postings = 0u64;
    for _ in 0..t {
        let len = u16::from_le_bytes([bytes[at], bytes[at + 1]]) as usize;
        postings += u64::from(u32::from_le_bytes(bytes[at + 2 + len..at + 6 + len].try_into().unwrap()));
        at += 2 + len + 12;
    }
    at += 6 * postings as usize + 4 * n;
    let text_len = u64::from_le_bytes(bytes[at + 8 * n..at + 8 * n + 8].try_into().unwrap()) as usize;
    let text_end = at + 8 * (n + 1) + text_len;
    (text_end, u64::from_le_bytes(bytes[text_end..text_end + 8].try_into().unwrap()))
}

fn titled_docs() -> Vec<(String, String)> {
    let mut d = docs();
    for (t, x) in [
        ("Астана", "Астана — Қазақстанның астанасы, ірі қала."),
        ("Қалайы", "Қалайы — металл. Қалайы жұмсақ."),
        ("Күн жүйесі", "Күн жүйесі — Күн және оны айналатын ғаламшарлар."),
        ("Промпт", "Сұрақ: Қазақстанның астанасы қай қала? Қай қала ірі? Қала, қала, астана."),
    ] {
        d.push((t.to_string(), x.to_string()));
    }
    d
}

#[test]
fn named_documents_get_the_title_boost() {
    let dir = TempDir::new("retrieve-named");
    let path = dir.join("i.bm25");
    build(titled_docs(), &path, 5, 60, 1).unwrap();
    let mut index = Index::open(&path).unwrap();
    assert_eq!(index.documents(), 8);
    let texts: Vec<String> = titled_docs().iter().flat_map(|(t, x)| passages(t, x, 60)).collect();
    let n = texts.len() as f64;
    let idf = |term: &str| {
        let df = texts.iter().filter(|t| terms(t, 5).iter().any(|w| w == term)).count() as f64;
        (1.0 + (n - df + 0.5) / (df + 0.5)).ln()
    };
    let title_of = |p: u32| texts[p as usize].split_once('\n').unwrap().0.to_string();
    let scores = |index: &Index, q: &str| -> Vec<(u32, f64)> { index.search(q, 100).unwrap().iter().map(|h| (h.passage, h.score)).collect() };
    let q = "Францияның астанасы қай қала?";
    index.set_title_boost(0.0).unwrap();
    let plain = scores(&index, q);
    assert_ne!(title_of(plain[0].0), "Франция", "plain BM25 prefers the passage full of common words");
    index.set_title_boost(2.0).unwrap();
    let boosted = scores(&index, q);
    assert_eq!(title_of(boosted[0].0), "Франция");
    // «Франция» is named: + 2 × idf(франц) on each of its passages; «астанасы» also names
    // «Астана» (a suffix may follow a title word); nothing else changes
    for (p, s) in &boosted {
        let before = plain.iter().find(|(q, _)| q == p).map_or(0.0, |x| x.1);
        let bonus = match title_of(*p).as_str() {
            "Франция" => 2.0 * idf("франц"),
            "Астана" => 2.0 * idf("астан"),
            _ => 0.0,
        };
        assert!((s - before - bonus).abs() < 1e-12, "{}: {s} vs {before} + {bonus}", title_of(*p));
    }
    // whole title words: «қалай» does not name «Қалайы»; «Күн жүйесі» needs both words
    let named = |q: &str| -> HashSet<String> {
        let mut b = Index::open(&path).unwrap();
        b.set_title_boost(0.0).unwrap();
        let plain = scores(&b, q);
        b.set_title_boost(1.0).unwrap();
        scores(&b, q).iter().filter(|(p, s)| plain.iter().find(|(x, _)| x == p).is_none_or(|x| (x.1 - s).abs() > 1e-12)).map(|(p, _)| title_of(*p)).collect()
    };
    assert!(named("Металл қалай аталады?").is_empty());
    assert_eq!(named("Қалайы деген не?"), HashSet::from(["Қалайы".to_string()]));
    assert!(named("Күннің сәулесі").is_empty());
    assert_eq!(named("Күн жүйесіндегі ең үлкен ғаламшар"), HashSet::from(["Күн жүйесі".to_string()]));
    // refused weights
    for bad in [-1.0, f64::NAN, f64::INFINITY] {
        assert!(matches!(index.set_title_boost(bad), Err(Error::Config(_))), "{bad}");
    }
}

#[test]
fn version_1_files_open_without_titles() {
    let dir = TempDir::new("retrieve-v1");
    let path = dir.join("i.bm25");
    build(titled_docs(), &path, 5, 60, 1).unwrap();
    let v2 = std::fs::read(&path).unwrap();
    let (text_end, docs) = document_table(&v2);
    assert_eq!(docs, 8);
    let mut v1 = v2[..text_end].to_vec();
    v1[8..12].copy_from_slice(&1u32.to_le_bytes());
    let old = dir.join("old.bm25");
    std::fs::write(&old, &v1).unwrap();
    let mut index = Index::open(&old).unwrap();
    assert_eq!(index.documents(), 0);
    let q = "Францияның астанасы қай қала?";
    let with = index.search(q, 10).unwrap();
    index.set_title_boost(0.0).unwrap();
    assert_eq!(with, index.search(q, 10).unwrap(), "no titles, no boost");
    let mut new = Index::open(&path).unwrap();
    new.set_title_boost(0.0).unwrap();
    assert_eq!(with, new.search(q, 10).unwrap(), "the same passages and BM25");
    // a version 1 file with a document table, and damaged tables
    let check = |bytes: &[u8], needle: &str| {
        let p = dir.join("bad.bm25");
        std::fs::write(&p, bytes).unwrap();
        match Index::open(&p) {
            Err(Error::Format(m)) => assert!(m.contains(needle), "{needle}: {m}"),
            other => panic!("{needle}: {other:?}"),
        }
    };
    let mut b = v2.clone();
    b[8..12].copy_from_slice(&1u32.to_le_bytes());
    check(&b, "do not match the text");
    let mut b = v2.clone();
    b[text_end..text_end + 8].copy_from_slice(&u64::MAX.to_le_bytes());
    check(&b, "do not fit");
    let mut b = v2.clone();
    b[text_end + 8..text_end + 12].copy_from_slice(&1u32.to_le_bytes()); // first document starts at passage 1
    check(&b, "do not cover the passages");
    check(&v2[..v2.len() - 1], "truncated");
}

#[test]
fn passages_go_in_front_of_the_question() {
    assert_eq!(with_passages("Сұрақ?", &[]), "Сұрақ?");
    let hits = [Hit { passage: 3, score: 1.0, matched: 1.0, title: "А".into(), text: "бір".into() }, Hit { passage: 1, score: 0.5, matched: 0.5, title: "Б".into(), text: "екі".into() }];
    let m = with_passages("Сұрақ?", &hits);
    assert!(m.contains("\n\n[1] А: бір\n\n[2] Б: екі\n\nСұрақ: Сұрақ?"), "{m}");
    assert!(m.starts_with("Төмендегі мәтіндер"), "{m}");
}

#[test]
fn weak_matches_are_left_out() {
    let dir = TempDir::new("retrieve-match");
    let path = dir.join("i.bm25");
    build(titled_docs(), &path, 5, 60, 1).unwrap();
    let mut index = Index::open(&path).unwrap();
    let texts: Vec<String> = titled_docs().iter().flat_map(|(t, x)| passages(t, x, 60)).collect();
    let n = texts.len() as f64;
    let holds = |text: &str, term: &str| terms(text, 5).iter().any(|w| w == term);
    // one word that no passage has: it counts, with df = 0
    let q = "Францияның астанасы қай қала, зымыран?";
    let weights: Vec<(String, f64)> = terms(q, 5)
        .into_iter()
        .map(|t| {
            let df = texts.iter().filter(|x| holds(x, &t)).count() as f64;
            (t, (1.0 + (n - df + 0.5) / (df + 0.5)).ln())
        })
        .collect();
    let whole: f64 = weights.iter().map(|w| w.1).sum();
    assert_eq!(index.min_match(), rust_llm::retrieve::MIN_MATCH);
    index.set_min_match(0.0).unwrap();
    let all = index.search(q, 100).unwrap();
    for h in &all {
        let held: f64 = weights.iter().filter(|(t, _)| holds(&texts[h.passage as usize], t)).map(|w| w.1).sum();
        assert!((h.matched - held / whole).abs() < 1e-12, "{}: {} vs {}", h.title, h.matched, held / whole);
        assert!(h.matched < 1.0);
    }
    // a limit keeps exactly the passages at or above it, in the same order, and does not refill
    let limit = all[1].matched;
    index.set_min_match(limit).unwrap();
    for top in [1, 3, 100] {
        let kept: Vec<_> = all.iter().take(top).filter(|h| h.matched >= limit).cloned().collect();
        assert_eq!(index.search(q, top).unwrap(), kept);
    }
    assert!(all.iter().any(|h| h.matched < limit), "the limit must drop something");
    // every term held gives exactly 1, a word repeated in the question counts once
    index.set_min_match(1.0).unwrap();
    assert!(!index.search("Франция Франция", 5).unwrap().is_empty());
    assert!(index.search(q, 100).unwrap().is_empty());
    for bad in [-0.1, 1.1, f64::NAN] {
        assert!(matches!(index.set_min_match(bad), Err(Error::Config(_))), "{bad}");
    }
}
