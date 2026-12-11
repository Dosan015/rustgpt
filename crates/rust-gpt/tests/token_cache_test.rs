//! The corpus cache (`token_cache`): reuse, validation of damaged or foreign entries,
//! failed writes, and equality with tokenizing without a cache.

use std::fs;
use std::path::PathBuf;

use rust_gpt::cli::{build_tokenizer, TokenizerKind};
use rust_gpt::tokenizer::Case::{Keep, Marker};
use rust_gpt::tokenizer::Pretokenizer::{Space, Words};
use rust_gpt::token_cache::{default_dir, encode, prepare, text_hash, Source};
use rust_gpt::tokenizer::{AnyTokenizer, Tokenizer};

fn temp_dir(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("rustgpt-cache-{name}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&d);
    fs::create_dir_all(&d).unwrap();
    d
}

fn corpus() -> String {
    "the cat sat on the mat. қазақ тілі — мемлекеттік тіл.\n".repeat(60)
}

fn tokens_file(dir: &PathBuf) -> PathBuf {
    fs::read_dir(dir).unwrap().map(|e| e.unwrap().path()).find(|p| p.extension().is_some_and(|e| e == "tokens")).unwrap()
}

#[test]
fn a_second_run_reads_what_the_first_stored() {
    let dir = temp_dir("reuse");
    let text = corpus();
    for kind in [TokenizerKind::Char, TokenizerKind::Bpe(60, Space), TokenizerKind::ByteBpe(300, Space, Keep), TokenizerKind::ByteBpe(300, Words, Keep), TokenizerKind::ByteBpe(300, Words, Marker), TokenizerKind::Unigram(300, Words, Marker)] {
        let tokenizer = build_tokenizer(&text, kind).unwrap();
        let tokens = tokenizer.encode(&text).unwrap();
        let first = prepare(&text, kind, Some(&dir)).unwrap();
        assert_eq!((first.tokenizer_source, first.tokens_source, first.warning.as_deref()), (Source::Stored, Source::Stored, None), "{kind:?}");
        let second = prepare(&text, kind, Some(&dir)).unwrap();
        assert_eq!((second.tokenizer_source, second.tokens_source), (Source::Cached, Source::Cached), "{kind:?}");
        assert!(second.summary().contains("from the cache"));
        for p in [&first, &second] {
            assert_eq!(p.tokenizer, tokenizer);
            assert_eq!(p.tokens, tokens);
        }
        // a resumed run (its tokenizer from the checkpoint) finds the same tokens
        assert_eq!(encode(&text, &tokenizer, Some(&dir)).unwrap(), (tokens.clone(), Source::Cached, None));
        let none = prepare(&text, kind, None).unwrap();
        assert_eq!((none.tokenizer_source, none.tokens_source, &none.tokens), (Source::Computed, Source::Computed, &tokens));
    }
    // other text, other entries
    let other = format!("{text}!");
    assert_ne!(text_hash(&text), text_hash(&other));
    assert_eq!(prepare(&other, TokenizerKind::Char, Some(&dir)).unwrap().tokens_source, Source::Stored);
    fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn damaged_or_foreign_entries_are_rebuilt() {
    let dir = temp_dir("damaged");
    let text = corpus();
    let kind = TokenizerKind::Bpe(60, Space);
    let good = prepare(&text, kind, Some(&dir)).unwrap();
    let path = tokens_file(&dir);
    let bytes = fs::read(&path).unwrap();
    let mut variants: Vec<Vec<u8>> = vec![bytes[..bytes.len() - 1].to_vec(), bytes[..20].to_vec(), Vec::new()];
    let mut bad_id = bytes.clone();
    let n = bad_id.len();
    bad_id[n - 4..].copy_from_slice(&60_000u32.to_le_bytes()); // outside the vocabulary
    variants.push(bad_id);
    for at in [0, 4, 8, 16, 24, 32] {
        let mut b = bytes.clone();
        b[at] ^= 1; // magic, version, text hash, length, tokenizer hash, count
        variants.push(b);
    }
    for (i, v) in variants.into_iter().enumerate() {
        fs::write(&path, v).unwrap();
        let again = prepare(&text, kind, Some(&dir)).unwrap();
        assert_eq!((again.tokenizer_source, again.tokens_source), (Source::Cached, Source::Stored), "variant {i}");
        assert_eq!(again.tokens, good.tokens, "variant {i}");
        assert_eq!(fs::read(&path).unwrap(), bytes, "variant {i}: rewritten");
    }
    // a tokenizer file that does not parse, or holds another kind, is rebuilt
    let json = dir.join(format!("{:016x}-bpe-60.json", text_hash(&text)));
    for content in ["{".to_string(), AnyTokenizer::Char(rust_gpt::tokenizer::CharTokenizer::from_text(&text)).to_json()] {
        fs::write(&json, content).unwrap();
        let again = prepare(&text, kind, Some(&dir)).unwrap();
        assert_eq!((again.tokenizer_source, again.tokens_source), (Source::Stored, Source::Cached));
        assert_eq!(again.tokenizer, good.tokenizer);
    }
    fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn a_cache_that_cannot_be_written_is_reported_not_fatal() {
    let dir = temp_dir("unwritable");
    let blocker = dir.join("file");
    fs::write(&blocker, "not a directory").unwrap();
    let text = corpus();
    let p = prepare(&text, TokenizerKind::Char, Some(&blocker)).unwrap();
    assert_eq!((p.tokenizer_source, p.tokens_source), (Source::Computed, Source::Computed));
    assert!(p.warning.is_some() && p.summary().contains("cache not written"), "{}", p.summary());
    assert_eq!(p.tokens, p.tokenizer.encode(&text).unwrap());
    let (tokens, source, warning) = encode(&text, &p.tokenizer, Some(&blocker)).unwrap();
    assert_eq!((tokens, source), (p.tokens, Source::Computed));
    assert!(warning.is_some());
    fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn default_directory_is_beside_the_corpus() {
    assert_eq!(default_dir(std::path::Path::new("data/kk.txt")), PathBuf::from("data/kk.txt.cache"));
    assert_eq!(default_dir(std::path::Path::new("kk.jsonl")), PathBuf::from("kk.jsonl.cache"));
}
