//! Special tokens, structured corpora and phrases.

use rust_gpt::chat::{encode_conversation, reply_prompt, Message};
use rust_gpt::cli::TokenizerKind;
use rust_gpt::dataset::parse_special_corpus;
use rust_gpt::tokenizer::special::encode_corpus;
use rust_gpt::tokenizer::{encode_parallel, AnyTokenizer, Case, CharTokenizer, Pretokenizer, Tokenizer, UnigramTokenizer};
use rust_gpt::{token_cache, Error};
use rust_math::Rng;

fn char_special() -> AnyTokenizer {
    AnyTokenizer::Char(CharTokenizer::from_text("abc <|>do")).with_special_tokens().unwrap()
}

#[test]
fn special_tokens_follow_the_vocabulary_and_never_come_from_text() {
    let t = char_special();
    let n = t.base().vocab_size();
    assert_eq!(t.vocab_size(), n + 16);
    assert_eq!(t.document_start(), Some(n));
    assert_eq!(t.base().document_start(), None);
    let ids = t.chat_ids().unwrap();
    assert_eq!((ids.user, ids.assistant, ids.end, ids.opening), (n + 5, n + 6, n + 7, Some([n, n + 3])));
    assert!(t.encode("<|doc|>").unwrap().iter().all(|&i| i < n));
    assert_eq!(t.decode(&[n, 0, n + 7]).unwrap(), format!("<|doc|>{}<|end|>", t.decode(&[0]).unwrap()));
    assert!(t.decode(&[n + 16]).is_err());
    assert_eq!(t.clone().with_special_tokens().unwrap(), t);
    assert_eq!(t.clone().with_chat_tokens(), t, "the chat tokens are already there");
    assert!(matches!(t.base().clone().with_chat_tokens().with_special_tokens(), Err(Error::Config(_))));
}

#[test]
fn special_json_round_trips_and_rejects_other_names() {
    let t = char_special();
    let json = t.to_json();
    assert_eq!(AnyTokenizer::from_json(&json).unwrap(), t);
    assert!(matches!(AnyTokenizer::from_json(&json.replace("<|wiki|>", "<|book|>")), Err(Error::Format(_))));
    // nested added tokens are refused
    assert!(AnyTokenizer::from_json(&format!("{{\"type\":\"chat\",\"base\":{json}}}")).is_err());
}

#[test]
fn conversations_open_with_document_and_chat() {
    let t = char_special();
    let n = t.base().vocab_size();
    let chat = [Message::user("a"), Message::assistant("b")];
    let (ids, mask) = encode_conversation(&t, &chat).unwrap();
    let (a, b) = (t.encode("a").unwrap()[0], t.encode("b").unwrap()[0]);
    assert_eq!(ids, [n, n + 3, n + 5, a, n + 7, n + 6, b, n + 7]);
    assert_eq!(mask, [false, false, false, false, false, false, true, true]);
    assert_eq!(reply_prompt(&t, &chat[..1]).unwrap(), ids[..6]);
}

#[test]
fn the_corpus_and_the_chat_module_write_the_same_tokens() {
    let corpus = "{\"source\":\"wiki\",\"text\":\"abc\u{e010}\"}\n\n{\"source\":\"chat\",\"messages\":[{\"role\":\"user\",\"content\":\"a\"},{\"role\":\"assistant\",\"content\":\"b\"}]}\n";
    let t = char_special();
    let n = t.base().vocab_size();
    let text = parse_special_corpus(corpus).unwrap();
    let ids = encode_corpus(&t, &text).unwrap();
    let wiki: Vec<usize> = [n, n + 1].into_iter().chain(t.encode("abc").unwrap()).collect();
    assert_eq!(ids[..5], wiki, "a mark inside a document is removed");
    assert_eq!(ids[5..], encode_conversation(&t, &[Message::user("a"), Message::assistant("b")]).unwrap().0);
    // every tenth document of a source has no source token
    let many = parse_special_corpus(&"{\"source\":\"web\",\"text\":\"a\"}\n".repeat(20)).unwrap();
    let ids = encode_corpus(&t, &many).unwrap();
    assert_eq!(ids.iter().filter(|&&i| i == n).count(), 20);
    assert_eq!(ids.iter().filter(|&&i| i == n + 2).count(), 18);
}

#[test]
fn malformed_corpora_name_the_line() {
    for (bad, line) in [
        ("{\"source\":\"wiki\",\"text\":\"a\"}\n{\"text\":\"a\"}", 2),
        ("{\"source\":\"book\",\"text\":\"a\"}", 1),
        ("{\"source\":\"wiki\",\"text\":\"\"}", 1),
        ("{\"source\":\"chat\",\"messages\":[]}", 1),
        ("{\"source\":\"chat\",\"messages\":[{\"role\":\"bot\",\"content\":\"a\"}]}", 1),
        ("{", 1),
    ] {
        match parse_special_corpus(bad) {
            Err(Error::Parse { line: l, .. }) => assert_eq!(l, line, "{bad}"),
            other => panic!("{bad}: {other:?}"),
        }
    }
    assert!(matches!(parse_special_corpus("\n"), Err(Error::Data(_))));
}

/// Text in which "болып табылады" is far more frequent than chance.
fn phrase_text(lines: usize) -> String {
    let parts = ["қа", "ла", "өз", "ен", "та", "кі", "ме", "да", "жо", "үй"];
    let words: Vec<String> = (0..200).map(|i| format!("{}{}{}", parts[i % 10], parts[i / 10 % 10], parts[(i / 20 + i) % 10])).collect();
    let mut rng = Rng::new(3);
    let mut word = || words[rng.gen_range(words.len()).unwrap()].clone();
    (0..lines).map(|_| format!("{} {} болып табылады, {}  {}\nболып {}.\n", word(), word(), word(), word(), word())).collect()
}

#[test]
fn a_frequent_phrase_becomes_one_token() {
    let text = phrase_text(3000);
    let t = UnigramTokenizer::train_phrases(&text, 330, 8).unwrap();
    let ids = t.phrase_ids();
    assert!(!ids.is_empty() && ids.len() <= 8, "{ids:?}");
    let any = AnyTokenizer::Unigram(t.clone());
    let pieces = |s: &str| any.encode(s).unwrap().iter().map(|&i| any.decode(&[i]).unwrap()).collect::<Vec<_>>();
    assert!(pieces("қала болып табылады.").contains(&" болып табылады".to_string()), "{:?}", pieces("қала болып табылады."));
    // not over a line break, punctuation or two spaces
    for s in ["қала болып\nтабылады", "қала болып, табылады", "қала болып  табылады"] {
        assert!(any.encode(s).unwrap().iter().all(|i| !ids.contains(i)), "{s}");
        assert_eq!(any.decode(&any.encode(s).unwrap()).unwrap(), s);
    }
    assert_eq!(any.decode(&any.encode(&text).unwrap()).unwrap(), text);
    assert!(any.encode(&text).unwrap().len() < UnigramTokenizer::train(&text, 330, Pretokenizer::Words, Case::Keep).unwrap().encode(&text).unwrap().len());
    // JSON keeps the phrases
    let json = any.to_json();
    assert!(json.contains("\"phrases\""));
    assert_eq!(AnyTokenizer::from_json(&json).unwrap(), any);
    assert!(AnyTokenizer::from_json(&json.replace("\"phrases\":[", "\"phrases\":[5,")).is_err());
}

#[test]
fn phrase_ids_do_not_depend_on_threads() {
    // more than 4 MiB per thread, so encode_parallel really cuts the text
    let text = phrase_text(140_000);
    assert!(text.len() > 2 * (1 << 22));
    let t = AnyTokenizer::Unigram(UnigramTokenizer::train_phrases(&phrase_text(3000), 330, 8).unwrap());
    assert!(t.joins_words());
    assert!(encode_parallel(&t, &text).unwrap() == t.encode(&text).unwrap());
}

#[test]
fn no_phrases_is_the_plain_tokenizer() {
    let text = phrase_text(300);
    let plain = UnigramTokenizer::train(&text, 300, Pretokenizer::Words, Case::Keep).unwrap();
    assert_eq!(UnigramTokenizer::train_phrases(&text, 300, 0).unwrap(), plain);
    assert!(!AnyTokenizer::Unigram(plain.clone()).to_json().contains("phrases"));
    assert!(matches!(UnigramTokenizer::train_phrases(&text, 300, 44), Err(Error::Config(_))));
    assert!(matches!(plain.clone().with_phrases(&[256]), Err(Error::Format(_))));
    let space = UnigramTokenizer::train(&text, 300, Pretokenizer::Space, Case::Keep).unwrap();
    assert!(matches!(space.with_phrases(&[256]), Err(Error::Format(_))));
}

#[test]
fn special_corpora_have_their_own_cache_entries() {
    let dir = std::env::temp_dir().join(format!("rustgpt-special-cache-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let corpus = "{\"source\":\"web\",\"text\":\"бір екі үш төрт бес\"}\n".repeat(50);
    let text = parse_special_corpus(&corpus).unwrap();
    let kind = TokenizerKind::UnigramPhrases(290, 4);
    let fresh = token_cache::prepare_special(&text, kind, None).unwrap();
    let stored = token_cache::prepare_special(&text, kind, Some(&dir)).unwrap();
    let cached = token_cache::prepare_special(&text, kind, Some(&dir)).unwrap();
    assert_eq!(cached.tokens_source, token_cache::Source::Cached);
    assert_eq!(cached.tokenizer_source, token_cache::Source::Cached);
    assert_eq!((&fresh.tokens, &fresh.tokenizer), (&stored.tokens, &stored.tokenizer));
    assert_eq!((&fresh.tokens, &fresh.tokenizer), (&cached.tokens, &cached.tokenizer));
    // a resumed run encodes with the saved tokenizer
    assert_eq!(token_cache::encode(&text, &fresh.tokenizer, None).unwrap().0, fresh.tokens);
    std::fs::remove_dir_all(&dir).unwrap();
}
