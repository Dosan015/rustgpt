use rust_gpt::dataset::json::{self, Json};
use rust_gpt::dataset::{csv, load_corpus, load_csv, load_jsonl, load_txt, parse_csv, parse_jsonl, TokenDataset};
use rust_gpt::Error;
use rust_math::Rng;

#[test]
fn json_values() {
    let v = json::parse(r#" {"a": [1, -2.5e1, true, false, null], "b": {"c": "d"}, "e": []} "#).unwrap();
    assert_eq!(
        v.get("a"),
        Some(&Json::Array(vec![Json::Number(1.0), Json::Number(-25.0), Json::Bool(true), Json::Bool(false), Json::Null]))
    );
    assert_eq!(v.get("b").and_then(|b| b.get("c")).and_then(Json::as_str), Some("d"));
    assert_eq!(v.get("e"), Some(&Json::Array(vec![])));
    assert_eq!(v.get("zz"), None);
    assert_eq!(Json::Null.get("a"), None);
    assert_eq!(Json::Null.as_str(), None);
    assert_eq!(json::parse("{}").unwrap(), Json::Object(vec![]));
}

#[test]
fn json_string_escapes() {
    let v = json::parse(r#""q\" b\\ s\/ \b\f\n\r\t é ә 👋""#).unwrap();
    assert_eq!(v.as_str(), Some("q\" b\\ s/ \u{8}\u{c}\n\r\t é ә 👋"));
}

#[test]
fn json_errors() {
    for bad in [
        "", "{", "[1,", "[1 2]", r#"{"a" 1}"#, r#"{"a":1,}"#, r#"{a:1}"#, "tru", "nul", "-",
        r#""abc"#, r#""\x""#, r#""\u12""#, r#""\ud83dA""#, "\"a\u{1}\"", "1 2", "@", r#""\"#,
        r#""\ud83d""#, r#"{"a":1 "b":2}"#,
    ] {
        assert!(json::parse(bad).is_err(), "{bad:?} should fail");
    }
}

#[test]
fn csv_records() {
    let text = "id,text\n1,hello\n2,\"with, comma\"\r\n3,\"multi\nline \"\"quoted\"\"\"\n\n4,\n";
    let rows = csv::parse(text).unwrap();
    assert_eq!(rows[0], ["id", "text"]);
    assert_eq!(rows[2], ["2", "with, comma"]);
    assert_eq!(rows[3], ["3", "multi\nline \"quoted\""]);
    assert_eq!(rows[4], ["4", ""]);
    assert_eq!(rows.len(), 5, "blank line skipped");
    assert_eq!(csv::parse("a,b").unwrap(), [["a", "b"]]);
    assert_eq!(csv::parse("").unwrap(), Vec::<Vec<String>>::new());
    assert_eq!(csv::parse(",\n").unwrap(), [["", ""]]);
}

#[test]
fn csv_errors() {
    assert_eq!(csv::parse("a\n\"open").unwrap_err().0, 2);
    assert_eq!(csv::parse("\"a\"b").unwrap_err().0, 1);
}

#[test]
fn jsonl_and_csv_columns() {
    let jsonl = "{\"text\": \"first\"}\n\n{\"id\": 2, \"text\": \"second\"}\n";
    assert_eq!(parse_jsonl(jsonl, "text").unwrap(), ["first", "second"]);
    let err = |r: rust_gpt::Result<Vec<String>>| match r {
        Err(Error::Parse { line, .. }) => line,
        other => panic!("expected parse error, got {other:?}"),
    };
    assert_eq!(err(parse_jsonl("{\"a\": 1}\n{oops", "a")), 1); // "a" is not a string
    assert_eq!(err(parse_jsonl("{\"text\": \"x\"}\n{oops", "text")), 2);
    assert_eq!(err(parse_jsonl("{\"other\": \"x\"}", "text")), 1);

    let csv = "id,text\n1,alpha\n2,\"beta, gamma\"\n";
    assert_eq!(parse_csv(csv, "text").unwrap(), ["alpha", "beta, gamma"]);
    assert_eq!(err(parse_csv(csv, "missing")), 1);
    assert_eq!(err(parse_csv("", "text")), 1);
    assert_eq!(err(parse_csv("id,text\n1\n", "text")), 2);
    assert_eq!(err(parse_csv("text\n\"x", "text")), 2);
}

#[test]
fn files_on_disk() {
    let dir = std::env::temp_dir().join(format!("rustgpt-dataset-test-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let txt = dir.join("a.txt");
    let jsonl = dir.join("b.jsonl");
    let csv = dir.join("c.csv");
    std::fs::write(&txt, "plain text").unwrap();
    std::fs::write(&jsonl, "{\"t\": \"one\"}\n{\"t\": \"two\"}\n").unwrap();
    std::fs::write(&csv, "t\nthree\nfour\n").unwrap();

    assert_eq!(load_txt(&txt).unwrap(), "plain text");
    assert_eq!(load_jsonl(&jsonl, "t").unwrap(), ["one", "two"]);
    assert_eq!(load_csv(&csv, "t").unwrap(), ["three", "four"]);
    assert_eq!(load_corpus(&txt, "").unwrap(), "plain text");
    assert_eq!(load_corpus(&jsonl, "t").unwrap(), "one\ntwo");
    assert_eq!(load_corpus(&csv, "t").unwrap(), "three\nfour");
    assert!(matches!(load_corpus(dir.join("x.pdf"), "t"), Err(Error::Config(_))));
    assert!(matches!(load_txt(dir.join("missing.txt")), Err(Error::Io(_))));
    std::fs::remove_dir_all(&dir).unwrap();
}

fn dataset(n: usize) -> TokenDataset {
    TokenDataset::new((0..n).collect())
}

#[test]
fn random_batches_shift_targets() {
    let ds = dataset(100);
    assert_eq!((ds.len(), ds.is_empty()), (100, false));
    let mut rng = Rng::new(1);
    let b = ds.random_batch(4, 8, &mut rng).unwrap();
    assert_eq!((b.batch_size, b.block_size), (4, 8));
    assert_eq!((b.inputs.len(), b.targets.len()), (32, 32));
    for (x, y) in b.inputs.iter().zip(&b.targets) {
        assert_eq!(x + 1, *y, "target is the next token");
    }
    for row in b.inputs.chunks(8) {
        assert!(row.windows(2).all(|w| w[1] == w[0] + 1), "rows are contiguous windows");
        assert!(row[7] < 99, "room for the last target");
    }
    assert_eq!(ds.random_batch(4, 8, &mut Rng::new(1)).unwrap(), ds.random_batch(4, 8, &mut Rng::new(1)).unwrap());
}

#[test]
fn epochs_cover_disjoint_windows() {
    let ds = dataset(40); // windows start at 0, 8, 16, 24 (a window at 32 would need token 40)
    let batches = ds.epoch(2, 8, None).unwrap();
    assert_eq!(batches.len(), 2);
    assert_eq!(batches[0].inputs[..8], (0..8).collect::<Vec<_>>()[..]);
    assert_eq!(batches[1].inputs[8], 24);
    let mut starts: Vec<usize> = ds
        .epoch(1, 8, Some(&mut Rng::new(3)))
        .unwrap()
        .iter()
        .map(|b| b.inputs[0])
        .collect();
    assert_ne!(starts, [0, 8, 16, 24], "shuffled");
    starts.sort_unstable();
    assert_eq!(starts, [0, 8, 16, 24]);
}

#[test]
fn dataset_errors_and_split() {
    let ds = dataset(10);
    let mut rng = Rng::new(0);
    assert!(matches!(ds.random_batch(0, 4, &mut rng), Err(Error::Config(_))));
    assert!(matches!(ds.random_batch(1, 0, &mut rng), Err(Error::Config(_))));
    assert!(matches!(ds.random_batch(1, 10, &mut rng), Err(Error::Data(_))));
    assert!(matches!(ds.epoch(3, 4, None), Err(Error::Data(_))));
    assert!(TokenDataset::new(vec![]).is_empty());

    let (train, val) = ds.split(0.8).unwrap();
    assert_eq!((train.tokens(), val.tokens()), (&[0, 1, 2, 3, 4, 5, 6, 7][..], &[8, 9][..]));
    for f in [0.0, 1.0, f64::NAN] {
        assert!(matches!(ds.split(f), Err(Error::Config(_))));
    }
}

/// A masked chat-like stream (tokens 0..100, starts at 0 and 40) with a replay stream
/// 1000..1500: replay windows are whole slices of the replay with every target kept, the
/// others begin at the chat starts, and the replay share follows the ratio.
#[test]
fn replay_windows_mix_into_batches() {
    let tokens: Vec<usize> = (0..100).collect();
    let mask: Vec<bool> = (0..100).map(|i| i % 3 != 0).collect();
    let chat = TokenDataset::with_mask(tokens, mask).unwrap().with_starts(vec![0, 40]).unwrap();
    let replay: Vec<usize> = (1000..1500).collect();
    for bad in [0.0, 1.0, -0.5, f64::NAN] {
        assert!(matches!(chat.clone().with_replay(replay.clone(), bad), Err(Error::Config(_))), "{bad}");
    }
    assert!(matches!(chat.clone().with_replay(Vec::new(), 0.5), Err(Error::Config(_))));
    assert_eq!(chat.replay(), None);

    let mixed = chat.clone().with_replay(replay.clone(), 0.25).unwrap();
    assert_eq!(mixed.replay(), Some((&replay[..], 0.25)));
    let (block, n) = (8, 4000);
    let b = mixed.random_batch(n, block, &mut Rng::new(5)).unwrap();
    let mut from_replay = 0;
    for w in 0..n {
        let (x, y) = (&b.inputs[w * block..(w + 1) * block], &b.targets[w * block..(w + 1) * block]);
        if x[0] >= 1000 {
            from_replay += 1;
            let s = x[0] - 1000;
            assert!(s + block < replay.len());
            assert_eq!(x, &replay[s..s + block]);
            assert_eq!(y, &replay[s + 1..s + block + 1], "every replay target is kept");
        } else {
            assert!(x[0] == 0 || x[0] == 40, "chat windows begin at a start");
            for (k, &t) in y.iter().enumerate() {
                let next = x[0] + k + 1;
                assert_eq!(t, if next % 3 != 0 { next } else { rust_gpt::dataset::IGNORE });
            }
        }
    }
    // 4000 draws of p = 0.25: σ ≈ 27, so ±4σ
    assert!((from_replay as i64 - 1000).abs() < 110, "{from_replay} replay windows of {n}");

    // only the training part keeps the replay; validation stays on the conversations
    let (train, val) = mixed.split(0.9).unwrap();
    assert_eq!(train.replay(), Some((&replay[..], 0.25)));
    assert_eq!(val.replay(), None);
    assert_eq!((train.len(), val.len()), (90, 10));

    // a replay shorter than a window is a data error
    let short = chat.with_replay(vec![1, 2, 3], 0.5).unwrap();
    assert!(matches!(short.random_batch(2, 8, &mut Rng::new(1)), Err(Error::Data(_))));
}
