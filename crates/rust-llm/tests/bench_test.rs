//! The helpers of `rustllm bench` (the end-to-end run is in `cli_test`).

use rust_llm::bench::{celsius, format_row, kv_bytes_per_position, median, summary, BenchRow, HEADER};
use rust_llm::qwen3::Qwen3Config;

const CONFIG: &str = include_str!("fixtures/qwen3_tiny/config.json");

fn row(kind: &'static str, threads: usize, round: usize, seconds: Vec<f64>) -> BenchRow {
    BenchRow { kind, threads, round, size: 4, tokens_per_call: 1, sample_seconds: vec![0.001, 0.003], seconds, peak_rss: Some(2_600_000), temperature: Some(45.3), clocks: vec![633, 2208] }
}

#[test]
fn medians_units_and_rows() {
    assert_eq!(median(&[]), 0.0);
    assert_eq!(median(&[3.0, 1.0, 2.0]), 2.0);
    assert_eq!(median(&[4.0, 1.0, 2.0, 3.0]), 2.5);
    assert_eq!(celsius(45_100.0), 45.1);
    assert_eq!(celsius(451.0), 45.1);
    assert_eq!(celsius(45.0), 45.0);
    let r = row("decode", 4, 1, vec![0.2, 0.3, 0.5]);
    assert!((r.tokens_per_second() - 3.0).abs() < 1e-12);
    let line = format_row(&r);
    assert_eq!(line.split('\t').count(), HEADER.split('\t').count());
    assert_eq!(line, "decode\t4\t1\t4\t3.00\t300.0\t200.0\t2.00\t3\t45.3\t633,2208");
    let bare = BenchRow { peak_rss: None, temperature: None, clocks: Vec::new(), sample_seconds: Vec::new(), ..row("prefill", 1, 1, vec![2.0]) };
    assert!(format_row(&bare).ends_with("\t-\t-\t-\t-"), "{}", format_row(&bare));
    let s = summary(&[row("decode", 4, 1, vec![0.5]), row("decode", 4, 2, vec![0.25]), row("decode", 4, 3, vec![1.0])]);
    assert!(s.lines().any(|l| l == "decode\t4\t4\t2.00\t2.00"), "{s}");
}

#[test]
fn kv_bytes_follow_the_config() {
    let c = Qwen3Config::from_json(CONFIG).unwrap();
    assert_eq!(kv_bytes_per_position(&c), c.num_layers * 2 * c.num_kv_heads * c.head_dim * 4);
}
