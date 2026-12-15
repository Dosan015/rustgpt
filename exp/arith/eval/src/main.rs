//! Exact-match accuracy of an addition model trained by `rustgpt-gpu` (char tokenizer).
//!
//! ```sh
//! arith-eval MODEL_DIR TEST_FILE [THREADS] [reversed]
//! ```
//!
//! Each line `a+b=c` becomes the prompt `\na+b=`; the model answers greedily until `\n`
//! (at most 6 characters). With `reversed` the file and the answers hold the sum's digits
//! backwards (`c` reversed), and the comparison is made on that form. Prints the totals,
//! accuracy by number of carries and by answer length, per-digit accuracy (from the units
//! digit) and the first errors, as `key value` lines for the report.

use rust_gpt::checkpoint;
use rust_gpt::inference::Decoder;
use rust_gpt::tokenizer::Tokenizer;

struct Case {
    a: u32,
    b: u32,
    want: String,
}

fn carries(a: u32, b: u32) -> usize {
    let (mut a, mut b, mut c, mut n) = (a, b, 0, 0);
    while a > 0 || b > 0 {
        c = usize::from(a % 10 + b % 10 + c as u32 >= 10);
        n += c;
        a /= 10;
        b /= 10;
    }
    n
}

fn answer(dir: &str, cases: &[Case]) -> Vec<String> {
    let (gpt, tok) = checkpoint::load::<f32>(dir).expect("model");
    let newline = tok.encode("\n").expect("encode")[0];
    cases
        .iter()
        .map(|c| {
            let prompt = tok.encode(&format!("\n{}+{}=", c.a, c.b)).expect("encode");
            let mut dec = Decoder::new(&gpt);
            dec.feed_all(&prompt).expect("feed");
            let mut out = Vec::new();
            for _ in 0..6 {
                let logits = dec.logits();
                let next = (0..logits.len()).fold(0, |best, i| if logits[i] > logits[best] { i } else { best });
                if next == newline {
                    break;
                }
                out.push(next);
                dec.feed(next).expect("feed");
            }
            tok.decode(&out).expect("decode")
        })
        .collect()
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (dir, file) = (&args[0], &args[1]);
    let threads: usize = args.get(2).map_or(32, |s| s.parse().expect("threads"));
    let reversed = args.iter().any(|a| a == "reversed");
    let cases: Vec<Case> = std::fs::read_to_string(file)
        .expect("test file")
        .lines()
        .map(|l| {
            let (q, want) = l.split_once('=').expect("a+b=c");
            let (a, b) = q.split_once('+').expect("a+b");
            Case { a: a.parse().unwrap(), b: b.parse().unwrap(), want: want.to_string() }
        })
        .collect();
    let chunk = cases.len().div_ceil(threads);
    let got: Vec<String> = std::thread::scope(|s| {
        let handles: Vec<_> = cases.chunks(chunk).map(|part| s.spawn(move || answer(dir, part))).collect();
        handles.into_iter().flat_map(|h| h.join().expect("thread")).collect()
    });
    let normal = |s: &str| if reversed { s.chars().rev().collect::<String>() } else { s.to_string() };
    let mut by_carry = [[0usize; 2]; 4];
    let mut by_len = [[0usize; 2]; 5];
    let mut digit = [[0usize; 2]; 4];
    let mut errors = Vec::new();
    let mut right = 0;
    for (c, g) in cases.iter().zip(&got) {
        let ok = *g == c.want;
        right += usize::from(ok);
        let k = carries(c.a, c.b).min(3);
        by_carry[k][0] += usize::from(ok);
        by_carry[k][1] += 1;
        let (want, have) = (normal(&c.want), normal(g));
        let len = want.len().min(4);
        by_len[len][0] += usize::from(ok);
        by_len[len][1] += 1;
        for (i, w) in want.chars().rev().enumerate().take(4) {
            digit[i][0] += usize::from(have.chars().rev().nth(i) == Some(w));
            digit[i][1] += 1;
        }
        if !ok && errors.len() < 12 {
            errors.push(format!("{}+{}={} (model {})", c.a, c.b, want, have));
        }
    }
    let pct = |r: [usize; 2]| if r[1] == 0 { 0.0 } else { 100.0 * r[0] as f64 / r[1] as f64 };
    println!("total {right} {} {:.2}", cases.len(), pct([right, cases.len()]));
    for (k, r) in by_carry.iter().enumerate() {
        println!("carries{k} {} {} {:.2}", r[0], r[1], pct(*r));
    }
    for (k, r) in by_len.iter().enumerate().skip(1) {
        println!("length{k} {} {} {:.2}", r[0], r[1], pct(*r));
    }
    for (k, r) in digit.iter().enumerate() {
        println!("digit{k} {} {} {:.2}", r[0], r[1], pct(*r));
    }
    for e in errors {
        println!("error {e}");
    }
}
