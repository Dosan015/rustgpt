//! `cargo run -p rust-asr --release --example encoder_profile -- MODEL_DIR LANGUAGE THREADS ROUNDS FILE.wav …`: where
//! the encoder's time goes.
//!
//! `THREADS` is a comma-separated list (`1,2,4`); the counts take turns in every round and the fastest of `ROUNDS`
//! counts (one more round warms up). A module's time runs from the previous trace call to its own. `bits` is a hash
//! of the output: it must not depend on the threads.

use std::collections::BTreeMap;
use std::time::Instant;

use rust_asr::model::{Model, SAMPLE_RATE};
use rust_asr::{Error, resample, wav};

/// `encoder.encoders.2.layers.7.self_attn` → `self_attn`; the parts of the subsampling go together.
fn group(name: &str) -> &str {
    if name.starts_with("encoder_embed") || name == "embed" {
        return "embed";
    }
    match name.rsplit('.').next().unwrap_or(name) {
        "in_norm" | "self_attn" => "self_attn",
        last if last.parse::<usize>().is_ok() => if name.starts_with("stack") { "stack in/out" } else { "layer sums" },
        last => last,
    }
}

fn number(s: &str) -> rust_asr::Result<usize> {
    s.parse().map_err(|e| Error::Config(format!("{s:?}: {e}")))
}

fn main() -> rust_asr::Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [dir, language, threads, rounds, files @ ..] = args.as_slice() else {
        return Err(Error::Config("usage: encoder_profile MODEL_DIR LANGUAGE THREADS ROUNDS FILE.wav …".into()));
    };
    let threads = threads.split(',').map(number).collect::<rust_asr::Result<Vec<_>>>()?;
    let rounds = number(rounds)?.max(1);
    let model = Model::load(dir)?;
    for file in files {
        let audio = wav::read(file)?;
        let samples = resample::resample(&audio.samples, audio.sample_rate, SAMPLE_RATE)?;
        let seconds = samples.len() as f64 / f64::from(SAMPLE_RATE);
        let mut best: Vec<(f64, u64, BTreeMap<String, f64>)> = vec![(f64::INFINITY, 0, BTreeMap::new()); threads.len()];
        for round in 0..=rounds {
            for (&n, best) in threads.iter().zip(&mut best) {
                rust_math::parallel::set_num_threads(n);
                let mut parts = BTreeMap::new();
                let start = Instant::now();
                let mut last = start;
                let out = model.encode(&samples, language, &mut |name, _| {
                    let now = Instant::now();
                    *parts.entry(group(name).to_string()).or_insert(0.0) += (now - last).as_secs_f64();
                    last = now;
                })?;
                let total = start.elapsed().as_secs_f64();
                let bits = out.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, v| (h ^ u64::from(v.to_bits())).wrapping_mul(0x0100_0000_01b3));
                if round > 0 && total < best.0 {
                    *best = (total, bits, parts);
                }
            }
        }
        println!("{file}: {seconds:.1} s");
        let line = |name: &str, f: &dyn Fn(usize) -> String| println!("{name:14}{}", (0..threads.len()).map(|i| format!("{:>18}", f(i))).collect::<String>());
        line("threads", &|i| threads[i].to_string());
        line("total ms", &|i| format!("{:.0}", best[i].0 * 1e3));
        line("RTF", &|i| format!("{:.3}", best[i].0 / seconds));
        line("bits", &|i| format!("{:016x}", best[i].1));
        let mut names: Vec<&String> = best[0].2.keys().collect();
        names.sort_by(|a, b| best[0].2[*b].total_cmp(&best[0].2[*a]));
        for name in names {
            line(name, &|i| format!("{:.0} ({:.0}%)", best[i].2[name] * 1e3, 100.0 * best[i].2[name] / best[i].0));
        }
    }
    Ok(())
}
