//! `cargo run -p rust-asr --release --example features -- FILE.wav [FILE.wav …]`: reads each file, resamples it to
//! 16 kHz, computes 80-bin Kaldi fbank features and prints their size, range and timings.

use std::time::Instant;

use rust_asr::fbank::{Fbank, FbankConfig};
use rust_asr::{resample, wav};

fn main() -> rust_asr::Result<()> {
    let fbank = Fbank::new(FbankConfig::default())?;
    for path in std::env::args().skip(1) {
        let t0 = Instant::now();
        let audio = wav::read(&path)?;
        let t1 = Instant::now();
        let samples = resample::resample(&audio.samples, audio.sample_rate, 16000)?;
        let t2 = Instant::now();
        let f = fbank.compute(&samples)?;
        let t3 = Instant::now();
        let (lo, hi) = f.data.iter().fold((f32::INFINITY, f32::NEG_INFINITY), |(a, b), &v| (a.min(v), b.max(v)));
        let mean = f.data.iter().map(|&v| f64::from(v)).sum::<f64>() / f.data.len() as f64;
        let ms = |a: Instant, b: Instant| (b - a).as_secs_f64() * 1e3;
        println!(
            "{path}: {} Hz, {:.2} s → {} frames × {} (min {lo:.2}, mean {mean:.2}, max {hi:.2}); read {:.1} ms, resample {:.1} ms, fbank {:.1} ms",
            audio.sample_rate,
            audio.seconds(),
            f.frames,
            f.bins,
            ms(t0, t1),
            ms(t1, t2),
            ms(t2, t3)
        );
    }
    Ok(())
}
