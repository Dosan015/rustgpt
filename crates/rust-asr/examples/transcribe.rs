//! `cargo run -p rust-asr --release --example transcribe -- MODEL_DIR LANGUAGE BEAMS FILE.wav …`: speech to text.
//!
//! `BEAMS` is a comma-separated list, 0 for greedy (`0,4` runs both on one encoder pass). `RUST_ASR_THREADS` sets the
//! threads. `RUST_ASR_Q8=1` puts the encoder's
//! linear layers in 8 bits. Prints `file, beam, text, token ids` separated by tabs; timings go to standard error.

use std::time::Instant;

use rust_asr::model::{Model, SAMPLE_RATE};
use rust_asr::search::Search;
use rust_asr::{Error, resample, wav};

fn main() -> rust_asr::Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [dir, language, beams, files @ ..] = args.as_slice() else {
        return Err(Error::Config("usage: transcribe MODEL_DIR LANGUAGE BEAMS FILE.wav …".into()));
    };
    let beams = beams.split(',').map(|b| b.parse::<usize>().map_err(|e| Error::Config(format!("beam {b:?}: {e}")))).collect::<rust_asr::Result<Vec<_>>>()?;
    if let Some(n) = std::env::var("RUST_ASR_THREADS").ok().and_then(|n| n.parse().ok()) {
        rust_math::parallel::set_num_threads(n);
    }
    let start = Instant::now();
    let model = Model::load_with(dir, std::env::var("RUST_ASR_Q8").is_ok_and(|v| v == "1"))?;
    eprintln!("loaded in {:.2} s", start.elapsed().as_secs_f64());
    let (mut seconds, mut encoding, mut searching) = (0.0, 0.0, vec![0.0; beams.len()]);
    for file in files {
        let audio = wav::read(file)?;
        let samples = resample::resample(&audio.samples, audio.sample_rate, SAMPLE_RATE)?;
        seconds += samples.len() as f64 / f64::from(SAMPLE_RATE);
        let start = Instant::now();
        let encoded = model.encode(&samples, language, &mut rust_asr::embed::no_trace)?;
        encoding += start.elapsed().as_secs_f64();
        for (&beam, total) in beams.iter().zip(&mut searching) {
            let start = Instant::now();
            let out = model.decode(&encoded, language, if beam == 0 { Search::Greedy } else { Search::Beam(beam) })?;
            *total += start.elapsed().as_secs_f64();
            let ids: Vec<String> = out.tokens.iter().map(u32::to_string).collect();
            println!("{file}\t{beam}\t{}\t{}", out.text, ids.join(" "));
        }
    }
    eprintln!("{} files, {seconds:.1} s of audio: encoder {encoding:.1} s", files.len());
    for (beam, total) in beams.iter().zip(&searching) {
        eprintln!("beam {beam}: search {total:.1} s, RTF {:.3}", (encoding + total) / seconds);
    }
    // the most memory the process has held (Linux and Android)
    if let Some(line) = std::fs::read_to_string("/proc/self/status").ok().as_deref().and_then(|s| s.lines().find(|l| l.starts_with("VmHWM"))) {
        eprintln!("{line}");
    }
    Ok(())
}
