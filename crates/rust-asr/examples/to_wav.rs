//! Any audio file `rust-asr` reads → a 16-bit WAV file: `cargo run -p rust-asr --release --example to_wav -- IN OUT.wav`

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [input, output] = args.as_slice() else { return Err("usage: to_wav IN OUT.wav".into()) };
    let start = std::time::Instant::now();
    let audio = rust_asr::audio::read(input)?;
    eprintln!("{:.2} s of audio at {} Hz, read in {:.1} ms", audio.seconds(), audio.sample_rate, start.elapsed().as_secs_f64() * 1e3);
    Ok(std::fs::write(output, rust_asr::wav::encode_pcm16(&audio))?)
}
