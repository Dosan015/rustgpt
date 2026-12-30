//! WAV reading against ffmpeg's own files (tests/fixtures: `*.wav` and the same samples as raw `*.raw`).

use rust_asr::Error;
use rust_asr::wav::{self, Audio};

fn fixture(name: &str) -> String {
    format!("{}/tests/fixtures/{name}", env!("CARGO_MANIFEST_DIR"))
}

fn raw_i16(name: &str) -> Vec<i16> {
    std::fs::read(fixture(name)).unwrap().chunks_exact(2).map(|b| i16::from_le_bytes([b[0], b[1]])).collect()
}

/// Channels averaged in f64, as `wav` does.
fn mixed(raw: &[i16], channels: usize) -> Vec<f32> {
    raw.chunks_exact(channels).map(|f| (f.iter().map(|&s| f64::from(f32::from(s) / 32768.0)).sum::<f64>() / channels as f64) as f32).collect()
}

#[test]
fn three_channel_extensible_pcm_is_mixed_down() {
    // ffmpeg writes WAVE_FORMAT_EXTENSIBLE and a LIST chunk after `fmt ` for 3 channels.
    let a = wav::read(fixture("three_s16.wav")).unwrap();
    assert_eq!(a.sample_rate, 8000);
    assert_eq!(a.samples, mixed(&raw_i16("three_s16.raw"), 3));
    assert_eq!(a.samples.len(), 160);
    assert!((a.seconds() - 0.02).abs() < 1e-12);
}

#[test]
fn stereo_pcm_is_mixed_down() {
    let a = wav::read(fixture("stereo_s16.wav")).unwrap();
    assert_eq!(a.sample_rate, 8000);
    assert_eq!(a.samples, mixed(&raw_i16("stereo_s16.raw"), 2));
}

#[test]
fn float_files_pass_through() {
    // format 3 with an 18-byte fmt chunk and a `fact` chunk
    let a = wav::read(fixture("mono_f32.wav")).unwrap();
    let raw: Vec<f32> = std::fs::read(fixture("mono_f32.raw")).unwrap().chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect();
    assert_eq!(a.sample_rate, 16000);
    assert_eq!(a.samples, raw);
}

#[test]
fn encoded_pcm16_reads_back() {
    let audio = Audio { sample_rate: 22050, samples: vec![0.0, 0.5, -0.5, 1.0, -1.0, 2.0, -3.0, 1.0 / 32768.0, 0.25] };
    let back = wav::parse(&wav::encode_pcm16(&audio)).unwrap();
    assert_eq!(back.sample_rate, 22050);
    assert_eq!(back.samples, vec![0.0, 0.5, -0.5, 32767.0 / 32768.0, -1.0, 32767.0 / 32768.0, -1.0, 1.0 / 32768.0, 0.25]);
}

fn format_error(bytes: &[u8]) -> String {
    match wav::parse(bytes) {
        Err(Error::Format(m)) => m,
        other => panic!("expected a format error, got {other:?}"),
    }
}

#[test]
fn malformed_files_are_rejected() {
    let good = wav::encode_pcm16(&Audio { sample_rate: 16000, samples: vec![0.1, 0.2] });
    assert!(format_error(b"RIFX").contains("signature"));
    assert!(format_error(&good[..good.len() - 1]).contains("past the end"));
    let mut no_data = good[..36].to_vec();
    no_data[4..8].copy_from_slice(&28u32.to_le_bytes());
    assert_eq!(format_error(&no_data), "no data chunk");
    assert_eq!(format_error(b"RIFF\x04\0\0\0WAVE"), "no fmt chunk");
    let mut bits = good.clone();
    bits[34] = 24; // 24-bit
    assert!(format_error(&bits).contains("unsupported encoding (format 1, 24 bits)"));
    let mut channels = good.clone();
    channels[22] = 0;
    assert!(format_error(&channels).contains("zero channels"));
    let mut odd = good.clone();
    odd[22] = 3; // 3 channels: 4 data bytes are not whole 6-byte frames
    assert!(format_error(&odd).contains("whole number of frames"));
    let mut data_first = b"RIFF\0\0\0\0WAVEdata\x02\0\0\0\0\0".to_vec();
    data_first.extend_from_slice(&good[12..36]);
    assert_eq!(format_error(&data_first), "data chunk before the fmt chunk");
    let path = std::env::temp_dir().join(format!("rust-asr-bad-{}.wav", std::process::id()));
    std::fs::write(&path, b"nope").unwrap();
    match wav::read(&path) {
        Err(Error::Format(m)) => assert!(m.starts_with(&path.display().to_string())),
        other => panic!("{other:?}"),
    }
    std::fs::remove_file(&path).unwrap();
    assert!(matches!(wav::read("/nonexistent/x.wav"), Err(Error::Io(_))));
}
