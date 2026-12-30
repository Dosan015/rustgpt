//! Filterbank features against torchaudio.compliance.kaldi.fbank (tests/fixtures/fbank.json from
//! gen_fbank_fixtures.py: torch 2.14.1, torchaudio 2.11.0; within 1e-4, torchaudio has internal f32 steps)
//! and against an independent f64 numpy implementation (fbank_f64.json from gen_fbank_f64.py; within f32 rounding).

use rust_asr::Error;
use rust_asr::fbank::{Fbank, FbankConfig, Window, mel};
use rust_gpt::dataset::json::{self, Json};

/// gen_fbank_fixtures.py's `signal`, rounded to f32.
fn signal(n: usize, rate: f64) -> Vec<f32> {
    let mut s: u64 = 12345;
    let pi = std::f64::consts::PI;
    (0..n)
        .map(|i| {
            s = (s * 1_103_515_245 + 12345) % (1 << 31);
            let noise = (s as f64 / (1u64 << 31) as f64) * 2.0 - 1.0;
            let t = i as f64 / rate;
            (0.3 * (2.0 * pi * 440.0 * t).sin() + 0.2 * (2.0 * pi * 3000.0 * t + 0.5).sin() + 0.05 * noise) as f32
        })
        .collect()
}

fn field<'a>(j: &'a Json, k: &str) -> &'a Json {
    j.get(k).unwrap_or_else(|| panic!("no {k}"))
}

fn fixture(name: &str) -> Json {
    let text = std::fs::read_to_string(format!("{}/tests/fixtures/{name}", env!("CARGO_MANIFEST_DIR"))).unwrap();
    json::parse(&text).unwrap()
}

#[test]
fn matches_torchaudio_and_an_f64_reference() {
    let root = fixture("fbank.json");
    let exact = fixture("fbank_f64.json");
    let cases = field(&root, "fbank").as_array().unwrap();
    let exact = field(&exact, "fbank").as_array().unwrap();
    assert_eq!((cases.len(), exact.len()), (3, 3));
    for (case, exact) in cases.iter().zip(exact) {
        let name = field(case, "name").as_str().unwrap();
        let n = field(case, "samples").as_usize().unwrap();
        let config = FbankConfig {
            snip_edges: matches!(field(case, "snip_edges"), Json::Bool(true)),
            high_freq: field(case, "high_freq").as_f64().unwrap(),
            input_scale: field(case, "input_scale").as_f64().unwrap(),
            ..FbankConfig::default()
        };
        let fbank = Fbank::new(config).unwrap();
        let ours = fbank.compute(&signal(n, 16000.0)).unwrap();
        let want: Vec<f64> = field(case, "features").as_array().unwrap().iter().map(|v| v.as_f64().unwrap()).collect();
        assert_eq!(ours.frames, field(case, "frames").as_usize().unwrap(), "{name}");
        assert_eq!(ours.frames, fbank.num_frames(n));
        assert_eq!(ours.data.len(), want.len(), "{name}");
        let err = ours.data.iter().zip(&want).map(|(a, b)| (f64::from(*a) - b).abs()).fold(0.0, f64::max);
        // the fixture is rounded to 6 decimals and torchaudio's filters are f32
        assert!(err < 1e-4, "{name}: max |Δ| {err} from torchaudio");
        let f64_ref: Vec<f64> = field(exact, "features").as_array().unwrap().iter().map(|v| v.as_f64().unwrap()).collect();
        assert_eq!(field(exact, "name").as_str(), Some(name));
        // the features are f32: equal up to that rounding
        let err = ours.data.iter().zip(&f64_ref).map(|(a, b)| (f64::from(*a) - b).abs() / b.abs().max(1.0)).fold(0.0, f64::max);
        assert!(err < 1e-7, "{name}: max relative |Δ| {err} from the f64 reference");
        assert_eq!(ours.frame(1), &ours.data[80..160]);
    }
}

#[test]
fn frames_filters_and_settings() {
    let f = Fbank::new(FbankConfig::default()).unwrap();
    assert_eq!(f.frame_samples(), (400, 160));
    assert_eq!((f.num_frames(399), f.num_frames(400), f.num_frames(559), f.num_frames(560)), (0, 1, 1, 2));
    assert!(matches!(f.compute(&[0.0; 399]), Err(Error::Config(_))));
    let centred = Fbank::new(FbankConfig { snip_edges: false, ..FbankConfig::default() }).unwrap();
    assert_eq!((centred.num_frames(79), centred.num_frames(80), centred.num_frames(16000)), (0, 1, 100));
    // every filter is a triangle: rises to ≤ 1, falls, covers at least one FFT bin
    for b in 0..80 {
        let (first, w) = f.filter(b);
        assert!(first > 0 && !w.is_empty() && w.iter().all(|&x| x > 0.0 && x <= 1.0), "bin {b}");
        let peak = w.iter().cloned().fold(0.0, f64::max);
        let top = w.iter().position(|&x| x == peak).unwrap();
        assert!(w[..=top].windows(2).all(|p| p[0] <= p[1]) && w[top..].windows(2).all(|p| p[0] >= p[1]));
    }
    assert!((mel(700.0) - 1127.0 * 2f64.ln()).abs() < 1e-9);
    // silence: every energy is floored at f32::EPSILON
    let silent = f.compute(&[0.0; 800]).unwrap();
    assert!(silent.data.iter().all(|&v| v == (f64::from(f32::EPSILON)).ln() as f32));
    for w in [Window::Hann, Window::Hamming] {
        let a = Fbank::new(FbankConfig { window: w, preemph: 0.0, remove_dc_offset: false, ..FbankConfig::default() }).unwrap();
        assert!(a.compute(&signal(1000, 16000.0)).unwrap().data.iter().all(|v| v.is_finite()));
    }
    assert_eq!(f.config().num_bins, 80);
}

#[test]
fn bad_settings_are_rejected() {
    let bad = |c: FbankConfig| matches!(Fbank::new(c), Err(Error::Config(_)));
    let d = FbankConfig::default;
    assert!(bad(FbankConfig { sample_rate: 0, ..d() }));
    assert!(bad(FbankConfig { num_bins: 0, ..d() }));
    assert!(bad(FbankConfig { frame_length_ms: 0.0, ..d() }));
    assert!(bad(FbankConfig { frame_shift_ms: 0.01, ..d() }));
    assert!(bad(FbankConfig { low_freq: -1.0, ..d() }));
    assert!(bad(FbankConfig { preemph: f64::NAN, ..d() }));
    assert!(bad(FbankConfig { high_freq: 9000.0, ..d() }));
    assert!(bad(FbankConfig { low_freq: 8000.0, ..d() }));
    assert!(bad(FbankConfig { high_freq: -8000.0, ..d() }));
}
