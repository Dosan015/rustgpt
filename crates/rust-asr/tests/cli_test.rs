//! `rustasr`: arguments, segments, and a run on the tiny random model.

use std::path::{Path, PathBuf};

use rust_asr::Error;
use rust_asr::cli::{Command, Options, USAGE, parse, run};
use rust_asr::model::{Model, SAMPLE_RATE};
use rust_asr::search::Search;
use rust_asr::segment::split;
use rust_asr::wav::{Audio, encode_pcm16, read};

fn args(line: &str) -> Vec<String> {
    line.split_whitespace().map(String::from).collect()
}

#[test]
fn arguments_are_parsed() {
    let options = Options { model: "m".into(), language: "kk".into(), search: Search::Beam(4), q8: true, threads: rust_math::parallel::DEFAULT_THREADS, times: false, files: vec!["a.wav".into()] };
    assert_eq!(parse(&args("--model m a.wav")).unwrap(), Command::Transcribe(options.clone()));
    let all = Options { language: "ky".into(), search: Search::Beam(8), threads: 4, times: true, files: vec!["a.wav".into(), "b.wav".into()], ..options.clone() };
    assert_eq!(parse(&args("a.wav --lang ky --beam 8 --threads 4 --times --model m b.wav")).unwrap(), Command::Transcribe(all));
    assert_eq!(parse(&args("--model m --greedy a.wav")).unwrap(), Command::Transcribe(Options { search: Search::Greedy, ..options.clone() }));
    assert_eq!(parse(&args("--model m --weights q8 a.wav")).unwrap(), Command::Transcribe(options.clone()));
    assert_eq!(parse(&args("--model m --weights f32 a.wav")).unwrap(), Command::Transcribe(Options { q8: false, ..options }));
    for help in ["", "help", "--help", "--model m -h"] {
        assert_eq!(parse(&args(help)).unwrap(), Command::Help);
    }
    for (line, what) in [
        ("--model m", "no audio FILE"),
        ("a.wav", "--model DIR"),
        ("--model", "needs a value"),
        ("--model m --beam x a.wav", "not a number"),
        ("--model m --beam 0 a.wav", "at least 1"),
        ("--model m --beam 4 --greedy a.wav", "exclude"),
        ("--model m --weights q4 a.wav", "not q8 or f32"),
        ("--model m a.wav --weights", "needs a value"),
        ("--model m --fast a.wav", "unknown option --fast"),
    ] {
        assert!(matches!(parse(&args(line)), Err(Error::Config(m)) if m.contains(what)), "{line}");
    }
    let mut out = Vec::new();
    run(Command::Help, &mut out).unwrap();
    assert_eq!(String::from_utf8(out).unwrap(), USAGE);
}

/// Noise with silent gaps at the given (start, end) seconds.
fn noise(seconds: f64, gaps: &[(f64, f64)]) -> Vec<f32> {
    let rate = f64::from(SAMPLE_RATE);
    (0..(seconds * rate) as usize)
        .map(|i| {
            let t = i as f64 / rate;
            let quiet = gaps.iter().any(|&(a, b)| (a..b).contains(&t));
            if quiet { 0.0 } else { (((i * i / 7 + i * 13) % 2003) as f32 / 1001.5 - 1.0) * 0.3 }
        })
        .collect()
}

#[test]
fn long_audio_is_cut_at_quiet_places() {
    let rate = SAMPLE_RATE as usize;
    assert_eq!(split(&[], SAMPLE_RATE), []);
    let whole = split(&noise(30.0, &[(20.0, 21.0)]), SAMPLE_RATE);
    assert_eq!((whole.len(), &whole[0]), (1, &(0..30 * rate)));
    // a gap that is too early (5 s), the right one (22 s), a shorter one; then 30.5 s are left and 40 s is the gap
    let audio = noise(52.6, &[(5.0, 6.0), (18.0, 18.1), (22.0, 22.6), (40.0, 40.5)]);
    let cuts = split(&audio, SAMPLE_RATE);
    assert_eq!(cuts.len(), 3);
    assert!((22.0..=22.6).contains(&(cuts[0].end as f64 / rate as f64)) && (40.0..=40.5).contains(&(cuts[1].end as f64 / rate as f64)), "{cuts:?}");
    // always: the segments join up, none is too long, no crumbs; also with nothing but silence
    for seconds in [30.01, 34.9, 35.0, 47.3, 61.0, 200.0] {
        for audio in [noise(seconds, &[]), vec![0.0; (seconds * rate as f64) as usize]] {
            let cuts = split(&audio, SAMPLE_RATE);
            assert_eq!((cuts[0].start, cuts[cuts.len() - 1].end), (0, audio.len()));
            assert!(cuts.windows(2).all(|w| w[0].end == w[1].start));
            assert!(cuts.iter().all(|c| (5 * rate - 1..=30 * rate).contains(&c.len())), "{seconds}: {cuts:?}");
        }
    }
}

#[test]
fn files_are_transcribed() {
    let model = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/tiny_asr");
    let dir = std::env::temp_dir().join(format!("rustasr_cli_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let write = |name: &str, samples: Vec<f32>| -> PathBuf {
        let path = dir.join(name);
        std::fs::write(&path, encode_pcm16(&Audio { sample_rate: SAMPLE_RATE, samples })).unwrap();
        path
    };
    let (short, long) = (write("short.wav", noise(3.0, &[])), write("long.wav", noise(40.0, &[(20.0, 20.5)])));
    let call = |extra: &str, files: &[&Path]| {
        let mut a = args(&format!("--model {} {extra}", model.display()));
        a.extend(files.iter().map(|f| f.display().to_string()));
        let mut out = Vec::new();
        parse(&a).and_then(|c| run(c, &mut out)).map(|()| String::from_utf8(out).unwrap())
    };
    let library = Model::load_with(&model, true).unwrap();
    let text = |samples: &[f32]| library.transcribe(samples, "kk", Search::Beam(4)).unwrap().text;
    let one = text(&read(&short).unwrap().samples);
    assert_eq!(call("", &[&short]).unwrap(), format!("{one}\n"));

    // on this sound the random model's text tells the two kinds of weights apart
    let sound = write("sound.wav", (0..8 * SAMPLE_RATE as usize).map(|i| (((i * i / 11 + i * 13) % 2003) as f32 / 1001.5 - 1.0) * 0.3).collect());
    let samples = read(&sound).unwrap().samples;
    let reference = Model::load(&model).unwrap().transcribe(&samples, "kk", Search::Beam(4)).unwrap().text;
    assert_ne!(reference, text(&samples));
    assert_eq!(call("--weights f32", &[&sound]).unwrap(), format!("{reference}\n"));
    assert_eq!(call("", &[&sound]).unwrap(), format!("{}\n", text(&samples)));

    let samples = read(&long).unwrap().samples;
    let cuts = split(&samples, SAMPLE_RATE);
    let parts: Vec<String> = cuts.iter().map(|c| text(&samples[c.clone()])).collect();
    assert!(parts.len() == 2 && parts.iter().all(|p| !p.is_empty()), "{parts:?}");
    let both = call("", &[&short, &long]).unwrap();
    assert_eq!(both, format!("{}: {one}\n{}: {} {}\n", short.display(), long.display(), parts[0], parts[1]));
    let cut = cuts[0].end as f64 / f64::from(SAMPLE_RATE);
    assert_eq!(call("--times", &[&long]).unwrap(), format!("[0.00 – {cut:.2}] {}\n[{cut:.2} – 40.00] {}\n", parts[0], parts[1]));

    assert!(matches!(call("--lang en", &[&short]), Err(Error::Config(m)) if m.contains("kk, ky")));
    assert!(matches!(call("", &[&dir.join("none.wav")]), Err(Error::Io(e)) if e.to_string().contains("none.wav")));
    std::fs::remove_dir_all(&dir).unwrap();
    rust_math::parallel::set_num_threads(rust_math::parallel::DEFAULT_THREADS);
}
