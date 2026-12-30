//! The model against the numpy f64 port (tests/fixtures/gen_asr_fixture.py): a tiny random model in the
//! repository, and the real checkpoint when `RUST_ASR_MODEL` (its directory) and `RUST_ASR_FIXTURE` are set
//! (`cargo test -p rust-asr --release -- --ignored`).

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use rust_asr::Error;
use rust_asr::embed::no_trace;
use rust_asr::encoder::position_basis;
use rust_asr::joiner::DURATIONS;
use rust_asr::nn;
use rust_asr::model::{MAX_SECONDS, Model, ModelConfig};
use rust_asr::search::Search;
use rust_asr::vocabulary::Vocabulary;
use rust_asr::weights::Weights;
use rust_llm::safetensors::SafeTensors;

fn tiny() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/tiny_asr")
}

/// (RMS(a − b) / RMS(b), max |a − b| / max |b|)
fn relative(a: &[f32], b: &[f32]) -> (f64, f64) {
    assert_eq!(a.len(), b.len());
    let (mut d, mut s, mut dm, mut m) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
    for (&x, &y) in a.iter().zip(b) {
        let e = f64::from(x) - f64::from(y);
        d += e * e;
        s += f64::from(y) * f64::from(y);
        dm = dm.max(e.abs());
        m = m.max(f64::from(y).abs());
    }
    ((d / s).sqrt(), dm / m)
}

/// Encodes the fixture's audio and compares every module's output, in the order they run.
fn compare_encoder(model: &Path, fixture: &Path, limit: f64) {
    let want = SafeTensors::open(fixture).unwrap();
    let audio = want.read_f32("audio").unwrap();
    let model = Model::load(model).unwrap();
    let mut seen = BTreeSet::new();
    let mut worst = (0.0, String::new());
    let mut bad = Vec::new();
    let out = model
        .encode(&audio, "kk", &mut |name, got| {
            if want.get(name).is_none() {
                assert_eq!(name, "encoder_embed.conv.0", "the fixture has no {name}");
                return;
            }
            let mut b = want.read_f32(name).unwrap();
            // numpy keeps the embed maps as [channels, time, frequency], we as [time, frequency, channels]
            if name.starts_with("encoder_embed.") {
                let s = &want.get(name).unwrap().shape;
                let (c, tf) = (s[0], s[1] * s[2]);
                b = (0..tf).flat_map(|i| (0..c).map(move |k| k * tf + i)).map(|at| b[at]).collect();
            }
            let (rms, max) = relative(got, &b);
            if ["fbank", "embed", "encoder"].contains(&name) || name.starts_with("stack.") {
                println!("{name:10} RMS {rms:.1e}, max {max:.1e}");
            }
            if rms.max(max) > worst.0 {
                worst = (rms.max(max), name.to_string());
            }
            // written so that NaN fails
            if !(rms <= limit && max <= limit) {
                bad.push(format!("{name}: {rms:.2e} / {max:.2e}"));
            }
            assert!(seen.insert(name.to_string()), "{name} came twice");
        })
        .unwrap();
    println!("{} modules, worst {:.1e} ({})", seen.len(), worst.0, worst.1);
    assert!(bad.is_empty(), "first differences: {:?}", &bad[..bad.len().min(5)]);
    assert_eq!(out.len() % model.encoder_width(), 0);
    // every module in the fixture was compared
    let extra = ["audio", "encoder.out_norm", "encoder_embed.conv.0", "tokens", "greedy", "beam4", "decoder", "joiner.tokens", "joiner.durations"];
    let missed: Vec<_> = want.tensors().iter().map(|t| t.name.as_str()).filter(|n| !extra.contains(n) && !seen.contains(*n)).collect();
    assert!(missed.is_empty(), "not computed: {missed:?}");
}

/// The decoder's states, the joiner's logits, and both searches (from the audio, on our own encoder).
fn compare_decoder(model: &Path, fixture: &Path, limit: f64) {
    let want = SafeTensors::open(fixture).unwrap();
    let read = |name: &str| want.read_f32(name).unwrap();
    let ids = |name: &str| read(name).iter().filter(|&&v| v >= 0.0).map(|&v| v as u32).collect::<Vec<_>>();
    let model = Model::load(model).unwrap();
    let (decoder, joiner) = (model.decoder(), model.joiner());
    let (tokens, encoded) = (ids("tokens"), read("encoder"));
    let frames = encoded.len() / model.encoder_width();
    let (states, logits, durations) = (read("decoder"), read("joiner.tokens"), read("joiner.durations"));
    assert_eq!(states.len(), (tokens.len() + 1) * decoder.width());
    let mut worst = 0.0f64;
    for u in 0..=tokens.len() {
        let state = decoder.state(&tokens[..u], 0).unwrap();
        let frame = u * 7 % frames;
        let row = joiner.project_encoder(&encoded[frame * model.encoder_width()..][..model.encoder_width()]).unwrap();
        let (t, d) = joiner.logits(&row, &joiner.project_state(&state).unwrap()).unwrap();
        let at = |x: &[f32], n: usize| x[u * n..(u + 1) * n].to_vec();
        for (what, got, b) in [("state", &state, at(&states, state.len())), ("tokens", &t, at(&logits, t.len())), ("durations", &d, at(&durations, DURATIONS.len()))] {
            let (rms, max) = relative(got, &b);
            assert!(rms <= limit && max <= limit, "{what} after {u} tokens: {rms:.2e} / {max:.2e}");
            worst = worst.max(rms).max(max);
        }
    }
    let audio = read("audio");
    let greedy = model.transcribe(&audio, "kk", Search::Greedy).unwrap();
    let beam = model.transcribe(&audio, "kk", Search::Beam(4)).unwrap();
    println!("{} states, worst {worst:.1e}; greedy {:?}, beam {:?}", tokens.len() + 1, greedy.text, beam.text);
    assert_eq!(greedy.tokens, ids("greedy"));
    assert_eq!(beam.tokens, ids("beam4"));
}

#[test]
fn tiny_decoder_and_searches_match_numpy() {
    compare_decoder(&tiny(), &tiny().join("trace.safetensors"), 1e-5);
}

#[test]
#[ignore = "needs the checkpoint: set RUST_ASR_MODEL and RUST_ASR_FIXTURE"]
fn real_decoder_and_searches_match_numpy() {
    let var = |k: &str| PathBuf::from(std::env::var_os(k).unwrap_or_else(|| panic!("{k} is not set")));
    compare_decoder(&var("RUST_ASR_MODEL"), &var("RUST_ASR_FIXTURE"), 1e-4);
}

#[test]
fn a_state_depends_on_the_last_tokens_only() {
    let model = Model::load(tiny()).unwrap();
    let d = model.decoder();
    assert_eq!(d.context(), 6);
    let long = [3, 9, 4, 7, 5, 8, 6, 10];
    assert_eq!(d.state(&long, 0).unwrap(), d.state(&long[2..], 0).unwrap());
    assert_ne!(d.state(&long, 0).unwrap(), d.state(&long[3..], 0).unwrap());
    assert_ne!(d.state(&long, 0).unwrap(), d.state(&long, 1).unwrap());
    assert!(matches!(d.state(&[24], 0), Err(Error::Config(m)) if m.contains("token 24")));
    assert!(matches!(d.state(&[], 3), Err(Error::Config(m)) if m.contains("language 3")));
}

/// Several states together give the bits of each alone, for any thread count.
#[test]
fn states_go_through_the_joiner_together() {
    let model = Model::load(tiny()).unwrap();
    let j = model.joiner();
    let states: Vec<f32> = [&[][..], &[3], &[3, 9], &[4, 7, 5], &[8, 6, 10, 3, 9], &[5]].iter().flat_map(|p| j.project_state(&model.decoder().state(p, 0).unwrap()).unwrap()).collect();
    let frame = j.project_encoder(&vec![0.3; model.encoder_width()]).unwrap();
    for threads in [1, 2, 4] {
        rust_math::parallel::set_num_threads(threads);
        for n in 1..=6 {
            let (t, d) = j.logits(&frame, &states[..n * j.hidden()]).unwrap();
            for (i, s) in states.chunks_exact(j.hidden()).take(n).enumerate() {
                let one = j.logits(&frame, s).unwrap();
                assert_eq!((&t[i * 24..][..24], &d[i * DURATIONS.len()..][..DURATIONS.len()]), (&one.0[..], &one.1[..]), "state {i} of {n}, {threads} threads");
            }
        }
    }
    rust_math::parallel::set_num_threads(rust_math::parallel::DEFAULT_THREADS);
    assert_eq!(j.logits(&frame, &[]).unwrap(), (vec![], vec![]));
}

/// A layer equals the plain product (bit for bit with whole panels), however its rows and panels are shared out.
#[test]
fn a_layer_equals_the_plain_product() {
    let value = |i: usize| ((i * 7919 + 13) % 1009) as f32 / 504.0 - 1.0;
    for (inputs, outputs) in [(40, 320), (256, 400), (24, 21), (3, 1)] {
        let weight: Vec<f32> = (0..inputs * outputs).map(value).collect();
        let bias: Vec<f32> = (0..outputs).map(|i| value(i + 77)).collect();
        let transposed: Vec<f32> = (0..inputs * outputs).map(|i| weight[i % outputs * inputs + i / outputs]).collect();
        let layer = nn::Linear::new(&weight, Some(bias.clone()), inputs, outputs).unwrap();
        let unbiased = nn::Linear::new(&weight, None, inputs, outputs).unwrap();
        assert_eq!((layer.inputs(), layer.outputs()), (inputs, outputs));
        for rows in [0, 1, 3, 7, 31, 32, 101] {
            let x: Vec<f32> = (0..rows * inputs).map(|i| value(i + 5)).collect();
            let plain = |mut y: Vec<f32>| {
                rust_math::blas::gemm_acc(&x, &transposed, &mut y, rows, inputs, outputs).unwrap();
                y
            };
            let want = [plain(bias.repeat(rows)), plain(vec![0.0; rows * outputs])];
            let mut first = None;
            for threads in [1, 2, 4] {
                rust_math::parallel::set_num_threads(threads);
                let got = [layer.apply(&x), unbiased.apply(&x)];
                if outputs.is_multiple_of(16) {
                    assert!(got == want, "{inputs} → {outputs}, {rows} rows, {threads} threads");
                }
                for (g, w) in got.iter().flatten().zip(want.iter().flatten()) {
                    assert!((g - w).abs() < 1e-5, "{g} {w}");
                }
                assert!(*first.get_or_insert_with(|| got.clone()) == got, "{threads} threads");
            }
        }
    }
    rust_math::parallel::set_num_threads(rust_math::parallel::DEFAULT_THREADS);
    assert!(matches!(nn::Linear::new(&[0.0; 5], None, 2, 3), Err(Error::Config(_))));
    assert!(matches!(nn::Linear::new(&[0.0; 6], Some(vec![0.0; 2]), 2, 3), Err(Error::Config(_))));
}

/// A Q8 layer is the per-row quantised product plus the bias, near the f32 layer, for any rows and threads.
#[test]
fn a_q8_layer_is_near_the_f32_layer() {
    let value = |i: usize| ((i * 7919 + 13) % 1009) as f32 / 504.0 - 1.0;
    let (inputs, outputs, rows) = (64, 21, 19);
    let weight: Vec<f32> = (0..inputs * outputs).map(value).collect();
    let bias: Vec<f32> = (0..outputs).map(|i| value(i + 77)).collect();
    let x: Vec<f32> = (0..rows * inputs).map(|i| value(i * 3 + 5)).collect();
    let layer = nn::Linear::quantized(&weight, Some(bias.clone()), inputs, outputs).unwrap();
    let exact = nn::Linear::new(&weight, Some(bias.clone()), inputs, outputs).unwrap().apply(&x);
    let matrix = rust_math::quant::Q8Matrix::quantize(&weight, outputs, inputs).unwrap();
    let want: Vec<f32> = x
        .chunks_exact(inputs)
        .flat_map(|x| {
            let (mut q, mut s, mut y) = (Vec::new(), Vec::new(), vec![0.0; outputs]);
            rust_math::quant::quantize_q8(x, &mut q, &mut s).unwrap();
            matrix.matvec_rows(0, &q, &s, &mut y).unwrap();
            y.iter().zip(&bias).map(|(y, b)| y + b).collect::<Vec<f32>>()
        })
        .collect();
    for threads in [1, 2, 4] {
        rust_math::parallel::set_num_threads(threads);
        assert!(layer.apply(&x) == want, "{threads} threads");
    }
    rust_math::parallel::set_num_threads(rust_math::parallel::DEFAULT_THREADS);
    let worst = want.iter().zip(&exact).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    assert!(worst > 0.0 && worst < 0.1, "{worst}");
    // a bad row spoils only its group of 8
    let mut bad = x.clone();
    bad[9 * inputs] = f32::NAN;
    let y = layer.apply(&bad);
    assert!(y[8 * outputs..16 * outputs].iter().all(|v| v.is_nan()) && y[..8 * outputs] == want[..8 * outputs] && y[16 * outputs..] == want[16 * outputs..]);
    assert!(layer.apply(&[]).is_empty());
    assert!(matches!(nn::Linear::quantized(&[0.0; 40], None, 40, 1), Err(Error::Config(_))));
    assert!(matches!(nn::Linear::quantized(&[0.0; 64], Some(vec![0.0; 2]), 64, 1), Err(Error::Config(_))));
    assert!(matches!(nn::Linear::quantized(&[0.0; 65], None, 64, 1), Err(Error::Config(_))));
}

#[test]
fn searches_reject_bad_arguments() {
    let model = Model::load(tiny()).unwrap();
    let rows = vec![0.1; 3 * model.encoder_width()];
    for how in [Search::Beam(0), Search::Beam(24)] {
        assert!(matches!(model.decode(&rows, "kk", how), Err(Error::Config(m)) if m.contains("1 to 23")));
    }
    for how in [Search::Greedy, Search::Beam(1), Search::Beam(23)] {
        model.decode(&rows, "ky", how).unwrap();
        assert_eq!(model.decode(&[], "kk", how).unwrap().text, "");
    }
    assert!(matches!(model.decode(&rows[1..], "kk", Search::Greedy), Err(Error::Config(m)) if m.contains("not rows")));
    assert!(matches!(model.decode(&rows, "en", Search::Greedy), Err(Error::Config(_))));
    assert!(matches!(model.joiner().logits(&[0.0], &[0.0]), Err(Error::Config(_))));
}

#[test]
fn vocabulary_joins_pieces() {
    let v = Vocabulary::parse(r#"["<blk>", "▁сә", "лем", "."]"#).unwrap();
    assert_eq!((v.len(), v.is_empty()), (4, false));
    assert_eq!(v.text(&[1, 2, 1, 3]).unwrap(), "сәлем сә.");
    assert_eq!(v.text(&[]).unwrap(), "");
    assert!(matches!(v.text(&[4]), Err(Error::Config(m)) if m.contains("token 4")));
    // a token with any character outside the list goes whole; ▁ needs the space
    assert_eq!(v.text_within(&[1, 2, 1, 3], "сәлем. ").unwrap(), "сәлем сә.");
    assert_eq!(v.text_within(&[1, 2, 1, 3], "сәлем ").unwrap(), "сәлем сә");
    assert_eq!(v.text_within(&[1, 2, 3], "сәле. ").unwrap(), "сә.");
    assert_eq!(v.text_within(&[1, 2, 3], "сәлем.").unwrap(), "лем.");
    assert_eq!(v.text_within(&[1, 2, 3], "").unwrap(), "");
    assert!(matches!(v.text_within(&[4], ""), Err(Error::Config(m)) if m.contains("token 4")));
    for bad in ["{}", "[1]", "["] {
        assert!(matches!(Vocabulary::parse(bad), Err(Error::Format(_))), "{bad}");
    }
    assert!(matches!(Vocabulary::open(tiny().join("nothing.json")), Err(Error::Io(_))));
}

/// The vectorised functions against f64, also where e^x over- or underflows and across task borders.
#[test]
fn activations_match_f64() {
    let x: Vec<f32> = (-9000..=9000).map(|i| i as f32 * 0.002).chain([-200.0, -90.0, 0.25, 90.0, 200.0]).collect();
    let sigmoid = |x: f64| 1.0 / (1.0 + (-x).exp());
    let close = |what: &str, got: &[f32], want: &dyn Fn(f64) -> f64, limit: f64| {
        for (&g, &x) in got.iter().zip(&x) {
            let w = want(f64::from(x));
            assert!((f64::from(g) - w).abs() <= limit * w.abs().max(1.0), "{what}({x}) = {g}, not {w}");
        }
    };
    let mut y = x.clone();
    nn::silu_slice(&mut y);
    close("silu", &y, &|x| x * sigmoid(x), 3e-7);
    let mut y = x.clone();
    nn::swash_r(&mut y);
    close("swash_r", &y, &|x| 0.25 * ((4.0 * x - 1.0).max(0.0) + (-(4.0 * x - 1.0).abs()).exp().ln_1p()) - 0.08 * x - 0.07831542175, 3e-7);
    let mut y = vec![2.0; x.len()];
    nn::gate(&mut y, &x);
    close("gate", &y, &|x| 2.0 * sigmoid(x), 3e-7);
    let mut y = [1.0f32, 3.0, -200.0, 2.0];
    nn::softmax(&mut y);
    let sum = 1f64.exp() + 2f64.exp() + 3f64.exp();
    for (g, w) in y.iter().zip([1f64.exp() / sum, 3f64.exp() / sum, 0.0, 2f64.exp() / sum]) {
        assert!((f64::from(*g) - w).abs() < 1e-7, "{y:?}");
    }
}

#[test]
fn encoder_bits_do_not_depend_on_threads() {
    let model = Model::load(tiny()).unwrap();
    let audio: Vec<f32> = (0..20 * 16000i64).map(|i| ((i * i / 700) as f32 * 0.01).sin() * 0.3).collect();
    let run = |threads| {
        rust_math::parallel::set_num_threads(threads);
        model.encode(&audio, "kk", &mut no_trace).unwrap()
    };
    let one = run(1);
    for threads in [2, 4, 7] {
        assert!(run(threads) == one, "{threads} threads");
    }
    rust_math::parallel::set_num_threads(rust_math::parallel::DEFAULT_THREADS);
}

/// The list of characters changes the text of its own language only, never the token ids.
#[test]
fn text_keeps_to_the_characters_of_the_language() {
    let audio = SafeTensors::open(tiny().join("trace.safetensors")).unwrap().read_f32("audio").unwrap();
    let free = Model::load(tiny()).unwrap();
    let run = |m: &Model, lang: &str| m.transcribe(&audio, lang, Search::Beam(4)).unwrap();
    let (kk, ky) = (run(&free, "kk"), run(&free, "ky"));
    let banned = kk.text.chars().find(|&c| c != ' ').expect("the tiny model writes something");
    let characters: String = " .\"абвгдеёжзийклмнопр".chars().filter(|&c| c != banned).collect();

    let dir = std::env::temp_dir().join(format!("rust_asr_characters_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    for file in ["model.safetensors", "tokens.json"] {
        std::fs::copy(tiny().join(file), dir.join(file)).unwrap();
    }
    let config = std::fs::read_to_string(tiny().join("config.json")).unwrap();
    let own = characters.replace('"', "\\\"");
    std::fs::write(dir.join("config.json"), config.replace("\"lang.0\": \"kk\"", &format!("\"lang.0\": \"kk\", \"lang.0.own\": \"{own}\""))).unwrap();
    let limited = Model::load(&dir).unwrap();
    std::fs::remove_dir_all(&dir).unwrap();

    assert_eq!(limited.config().characters, [Some(characters), None]);
    let got = run(&limited, "kk");
    assert_eq!(got.tokens, kk.tokens);
    assert_ne!(got.text, kk.text);
    assert!(!got.text.contains(banned), "{:?} has {banned:?}", got.text);
    assert_eq!(run(&limited, "ky"), ky);
}

#[test]
fn tiny_encoder_matches_numpy() {
    compare_encoder(&tiny(), &tiny().join("trace.safetensors"), 1e-4);
}

#[test]
#[ignore = "needs the checkpoint: set RUST_ASR_MODEL and RUST_ASR_FIXTURE"]
fn real_encoder_matches_numpy() {
    let var = |k: &str| PathBuf::from(std::env::var_os(k).unwrap_or_else(|| panic!("{k} is not set")));
    compare_encoder(&var("RUST_ASR_MODEL"), &var("RUST_ASR_FIXTURE"), 1e-3);
}

#[test]
fn position_basis_is_symmetric() {
    let (t, n) = (9, 17);
    let b = position_basis(t);
    assert_eq!(b.len(), 128 * n);
    for i in 0..64 {
        assert_eq!(b[i * n + t - 1], 1.0);
        assert_eq!(b[(64 + i) * n + t - 1], 0.0);
        for d in 1..t {
            assert_eq!(b[i * n + t - 1 + d], b[i * n + t - 1 - d], "cosine rows are even");
            assert_eq!(b[(64 + i) * n + t - 1 + d], -b[(64 + i) * n + t - 1 - d], "sine rows are odd");
        }
    }
    assert_eq!(position_basis(1).len(), 128);
}

#[test]
fn segments_have_limits() {
    let model = Model::load(tiny()).unwrap();
    let config = |r: rust_asr::Result<Vec<f32>>| match r {
        Err(Error::Config(m)) => m,
        other => panic!("{:?}", other.map(|v| v.len())),
    };
    let long = vec![0.0; MAX_SECONDS * 16000 + 1];
    assert!(config(model.encode(&long, "kk", &mut no_trace)).contains("the limit is 30 s"));
    assert!(config(model.encode(&[0.1; 1000], "kk", &mut no_trace)).contains("at least 9 frames"));
    assert!(config(model.encode(&[], "kk", &mut no_trace)).contains("too short"));
    assert!(config(model.encode(&[0.1; 16000], "en", &mut no_trace)).contains("kk, ky"));
    assert!(config(model.encode(&[f32::NAN; 16000], "kk", &mut no_trace)).contains("not finite"));
    // T frames give ⌈⌊(T − 7) / 2⌋ / 2⌉ rows (here T = 9, 12, 14, 18); lengths that need padding stay finite
    for (samples, rows) in [(1440, 1), (1920, 1), (2240, 2), (2880, 3)] {
        let y = model.encode(&vec![0.1; samples], "ky", &mut no_trace).unwrap();
        assert_eq!(y.len(), rows * model.encoder_width(), "{samples}");
        assert!(y.iter().all(|v| v.is_finite()));
    }
}

#[test]
fn bad_checkpoints_are_errors() {
    let text = std::fs::read_to_string(tiny().join("config.json")).unwrap();
    let c = ModelConfig::parse(&text).unwrap();
    assert_eq!((c.stacks.len(), c.stacks[2].kernel, c.languages.join(",")), (4, 0, "kk,ky".into()));
    assert_eq!(c.characters, [None, None]);
    assert!(matches!(ModelConfig::parse(&text.replace("\"lang.0\"", "\"lang.0.own\": 5, \"lang.0\"")), Err(Error::Config(m)) if m.contains("lang.0.own is not a string")));
    assert!(matches!(ModelConfig::parse("{"), Err(Error::Format(_))));
    assert!(matches!(ModelConfig::parse(&text.replace("zapformer", "other")), Err(Error::Config(m)) if m.contains("other")));
    assert!(matches!(ModelConfig::parse(&text.replace("query_head_dim.3", "x")), Err(Error::Config(m)) if m.contains("query_head_dim.3")));
    assert!(matches!(ModelConfig::parse(&text.replace("lang.1", "x")), Err(Error::Config(m)) if m.contains("lang.1")));
    assert!(matches!(ModelConfig::parse(&text.replace("\"output_downsampling_factor\": 2", "\"output_downsampling_factor\": 4")), Err(Error::Config(_))));
    assert!(matches!(Model::load(tiny().join("nowhere")), Err(Error::Io(_))));
    let w = Weights::open(tiny().join("model.safetensors")).unwrap();
    assert!(matches!(w.tensor("nothing", &[1]), Err(Error::Config(m)) if m.contains("no tensor")));
    assert!(matches!(w.tensor("lang_embed.weight", &[8, 3]), Err(Error::Config(m)) if m.contains("[3, 8]")));
    assert!(matches!(w.linear("encoder_embed.out", 5, 8), Err(Error::Config(_))));
}
