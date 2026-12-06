//! Activation statistics and calibrated Q4 quantisation, on a random model whose matrices
//! can be quantised (all widths multiples of 32).

mod common;

use std::path::{Path, PathBuf};

use common::TempDir;
use rust_llm::calibrate::{quantize, ActivationStats, MatrixInput, WEIGHT_FLOOR};
use rust_llm::cli::{parse, run};
use rust_llm::mix::{MatrixKind, Selection};
use rust_llm::qwen3::{Qwen3, Qwen3Config};
use rust_llm::rglm::{write_f32, Rglm, StoredDType};
use rust_llm::Error;
use rust_math::quant::Q4Matrix;
use rust_math::Rng;

const EPS: f64 = 1e-6;

fn config_json(hidden: usize) -> String {
    format!(
        r#"{{"architectures":["Qwen3ForCausalLM"],"model_type":"qwen3","hidden_act":"silu","attention_bias":false,
        "use_sliding_window":false,"rope_scaling":null,"vocab_size":264,"hidden_size":{hidden},"intermediate_size":64,
        "num_hidden_layers":2,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":8,"rms_norm_eps":{EPS},
        "rope_theta":10000.0,"tie_word_embeddings":false,"max_position_embeddings":256}}"#
    )
}

/// A random F32 model (hidden size 32 or 64) with the test tokenizer.
fn random_model(dir: &TempDir, name: &str, hidden: usize) -> PathBuf {
    let config = config_json(hidden);
    let c = Qwen3Config::from_json(&config).unwrap();
    let mut rng = Rng::new(7);
    let mut values = |n: usize, scale: f64| -> Vec<f32> { (0..n).map(|_| ((rng.next_f64() * 2.0 - 1.0) * scale) as f32).collect() };
    let (d, ff, q, kv) = (c.hidden_size, c.intermediate_size, c.num_heads * c.head_dim, c.num_kv_heads * c.head_dim);
    let mut tensors = vec![
        ("model.embed_tokens.weight".to_string(), vec![c.vocab_size, d], values(c.vocab_size * d, 1.0)),
        ("lm_head.weight".to_string(), vec![c.vocab_size, d], values(c.vocab_size * d, 0.3)),
        ("model.norm.weight".to_string(), vec![d], values(d, 1.0).iter().map(|v| 1.0 + v * 0.2).collect()),
    ];
    for l in 0..c.num_layers {
        let p = |s: &str| format!("model.layers.{l}.{s}");
        let norm = |v: Vec<f32>| v.iter().map(|x| 1.0 + x * 0.2).collect::<Vec<f32>>();
        tensors.push((p("input_layernorm.weight"), vec![d], norm(values(d, 1.0))));
        tensors.push((p("post_attention_layernorm.weight"), vec![d], norm(values(d, 1.0))));
        tensors.push((p("self_attn.q_norm.weight"), vec![c.head_dim], norm(values(c.head_dim, 1.0))));
        tensors.push((p("self_attn.k_norm.weight"), vec![c.head_dim], norm(values(c.head_dim, 1.0))));
        for (n, rows, cols) in [("self_attn.q_proj", q, d), ("self_attn.k_proj", kv, d), ("self_attn.v_proj", kv, d), ("self_attn.o_proj", d, q), ("mlp.gate_proj", ff, d), ("mlp.up_proj", ff, d), ("mlp.down_proj", d, ff)] {
            tensors.push((p(&format!("{n}.weight")), vec![rows, cols], values(rows * cols, 0.3)));
        }
    }
    let path = dir.join(name);
    let metadata = [("config.json".to_string(), config), ("tokenizer.json".to_string(), common::Spec::new().json())];
    write_f32(&path, &metadata, &tensors).unwrap();
    path
}

fn load(path: &Path) -> Qwen3 {
    Qwen3::load(&Rglm::open(path).unwrap()).unwrap()
}

const TOKENS: [u32; 12] = [5, 200, 17, 99, 3, 250, 120, 64, 7, 7, 31, 180];

#[test]
fn collects_statistics() {
    let dir = TempDir::new("calib-stats");
    let path = random_model(&dir, "m.rglm", 32);
    let m = load(&path);
    let c = m.config().clone();
    let mut stats = ActivationStats::new(&c);
    assert_eq!(stats.tokens(), 0);
    assert!(stats.mean_squares(0, MatrixInput::Down).iter().all(|&v| v == 0.0));
    // the logits are those of forward_all; windows add up
    let logits = m.forward_stats(&TOKENS[..8], &mut m.new_cache(), &mut stats).unwrap();
    assert_eq!(logits, m.forward_all(&TOKENS[..8], &mut m.new_cache()).unwrap());
    m.forward_stats(&TOKENS[8..], &mut m.new_cache(), &mut stats).unwrap();
    assert_eq!(stats.tokens(), TOKENS.len());
    for layer in 0..c.num_layers {
        for input in MatrixInput::ALL {
            let means = stats.mean_squares(layer, input);
            assert_eq!(means.len(), input.width(&c, layer));
            assert!(means.iter().all(|v| v.is_finite() && *v > 0.0), "{layer} {input:?}");
        }
    }
    // layer 0's attention input is RMSNorm(embedding) · weight, computed here in f64
    let file = Rglm::open(&path).unwrap();
    let (emb, w) = (file.read_f32("model.embed_tokens.weight").unwrap(), file.read_f32("model.layers.0.input_layernorm.weight").unwrap());
    let d = c.hidden_size;
    let mut expected = vec![0.0f64; d];
    for &t in &TOKENS {
        let row = &emb[t as usize * d..][..d];
        let rms = (row.iter().map(|&x| x as f64 * x as f64).sum::<f64>() / d as f64 + EPS).sqrt();
        for (e, (&x, &wi)) in expected.iter_mut().zip(row.iter().zip(&w)) {
            *e += (x as f64 / rms * wi as f64).powi(2) / TOKENS.len() as f64;
        }
    }
    for (got, want) in stats.mean_squares(0, MatrixInput::Attention).iter().zip(&expected) {
        assert!((*got as f64 - want).abs() <= 1e-5 * want.max(1.0), "{got} vs {want}");
    }
    // the inputs of the matrix kinds
    use MatrixInput::{Attention, Down, FeedForward, Output};
    let inputs = [Attention, Attention, Attention, Output, FeedForward, FeedForward, Down, Attention, Attention, Attention, Attention, Output];
    assert_eq!(MatrixKind::ALL.map(MatrixInput::of), inputs);
    assert_eq!(MatrixInput::ALL.map(MatrixInput::name), ["attention", "output", "feed_forward", "down"]);
    // statistics of another shape, and a failing forward pass, change nothing
    let mut other = ActivationStats::new(&Qwen3Config::from_json(&config_json(64)).unwrap());
    let r = m.forward_stats(&TOKENS, &mut m.new_cache(), &mut other);
    assert!(matches!(&r, Err(Error::Config(e)) if e.contains("another shape")), "{r:?}");
    let before = stats.clone();
    assert!(m.forward_stats(&[999], &mut m.new_cache(), &mut stats).is_err());
    assert_eq!(stats, before);
}

#[test]
fn saves_and_loads_statistics() {
    let dir = TempDir::new("calib-save");
    let path = random_model(&dir, "m.rglm", 32);
    let m = load(&path);
    let c = m.config().clone();
    let mut stats = ActivationStats::new(&c);
    let file = dir.join("s.rglm");
    let m_ = stats.save(&file, "{}").unwrap_err();
    assert!(matches!(m_, Error::Config(e) if e.contains("no tokens")));
    m.forward_stats(&TOKENS, &mut m.new_cache(), &mut stats).unwrap();
    stats.save(&file, &config_json(32)).unwrap();
    let back = ActivationStats::load(&file, &c).unwrap();
    assert_eq!(back.tokens(), TOKENS.len());
    for layer in 0..c.num_layers {
        for input in MatrixInput::ALL {
            assert_eq!(back.mean_squares(layer, input), stats.mean_squares(layer, input));
        }
    }
    // another model's shape
    let c64 = Qwen3Config::from_json(&config_json(64)).unwrap();
    assert!(matches!(ActivationStats::load(&file, &c64), Err(Error::Config(e)) if e.contains("does not fit")));
    // not a statistics file, bad token counts, bad values, missing tensors
    assert!(matches!(ActivationStats::load(&path, &c), Err(Error::Format(e)) if e.contains("no calibration.json")));
    let write = |meta: &str, tensors: Vec<(String, Vec<usize>, Vec<f32>)>| {
        let f = dir.join("bad.rglm");
        write_f32(&f, &[("calibration.json".to_string(), meta.to_string())], &tensors).unwrap();
        ActivationStats::load(&f, &c)
    };
    let full = |bad: Option<f32>| -> Vec<(String, Vec<usize>, Vec<f32>)> {
        let mut v = Vec::new();
        for layer in 0..c.num_layers {
            for input in MatrixInput::ALL {
                let mut means = vec![1.0; input.width(&c, layer)];
                if layer == 1 && input == MatrixInput::Down {
                    if let Some(b) = bad {
                        means[3] = b;
                    }
                }
                v.push((format!("layers.{layer}.{}", input.name()), vec![means.len()], means));
            }
        }
        v
    };
    for meta in [r#"{"tokens":0}"#, r#"{"tokens":-1}"#, r#"{}"#, "nonsense"] {
        assert!(matches!(write(meta, full(None)), Err(Error::Format(e)) if e.contains("positive token count")), "{meta}");
    }
    assert!(write(r#"{"tokens":4}"#, full(None)).is_ok());
    for bad in [-1.0, f32::NAN] {
        assert!(matches!(write(r#"{"tokens":4}"#, full(Some(bad))), Err(Error::Format(e)) if e.contains("layers.1.down holds")), "{bad}");
    }
    let mut renamed = full(None);
    renamed[0].0 = "layers.0.attn".into();
    assert!(matches!(write(r#"{"tokens":4}"#, renamed), Err(Error::Config(e)) if e.contains("layers.0.attention is missing")));
    let mut fewer = full(None);
    fewer.pop();
    assert!(matches!(write(r#"{"tokens":4}"#, fewer), Err(Error::Config(e)) if e.contains("another shape")));
}

/// `Σ_rows Σ_c weight[c] (w − ŵ)²` of a stored Q4 tensor against the original values.
fn weighted_error(original: &[f32], file: &Rglm, name: &str, weights: &[f32]) -> f64 {
    let t = file.get(name).unwrap();
    assert_eq!(t.dtype, StoredDType::Q4, "{name}");
    let back = file.read_f32(name).unwrap();
    original.iter().zip(&back).enumerate().map(|(i, (&a, &b))| weights[i % weights.len()] as f64 * (a as f64 - b as f64).powi(2)).sum()
}

#[test]
fn quantizes_with_and_without_statistics() {
    let dir = TempDir::new("calib-quant");
    let path = random_model(&dir, "m.rglm", 32);
    let m = load(&path);
    let c = m.config().clone();
    let mut stats = ActivationStats::new(&c);
    m.forward_stats(&TOKENS, &mut m.new_cache(), &mut stats).unwrap();
    let source = Rglm::open(&path).unwrap();
    let sel = Selection::parse("all:1,down").unwrap();
    let (plain, calibrated) = (dir.join("plain.rglm"), dir.join("calibrated.rglm"));
    let r = quantize(&source, &c, None, &sel, &plain).unwrap();
    assert_eq!((r.tensors, r.taken), (source.tensors().len(), 8));
    quantize(&source, &c, Some(&stats), &sel, &calibrated).unwrap();
    let (plain, calibrated) = (Rglm::open(&plain).unwrap(), Rglm::open(&calibrated).unwrap());
    let mut total = (0.0, 0.0);
    for t in source.tensors() {
        if !sel.contains(&t.name) {
            // copied as stored
            assert_eq!(plain.read_bytes(&t.name).unwrap(), source.read_bytes(&t.name).unwrap());
            assert_eq!(calibrated.get(&t.name).unwrap().dtype, t.dtype);
            continue;
        }
        let values = source.read_f32(&t.name).unwrap();
        let (rows, cols) = (t.shape[0], t.shape[1]);
        // plain: exactly Q4_0 of the stored values
        let q = Q4Matrix::quantize(&values, rows, cols).unwrap();
        let mut row = vec![0.0; cols];
        let back = plain.read_f32(&t.name).unwrap();
        for r in 0..rows {
            q.dequantize_row(r, &mut row).unwrap();
            assert_eq!(&back[r * cols..][..cols], &row[..], "{}", t.name);
        }
        // calibrated: a smaller error weighted by the statistics
        let (layer, target) = rust_llm::mix::layer_matrix(&t.name).unwrap();
        let means = stats.mean_squares(layer, MatrixInput::of(target));
        let floor = WEIGHT_FLOOR * means.iter().sum::<f32>() / means.len() as f32;
        let w: Vec<f32> = means.iter().map(|m| m + floor).collect();
        let (p, k) = (weighted_error(&values, &plain, &t.name, &w), weighted_error(&values, &calibrated, &t.name, &w));
        assert!(k <= p * (1.0 + 1e-6), "{}: {k} > {p}", t.name);
        total = (total.0 + p, total.1 + k);
    }
    assert!(total.1 < total.0, "{total:?}");
    // the result runs
    let q = Qwen3::load(&calibrated).unwrap();
    let logits = q.forward(&TOKENS, &mut q.new_cache()).unwrap();
    assert!(logits.iter().all(|v| v.is_finite()));
}

#[test]
fn quantize_errors() {
    let dir = TempDir::new("calib-errors");
    let path = random_model(&dir, "m.rglm", 32);
    let source = Rglm::open(&path).unwrap();
    let c = Qwen3Config::from_json(source.meta("config.json").unwrap()).unwrap();
    let out = dir.join("o.rglm");
    let err = |r: rust_llm::Result<_>| match r {
        Err(Error::Config(m)) => m,
        other => panic!("{other:?}"),
    };
    assert_eq!(err(quantize(&source, &c, None, &Selection::parse("q:5").unwrap(), &out)), "the selection q:5 matches no matrix");
    let c64 = Qwen3Config::from_json(&config_json(64)).unwrap();
    let other = ActivationStats::new(&c64);
    assert!(err(quantize(&source, &c, Some(&other), &Selection::parse("q").unwrap(), &out)).contains("another shape"));
    // statistics of the right shape for a model whose matrix does not fit them
    let wide = random_model(&dir, "w.rglm", 64);
    assert!(err(quantize(&Rglm::open(&wide).unwrap(), &c, Some(&ActivationStats::new(&c)), &Selection::parse("q").unwrap(), &out)).contains("does not fit"));
    // already Q4
    quantize(&source, &c, None, &Selection::parse("up").unwrap(), &out).unwrap();
    let again = dir.join("again.rglm");
    assert!(err(quantize(&Rglm::open(&out).unwrap(), &c, None, &Selection::parse("up").unwrap(), &again)).contains("already Q4"));
    assert!(!again.exists() && !dir.join("again.rglm.tmp").exists());
}

#[test]
fn calibrate_and_quantize_commands() {
    let args = |s: &str| s.split_whitespace().map(String::from).collect::<Vec<_>>();
    let config_error = |s: &str| match parse(&args(s)) {
        Err(Error::Config(m)) => m,
        other => panic!("{s}: {other:?}"),
    };
    use rust_llm::cli::Command;
    assert_eq!(
        parse(&args("calibrate --model m --file t --output s")).unwrap(),
        Command::Calibrate { model: "m".into(), file: "t".into(), output: "s".into(), context: 512, max_tokens: None, threads: rust_math::parallel::DEFAULT_THREADS }
    );
    assert_eq!(
        parse(&args("calibrate --model m --file t --output s --context 64 --max-tokens 100 --threads 4")).unwrap(),
        Command::Calibrate { model: "m".into(), file: "t".into(), output: "s".into(), context: 64, max_tokens: Some(100), threads: 4 }
    );
    assert_eq!(
        parse(&args("quantize --model m --q4 all:4-23 --stats s --output o")).unwrap(),
        Command::Quantize { model: "m".into(), q4: Selection::parse("all:4-23").unwrap(), stats: Some("s".into()), output: "o".into() }
    );
    for (cmd, needle) in [
        ("calibrate --file t --output s", "calibrate needs --model"),
        ("calibrate --model m --output s", "calibrate needs --file"),
        ("calibrate --model m --file t", "calibrate needs --output"),
        ("calibrate --model m --file t --output s --context 0", "at least 1"),
        ("calibrate --model m --file t --output s --max-tokens 0", "at least 1"),
        ("calibrate --model m --file t --output s --context x", "whole number"),
        ("calibrate --model m --fast", "unknown flag"),
        ("calibrate --model", "needs a value"),
        ("quantize --q4 up --output o", "quantize needs --model"),
        ("quantize --model m --output o", "quantize needs --q4"),
        ("quantize --model m --q4 up", "quantize needs --output"),
        ("quantize --model m --q4 upp --output o", "unknown kind"),
        ("quantize --model m --fast", "unknown flag"),
        ("quantize --model", "needs a value"),
    ] {
        assert!(config_error(cmd).contains(needle), "{cmd}");
    }
    // end to end: calibrate on a text, then quantise with and without the statistics
    let dir = TempDir::new("calib-cli");
    let model = random_model(&dir, "m.rglm", 32);
    let text = dir.join("t.txt");
    std::fs::write(&text, "hello world, hello aa ".repeat(20)).unwrap();
    let stats = dir.join("s.rglm");
    let go = |s: String| -> rust_llm::Result<String> {
        let mut out = Vec::new();
        run(parse(&args(&s))?, &mut out)?;
        Ok(String::from_utf8(out).unwrap())
    };
    let log = go(format!("calibrate --model {} --file {} --output {} --context 16 --max-tokens 40", model.display(), text.display(), stats.display())).unwrap();
    assert!(log.starts_with("16 of 40 tokens\n32 of 40 tokens\n40 of 40 tokens\nwrote "), "{log}");
    assert_eq!(ActivationStats::load(&stats, &Qwen3Config::from_json(&config_json(32)).unwrap()).unwrap().tokens(), 40);
    let q = dir.join("q.rglm");
    let log = go(format!("quantize --model {} --q4 gate,up --stats {} --output {}", model.display(), stats.display(), q.display())).unwrap();
    assert!(log.contains("4 re-quantised to Q4 (calibrated)"), "{log}");
    let log = go(format!("quantize --model {} --q4 gate,up --output {}", model.display(), q.display())).unwrap();
    assert!(log.contains("4 re-quantised to Q4 (plain)"), "{log}");
    std::fs::write(&text, "").unwrap();
    let r = go(format!("calibrate --model {} --file {} --output {}", model.display(), text.display(), stats.display()));
    assert!(matches!(&r, Err(Error::Config(e)) if e.contains("empty")), "{r:?}");
}

/// The Qwen3.5 hybrid (tests/fixtures/qwen35_tiny): DeltaNet layers record their inputs too,
/// and their matrices are re-quantised by the statistics.
#[test]
fn calibrates_the_hybrid() {
    use rust_llm::checkpoint::Checkpoint;
    use rust_llm::convert::{convert, Options, Target};
    use rust_llm::qwen3::LayerKind;
    let dir = TempDir::new("calib-qwen35");
    let path = dir.join("tiny.rglm");
    let config = include_str!("fixtures/qwen35_tiny/config.json");
    let options = Options { target: Target::Keep, metadata: vec![("config.json".into(), config.into())], skip_prefixes: vec!["model.visual.".into()], ..Options::default() };
    convert(&Checkpoint::open(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/qwen35_tiny")).unwrap(), &path, &options).unwrap();
    let m = load(&path);
    let c = m.config().clone();
    assert_eq!(c.layer_kinds[0], LayerKind::DeltaNet);
    assert_eq!(c.layer_kinds[2], LayerKind::Attention);
    let mut stats = ActivationStats::new(&c);
    let logits = m.forward_stats(&TOKENS, &mut m.new_cache(), &mut stats).unwrap();
    assert_eq!(logits, m.forward_all(&TOKENS, &mut m.new_cache()).unwrap());
    // DeltaNet's output is value heads × value dim wide, attention's heads × head dim
    assert_eq!((MatrixInput::Output.width(&c, 0), MatrixInput::Output.width(&c, 2)), (4 * 8, 4 * 16));
    for layer in 0..c.num_layers {
        for input in MatrixInput::ALL {
            let means = stats.mean_squares(layer, input);
            assert_eq!(means.len(), input.width(&c, layer));
            assert!(means.iter().all(|v| v.is_finite() && *v > 0.0), "{layer} {input:?}");
        }
    }
    // layer 0's DeltaNet input is RMSNorm(embedding) · (1 + weight), computed here in f64
    let file = Rglm::open(&path).unwrap();
    let emb = file.read_f32("model.language_model.embed_tokens.weight").unwrap();
    let w = file.read_f32("model.language_model.layers.0.input_layernorm.weight").unwrap();
    let d = c.hidden_size;
    let mut expected = vec![0.0f64; d];
    for &t in &TOKENS {
        let row = &emb[t as usize * d..][..d];
        let rms = (row.iter().map(|&x| x as f64 * x as f64).sum::<f64>() / d as f64 + 1e-6).sqrt();
        for (e, (&x, &wi)) in expected.iter_mut().zip(row.iter().zip(&w)) {
            *e += (x as f64 / rms * (1.0 + wi as f64)).powi(2) / TOKENS.len() as f64;
        }
    }
    for (got, want) in stats.mean_squares(0, MatrixInput::Attention).iter().zip(&expected) {
        assert!((*got as f64 - want).abs() <= 1e-5 * want.max(1.0), "{got} vs {want}");
    }
    // saved and loaded with the per-layer widths
    let saved = dir.join("s.rglm");
    stats.save(&saved, config).unwrap();
    let back = ActivationStats::load(&saved, &c).unwrap();
    for layer in 0..c.num_layers {
        for input in MatrixInput::ALL {
            assert_eq!(back.mean_squares(layer, input), stats.mean_squares(layer, input));
        }
    }
    // DeltaNet and attention matrices, calibrated: a smaller weighted error than plain Q4
    let sel = Selection::parse("qkv,z,b,a,out,q,o").unwrap();
    let (plain, calibrated) = (dir.join("plain.rglm"), dir.join("calibrated.rglm"));
    let r = quantize(&file, &c, None, &sel, &plain).unwrap();
    assert_eq!(r.taken, 3 * 5 + 2);
    quantize(&file, &c, Some(&stats), &sel, &calibrated).unwrap();
    let (plain, calibrated) = (Rglm::open(&plain).unwrap(), Rglm::open(&calibrated).unwrap());
    let mut total = (0.0, 0.0);
    for t in file.tensors().iter().filter(|t| sel.contains(&t.name)) {
        let (layer, kind) = rust_llm::mix::layer_matrix(&t.name).unwrap();
        let means = stats.mean_squares(layer, MatrixInput::of(kind));
        let floor = WEIGHT_FLOOR * means.iter().sum::<f32>() / means.len() as f32;
        let w: Vec<f32> = means.iter().map(|m| m + floor).collect();
        let values = file.read_f32(&t.name).unwrap();
        let (p, k) = (weighted_error(&values, &plain, &t.name, &w), weighted_error(&values, &calibrated, &t.name, &w));
        assert!(k <= p * (1.0 + 1e-6), "{}: {k} > {p}", t.name);
        total = (total.0 + p, total.1 + k);
    }
    assert!(total.1 < total.0, "{total:?}");
    let q = Qwen3::load(&calibrated).unwrap();
    assert!(q.forward(&TOKENS, &mut q.new_cache()).unwrap().iter().all(|v| v.is_finite()));
}
