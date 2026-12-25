//! The Qwen3.5 hybrid on a tiny random checkpoint (tests/fixtures/qwen35_tiny, from
//! gen_qwen35_tiny.py: DeltaNet and gated-attention layers, partial RoPE, "text_config")
//! against the f64 numpy reference, plus the DeltaNet cache and configuration cases.

mod common;

use common::TempDir;
use rust_gpt::dataset::json::{self, Json};
use rust_llm::checkpoint::Checkpoint;
use rust_llm::convert::{convert, Options, Target};
use rust_llm::qwen3::{Architecture, DeltaNetConfig, LayerKind, Qwen3, Qwen3Config};
use rust_llm::rglm::Rglm;
use rust_llm::Error;

const TINY: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/qwen35_tiny");
const EXPECTED: &str = include_str!("fixtures/qwen35_tiny/expected.json");
const CONFIG: &str = include_str!("fixtures/qwen35_tiny/config.json");

fn floats(v: &Json) -> Vec<f64> {
    v.as_array().unwrap().iter().map(|x| x.as_f64().unwrap()).collect()
}

fn convert_tiny(dir: &TempDir, target: Target, config: &str) -> std::path::PathBuf {
    let out = dir.join("tiny.rglm");
    let metadata = vec![("config.json".to_string(), config.to_string())];
    let options = Options { target, metadata, skip_prefixes: vec!["model.visual.".into()], ..Options::default() };
    let report = convert(&Checkpoint::open(TINY).unwrap(), &out, &options).unwrap();
    assert_eq!(report.skipped, 1);
    out
}

fn tiny(dir: &TempDir, target: Target) -> Qwen3 {
    Qwen3::load(&Rglm::open(convert_tiny(dir, target, CONFIG)).unwrap()).unwrap()
}

fn max_gap(got: &[f32], want: &[f64]) -> f64 {
    assert_eq!(got.len(), want.len());
    got.iter().zip(want).map(|(&g, &w)| (f64::from(g) - w).abs()).fold(0.0, f64::max)
}

fn prompt() -> Vec<u32> {
    let expected = json::parse(EXPECTED).unwrap();
    expected.get("prompt").unwrap().as_array().unwrap().iter().map(|v| v.as_usize().unwrap() as u32).collect()
}

fn want(key: &str) -> Vec<f64> {
    floats(json::parse(EXPECTED).unwrap().get(key).unwrap())
}

const TOLERANCE: f64 = 5e-5;

#[test]
fn matches_the_reference() {
    let prompt = prompt();
    let (want, want_prefix) = (want("logits"), want("prefix_logits"));
    for target in [Target::Keep, Target::F32] {
        let dir = TempDir::new("qwen35-tiny");
        let model = tiny(&dir, target);
        let c = model.config();
        assert_eq!((c.architecture, c.head_dim, c.rotary_dim, c.tie_word_embeddings), (Architecture::Qwen35, 16, 4, true));
        let logits = model.forward(&prompt, &mut model.new_cache()).unwrap();
        assert!(max_gap(&logits, &want) < TOLERANCE, "{target:?}: {}", max_gap(&logits, &want));
        // a prefix, then one token at a time (the convolution and the state carry over)
        let mut cache = model.new_cache();
        assert!(max_gap(&model.forward(&prompt[..5], &mut cache).unwrap(), &want_prefix) < TOLERANCE);
        let mut last = Vec::new();
        for &t in &prompt[5..] {
            last = model.forward(&[t], &mut cache).unwrap();
        }
        assert!(max_gap(&last, &want) < TOLERANCE, "incremental {target:?}: {}", max_gap(&last, &want));
        // uneven pieces
        let mut cache = model.new_cache();
        for piece in [&prompt[..1], &prompt[1..3], &prompt[3..30], &prompt[30..]] {
            last = model.forward(piece, &mut cache).unwrap();
        }
        assert!(max_gap(&last, &want) < TOLERANCE, "pieces {target:?}");
        // every position: the last row is the same
        let all = model.forward_all(&prompt, &mut model.new_cache()).unwrap();
        assert_eq!(all.len(), prompt.len() * c.vocab_size);
        assert!(max_gap(&all[(prompt.len() - 1) * c.vocab_size..], &want) < TOLERANCE);
    }
}

#[test]
fn quantised_generation_agrees_with_quantised_prefill() {
    // Random tiny weights amplify Q8 rounding (the logits move by several units, as Llama's
    // tiny model does by 0.7), so the quantised model is checked against itself: one token at
    // a time uses Q8 matrix–vector products with 8-bit activations, a prompt uses GEMM.
    let dir = TempDir::new("qwen35-q8");
    let model = tiny(&dir, Target::Q8);
    let prompt = prompt();
    let all = model.forward(&prompt, &mut model.new_cache()).unwrap();
    let mut cache = model.new_cache();
    let mut last = Vec::new();
    for &t in &prompt {
        last = model.forward(&[t], &mut cache).unwrap();
    }
    let gap = max_gap(&last, &all.iter().map(|&v| f64::from(v)).collect::<Vec<_>>());
    eprintln!("Q8 one-by-one vs prompt: {gap}");
    assert!(gap < 1.0, "{gap}");
}

/// A limited output vocabulary (`--vocab`) on the hybrid: kept ids as before, others −∞.
#[test]
fn output_vocabulary() {
    let prompt = prompt();
    for target in [Target::F32, Target::Q8] {
        let dir = TempDir::new("qwen35-vocab");
        let mut model = tiny(&dir, target);
        let v = model.config().vocab_size;
        let kept: Vec<u32> = vec![0, 3, 17, (v / 2) as u32, (v - 1) as u32];
        let full = model.forward_all(&prompt, &mut model.new_cache()).unwrap();
        let mut cache = model.new_cache();
        model.forward(&prompt[..10], &mut cache).unwrap();
        let full_step = model.forward(&prompt[10..11], &mut cache).unwrap();

        model.set_output_vocab(Some(&kept)).unwrap();
        let limited = model.forward_all(&prompt, &mut model.new_cache()).unwrap();
        for (row_f, row_l) in full.chunks_exact(v).zip(limited.chunks_exact(v)) {
            for (id, (&f, &l)) in row_f.iter().zip(row_l).enumerate() {
                if kept.contains(&(id as u32)) {
                    assert!((f - l).abs() <= 1e-5 * f.abs().max(1.0), "{target:?} {id}: {f} vs {l}");
                } else {
                    assert_eq!(l, f32::NEG_INFINITY, "{target:?} {id}");
                }
            }
        }
        let mut cache = model.new_cache();
        model.forward(&prompt[..10], &mut cache).unwrap();
        let step = model.forward(&prompt[10..11], &mut cache).unwrap();
        for &id in &kept {
            assert_eq!(step[id as usize].to_bits(), full_step[id as usize].to_bits(), "{target:?}: one token is exact");
        }
        model.set_output_vocab(None).unwrap();
        assert_eq!(model.forward_all(&prompt, &mut model.new_cache()).unwrap(), full);
    }
}

#[test]
fn truncate_goes_back_to_a_saved_state() {
    let dir = TempDir::new("qwen35-truncate");
    let model = tiny(&dir, Target::F32);
    let prompt = prompt();
    let fresh = model.forward(&prompt[..40], &mut model.new_cache()).unwrap();

    let mut cache = model.new_cache();
    model.forward(&prompt[..20], &mut cache).unwrap(); // saved at 20
    for &t in &prompt[20..25] {
        model.forward(&[t], &mut cache).unwrap(); // single tokens: nothing saved
    }
    assert_eq!(cache.len(), 25);
    assert_eq!(cache.truncate(30), 25, "nothing to cut");
    assert_eq!(cache.truncate(23), 20, "back to the state after the prompt");
    assert_eq!(cache.len(), 20);
    let again = model.forward(&prompt[20..40], &mut cache).unwrap();
    assert_eq!(again, fresh, "recomputed from the saved state, bit for bit");

    // only the last two multi-token calls are kept; earlier positions restart from 0
    let mut cache = model.new_cache();
    for range in [0..5, 5..10, 10..15] {
        model.forward(&prompt[range], &mut cache).unwrap();
    }
    assert_eq!(cache.truncate(12), 10);
    assert_eq!(cache.truncate(7), 0, "the state at 5 was dropped");
    assert!(cache.is_empty());
    assert_eq!(model.forward(&prompt[..40], &mut cache).unwrap(), fresh);

    cache.clear();
    assert_eq!(model.forward(&prompt[..40], &mut cache).unwrap(), fresh);
}

#[test]
fn attention_caches_truncate_exactly() {
    // Qwen3 has no DeltaNet state: truncate keeps exactly what is asked.
    let dir = TempDir::new("qwen3-truncate");
    let out = dir.join("q3.rglm");
    let metadata = vec![("config.json".to_string(), include_str!("fixtures/qwen3_tiny/config.json").to_string())];
    let src = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/qwen3_tiny");
    convert(&Checkpoint::open(src).unwrap(), &out, &Options { metadata, ..Options::default() }).unwrap();
    let model = Qwen3::load(&Rglm::open(&out).unwrap()).unwrap();
    let mut cache = model.new_cache();
    model.forward(&[1, 2, 3, 4, 5, 6], &mut cache).unwrap();
    assert_eq!(cache.truncate(4), 4);
    assert_eq!(cache.len(), 4);
}

#[test]
fn configuration() {
    let c = Qwen3Config::from_json(CONFIG).unwrap();
    use LayerKind::{Attention, DeltaNet};
    assert_eq!(c.layer_kinds, [DeltaNet, DeltaNet, Attention, DeltaNet]);
    assert_eq!(c.delta_net, Some(DeltaNetConfig { key_heads: 2, value_heads: 4, key_dim: 8, value_dim: 8, conv_kernel: 4 }));
    assert_eq!((c.rope_theta, c.rotary_dim, c.inv_freq().len()), (10000.0, 4, 2));
    assert_eq!(c.tensor_prefix(), "model.language_model.");
    // a text-only config (model_type qwen3_5_text at the top) is the same model
    let text = json::parse(CONFIG).unwrap().get("text_config").unwrap().to_string();
    assert_eq!(Qwen3Config::from_json(&text).unwrap(), c);

    let edit = |key: &str, value: &str| -> String {
        let mut root = json::parse(CONFIG).unwrap();
        let Json::Object(outer) = &mut root else { panic!() };
        let (_, Json::Object(fields)) = outer.iter_mut().find(|(k, _)| k == "text_config").unwrap() else { panic!() };
        let parsed = json::parse(value).unwrap();
        match fields.iter_mut().find(|(k, _)| k == key) {
            Some((_, v)) => *v = parsed,
            None => fields.push((key.to_string(), parsed)),
        }
        root.to_string()
    };
    let rope = |inner: &str| edit("rope_parameters", &format!("{{\"rope_theta\": 10000.0, {inner}}}"));
    assert_eq!(Qwen3Config::from_json(&rope("\"partial_rotary_factor\": 1.0")).unwrap().rotary_dim, 16);
    assert_eq!(Qwen3Config::from_json(&rope("\"partial_rotary_factor\": 0.3")).unwrap().rotary_dim, 4, "int(4.8)");
    let config_errors = [
        (edit("layer_types", "[\"linear_attention\"]"), "4 layers"),
        (edit("layer_types", "[\"linear_attention\",\"sliding_attention\",\"full_attention\",\"linear_attention\"]"), "layer type"),
        (edit("linear_num_value_heads", "3"), "multiple"),
        (edit("mlp_only_layers", "[1]"), "mlp_only_layers"),
        (edit("attn_output_gate", "false"), "attn_output_gate"),
        (rope("\"rope_type\": \"yarn\""), "rope_parameters"),
        (rope("\"partial_rotary_factor\": 0.0625"), "even"),
    ];
    for (text, needle) in &config_errors {
        match Qwen3Config::from_json(text) {
            Err(Error::Config(m)) => assert!(m.contains(needle), "{m:?} lacks {needle:?}"),
            other => panic!("{needle}: {other:?}"),
        }
    }
    let format_errors = [
        (CONFIG.replace("\"text_config\"", "\"text_cfg\""), "text_config"),
        (edit("layer_types", "null"), "layer_types"),
        (edit("rope_parameters", "null"), "rope_parameters"),
        (edit("rope_parameters", "{\"partial_rotary_factor\": 0.25}"), "rope_theta"),
        (rope("\"partial_rotary_factor\": 1.5"), "partial_rotary_factor"),
        (edit("linear_conv_kernel_dim", "0"), "linear_conv_kernel_dim"),
    ];
    for (text, needle) in &format_errors {
        match Qwen3Config::from_json(text) {
            Err(Error::Format(m)) => assert!(m.contains(needle), "{m:?} lacks {needle:?}"),
            other => panic!("{needle}: {other:?}"),
        }
    }
}

#[test]
fn missing_and_misshapen_tensors() {
    let dir = TempDir::new("qwen35-bad");
    // a wrong convolution width in config.json no longer fits the stored taps
    let path = convert_tiny(&dir, Target::Keep, &CONFIG.replace("\"linear_conv_kernel_dim\": 4", "\"linear_conv_kernel_dim\": 3"));
    match Qwen3::load(&Rglm::open(&path).unwrap()) {
        Err(Error::Format(m)) => assert!(m.contains("conv1d"), "{m}"),
        other => panic!("{other:?}"),
    }
    // one layer type swapped: its tensors are missing
    let swapped = CONFIG.replacen("\"full_attention\"", "\"linear_attention\"", 1);
    let dir = TempDir::new("qwen35-swapped");
    match Qwen3::load(&Rglm::open(convert_tiny(&dir, Target::Keep, &swapped)).unwrap()) {
        Err(Error::Config(m)) => assert!(m.contains("missing tensor model.language_model.layers.2.linear_attn"), "{m}"),
        other => panic!("{other:?}"),
    }
}

#[test]
fn cache_of_another_model_is_refused() {
    let dir = TempDir::new("qwen35-other-cache");
    let model = tiny(&dir, Target::Keep);
    let flat = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/llama_tiny");
    let out = dir.join("llama.rglm");
    let metadata = vec![("config.json".to_string(), include_str!("fixtures/llama_tiny/config.json").to_string())];
    convert(&Checkpoint::open(flat).unwrap(), &out, &Options { metadata, ..Options::default() }).unwrap();
    let llama = Qwen3::load(&Rglm::open(&out).unwrap()).unwrap();
    // llama_tiny has 2 layers, this model 4: build a 4-layer attention-only cache by config
    let mut wrong = llama.new_cache();
    assert!(model.forward(&[1], &mut wrong).is_err());
    let mut ours = model.new_cache();
    assert!(llama.forward(&[1], &mut ours).is_err());
}


/// The DeltaNet recurrence runs one value head per task: the logits of a prompt and of the
/// tokens after it have the same bits for any thread count.
#[test]
fn delta_net_bits_do_not_depend_on_threads() {
    let dir = TempDir::new("qwen35-threads");
    let model = tiny(&dir, Target::F32);
    let run = |threads: usize| -> Vec<u32> {
        rust_math::parallel::set_num_threads(threads);
        let mut cache = model.new_cache();
        let mut bits: Vec<u32> = model.forward(&prompt(), &mut cache).unwrap().iter().map(|v| v.to_bits()).collect();
        for t in [3u32, 7, 11] {
            bits.extend(model.forward(&[t], &mut cache).unwrap().iter().map(|v| v.to_bits()));
        }
        bits
    };
    let one = run(1);
    let four = run(4);
    rust_math::parallel::set_num_threads(rust_math::parallel::DEFAULT_THREADS);
    assert_eq!(one, four);
    if std::env::var("DELTA_FINGERPRINT").is_ok() {
        let h = one.iter().fold(0xcbf29ce484222325u64, |h, &b| (h ^ u64::from(b)).wrapping_mul(0x100000001b3));
        eprintln!("fingerprint {h:016x} ({} logits)", one.len());
    }
}
