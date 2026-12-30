//! The Qwen3 model on a tiny random checkpoint (tests/fixtures/qwen3_tiny, from
//! gen_qwen3_tiny.py) against the f64 numpy reference, plus configuration and error cases.

mod common;

use common::TempDir;
use rust_gpt::dataset::json::{self, Json};
use rust_llm::checkpoint::Checkpoint;
use rust_llm::convert::{convert, Options, Target};
use rust_llm::qwen3::{dot, Matrix, Qwen3, Qwen3Config};
use rust_llm::rglm::Rglm;
use rust_llm::Error;

const TINY: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/qwen3_tiny");
const EXPECTED: &str = include_str!("fixtures/qwen3_tiny/expected.json");
const CONFIG: &str = include_str!("fixtures/qwen3_tiny/config.json");

fn floats(v: &Json) -> Vec<f64> {
    v.as_array().unwrap().iter().map(|x| x.as_f64().unwrap()).collect()
}

/// The tiny model converted to `.rglm` with `target`, in `dir`.
fn tiny(dir: &TempDir, target: Target) -> Qwen3 {
    let out = dir.join("tiny.rglm");
    let metadata = vec![("config.json".to_string(), CONFIG.to_string())];
    convert(&Checkpoint::open(TINY).unwrap(), &out, &Options { target, metadata, ..Options::default() }).unwrap();
    Qwen3::load(&Rglm::open(&out).unwrap()).unwrap()
}

fn max_gap(got: &[f32], want: &[f64]) -> f64 {
    assert_eq!(got.len(), want.len());
    got.iter().zip(want).map(|(&g, &w)| (f64::from(g) - w).abs()).fold(0.0, f64::max)
}

#[test]
fn matches_the_reference_for_bf16_and_f32_weights() {
    let expected = json::parse(EXPECTED).unwrap();
    let prompt: Vec<u32> = expected.get("prompt").unwrap().as_array().unwrap().iter().map(|v| v.as_usize().unwrap() as u32).collect();
    let want = floats(expected.get("logits").unwrap());
    let want_prefix = floats(expected.get("prefix_logits").unwrap());
    for target in [Target::Keep, Target::F32] {
        let dir = TempDir::new("qwen3-tiny");
        let model = tiny(&dir, target);
        assert_eq!(model.config().num_kv_heads, 2);
        assert!(!model.config().tie_word_embeddings);
        // whole prompt
        let mut cache = model.new_cache();
        let logits = model.forward(&prompt, &mut cache).unwrap();
        assert!(max_gap(&logits, &want) < 1e-5, "{target:?}: {}", max_gap(&logits, &want));
        assert_eq!((cache.len(), cache.is_empty()), (7, false));
        // prefix, then the rest in two uneven steps
        let mut cache = model.new_cache();
        assert!(cache.is_empty());
        let prefix = model.forward(&prompt[..3], &mut cache).unwrap();
        assert!(max_gap(&prefix, &want_prefix) < 1e-5);
        model.forward(&prompt[3..4], &mut cache).unwrap();
        let rest = model.forward(&prompt[4..], &mut cache).unwrap();
        assert!(max_gap(&rest, &want) < 1e-5, "incremental");
        cache.clear();
        assert!(cache.is_empty());
        let again = model.forward(&prompt, &mut cache).unwrap();
        assert_eq!(again, logits, "a cleared cache starts over");
    }
}

#[test]
fn quantized_weights_stay_close() {
    // o_proj ([16, 32]) is the tiny model's one matrix with a multiple-of-32 width, so it
    // is quantised; the rest stays f32.
    let expected = json::parse(EXPECTED).unwrap();
    let prompt: Vec<u32> = expected.get("prompt").unwrap().as_array().unwrap().iter().map(|v| v.as_usize().unwrap() as u32).collect();
    let want = floats(expected.get("logits").unwrap());
    for (target, tolerance) in [(Target::Q8, 0.05), (Target::Q4, 0.5)] {
        let dir = TempDir::new("qwen3-quant");
        let model = tiny(&dir, target);
        let mut cache = model.new_cache();
        let batched = model.forward(&prompt, &mut cache).unwrap();
        let gap = max_gap(&batched, &want);
        assert!(gap < tolerance, "{target:?}: {gap}");
        assert!(gap > 0.0, "{target:?}: quantisation changes the result");
        // token by token uses 8-bit activations; still close
        let mut cache = model.new_cache();
        let mut last = Vec::new();
        for &t in &prompt {
            last = model.forward(&[t], &mut cache).unwrap();
        }
        assert!(max_gap(&last, &want) < tolerance, "{target:?} incremental");
    }
}

#[test]
fn forward_all_and_threads() {
    let expected = json::parse(EXPECTED).unwrap();
    let prompt: Vec<u32> = expected.get("prompt").unwrap().as_array().unwrap().iter().map(|v| v.as_usize().unwrap() as u32).collect();
    let dir = TempDir::new("qwen3-all");
    let model = tiny(&dir, Target::Keep);
    let all = model.forward_all(&prompt, &mut model.new_cache()).unwrap();
    let v = model.config().vocab_size;
    assert_eq!(all.len(), prompt.len() * v);
    assert!(max_gap(&all[(prompt.len() - 1) * v..], &floats(expected.get("logits").unwrap())) < 1e-5);
    assert!(max_gap(&all[2 * v..3 * v], &floats(expected.get("prefix_logits").unwrap())) < 1e-5);
    // the same bits for any thread count
    let single = model.forward(&prompt, &mut model.new_cache()).unwrap();
    rust_math::parallel::set_num_threads(4);
    let four = model.forward(&prompt, &mut model.new_cache()).unwrap();
    let mut cache = model.new_cache();
    model.forward(&prompt[..6], &mut cache).unwrap();
    let step = model.forward(&prompt[6..], &mut cache).unwrap();
    rust_math::parallel::set_num_threads(1);
    assert_eq!(single, four);
    let mut cache = model.new_cache();
    model.forward(&prompt[..6], &mut cache).unwrap();
    assert_eq!(step, model.forward(&prompt[6..], &mut cache).unwrap());
}

#[test]
fn forward_errors_change_nothing() {
    let dir = TempDir::new("qwen3-errors");
    let model = tiny(&dir, Target::Keep);
    let mut cache = model.new_cache();
    model.forward(&[1, 2], &mut cache).unwrap();
    assert!(matches!(model.forward(&[], &mut cache), Err(Error::Config(_))));
    assert!(matches!(model.forward(&[264], &mut cache), Err(Error::Config(m)) if m.contains("outside")));
    let too_long = vec![1u32; 63];
    assert!(matches!(model.forward(&too_long, &mut cache), Err(Error::Config(m)) if m.contains("exceed")));
    assert_eq!(cache.len(), 2);
    let mut foreign = rust_llm::qwen3::KvCache::default();
    assert!(matches!(model.forward(&[1], &mut foreign), Err(Error::Config(m)) if m.contains("another model")));
    assert!(format!("{model:?}").contains("Qwen3"));
}

fn config_with(edit: &str, value: &str) -> String {
    let mut root = json::parse(CONFIG).unwrap();
    let Json::Object(fields) = &mut root else { panic!() };
    let parsed = json::parse(value).unwrap();
    match fields.iter_mut().find(|(k, _)| k == edit) {
        Some((_, v)) => *v = parsed,
        None => fields.push((edit.to_string(), parsed)),
    }
    root.to_string()
}

#[test]
fn config_validation() {
    let c = Qwen3Config::from_json(CONFIG).unwrap();
    assert_eq!((c.hidden_size, c.num_layers, c.head_dim, c.vocab_size), (16, 2, 8, 264));
    assert_eq!(c.rope_theta, 10000.0);
    let config_errors = [
        ("model_type", "\"gpt2\"", "model_type"),
        ("hidden_act", "\"gelu\"", "hidden_act"),
        ("attention_bias", "true", "attention_bias"),
        ("use_sliding_window", "true", "use_sliding_window"),
        ("rope_scaling", "{\"type\":\"yarn\"}", "rope_scaling"),
        ("num_key_value_heads", "3", "multiple"),
        ("head_dim", "7", "even"),
    ];
    for (key, value, needle) in config_errors {
        match Qwen3Config::from_json(&config_with(key, value)) {
            Err(Error::Config(m)) => assert!(m.contains(needle), "{key}: {m}"),
            other => panic!("{key}: {other:?}"),
        }
    }
    let format_errors = [("hidden_size", "0"), ("vocab_size", "\"40\""), ("rms_norm_eps", "-1"), ("rope_theta", "null")];
    for (key, value) in format_errors {
        assert!(matches!(Qwen3Config::from_json(&config_with(key, value)), Err(Error::Format(_))), "{key}");
    }
    assert!(matches!(Qwen3Config::from_json("{"), Err(Error::Format(_))));
}

#[test]
fn load_errors() {
    let dir = TempDir::new("qwen3-load");
    let ck = Checkpoint::open(TINY).unwrap();
    let out = dir.join("m.rglm");
    // no config.json
    convert(&ck, &out, &Options::default()).unwrap();
    assert!(matches!(Qwen3::load(&Rglm::open(&out).unwrap()), Err(Error::Config(m)) if m.contains("config.json")));
    // a missing tensor
    let with_config = |skip: &str, config: &str| {
        let options = Options { skip_prefixes: vec![skip.into()], metadata: vec![("config.json".into(), config.into())], ..Options::default() };
        convert(&ck, &out, &options).unwrap();
        Qwen3::load(&Rglm::open(&out).unwrap())
    };
    assert!(matches!(with_config("model.layers.1.mlp.up", CONFIG), Err(Error::Config(m)) if m.contains("missing tensor")));
    assert!(matches!(with_config("model.norm", CONFIG), Err(Error::Config(m)) if m.contains("missing tensor")));
    assert!(matches!(with_config("lm_head", CONFIG), Err(Error::Config(m)) if m.contains("lm_head")));
    // tied: lm_head is not needed
    let tied = config_with("tie_word_embeddings", "true");
    assert!(with_config("lm_head", &tied).unwrap().config().tie_word_embeddings);
    // wrong shapes: claim a wider model or a different head width
    assert!(matches!(with_config("zzz", &config_with("intermediate_size", "32")), Err(Error::Format(m)) if m.contains("shape")));
    assert!(matches!(with_config("zzz", &config_with("head_dim", "4")), Err(Error::Format(m)) if m.contains("shape")));
}

#[test]
fn matrix_and_dot() {
    // bf16 bits of 1, 2, 3, 4, 5, 6 and the same as f32: [2, 3] times two vectors
    let bits = [0x3F80, 0x4000, 0x4040, 0x4080, 0x40A0, 0x40C0];
    let bf = Matrix::Bf16 { data: bits.to_vec().into(), rows: 2, cols: 3 };
    let f = Matrix::F32 { data: vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0].into(), rows: 2, cols: 3 };
    for m in [bf, f] {
        assert_eq!((m.rows(), m.cols()), (2, 3));
        let mut out = vec![0.0; 4];
        m.matmul(&[1.0, 0.0, -1.0, 0.5, 0.5, 0.5], &mut out);
        assert_eq!(out, [-2.0, -2.0, 3.0, 7.5]);
    }
    let a: Vec<f32> = (0..19).map(|i| i as f32).collect();
    assert_eq!(dot(&a, &a), (0..19).map(|i| (i * i) as f32).sum::<f32>(), "remainder lanes");
    // a quantised matrix times a non-finite vector: NaN outputs, no panic
    let w: Vec<f32> = (0..64).map(|i| i as f32 / 10.0).collect();
    for m in [Matrix::Q8(rust_math::quant::Q8Matrix::quantize(&w, 2, 32).unwrap()), Matrix::Q4(rust_math::quant::Q4Matrix::quantize(&w, 2, 32).unwrap())] {
        for bad in [f32::NAN, f32::INFINITY] {
            let mut x = vec![1.0f32; 32];
            x[5] = bad;
            let mut out = vec![0.0; 2];
            m.matmul(&x, &mut out);
            assert!(out.iter().all(|v| v.is_nan()), "{out:?}");
        }
    }
}

#[test]
fn weights_are_readable_for_other_engines() {
    let dir = TempDir::new("qwen3-accessors");
    let mut m = tiny(&dir, Target::Q8);
    let c = m.config().clone();
    let a = m.attention_layer(0).unwrap();
    assert_eq!((a.q.rows(), a.q.cols()), (c.num_heads * c.head_dim, c.hidden_size));
    assert_eq!((a.down.rows(), a.down.cols()), (c.hidden_size, c.intermediate_size));
    assert_eq!(a.input_norm.len(), c.hidden_size);
    let (qn, kn) = a.qk_norm.unwrap();
    assert_eq!((qn.len(), kn.len()), (c.head_dim, c.head_dim));
    assert!(m.attention_layer(c.num_layers).is_none());
    assert_eq!(m.final_norm().len(), c.hidden_size);
    assert_eq!(m.inv_freq().len(), c.rotary_dim / 2);
    assert!(!m.has_adapter());
    // the output table: lm_head or the tied embedding, then the selected rows
    let (head, ids) = m.output_head();
    assert_eq!((head.rows(), head.cols(), ids), (c.vocab_size, c.hidden_size, None));
    m.set_output_vocab(Some(&[5, 2, 9])).unwrap();
    let (head, ids) = m.output_head();
    assert_eq!((head.rows(), ids), (3, Some(&[2u32, 5, 9][..])));
    // an embedding row as the forward pass reads it
    let e = m.embedding();
    let mut row = vec![0.0; c.hidden_size];
    e.row(3, &mut row).unwrap();
    // (16 columns are not a multiple of 32, so even a q8 file keeps them as f32)
    let Matrix::F32 { data, cols, .. } = e else { panic!("the tiny embedding stays f32") };
    assert_eq!(row, data[3 * cols..4 * cols]);
    assert!(matches!(e.row(c.vocab_size, &mut row), Err(Error::Config(_))));
    assert!(matches!(e.row(0, &mut row[1..]), Err(Error::Config(_))));
}

/// Long enough for the attention to run on threads (one query head per task): the bits
/// equal the single-threaded run, for a prompt and for a step after 255 positions.
#[test]
fn threaded_attention_keeps_the_bits() {
    let dir = TempDir::new("qwen3-attn-threads");
    let model = Qwen3::load(&Rglm::open(common::random_qwen3(&dir, "m", Target::Keep, false)).unwrap()).unwrap();
    let prompt: Vec<u32> = (0..255u32).map(|i| (i * 37 + 11) % 264).collect();
    let run = |threads: usize| {
        rust_math::parallel::set_num_threads(threads);
        let mut cache = model.new_cache();
        let all = model.forward_all(&prompt, &mut cache).unwrap();
        let step = model.forward(&[7], &mut cache).unwrap();
        rust_math::parallel::set_num_threads(1);
        (all, step)
    };
    let (one, four) = (run(1), run(4));
    assert!(one.1.iter().all(|v| v.is_finite()));
    assert_eq!(one, four);
}

/// A bf16 key/value cache: half the bytes, logits near the f32 cache's, the same bits for
/// any thread count, and truncation works as with f32. A reserved cache keeps the f32 bits.
#[test]
fn bf16_kv_cache_and_reserve() {
    use rust_llm::qwen3::KvPrecision;
    let dir = TempDir::new("qwen3-kv-bf16");
    let mut model = Qwen3::load(&Rglm::open(common::random_qwen3(&dir, "m", Target::Keep, false)).unwrap()).unwrap();
    let prompt: Vec<u32> = (0..255u32).map(|i| (i * 37 + 11) % 264).collect();
    let run = |model: &Qwen3, threads: usize, reserve: bool| {
        rust_math::parallel::set_num_threads(threads);
        let mut cache = model.new_cache();
        if reserve {
            cache.reserve(256);
        }
        let all = model.forward_all(&prompt[..200], &mut cache).unwrap();
        let mut steps = Vec::new();
        for &t in &prompt[200..] {
            steps.extend(model.forward(&[t], &mut cache).unwrap());
        }
        rust_math::parallel::set_num_threads(1);
        (all, steps, cache.bytes(), cache.precision())
    };
    let f32_run = run(&model, 1, false);
    assert_eq!(run(&model, 1, true), f32_run, "reserving changes no bits");
    assert_eq!(model.kv_precision(), KvPrecision::F32);
    model.set_kv_precision(KvPrecision::Bf16);
    let (one, four) = (run(&model, 1, true), run(&model, 4, false));
    assert_eq!(one, four, "bf16: same bits for any thread count");
    assert_eq!(one.3, KvPrecision::Bf16);
    assert_eq!(2 * one.2, f32_run.2, "half the bytes");
    let scale = f32_run.1.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    let gap = one.1.iter().zip(&f32_run.1).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    assert!(gap > 0.0 && gap < 0.05 * scale, "gap {gap}, scale {scale}");
    // truncation: continuing after cutting back equals continuing from that point fresh
    let mut cut = model.new_cache();
    model.forward(&prompt[..20], &mut cut).unwrap();
    model.forward(&prompt[20..30], &mut cut).unwrap();
    assert_eq!(cut.truncate(20), 20);
    let mut fresh = model.new_cache();
    model.forward(&prompt[..20], &mut fresh).unwrap();
    assert_eq!(model.forward(&[5], &mut cut).unwrap(), model.forward(&[5], &mut fresh).unwrap());
    assert_eq!(cut.bytes(), fresh.bytes());
    cut.clear();
    assert_eq!((cut.len(), cut.bytes()), (0, 0));
}

/// Prompts of up to 12 tokens on `Q8` weights, 24 on `Q4` (8-bit activations, each weight row
/// read once for all tokens) give, bit for bit, the logits of feeding the tokens one at a
/// time, for any thread count; longer prompts (f32 GEMM) stay close, and on `aarch64` have the
/// same bits too.
#[test]
fn short_quantized_prompts_equal_token_by_token() {
    for (target, most) in [(Target::Q8, 12), (Target::Q4, 24)] {
        let dir = TempDir::new("qwen3-short-prompt");
        let model = Qwen3::load(&Rglm::open(common::random_qwen3(&dir, "m", target, false)).unwrap()).unwrap();
        let prompt: Vec<u32> = (0..90u32).map(|i| (i * 37 + 11) % 264).collect();
        let v = model.config().vocab_size;
        let mut cache = model.new_cache();
        let mut one_by_one = Vec::new();
        for &t in &prompt {
            one_by_one.extend(model.forward(&[t], &mut cache).unwrap());
        }
        for threads in [1, 4] {
            rust_math::parallel::set_num_threads(threads);
            // 2, 3, …, 8 and 12 tokens after a cached start, and the longest quantised prompt
            let mut cache = model.new_cache();
            let mut at = 0;
            for n in [1, 2, 3, 4, 5, 6, 7, 8, 1, 12] {
                let all = model.forward_all(&prompt[at..at + n], &mut cache).unwrap();
                assert!(all == one_by_one[at * v..(at + n) * v], "{target:?}: {n} tokens at {at}, {threads} threads");
                at += n;
            }
            // the last token's logits only (a `q4` file keeps its output table in 8 bits,
            // so all rows of a long prompt would go through GEMM there)
            let last = model.forward(&prompt[at..at + most], &mut cache).unwrap();
            assert!(last == one_by_one[(at + most - 1) * v..(at + most) * v], "{target:?}: {most} tokens, {threads} threads");
            if cfg!(target_arch = "aarch64") {
                // no limit here: whole prompts have the same bits, across groups of 8 tokens
                for n in [most + 1, 64, prompt.len()] {
                    let all = model.forward_all(&prompt[..n], &mut model.new_cache()).unwrap();
                    assert!(all == one_by_one[..n * v], "{target:?}: {n} tokens, {threads} threads");
                }
            } else {
                // longer prompts convert the weights to f32: not the same bits, but close
                let all = model.forward_all(&prompt[..most + 1], &mut model.new_cache()).unwrap();
                let gap = all.iter().zip(&one_by_one[..(most + 1) * v]).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                assert!(gap > 0.0 && gap < 0.5, "{target:?}: {gap}");
            }
            rust_math::parallel::set_num_threads(1);
        }
    }
}

/// Stacked one-vector products (q|k|v, gate|up in the forward pass) give every part the
/// bits of its own product, also where the threads' 16-row chunks straddle two parts, with
/// mixed storage types and for any thread count; a non-finite input makes only the
/// quantised parts NaN.
#[test]
fn stacked_products_keep_each_matrix_bits() {
    use rust_math::quant::{Q4Matrix, Q8Matrix};
    let cols = 64;
    let values = |rows: usize, seed: usize| -> Vec<f32> { (0..rows * cols).map(|i| (((i * 7919 + seed * 104_729) % 2001) as f32 - 1000.0) / 997.0).collect() };
    let bf16 = |v: Vec<f32>| v.iter().map(|x| (x.to_bits() >> 16) as u16).collect::<Vec<u16>>();
    let parts = [
        Matrix::Q4(Q4Matrix::quantize(&values(23, 1), 23, cols).unwrap()),
        Matrix::Q8(Q8Matrix::quantize(&values(5, 2), 5, cols).unwrap()),
        Matrix::F32 { data: values(40, 3).into(), rows: 40, cols },
        Matrix::Bf16 { data: bf16(values(9, 4)).into(), rows: 9, cols },
        Matrix::Q8(Q8Matrix::quantize(&values(48, 5), 48, cols).unwrap()),
    ];
    let refs: Vec<&Matrix> = parts.iter().collect();
    let rows: usize = parts.iter().map(Matrix::rows).sum();
    let mut x: Vec<f32> = (0..cols).map(|i| ((i * 31 % 17) as f32 - 8.0) / 5.0).collect();
    for threads in [1, 4] {
        rust_math::parallel::set_num_threads(threads);
        for finite in [true, false] {
            if !finite {
                x[3] = f32::INFINITY;
            }
            let mut want = Vec::new();
            for m in &parts {
                let mut o = vec![0.0f32; m.rows()];
                m.matmul(&x, &mut o);
                want.extend(o);
            }
            let mut got = vec![0.0f32; rows];
            Matrix::matvec_stack(&refs, &x, &mut got).unwrap();
            assert_eq!(got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), want.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), "{threads} threads, finite {finite}");
            if !finite {
                assert!(got[..28].iter().all(|v| v.is_nan()) && got[rows - 48..].iter().all(|v| v.is_nan()));
            }
        }
        rust_math::parallel::set_num_threads(1);
    }
    let mut out = vec![0.0f32; rows];
    assert!(matches!(Matrix::matvec_stack(&[], &x, &mut out), Err(Error::Config(_))));
    assert!(matches!(Matrix::matvec_stack(&refs, &x[..32], &mut out), Err(Error::Config(_))));
    assert!(matches!(Matrix::matvec_stack(&refs, &x, &mut out[1..]), Err(Error::Config(_))));
}
