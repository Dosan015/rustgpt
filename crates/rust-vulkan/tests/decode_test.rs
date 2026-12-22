//! `GpuDecoder` against rust-llm's CPU `Qwen3::forward`, token by token, on tiny random Q8
//! models (Qwen3 tied and untied, Llama with Llama 3 RoPE scaling). The products give the
//! CPU's bits; norms, softmax, SiLU and the activation quantisation use the device's
//! division, square root and `exp`, so the logits are compared with a tolerance.
//! Skips without Vulkan or shaderc unless `RUST_VULKAN_REQUIRED=1`.

use std::path::{Path, PathBuf};

use rust_llm::checkpoint::Checkpoint;
use rust_llm::convert::{convert, Options, Target};
use rust_llm::qwen3::Qwen3;
use rust_llm::rglm::Rglm;
use rust_vulkan::{Device, Error, GpuDecoder, GpuQwen3, Ops};

fn ops() -> Option<Ops> {
    let required = std::env::var("RUST_VULKAN_REQUIRED").as_deref() == Ok("1");
    match Device::best().and_then(|d| Ops::new(&d)) {
        Ok(o) => Some(o),
        Err(Error::Unavailable(msg)) if !required => {
            eprintln!("skipped: {msg}");
            None
        }
        Err(e) => panic!("{e}"),
    }
}

/// A fresh directory under the system temp dir, removed on drop.
struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("rust-vulkan-decode-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn write_safetensors(path: &Path, tensors: &[(String, Vec<usize>, Vec<f32>)]) {
    let (mut entries, mut data) = (Vec::new(), Vec::new());
    for (name, shape, values) in tensors {
        let begin = data.len();
        data.extend(values.iter().flat_map(|v| v.to_le_bytes()));
        entries.push(format!("\"{name}\":{{\"dtype\":\"F32\",\"shape\":{shape:?},\"data_offsets\":[{begin},{}]}}", data.len()));
    }
    let header = format!("{{{}}}", entries.join(","));
    let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
    bytes.extend(header.as_bytes());
    bytes.extend(data);
    std::fs::write(path, bytes).unwrap();
}

#[derive(Clone, Copy, PartialEq)]
enum Kind {
    Qwen3Tied,
    Qwen3,
    Llama,
}

const VOCAB: usize = 300;

/// A random model with every width a multiple of 32, converted to `.rglm` with `target`.
fn model(dir: &TempDir, kind: Kind, target: Target) -> Qwen3 {
    let (v, d, ff, heads, kv, hd, layers) = (VOCAB, 64usize, 96usize, 4usize, 2usize, 16usize, 2usize);
    let tied = kind != Kind::Qwen3;
    let head = match kind {
        Kind::Llama => r#""architectures":["LlamaForCausalLM"],"model_type":"llama","rope_scaling":{"factor":8.0,"low_freq_factor":1.0,"high_freq_factor":4.0,"original_max_position_embeddings":16,"rope_type":"llama3"},"rms_norm_eps":1e-5"#,
        _ => r#""architectures":["Qwen3ForCausalLM"],"model_type":"qwen3","rope_scaling":null,"use_sliding_window":false,"rms_norm_eps":1e-6"#,
    };
    let config = format!(
        r#"{{{head},"hidden_act":"silu","attention_bias":false,"vocab_size":{v},"hidden_size":{d},"intermediate_size":{ff},
        "num_hidden_layers":{layers},"num_attention_heads":{heads},"num_key_value_heads":{kv},"head_dim":{hd},
        "rope_theta":10000.0,"tie_word_embeddings":{tied},"max_position_embeddings":256}}"#
    );
    let mut state = 0x9E37_79B9_7F4A_7C15u64 ^ kind as u64;
    let mut values = |n: usize, scale: f32, base: f32| -> Vec<f32> {
        (0..n)
            .map(|_| {
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                base + ((state >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0) * scale
            })
            .collect()
    };
    let mut t: Vec<(String, Vec<usize>, Vec<f32>)> = vec![("model.embed_tokens.weight".into(), vec![v, d], values(v * d, 1.0, 0.0)), ("model.norm.weight".into(), vec![d], values(d, 0.2, 1.0))];
    if !tied {
        t.push(("lm_head.weight".into(), vec![v, d], values(v * d, 0.3, 0.0)));
    }
    for l in 0..layers {
        let p = |s: &str| format!("model.layers.{l}.{s}");
        t.push((p("input_layernorm.weight"), vec![d], values(d, 0.2, 1.0)));
        t.push((p("post_attention_layernorm.weight"), vec![d], values(d, 0.2, 1.0)));
        if kind != Kind::Llama {
            t.push((p("self_attn.q_norm.weight"), vec![hd], values(hd, 0.2, 1.0)));
            t.push((p("self_attn.k_norm.weight"), vec![hd], values(hd, 0.2, 1.0)));
        }
        for (n, rows, cols) in [("self_attn.q_proj", heads * hd, d), ("self_attn.k_proj", kv * hd, d), ("self_attn.v_proj", kv * hd, d), ("self_attn.o_proj", d, heads * hd), ("mlp.gate_proj", ff, d), ("mlp.up_proj", ff, d), ("mlp.down_proj", d, ff)] {
            t.push((p(&format!("{n}.weight")), vec![rows, cols], values(rows * cols, 0.3, 0.0)));
        }
    }
    let src = dir.0.join("model.safetensors");
    write_safetensors(&src, &t);
    let out = dir.0.join("model.rglm");
    let _ = std::fs::remove_file(&out);
    convert(&Checkpoint::open(&src).unwrap(), &out, &Options { target, metadata: vec![("config.json".into(), config)], ..Options::default() }).unwrap();
    Qwen3::load(&Rglm::open(&out).unwrap()).unwrap()
}

/// The largest difference relative to the largest CPU logit (finite entries; `−∞` must match).
fn rel_err(gpu: &[f32], cpu: &[f32]) -> f64 {
    assert_eq!(gpu.len(), cpu.len());
    let scale = cpu.iter().filter(|v| v.is_finite()).fold(0.0f64, |m, &v| m.max(f64::from(v).abs()));
    gpu.iter()
        .zip(cpu)
        .map(|(&g, &c)| {
            if c.is_finite() {
                f64::from(g - c).abs() / scale
            } else {
                assert_eq!(g, c);
                0.0
            }
        })
        .fold(0.0, f64::max)
}

fn tokens(n: usize) -> Vec<u32> {
    (0..n).map(|i| ((i * 37 + 11) % VOCAB) as u32).collect()
}

/// A step whose logits are this close is exact up to rounding.
const CLOSE: f64 = 1e-5;
/// A step may be off by up to this much: the activations differ from the CPU's by a few ulp
/// (RMSNorm in `f32` where the CPU uses `f64`, the device's division and `exp`), so a value
/// within a few ulp of a quant rounding boundary can get the neighbouring quant, which
/// shifts the logits by up to a percent of the largest (measured: 7e-3 on lavapipe, once
/// in 40 tokens).
const FLIP: f64 = 3e-2;

/// Runs `tokens` through both; every step must be within [`FLIP`] and at most a tenth of
/// them (at least one) outside [`CLOSE`]. Returns the largest relative error.
fn compare(gpu: &mut GpuDecoder<'_>, cpu: &Qwen3, cache: &mut rust_llm::qwen3::KvCache, tokens: &[u32]) -> f64 {
    let (mut worst, mut far) = (0.0f64, 0usize);
    for &tok in tokens {
        let want = cpu.forward(&[tok], cache).unwrap();
        let got = gpu.forward(tok).unwrap();
        let e = rel_err(&got, &want);
        if std::env::var("DECODE_DEBUG").is_ok() {
            eprintln!("pos {} tok {tok}: {e:.2e}", gpu.len() - 1);
        }
        worst = worst.max(e);
        far += usize::from(e > CLOSE);
    }
    assert_eq!(gpu.len(), cache.len());
    assert!(worst < FLIP && far <= (tokens.len() / 10).max(1), "{far} of {} steps beyond {CLOSE}, the largest error {worst}", tokens.len());
    worst
}

#[test]
fn matches_the_cpu_model_token_by_token() {
    let Some(ops) = ops() else { return };
    for kind in [Kind::Qwen3Tied, Kind::Qwen3, Kind::Llama] {
        let dir = TempDir::new(&format!("match{}", kind as u8));
        let cpu = model(&dir, kind, Target::Q8);
        let weights = GpuQwen3::from_model(&ops, &cpu).unwrap();
        let mut gpu = GpuDecoder::new(&weights, 64).unwrap();
        // loading compiles every kernel the decoder dispatches, so its tokens compile none
        let compiled = ops.compiled();
        let mut cache = cpu.new_cache();
        let err = compare(&mut gpu, &cpu, &mut cache, &tokens(40));
        assert_eq!(ops.compiled(), compiled, "a token compiled a kernel");
        eprintln!("model {}: largest relative logit error {err:.2e}", kind as u8);
    }
}

#[test]
fn truncate_clear_and_a_limited_output_vocabulary() {
    let Some(ops) = ops() else { return };
    let dir = TempDir::new("vocab");
    let mut cpu = model(&dir, Kind::Qwen3Tied, Target::Q8);
    let ids: Vec<u32> = (0..VOCAB as u32).filter(|i| i % 3 != 1).collect();
    cpu.set_output_vocab(Some(&ids)).unwrap();
    let weights = GpuQwen3::from_model(&ops, &cpu).unwrap();
    let mut gpu = GpuDecoder::new(&weights, 32).unwrap();
    let mut cache = cpu.new_cache();
    let toks = tokens(20);
    compare(&mut gpu, &cpu, &mut cache, &toks[..12]);
    // back to 5 positions, then a different continuation
    gpu.truncate(5);
    assert_eq!(cache.truncate(5), 5);
    assert_eq!(gpu.len(), 5);
    compare(&mut gpu, &cpu, &mut cache, &toks[12..]);
    gpu.clear();
    cache.clear();
    assert!(gpu.is_empty());
    compare(&mut gpu, &cpu, &mut cache, &toks[..4]);
}

#[test]
fn rejects_what_it_does_not_support() {
    let Some(ops) = ops() else { return };
    let dir = TempDir::new("reject");
    let cpu = model(&dir, Kind::Qwen3Tied, Target::BF16);
    assert!(matches!(GpuQwen3::from_model(&ops, &cpu), Err(Error::Config(_))), "bf16 weights");
    assert!(matches!(GpuQwen3::load(&ops, &Rglm::open(dir.0.join("model.rglm")).unwrap(), None), Err(Error::Config(_))), "bf16 weights in the file");
    let cpu = model(&dir, Kind::Qwen3Tied, Target::Q8);
    let weights = GpuQwen3::from_model(&ops, &cpu).unwrap();
    for context in [0, 257] {
        assert!(matches!(GpuDecoder::new(&weights, context), Err(Error::Config(_))), "context {context}");
    }
    let mut gpu = GpuDecoder::new(&weights, 2).unwrap();
    assert_eq!(gpu.context(), 2);
    assert!(matches!(gpu.forward(VOCAB as u32), Err(Error::Config(_))));
    assert!(gpu.is_empty(), "a failed call changes nothing");
    gpu.forward(1).unwrap();
    gpu.forward(2).unwrap();
    assert!(matches!(gpu.forward(3), Err(Error::Config(_))), "the cache is full");
    assert_eq!(gpu.len(), 2);
}

#[test]
fn loading_from_the_file_gives_the_bits_of_the_loaded_model() {
    let Some(ops) = ops() else { return };
    let ids: Vec<u32> = (0..VOCAB as u32).filter(|i| i % 3 != 1).rev().collect(); // unsorted on purpose
    for kind in [Kind::Qwen3Tied, Kind::Qwen3, Kind::Llama] {
        let dir = TempDir::new(&format!("load{}", kind as u8));
        let mut cpu = model(&dir, kind, Target::Q8);
        let file = Rglm::open(dir.0.join("model.rglm")).unwrap();
        for vocab in [None, Some(&ids[..])] {
            cpu.set_output_vocab(vocab).unwrap();
            let (copied, loaded) = (GpuQwen3::from_model(&ops, &cpu).unwrap(), GpuQwen3::load(&ops, &file, vocab).unwrap());
            assert_eq!(loaded.config(), cpu.config());
            assert_eq!(loaded.device_bytes(), copied.device_bytes());
            let (mut a, mut b) = (GpuDecoder::new(&copied, 16).unwrap(), GpuDecoder::new(&loaded, 16).unwrap());
            for tok in tokens(6) {
                let (x, y) = (a.forward(tok).unwrap(), b.forward(tok).unwrap());
                assert!(x.iter().zip(&y).all(|(p, q)| p.to_bits() == q.to_bits()), "kind {} vocab {}", kind as u8, vocab.is_some());
            }
        }
    }
    // an empty or out-of-range output vocabulary, and a file without the model
    let dir = TempDir::new("load-errors");
    model(&dir, Kind::Qwen3, Target::Q8);
    let file = Rglm::open(dir.0.join("model.rglm")).unwrap();
    assert!(matches!(GpuQwen3::load(&ops, &file, Some(&[])), Err(Error::Config(_))));
    assert!(matches!(GpuQwen3::load(&ops, &file, Some(&[VOCAB as u32])), Err(Error::Config(_))));
}

/// `advance` (no head, no read-back) leaves the cache with the bits of `forward`: the next
/// logits are equal, also through the engine that `rustllm-vk` uses for prompts.
#[test]
fn advance_stores_the_bits_of_forward() {
    use rust_llm::session::Engine;
    let Some(ops) = ops() else { return };
    let ids: Vec<u32> = (0..VOCAB as u32).filter(|i| i % 3 != 1).collect();
    for (kind, vocab) in [(Kind::Qwen3Tied, None), (Kind::Llama, Some(&ids[..]))] {
        let dir = TempDir::new(&format!("advance{}", kind as u8));
        let mut cpu = model(&dir, kind, Target::Q8);
        cpu.set_output_vocab(vocab).unwrap();
        let weights = GpuQwen3::from_model(&ops, &cpu).unwrap();
        let toks = tokens(12);
        let (mut a, mut b, mut c) = (GpuDecoder::new(&weights, 16).unwrap(), GpuDecoder::new(&weights, 16).unwrap(), GpuDecoder::new(&weights, 16).unwrap());
        let mut want = Vec::new();
        for &t in &toks {
            want = a.forward(t).unwrap();
        }
        for &t in &toks[..toks.len() - 1] {
            b.advance(t).unwrap();
        }
        assert_eq!(b.len(), toks.len() - 1);
        let got = b.forward(toks[toks.len() - 1]).unwrap();
        let through_engine = Engine::forward(&mut c, &toks).unwrap();
        let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&got), bits(&want), "kind {}", kind as u8);
        assert_eq!(bits(&through_engine), bits(&want), "kind {}", kind as u8);
    }
}
