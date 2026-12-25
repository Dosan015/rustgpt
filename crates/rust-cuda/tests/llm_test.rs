//! `rustllm-gpu` (src/llm.rs): `GpuDecoder` against rust-llm's CPU `Qwen3::forward`, token by
//! token, on tiny random models (Qwen3 tied and untied, Llama with Llama 3 RoPE scaling; `Q8`
//! and `Q4` files). The products give the CPU's bits; RMSNorm's double sum (a tree instead of
//! the CPU's order) and `expf` differ by rounding, so the logits are compared with a tolerance.
//! The device tests skip without CUDA unless `RUST_CUDA_REQUIRED=1`; the parse tests always run.

use std::path::{Path, PathBuf};

use rust_cuda::llm::{parse, GpuDecoder, GpuQwen3};
use rust_cuda::{Device, Error};
use rust_llm::checkpoint::Checkpoint;
use rust_llm::cli::Command;
use rust_llm::convert::{convert, Options, Target};
use rust_llm::qwen3::Qwen3;
use rust_llm::rglm::Rglm;

fn device() -> Option<Device> {
    match Device::new(0) {
        Ok(d) => Some(d),
        Err(Error::Unavailable(msg)) if std::env::var("RUST_CUDA_REQUIRED").as_deref() != Ok("1") => {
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
        let dir = std::env::temp_dir().join(format!("rust-cuda-llm-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }

    fn file(&self) -> PathBuf {
        self.0.join("model.rglm")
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

#[derive(Clone, Copy, PartialEq, Debug)]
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
    let out = dir.file();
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
/// A step may be off by up to this much: an activation within an ulp of a quant rounding
/// boundary can get the neighbouring quant, which shifts the logits by up to about a percent.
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
    let Some(dev) = device() else { return };
    for target in [Target::Q8, Target::Q4] {
        for kind in [Kind::Qwen3Tied, Kind::Qwen3, Kind::Llama] {
            let dir = TempDir::new(&format!("match-{kind:?}-{target:?}"));
            let cpu = model(&dir, kind, target);
            let gpu_model = GpuQwen3::load(&dev, &Rglm::open(dir.file()).unwrap(), None).unwrap();
            assert_eq!(gpu_model.config(), cpu.config());
            let mut gpu = GpuDecoder::new(&gpu_model, 64).unwrap();
            let mut cache = cpu.new_cache();
            let err = compare(&mut gpu, &cpu, &mut cache, &tokens(40));
            eprintln!("{kind:?} {target:?}: largest relative logit error {err:.2e}, {} weight bytes", gpu_model.device_bytes());
        }
    }
}

#[test]
fn truncate_clear_and_a_limited_output_vocabulary() {
    let Some(dev) = device() else { return };
    let dir = TempDir::new("vocab");
    let mut cpu = model(&dir, Kind::Qwen3Tied, Target::Q4);
    let ids: Vec<u32> = (0..VOCAB as u32).filter(|i| i % 3 != 1).rev().collect(); // unsorted on purpose
    cpu.set_output_vocab(Some(&ids)).unwrap();
    let weights = GpuQwen3::load(&dev, &Rglm::open(dir.file()).unwrap(), Some(&ids)).unwrap();
    let mut gpu = GpuDecoder::new(&weights, 32).unwrap();
    let mut cache = cpu.new_cache();
    let toks = tokens(20);
    compare(&mut gpu, &cpu, &mut cache, &toks[..12]);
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
fn the_engine_runs_prompts_and_the_chat_session_works() {
    use rust_llm::session::Model;
    let Some(dev) = device() else { return };
    let dir = TempDir::new("engine");
    let cpu = model(&dir, Kind::Qwen3, Target::Q8);
    let weights = GpuQwen3::load(&dev, &Rglm::open(dir.file()).unwrap(), None).unwrap();
    // a prompt in one call gives the logits of feeding it token by token
    let toks = tokens(9);
    let mut engine = weights.engine(32).unwrap();
    let all = engine.forward(&toks).unwrap();
    let mut one = GpuDecoder::new(&weights, 32).unwrap();
    let mut last = Vec::new();
    for &t in &toks {
        last = one.forward(t).unwrap();
    }
    assert!(all.iter().zip(&last).all(|(a, b)| a.to_bits() == b.to_bits()));
    let mut cache = cpu.new_cache();
    for &t in &toks[..8] {
        cpu.forward(&[t], &mut cache).unwrap();
    }
    assert!(rel_err(&all, &cpu.forward(&[toks[8]], &mut cache).unwrap()) < FLIP);
    assert_eq!(engine.truncate(4), 4);
    assert!(matches!(engine.forward(&[]), Err(rust_llm::Error::Config(_))));
    assert!(matches!(engine.forward(&[VOCAB as u32]), Err(rust_llm::Error::Config(_))));
    assert!(matches!(engine.forward(&[1; 40]), Err(rust_llm::Error::Config(_))), "more than the context");
}

#[test]
fn rejects_what_it_does_not_support() {
    let Some(dev) = device() else { return };
    let dir = TempDir::new("reject");
    model(&dir, Kind::Qwen3Tied, Target::BF16);
    assert!(matches!(GpuQwen3::load(&dev, &Rglm::open(dir.file()).unwrap(), None), Err(Error::Config(_))), "bf16 weights");
    model(&dir, Kind::Qwen3Tied, Target::Q8);
    let file = Rglm::open(dir.file()).unwrap();
    assert!(matches!(GpuQwen3::load(&dev, &file, Some(&[])), Err(Error::Config(_))));
    assert!(matches!(GpuQwen3::load(&dev, &file, Some(&[VOCAB as u32])), Err(Error::Config(_))));
    let weights = GpuQwen3::load(&dev, &file, None).unwrap();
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
fn generate_and_eval_run_on_the_gpu() {
    let Some(_dev) = device() else { return };
    let dir = TempDir::new("cli");
    model(&dir, Kind::Qwen3Tied, Target::Q8);
    // the tiny model has no tokenizer: generation needs one, so only check that loading and
    // a missing tokenizer are reported as rust-llm errors
    let file = dir.file().display().to_string();
    let inv = parse(&["generate".into(), "--model".into(), file, "--prompt".into(), "hi".into()]).unwrap();
    let r = rust_cuda::llm::run(inv, &mut Vec::new());
    assert!(matches!(r, Err(Error::Llm(_))), "{r:?}");
}

#[test]
fn parses_the_command_line() {
    let args = |s: &str| s.split_whitespace().map(String::from).collect::<Vec<_>>();
    let inv = parse(&args("eval --model m.rglm --file q.jsonl --device 1 --docs w.bm25")).unwrap();
    assert_eq!(inv.device, 1);
    assert!(matches!(&inv.command, Command::Eval(a) if a.docs.as_deref() == Some(Path::new("w.bm25"))));
    assert_eq!(parse(&args("chat --model m.rglm")).unwrap().device, 0);
    assert!(parse(&args("devices")).unwrap().list_devices);
    assert!(matches!(parse(&args("help")).unwrap().command, Command::Help));
    for (cmd, needle) in [
        ("devices --x", "no options"),
        ("chat --model m --device", "needs a value"),
        ("chat --model m --device x", "invalid value"),
        ("chat --model m --device 1 --device 2", "twice"),
        ("--device 1", "needs a command"),
        ("convert --input a --output b", "use rustllm"),
        ("chat --model m --adapter a", "only on the CPU"),
        ("eval --model m --file q --adapter a", "only on the CPU"),
        ("chat", "--model"),
    ] {
        match parse(&args(cmd)) {
            Err(Error::Llm(rust_llm::Error::Config(m))) => assert!(m.contains(needle), "{cmd}: {m}"),
            other => panic!("{cmd}: {other:?}"),
        }
    }
    assert!(rust_cuda::llm::USAGE.contains("rustllm-gpu eval"));
}
