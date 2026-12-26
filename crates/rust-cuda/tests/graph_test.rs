//! The CUDA graph executor (SPEC §5i E2): a rust-llm graph run on the device gives the
//! decoder's (`GpuDecoder`) logits bit for bit, since every operation is the decoder's launch in
//! the decoder's order; Q8 and Q4 files, Qwen3 (tied and untied) and Llama, a limited output
//! vocabulary, prompts in one call (the bits of token by token, SPEC §5i E5) and truncation. Skips without CUDA unless `RUST_CUDA_REQUIRED=1`.

use std::path::{Path, PathBuf};

use rust_cuda::graph::{GpuGraph, GpuGraphEngine};
use rust_cuda::llm::{parse, GpuDecoder, GpuQwen3};
use rust_cuda::{Device, Error};
use rust_llm::checkpoint::Checkpoint;
use rust_llm::cli::EngineChoice;
use rust_llm::convert::{convert, Options, Target};
use rust_llm::qwen3::Qwen3;
use rust_llm::rglm::Rglm;
use rust_llm::session::Model;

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


fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

fn tokens(n: usize) -> Vec<u32> {
    (0..n).map(|i| ((i * 37 + 11) % VOCAB) as u32).collect()
}

#[test]
fn the_graph_gives_the_decoder_bits() {
    let Some(dev) = device() else { return };
    let ids: Vec<u32> = (0..VOCAB as u32).filter(|i| i % 3 != 1).collect();
    for target in [Target::Q8, Target::Q4] {
        for kind in [Kind::Qwen3Tied, Kind::Qwen3, Kind::Llama] {
            let dir = TempDir::new(&format!("graph-{kind:?}-{target:?}"));
            let cpu = model(&dir, kind, target);
            let file = Rglm::open(dir.file()).unwrap();
            for vocab in [None, Some(&ids[..])] {
                let decoder_model = GpuQwen3::load(&dev, &file, vocab).unwrap();
                let graph = GpuGraph::load(&dev, &file, vocab).unwrap();
                assert_eq!(graph.config(), cpu.config());
                assert_eq!(graph.device_bytes(), decoder_model.device_bytes(), "the same weights on the device");
                let (mut a, mut b) = (GpuDecoder::new(&decoder_model, 64).unwrap(), GpuGraphEngine::new(&graph, 64).unwrap());
                for t in tokens(40) {
                    assert_eq!(bits(&a.forward(t).unwrap()), bits(&b.forward(t).unwrap()), "{kind:?} {target:?} vocab {} at {}", vocab.is_some(), b.len());
                }
            }
        }
    }
}

#[test]
fn prompts_truncation_and_errors() {
    let Some(dev) = device() else { return };
    let dir = TempDir::new("graph-engine");
    model(&dir, Kind::Qwen3, Target::Q8);
    let file = Rglm::open(dir.file()).unwrap();
    let graph = GpuGraph::load(&dev, &file, None).unwrap();
    let decoder_model = GpuQwen3::load(&dev, &file, None).unwrap();
    let (mut a, mut b) = (decoder_model.engine(32).unwrap(), graph.engine(32).unwrap());
    let toks = tokens(9);
    assert_eq!(bits(&a.forward(&toks).unwrap()), bits(&b.forward(&toks).unwrap()), "a prompt in one call");
    assert_eq!((a.truncate(4), b.truncate(4)), (4, 4));
    assert_eq!(bits(&a.forward(&[5, 6]).unwrap()), bits(&b.forward(&[5, 6]).unwrap()), "after truncation");
    assert!(matches!(b.forward(&[]), Err(rust_llm::Error::Config(_))));
    assert!(matches!(b.forward(&[VOCAB as u32]), Err(rust_llm::Error::Config(_))));
    assert!(matches!(b.forward(&[1; 40]), Err(rust_llm::Error::Config(_))));
    for context in [0, 257] {
        assert!(matches!(GpuGraphEngine::new(&graph, context), Err(Error::Config(_))), "context {context}");
    }
    let mut e = GpuGraphEngine::new(&graph, 1).unwrap();
    e.forward(1).unwrap();
    assert!(matches!(e.forward(2), Err(Error::Config(_))), "the cache is full");
    // bf16 matrices: the decoder refuses them, the graph runs them with an f32 input
    model(&dir, Kind::Qwen3Tied, Target::BF16);
    let file = Rglm::open(dir.file()).unwrap();
    assert!(matches!(GpuQwen3::load(&dev, &file, None), Err(Error::Config(_))), "the decoder: bf16 matrices");
    assert!(GpuGraph::load(&dev, &file, None).is_ok(), "the graph: bf16 matrices");
}

const QWEN35: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../rust-llm/tests/fixtures/qwen35_tiny");

fn qwen35(dir: &TempDir, target: Target) -> PathBuf {
    let out = dir.file();
    let config = std::fs::read_to_string(format!("{QWEN35}/config.json")).unwrap();
    let options = Options { target, metadata: vec![("config.json".into(), config)], skip_prefixes: vec!["model.visual.".into()], ..Options::default() };
    let _ = std::fs::remove_file(&out);
    convert(&Checkpoint::open(QWEN35).unwrap(), &out, &options).unwrap();
    out
}

/// The largest difference relative to the largest CPU logit.
fn rel_err(gpu: &[f32], cpu: &[f32]) -> f64 {
    let scale = cpu.iter().filter(|v| v.is_finite()).fold(0.0f64, |m, &v| m.max(f64::from(v).abs()));
    gpu.iter().zip(cpu).map(|(&g, &c)| if c.is_finite() { f64::from(g - c).abs() / scale } else { assert_eq!(g, c); 0.0 }).fold(0.0, f64::max)
}

/// Qwen3.5 (SPEC §5i E3) on the device against the CPU graph, in Q8, Q4, bf16 and f32 files
/// (the tiny model's `down` matrices are 40 wide, so they stay f32 in every file): within rounding at every step
/// (the device's `exp`/`log1p`; an 8-bit activation quant on a rounding boundary may move one
/// step by about a percent), for prompts, steps and truncation to saved states.
#[test]
fn qwen35_runs_on_the_device() {
    use rust_llm::graph::GraphCpu;
    use rust_llm::session::Backend;
    let Some(dev) = device() else { return };
    for target in [Target::Q8, Target::Q4, Target::BF16, Target::Keep] {
        let dir = TempDir::new(&format!("graph-qwen35-{target:?}"));
        let file = Rglm::open(qwen35(&dir, target)).unwrap();
        let cpu_model = GraphCpu.load(&file, None, None).unwrap();
        let gpu_model = GpuGraph::load(&dev, &file, None).unwrap();
        let (mut cpu, mut gpu) = (cpu_model.engine(64).unwrap(), gpu_model.engine(64).unwrap());
        let (mut worst, mut far, mut steps) = (0.0f64, 0, 0);
        let mut check = |a: Vec<f32>, b: Vec<f32>| {
            let e = rel_err(&b, &a);
            worst = worst.max(e);
            far += usize::from(e > 1e-5);
            steps += 1;
        };
        check(cpu.forward(&[1, 2, 3, 4, 5]).unwrap(), gpu.forward(&[1, 2, 3, 4, 5]).unwrap());
        for t in tokens(20).into_iter().map(|t| t % 264) {
            check(cpu.forward(&[t]).unwrap(), gpu.forward(&[t]).unwrap());
        }
        check(cpu.forward(&[7, 8, 9]).unwrap(), gpu.forward(&[7, 8, 9]).unwrap());
        for len in [27, 24, 5, 3] {
            assert_eq!(gpu.truncate(len), cpu.truncate(len), "truncate {len} ({target:?})");
            check(cpu.forward(&[11, 12]).unwrap(), gpu.forward(&[11, 12]).unwrap());
        }
        eprintln!("qwen3.5 {target:?}: largest relative logit error {worst:.2e}, {far} of {steps} steps beyond 1e-5");
        assert!(worst < 3e-2 && far <= (steps / 10).max(1), "{far} of {steps} beyond 1e-5, worst {worst}");
    }
}

const MISTRAL: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../rust-llm/tests/fixtures/mistral_tiny");
const GEMMA3: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../rust-llm/tests/fixtures/gemma3_tiny");

fn mistral(dir: &TempDir, target: Target, window: bool) -> PathBuf {
    let out = dir.file();
    let mut config = std::fs::read_to_string(format!("{MISTRAL}/config.json")).unwrap();
    if !window {
        config = config.replace("\"sliding_window\": 7", "\"sliding_window\": null");
    }
    let _ = std::fs::remove_file(&out);
    convert(&Checkpoint::open(MISTRAL).unwrap(), &out, &Options { target, metadata: vec![("config.json".into(), config)], ..Options::default() }).unwrap();
    out
}

/// Mistral (SPEC §5i E4): a sliding window of 7 positions on the device against the CPU graph,
/// token by token (the CPU's one-token products) past the window; the GPU backend picks the graph
/// without `--engine graph`; without the window the logits differ.
#[test]
fn mistral_runs_on_the_device() {
    use rust_llm::graph::GraphCpu;
    use rust_llm::session::Backend;
    let Some(dev) = device() else { return };
    for target in [Target::Q8, Target::Q4, Target::Keep] {
        let dir = TempDir::new(&format!("graph-mistral-{target:?}"));
        let file = Rglm::open(mistral(&dir, target, true)).unwrap();
        assert!(matches!(GpuQwen3::load(&dev, &file, None), Err(Error::Config(m)) if m.contains("graph engine")));
        let cpu_model = GraphCpu.load(&file, None, None).unwrap();
        let backend = rust_cuda::llm::Gpu::new(0).unwrap();
        let gpu_model = backend.load(&file, None, None).unwrap();
        let (mut cpu, mut gpu) = (cpu_model.engine(64).unwrap(), gpu_model.engine(64).unwrap());
        let (mut worst, mut far, mut steps) = (0.0f64, 0, 0);
        let mut last = Vec::new();
        for t in tokens(30).into_iter().map(|t| t % 264) {
            let (a, b) = (cpu.forward(&[t]).unwrap(), gpu.forward(&[t]).unwrap());
            let e = rel_err(&b, &a);
            worst = worst.max(e);
            far += usize::from(e > 1e-5);
            steps += 1;
            last = b;
        }
        eprintln!("mistral {target:?}: largest relative logit error {worst:.2e}, {far} of {steps} steps beyond 1e-5");
        assert!(worst < 3e-2 && far <= (steps / 10).max(1), "{far} of {steps} beyond 1e-5, worst {worst}");
        // the same tokens without the window
        let dir2 = TempDir::new(&format!("graph-mistral-nowindow-{target:?}"));
        let open = GpuGraph::load(&dev, &Rglm::open(mistral(&dir2, target, false)).unwrap(), None).unwrap();
        let mut e = GpuGraphEngine::new(&open, 64).unwrap();
        let mut unwindowed = Vec::new();
        for t in tokens(30).into_iter().map(|t| t % 264) {
            unwindowed = e.forward(t).unwrap();
        }
        assert!(rel_err(&unwindowed, &last) > 1e-3, "the window changes the logits");
    }
}

/// Gemma 3 (SPEC §5i E4): the embedding scale, GELU gating, four norms per layer, two sliding
/// layers and a global one with their own RoPE tables, against the CPU graph token by token; the
/// GPU backend picks the graph by itself.
#[test]
fn gemma3_runs_on_the_device() {
    use rust_llm::graph::GraphCpu;
    use rust_llm::session::Backend;
    let Some(dev) = device() else { return };
    for target in [Target::Q8, Target::Q4, Target::Keep] {
        let dir = TempDir::new(&format!("graph-gemma3-{target:?}"));
        let out = dir.file();
        let config = std::fs::read_to_string(format!("{GEMMA3}/config.json")).unwrap();
        convert(&Checkpoint::open(GEMMA3).unwrap(), &out, &Options { target, metadata: vec![("config.json".into(), config)], ..Options::default() }).unwrap();
        let file = Rglm::open(&out).unwrap();
        assert!(matches!(GpuQwen3::load(&dev, &file, None), Err(Error::Config(m)) if m.contains("graph engine")));
        let cpu_model = GraphCpu.load(&file, None, None).unwrap();
        let backend = rust_cuda::llm::Gpu::new(0).unwrap();
        let gpu_model = backend.load(&file, None, None).unwrap();
        let (mut cpu, mut gpu) = (cpu_model.engine(64).unwrap(), gpu_model.engine(64).unwrap());
        let (mut worst, mut far, mut steps) = (0.0f64, 0, 0);
        for t in tokens(30).into_iter().map(|t| t % 264) {
            let (a, b) = (cpu.forward(&[t]).unwrap(), gpu.forward(&[t]).unwrap());
            let e = rel_err(&b, &a);
            worst = worst.max(e);
            far += usize::from(e > 1e-5);
            steps += 1;
        }
        eprintln!("gemma3 {target:?}: largest relative logit error {worst:.2e}, {far} of {steps} steps beyond 1e-5");
        assert!(worst < 3e-2 && far <= (steps / 10).max(1), "{far} of {steps} beyond 1e-5, worst {worst}");
    }
}

const QWEN3MOE: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../rust-llm/tests/fixtures/qwen3moe_tiny");
const MIXTRAL: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../rust-llm/tests/fixtures/mixtral_tiny");

fn fixture(dir: &TempDir, src: &str, target: Target) -> PathBuf {
    let out = dir.file();
    let config = std::fs::read_to_string(format!("{src}/config.json")).unwrap();
    let _ = std::fs::remove_file(&out);
    convert(&Checkpoint::open(src).unwrap(), &out, &Options { target, metadata: vec![("config.json".into(), config)], ..Options::default() }).unwrap();
    out
}

/// Mixtures of experts (SPEC §5i E4.4): Qwen3-MoE (a dense layer between two sparse ones) and
/// Mixtral against the CPU graph token by token; the GPU backend picks the graph by itself.
#[test]
fn mixtures_of_experts_run_on_the_device() {
    use rust_llm::graph::GraphCpu;
    use rust_llm::session::Backend;
    let Some(dev) = device() else { return };
    for (name, src) in [("qwen3-moe", QWEN3MOE), ("mixtral", MIXTRAL)] {
        for target in [Target::Q8, Target::Q4, Target::Keep] {
            let dir = TempDir::new(&format!("graph-{name}-{target:?}"));
            let file = Rglm::open(fixture(&dir, src, target)).unwrap();
            assert!(matches!(GpuQwen3::load(&dev, &file, None), Err(Error::Config(m)) if m.contains("graph engine")));
            let cpu_model = GraphCpu.load(&file, None, None).unwrap();
            let backend = rust_cuda::llm::Gpu::new(0).unwrap();
            let gpu_model = backend.load(&file, None, None).unwrap();
            let (mut cpu, mut gpu) = (cpu_model.engine(64).unwrap(), gpu_model.engine(64).unwrap());
            let (mut worst, mut far, mut steps) = (0.0f64, 0, 0);
            for t in tokens(30).into_iter().map(|t| t % 264) {
                let (a, b) = (cpu.forward(&[t]).unwrap(), gpu.forward(&[t]).unwrap());
                let e = rel_err(&b, &a);
                worst = worst.max(e);
                far += usize::from(e > 1e-5);
                steps += 1;
            }
            eprintln!("{name} {target:?}: largest relative logit error {worst:.2e}, {far} of {steps} steps beyond 1e-5");
            assert!(worst < 3e-2 && far <= (steps / 10).max(1), "{name} {target:?}: {far} of {steps} beyond 1e-5, worst {worst}");
        }
    }
}

/// Prompts in one call (SPEC §5i E5): every family and stored type, 200 tokens in passes of
/// [`rust_cuda::graph::PREFILL_CHUNK`] (one partial token tile), give the bits of feeding the same
/// tokens one by one, and so do the steps after them (equal caches and states).
#[test]
fn a_prompt_in_one_call_gives_the_bits_of_token_by_token() {
    let Some(dev) = device() else { return };
    let mut files: Vec<(String, TempDir, u32)> = Vec::new();
    for target in [Target::Q8, Target::Q4, Target::BF16] {
        for kind in [Kind::Qwen3Tied, Kind::Llama] {
            let dir = TempDir::new(&format!("prefill-{kind:?}-{target:?}"));
            model(&dir, kind, target);
            files.push((format!("{kind:?} {target:?}"), dir, VOCAB as u32));
        }
    }
    for target in [Target::Q8, Target::Keep] {
        let dir = TempDir::new(&format!("prefill-mistral-{target:?}"));
        mistral(&dir, target, true);
        files.push((format!("mistral {target:?}"), dir, 264));
        let dir = TempDir::new(&format!("prefill-gemma3-{target:?}"));
        let config = std::fs::read_to_string(format!("{GEMMA3}/config.json")).unwrap();
        convert(&Checkpoint::open(GEMMA3).unwrap(), &dir.file(), &Options { target, metadata: vec![("config.json".into(), config)], ..Options::default() }).unwrap();
        files.push((format!("gemma3 {target:?}"), dir, 264));
        let dir = TempDir::new(&format!("prefill-qwen35-{target:?}"));
        qwen35(&dir, target);
        files.push((format!("qwen3.5 {target:?}"), dir, 264));
        for (name, src) in [("qwen3-moe", QWEN3MOE), ("mixtral", MIXTRAL)] {
            let dir = TempDir::new(&format!("prefill-{name}-{target:?}"));
            fixture(&dir, src, target);
            files.push((format!("{name} {target:?}"), dir, 264));
        }
    }
    for (name, dir, vocab) in &files {
        let graph = GpuGraph::load(&dev, &Rglm::open(dir.file()).unwrap(), None).unwrap();
        let (mut whole, mut single) = (GpuGraphEngine::new(&graph, 256).unwrap(), GpuGraphEngine::new(&graph, 256).unwrap());
        assert_eq!(whole.chunk(), rust_cuda::graph::PREFILL_CHUNK);
        let prompt: Vec<u32> = tokens(200).into_iter().map(|t| t % vocab).collect();
        let a = whole.forward_all(&prompt).unwrap();
        for &t in &prompt[..199] {
            single.advance(t).unwrap();
        }
        let b = single.forward(prompt[199]).unwrap();
        assert_eq!(bits(&a), bits(&b), "{name}: the prompt");
        for t in tokens(5) {
            let t = t % vocab;
            assert_eq!(bits(&whole.forward(t).unwrap()), bits(&single.forward(t).unwrap()), "{name}: a step after the prompt");
        }
        assert!(matches!(whole.forward_all(&[1; 52]), Err(Error::Config(_))), "{name}: beyond the context");
        assert_eq!(whole.len(), 205);
    }
}

#[test]
fn the_engine_flag() {
    let args = |s: &str| s.split_whitespace().map(String::from).collect::<Vec<_>>();
    assert_eq!(parse(&args("chat --model m --engine graph")).unwrap().engine, EngineChoice::Graph);
    assert_eq!(parse(&args("eval --model m --file q")).unwrap().engine, EngineChoice::Default);
    assert!(matches!(parse(&args("chat --model m --engine x")), Err(Error::Llm(rust_llm::Error::Config(_)))));
    assert!(rust_cuda::llm::USAGE.contains("--engine graph"));
}
