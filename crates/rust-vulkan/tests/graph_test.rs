//! The Vulkan graph executor (SPEC §5i E6). On `Q8_0` Qwen3 (tied and untied) and Llama files a
//! rust-llm graph run on the device gives `GpuDecoder`'s logits bit for bit (every operation is the
//! decoder's dispatch, in the decoder's order), also with a limited output vocabulary, prompts and
//! truncation. Every other stored type (`Q4_0`, bf16, `f32`) and family (Qwen3.5, Mistral with a
//! sliding window, Gemma 3) is compared with the CPU graph token by token, within rounding (the
//! device's division, `exp`, `log`, `tanh` and `f32` norms; an 8-bit activation quant on a rounding
//! boundary may move one step by about a percent). Skips without Vulkan or shaderc unless
//! `RUST_VULKAN_REQUIRED=1`.

use std::path::{Path, PathBuf};

use rust_llm::checkpoint::Checkpoint;
use rust_llm::convert::{convert, Options, Target};
use rust_llm::graph::GraphCpu;
use rust_llm::rglm::Rglm;
use rust_llm::session::{Backend, Engine, Model};
use rust_vulkan::{Device, Error, GpuDecoder, GpuQwen3, Ops, VkGraph, VkGraphEngine};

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
        let dir = std::env::temp_dir().join(format!("rust-vulkan-graph-{tag}-{}", std::process::id()));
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
    /// Qwen3 with a hidden width of 8 blocks of 32 (so every lane chain of a product holds
    /// terms; at 64 wide the last two are empty) and an intermediate width of 50 blocks, so the
    /// prompt products' x tiles (shared memory, 24 blocks) come in several pieces and a partial one.
    Wide,
}

const VOCAB: usize = 300;

/// A random model with every width a multiple of 32, converted to `.rglm` with `target`.
fn model(dir: &TempDir, kind: Kind, target: Target) -> PathBuf {
    let ff = if kind == Kind::Wide { 1600 } else { 96 };
    let d = if kind == Kind::Wide { 256 } else { 64 };
    let (v, heads, kv, hd, layers) = (VOCAB, 4usize, 2usize, 16usize, 2usize);
    let tied = !matches!(kind, Kind::Qwen3 | Kind::Wide);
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
    out
}

const FIXTURES: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../rust-llm/tests/fixtures");

/// A rust-llm fixture model (`qwen35_tiny`, `mistral_tiny`, `gemma3_tiny`) converted with `target`,
/// its config edited by `edit`.
fn fixture(dir: &TempDir, name: &str, target: Target, edit: &dyn Fn(String) -> String) -> PathBuf {
    let src = format!("{FIXTURES}/{name}");
    let config = edit(std::fs::read_to_string(format!("{src}/config.json")).unwrap());
    let options = Options { target, metadata: vec![("config.json".into(), config)], skip_prefixes: vec!["model.visual.".into()], ..Options::default() };
    let out = dir.file();
    let _ = std::fs::remove_file(&out);
    convert(&Checkpoint::open(&src).unwrap(), &out, &options).unwrap();
    out
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

fn tokens(n: usize) -> Vec<u32> {
    (0..n).map(|i| ((i * 37 + 11) % VOCAB) as u32).collect()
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

/// Steps within rounding of the CPU, and how far a step may move when an activation quant flips.
const CLOSE: f64 = 1e-5;
const FLIP: f64 = 3e-2;
/// How far a step of a mixture of experts may move when a flipped quant sends a token to another
/// expert (larger than [`FLIP`]: the routing is discrete).
const ROUTE_FLIP: f64 = 0.2;

/// Collects the relative errors of steps; every step must be within [`FLIP`] and at most a tenth
/// of them (at least one) beyond [`CLOSE`].
#[derive(Default)]
struct Errors {
    worst: f64,
    far: usize,
    steps: usize,
}

impl Errors {
    fn add(&mut self, gpu: &[f32], cpu: &[f32]) {
        let e = rel_err(gpu, cpu);
        if std::env::var("GRAPH_DEBUG").is_ok() {
            eprintln!("step {}: {e:.2e}", self.steps);
        }
        self.worst = self.worst.max(e);
        self.far += usize::from(e > CLOSE);
        self.steps += 1;
    }

    fn check(&self, what: &str) {
        self.check_with(what, 10);
    }

    /// [`Errors::check`] with at most `1 / part` of the steps (at least one) beyond [`CLOSE`].
    fn check_with(&self, what: &str, part: usize) {
        eprintln!("{what}: largest relative logit error {:.2e}, {} of {} steps beyond {CLOSE}", self.worst, self.far, self.steps);
        assert!(self.worst < FLIP && self.far <= (self.steps / part).max(1), "{what}: {} of {} steps beyond {CLOSE}, worst {}", self.far, self.steps, self.worst);
    }
}

/// The CPU graph fed one token at a time (several tokens at once would take GEMM on x86).
fn cpu_forward(e: &mut dyn Engine, tokens: &[u32]) -> Vec<f32> {
    let mut logits = Vec::new();
    for &t in tokens {
        logits = e.forward(&[t]).unwrap();
    }
    logits
}

#[test]
fn the_graph_gives_the_decoder_bits() {
    let Some(ops) = ops() else { return };
    let ids: Vec<u32> = (0..VOCAB as u32).filter(|i| i % 3 != 1).collect();
    for kind in [Kind::Qwen3Tied, Kind::Qwen3, Kind::Llama] {
        let dir = TempDir::new(&format!("bits-{kind:?}"));
        let file = Rglm::open(model(&dir, kind, Target::Q8)).unwrap();
        for vocab in [None, Some(&ids[..])] {
            let decoder_model = GpuQwen3::load(&ops, &file, vocab).unwrap();
            let graph = VkGraph::load(&ops, &file, vocab).unwrap();
            assert_eq!(graph.config(), decoder_model.config());
            assert_eq!(graph.device_bytes(), decoder_model.device_bytes(), "the same weights on the device");
            let (mut a, mut b) = (GpuDecoder::new(&decoder_model, 64).unwrap(), VkGraphEngine::new(&graph, 64).unwrap());
            // loading compiles every kernel the graph dispatches, so its tokens compile none
            let compiled = ops.compiled();
            for t in tokens(40) {
                assert_eq!(bits(&a.forward(t).unwrap()), bits(&b.forward(t).unwrap()), "{kind:?} vocab {} at {}", vocab.is_some(), b.len());
            }
            assert_eq!(ops.compiled(), compiled, "a token compiled a kernel");
        }
    }
}

#[test]
fn prompts_truncation_and_errors() {
    let Some(ops) = ops() else { return };
    let dir = TempDir::new("engine");
    let file = Rglm::open(model(&dir, Kind::Qwen3, Target::Q8)).unwrap();
    let graph = VkGraph::load(&ops, &file, None).unwrap();
    let decoder_model = GpuQwen3::load(&ops, &file, None).unwrap();
    let (mut a, mut b) = (decoder_model.engine(32).unwrap(), graph.engine(32).unwrap());
    let toks = tokens(9);
    assert_eq!(bits(&a.forward(&toks).unwrap()), bits(&b.forward(&toks).unwrap()), "a prompt in one call");
    assert_eq!((a.truncate(4), b.truncate(4)), (4, 4));
    assert_eq!(bits(&a.forward(&[5, 6]).unwrap()), bits(&b.forward(&[5, 6]).unwrap()), "after truncation");
    assert!(matches!(b.forward(&[]), Err(rust_llm::Error::Config(_))));
    assert!(matches!(b.forward(&[VOCAB as u32]), Err(rust_llm::Error::Config(_))));
    assert!(matches!(b.forward(&[1; 40]), Err(rust_llm::Error::Config(_))));
    for context in [0, 257] {
        assert!(matches!(VkGraphEngine::new(&graph, context), Err(Error::Config(_))), "context {context}");
    }
    let mut e = VkGraphEngine::new(&graph, 1).unwrap();
    e.forward(1).unwrap();
    assert!(matches!(e.forward(2), Err(Error::Config(_))), "the cache is full");
    assert_eq!(e.len(), 1);
}

/// `Q4_0`, bf16 and `f32` matrices (the decoder takes only `Q8_0`) against the CPU graph, on three
/// token sequences each. A flipped activation quant is written into the KV cache, so every later
/// step of that sequence stays about a percent away (Adreno 512, Llama Q4, 2026-12-26: steps 9–25 at
/// 6e-3…1.6e-2 after steps ≤ 3e-7; its inexact division flips more often than Intel's or lavapipe's).
/// (and may come back under [`CLOSE`] by chance). So: every step within [`FLIP`], and at least one
/// sequence of the three within [`CLOSE`] throughout (a fault at a fixed position would move all three).
#[test]
fn every_stored_type_runs_on_the_device() {
    let Some(ops) = ops() else { return };
    for target in [Target::Q4, Target::BF16, Target::Keep] {
        for kind in [Kind::Qwen3Tied, Kind::Qwen3, Kind::Llama] {
            let what = format!("{kind:?} {target:?}");
            let dir = TempDir::new(&format!("types-{kind:?}-{target:?}"));
            let file = Rglm::open(model(&dir, kind, target)).unwrap();
            if target != Target::Q8 {
                assert!(matches!(GpuQwen3::load(&ops, &file, None), Err(Error::Config(_))), "the decoder takes only Q8");
            }
            let cpu_model = GraphCpu.load(&file, None, None).unwrap();
            let graph = VkGraph::load(&ops, &file, None).unwrap();
            let mut clean = 0;
            for shift in 0..3 {
                let (mut cpu, mut gpu) = (cpu_model.engine(64).unwrap(), graph.engine(64).unwrap());
                let mut errors = vec![rel_err(&gpu.forward(&[1, 2, 3]).unwrap(), &cpu_forward(&mut *cpu, &[1, 2, 3]))];
                for t in tokens(25 + 34 * shift).into_iter().skip(34 * shift) {
                    errors.push(rel_err(&gpu.forward(&[t]).unwrap(), &cpu.forward(&[t]).unwrap()));
                }
                let worst = errors.iter().cloned().fold(0.0, f64::max);
                let first = errors.iter().position(|&e| e > CLOSE);
                eprintln!("{what}, sequence {shift}: largest relative logit error {worst:.2e}, first step beyond {CLOSE}: {first:?}");
                assert!(worst < FLIP, "{what}, sequence {shift}: worst {worst}");
                clean += usize::from(first.is_none());
            }
            assert!(clean >= 1, "{what}: no sequence stays within {CLOSE}");
        }
    }
}

/// Qwen3.5 (DeltaNet, gated attention, partial RoPE) in Q8, Q4, bf16 and f32 files (the tiny
/// model's `down` matrices are 40 wide, so they stay f32 in every file), for prompts, steps and
/// truncation to saved states. A quant flip also moves the DeltaNet states, so the next step can
/// stay beyond 1e-5 too (Intel UHD, Q8, 2026-12-26: steps 13 and 16 at 1.2e-2 and 6.5e-3 with step
/// 14 at 2.2e-5 after them, the rest ≤ 4e-6): up to a fifth of the steps may be beyond 1e-5.
#[test]
fn qwen35_runs_on_the_device() {
    let Some(ops) = ops() else { return };
    let only = std::env::var("GRAPH_TARGET").ok();
    for target in [Target::Q8, Target::Q4, Target::BF16, Target::Keep] {
        if only.as_ref().is_some_and(|o| *o != format!("{target:?}")) {
            continue;
        }
        let dir = TempDir::new(&format!("qwen35-{target:?}"));
        let file = Rglm::open(fixture(&dir, "qwen35_tiny", target, &|c| c)).unwrap();
        let cpu_model = GraphCpu.load(&file, None, None).unwrap();
        let graph = VkGraph::load(&ops, &file, None).unwrap();
        let (mut cpu, mut gpu) = (cpu_model.engine(64).unwrap(), graph.engine(64).unwrap());
        let mut errors = Errors::default();
        // several tokens in one call on both, so both save their states
        errors.add(&gpu.forward(&[1, 2, 3, 4, 5]).unwrap(), &cpu.forward(&[1, 2, 3, 4, 5]).unwrap());
        for t in tokens(20).into_iter().map(|t| t % 264) {
            errors.add(&gpu.forward(&[t]).unwrap(), &cpu.forward(&[t]).unwrap());
        }
        errors.add(&gpu.forward(&[7, 8, 9]).unwrap(), &cpu.forward(&[7, 8, 9]).unwrap());
        for len in [27, 24, 5, 3] {
            assert_eq!(gpu.truncate(len), cpu.truncate(len), "truncate {len} ({target:?})");
            errors.add(&gpu.forward(&[11, 12]).unwrap(), &cpu.forward(&[11, 12]).unwrap());
        }
        errors.check_with(&format!("qwen3.5 {target:?}"), 5);
    }
}

/// Mistral's sliding window of 7 positions, past the window, token by token; without the window
/// the logits differ.
#[test]
fn phi3_runs_on_the_device() {
    // fused qkv_proj / gate_up_proj split when loaded, partial RoPE, a window of 7
    let Some(ops) = ops() else { return };
    for target in [Target::Q8, Target::Q4, Target::Keep] {
        let dir = TempDir::new(&format!("phi3-{target:?}"));
        let file = Rglm::open(fixture(&dir, "phi3_tiny", target, &|c| c)).unwrap();
        assert!(matches!(GpuQwen3::load(&ops, &file, None), Err(Error::Config(_))), "the decoder refuses Phi-3");
        let cpu_model = GraphCpu.load(&file, None, None).unwrap();
        let graph = VkGraph::load(&ops, &file, None).unwrap();
        let (mut cpu, mut gpu) = (cpu_model.engine(64).unwrap(), graph.engine(64).unwrap());
        let mut errors = Errors::default();
        for t in tokens(30).into_iter().map(|t| t % 264) {
            errors.add(&gpu.forward(&[t]).unwrap(), &cpu.forward(&[t]).unwrap());
        }
        errors.check(&format!("phi3 {target:?}"));
    }
}

#[test]
fn mistral_runs_on_the_device() {
    let Some(ops) = ops() else { return };
    for target in [Target::Q8, Target::Q4, Target::Keep] {
        let dir = TempDir::new(&format!("mistral-{target:?}"));
        let file = Rglm::open(fixture(&dir, "mistral_tiny", target, &|c| c)).unwrap();
        assert!(matches!(GpuQwen3::load(&ops, &file, None), Err(Error::Config(_))), "the decoder refuses Mistral");
        let cpu_model = GraphCpu.load(&file, None, None).unwrap();
        let graph = VkGraph::load(&ops, &file, None).unwrap();
        let (mut cpu, mut gpu) = (cpu_model.engine(64).unwrap(), graph.engine(64).unwrap());
        let mut errors = Errors::default();
        let mut last = Vec::new();
        for t in tokens(30).into_iter().map(|t| t % 264) {
            last = gpu.forward(&[t]).unwrap();
            errors.add(&last, &cpu.forward(&[t]).unwrap());
        }
        errors.check(&format!("mistral {target:?}"));
        let dir2 = TempDir::new(&format!("mistral-open-{target:?}"));
        let open = VkGraph::load(&ops, &Rglm::open(fixture(&dir2, "mistral_tiny", target, &|c| c.replace("\"sliding_window\": 7", "\"sliding_window\": null"))).unwrap(), None).unwrap();
        let mut e = VkGraphEngine::new(&open, 64).unwrap();
        let mut unwindowed = Vec::new();
        for t in tokens(30).into_iter().map(|t| t % 264) {
            unwindowed = e.forward(t).unwrap();
        }
        assert!(rel_err(&unwindowed, &last) > 1e-3, "the window changes the logits");
    }
}

/// Gemma 3: the embedding scale, GELU gating, four norms per layer, sliding and global layers
/// with their own RoPE tables.
#[test]
fn gemma3_runs_on_the_device() {
    let Some(ops) = ops() else { return };
    for target in [Target::Q8, Target::Q4, Target::Keep] {
        let dir = TempDir::new(&format!("gemma3-{target:?}"));
        let file = Rglm::open(fixture(&dir, "gemma3_tiny", target, &|c| c)).unwrap();
        let cpu_model = GraphCpu.load(&file, None, None).unwrap();
        let graph = VkGraph::load(&ops, &file, None).unwrap();
        let (mut cpu, mut gpu) = (cpu_model.engine(64).unwrap(), graph.engine(64).unwrap());
        let mut errors = Errors::default();
        for t in tokens(30).into_iter().map(|t| t % 264) {
            errors.add(&gpu.forward(&[t]).unwrap(), &cpu.forward(&[t]).unwrap());
        }
        errors.check(&format!("gemma3 {target:?}"));
    }
}

/// A prompt in one call (passes of up to `PREFILL_CHUNK` rows) against the same prompt token by
/// token on the same device: logits bit for bit, and so are the caches and recurrent states (the
/// steps after the prompt, a second multi-token call and a truncation to a saved state give the
/// same bits too). 75 tokens: two full passes and a partial one; Mistral's window of 7 spans the
/// passes' borders.
#[test]
fn a_prompt_in_one_call_gives_the_bits_of_token_by_token() {
    let Some(ops) = ops() else { return };
    let check = |what: &str, file: &Rglm, vocab: usize| {
        let graph = VkGraph::load(&ops, file, None).unwrap();
        let (mut a, mut b) = (VkGraphEngine::new(&graph, 128).unwrap(), VkGraphEngine::new(&graph, 128).unwrap());
        assert!(a.chunk() > 1 && a.chunk() < 75, "{what}: chunk {}", a.chunk());
        let ids = |n: usize, skip: usize| -> Vec<u32> { tokens(n + skip).into_iter().skip(skip).map(|t| t % vocab as u32).collect() };
        let prompt = ids(75, 0);
        assert_eq!(bits(&a.forward_all(&prompt).unwrap()), bits(&b.forward_one_by_one(&prompt).unwrap()), "{what}: the prompt");
        for t in ids(4, 80) {
            assert_eq!(bits(&a.forward(t).unwrap()), bits(&b.forward(t).unwrap()), "{what}: a step at {}", a.len());
        }
        let more = ids(40, 90);
        assert_eq!(bits(&a.forward_all(&more).unwrap()), bits(&b.forward_one_by_one(&more).unwrap()), "{what}: a second call");
        assert_eq!(a.truncate(100).unwrap(), b.truncate(100).unwrap(), "{what}: truncation");
        assert_eq!(bits(&a.forward_all(&[5, 6, 7]).unwrap()), bits(&b.forward_one_by_one(&[5, 6, 7]).unwrap()), "{what}: after truncation at {}", a.len());
        let compiled = ops.compiled();
        a.forward_all(&[1, 2]).unwrap();
        assert_eq!(ops.compiled(), compiled, "{what}: a pass compiled a kernel");
    };
    // prompt products with float quants and, where the device has them, integer dot products
    let modes: &[bool] = if ops.device().info().integer_dot_product { &[false, true] } else { &[false] };
    for &int_dot in modes {
        ops.set_integer_dot_product(int_dot).unwrap();
        for target in [Target::Q8, Target::Q4, Target::BF16, Target::Keep] {
            for kind in [Kind::Qwen3Tied, Kind::Qwen3, Kind::Llama, Kind::Wide] {
                let dir = TempDir::new(&format!("passes-{kind:?}-{target:?}-{int_dot}"));
                check(&format!("{kind:?} {target:?} (integer dot {int_dot})"), &Rglm::open(model(&dir, kind, target)).unwrap(), VOCAB);
            }
            for name in ["qwen35_tiny", "mistral_tiny", "gemma3_tiny", "phi3_tiny", "qwen3moe_tiny", "mixtral_tiny"] {
                let dir = TempDir::new(&format!("passes-{name}-{target:?}-{int_dot}"));
                check(&format!("{name} {target:?} (integer dot {int_dot})"), &Rglm::open(fixture(&dir, name, target, &|c| c)).unwrap(), 264);
            }
        }
    }
}

/// A bf16 KV cache (`VkGraph::set_kv_precision`) follows the CPU model with the same cache
/// (`rust_llm::qwen3::KvPrecision::Bf16`: keys and values rounded once when stored) within rounding,
/// differs from the f32 cache, and keeps prompts equal to token by token bit for bit. The decoder
/// keeps an f32 cache and says where a bf16 one runs.
#[test]
fn a_bf16_kv_cache_follows_the_cpu_and_keeps_prompt_bits() {
    use rust_llm::qwen3::KvPrecision;
    let Some(ops) = ops() else { return };
    for target in [Target::Q8, Target::BF16, Target::Keep] {
        for kind in [Kind::Qwen3Tied, Kind::Qwen3, Kind::Llama] {
            let what = format!("{kind:?} {target:?} bf16 cache");
            let dir = TempDir::new(&format!("kv16-{kind:?}-{target:?}"));
            let file = Rglm::open(model(&dir, kind, target)).unwrap();
            let mut cpu_model = rust_llm::session::Cpu.load(&file, None, None).unwrap();
            cpu_model.set_kv_precision(KvPrecision::Bf16).unwrap();
            let mut graph = VkGraph::load(&ops, &file, None).unwrap();
            let prompt = tokens(20);
            let f32_logits = VkGraphEngine::new(&graph, 64).unwrap().forward_all(&prompt).unwrap();
            graph.set_kv_precision(KvPrecision::Bf16).unwrap();
            assert_eq!(graph.kv_precision(), KvPrecision::Bf16);
            let mut clean = 0;
            for shift in 0..3 {
                let (mut cpu, mut gpu) = (cpu_model.engine(64).unwrap(), VkGraphEngine::new(&graph, 64).unwrap());
                let mut errors = vec![rel_err(&gpu.forward_all(&[1, 2, 3]).unwrap(), &cpu_forward(&mut *cpu, &[1, 2, 3]))];
                for t in tokens(25 + 34 * shift).into_iter().skip(34 * shift) {
                    errors.push(rel_err(&gpu.forward(t).unwrap(), &cpu.forward(&[t]).unwrap()));
                }
                let worst = errors.iter().cloned().fold(0.0, f64::max);
                let first = errors.iter().position(|&e| e > CLOSE);
                eprintln!("{what}, sequence {shift}: largest relative logit error {worst:.2e}, first step beyond {CLOSE}: {first:?}");
                assert!(worst < FLIP, "{what}, sequence {shift}: worst {worst}");
                clean += usize::from(first.is_none());
            }
            assert!(clean >= 1, "{what}: no sequence stays within {CLOSE}");
            // the cache's precision changes the logits
            let bf16_logits = VkGraphEngine::new(&graph, 64).unwrap().forward_all(&prompt).unwrap();
            assert_ne!(bits(&bf16_logits), bits(&f32_logits), "{what}: same logits as the f32 cache");
        }
    }
    let check_prompt = |what: &str, file: &Rglm, vocab: usize| {
        let mut graph = VkGraph::load(&ops, file, None).unwrap();
        graph.set_kv_precision(KvPrecision::Bf16).unwrap();
        let (mut a, mut b) = (VkGraphEngine::new(&graph, 128).unwrap(), VkGraphEngine::new(&graph, 128).unwrap());
        let ids = |n: usize, skip: usize| -> Vec<u32> { tokens(n + skip).into_iter().skip(skip).map(|t| t % vocab as u32).collect() };
        let prompt = ids(75, 0);
        assert_eq!(bits(&a.forward_all(&prompt).unwrap()), bits(&b.forward_one_by_one(&prompt).unwrap()), "{what}: the prompt");
        for t in ids(4, 80) {
            assert_eq!(bits(&a.forward(t).unwrap()), bits(&b.forward(t).unwrap()), "{what}: a step at {}", a.len());
        }
        assert_eq!(a.truncate(60).unwrap(), b.truncate(60).unwrap(), "{what}: truncation");
        let more = ids(30, 90);
        assert_eq!(bits(&a.forward_all(&more).unwrap()), bits(&b.forward_one_by_one(&more).unwrap()), "{what}: after truncation");
    };
    for kind in [Kind::Qwen3, Kind::Llama, Kind::Wide] {
        let dir = TempDir::new(&format!("kv16-passes-{kind:?}"));
        check_prompt(&format!("{kind:?} Q8 bf16 cache"), &Rglm::open(model(&dir, kind, Target::Q8)).unwrap(), VOCAB);
    }
    for name in ["qwen35_tiny", "mistral_tiny", "phi3_tiny"] {
        let dir = TempDir::new(&format!("kv16-passes-{name}"));
        check_prompt(&format!("{name} Q8 bf16 cache"), &Rglm::open(fixture(&dir, name, Target::Q8, &|c| c)).unwrap(), 264);
    }
    let dir = TempDir::new("kv16-decoder");
    let mut decoder: Box<dyn Model> = Box::new(GpuQwen3::load(&ops, &Rglm::open(model(&dir, Kind::Qwen3, Target::Q8)).unwrap(), None).unwrap());
    decoder.set_kv_precision(KvPrecision::F32).unwrap();
    match decoder.set_kv_precision(KvPrecision::Bf16) {
        Err(rust_llm::Error::Config(m)) => assert!(m.contains("--engine graph"), "{m}"),
        other => panic!("the decoder took a bf16 cache: {other:?}"),
    }
}

/// Mixtures of experts (SPEC §5i E4.4): Qwen3-MoE (a dense layer between two sparse ones, experts
/// 24 wide) and Mixtral against the CPU graph token by token, in every stored type; prompts keep
/// the bits of token by token (`a_prompt_in_one_call_gives_the_bits_of_token_by_token`).
#[test]
fn mixtures_of_experts_run_on_the_device() {
    let Some(ops) = ops() else { return };
    for name in ["qwen3moe_tiny", "mixtral_tiny"] {
        for target in [Target::Q8, Target::Q4, Target::BF16, Target::Keep] {
            let dir = TempDir::new(&format!("moe-{name}-{target:?}"));
            let file = Rglm::open(fixture(&dir, name, target, &|c| c)).unwrap();
            assert!(matches!(GpuQwen3::load(&ops, &file, None), Err(Error::Config(_))), "the decoder refuses {name}");
            let cpu_model = GraphCpu.load(&file, None, None).unwrap();
            let graph = VkGraph::load(&ops, &file, None).unwrap();
            // a quantised activation at a rounding boundary (the device's division) can flip, and the
            // routing is discrete: the flip moves a token to another expert and cascades through the
            // KV cache, so of three sequences one must stay close throughout
            let mut close = 0;
            for shift in 0..3 {
                let (mut cpu, mut gpu) = (cpu_model.engine(64).unwrap(), graph.engine(64).unwrap());
                let mut errors = Errors::default();
                for t in tokens(30 + 34 * shift).into_iter().skip(34 * shift).map(|t| t % 264) {
                    errors.add(&gpu.forward(&[t]).unwrap(), &cpu.forward(&[t]).unwrap());
                }
                eprintln!("{name} {target:?}, sequence {shift}: largest relative logit error {:.2e}, {} of {} steps beyond {CLOSE}", errors.worst, errors.far, errors.steps);
                assert!(errors.worst < ROUTE_FLIP, "{name} {target:?}, sequence {shift}: worst {}", errors.worst);
                close += usize::from(errors.far <= (errors.steps / 10).max(1));
            }
            assert!(close >= 1, "{name} {target:?}: no sequence stays close");
        }
    }
}
