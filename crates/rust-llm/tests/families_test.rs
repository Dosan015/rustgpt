//! The model families that only the graph engine runs (SPEC §5i E4), each on a tiny random
//! checkpoint from `tests/fixtures/gen_*_tiny.py` against the f64 numpy reference
//! (`qwen3_reference.py`, itself checked against transformers), plus their configuration cases.

mod common;

use common::TempDir;
use rust_gpt::dataset::json::{self, Json};
use rust_llm::checkpoint::Checkpoint;
use rust_llm::convert::{convert, Options, Target};
use rust_llm::graph::{Graph, Op};
use rust_llm::qwen3::{Architecture, Qwen3, Qwen3Config};
use rust_llm::rglm::Rglm;
use rust_llm::session::{Backend, Cpu};
use rust_llm::Error;

const MISTRAL: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/mistral_tiny");

fn floats(v: &Json) -> Vec<f64> {
    v.as_array().unwrap().iter().map(|x| x.as_f64().unwrap()).collect()
}

fn max_gap(got: &[f32], want: &[f64]) -> f64 {
    assert_eq!(got.len(), want.len());
    got.iter().zip(want).map(|(&g, &w)| (f64::from(g) - w).abs()).fold(0.0, f64::max)
}

fn convert_fixture(dir: &TempDir, src: &str, target: Target) -> std::path::PathBuf {
    let out = dir.join("m.rglm");
    let config = std::fs::read_to_string(format!("{src}/config.json")).unwrap();
    let options = Options { target, metadata: vec![("config.json".into(), config)], ..Options::default() };
    convert(&Checkpoint::open(src).unwrap(), &out, &options).unwrap();
    out
}

/// The fixture's logits after its whole prompt in one call, and after three tokens and then one
/// token at a time, against the reference.
fn matches_reference(src: &str, what: &str, tolerance: f64) {
    let expected = json::parse(&std::fs::read_to_string(format!("{src}/expected.json")).unwrap()).unwrap();
    let prompt: Vec<u32> = expected.get("prompt").unwrap().as_array().unwrap().iter().map(|v| v.as_usize().unwrap() as u32).collect();
    let (want, want_prefix) = (floats(expected.get("logits").unwrap()), floats(expected.get("prefix_logits").unwrap()));
    for target in [Target::Keep, Target::F32] {
        let dir = TempDir::new("families");
        let graph = Graph::load(&Rglm::open(convert_fixture(&dir, src, target)).unwrap(), None).unwrap();
        let mut state = graph.new_state();
        let gap = max_gap(&graph.run_cpu(&prompt, &mut state).unwrap(), &want);
        assert!(gap < tolerance, "{what} {target:?} prompt: {gap}");
        let mut state = graph.new_state();
        let gap = max_gap(&graph.run_cpu(&prompt[..3], &mut state).unwrap(), &want_prefix);
        assert!(gap < tolerance, "{what} {target:?} prefix: {gap}");
        let mut last = Vec::new();
        for &t in &prompt[3..] {
            last = graph.run_cpu(&[t], &mut state).unwrap();
        }
        let gap = max_gap(&last, &want);
        assert!(gap < tolerance, "{what} {target:?} one by one: {gap}");
    }
}

#[test]
fn mistral_matches_the_reference() {
    // logits reach ±6 after 80 positions: 5e-5 is a few f32 roundings
    matches_reference(MISTRAL, "mistral", 5e-5);
}

#[test]
fn mistral_has_a_window_and_its_own_head_width() {
    let dir = TempDir::new("mistral-config");
    let file = Rglm::open(convert_fixture(&dir, MISTRAL, Target::Q8)).unwrap();
    let c = Qwen3Config::from_rglm(&file).unwrap();
    assert_eq!((c.architecture, c.head_dim, c.windows.clone(), c.tie_word_embeddings), (Architecture::Mistral, 12, vec![Some(7); 2], false));
    assert!(c.architecture.graph_only());
    let g = Graph::load(&file, None).unwrap();
    let windows: Vec<_> = g.nodes.iter().filter_map(|n| if let Op::Attention { window, scale, .. } = n.op { Some((window, scale)) } else { None }).collect();
    assert_eq!(windows, vec![(Some(7), 1.0 / 12f32.sqrt()); 2]);
    assert!(!g.nodes.iter().any(|n| matches!(n.op, Op::RmsNorm { group: 12, .. })), "no per-head norms");
    // the default engine refuses it; the CPU backend runs it on the graph, with the graph's bits
    assert!(matches!(Qwen3::load(&file), Err(Error::Config(m)) if m.contains("graph engine")));
    let model = Cpu.load(&file, None, None).unwrap();
    let mut engine = model.engine(64).unwrap();
    let mut state = g.new_state();
    let prompt: Vec<u32> = (0..20).map(|i| (i * 13 + 1) % 264).collect();
    let bits = |v: Vec<f32>| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    assert_eq!(bits(engine.forward(&prompt).unwrap()), bits(g.run_cpu(&prompt, &mut state).unwrap()));
    assert!(matches!(Cpu.load(&file, Some(std::path::Path::new("a.lora")), None), Err(Error::Config(m)) if m.contains("adapter")));
}

/// Without the window the long prompt gives clearly different logits, so the test above checks it.
#[test]
fn mistral_window_matters() {
    let expected = json::parse(&std::fs::read_to_string(format!("{MISTRAL}/expected.json")).unwrap()).unwrap();
    let prompt: Vec<u32> = expected.get("prompt").unwrap().as_array().unwrap().iter().map(|v| v.as_usize().unwrap() as u32).collect();
    let dir = TempDir::new("mistral-nowindow");
    let out = dir.join("m.rglm");
    let config = std::fs::read_to_string(format!("{MISTRAL}/config.json")).unwrap().replace("\"sliding_window\": 7", "\"sliding_window\": null");
    convert(&Checkpoint::open(MISTRAL).unwrap(), &out, &Options { target: Target::Keep, metadata: vec![("config.json".into(), config)], ..Options::default() }).unwrap();
    let graph = Graph::load(&Rglm::open(&out).unwrap(), None).unwrap();
    let logits = graph.run_cpu(&prompt, &mut graph.new_state()).unwrap();
    assert!(max_gap(&logits, &floats(expected.get("logits").unwrap())) > 1e-2);
}

#[test]
fn mistral_configuration_cases() {
    let base = std::fs::read_to_string(format!("{MISTRAL}/config.json")).unwrap();
    let parse = |s: &str| Qwen3Config::from_json(s);
    // transformers' default window when the field is missing
    let missing = base.replace("\"sliding_window\": 7,", "");
    assert_eq!(parse(&missing).unwrap().windows, vec![Some(4096); 2]);
    assert_eq!(parse(&base.replace("\"sliding_window\": 7", "\"sliding_window\": null")).unwrap().windows, vec![None; 2]);
    assert!(matches!(parse(&base.replace("\"sliding_window\": 7", "\"sliding_window\": 0")), Err(Error::Format(m)) if m.contains("sliding_window")));
    // no head_dim: hidden / heads
    assert_eq!(parse(&base.replace("\"head_dim\": 12,", "")).unwrap().head_dim, 8);
    assert!(matches!(parse(&base.replace("\"num_hidden_layers\": 2,", "\"num_hidden_layers\": 2, \"layer_types\": [],")), Err(Error::Config(m)) if m.contains("layer_types")));
    // the other families have no window
    let qwen3 = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/qwen3_tiny/config.json")).unwrap();
    assert!(parse(&qwen3).unwrap().windows.iter().all(Option::is_none));
}

const GEMMA3: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/gemma3_tiny");

#[test]
fn gemma3_matches_the_reference() {
    // logits reach ±6 after 80 positions; the reference is within 7e-7 of transformers
    matches_reference(GEMMA3, "gemma3", 5e-5);
}

#[test]
fn gemma3_graph_has_its_layers() {
    let dir = TempDir::new("gemma3-config");
    let file = Rglm::open(convert_fixture(&dir, GEMMA3, Target::Q8)).unwrap();
    let c = Qwen3Config::from_rglm(&file).unwrap();
    assert_eq!((c.architecture, c.head_dim, c.windows.clone(), c.tie_word_embeddings), (Architecture::Gemma3, 12, vec![Some(7), Some(7), None], true));
    let g3 = c.gemma.clone().unwrap();
    assert_eq!((g3.sliding.clone(), g3.global_theta, g3.global_factor, g3.local_theta, g3.local_factor, g3.query_pre_attn_scalar, g3.multimodal), (vec![true, true, false], 1e6, 4.0, 1e4, 1.0, 16.0, false));
    assert!(c.architecture.graph_only());
    let g = Graph::load(&file, None).unwrap();
    assert_eq!(g.rope_tables.len(), 2);
    assert_eq!(g.rope_tables[0][1], 1e6f64.powf(-2.0 / 12.0) / 4.0);
    assert_eq!(g.rope_tables[1][1], 1e4f64.powf(-2.0 / 12.0));
    let tables: Vec<_> = g.nodes.iter().filter_map(|n| if let Op::Rope { table, .. } = n.op { Some(table) } else { None }).collect();
    assert_eq!(tables, vec![1, 1, 1, 1, 0, 0]);
    let attention: Vec<_> = g.nodes.iter().filter_map(|n| if let Op::Attention { window, scale, .. } = n.op { Some((window, scale)) } else { None }).collect();
    assert_eq!(attention, vec![(Some(7), 0.25), (Some(7), 0.25), (None, 0.25)]);
    assert!(matches!(g.nodes[1].op, Op::Scale { x: 0, factor } if factor == 32f64.sqrt() as f32));
    assert_eq!(g.nodes.iter().filter(|n| matches!(n.op, Op::GeluMul { .. })).count(), 3);
    assert!(!g.nodes.iter().any(|n| matches!(n.op, Op::SiluMul { .. })));
    // two per-head norms and four row norms per layer, and the final one
    assert_eq!(g.nodes.iter().filter(|n| matches!(n.op, Op::RmsNorm { group: 12, .. })).count(), 6);
    assert_eq!(g.nodes.iter().filter(|n| matches!(n.op, Op::RmsNorm { group: 32, .. })).count(), 13);
    assert!(matches!(Qwen3::load(&file), Err(Error::Config(m)) if m.contains("graph engine")));
    let model = Cpu.load(&file, None, None).unwrap();
    let mut engine = model.engine(64).unwrap();
    let prompt: Vec<u32> = (0..20).map(|i| (i * 13 + 1) % 264).collect();
    let bits = |v: Vec<f32>| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    assert_eq!(bits(engine.forward(&prompt).unwrap()), bits(g.run_cpu(&prompt, &mut g.new_state()).unwrap()));
}

#[test]
fn gemma3_configuration_cases() {
    let base = std::fs::read_to_string(format!("{GEMMA3}/config.json")).unwrap();
    let parse = |s: &str| Qwen3Config::from_json(s);
    let reference = parse(&base).unwrap();
    // transformers 5's layout: rope_parameters per layer type and layer_types
    let v5 = base
        .replace("\"sliding_window_pattern\": 3,", "\"layer_types\": [\"sliding_attention\", \"sliding_attention\", \"full_attention\"],")
        .replace("\"rope_theta\": 1000000.0,", "")
        .replace("\"rope_local_base_freq\": 10000.0,", "")
        .replace("\"rope_scaling\": {\n  \"rope_type\": \"linear\",\n  \"factor\": 4.0\n }", "\"rope_parameters\": {\"full_attention\": {\"rope_type\": \"linear\", \"factor\": 4.0, \"rope_theta\": 1000000.0}, \"sliding_attention\": {\"rope_type\": \"default\", \"rope_theta\": 10000.0}}");
    assert!(v5.contains("rope_parameters") && v5.contains("layer_types"), "{v5}");
    let c5 = parse(&v5).unwrap();
    assert_eq!((c5.gemma, c5.windows, c5.rope_theta), (reference.gemma.clone(), reference.windows.clone(), reference.rope_theta));
    // Gemma3ForConditionalGeneration: the text model's settings in text_config
    let wrapped = format!("{{\"model_type\": \"gemma3\", \"architectures\": [\"Gemma3ForConditionalGeneration\"], \"text_config\": {base}, \"vision_config\": {{}}}}");
    let cw = parse(&wrapped).unwrap();
    assert!(cw.gemma.as_ref().unwrap().multimodal);
    assert_eq!(cw.tensor_prefix(), "language_model.model.");
    assert_eq!(reference.tensor_prefix(), "model.");
    // transformers' defaults: window 4096, every sixth layer global, the two bases, untouched ties
    let defaults = parse(&base.replace("\"sliding_window\": 7,", "").replace("\"sliding_window_pattern\": 3,", "").replace("\"rope_local_base_freq\": 10000.0,", "")).unwrap();
    assert_eq!(defaults.windows, vec![Some(4096); 3]);
    assert_eq!(defaults.gemma.as_ref().unwrap().local_theta, 1e4);
    assert!(!parse(&base.replace("\"vocab_size\"", "\"tie_word_embeddings\": false, \"vocab_size\"")).unwrap().tie_word_embeddings);
    assert_eq!(parse(&base.replace("\"sliding_window\": 7", "\"sliding_window\": null")).unwrap().windows, vec![None; 3]);
    // what is not implemented is refused
    for (from, to, what) in [
        ("\"final_logit_softcapping\": null", "\"final_logit_softcapping\": 30.0", "final_logit_softcapping"),
        ("\"attn_logit_softcapping\": null", "\"attn_logit_softcapping\": 50.0", "attn_logit_softcapping"),
        ("\"gelu_pytorch_tanh\"", "\"gelu\"", "hidden_activation"),
        ("\"linear\"", "\"dynamic\"", "rope_scaling"),
        ("\"vocab_size\"", "\"use_bidirectional_attention\": true, \"vocab_size\"", "bidirectional"),
    ] {
        let text = base.replace(from, to);
        assert_ne!(text, base, "{from}");
        assert!(matches!(parse(&text), Err(Error::Config(ref m)) if m.contains(what)), "{what}: {:?}", parse(&text));
    }
    // Llama still refuses GELU
    let llama = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/llama_tiny/config.json")).unwrap();
    assert!(parse(&llama).is_ok());
    assert!(matches!(parse(&llama.replacen('{', "{\"hidden_activation\": \"gelu_pytorch_tanh\", ", 1)), Err(Error::Config(m)) if m.contains("hidden_activation")));
}
