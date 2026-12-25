//! The graph engine (SPEC §5i E1): a graph built from a Qwen3 or Llama file gives
//! `Qwen3::forward`'s logits bit for bit, for prompts (short and long, so both the 8-bit-input
//! and the GEMM path of quantised products run) and for the tokens after them, in every stored
//! type, with a limited output vocabulary, after truncation, and for any thread count.

mod common;

use std::sync::Mutex;

use common::TempDir;
use rust_llm::checkpoint::Checkpoint;
use rust_llm::cli::{split_engine, EngineChoice};
use rust_llm::convert::{convert, Options, Target};
use rust_llm::graph::{Graph, GraphCpu, GraphModel, Op};
use rust_llm::qwen3::Qwen3;
use rust_llm::rglm::Rglm;
use rust_llm::session::Backend;
use rust_llm::Error;

/// Tests that change the thread count hold this.
static SETTING: Mutex<()> = Mutex::new(());

const LLAMA: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/llama_tiny");
const QWEN3: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/qwen3_tiny");
const QWEN35: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/qwen35_tiny");

fn convert_fixture(dir: &TempDir, src: &str, target: Target) -> std::path::PathBuf {
    let out = dir.join("m.rglm");
    let config = std::fs::read_to_string(format!("{src}/config.json")).unwrap();
    let options = Options { target, metadata: vec![("config.json".into(), config)], skip_prefixes: vec!["model.visual.".into()], ..Options::default() };
    convert(&Checkpoint::open(src).unwrap(), &out, &options).unwrap();
    out
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// Runs a 30-token prompt and then single tokens through `Qwen3::forward` and the graph, with
/// a limited output vocabulary too, and requires equal bits at every step.
fn same_bits(path: &std::path::Path, what: &str) {
    let file = Rglm::open(path).unwrap();
    let vocab = Qwen3::load(&file).unwrap().config().vocab_size as u32;
    let ids: Vec<u32> = (0..vocab).filter(|i| i % 3 != 1).rev().collect();
    for limited in [None, Some(&ids[..])] {
        let mut cpu = Qwen3::load(&file).unwrap();
        cpu.set_output_vocab(limited).unwrap();
        let graph = Graph::load(&file, limited).unwrap();
        let (mut cache, mut state) = (cpu.new_cache(), graph.new_state());
        let prompt: Vec<u32> = (0..30).map(|i| (i * 37 + 5) % vocab).collect();
        assert_eq!(bits(&graph.run_cpu(&prompt, &mut state).unwrap()), bits(&cpu.forward(&prompt, &mut cache).unwrap()), "{what} prompt, limited {}", limited.is_some());
        for t in [3, 250 % vocab, 7, 11] {
            assert_eq!(bits(&graph.run_cpu(&[t], &mut state).unwrap()), bits(&cpu.forward(&[t], &mut cache).unwrap()), "{what} step {t}");
        }
        // a short prompt (≤ 12 tokens: the 8-bit-input path of quantised products on x86)
        let (mut cache, mut state) = (cpu.new_cache(), graph.new_state());
        assert_eq!(bits(&graph.run_cpu(&prompt[..5], &mut state).unwrap()), bits(&cpu.forward(&prompt[..5], &mut cache).unwrap()), "{what} short prompt");
        assert_eq!(state.len(), 5);
    }
}

#[test]
fn qwen3_and_llama_give_the_cpu_bits_in_every_stored_type() {
    let _g = SETTING.lock().unwrap_or_else(|e| e.into_inner());
    for target in [Target::Keep, Target::F32, Target::BF16, Target::Q8, Target::Q4] {
        for tied in [true, false] {
            let dir = TempDir::new("graph-qwen3");
            let path = common::random_qwen3(&dir, "q.rglm", target, tied);
            same_bits(&path, &format!("qwen3 {target:?} tied {tied}"));
        }
        let dir = TempDir::new("graph-llama");
        same_bits(&convert_fixture(&dir, LLAMA, target), &format!("llama {target:?}"));
    }
    let dir = TempDir::new("graph-qwen3-tiny");
    same_bits(&convert_fixture(&dir, QWEN3, Target::Keep), "qwen3 tiny");
}

/// Qwen3.5 (SPEC §5i E3): Gated DeltaNet and gated attention with partial RoPE.
#[test]
fn qwen35_gives_the_cpu_bits() {
    let _g = SETTING.lock().unwrap_or_else(|e| e.into_inner());
    for target in [Target::Keep, Target::F32, Target::BF16, Target::Q8, Target::Q4] {
        let dir = TempDir::new("graph-qwen35");
        same_bits(&convert_fixture(&dir, QWEN35, target), &format!("qwen3.5 {target:?}"));
    }
}

/// A graph with recurrent states truncates as `KvCache` does: back to the latest state saved
/// after a call with several tokens, else to 0; the logits after that match.
#[test]
fn qwen35_truncation_returns_to_saved_states() {
    let dir = TempDir::new("graph-qwen35-truncate");
    let file = Rglm::open(convert_fixture(&dir, QWEN35, Target::Keep)).unwrap();
    let cpu = Qwen3::load(&file).unwrap();
    let model = GraphCpu.load(&file, None, None).unwrap();
    let mut engine = model.engine(64).unwrap();
    let mut cache = cpu.new_cache();
    let run = |e: &mut Box<dyn rust_llm::session::Engine + '_>, c: &mut rust_llm::qwen3::KvCache, toks: &[u32]| {
        assert_eq!(bits(&e.forward(toks).unwrap()), bits(&cpu.forward(toks, c).unwrap()));
    };
    run(&mut engine, &mut cache, &[1, 2, 3, 4, 5]); // saved at 5
    run(&mut engine, &mut cache, &[6]);
    run(&mut engine, &mut cache, &[7, 8, 9]); // saved at 9
    for len in [8, 6, 5] {
        assert_eq!(engine.truncate(len), cache.truncate(len), "truncate {len}");
    }
    run(&mut engine, &mut cache, &[10, 11]);
    assert_eq!(engine.truncate(3), cache.truncate(3));
    assert_eq!(engine.truncate(3), 0, "no state saved at or before 3");
    run(&mut engine, &mut cache, &[12]);
}

#[test]
fn bits_do_not_depend_on_threads() {
    let _g = SETTING.lock().unwrap_or_else(|e| e.into_inner());
    let dir = TempDir::new("graph-threads");
    let file = Rglm::open(common::random_qwen3(&dir, "q.rglm", Target::Q8, true)).unwrap();
    let graph = Graph::load(&file, None).unwrap();
    let run = |threads: usize| {
        rust_math::parallel::set_num_threads(threads);
        let mut state = graph.new_state();
        let mut out = bits(&graph.run_cpu(&(0..20).collect::<Vec<u32>>(), &mut state).unwrap());
        out.extend(bits(&graph.run_cpu(&[9], &mut state).unwrap()));
        out
    };
    let (one, four) = (run(1), run(4));
    rust_math::parallel::set_num_threads(rust_math::parallel::DEFAULT_THREADS);
    assert_eq!(one, four);
}

#[test]
fn the_engine_truncates_like_the_cpu_cache() {
    let dir = TempDir::new("graph-truncate");
    let path = common::random_qwen3(&dir, "q.rglm", Target::Q4, false);
    let file = Rglm::open(&path).unwrap();
    let cpu = Qwen3::load(&file).unwrap();
    let model = GraphCpu.load(&file, None, None).unwrap();
    assert_eq!(model.config(), cpu.config());
    let mut engine = model.engine(64).unwrap();
    let mut cache = cpu.new_cache();
    let prompt: Vec<u32> = (10..22).collect();
    assert_eq!(bits(&engine.forward(&prompt).unwrap()), bits(&cpu.forward(&prompt, &mut cache).unwrap()));
    assert_eq!(engine.truncate(4), 4);
    assert_eq!(cache.truncate(4), 4);
    assert_eq!(engine.truncate(100), 4, "truncate never grows");
    assert_eq!(bits(&engine.forward(&[5, 6]).unwrap()), bits(&cpu.forward(&[5, 6], &mut cache).unwrap()));
    // errors change nothing
    assert!(matches!(engine.forward(&[]), Err(Error::Config(_))));
    assert!(matches!(engine.forward(&[264]), Err(Error::Config(_))));
    assert!(matches!(engine.forward(&vec![1; 300]), Err(Error::Config(m)) if m.contains("256 positions")));
    assert_eq!(bits(&engine.forward(&[7]).unwrap()), bits(&cpu.forward(&[7], &mut cache).unwrap()));
}

#[test]
fn the_graph_has_the_expected_shape() {
    let dir = TempDir::new("graph-shape");
    let file = Rglm::open(common::random_qwen3(&dir, "q.rglm", Target::Q8, true)).unwrap();
    let g = Graph::load(&file, None).unwrap();
    assert_eq!(g.caches, 2);
    assert!(matches!(g.nodes[0].op, Op::Embed { .. }));
    assert!(matches!(g.nodes.last().unwrap().op, Op::MatMul { w: 0, .. }), "a tied head reads the embedding table itself");
    assert_eq!(g.nodes.iter().filter(|n| matches!(n.op, Op::Attention { .. })).count(), 2);
    assert_eq!(g.nodes.iter().filter(|n| matches!(n.op, Op::LastRow { .. })).count(), 1);
    assert_eq!((g.vocab, g.max_positions, g.output_ids.clone()), (264, 256, None));
    let m = GraphModel::load(&file, Some(&[5, 3, 3])).unwrap();
    assert_eq!(m.graph.output_ids, Some(vec![3, 5]));
}

#[test]
fn what_the_graph_engine_refuses() {
    let dir = TempDir::new("graph-refuse2");
    let file = Rglm::open(common::random_qwen3(&dir, "q.rglm", Target::Q8, true)).unwrap();
    assert!(matches!(Graph::load(&file, Some(&[])), Err(Error::Config(_))));
    assert!(matches!(Graph::load(&file, Some(&[264])), Err(Error::Config(_))));
    assert!(matches!(GraphCpu.load(&file, Some(std::path::Path::new("a.lora")), None), Err(Error::Config(m)) if m.contains("adapter")));
    let mut state = Graph::load(&file, None).unwrap().new_state();
    assert!(state.is_empty());
    assert_eq!(state.truncate(3, &[16, 16]), 0);
}

#[test]
fn the_engine_flag() {
    let args = |s: &str| s.split_whitespace().map(String::from).collect::<Vec<_>>();
    assert_eq!(split_engine(&args("chat --model m")).unwrap(), (args("chat --model m"), EngineChoice::Default));
    assert_eq!(split_engine(&args("chat --engine graph --model m")).unwrap(), (args("chat --model m"), EngineChoice::Graph));
    assert_eq!(split_engine(&args("eval --model m --file q --engine default")).unwrap().1, EngineChoice::Default);
    for (a, needle) in [("chat --engine", "needs a value"), ("chat --engine gpu", "default or graph"), ("chat --engine graph --engine graph", "twice")] {
        assert!(matches!(split_engine(&args(a)), Err(Error::Config(m)) if m.contains(needle)), "{a}");
    }
    assert!(rust_llm::cli::USAGE.contains("--engine graph"));
}
