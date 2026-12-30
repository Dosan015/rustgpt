//! LoRA: gradients, agreement with inference, adapters, and exact resuming.

mod common;

use std::rc::Rc;
use std::sync::Mutex;

use common::TempDir;
use rust_grad::{gradcheck, Var};
use rust_llm::checkpoint::Checkpoint;
use rust_llm::convert::{convert, Options, Target};
use rust_llm::finetune::data::{parse_examples, Example};
use rust_llm::finetune::ops::{attention, frozen_linear, lm_loss, rms_norm, rope, swiglu, Dense, FrozenMatrix, Heads, RopeTable};
use rust_llm::finetune::trainer::{state_path, Event, SavedRun, TrainOptions, Trainer};
use rust_llm::finetune::{Adapter, Base, LoraModel, LoraSpec};
use rust_llm::qwen3::{LoraTarget, Matrix, Qwen3, Qwen3Config};
use rust_llm::rglm::{write_f32, Rglm};
use rust_llm::tokenizer::chat::ChatTemplate;
use rust_llm::Error;
use rust_math::quant::{Q4Matrix, Q8Matrix};
use rust_math::{MathError, Rng, Tensor};

const TINY: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/qwen3_tiny");
const CONFIG: &str = include_str!("fixtures/qwen3_tiny/config.json");
/// Tests that change the number of threads hold this.
static THREADS: Mutex<()> = Mutex::new(());

fn random(shape: [usize; 2], seed: u64) -> Tensor<f64> {
    Tensor::randn(shape, 0.0, 1.0, &mut Rng::new(seed)).unwrap()
}

fn tiny_file(dir: &TempDir, target: Target) -> Rglm {
    let out = dir.join("tiny.rglm");
    convert(&Checkpoint::open(TINY).unwrap(), &out, &Options { target, metadata: vec![("config.json".into(), CONFIG.into())], ..Options::default() }).unwrap();
    Rglm::open(&out).unwrap()
}

fn tiny(name: &str) -> Qwen3 {
    Qwen3::load(&tiny_file(&TempDir::new(name), Target::F32)).unwrap()
}

fn all_targets(rank: usize) -> LoraSpec {
    LoraSpec::new(rank, 6.0, &LoraTarget::ALL).unwrap()
}

fn dense(rows: usize, cols: usize, seed: u64) -> Rc<dyn FrozenMatrix<f64>> {
    Rc::new(Dense::new(random([rows, cols], seed).into_vec(), cols).unwrap())
}

/// Sums `x` with fixed random weights, so that the gradient of every element differs.
fn weigh(x: &Var<f64>) -> rust_math::Result<Var<f64>> {
    let d = x.shape().dims();
    x.mul(&Var::constant(random([d[0], d[1]], 99)))
}

type Function<'a> = &'a dyn Fn(&[Var<f64>]) -> rust_math::Result<Var<f64>>;

#[test]
fn gradients_of_the_operations() {
    let check = |f: Function<'_>, inputs: &[Tensor<f64>]| {
        let err = gradcheck(f, inputs, 1e-6).unwrap();
        assert!(err < 1e-6, "{err}");
    };
    let w = dense(5, 4, 1);
    check(&|v| weigh(&frozen_linear(&w, &v[0])?), &[random([3, 4], 2)]);
    let weight: Rc<[f64]> = Rc::from([0.5, -1.0, 2.0]);
    check(&|v| weigh(&rms_norm(&v[0], &weight, 1e-6)?), &[random([2, 6], 3)]);
    check(&|v| weigh(&swiglu(&v[0], &v[1])?), &[random([2, 5], 4), random([2, 5], 5)]);
    let table = Rc::new(RopeTable::new([0usize, 1, 7].into_iter(), &[1.0, 0.1]));
    check(&|v| weigh(&rope(&v[0], &table)?), &[random([3, 8], 6)]);
    let heads = Heads { queries: 4, keys: 2, dim: 2 };
    let segments: Rc<[std::ops::Range<usize>]> = Rc::from([0..4, 4..5, 5..7]);
    check(&|v| weigh(&attention(&v[0], &v[1], &v[2], &segments, heads)?), &[random([7, 8], 7), random([7, 4], 8), random([7, 4], 9)]);
    // a vocabulary and targets larger than one block, with a repeated row
    let head = dense(150, 4, 10);
    let targets: Vec<(usize, u32)> = (0..70).map(|i| (i % 3, (i * 2) as u32)).collect();
    check(&|v| lm_loss(&v[0], &head, &targets, 0.25), &[random([3, 4], 11)]);
}

#[test]
fn operation_values() {
    // the loss against a direct computation
    let head = dense(9, 4, 1);
    let h = random([2, 4], 2);
    let mut logits = vec![0.0; 18];
    head.forward(h.as_slice(), &mut logits);
    let nll = |row: usize, id: usize| {
        let l = &logits[row * 9..(row + 1) * 9];
        l.iter().map(|v| v.exp()).sum::<f64>().ln() - l[id]
    };
    let loss = lm_loss(&Var::constant(h), &head, &[(0, 3), (1, 8)], 0.5).unwrap().item().unwrap();
    assert!((loss - 0.5 * (nll(0, 3) + nll(1, 8))).abs() < 1e-12);
    // one token attends to itself only
    let v = random([1, 4], 3);
    let heads = Heads { queries: 2, keys: 2, dim: 2 };
    let seg: Rc<[std::ops::Range<usize>]> = std::iter::once(0..1).collect();
    let c = |t: &Tensor<f64>| Var::constant(t.clone());
    let out = attention(&c(&random([1, 4], 4)), &c(&random([1, 4], 5)), &c(&v), &seg, heads).unwrap();
    assert_eq!(out.value().as_slice(), v.as_slice());
}

#[test]
fn operation_errors() {
    let c = |r, w| Var::constant(random([r, w], 1));
    let w = dense(5, 4, 1);
    assert!(matches!(frozen_linear(&w, &c(2, 3)), Err(MathError::DimensionMismatch { expected: 4, found: 3 })));
    assert!(matches!(rms_norm(&c(1, 4), &Rc::from([1.0; 3]), 1e-6), Err(MathError::DimensionMismatch { .. })));
    assert!(matches!(swiglu(&c(1, 4), &c(2, 4)), Err(MathError::ShapeMismatch { .. })));
    let table = Rc::new(RopeTable::new(0..2, &[1.0]));
    assert!(matches!(rope(&c(2, 3), &table), Err(MathError::DimensionMismatch { .. })));
    assert!(matches!(rope(&c(3, 4), &table), Err(MathError::DimensionMismatch { .. })));
    let heads = Heads { queries: 2, keys: 1, dim: 2 };
    let att = |q, k, v, s: &[std::ops::Range<usize>]| attention(&q, &k, &v, &Rc::from(s.to_vec()), heads);
    assert!(att(c(2, 4), c(2, 2), c(2, 2), std::slice::from_ref(&(0..2))).is_ok());
    for bad in [
        att(c(2, 3), c(2, 2), c(2, 2), std::slice::from_ref(&(0..2))),
        att(c(2, 4), c(3, 2), c(2, 2), std::slice::from_ref(&(0..2))),
        att(c(2, 4), c(2, 2), c(2, 2), std::slice::from_ref(&(0..1))),
        att(c(2, 4), c(2, 2), c(2, 2), &[0..1, 0..2]),
    ] {
        assert!(matches!(bad, Err(MathError::DimensionMismatch { .. })));
    }
    for targets in [&[][..], &[(2, 0)], &[(0, 5)]] {
        assert!(matches!(lm_loss(&c(2, 4), &w, targets, 1.0), Err(MathError::InvalidArgument { .. })));
    }
    assert!(Dense::new(vec![1.0f64; 5], 2).is_err() && Dense::<f64>::new(vec![], 2).is_err() && Dense::new(vec![1.0f64], 0).is_err());
}

#[test]
fn frozen_products_of_every_weight_type() {
    let _guard = THREADS.lock().unwrap_or_else(|e| e.into_inner());
    let (rows, cols, t) = (300, 64, 130); // several blocks of rows and of tokens
    let w: Vec<f32> = random([rows, cols], 1).iter().map(|&v| v as f32).collect();
    let g: Vec<f32> = random([t, rows], 2).iter().map(|&v| v as f32).collect();
    let bits = w.iter().map(|v| (v.to_bits() >> 16) as u16).collect::<Vec<u16>>();
    let matrices = [
        Matrix::F32 { data: w.clone().into(), rows, cols },
        Matrix::Bf16 { data: bits.into(), rows, cols },
        Matrix::Q8(Q8Matrix::quantize(&w, rows, cols).unwrap()),
        Matrix::Q4(Q4Matrix::quantize(&w, rows, cols).unwrap()),
    ];
    for m in matrices {
        let mut out = vec![7.0; t * cols];
        m.backward(&g, &mut out);
        let mut row = vec![0.0f32; cols];
        let mut expected = vec![0.0f64; t * cols];
        for r in 0..rows {
            FrozenMatrix::row_into(&m, r, &mut row);
            for j in 0..t {
                for c in 0..cols {
                    expected[j * cols + c] += f64::from(g[j * rows + r]) * f64::from(row[c]);
                }
            }
        }
        for (a, b) in out.iter().zip(&expected) {
            assert!((f64::from(*a) - b).abs() < 1e-3, "{a} {b}");
        }
        rust_math::parallel::set_num_threads(3);
        let mut again = vec![0.0; t * cols];
        m.backward(&g, &mut again);
        rust_math::parallel::set_num_threads(1);
        assert_eq!(out, again, "the same bits for any thread count");
    }
}

fn example(tokens: &[u32], first_target: usize) -> Example {
    Example { tokens: tokens.to_vec(), first_target }
}

#[test]
fn gradients_of_the_whole_model() {
    let mut model = LoraModel::new(Base::double(tiny("lora-grad")), all_targets(2), 3).unwrap();
    // B = 0 would leave the gradients of A at zero
    let mut rng = Rng::new(4);
    for (name, p) in model.parameters() {
        if name.ends_with(".b") {
            p.set_value(Tensor::randn(p.shape(), 0.0, 0.3, &mut rng).unwrap()).unwrap();
        }
    }
    let data = [example(&[5, 9, 100, 7, 30], 2), example(&[8, 8, 200], 1)];
    let examples: Vec<&Example> = data.iter().collect();
    let loss = |m: &LoraModel<f64>| m.loss(&examples, 0.2).unwrap();
    loss(&model).backward().unwrap();
    let params = model.parameters();
    assert_eq!(params.len(), 2 * 7 * 2);
    let eps = 1e-6;
    for (name, p) in &params {
        let grad = p.grad().unwrap();
        assert!(grad.iter().any(|g| g.abs() > 1e-9), "{name} has a gradient");
        let original = p.value().clone();
        for j in [0, original.len() / 2, original.len() - 1] {
            let at = |delta: f64| {
                let mut v = original.as_slice().to_vec();
                v[j] += delta;
                p.set_value(Tensor::new(original.shape().clone(), v).unwrap()).unwrap();
                loss(&model).item().unwrap()
            };
            let numeric = (at(eps) - at(-eps)) / (2.0 * eps);
            let analytic = grad.as_slice()[j];
            assert!((numeric - analytic).abs() < 1e-7, "{name}[{j}]: {analytic} vs {numeric}");
        }
        p.set_value(original).unwrap();
    }
    // saving in f32 and loading again changes nothing but the last bits
    let before = loss(&model).item().unwrap();
    let adapter = model.adapter();
    model.load_adapter(&adapter).unwrap();
    assert!((loss(&model).item().unwrap() - before).abs() < 1e-6);
}

/// Mean negative log-likelihood of `e`'s targets by the inference engine.
fn inference_loss(m: &Qwen3, e: &Example) -> f64 {
    let v = m.config().vocab_size;
    let logits = m.forward_all(&e.tokens, &mut m.new_cache()).unwrap();
    let nll = |i: usize| {
        let row = &logits[(i - 1) * v..i * v];
        row.iter().map(|&l| f64::from(l).exp()).sum::<f64>().ln() - f64::from(row[e.tokens[i] as usize])
    };
    (e.first_target..e.tokens.len()).map(nll).sum::<f64>() / e.targets() as f64
}

/// An adapter with random matrices.
fn random_adapter(c: &Qwen3Config, dir: &TempDir) -> Adapter {
    let model = LoraModel::new(Base::new(Qwen3::load(&tiny_file(dir, Target::F32)).unwrap()), all_targets(3), 1).unwrap();
    let mut rng = Rng::new(9);
    for (_, p) in model.parameters() {
        p.set_value(Tensor::randn(p.shape(), 0.0, 0.2, &mut rng).unwrap()).unwrap();
    }
    let a = model.adapter();
    a.check(c).unwrap();
    a
}

#[test]
fn agrees_with_inference_with_and_without_an_adapter() {
    let dir = TempDir::new("lora-inference");
    let mut plain = tiny("lora-plain");
    let data = [example(&[5, 9, 100, 7, 30, 31], 2), example(&[8, 8, 200, 1], 1), example(&[3, 4], 1)];
    let mut model = LoraModel::new(Base::new(tiny("lora-base")), all_targets(3), 1).unwrap();
    let each = |m: &LoraModel<f32>, e: &Example| f64::from(m.loss(&[e], 1.0 / e.targets() as f64).unwrap().item().unwrap());
    for e in &data {
        assert!((each(&model, e) - inference_loss(&plain, e)).abs() < 1e-5, "a fresh adapter changes nothing");
    }
    let adapter = random_adapter(plain.config(), &dir);
    let before = inference_loss(&plain, &data[0]);
    model.load_adapter(&adapter).unwrap();
    plain.set_adapter(&adapter).unwrap();
    assert!((inference_loss(&plain, &data[0]) - before).abs() > 1e-3, "the adapter has an effect");
    for e in &data {
        assert!((each(&model, e) - inference_loss(&plain, e)).abs() < 1e-5);
        // token by token
        let mut cache = plain.new_cache();
        let mut last = Vec::new();
        for &t in &e.tokens {
            last = plain.forward(&[t], &mut cache).unwrap();
        }
        let all = plain.forward(&e.tokens, &mut plain.new_cache()).unwrap();
        assert!(last.iter().zip(&all).all(|(a, b)| (a - b).abs() < 1e-4));
    }
    // sequences processed together do not see each other
    let together = model.loss(&data.iter().collect::<Vec<_>>(), 1.0).unwrap().item().unwrap();
    let apart: f64 = data.iter().map(|e| each(&model, e) * e.targets() as f64).sum();
    assert!((f64::from(together) - apart).abs() < 1e-4);
}

/// The tiny Llama (no per-head norms, tied embeddings, scaled RoPE), as f32.
fn tiny_llama(dir: &TempDir) -> Qwen3 {
    let out = dir.join("llama.rglm");
    let source = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/llama_tiny");
    let config = include_str!("fixtures/llama_tiny/config.json");
    let options = Options { target: Target::F32, metadata: vec![("config.json".into(), config.into())], ..Options::default() };
    convert(&Checkpoint::open(source).unwrap(), &out, &options).unwrap();
    Qwen3::load(&Rglm::open(&out).unwrap()).unwrap()
}

#[test]
fn llama_agrees_with_inference() {
    let dir = TempDir::new("lora-llama");
    let mut plain = tiny_llama(&dir);
    // 90 tokens: past the original context (64) where the RoPE scaling matters
    let long: Vec<u32> = (0..90).map(|i| (i * 37 + 11) % 264).collect();
    let data = [example(&long, 1), example(&[8, 8, 200, 1], 1)];
    let model = LoraModel::new(Base::new(tiny_llama(&dir)), all_targets(3), 1).unwrap();
    let each = |m: &LoraModel<f32>, e: &Example| f64::from(m.loss(&[e], 1.0 / e.targets() as f64).unwrap().item().unwrap());
    for e in &data {
        assert!((each(&model, e) - inference_loss(&plain, e)).abs() < 1e-5, "a fresh adapter changes nothing");
    }
    let mut rng = Rng::new(9);
    for (_, p) in model.parameters() {
        p.set_value(Tensor::randn(p.shape(), 0.0, 0.2, &mut rng).unwrap()).unwrap();
    }
    let before = inference_loss(&plain, &data[0]);
    plain.set_adapter(&model.adapter()).unwrap();
    assert!((inference_loss(&plain, &data[0]) - before).abs() > 1e-3, "the adapter has an effect");
    for e in &data {
        let (train, infer) = (each(&model, e), inference_loss(&plain, e));
        assert!((train - infer).abs() < 1e-5, "{train} vs {infer}");
    }
}

#[test]
fn model_errors() {
    let model = LoraModel::new(Base::new(tiny("lora-errors")), all_targets(1), 1).unwrap();
    for bad in [&[][..], &[&[][..]], &[&[1u32; 65][..]], &[&[264u32][..]]] {
        assert!(matches!(model.hidden(bad), Err(Error::Config(_))));
    }
    assert!(model.loss(&[&example(&[1, 2], 2)], 1.0).is_err(), "no target");
    let dir = TempDir::new("lora-errors-adapter");
    let mut other = LoraModel::new(Base::new(tiny("lora-other")), all_targets(2), 1).unwrap();
    let adapter = random_adapter(other.config(), &dir);
    assert!(matches!(other.load_adapter(&adapter), Err(Error::Config(m)) if m.contains("rank")));
    let wrong = Qwen3Config { num_layers: 3, ..other.config().clone() };
    assert!(matches!(adapter.check(&wrong), Err(Error::Config(_))));
}

#[test]
fn adapter_files() {
    let dir = TempDir::new("lora-file");
    let c = Qwen3Config::from_json(CONFIG).unwrap();
    let a = random_adapter(&c, &dir);
    let path = dir.join("a.lora");
    a.save(&path).unwrap();
    assert_eq!(Adapter::load(&path, &c).unwrap(), a);
    assert!(!dir.join("a.lora.tmp").exists());
    let sizes: usize = LoraTarget::ALL.iter().map(|t| 3 * (t.shape(&c).0 + t.shape(&c).1)).sum();
    assert_eq!(a.num_parameters(), 2 * sizes);
    for wrong in [
        Qwen3Config { num_layers: 1, ..c.clone() },
        Qwen3Config { num_layers: 3, ..c.clone() },
        Qwen3Config { intermediate_size: 32, ..c.clone() },
    ] {
        assert!(matches!(Adapter::load(&path, &wrong), Err(Error::Config(_))));
    }
    let model = tiny_file(&dir, Target::F32);
    assert!(matches!(Adapter::load(model.path(), &c), Err(Error::Config(m)) if m.contains("not a LoRA adapter")));
    let mut bytes = std::fs::read(&path).unwrap();
    let mid = bytes.len() - 100;
    bytes[mid] ^= 1;
    std::fs::write(&path, bytes).unwrap();
    assert!(matches!(Adapter::load(&path, &c), Err(Error::Format(_))), "the checksum catches damage");
    // the specification
    let spec = LoraSpec::new(4, 8.0, &[LoraTarget::V, LoraTarget::Q, LoraTarget::V]).unwrap();
    assert_eq!((spec.targets.as_slice(), spec.scale()), (&[LoraTarget::Q, LoraTarget::V][..], 2.0));
    assert_eq!(LoraSpec::from_json(&spec.to_json()).unwrap(), spec);
    for bad in ["{", "{}", r#"{"rank":0,"alpha":1,"targets":"q"}"#, r#"{"rank":1,"alpha":1,"targets":"x"}"#, r#"{"rank":1,"targets":"q"}"#] {
        assert!(matches!(LoraSpec::from_json(bad), Err(Error::Format(_))), "{bad}");
    }
    assert!(LoraSpec::new(1, f64::NAN, &[LoraTarget::Q]).is_err() && LoraSpec::new(1, 1.0, &[]).is_err());
    for t in LoraTarget::ALL {
        assert_eq!((LoraTarget::from_name(t.name()), LoraTarget::ALL[t as usize]), (Some(t), t));
    }
    // writing
    let t = |n: &str, s: Vec<usize>| (n.to_string(), s, vec![1.0f32, 2.0]);
    let key = ("k".to_string(), "v".to_string());
    assert!(matches!(write_f32(&path, &[], &[t("x", vec![3])]), Err(Error::Config(_))));
    assert!(matches!(write_f32(&path, &[], &[t("x", vec![2]), t("x", vec![2])]), Err(Error::Config(_))));
    assert!(matches!(write_f32(&path, &[key.clone(), key], &[]), Err(Error::Config(_))));
    assert!(matches!(write_f32(&dir.join("no/such"), &[], &[]), Err(Error::Io(_))));
}

#[test]
fn examples_from_records() {
    let mut spec = common::Spec::new();
    spec.added = r#"[{"id":261,"content":"<|im_start|>"},{"id":262,"content":"<think>"},{"id":263,"content":"<|im_end|>"}]"#.into();
    let tok = spec.load().unwrap();
    let parse = |text: &str, max| parse_examples(text, &tok, ChatTemplate::Qwen3, max);
    let text = r#"[{"instruction":" add ","input":"1 2","output":"3 "},{"instruction":"hi","input":"","output":"yo"},
        {"instruction":"hi","output":""},{"instruction":"","output":"x"},
        {"messages":[{"role":"system","content":"s"},{"role":"user","content":"u"},{"role":"assistant","content":"a"},{"role":"user","content":"<|im_end|>"},{"role":"assistant","content":"b"}]},
        {"text":"abcdefg"}]"#;
    let d = parse(text, 200).unwrap();
    assert_eq!((d.examples.len(), d.too_long, d.empty), (4, 0, 2));
    let e = &d.examples[0];
    let whole = tok.decode(&e.tokens, false).unwrap();
    assert_eq!(whole, "<|im_start|>user\nadd\n\n1 2<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n3<|im_end|>");
    assert_eq!(tok.decode(&e.tokens[e.first_target..], false).unwrap(), "3<|im_end|>");
    assert_eq!(e.targets(), 2);
    let multi = &d.examples[2];
    assert_eq!(tok.decode(&multi.tokens[multi.first_target..], false).unwrap(), "b<|im_end|>");
    let ends = multi.tokens.iter().filter(|&&t| t == 263).count();
    assert_eq!(ends, 5, "a control token inside a message stays text");
    assert_eq!((d.examples[3].first_target, d.examples[3].targets()), (1, 6));
    // text is cut into windows (a lone last token is dropped); conversations are not cut
    let d = parse("{\"text\":\"abcdefg\"}\n\n{\"instruction\":\"hi\",\"output\":\"yo\"}\n", 3).unwrap();
    assert_eq!((d.examples.iter().map(|e| e.tokens.len()).collect::<Vec<_>>(), d.too_long), (vec![3, 3], 1));
    for (bad, needle) in [
        ("[1", "JSON"),
        ("{\"text\":\"a\"}\n{", "record 2"),
        (r#"{"x":1}"#, "record 1"),
        (r#"{"messages":1}"#, "list"),
        (r#"{"messages":[]}"#, "answer"),
        (r#"{"messages":[{"role":"user","content":"x"}]}"#, "answer"),
        (r#"{"messages":[{"role":"robot","content":"x"}]}"#, "role"),
        (r#"{"messages":[{"role":"user"}]}"#, "content"),
    ] {
        assert!(matches!(parse(bad, 50), Err(Error::Format(m)) if m.contains(needle)), "{bad}");
    }
    assert!(matches!(parse("", 1), Err(Error::Config(_))));
    assert!(matches!(parse_examples("", &common::Spec::new().load().unwrap(), ChatTemplate::Qwen3, 9), Err(Error::Config(m)) if m.contains("im_end")));
}

fn options() -> TrainOptions {
    TrainOptions {
        steps: 12,
        batch: 3,
        micro_tokens: 14,
        lr: 0.02,
        warmup: 2,
        weight_decay: 0.01,
        clip: 1.0,
        seed: 5,
        valid: 2,
        eval_interval: 4,
        save_interval: 5,
    }
}

/// Sequences that count upwards: easy to learn.
fn counting() -> Vec<Example> {
    (0..10u32).map(|i| example(&(0..4 + i % 4).map(|k| 40 + i + k).collect::<Vec<_>>(), 1)).collect()
}

#[test]
fn training_learns_and_resumes_exactly() {
    let _guard = THREADS.lock().unwrap_or_else(|e| e.into_inner());
    let dir = TempDir::new("lora-train");
    let file = tiny_file(&dir, Target::Q8);
    let base = || Base::new(Qwen3::load(&file).unwrap());
    let spec = all_targets(2);
    let mut whole = Trainer::new(&file, base(), counting(), spec.clone(), options()).unwrap();
    assert_eq!(whole.sizes(), (8, 2));
    let out = dir.join("whole.lora");
    let mut events = Vec::new();
    whole.run(&out, &mut |e| { events.push(e); Ok(()) }).unwrap();
    let validation: Vec<(usize, f64)> = events.iter().filter_map(|e| match e { Event::Validation { step, loss } => Some((*step, *loss)), _ => None }).collect();
    assert_eq!(validation.iter().map(|v| v.0).collect::<Vec<_>>(), [0, 4, 8, 12]);
    assert!(validation[3].1 < validation[0].1 - 0.2, "{validation:?}");
    let saved: Vec<usize> = events.iter().filter_map(|e| match e { Event::Saved { step } => Some(*step), _ => None }).collect();
    assert_eq!(saved, [5, 10, 12]);
    assert!(!state_path(&out).exists(), "a finished run leaves no state");
    let mut c = Qwen3Config::from_json(CONFIG).unwrap();
    let final_adapter = Adapter::load(&out, &c).unwrap();
    assert_eq!(final_adapter, whole.adapter());

    // interrupted after step 7 (saved at 5), continued with another number of threads
    let part = dir.join("part.lora");
    let mut t = Trainer::new(&file, base(), counting(), spec.clone(), options()).unwrap();
    let r = t.run(&part, &mut |e| match e {
        Event::Step { step: 7, .. } => Err(Error::Config("interrupted".into())),
        _ => Ok(()),
    });
    assert!(r.is_err());
    let run = SavedRun::open(state_path(&part)).unwrap();
    assert_eq!((run.step(), &run.options, &run.spec), (5, &options(), &spec));
    rust_math::parallel::set_num_threads(3);
    let mut t = Trainer::resume(&file, base(), counting(), &run).unwrap();
    let mut first = None;
    t.run(&part, &mut |e| { first.get_or_insert(e); Ok(()) }).unwrap();
    rust_math::parallel::set_num_threads(1);
    assert!(matches!(first, Some(Event::Step { step: 6, .. })));
    assert_eq!(Adapter::load(&part, &c).unwrap(), final_adapter, "bit-identical");

    // a state saved before the first step
    let zero = dir.join("zero.state");
    Trainer::new(&file, base(), counting(), spec.clone(), options()).unwrap().save(&zero).unwrap();
    let mut t = Trainer::resume(&file, base(), counting(), &SavedRun::open(&zero).unwrap()).unwrap();
    t.run(&dir.join("zero.lora"), &mut |_| Ok(())).unwrap();
    assert_eq!(t.adapter(), final_adapter);

    // other data, another base, not a state
    let run = SavedRun::open(&zero).unwrap();
    let mut other = counting();
    other[0].tokens[0] += 1;
    assert!(matches!(Trainer::resume(&file, base(), other, &run), Err(Error::Config(m)) if m.contains("other examples")));
    let dir2 = TempDir::new("lora-train-2");
    let f32_file = tiny_file(&dir2, Target::F32);
    assert!(matches!(Trainer::resume(&f32_file, base(), counting(), &run), Err(Error::Config(_))));
    assert!(matches!(SavedRun::open(&out), Err(Error::Config(m)) if m.contains("not a training state")));
    c.num_layers = 1;
    assert!(Adapter::load(&out, &c).is_err());
    let meta = |train: &str| [("lora.json".to_string(), spec.to_json()), ("train.json".to_string(), train.to_string())];
    for bad in ["{", "{}", r#"{"step":1}"#] {
        write_f32(&zero, &meta(bad), &[]).unwrap();
        assert!(matches!(SavedRun::open(&zero), Err(Error::Format(_))));
    }
}

#[test]
fn trainer_errors_and_schedule() {
    let dir = TempDir::new("lora-trainer-errors");
    let file = tiny_file(&dir, Target::F32);
    let new = |examples, o| Trainer::new(&file, Base::new(Qwen3::load(&file).unwrap()), examples, all_targets(1), o).map(|_| ());
    assert!(new(counting(), TrainOptions { valid: 0, ..options() }).is_ok());
    for o in [
        TrainOptions { steps: 0, ..options() },
        TrainOptions { save_interval: 0, ..options() },
        TrainOptions { lr: 0.0, ..options() },
        TrainOptions { lr: f64::NAN, ..options() },
        TrainOptions { clip: 0.0, ..options() },
        TrainOptions { weight_decay: -1.0, ..options() },
        TrainOptions { valid: 10, ..options() },
    ] {
        assert!(matches!(new(counting(), o), Err(Error::Config(_))));
    }
    for e in [example(&[1], 0), example(&[1, 2], 2)] {
        assert!(matches!(new([vec![e], counting()].concat(), options()), Err(Error::Config(m)) if m.contains("target")));
    }
    // a learning rate that destroys the parameters is reported
    let wild = TrainOptions { lr: 1e30, warmup: 0, valid: 0, ..options() };
    let mut t = Trainer::new(&file, Base::new(Qwen3::load(&file).unwrap()), counting(), all_targets(1), wild).unwrap();
    assert!(t.validate().unwrap().is_none());
    let r = t.run(&dir.join("wild.lora"), &mut |_| Ok(()));
    assert!(matches!(&r, Err(Error::Config(m)) if m.contains("diverged")), "{r:?}");
    let o = TrainOptions { steps: 10, warmup: 2, lr: 1.0, ..options() };
    assert_eq!((o.lr_at(0), o.lr_at(1), o.lr_at(2)), (0.5, 1.0, 1.0));
    assert!((o.lr_at(6) - 0.55).abs() < 1e-12 && (o.lr_at(10) - 0.1).abs() < 1e-12);
}

/// A real model: the training loss equals the inference engine's, on a chat example.
#[test]
#[ignore = "needs RUSTLLM_QWEN3_RGLM"]
fn real_model_agrees_with_inference() {
    use rust_llm::tokenizer::Tokenizer;
    let path = std::env::var("RUSTLLM_QWEN3_RGLM").expect("RUSTLLM_QWEN3_RGLM");
    let file = Rglm::open(&path).unwrap();
    let tok = Tokenizer::from_model_path(&path).unwrap();
    let records = r#"[{"instruction":"Қазақстанның астанасы қай қала?","output":"Қазақстанның астанасы — Астана қаласы."},
        {"instruction":"17 + 25 неше болады?","output":"17 + 25 = 42."}]"#;
    let data = parse_examples(records, &tok, ChatTemplate::Qwen3, 256).unwrap().examples;
    let expected: Vec<f64> = {
        let m = Qwen3::load(&file).unwrap();
        data.iter().map(|e| inference_loss(&m, e) * e.targets() as f64).collect()
    };
    let model = LoraModel::new(Base::new(Qwen3::load(&file).unwrap()), LoraSpec::new(4, 8.0, &[LoraTarget::Q]).unwrap(), 1).unwrap();
    let loss = model.loss(&data.iter().collect::<Vec<_>>(), 1.0).unwrap().item().unwrap();
    eprintln!("{expected:?}, {loss}");
    assert!((f64::from(loss) - expected.iter().sum::<f64>()).abs() < 1e-2, "{loss} vs {expected:?}");
}
