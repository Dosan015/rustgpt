//! Mixture of experts (stage A3.1, SPEC §5e): the layer against an independent dense
//! reference, the model's causality and parameter gradients, the decoder and KV cache,
//! configuration files, checkpoints, the command line and training.

use rust_grad::nn::Module;
use rust_grad::Var;
use rust_gpt::checkpoint::{load, load_weights_from_bytes, save, weights_to_bytes};
use rust_gpt::cli::{parse, Command};
use rust_gpt::dataset::TokenDataset;
use rust_gpt::inference::Decoder;
use rust_gpt::model::{Architecture, Gpt, GptConfig, KvCache, MoeConfig, NormPosition};
use rust_gpt::tokenizer::{AnyTokenizer, CharTokenizer};
use rust_gpt::trainer::{max_imbalance, orthogonal_parameters, train, train_resumable, OptimizerKind, TrainConfig, TrainState};
use rust_gpt::transformer::{imbalance, top_k, top_k_biased, update_bias, MixtureOfExperts};
use rust_gpt::Error;
use rust_math::{Rng, Tensor};

fn moe(experts: usize, top_k: usize, hidden: usize, aux_weight: f64) -> MoeConfig {
    MoeConfig { experts, top_k, hidden, aux_weight, bias_rate: 0.0, shared: 0 }
}

/// A small Llama with 4 experts, 2 per token.
fn config() -> GptConfig {
    GptConfig {
        vocab_size: 9,
        block_size: 8,
        n_layer: 2,
        n_head: 2,
        n_embd: 8,
        dropout: 0.0,
        norm: NormPosition::Pre,
        arch: Architecture::Llama,
        seed: 5,
        moe: Some(moe(4, 2, 12, 0.01)),
    }
}

#[test]
fn configuration_is_validated_and_stored() {
    assert!(config().validate().is_ok());
    let bad = [
        GptConfig { arch: Architecture::Gpt2, ..config() },
        GptConfig { moe: Some(moe(1, 1, 12, 0.01)), ..config() },
        GptConfig { moe: Some(moe(4, 0, 12, 0.01)), ..config() },
        GptConfig { moe: Some(moe(4, 5, 12, 0.01)), ..config() },
        GptConfig { moe: Some(moe(4, 2, 0, 0.01)), ..config() },
        GptConfig { moe: Some(moe(4, 2, 12, -1.0)), ..config() },
        GptConfig { moe: Some(moe(4, 2, 12, f64::NAN)), ..config() },
        GptConfig { moe: Some(MoeConfig { bias_rate: -0.5, ..moe(4, 2, 12, 0.01) }), ..config() },
        GptConfig { moe: Some(MoeConfig { bias_rate: f64::INFINITY, ..moe(4, 2, 12, 0.01) }), ..config() },
    ];
    for c in bad {
        assert!(matches!(c.validate(), Err(Error::Config(_))), "{:?}", c.moe);
        assert!(Gpt::<f32>::new(c).is_err());
    }
    // config.json round trip; dense files have no "moe" and read as dense
    let c = config();
    let json = c.to_json().unwrap();
    assert!(json.contains("\"moe\""));
    assert_eq!(GptConfig::from_json(&json).unwrap(), c);
    let dense = GptConfig { moe: None, ..config() };
    let text = dense.to_json().unwrap();
    assert!(!text.contains("moe"));
    assert_eq!(GptConfig::from_json(&text).unwrap(), dense);
    assert!(!json.contains("bias_rate"), "files without biases stay as before");
    let biased = GptConfig { moe: Some(MoeConfig { bias_rate: 0.001, ..moe(4, 2, 12, 0.0) }), ..config() };
    let text = biased.to_json().unwrap();
    assert!(text.contains("\"bias_rate\":0.001"));
    assert_eq!(GptConfig::from_json(&text).unwrap(), biased);
    assert!(matches!(GptConfig::from_json(&text.replace("0.001", "\"x\"")), Err(Error::Format(_))));
    let broken = json.replace("\"top_k\":2", "\"top_k\":\"two\"");
    assert!(matches!(GptConfig::from_json(&broken), Err(Error::Format(_))));
    // the default width gives a token the dense MLP's compute
    let m = MoeConfig::for_model(&GptConfig { moe: None, ..config() }, 8, 2);
    assert_eq!((m.experts, m.top_k, m.hidden, m.aux_weight), (8, 2, 32, 0.01)); // ffn 32 / 2 = 16 → 32
}

#[test]
fn top_k_is_largest_first_with_low_index_ties() {
    assert_eq!(top_k(&[0.1, 0.4, 0.2, 0.3], 2), [1, 3]);
    assert_eq!(top_k(&[0.25f32, 0.25, 0.25, 0.25], 3), [0, 1, 2]);
    assert_eq!(top_k(&[0.5, 0.2, 0.5], 1), [0]);
    // with biases: by p + b
    assert_eq!(top_k_biased(&[0.4, 0.3, 0.2, 0.1], &[0.0; 4], 2), [0, 1]);
    assert_eq!(top_k_biased(&[0.4f64, 0.3, 0.2, 0.1], &[-0.3, 0.0, 0.0, 0.25], 2), [3, 1]);
}

/// The loss-free balancing rule (DeepSeek-V3) and the imbalance measure.
#[test]
fn bias_update_and_imbalance() {
    let mut b = vec![0.0f32; 4];
    update_bias(&mut b, &[1, 3, 2, 2], 0.25); // mean 2
    assert_eq!(b, [0.25, -0.25, 0.0, 0.0]);
    update_bias(&mut b, &[0, 0, 0, 0], 0.25);
    assert_eq!(b, [0.25, -0.25, 0.0, 0.0]);
    update_bias(&mut b, &[3, 3, 3, 2], 0.1); // mean 2.75: compared exactly
    assert_eq!(b, [0.25 - 0.1f32, -0.25 - 0.1f32, -0.1, 0.1]);
    assert_eq!(imbalance(&[2, 2, 2, 2]), 1.0);
    assert_eq!(imbalance(&[8, 0, 0, 0]), 4.0);
    assert_eq!(imbalance(&[3, 1]), 1.5);
    assert_eq!(imbalance(&[0, 0]), 1.0);
    assert_eq!(max_imbalance(&[vec![2, 2], vec![3, 1]]), Some(1.5));
    assert_eq!(max_imbalance(&[]), None);
}

/// Training-mode passes add up a step's load; the end of the step takes it and moves the
/// biases (with a rate); evaluation passes do not count.
#[test]
fn balancing_follows_the_load_of_the_step() {
    for rate in [0.0, 0.01] {
        let c = GptConfig { moe: Some(MoeConfig { bias_rate: rate, ..moe(4, 2, 12, 0.0) }), ..config() };
        let gpt = Gpt::<f64>::new(c).unwrap();
        let ids = [3, 1, 4, 1, 5, 0, 2, 6, 5, 3, 5, 8, 7, 0, 1, 2];
        let targets = [1, 4, 1, 5, 0, 2, 6, 5, 3, 5, 8, 7, 0, 1, 2, 3];
        gpt.set_training(true);
        let mut want = vec![vec![0usize; 4]; 2];
        for _ in 0..2 {
            gpt.loss(&ids, &targets, 2).unwrap();
            for (w, m) in want.iter_mut().zip(gpt.moe_layers()) {
                w.iter_mut().zip(m.load()).for_each(|(a, b)| *a += b);
            }
        }
        gpt.set_training(false);
        gpt.loss(&ids, &targets, 2).unwrap();
        assert_eq!(gpt.expert_biases(), vec![vec![0.0f32; 4]; 2]);
        let loads = gpt.balance_experts();
        assert_eq!(loads, want);
        assert!(loads.iter().all(|l| l.iter().sum::<usize>() == 2 * 16 * 2));
        let mut biases = vec![vec![0.0f32; 4]; 2];
        for (b, l) in biases.iter_mut().zip(&loads) {
            update_bias(b, l, rate);
        }
        assert_eq!(gpt.expert_biases(), biases);
        if rate > 0.0 {
            assert!(biases.iter().flatten().any(|&b| b != 0.0));
        }
        // nothing since: zero loads, unchanged biases
        assert_eq!(gpt.balance_experts(), vec![vec![0; 4]; 2]);
        assert_eq!(gpt.expert_biases(), biases);
        assert!(matches!(gpt.set_expert_biases(&biases[..1]), Err(Error::Config(_))));
    }
    // a dense model has no layers
    let dense = Gpt::<f32>::new(GptConfig { moe: None, ..config() }).unwrap();
    assert!(dense.balance_experts().is_empty() && dense.expert_biases().is_empty());
}

/// The layer on rows `x` computed densely in f64 from its parameters (router, then gate, up,
/// proj per expert): every expert on every row, weighted by renormalised top-k
/// probabilities, and the load-balancing loss. The experts are chosen by `p + bias` (the
/// layer's routing biases), the weights stay `p / Σ p`. A shared expert (parameters after
/// the routed experts') adds its output with weight 1.
fn dense_reference(layer: &MixtureOfExperts<f64>, x: &[f64], d: usize, m: MoeConfig) -> (Vec<f64>, f64) {
    let bias: Vec<f64> = layer.bias().iter().map(|&b| f64::from(b)).collect();
    let p = layer.parameters();
    let val = |i: usize| p[i].value().as_slice().to_vec();
    let router = val(0);
    let n = x.len() / d;
    let matvec = |w: &[f64], row: &[f64], cols: usize| -> Vec<f64> {
        (0..cols).map(|j| row.iter().enumerate().map(|(i, &v)| v * w[i * cols + j]).sum()).collect()
    };
    let (mut out, mut share, mut mean) = (vec![0.0; n * d], vec![0.0; m.experts], vec![0.0; m.experts]);
    for r in 0..n {
        let row = &x[r * d..(r + 1) * d];
        let logits = matvec(&router, row, m.experts);
        let max = logits.iter().cloned().fold(f64::MIN, f64::max);
        let z: f64 = logits.iter().map(|l| (l - max).exp()).sum();
        let probs: Vec<f64> = logits.iter().map(|l| (l - max).exp() / z).collect();
        let scores: Vec<f64> = probs.iter().zip(&bias).map(|(p, b)| p + b).collect();
        let chosen = top_k(&scores, m.top_k);
        let denom: f64 = chosen.iter().map(|&e| probs[e]).sum();
        for (e, &pe) in probs.iter().enumerate() {
            mean[e] += pe / n as f64;
        }
        for &e in &chosen {
            share[e] += 1.0 / (n * m.top_k) as f64;
            let (gate, up, proj) = (val(1 + 3 * e), val(2 + 3 * e), val(3 + 3 * e));
            let g = matvec(&gate, row, m.hidden);
            let u = matvec(&up, row, m.hidden);
            let h: Vec<f64> = g.iter().zip(&u).map(|(&g, &u)| g / (1.0 + (-g).exp()) * u).collect();
            let y = matvec(&proj, &h, d);
            for (o, yv) in out[r * d..(r + 1) * d].iter_mut().zip(y) {
                *o += probs[e] / denom * yv;
            }
        }
        if m.shared > 0 {
            let s = 1 + 3 * m.experts;
            let (gate, up, proj) = (val(s), val(s + 1), val(s + 2));
            let g = matvec(&gate, row, m.shared);
            let u = matvec(&up, row, m.shared);
            let h: Vec<f64> = g.iter().zip(&u).map(|(&g, &u)| g / (1.0 + (-g).exp()) * u).collect();
            for (o, yv) in out[r * d..(r + 1) * d].iter_mut().zip(matvec(&proj, &h, d)) {
                *o += yv;
            }
        }
    }
    let aux = m.aux_weight * m.experts as f64 * share.iter().zip(&mean).map(|(f, p)| f * p).sum::<f64>();
    (out, aux)
}

#[test]
fn layer_matches_a_dense_reference() {
    for (experts, k, shared) in [(4, 2, 0), (4, 1, 0), (3, 3, 0), (6, 2, 0), (4, 2, 6), (3, 1, 10)] {
        let m = MoeConfig { shared, ..moe(experts, k, 10, 0.05) };
        let c = GptConfig { moe: Some(m), ..config() };
        let layer = MixtureOfExperts::<f64>::new(&c, &mut Rng::new(experts as u64)).unwrap();
        let mut rng = Rng::new(9);
        let x: Vec<f64> = (0..3 * 5 * 8).map(|_| rng.uniform(-2.0, 2.0).unwrap()).collect();
        let xv = Var::param(Tensor::new([3, 5, 8], x.clone()).unwrap());
        let y = layer.forward(&xv).unwrap();
        assert_eq!(y.shape().dims(), [3, 5, 8]);
        let (want, aux) = dense_reference(&layer, &x, 8, m);
        for (a, b) in y.value().iter().zip(&want) {
            assert!((a - b).abs() < 1e-12, "{experts}/{k}/{shared}: {a} vs {b}");
        }
        assert_eq!(layer.load().iter().sum::<usize>(), 15 * k);
        let got = layer.take_aux().expect("training mode records the loss").item().unwrap();
        assert!((got - aux).abs() < 1e-12, "aux {got} vs {aux}");
        assert!(layer.take_aux().is_none(), "taken");
        // evaluation mode records nothing
        layer.set_training(false);
        layer.forward(&xv).unwrap();
        assert!(layer.take_aux().is_none());
    }
    // routing biases change the choice, not the weights
    for (experts, k) in [(4, 2), (6, 3)] {
        let m = moe(experts, k, 10, 0.05);
        let c = GptConfig { moe: Some(m), ..config() };
        let layer = MixtureOfExperts::<f64>::new(&c, &mut Rng::new(experts as u64)).unwrap();
        let mut rng = Rng::new(10);
        let bias: Vec<f32> = (0..experts).map(|_| rng.uniform(-0.3f32, 0.3).unwrap()).collect();
        let x: Vec<f64> = (0..3 * 5 * 8).map(|_| rng.uniform(-2.0, 2.0).unwrap()).collect();
        let xv = Var::param(Tensor::new([3, 5, 8], x.clone()).unwrap());
        let unbiased = layer.forward(&xv).unwrap().value().clone();
        let load0 = layer.load();
        layer.set_bias(&bias).unwrap();
        assert_eq!(layer.bias(), bias);
        let y = layer.forward(&xv).unwrap();
        let (want, aux) = dense_reference(&layer, &x, 8, m);
        for (a, b) in y.value().iter().zip(&want) {
            assert!((a - b).abs() < 1e-12, "biased {experts}/{k}: {a} vs {b}");
        }
        assert_ne!(y.value().as_slice(), unbiased.as_slice(), "the biases change some choices");
        assert_ne!(layer.load(), load0);
        let got = layer.take_aux().unwrap().item().unwrap();
        assert!((got - aux).abs() < 1e-12, "aux {got} vs {aux}");
        assert!(matches!(layer.set_bias(&bias[1..]), Err(Error::Config(_))));
        assert!(matches!(layer.set_bias(&vec![f32::NAN; experts]), Err(Error::Config(_))));
    }
    // a wrong width is an error
    let layer = MixtureOfExperts::<f64>::new(&config(), &mut Rng::new(1)).unwrap();
    assert!(layer.forward(&Var::constant(Tensor::zeros([2, 7]).unwrap())).is_err());
    assert!(MixtureOfExperts::<f64>::new(&GptConfig { moe: None, ..config() }, &mut Rng::new(1)).is_err());
}

#[test]
fn parameters_count_and_muon_takes_the_expert_matrices() {
    let c = config();
    let gpt = Gpt::<f32>::new(c.clone()).unwrap();
    let (d, v, e, h) = (8, 9, 4, 12);
    // per layer: 2 norms, q k v o, router, e × (gate, up, proj)
    let per_layer = 2 * d + 4 * d * d + d * e + e * 3 * d * h;
    let total: usize = gpt.parameters().iter().map(|p| p.value().len()).sum();
    assert_eq!(total, v * d + 2 * per_layer + d + d * v);
    let shapes: Vec<Vec<usize>> = gpt.parameters().iter().map(|p| p.shape().dims()).collect();
    let picked = orthogonal_parameters(&c, &shapes).iter().filter(|&&m| m).count();
    assert_eq!(picked, 2 * (4 + 1 + 3 * e));
    // a shared expert of width s: 3 more matrices per layer, after the routed experts
    let s = 6;
    let c = GptConfig { moe: Some(MoeConfig { shared: s, ..moe(e, 2, h, 0.01) }), ..config() };
    let gpt = Gpt::<f32>::new(c.clone()).unwrap();
    let total: usize = gpt.parameters().iter().map(|p| p.value().len()).sum();
    assert_eq!(total, v * d + 2 * (per_layer + 3 * d * s) + d + d * v);
    let shapes: Vec<Vec<usize>> = gpt.parameters().iter().map(|p| p.shape().dims()).collect();
    assert_eq!(shapes[8 + 3 * e..11 + 3 * e], [vec![d, s], vec![d, s], vec![s, d]]);
    assert_eq!(orthogonal_parameters(&c, &shapes).iter().filter(|&&m| m).count(), 2 * (4 + 1 + 3 * e + 3));
}

#[test]
fn moe_models_are_causal_and_batches_independent() {
    let gpt = Gpt::<f64>::new(config()).unwrap();
    let x = gpt.forward(&[1, 2, 3, 4, 5], 1).unwrap().value().clone();
    let y = gpt.forward(&[1, 2, 3, 6, 0], 1).unwrap().value().clone();
    for pos in 0..5 {
        let same = x.as_slice()[pos * 9..(pos + 1) * 9].iter().zip(&y.as_slice()[pos * 9..(pos + 1) * 9]).all(|(a, b)| (a - b).abs() < 1e-12);
        assert_eq!(same, pos < 3, "position {pos}");
    }
    let both = gpt.forward(&[1, 2, 3, 4, 5, 1, 2, 3, 6, 0], 2).unwrap().value().clone();
    for (a, b) in both.as_slice().iter().zip(x.as_slice().iter().chain(y.as_slice())) {
        assert!((a - b).abs() < 1e-12);
    }
}

#[test]
fn parameter_gradients_include_the_balancing_loss() {
    // 6 tokens, top-2 of 4: with shared = 6 every routed expert still gets a token (seed-dependent).
    for shared in [0, 6] {
    let gpt = Gpt::<f64>::new(GptConfig { moe: Some(MoeConfig { shared, ..moe(4, 2, 12, 0.5) }), ..config() }).unwrap();
    let (ids, targets) = ([1, 2, 3, 4, 5, 6], [2, 3, 4, 5, 6, 0]);
    let total = |gpt: &Gpt<f64>| {
        let loss = gpt.loss(&ids, &targets, 2).unwrap();
        loss.add(&gpt.aux_loss().unwrap().expect("aux loss")).unwrap()
    };
    total(&gpt).backward().unwrap();
    let eps = 1e-6;
    let mut worst = 0.0f64;
    for p in gpt.parameters() {
        let grad = p.grad().expect("every parameter gets a gradient");
        let base = p.value().clone();
        let n = base.len();
        for j in [0, n / 3, n / 2, n - 1] {
            let at = |delta: f64| {
                let mut data = base.as_slice().to_vec();
                data[j] += delta;
                p.set_value(Tensor::new(base.shape().clone(), data).unwrap()).unwrap();
                total(&gpt).item().unwrap()
            };
            let numeric = (at(eps) - at(-eps)) / (2.0 * eps);
            let analytic = grad.as_slice()[j];
            worst = worst.max((analytic - numeric).abs() / 1f64.max(analytic.abs()).max(numeric.abs()));
        }
        p.set_value(base).unwrap();
    }
    assert!(worst < 1e-5, "worst gradient error {worst} (shared {shared})");
    // evaluation mode: no balancing loss
    gpt.set_training(false);
    gpt.loss(&ids, &targets, 2).unwrap();
    assert!(gpt.aux_loss().unwrap().is_none());
    }
}

#[test]
fn decoder_and_kv_cache_match_the_full_forward() {
    for (m, biased) in [(moe(4, 2, 12, 0.01), false), (moe(3, 1, 8, 0.0), false), (moe(5, 5, 4, 0.01), false), (moe(4, 2, 12, 0.01), true), (moe(3, 1, 8, 0.0), true), (MoeConfig { shared: 16, ..moe(4, 2, 12, 0.01) }, true), (MoeConfig { shared: 4, ..moe(3, 1, 8, 0.0) }, false)] {
        let gpt = Gpt::<f64>::new(GptConfig { moe: Some(m), ..config() }).unwrap();
        if biased {
            let mut rng = Rng::new(4);
            let b: Vec<Vec<f32>> = (0..2).map(|_| (0..m.experts).map(|_| rng.uniform(-0.2f32, 0.2).unwrap()).collect()).collect();
            gpt.set_expert_biases(&b).unwrap();
        }
        let ids = [3, 1, 4, 1, 5, 0, 2, 6];
        let full = gpt.forward(&ids, 1).unwrap().value().clone();
        let mut dec = Decoder::new(&gpt);
        for (pos, &id) in ids.iter().enumerate() {
            let logits = dec.feed(id).unwrap().to_vec();
            for (a, b) in logits.iter().zip(&full.as_slice()[pos * 9..(pos + 1) * 9]) {
                assert!((a - b).abs() < 1e-12, "{m:?} (biased {biased}) pos {pos}: {a} vs {b}");
            }
        }
        let mut cache = KvCache::new(gpt.config());
        let mut start = 0;
        for len in [3, 4, 1] {
            let out = gpt.forward_cached(&ids[start..start + len], 1, &mut cache).unwrap();
            for (a, b) in out.value().iter().zip(&full.as_slice()[start * 9..(start + len) * 9]) {
                assert!((a - b).abs() < 1e-10);
            }
            start += len;
        }
    }
    let gpt = Gpt::<f32>::new(GptConfig { n_embd: 32, ..config() }).unwrap();
    let full = gpt.forward(&[1, 2, 3, 4, 5], 1).unwrap().value().clone();
    let last = Decoder::new(&gpt).feed_all(&[1, 2, 3, 4, 5]).unwrap().to_vec();
    for (a, b) in last.iter().zip(&full.as_slice()[4 * 9..]) {
        assert!((a - b).abs() < 1e-4, "{a} vs {b}");
    }
}

fn temp_dir(name: &str) -> std::path::PathBuf {
    let d = std::env::temp_dir().join(format!("rustgpt-moe-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    d
}

#[test]
fn checkpoints_keep_the_experts() {
    let gpt = Gpt::<f32>::new(config()).unwrap();
    let tokenizer = AnyTokenizer::Char(CharTokenizer::from_text("abcdefghi"));
    let dir = temp_dir("ckpt");
    save(&dir, &gpt, &tokenizer).unwrap();
    let (back, _) = load::<f32>(&dir).unwrap();
    assert_eq!(back.config(), gpt.config());
    assert_eq!(weights_to_bytes(&back), weights_to_bytes(&gpt));
    // a dense model cannot take the experts' weights
    let dense = Gpt::<f32>::new(GptConfig { moe: None, ..config() }).unwrap();
    assert!(load_weights_from_bytes(&dense, &weights_to_bytes(&gpt)).is_err());
    assert_eq!(weights_to_bytes(&dense)[4..8], 1u32.to_le_bytes(), "dense models stay version 1");
    // the routing biases (version 2): kept; a version 1 file loads with zero biases
    let biases = vec![vec![0.5f32, -0.25, 0.0, 1.0], vec![-1.0, 0.125, 0.0, 0.0]];
    gpt.set_expert_biases(&biases).unwrap();
    let bytes = weights_to_bytes(&gpt);
    assert_eq!(bytes[4..8], 2u32.to_le_bytes());
    save(&dir, &gpt, &tokenizer).unwrap();
    let (back, _) = load::<f32>(&dir).unwrap();
    assert_eq!(back.expert_biases(), biases);
    let mut v1 = bytes[..bytes.len() - 8 - 4 * 8].to_vec();
    v1[4..8].copy_from_slice(&1u32.to_le_bytes());
    load_weights_from_bytes(&back, &v1).unwrap();
    assert_eq!(back.expert_biases(), vec![vec![0.0f32; 4]; 2]);
    // wrong bias counts, a non-finite bias, trailing bytes
    let mut wrong = bytes.clone();
    let at = bytes.len() - 8 - 4 * 8;
    wrong[at..at + 4].copy_from_slice(&3u32.to_le_bytes());
    let mut nan = bytes.clone();
    nan[bytes.len() - 4..].copy_from_slice(&f32::NAN.to_le_bytes());
    let mut long = bytes.clone();
    long.push(0);
    for bad in [wrong, nan, long, bytes[..bytes.len() - 1].to_vec()] {
        assert!(matches!(load_weights_from_bytes(&back, &bad), Err(Error::Format(_))));
    }
    assert_eq!(back.expert_biases(), vec![vec![0.0f32; 4]; 2], "unchanged after errors");
    // a shared expert: stored in config.json and the weights; files without it are unchanged
    let shared = Gpt::<f32>::new(GptConfig { moe: Some(MoeConfig { shared: 6, ..moe(4, 2, 12, 0.01) }), ..config() }).unwrap();
    save(&dir, &shared, &tokenizer).unwrap();
    assert!(std::fs::read_to_string(dir.join("config.json")).unwrap().contains("\"shared\""));
    let (back, _) = load::<f32>(&dir).unwrap();
    assert_eq!(back.config(), shared.config());
    assert_eq!(weights_to_bytes(&back), weights_to_bytes(&shared));
    assert!(load_weights_from_bytes(&gpt, &weights_to_bytes(&shared)).is_err());
    assert!(!gpt.config().to_json().unwrap().contains("shared"));
    std::fs::remove_dir_all(&dir).unwrap();
}

fn args(s: &str) -> Vec<String> {
    s.split_whitespace().map(String::from).collect()
}

#[test]
fn command_line_options() {
    let Command::Train(t) = parse(&args("train --data d.txt --arch llama --embd 64 --experts 8")).unwrap() else { panic!() };
    let m = t.model.moe.expect("experts");
    // dense width 8·64/3 → 192 (×32); 2 per token: 96
    assert_eq!((m.experts, m.top_k, m.hidden, m.aux_weight), (8, 2, 96, 0.01));
    let Command::Train(t) = parse(&args("train --data d.txt --arch llama --experts 4 --expert-top-k 1 --expert-hidden 64 --aux-loss 0")).unwrap() else { panic!() };
    assert_eq!(t.model.moe, Some(moe(4, 1, 64, 0.0)));
    let Command::Train(t) = parse(&args("train --data d.txt --arch llama --experts 4 --aux-loss 0 --expert-bias-rate 0.001")).unwrap() else { panic!() };
    assert_eq!(t.model.moe.map(|m| (m.aux_weight, m.bias_rate)), Some((0.0, 0.001)));
    let Command::Train(t) = parse(&args("train --data d.txt --arch llama --experts 4 --shared-expert 48")).unwrap() else { panic!() };
    assert_eq!(t.model.moe.map(|m| m.shared), Some(48));
    let Command::Train(t) = parse(&args("train --data d.txt --arch llama --experts 0")).unwrap() else { panic!() };
    assert_eq!(t.model.moe, None);
    for bad in [
        "train --data d.txt --experts 4",
        "train --data d.txt --arch llama --expert-top-k 2",
        "train --data d.txt --arch llama --aux-loss 0.1",
        "train --data d.txt --arch llama --experts 4 --expert-top-k 5",
        "train --data d.txt --arch llama --experts 1",
        "train --data d.txt --arch llama --experts 4 --aux-loss -1",
        "train --data d.txt --arch llama --experts 4 --expert-bias-rate -0.1",
        "train --data d.txt --arch llama --expert-bias-rate 0.001",
        "train --data d.txt --arch llama --shared-expert 32",
        "train --data d.txt --arch llama --experts 4 --shared-expert -1",
        "train --resume m --data d.txt --experts 4",
    ] {
        assert!(matches!(parse(&args(bad)), Err(Error::Config(_))), "{bad}");
    }
}

fn cyclic() -> (TokenDataset, TokenDataset) {
    TokenDataset::new((0..400).map(|i| i % 7).collect()).split(0.8).unwrap()
}

#[test]
fn moe_training_learns_and_resumes_exactly() {
    let (tr, val) = cyclic();
    let c = GptConfig { vocab_size: 7, n_embd: 32, dropout: 0.1, moe: Some(moe(4, 2, 32, 0.01)), ..config() };
    for optimizer in [OptimizerKind::AdamW, OptimizerKind::Muon { momentum: 0.95 }] {
        let gpt = Gpt::<f32>::new(c.clone()).unwrap();
        let tc = TrainConfig {
            steps: 60,
            batch_size: 8,
            learning_rate: 1e-2,
            min_learning_rate: 1e-3,
            warmup_steps: 5,
            eval_interval: 60,
            eval_batches: 2,
            optimizer,
            ..TrainConfig::default()
        };
        let logs = train(&gpt, &tr, Some(&val), &tc, |_| {}).unwrap();
        assert!(logs.iter().all(|l| l.expert_imbalance.is_some_and(|m| (1.0..=4.0).contains(&m))));
        let (first, last) = (logs[0].train_loss, logs[59].train_loss);
        assert!(last < first / 4.0, "{optimizer:?}: loss {first} → {last}");
        assert!(logs[59].val_loss.unwrap() < 0.5, "{optimizer:?}");
        let load = match gpt.blocks()[0].mlp() {
            rust_gpt::transformer::Mlp::Moe(m) => m.load(),
            rust_gpt::transformer::Mlp::Dense(_) => panic!("experts"),
        };
        assert!(load.iter().sum::<usize>() > 0);
    }
    // resume: stop after 3 of 7 steps, continue from the saved weights (with the routing
    // biases) and state
    for bias_rate in [0.0, 0.05] {
        let c = GptConfig { moe: Some(MoeConfig { bias_rate, ..moe(4, 2, 32, 0.01) }), ..c.clone() };
        let tc = TrainConfig { steps: 7, batch_size: 4, warmup_steps: 2, eval_interval: 3, eval_batches: 2, save_interval: Some(3), ..TrainConfig::default() };
        let full_model = Gpt::<f32>::new(c.clone()).unwrap();
        let full = train(&full_model, &tr, Some(&val), &tc, |_| {}).unwrap();
        let first = Gpt::<f32>::new(c.clone()).unwrap();
        let mut saved: Option<(Vec<u8>, TrainState<f32>)> = None;
        let r = train_resumable(&first, &tr, Some(&val), &tc, None, |_| {}, |s| {
            saved = Some((weights_to_bytes(&first), s.clone()));
            Err(Error::Io("stop".into()))
        });
        assert_eq!(r, Err(Error::Io("stop".into())));
        let (weights, state) = saved.unwrap();
        let resumed = Gpt::<f32>::new(c).unwrap();
        load_weights_from_bytes(&resumed, &weights).unwrap();
        let rest = train_resumable(&resumed, &tr, Some(&val), &tc, Some(state), |_| {}, |_| Ok(())).unwrap();
        assert_eq!(rest[..], full[3..]);
        assert_eq!(weights_to_bytes(&resumed), weights_to_bytes(&full_model));
        assert_eq!(full_model.expert_biases().iter().flatten().any(|&b| b != 0.0), bias_rate > 0.0);
    }
}
