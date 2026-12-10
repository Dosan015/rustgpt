use rust_grad::nn::Module;
use rust_grad::Var;
use rust_gpt::attention::CausalSelfAttention;
use rust_gpt::model::{Architecture, Gpt, GptConfig, NormPosition};
use rust_gpt::transformer::{Block, FeedForward};
use rust_gpt::Error;
use rust_math::{MathError, Rng, Shape, Tensor};

fn small(norm: NormPosition) -> GptConfig {
    GptConfig { vocab_size: 7, block_size: 6, n_layer: 2, n_head: 2, n_embd: 8, dropout: 0.0, norm, arch: Architecture::Gpt2, seed: 1, moe: None }
}

fn llama() -> GptConfig {
    GptConfig { arch: Architecture::Llama, ..small(NormPosition::Pre) }
}

/// GPT-2 pre-norm and post-norm, and Llama.
fn variants() -> [GptConfig; 3] {
    [small(NormPosition::Pre), small(NormPosition::Post), llama()]
}

#[test]
fn config_validation() {
    assert!(GptConfig::tiny(10, 8).validate().is_ok());
    assert_eq!(GptConfig::tiny(10, 8).head_dim(), 16);
    let bad = [
        GptConfig { vocab_size: 0, ..GptConfig::tiny(10, 8) },
        GptConfig { block_size: 0, ..GptConfig::tiny(10, 8) },
        GptConfig { n_layer: 0, ..GptConfig::tiny(10, 8) },
        GptConfig { n_head: 0, ..GptConfig::tiny(10, 8) },
        GptConfig { n_embd: 0, ..GptConfig::tiny(10, 8) },
        GptConfig { n_head: 3, ..GptConfig::tiny(10, 8) },
        GptConfig { dropout: 1.0, ..GptConfig::tiny(10, 8) },
        GptConfig { dropout: -0.1, ..GptConfig::tiny(10, 8) },
        GptConfig { norm: NormPosition::Post, ..llama() },
        GptConfig { n_head: 8, ..llama() }, // head width 1: RoPE rotates pairs
    ];
    for c in bad {
        assert!(matches!(c.validate(), Err(Error::Config(_))), "{c:?}");
        assert!(matches!(Gpt::<f32>::new(c.clone()), Err(Error::Config(_))));
        let mut rng = Rng::new(0);
        assert!(CausalSelfAttention::<f32>::new(&c, &mut rng).is_err());
        assert!(FeedForward::<f32>::new(&c, &mut rng).is_err());
        assert!(Block::<f32>::new(&c, &mut rng).is_err());
    }
}

#[test]
fn parameter_count_matches_formula() {
    let (v, t, d, l) = (7usize, 6usize, 8usize, 2usize);
    let per_block = 2 * d + 4 * (d * d + d) + 2 * d + (d * 4 * d + 4 * d) + (4 * d * d + d);
    let pre = Gpt::<f32>::new(small(NormPosition::Pre)).unwrap();
    assert_eq!(pre.num_parameters(), v * d + t * d + l * per_block + 2 * d + d * v);
    let post = Gpt::<f32>::new(small(NormPosition::Post)).unwrap();
    assert_eq!(post.num_parameters(), v * d + t * d + l * per_block + d * v, "no final LayerNorm");
    assert_eq!(pre.config(), &small(NormPosition::Pre));
}

#[test]
fn llama_parameter_count_matches_formula() {
    let (v, d, l) = (7usize, 8usize, 2usize);
    let c = llama();
    let h = c.ffn_hidden();
    assert_eq!(h, 32, "8·8/3 = 21.3 rounded up to 32");
    // RMSNorm weights, four bias-free projections, gate/up/down; no position table, no biases
    let per_block = d + 4 * d * d + d + 3 * d * h;
    let gpt = Gpt::<f32>::new(c.clone()).unwrap();
    assert_eq!(gpt.num_parameters(), v * d + l * per_block + d + d * v);
    assert_eq!(GptConfig { n_embd: 512, ..c.clone() }.ffn_hidden(), 1376);
    assert_eq!(small(NormPosition::Pre).ffn_hidden(), 32, "GPT-2: 4·D");
    let mut rng = Rng::new(0);
    assert_eq!(FeedForward::<f64>::new(&c, &mut rng).unwrap().parameters().len(), 3);
    assert_eq!(CausalSelfAttention::<f64>::new(&c, &mut rng).unwrap().parameters().len(), 4);
}

#[test]
fn forward_shapes_and_batches_are_independent() {
    let gpt = Gpt::<f64>::new(small(NormPosition::Pre)).unwrap();
    let a = [1, 2, 3, 4];
    let b = [5, 6, 0, 1];
    let both = gpt.forward(&[a, b].concat(), 2).unwrap();
    assert_eq!(both.shape(), Shape::Tensor(vec![2, 4, 7]));
    let alone = gpt.forward(&b, 1).unwrap();
    let both = both.value();
    let second = &both.as_slice()[4 * 7..];
    for (x, y) in second.iter().zip(alone.value().iter()) {
        assert!((x - y).abs() < 1e-12, "sequences in a batch must not interact");
    }
}

#[test]
fn attention_is_causal() {
    for config in variants() {
        let (norm, arch) = (config.norm, config.arch);
        let gpt = Gpt::<f64>::new(config).unwrap();
        let x = gpt.forward(&[1, 2, 3, 4, 5], 1).unwrap().value().clone();
        let y = gpt.forward(&[1, 2, 3, 6, 0], 1).unwrap().value().clone(); // change positions 3, 4
        let v = 7;
        for pos in 0..5 {
            let same = x.as_slice()[pos * v..(pos + 1) * v]
                .iter()
                .zip(&y.as_slice()[pos * v..(pos + 1) * v])
                .all(|(a, b)| (a - b).abs() < 1e-12);
            assert_eq!(same, pos < 3, "{norm:?} {arch:?}: position {pos} must {}depend on later tokens", if pos < 3 { "not " } else { "" });
        }
    }
}

#[test]
fn forward_errors() {
    let gpt = Gpt::<f32>::new(small(NormPosition::Pre)).unwrap();
    for (ids, b) in [(vec![1, 2, 3], 0), (vec![1, 2, 3], 2), (vec![1; 7], 1), (vec![], 1)] {
        assert!(matches!(gpt.forward(&ids, b), Err(Error::Config(_))), "{ids:?} / {b}");
    }
    assert!(matches!(gpt.forward(&[7], 1), Err(Error::Math(MathError::OutOfBounds { .. }))));
    assert!(matches!(gpt.loss(&[1, 2], &[1], 1), Err(Error::Config(_))));
    assert!(matches!(gpt.loss(&[1, 2], &[1, 9], 1), Err(Error::Math(MathError::OutOfBounds { .. }))));
}

#[test]
fn sublayer_shape_errors() {
    let c = small(NormPosition::Pre);
    let mut rng = Rng::new(0);
    let attn = CausalSelfAttention::<f64>::new(&c, &mut rng).unwrap();
    let rank2 = Var::constant(Tensor::zeros([3, 8]).unwrap());
    assert_eq!(
        attn.forward(&rank2).unwrap_err(),
        Error::Math(MathError::DimensionMismatch { expected: 3, found: 2 })
    );
    let wide = Var::constant(Tensor::zeros([1, 3, 9]).unwrap());
    assert_eq!(
        attn.forward(&wide).unwrap_err(),
        Error::Math(MathError::DimensionMismatch { expected: 8, found: 9 })
    );
    let ff = FeedForward::<f64>::new(&c, &mut rng).unwrap();
    assert!(ff.forward(&wide).is_err());
    assert_eq!(ff.parameters().len(), 4);
    let block = Block::<f64>::new(&c, &mut rng).unwrap();
    assert!(block.forward(&wide).is_err());
    assert_eq!(attn.parameters().len(), 8);
}

/// Finite-difference check of ∂loss/∂θ for a sample of entries of every parameter.
fn check_parameter_gradients(config: GptConfig) {
    let name = format!("{:?} {:?}", config.norm, config.arch);
    let gpt = Gpt::<f64>::new(config).unwrap();
    let (ids, targets) = ([1, 2, 3, 4, 5, 6], [2, 3, 4, 5, 6, 0]);
    gpt.loss(&ids, &targets, 2).unwrap().backward().unwrap();
    let eps = 1e-6;
    let mut worst = 0.0f64;
    for p in gpt.parameters() {
        let grad = p.grad().expect("every parameter gets a gradient");
        let base = p.value().clone();
        let n = base.len();
        for j in [0, n / 3, n / 2, n - 1] {
            let loss_at = |delta: f64| {
                let mut data = base.as_slice().to_vec();
                data[j] += delta;
                p.set_value(Tensor::new(base.shape().clone(), data).unwrap()).unwrap();
                gpt.loss(&ids, &targets, 2).unwrap().item().unwrap()
            };
            let numeric = (loss_at(eps) - loss_at(-eps)) / (2.0 * eps);
            let analytic = grad.as_slice()[j];
            worst = worst.max((analytic - numeric).abs() / 1f64.max(analytic.abs()).max(numeric.abs()));
        }
        p.set_value(base).unwrap();
    }
    assert!(worst < 1e-5, "{name}: worst gradient error {worst}");
}

#[test]
fn parameter_gradients_pre_norm() {
    check_parameter_gradients(small(NormPosition::Pre));
}

#[test]
fn parameter_gradients_post_norm() {
    check_parameter_gradients(small(NormPosition::Post));
}

#[test]
fn parameter_gradients_llama() {
    check_parameter_gradients(llama());
}

#[test]
fn llama_positions_matter_without_a_position_table() {
    // RoPE alone must tell positions apart: swapping two earlier tokens changes the
    // logits at a later position (a bag of tokens would not).
    let gpt = Gpt::<f64>::new(llama()).unwrap();
    let a = gpt.forward(&[1, 2, 3], 1).unwrap().value().clone();
    let b = gpt.forward(&[2, 1, 3], 1).unwrap().value().clone();
    let last = |t: &Tensor<f64>| t.as_slice()[2 * 7..].to_vec();
    assert!(last(&a).iter().zip(last(&b)).any(|(x, y)| (x - y).abs() > 1e-6));
}

#[test]
fn dropout_train_and_eval() {
    let config = GptConfig { dropout: 0.5, ..small(NormPosition::Pre) };
    let gpt = Gpt::<f64>::new(config).unwrap();
    let ids = [1, 2, 3];
    let a = gpt.forward(&ids, 1).unwrap().value().clone();
    let b = gpt.forward(&ids, 1).unwrap().value().clone();
    assert_ne!(a, b, "training mode: fresh dropout masks");
    gpt.set_training(false);
    let c = gpt.forward(&ids, 1).unwrap().value().clone();
    let d = gpt.forward(&ids, 1).unwrap().value().clone();
    assert_eq!(c, d, "evaluation mode is deterministic");
}

#[test]
fn same_seed_same_model() {
    let a = Gpt::<f32>::new(small(NormPosition::Pre)).unwrap();
    let b = Gpt::<f32>::new(small(NormPosition::Pre)).unwrap();
    assert_eq!(*a.forward(&[1, 2], 1).unwrap().value(), *b.forward(&[1, 2], 1).unwrap().value());
}

#[test]
fn llama_initialisation_is_small_and_scaled_by_depth() {
    use rust_gpt::model::INIT_STD;
    // GPT-2/Llama scheme: N(0, 0.02²), residual projections / √(2L); a wide model so the
    // sample standard deviations are close to the targets
    let c = GptConfig { n_embd: 64, n_head: 4, n_layer: 4, vocab_size: 300, ..llama() };
    assert!((c.residual_init_std() - INIT_STD / 8f64.sqrt()).abs() < 1e-15);
    let gpt = Gpt::<f64>::new(c.clone()).unwrap();
    let std = |p: &Var<f64>| {
        let v = p.value();
        (v.iter().map(|x| x * x).sum::<f64>() / v.len() as f64).sqrt()
    };
    let params = gpt.parameters();
    // token embedding, then per block: norm, q, k, v, o, norm, gate, up, down; final norm, lm_head
    let per_block = 9;
    for b in 0..c.n_layer {
        let block = &params[1 + b * per_block..1 + (b + 1) * per_block];
        for (i, want) in [(1, INIT_STD), (2, INIT_STD), (3, INIT_STD), (4, c.residual_init_std()), (6, INIT_STD), (7, INIT_STD), (8, c.residual_init_std())] {
            let got = std(&block[i]);
            assert!((got / want - 1.0).abs() < 0.1, "block {b} param {i}: std {got}, want {want}");
        }
    }
    assert!((std(params.last().unwrap()) / INIT_STD - 1.0).abs() < 0.1, "lm_head");
    // GPT-2 keeps Xavier: q of a 64-wide layer has std √(2/128) = 0.125
    let gpt2 = Gpt::<f64>::new(GptConfig { arch: Architecture::Gpt2, ..c }).unwrap();
    let q = &gpt2.parameters()[4]; // token, position, ln1 gamma, ln1 beta, q weight
    assert!((std(q) / 0.125 - 1.0).abs() < 0.1, "{}", std(q));
}
