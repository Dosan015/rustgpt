//! Finite-difference check of every entry of every parameter of a whole model.

use rust_grad::nn::Module;
use rust_gpt::model::{Architecture, Gpt, GptConfig, NormPosition};
use rust_math::Tensor;

/// f64, vocab 16, block 4, 1 layer, 2 heads, n_embd 8: GPT-2 pre/post-norm and Llama.
#[test]
fn full_transformer_gradcheck() {
    let base = GptConfig { vocab_size: 16, block_size: 4, n_layer: 1, n_head: 2, n_embd: 8, dropout: 0.0, norm: NormPosition::Pre, arch: Architecture::Gpt2, seed: 3, moe: None };
    let configs = [base.clone(), GptConfig { norm: NormPosition::Post, ..base.clone() }, GptConfig { arch: Architecture::Llama, ..base }];
    // batch 2 × block 4
    let (ids, targets) = ([1, 5, 9, 15, 0, 7, 3, 12], [5, 9, 15, 2, 7, 3, 12, 11]);
    let eps = 1e-6;
    for config in configs {
        let name = format!("{:?} {:?}", config.norm, config.arch);
        let gpt = Gpt::<f64>::new(config).unwrap();
        gpt.loss(&ids, &targets, 2).unwrap().backward().unwrap();
        let (mut worst, mut checked) = (0.0f64, 0usize);
        for (pi, p) in gpt.parameters().iter().enumerate() {
            let grad = p.grad().unwrap_or_else(|| panic!("{name}: parameter {pi} has no gradient"));
            let value = p.value().clone();
            for j in 0..value.len() {
                let loss_at = |delta: f64| {
                    let mut data = value.as_slice().to_vec();
                    data[j] += delta;
                    p.set_value(Tensor::new(value.shape().clone(), data).unwrap()).unwrap();
                    gpt.loss(&ids, &targets, 2).unwrap().item().unwrap()
                };
                let numeric = (loss_at(eps) - loss_at(-eps)) / (2.0 * eps);
                let analytic = grad.as_slice()[j];
                let err = (analytic - numeric).abs() / 1f64.max(analytic.abs()).max(numeric.abs());
                assert!(err < 1e-6, "{name}: parameter {pi} entry {j}: analytic {analytic} numeric {numeric}");
                worst = worst.max(err);
                checked += 1;
            }
            p.set_value(value).unwrap();
        }
        assert_eq!(checked, gpt.num_parameters());
        eprintln!("{name}: {checked} entries, worst error {worst:.2e}");
    }
}
