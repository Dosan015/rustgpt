//! The Vulkan Llama against `rust_gpt::Gpt` on the CPU in f64: logits, loss and every
//! parameter's gradient. Skips without Vulkan or shaderc unless `RUST_VULKAN_REQUIRED=1`.

use rust_gpt::dataset::IGNORE;
use rust_gpt::model::{Architecture, Gpt, GptConfig, MoeConfig, NormPosition};
use rust_grad::nn::Module;
use rust_math::{Rng, Tensor};
use rust_vulkan::{Device, Error, GpuModel};

fn device() -> Option<Device> {
    match Device::best() {
        Ok(d) => Some(d),
        Err(Error::Unavailable(msg)) if std::env::var("RUST_VULKAN_REQUIRED").as_deref() != Ok("1") => {
            eprintln!("skipped: {msg}");
            None
        }
        Err(e) => panic!("{e}"),
    }
}

fn config(vocab: usize, block: usize, layers: usize, heads: usize, embd: usize, dropout: f64) -> GptConfig {
    GptConfig { vocab_size: vocab, block_size: block, n_layer: layers, n_head: heads, n_embd: embd, dropout, norm: NormPosition::Pre, arch: Architecture::Llama, seed: 7, moe: None }
}

fn batch(n: usize, vocab: usize, seed: u64) -> (Vec<usize>, Vec<usize>) {
    let mut rng = Rng::new(seed);
    let ids: Vec<usize> = (0..n).map(|_| (rng.next_u64() % vocab as u64) as usize).collect();
    let targets: Vec<usize> = (0..n).map(|_| (rng.next_u64() % vocab as u64) as usize).collect();
    (ids, targets)
}

/// A CPU f64 model with the same weights as the f32 one.
fn cpu64(gpt: &Gpt<f32>) -> Gpt<f64> {
    let g64 = Gpt::<f64>::new(gpt.config().clone()).unwrap();
    for (p64, p32) in g64.parameters().iter().zip(gpt.parameters()) {
        let v = p32.value();
        p64.set_value(Tensor::new(v.shape().clone(), v.as_slice().iter().map(|&x| x as f64).collect()).unwrap()).unwrap();
    }
    g64
}

/// max |gpu − ref| / max |ref|
fn rel_err(gpu: &[f32], reference: &[f64]) -> f64 {
    let scale = reference.iter().fold(0.0f64, |m, &r| m.max(r.abs())).max(1e-30);
    gpu.iter().zip(reference).map(|(&g, &r)| (g as f64 - r).abs()).fold(0.0, f64::max) / scale
}

fn check_against_cpu(cfg: GptConfig, b: usize, t: usize) {
    check_with_targets(cfg, b, t, |_, target| target);
}

/// `edit(i, target)` replaces target `i`.
fn check_with_targets(cfg: GptConfig, b: usize, t: usize, edit: impl Fn(usize, usize) -> usize) {
    let Some(dev) = device() else { return };
    let gpt = Gpt::<f32>::new(cfg.clone()).unwrap();
    let mut gpu = GpuModel::new(&dev, &gpt).unwrap();
    let reference = cpu64(&gpt);
    let (ids, targets) = batch(b * t, cfg.vocab_size, 3);
    let targets: Vec<usize> = targets.into_iter().enumerate().map(|(i, t)| edit(i, t)).collect();

    let logits = gpu.logits(&ids, b).unwrap();
    let expected = reference.forward(&ids, b).unwrap();
    let err = rel_err(&logits, expected.value().as_slice());
    assert!(err < 1e-5, "logits: {err:e}");

    let loss = gpu.forward_backward(&ids, &targets, b, 1.0, 0).unwrap();
    let cpu_loss = reference.loss(&ids, &targets, b).unwrap();
    cpu_loss.backward().unwrap();
    let cpu_loss = cpu_loss.value().as_slice()[0];
    assert!((loss - cpu_loss).abs() < 1e-5 * cpu_loss, "loss {loss} vs {cpu_loss}");
    assert!((gpu.loss(&ids, &targets, b).unwrap() - loss).abs() < 1e-6 * loss);
    for (i, (g, p)) in gpu.gradients().iter().zip(reference.parameters()).enumerate() {
        let err = rel_err(&g.download().unwrap(), p.grad().unwrap().as_slice());
        assert!(err < 2e-4, "{cfg:?}: gradient of parameter {i}: {err:e}");
    }
}

#[test]
fn matches_the_cpu_model() {
    check_against_cpu(config(50, 16, 2, 2, 32, 0.0), 3, 11);
}

#[test]
fn matches_the_cpu_model_with_more_heads_and_layers() {
    check_against_cpu(config(97, 24, 3, 4, 64, 0.0), 2, 24);
}

/// Whole tiles everywhere (the vectorised products): d 128, t 64, vocabulary 256.
#[test]
fn matches_the_cpu_model_on_tiled_shapes() {
    check_against_cpu(config(256, 64, 2, 2, 128, 0.0), 2, 64);
}

/// Chat fine-tuning: only some targets count, and the loss is the mean over those.
#[test]
fn matches_the_cpu_model_with_ignored_targets() {
    check_with_targets(config(53, 16, 2, 2, 32, 0.0), 3, 11, |i, t| if i % 11 < 5 { IGNORE } else { t });
    // nothing to learn: loss 0, no gradient
    let Some(dev) = device() else { return };
    let mut gpu = GpuModel::new(&dev, &Gpt::<f32>::new(config(20, 8, 1, 2, 16, 0.0)).unwrap()).unwrap();
    assert_eq!(gpu.forward_backward(&[1, 2, 3], &[IGNORE; 3], 1, 1.0, 0).unwrap(), 0.0);
    assert_eq!(gpu.gradient_norm().unwrap(), 0.0);
    assert!(matches!(gpu.loss(&[1, 2, 3], &[IGNORE, 20, 1], 1), Err(Error::Config(_))));
    assert!(matches!(gpu.loss(&[1, IGNORE, 3], &[1, 1, 1], 1), Err(Error::Config(_))));
}

#[test]
fn gradients_accumulate_and_repeat_bit_for_bit() {
    let Some(dev) = device() else { return };
    let cfg = config(40, 12, 2, 2, 32, 0.0);
    let gpt = Gpt::<f32>::new(cfg.clone()).unwrap();
    let mut gpu = GpuModel::new(&dev, &gpt).unwrap();
    let (ids, targets) = batch(2 * 12, cfg.vocab_size, 5);
    let l1 = gpu.forward_backward(&ids, &targets, 2, 1.0, 0).unwrap();
    let once: Vec<Vec<f32>> = gpu.gradients().iter().map(|g| g.download().unwrap()).collect();
    // a second step adds the same gradients (products accumulate in their fma chains, so
    // twice up to rounding)
    let l2 = gpu.forward_backward(&ids, &targets, 2, 1.0, 0).unwrap();
    assert_eq!(l1.to_bits(), l2.to_bits());
    for (g, o) in gpu.gradients().iter().zip(&once) {
        let twice: Vec<f64> = o.iter().map(|&v| 2.0 * v as f64).collect();
        assert!(rel_err(&g.download().unwrap(), &twice) < 1e-6);
    }
    gpu.zero_grad().unwrap();
    gpu.forward_backward(&ids, &targets, 2, 1.0, 0).unwrap();
    let again: Vec<Vec<f32>> = gpu.gradients().iter().map(|g| g.download().unwrap()).collect();
    assert_eq!(again, once);
    // norm and scaling
    let norm: f64 = once.iter().flatten().map(|&v| v as f64 * v as f64).sum::<f64>().sqrt();
    assert!((gpu.gradient_norm().unwrap() - norm).abs() < 1e-5 * norm);
    gpu.scale_gradients(0.5).unwrap();
    assert_eq!(gpu.gradients()[3].download().unwrap(), once[3].iter().map(|v| v * 0.5).collect::<Vec<_>>());
    // another shape reallocates the activations
    let (ids3, targets3) = batch(3 * 5, cfg.vocab_size, 6);
    assert!(gpu.forward_backward(&ids3, &targets3, 3, 1.0, 0).unwrap().is_finite());
}

#[test]
fn parameters_round_trip_and_reach_the_forward_pass() {
    let Some(dev) = device() else { return };
    let cfg = config(30, 8, 1, 2, 16, 0.0);
    let gpt = Gpt::<f32>::new(cfg.clone()).unwrap();
    let mut gpu = GpuModel::new(&dev, &gpt).unwrap();
    assert_eq!(gpu.parameter_shapes().len(), gpt.parameters().len());
    let head: Vec<f32> = gpt.parameters().last().unwrap().value().as_slice().iter().map(|w| -2.0 * w).collect();
    let last = gpu.parameters().len() - 1;
    gpu.set_parameter(last, &head).unwrap();
    assert!(matches!(gpu.set_parameter(last + 1, &head), Err(Error::Config(_))));
    assert!(matches!(gpu.set_parameter(last, &head[1..]), Err(Error::Config(_))));
    let other = Gpt::<f32>::new(GptConfig { seed: 99, ..cfg.clone() }).unwrap();
    gpu.copy_to(&other).unwrap();
    assert_eq!(other.parameters()[last].value().as_slice(), &head[..]);
    let (ids, _) = batch(8, cfg.vocab_size, 1);
    let cpu = other.forward(&ids, 1).unwrap();
    assert!(rel_err(&gpu.logits(&ids, 1).unwrap(), &cpu.value().as_slice().iter().map(|&v| v as f64).collect::<Vec<_>>()) < 1e-5);
    let wider = Gpt::<f32>::new(config(31, 8, 1, 2, 16, 0.0)).unwrap();
    assert!(matches!(gpu.copy_to(&wider), Err(Error::Config(_))));
}

#[test]
fn rejects_unsupported_models_and_inputs() {
    let Some(dev) = device() else { return };
    let gpt2 = Gpt::<f32>::new(GptConfig { arch: Architecture::Gpt2, ..config(20, 8, 1, 2, 16, 0.0) }).unwrap();
    assert!(matches!(GpuModel::new(&dev, &gpt2), Err(Error::Config(_))));
    let moe = MoeConfig { experts: 2, top_k: 1, hidden: 16, aux_weight: 0.0, bias_rate: 0.0, shared: 0 };
    let experts = Gpt::<f32>::new(GptConfig { moe: Some(moe), ..config(20, 8, 1, 2, 16, 0.0) });
    if let Ok(experts) = experts {
        assert!(matches!(GpuModel::new(&dev, &experts), Err(Error::Config(_))));
    }
    let (ids, targets) = batch(8, 20, 2);
    let gpt = Gpt::<f32>::new(config(20, 8, 1, 2, 16, 0.0)).unwrap();
    let mut gpu = GpuModel::new(&dev, &gpt).unwrap();
    assert!(matches!(gpu.forward_backward(&ids, &targets[1..], 1, 1.0, 0), Err(Error::Config(_))));
    assert!(matches!(gpu.forward_backward(&ids, &targets, 3, 1.0, 0), Err(Error::Config(_))));
    let long = vec![0; 9];
    assert!(matches!(gpu.forward_backward(&long, &long, 1, 1.0, 0), Err(Error::Config(_))));
    assert!(matches!(gpu.forward_backward(&[20; 8], &targets, 1, 1.0, 0), Err(Error::Config(_))));
}

/// With dropout: evaluation mode equals the CPU model in evaluation mode; in training mode
/// the masks repeat for a seed and change with it, and the gradient is the derivative of the
/// loss with those masks (a central difference along the gradient).
#[test]
fn dropout_trains_with_consistent_gradients() {
    let Some(dev) = device() else { return };
    let cfg = config(40, 16, 2, 2, 32, 0.2);
    let gpt = Gpt::<f32>::new(cfg.clone()).unwrap();
    let mut gpu = GpuModel::new(&dev, &gpt).unwrap();
    let (b, t) = (2, 16);
    let (ids, targets) = batch(b * t, cfg.vocab_size, 9);

    let reference = cpu64(&gpt);
    reference.set_training(false);
    gpu.set_training(false);
    assert!(!gpu.is_training());
    let eval = gpu.loss(&ids, &targets, b).unwrap();
    let cpu = reference.loss(&ids, &targets, b).unwrap().value().as_slice()[0];
    assert!((eval - cpu).abs() < 1e-5 * cpu, "eval loss {eval} vs {cpu}");
    gpu.set_training(true);

    let l1 = gpu.forward_backward(&ids, &targets, b, 1.0, 42).unwrap();
    let grads: Vec<Vec<f32>> = gpu.gradients().iter().map(|g| g.download().unwrap()).collect();
    assert!((l1 - eval).abs() > 1e-4, "dropout changed nothing");
    gpu.zero_grad().unwrap();
    assert_eq!(gpu.forward_backward(&ids, &targets, b, 1.0, 42).unwrap().to_bits(), l1.to_bits());
    assert_eq!(gpu.gradients().iter().map(|g| g.download().unwrap()).collect::<Vec<_>>(), grads);
    assert_ne!(gpu.forward_backward(&ids, &targets, b, 1.0, 43).unwrap().to_bits(), l1.to_bits());

    // L(w ± ε·g) with the masks of seed 42: (L+ − L−) / 2ε ≈ |g|²
    let weights: Vec<Vec<f32>> = gpu.parameters().iter().map(|p| p.download().unwrap()).collect();
    let norm2: f64 = grads.iter().flatten().map(|&g| g as f64 * g as f64).sum();
    let eps = 1e-2 / norm2.sqrt();
    let mut at = |sign: f64| {
        for (i, (w, g)) in weights.iter().zip(&grads).enumerate() {
            let moved: Vec<f32> = w.iter().zip(g).map(|(&w, &g)| (w as f64 + sign * eps * g as f64) as f32).collect();
            gpu.set_parameter(i, &moved).unwrap();
        }
        gpu.zero_grad().unwrap();
        gpu.forward_backward(&ids, &targets, b, 1.0, 42).unwrap()
    };
    let slope = (at(1.0) - at(-1.0)) / (2.0 * eps);
    assert!((slope - norm2).abs() < 0.02 * norm2, "slope {slope} vs |g|² {norm2}");
}
