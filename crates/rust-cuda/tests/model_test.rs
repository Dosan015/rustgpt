//! The GPU Llama against `rust_gpt::Gpt` on the CPU (in f64): logits, loss and every
//! parameter's gradient. Without CUDA every test prints "skipped" and passes, unless
//! `RUST_CUDA_REQUIRED=1`.

use rust_cuda::{Device, Error, GpuModel};
use rust_gpt::dataset::IGNORE;
use rust_gpt::model::{Architecture, Gpt, GptConfig, MoeConfig, NormPosition};
use rust_grad::nn::Module;
use rust_math::{Rng, Tensor};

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

/// Chat fine-tuning's mask: targets `i` with `i % 11 < 5` are skipped.
fn masked(i: usize, target: usize) -> usize {
    if i % 11 < 5 { IGNORE } else { target }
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
    for (i, (g, p)) in gpu.gradients().iter().zip(reference.parameters()).enumerate() {
        let err = rel_err(&g.download().unwrap(), p.grad().unwrap().as_slice());
        assert!(err < 2e-4, "{cfg:?}: gradient of parameter {i}: {err:e}");
    }
    assert!((gpu.loss(&ids, &targets, b).unwrap() - loss).abs() < 1e-6 * loss);
}

/// Chat fine-tuning: only some targets count, and the loss is the mean over those.
#[test]
fn matches_the_cpu_model_with_ignored_targets() {
    check_with_targets(config(53, 16, 2, 2, 32, 0.0), 3, 11, masked);
    // nothing to learn: loss 0, no gradient
    let Some(dev) = device() else { return };
    let mut gpu = GpuModel::new(&dev, &Gpt::<f32>::new(config(20, 8, 1, 2, 16, 0.0)).unwrap()).unwrap();
    assert_eq!(gpu.forward_backward(&[1, 2, 3], &[IGNORE; 3], 1, 1.0, 0).unwrap(), 0.0);
    assert_eq!(gpu.gradient_norm().unwrap(), 0.0);
    assert!(matches!(gpu.loss(&[1, 2, 3], &[IGNORE, 20, 1], 1), Err(Error::Config(_))));
    assert!(matches!(gpu.loss(&[1, IGNORE, 3], &[1, 1, 1], 1), Err(Error::Config(_))));
}

/// The bf16 paths (staged products: vocabulary 97; bf16 activations: 104) with skipped targets.
#[test]
fn bf16_matches_the_cpu_model_with_ignored_targets() {
    let Some(dev) = device() else { return };
    if older_than(dev.info(), (8, 0), "the bf16 path") {
        return;
    }
    for vocab in [97, 104] {
        let cfg = config(vocab, 80, 2, 2, 128, 0.0);
        let gpt = Gpt::<f32>::new(cfg.clone()).unwrap();
        let mut gpu = GpuModel::new(&dev, &gpt).unwrap();
        gpu.set_bf16(true).unwrap();
        assert_eq!(gpu.uses_bf16_activations(), vocab == 104);
        let reference = cpu64(&gpt);
        let (b, t) = (2, 80);
        let (ids, targets) = batch(b * t, cfg.vocab_size, 3);
        let targets: Vec<usize> = targets.into_iter().enumerate().map(|(i, t)| masked(i, t)).collect();
        let loss = gpu.forward_backward(&ids, &targets, b, 1.0, 0).unwrap();
        let cpu_loss = reference.loss(&ids, &targets, b).unwrap();
        cpu_loss.backward().unwrap();
        let cpu_loss = cpu_loss.value().as_slice()[0];
        assert!((loss - cpu_loss).abs() < 1e-3 * cpu_loss, "{vocab}: loss {loss} vs {cpu_loss}");
        for (i, (g, p)) in gpu.gradients().iter().zip(reference.parameters()).enumerate() {
            let err = rel_err(&g.download().unwrap(), p.grad().unwrap().as_slice());
            assert!(err < 3e-2, "{vocab}: gradient of parameter {i}: {err:e}");
        }
        assert!((gpu.loss(&ids, &targets, b).unwrap() - loss).abs() < 1e-6 * loss);
    }
}


/// Whether the device is older than `min`; then the test is skipped with `what` as the reason.
fn older_than(info: &rust_cuda::DeviceInfo, min: (u32, u32), what: &str) -> bool {
    let old = info.compute_capability < min;
    if old {
        eprintln!("skipped on {} ({}): {what} needs sm_{}{}+", info.sm(), info.name, min.0, min.1);
    }
    old
}

#[test]
fn matches_the_cpu_model() {
    check_against_cpu(config(50, 16, 2, 2, 32, 0.0), 3, 11);
}

#[test]
fn matches_the_cpu_model_with_more_heads_and_layers() {
    check_against_cpu(config(97, 24, 3, 4, 64, 0.0), 2, 24);
}

/// bf16 products with fused attention (head size 64) stay within bf16 rounding of the CPU
/// f64 model; with dropout they use the unfused path's masks.
#[test]
fn bf16_with_fused_attention_matches_the_cpu_model() {
    let Some(dev) = device() else { return };
    if older_than(dev.info(), (8, 0), "the bf16 path (refusal checked)") {
        let gpt = Gpt::<f32>::new(config(20, 8, 1, 2, 32, 0.0)).unwrap();
        let err = GpuModel::new(&dev, &gpt).unwrap().set_bf16(true).unwrap_err();
        assert!(matches!(&err, Error::Config(m) if m.contains("requires sm_80+ (this GPU: sm_")), "{err}");
        return;
    }
    for vocab in [97, 104] {
        // head size 64; t = 80 is one full and one partial tile. Vocabulary 97: bf16 products
        // staged from f32 activations; 104 (a multiple of 8): bf16 activations
        let cfg = config(vocab, 80, 2, 2, 128, 0.0);
        let gpt = Gpt::<f32>::new(cfg.clone()).unwrap();
        let mut gpu = GpuModel::new(&dev, &gpt).unwrap();
        gpu.set_bf16(true).unwrap();
        assert!(gpu.bf16() && gpu.uses_flash());
        assert_eq!(gpu.uses_bf16_activations(), vocab == 104);
        let reference = cpu64(&gpt);
        let (b, t) = (2, 80);
        let (ids, targets) = batch(b * t, cfg.vocab_size, 3);
        let logits = gpu.logits(&ids, b).unwrap();
        let err = rel_err(&logits, reference.forward(&ids, b).unwrap().value().as_slice());
        assert!(err < 1e-2, "logits: {err:e}");
        let loss = gpu.forward_backward(&ids, &targets, b, 1.0, 0).unwrap();
        let cpu_loss = reference.loss(&ids, &targets, b).unwrap();
        cpu_loss.backward().unwrap();
        let cpu_loss = cpu_loss.value().as_slice()[0];
        assert!((loss - cpu_loss).abs() < 1e-3 * cpu_loss, "loss {loss} vs {cpu_loss}");
        for (i, (g, p)) in gpu.gradients().iter().zip(reference.parameters()).enumerate() {
            let err = rel_err(&g.download().unwrap(), p.grad().unwrap().as_slice());
            assert!(err < 3e-2, "gradient of parameter {i}: {err:e}");
        }
        // a changed parameter reaches the bf16 weight copies
        let last = reference.parameters().len() - 1;
        let head: Vec<f32> = gpt.parameters()[last].value().as_slice().iter().map(|w| -2.0 * w).collect();
        gpu.set_parameter(last, &head).unwrap();
        let shape = reference.parameters()[last].value().shape().clone();
        reference.parameters()[last].set_value(Tensor::new(shape, head.iter().map(|&w| w as f64).collect()).unwrap()).unwrap();
        let err = rel_err(&gpu.logits(&ids, b).unwrap(), reference.forward(&ids, b).unwrap().value().as_slice());
        assert!(err < 1e-2, "logits after set_parameter: {err:e}");

        // dropout: the fused kernels drop what the unfused f32 path drops
        let cfg = GptConfig { dropout: 0.3, ..cfg };
        let gpt = Gpt::<f32>::new(cfg).unwrap();
        let mut exact = GpuModel::new(&dev, &gpt).unwrap();
        let mut fused = GpuModel::new(&dev, &gpt).unwrap();
        fused.set_bf16(true).unwrap();
        let l_exact = exact.forward_backward(&ids, &targets, b, 1.0, 5).unwrap();
        let l_fused = fused.forward_backward(&ids, &targets, b, 1.0, 5).unwrap();
        assert!((l_exact - l_fused).abs() < 1e-3 * l_exact, "loss {l_fused} vs {l_exact}");
        for (i, (f, e)) in fused.gradients().iter().zip(exact.gradients()).enumerate() {
            let e: Vec<f64> = e.download().unwrap().iter().map(|&x| x as f64).collect();
            let err = rel_err(&f.download().unwrap(), &e);
            assert!(err < 3e-2, "dropout gradient of parameter {i}: {err:e}");
        }
        // and repeat bit for bit
        let first: Vec<Vec<f32>> = fused.gradients().iter().map(|g| g.download().unwrap()).collect();
        fused.zero_grad().unwrap();
        assert_eq!(fused.forward_backward(&ids, &targets, b, 1.0, 5).unwrap().to_bits(), l_fused.to_bits());
        let second: Vec<Vec<f32>> = fused.gradients().iter().map(|g| g.download().unwrap()).collect();
        assert_eq!(first, second);
    }
}

/// FP8 products (A2.2) against the CPU f64 model and the bf16 path: logits, loss and
/// gradients within FP8 rounding, parameter changes reaching the FP8 weight copies, and
/// repeated runs bit for bit.
#[test]
fn fp8_matches_the_cpu_model_and_the_bf16_path() {
    let Some(dev) = device() else { return };
    let cfg = config(104, 80, 2, 2, 128, 0.0);
    let gpt = Gpt::<f32>::new(cfg.clone()).unwrap();
    let mut gpu = GpuModel::new(&dev, &gpt).unwrap();
    if older_than(dev.info(), (8, 9), "the FP8 path (refusal checked)") {
        assert!(matches!(gpu.set_fp8(true), Err(Error::Config(_))));
        return;
    }
    gpu.set_fp8(true).unwrap();
    assert!(gpu.bf16() && gpu.uses_fp8());
    let mut bf16 = GpuModel::new(&dev, &gpt).unwrap();
    bf16.set_bf16(true).unwrap();
    assert!(!bf16.uses_fp8());
    let reference = cpu64(&gpt);
    let (b, t) = (2, 80);
    let (ids, targets) = batch(b * t, cfg.vocab_size, 3);
    let expected = reference.forward(&ids, b).unwrap();
    let logits = gpu.logits(&ids, b).unwrap();
    let err = rel_err(&logits, expected.value().as_slice());
    let err16 = rel_err(&bf16.logits(&ids, b).unwrap(), expected.value().as_slice());
    eprintln!("logits: fp8 {err:e}, bf16 {err16:e}");
    assert!(err < LOGITS, "logits: {err:e}");
    let loss = gpu.forward_backward(&ids, &targets, b, 1.0, 0).unwrap();
    let loss16 = bf16.forward_backward(&ids, &targets, b, 1.0, 0).unwrap();
    let cpu_loss = reference.loss(&ids, &targets, b).unwrap();
    cpu_loss.backward().unwrap();
    let cpu_loss = cpu_loss.value().as_slice()[0];
    eprintln!("loss: fp8 {loss}, bf16 {loss16}, cpu {cpu_loss}");
    assert!((loss - cpu_loss).abs() < LOSS * cpu_loss, "loss {loss} vs {cpu_loss}");
    for (i, ((g, g16), p)) in gpu.gradients().iter().zip(bf16.gradients()).zip(reference.parameters()).enumerate() {
        let err = rel_err(&g.download().unwrap(), p.grad().unwrap().as_slice());
        let err16 = rel_err(&g16.download().unwrap(), p.grad().unwrap().as_slice());
        eprintln!("gradient {i} {:?}: fp8 {err:e}, bf16 {err16:e}", p.value().shape().dims());
        assert!(err < GRADIENTS, "gradient of parameter {i}: {err:e}");
    }
    // a changed block matrix (layer 0's wo) reaches the FP8 copies
    let wo = 5;
    let w: Vec<f32> = gpt.parameters()[wo].value().as_slice().iter().map(|w| -3.0 * w).collect();
    gpu.set_parameter(wo, &w).unwrap();
    let shape = reference.parameters()[wo].value().shape().clone();
    reference.parameters()[wo].set_value(Tensor::new(shape, w.iter().map(|&x| x as f64).collect()).unwrap()).unwrap();
    let err = rel_err(&gpu.logits(&ids, b).unwrap(), reference.forward(&ids, b).unwrap().value().as_slice());
    assert!(err < LOGITS, "logits after set_parameter: {err:e}");
    // repeated runs are bit for bit, with dropout too
    let gpt = Gpt::<f32>::new(GptConfig { dropout: 0.3, ..cfg }).unwrap();
    let mut gpu = GpuModel::new(&dev, &gpt).unwrap();
    gpu.set_fp8(true).unwrap();
    let first_loss = gpu.forward_backward(&ids, &targets, b, 1.0, 5).unwrap();
    let first: Vec<Vec<f32>> = gpu.gradients().iter().map(|g| g.download().unwrap()).collect();
    gpu.zero_grad().unwrap();
    assert_eq!(gpu.forward_backward(&ids, &targets, b, 1.0, 5).unwrap().to_bits(), first_loss.to_bits());
    let second: Vec<Vec<f32>> = gpu.gradients().iter().map(|g| g.download().unwrap()).collect();
    assert_eq!(first, second);
    // and off again: the bf16 path
    gpu.set_fp8(false).unwrap();
    assert!(gpu.bf16() && !gpu.uses_fp8());
}

// e4m3 keeps 4 significant bits (bf16 8): measured on the L40S (2026-12-10) logits 4.5e-2
// (bf16 4.2e-3), loss 9e-5 relative, gradients 3.6e-2 – 1.4e-1 (bf16 3e-3 – 9e-3), about
// 12× bf16's errors as the 16× coarser rounding predicts. Bounds with ≈ 2× margin.
const LOGITS: f64 = 0.1;
const LOSS: f64 = 1e-3;
const GRADIENTS: f64 = 0.3;

#[test]
fn matches_the_cpu_model_in_eval_mode_with_dropout() {
    let Some(dev) = device() else { return };
    let cfg = config(40, 8, 2, 2, 32, 0.3);
    let gpt = Gpt::<f32>::new(cfg.clone()).unwrap();
    let mut gpu = GpuModel::new(&dev, &gpt).unwrap();
    let reference = cpu64(&gpt);
    reference.set_training(false);
    gpu.set_training(false);
    assert!(!gpu.is_training());
    let (ids, targets) = batch(16, 40, 5);
    let loss = gpu.loss(&ids, &targets, 2).unwrap();
    let cpu_loss = reference.loss(&ids, &targets, 2).unwrap().value().as_slice()[0];
    assert!((loss - cpu_loss).abs() < 1e-5 * cpu_loss, "{loss} vs {cpu_loss}");
}

#[test]
fn half_gradients_twice_equal_one_whole_bit_for_bit() {
    let Some(dev) = device() else { return };
    let gpt = Gpt::<f32>::new(config(50, 16, 2, 2, 32, 0.0)).unwrap();
    let mut gpu = GpuModel::new(&dev, &gpt).unwrap();
    let (ids, targets) = batch(32, 50, 9);
    gpu.forward_backward(&ids, &targets, 2, 1.0, 0).unwrap();
    let whole: Vec<Vec<f32>> = gpu.gradients().iter().map(|g| g.download().unwrap()).collect();
    gpu.zero_grad().unwrap();
    gpu.forward_backward(&ids, &targets, 2, 0.5, 0).unwrap();
    gpu.forward_backward(&ids, &targets, 2, 0.5, 0).unwrap();
    for (w, g) in whole.iter().zip(gpu.gradients()) {
        let g = g.download().unwrap();
        assert!(w.iter().zip(&g).all(|(a, b)| a.to_bits() == b.to_bits()));
    }
}

#[test]
fn runs_are_deterministic_with_dropout() {
    let Some(dev) = device() else { return };
    let gpt = Gpt::<f32>::new(config(50, 16, 2, 2, 32, 0.2)).unwrap();
    let (ids, targets) = batch(48, 50, 11);
    let run = |seed: u64| {
        let mut gpu = GpuModel::new(&dev, &gpt).unwrap();
        let loss = gpu.forward_backward(&ids, &targets, 3, 1.0, seed).unwrap();
        (loss, gpu.gradients().iter().map(|g| g.download().unwrap()).collect::<Vec<_>>())
    };
    let (l1, g1) = run(1);
    let (l2, g2) = run(1);
    let (l3, _) = run(2);
    assert_eq!(l1.to_bits(), l2.to_bits());
    assert!(g1.iter().flatten().zip(g2.iter().flatten()).all(|(a, b)| a.to_bits() == b.to_bits()));
    assert_ne!(l1, l3);
    let mut eval = GpuModel::new(&dev, &gpt).unwrap();
    eval.set_training(false);
    assert_ne!(eval.loss(&ids, &targets, 3).unwrap(), l1);
}

/// With dropout on (fixed masks), the gradient matches central finite differences of the
/// loss along the gradient direction.
#[test]
fn dropout_gradient_matches_finite_differences() {
    let Some(dev) = device() else { return };
    let gpt = Gpt::<f32>::new(config(30, 8, 2, 2, 32, 0.25)).unwrap();
    let mut gpu = GpuModel::new(&dev, &gpt).unwrap();
    let (ids, targets) = batch(16, 30, 13);
    let seed = 99;
    gpu.forward_backward(&ids, &targets, 2, 1.0, seed).unwrap();
    let grads: Vec<Vec<f32>> = gpu.gradients().iter().map(|g| g.download().unwrap()).collect();
    let params: Vec<Vec<f32>> = gpu.parameters().iter().map(|p| p.download().unwrap()).collect();
    let norm = grads.iter().flatten().map(|&g| g as f64 * g as f64).sum::<f64>().sqrt();
    let eps = 1e-2;
    let mut loss_at = |sign: f64| {
        for (i, (p, g)) in params.iter().zip(&grads).enumerate() {
            let moved: Vec<f32> = p.iter().zip(g).map(|(&p, &g)| (p as f64 + sign * eps * g as f64 / norm) as f32).collect();
            gpu.set_parameter(i, &moved).unwrap();
        }
        gpu.zero_grad().unwrap();
        gpu.forward_backward(&ids, &targets, 2, 1.0, seed).unwrap()
    };
    let numeric = (loss_at(1.0) - loss_at(-1.0)) / (2.0 * eps);
    assert!((numeric - norm).abs() < 0.01 * norm, "directional derivative {numeric} vs |g| = {norm}");
}

fn moe_config(embd: usize, experts: usize, top_k: usize, hidden: usize, aux_weight: f64, dropout: f64) -> GptConfig {
    GptConfig { moe: Some(MoeConfig { experts, top_k, hidden, aux_weight, bias_rate: 0.0, shared: 0 }), ..config(50, 16, 2, 2, embd, dropout) }
}

/// `cfg` with a shared expert of width `shared`.
fn shared_moe(cfg: GptConfig, shared: usize) -> GptConfig {
    GptConfig { moe: cfg.moe.map(|m| MoeConfig { shared, ..m }), ..cfg }
}

/// A mixture of experts (stage A3.2) against the CPU f64 model: logits, the reported loss
/// (without the load-balancing loss) and every gradient of loss + load-balancing loss. An
/// expert that got no token has no CPU gradient and a zero GPU gradient.
#[test]
fn mixture_of_experts_matches_the_cpu_model() {
    let Some(dev) = device() else { return };
    // top-2 of 4 (default width rule), top-1 of 3, top-3 of 5 with a strong balancing loss
    for (cfg, b, t) in [
        (moe_config(32, 4, 2, 48, 0.01, 0.0), 3, 11),
        (moe_config(32, 3, 1, 32, 0.01, 0.0), 2, 16),
        (moe_config(64, 5, 3, 40, 0.5, 0.0), 2, 13),
        // with a shared expert (A3.5 step 3)
        (shared_moe(moe_config(32, 4, 2, 48, 0.01, 0.0), 40), 3, 11),
        (shared_moe(moe_config(32, 3, 1, 32, 0.1, 0.0), 24), 2, 16),
    ] {
        let gpt = Gpt::<f32>::new(cfg.clone()).unwrap();
        let mut gpu = GpuModel::new(&dev, &gpt).unwrap();
        assert_eq!(gpu.parameter_shapes().len(), gpt.parameters().len());
        let reference = cpu64(&gpt);
        let (ids, targets) = batch(b * t, cfg.vocab_size, 3);
        let logits = gpu.logits(&ids, b).unwrap();
        let err = rel_err(&logits, reference.forward(&ids, b).unwrap().value().as_slice());
        assert!(err < 1e-5, "{cfg:?}: logits: {err:e}");
        reference.aux_loss().unwrap(); // the CPU forward pass above recorded one

        let loss = gpu.forward_backward(&ids, &targets, b, 1.0, 0).unwrap();
        let cpu_loss = reference.loss(&ids, &targets, b).unwrap();
        let total = cpu_loss.add(&reference.aux_loss().unwrap().expect("training mode records it")).unwrap();
        total.backward().unwrap();
        let cpu_loss = cpu_loss.value().as_slice()[0];
        assert!((loss - cpu_loss).abs() < 1e-5 * cpu_loss, "loss {loss} vs {cpu_loss}");
        for (i, (g, p)) in gpu.gradients().iter().zip(reference.parameters()).enumerate() {
            let g = g.download().unwrap();
            match p.grad() {
                Some(want) => {
                    let err = rel_err(&g, want.as_slice());
                    assert!(err < 2e-4, "{cfg:?}: gradient of parameter {i}: {err:e}");
                }
                None => assert!(g.iter().all(|&v| v == 0.0), "{cfg:?}: parameter {i} has no CPU gradient"),
            }
        }
        // repeats bit for bit
        let first: Vec<Vec<f32>> = gpu.gradients().iter().map(|g| g.download().unwrap()).collect();
        gpu.zero_grad().unwrap();
        assert_eq!(gpu.forward_backward(&ids, &targets, b, 1.0, 0).unwrap().to_bits(), loss.to_bits());
        let second: Vec<Vec<f32>> = gpu.gradients().iter().map(|g| g.download().unwrap()).collect();
        assert_eq!(first, second);
        // evaluation mode: no balancing loss, the same loss
        gpu.set_training(false);
        reference.set_training(false);
        let eval = gpu.loss(&ids, &targets, b).unwrap();
        let cpu_eval = reference.loss(&ids, &targets, b).unwrap().value().as_slice()[0];
        assert!((eval - cpu_eval).abs() < 1e-5 * cpu_eval, "eval loss {eval} vs {cpu_eval}");
        assert!(reference.aux_loss().unwrap().is_none());
    }
}

/// Skipped targets with a mixture of experts: the cross-entropy is the mean over the kept
/// targets, the balancing loss (over every token) keeps its full weight, as on the CPU.
#[test]
fn mixture_of_experts_with_ignored_targets_matches_the_cpu_model() {
    let Some(dev) = device() else { return };
    let (cfg, b, t) = (moe_config(64, 5, 3, 40, 0.5, 0.0), 2, 13);
    let gpt = Gpt::<f32>::new(cfg.clone()).unwrap();
    let mut gpu = GpuModel::new(&dev, &gpt).unwrap();
    let reference = cpu64(&gpt);
    let (ids, targets) = batch(b * t, cfg.vocab_size, 3);
    let targets: Vec<usize> = targets.into_iter().enumerate().map(|(i, t)| masked(i, t)).collect();
    let loss = gpu.forward_backward(&ids, &targets, b, 1.0, 0).unwrap();
    let cpu_loss = reference.loss(&ids, &targets, b).unwrap();
    let total = cpu_loss.add(&reference.aux_loss().unwrap().expect("training mode records it")).unwrap();
    total.backward().unwrap();
    let cpu_loss = cpu_loss.value().as_slice()[0];
    assert!((loss - cpu_loss).abs() < 1e-5 * cpu_loss, "loss {loss} vs {cpu_loss}");
    for (i, (g, p)) in gpu.gradients().iter().zip(reference.parameters()).enumerate() {
        let g = g.download().unwrap();
        match p.grad() {
            Some(want) => {
                let err = rel_err(&g, want.as_slice());
                assert!(err < 2e-4, "gradient of parameter {i}: {err:e}");
            }
            None => assert!(g.iter().all(|&v| v == 0.0), "parameter {i} has no CPU gradient"),
        }
    }
}

/// Routing biases (the loss-free balancing, A3.5) on the f32 path: logits as the CPU f64
/// model's; the training-mode load adds up per step exactly as the CPU f32 model's (f64
/// rounding moves a few near-tied tokens of the second layer); biases go back to the CPU.
#[test]
fn routing_biases_follow_the_cpu_model() {
    let Some(dev) = device() else { return };
    let cfg = GptConfig { moe: Some(MoeConfig { experts: 4, top_k: 2, hidden: 48, aux_weight: 0.0, bias_rate: 0.01, shared: 0 }), ..config(50, 16, 2, 2, 32, 0.0) };
    let gpt = Gpt::<f32>::new(cfg.clone()).unwrap();
    // routers scaled up: well separated probabilities, so f32 and f64 choose alike (at
    // initialisation p ≈ 1/4 for every expert and rounding moves near-tied tokens)
    for p in gpt.parameters().iter().filter(|p| p.value().shape().dims() == [32, 4]) {
        let scaled = Tensor::new(p.value().shape().clone(), p.value().as_slice().iter().map(|x| x * 30.0).collect()).unwrap();
        p.set_value(scaled).unwrap();
    }
    let biases = vec![vec![0.1f32, -0.05, 0.0, 0.2], vec![-0.1, 0.0, 0.15, 0.05]];
    gpt.set_expert_biases(&biases).unwrap();
    let mut gpu = GpuModel::new(&dev, &gpt).unwrap();
    assert_eq!(gpu.expert_biases(), &biases[..]);
    let reference = cpu64(&gpt);
    reference.set_expert_biases(&biases).unwrap();
    let (ids, targets) = batch(3 * 11, cfg.vocab_size, 3);
    let logits = gpu.logits(&ids, 3).unwrap();
    let err = rel_err(&logits, reference.forward(&ids, 3).unwrap().value().as_slice());
    assert!(err < 1e-5, "logits: {err:e}");
    // the load of two training passes (and none of an evaluation pass)
    gpu.take_expert_loads().unwrap();
    gpt.balance_experts();
    gpt.set_expert_biases(&biases).unwrap();
    gpu.set_training(true);
    gpt.set_training(true);
    for _ in 0..2 {
        gpu.forward_backward(&ids, &targets, 3, 1.0, 0).unwrap();
        gpt.loss(&ids, &targets, 3).unwrap();
    }
    gpu.set_training(false);
    gpu.loss(&ids, &targets, 3).unwrap();
    let loads = gpu.take_expert_loads().unwrap();
    assert_eq!(loads, gpt.balance_experts());
    assert!(loads.iter().all(|l| l.iter().sum::<usize>() == 2 * 33 * 2));
    assert_eq!(gpu.take_expert_loads().unwrap(), vec![vec![0; 4]; 2]);
    // biases go to the CPU model
    let moved = vec![vec![0.5f32, 0.0, 0.0, -0.5], vec![0.0; 4]];
    gpu.set_expert_biases(&moved).unwrap();
    gpu.copy_to(&gpt).unwrap();
    assert_eq!(gpt.expert_biases(), moved);
    assert!(matches!(gpu.set_expert_biases(&moved[..1]), Err(Error::Config(_))));
    assert!(matches!(gpu.set_expert_biases(&[vec![f32::NAN; 4], vec![0.0; 4]]), Err(Error::Config(_))));
    assert_eq!(gpu.expert_biases(), &moved[..], "unchanged after errors");
}

/// A mixture of experts on the bf16 path (stage A3.3: head size 64, bf16 experts, f32
/// router) against the CPU f64 model within bf16 rounding; with dropout, repeated runs bit
/// for bit. FP8 stays off for a mixture of experts.
///
/// Routing is discrete: bf16 rounding (≈ 1e-3) moves a token whose top-k probabilities are
/// that close to another expert, which changes its output entirely (measured: top-2 of 4,
/// logits 4.3e-2 off). Logits and gradients are therefore compared where every token uses
/// every expert (`top_k = experts`: continuous, through the router's weights and the
/// balancing loss); top-k selection itself is the f32 path's kernels, checked there. With
/// `top_k < experts` only the mean loss is compared.
#[test]
fn mixture_of_experts_on_the_bf16_path_matches_the_cpu_model() {
    let Some(dev) = device() else { return };
    if older_than(dev.info(), (8, 0), "mixture of experts on the bf16 path") {
        return;
    }
    // all of 4, all of 3 (a router width that is not a multiple of 8) with α 0.5, top-2 of 5
    // and with a shared expert (A3.5 step 3)
    for (experts, top_k, hidden, aux, shared) in [(4, 4, 96, 0.01, 0), (3, 3, 64, 0.5, 0), (5, 2, 64, 0.01, 0), (4, 4, 64, 0.01, 96), (5, 2, 64, 0.01, 128)] {
        let exact = top_k == experts;
        let cfg = GptConfig { moe: Some(MoeConfig { experts, top_k, hidden, aux_weight: aux, bias_rate: 0.0, shared }), ..config(104, 80, 2, 2, 128, 0.0) };
        let gpt = Gpt::<f32>::new(cfg.clone()).unwrap();
        let mut gpu = GpuModel::new(&dev, &gpt).unwrap();
        gpu.set_bf16(true).unwrap();
        assert!(gpu.uses_bf16_activations());
        if dev.info().compute_capability >= (8, 9) {
            gpu.set_fp8(true).unwrap();
            assert!(!gpu.uses_fp8());
        }
        let reference = cpu64(&gpt);
        let (b, t) = (2, 80);
        let (ids, targets) = batch(b * t, cfg.vocab_size, 3);
        let err = rel_err(&gpu.logits(&ids, b).unwrap(), reference.forward(&ids, b).unwrap().value().as_slice());
        eprintln!("{experts}/{top_k}: logits {err:e}");
        assert!(err < 1e-2 || !exact, "{cfg:?}: logits: {err:e}");
        reference.aux_loss().unwrap();
        let loss = gpu.forward_backward(&ids, &targets, b, 1.0, 0).unwrap();
        let cpu_loss = reference.loss(&ids, &targets, b).unwrap();
        let total = cpu_loss.add(&reference.aux_loss().unwrap().expect("training mode records it")).unwrap();
        total.backward().unwrap();
        let cpu_loss = cpu_loss.value().as_slice()[0];
        eprintln!("{experts}/{top_k}: loss {loss} vs {cpu_loss}");
        assert!((loss - cpu_loss).abs() < 1e-3 * cpu_loss, "loss {loss} vs {cpu_loss}");
        for (i, (g, p)) in gpu.gradients().iter().zip(reference.parameters()).enumerate().filter(|_| exact) {
            let g = g.download().unwrap();
            let err = rel_err(&g, p.grad().expect("every expert has tokens").as_slice());
            eprintln!("{experts}/{top_k}: gradient {i} {:?}: {err:e}", p.value().shape().dims());
            assert!(err < 3e-2, "{cfg:?}: gradient of parameter {i}: {err:e}");
        }
        // with dropout: repeats bit for bit
        let gpt = Gpt::<f32>::new(GptConfig { dropout: 0.3, ..cfg }).unwrap();
        let mut gpu = GpuModel::new(&dev, &gpt).unwrap();
        gpu.set_bf16(true).unwrap();
        let first_loss = gpu.forward_backward(&ids, &targets, b, 1.0, 5).unwrap();
        let first: Vec<Vec<f32>> = gpu.gradients().iter().map(|g| g.download().unwrap()).collect();
        gpu.zero_grad().unwrap();
        assert_eq!(gpu.forward_backward(&ids, &targets, b, 1.0, 5).unwrap().to_bits(), first_loss.to_bits());
        let second: Vec<Vec<f32>> = gpu.gradients().iter().map(|g| g.download().unwrap()).collect();
        assert_eq!(first, second);
    }
}

/// With dropout (and no balancing loss, which the reported loss leaves out), a mixture of
/// experts' gradient matches central finite differences along the gradient direction.
#[test]
fn mixture_of_experts_dropout_gradient_matches_finite_differences() {
    let Some(dev) = device() else { return };
    for shared in [0, 24] {
    let gpt = Gpt::<f32>::new(shared_moe(moe_config(32, 4, 2, 32, 0.0, 0.25), shared)).unwrap();
    let mut gpu = GpuModel::new(&dev, &gpt).unwrap();
    let (ids, targets) = batch(32, 50, 13);
    let seed = 99;
    gpu.forward_backward(&ids, &targets, 2, 1.0, seed).unwrap();
    let grads: Vec<Vec<f32>> = gpu.gradients().iter().map(|g| g.download().unwrap()).collect();
    let params: Vec<Vec<f32>> = gpu.parameters().iter().map(|p| p.download().unwrap()).collect();
    let norm = grads.iter().flatten().map(|&g| g as f64 * g as f64).sum::<f64>().sqrt();
    let eps = 1e-3; // small enough to keep the routing
    let mut loss_at = |sign: f64| {
        for (i, (p, g)) in params.iter().zip(&grads).enumerate() {
            let moved: Vec<f32> = p.iter().zip(g).map(|(&p, &g)| (p as f64 + sign * eps * g as f64 / norm) as f32).collect();
            gpu.set_parameter(i, &moved).unwrap();
        }
        gpu.zero_grad().unwrap();
        gpu.forward_backward(&ids, &targets, 2, 1.0, seed).unwrap()
    };
    let numeric = (loss_at(1.0) - loss_at(-1.0)) / (2.0 * eps);
    assert!((numeric - norm).abs() < 0.02 * norm, "shared {shared}: directional derivative {numeric} vs |g| = {norm}");
    }
}

#[test]
fn copies_parameters_back_to_the_cpu() {
    let Some(dev) = device() else { return };
    let cfg = config(20, 8, 1, 2, 32, 0.0);
    let gpt = Gpt::<f32>::new(cfg.clone()).unwrap();
    let mut gpu = GpuModel::new(&dev, &gpt).unwrap();
    let n = gpt.parameters()[3].value().len();
    gpu.set_parameter(3, &vec![0.5; n]).unwrap();
    let other = Gpt::<f32>::new(GptConfig { seed: 8, ..cfg.clone() }).unwrap();
    gpu.copy_to(&other).unwrap();
    for (i, (a, b)) in other.parameters().iter().zip(gpt.parameters()).enumerate() {
        if i == 3 {
            assert!(a.value().as_slice().iter().all(|&v| v == 0.5));
        } else {
            assert_eq!(a.value().as_slice(), b.value().as_slice());
        }
    }
    let wrong = Gpt::<f32>::new(GptConfig { n_layer: 2, ..cfg }).unwrap();
    assert!(matches!(gpu.copy_to(&wrong), Err(Error::Config(_))));
    assert!(matches!(gpu.set_parameter(99, &[1.0]), Err(Error::Config(_))));
    assert!(matches!(gpu.set_parameter(3, &[1.0]), Err(Error::Config(_))));
}

#[test]
fn rejects_unsupported_models_and_bad_batches() {
    let Some(dev) = device() else { return };
    let gpt2 = Gpt::<f32>::new(GptConfig { arch: Architecture::Gpt2, ..config(20, 8, 1, 2, 32, 0.0) }).unwrap();
    assert!(matches!(GpuModel::new(&dev, &gpt2), Err(Error::Config(_))));
    let gpt = Gpt::<f32>::new(config(20, 8, 1, 2, 32, 0.0)).unwrap();
    let mut gpu = GpuModel::new(&dev, &gpt).unwrap();
    let ids = vec![1; 16];
    assert!(matches!(gpu.forward_backward(&ids, &ids, 3, 1.0, 0), Err(Error::Config(_)))); // 16 / 3
    assert!(matches!(gpu.forward_backward(&ids, &ids, 1, 1.0, 0), Err(Error::Config(_)))); // t = 16 > 8
    assert!(matches!(gpu.forward_backward(&ids, &ids[..15], 2, 1.0, 0), Err(Error::Config(_))));
    assert!(matches!(gpu.forward_backward(&[25; 16], &ids, 2, 1.0, 0), Err(Error::Config(_)))); // id ≥ vocab
    assert!(matches!(gpu.forward_backward(&[], &[], 1, 1.0, 0), Err(Error::Config(_))));
    gpu.forward_backward(&ids, &ids, 2, 1.0, 0).unwrap();
    assert!(format!("{gpu:?}").contains("parameters: 12"));
}
