use rust_gpt::inference::{generate, generate_naive, Decoder};
use rust_gpt::model::{Architecture, Gpt, GptConfig, NormPosition};
use rust_gpt::sampling::Sampler;
use rust_gpt::Error;
use rust_math::{MathError, Rng};

/// GPT-2 pre-norm and post-norm, and Llama.
const VARIANTS: [(NormPosition, Architecture); 3] =
    [(NormPosition::Pre, Architecture::Gpt2), (NormPosition::Post, Architecture::Gpt2), (NormPosition::Pre, Architecture::Llama)];

fn config(norm: NormPosition) -> GptConfig {
    config_for(norm, Architecture::Gpt2)
}

fn config_for(norm: NormPosition, arch: Architecture) -> GptConfig {
    GptConfig { vocab_size: 9, block_size: 8, n_layer: 2, n_head: 2, n_embd: 8, dropout: 0.0, norm, arch, seed: 4, moe: None }
}

#[test]
fn decoder_logits_equal_full_forward() {
    for (norm, arch) in VARIANTS {
        let gpt = Gpt::<f64>::new(config_for(norm, arch)).unwrap();
        let ids = [3, 1, 4, 1, 5, 0, 2, 6];
        let full = gpt.forward(&ids, 1).unwrap().value().clone();
        let mut dec = Decoder::new(&gpt);
        assert!(dec.is_empty());
        for (pos, &id) in ids.iter().enumerate() {
            let logits = dec.feed(id).unwrap().to_vec();
            let want = &full.as_slice()[pos * 9..(pos + 1) * 9];
            for (a, b) in logits.iter().zip(want) {
                assert!((a - b).abs() < 1e-12, "{norm:?} {arch:?} pos {pos}: {a} vs {b}");
            }
        }
        assert!(dec.is_full());
        assert_eq!(dec.len(), 8);
    }
}

#[test]
fn f32_decoder_matches_to_rounding() {
    for arch in [Architecture::Gpt2, Architecture::Llama] {
        let gpt = Gpt::<f32>::new(GptConfig { n_embd: 32, ..config_for(NormPosition::Pre, arch) }).unwrap();
        let ids = [1, 2, 3, 4, 5];
        let full = gpt.forward(&ids, 1).unwrap().value().clone();
        let mut dec = Decoder::new(&gpt);
        let last = dec.feed_all(&ids).unwrap();
        for (a, b) in last.iter().zip(&full.as_slice()[4 * 9..]) {
            assert!((a - b).abs() < 1e-4, "{arch:?}: {a} vs {b}");
        }
    }
}

#[test]
fn decoder_bookkeeping_and_errors() {
    let gpt = Gpt::<f32>::new(config(NormPosition::Pre)).unwrap();
    let mut dec = Decoder::new(&gpt);
    assert!(matches!(dec.feed(9), Err(Error::Math(MathError::OutOfBounds { .. }))));
    assert!(dec.is_empty(), "a rejected token is not counted");
    assert!(matches!(dec.feed_all(&[]), Err(Error::Config(_))));
    dec.feed_all(&[1; 8]).unwrap();
    assert!(matches!(dec.feed(1), Err(Error::Config(_))), "full");
    let before = dec.logits().to_vec();
    dec.reset();
    assert_eq!(dec.len(), 0);
    // after reset, the same context gives the same logits
    assert_eq!(dec.feed_all(&[1; 8]).unwrap(), &before[..]);
}

#[test]
fn decoder_sees_updated_weights() {
    use rust_grad::nn::Module;
    let gpt = Gpt::<f64>::new(config(NormPosition::Pre)).unwrap();
    let a = Decoder::new(&gpt).feed(3).unwrap().to_vec();
    let p = &gpt.parameters()[0];
    let doubled = p.value().scale(2.0);
    p.set_value(doubled).unwrap();
    let b = Decoder::new(&gpt).feed(3).unwrap().to_vec();
    assert_ne!(a, b);
}

#[test]
fn generation_through_decoder_matches_naive() {
    for (norm, arch) in VARIANTS {
        let gpt = Gpt::<f64>::new(config_for(norm, arch)).unwrap();
        for sampler in [Sampler::greedy(), Sampler::top_p(0.9, 0.8)] {
            let fast = generate(&gpt, &[2, 7, 1], 5, &sampler, &mut Rng::new(1)).unwrap();
            let slow = generate_naive(&gpt, &[2, 7, 1], 5, &sampler, &mut Rng::new(1)).unwrap();
            assert_eq!(fast, slow, "{norm:?} {arch:?} {sampler:?}");
        }
    }
}

/// GPT-2 pre/post-norm, Llama, and a Llama with 4 experts (2 per token) and a shared expert.
fn bf16_configs() -> Vec<GptConfig> {
    let mut configs: Vec<GptConfig> = VARIANTS.iter().map(|&(norm, arch)| config_for(norm, arch)).collect();
    let moe = rust_gpt::model::MoeConfig { experts: 4, top_k: 2, hidden: 12, aux_weight: 0.0, bias_rate: 0.0, shared: 8 };
    configs.push(GptConfig { moe: Some(moe), ..config_for(NormPosition::Pre, Architecture::Llama) });
    configs
}

/// With `bf16` weights the decoder computes the model whose linear weights are rounded to
/// `bf16`: in `f64` its logits equal that model's full forward pass.
#[test]
fn bf16_decoder_equals_the_rounded_model() {
    let ids = [3, 1, 4, 1, 5, 0, 2, 6];
    for c in bf16_configs() {
        let gpt = Gpt::<f64>::new(c.clone()).unwrap();
        let mut dec = Decoder::with_bf16_weights(&gpt);
        assert!(dec.uses_bf16_weights() && !Decoder::new(&gpt).uses_bf16_weights());
        let logits: Vec<Vec<f64>> = ids.iter().map(|&id| dec.feed(id).unwrap().to_vec()).collect();
        let exact = gpt.forward(&ids, 1).unwrap().value().clone();
        rust_gpt::inference::round_linear_weights_to_bf16(&gpt).unwrap();
        let rounded = gpt.forward(&ids, 1).unwrap().value().clone();
        let mut moved = 0.0f64;
        for (pos, row) in logits.iter().enumerate() {
            for (j, &a) in row.iter().enumerate() {
                let b = rounded.as_slice()[pos * 9 + j];
                assert!((a - b).abs() < 1e-12, "{:?} {:?} moe {} pos {pos}: {a} vs {b}", c.norm, c.arch, c.moe.is_some());
                moved = moved.max((a - exact.as_slice()[pos * 9 + j]).abs());
            }
        }
        assert!(moved > 1e-6, "the rounding changes the logits");
    }
}

/// In `f32` the `bf16` decoder has exactly the bits of the plain decoder on the rounded model.
#[test]
fn f32_bf16_decoder_has_the_bits_of_the_rounded_model() {
    for c in bf16_configs() {
        let gpt = Gpt::<f32>::new(GptConfig { n_embd: 32, ..c }).unwrap();
        let ids = [1, 2, 3, 4, 5, 6];
        let mut dec = Decoder::with_bf16_weights(&gpt);
        let got: Vec<Vec<u32>> = ids.iter().map(|&id| dec.feed(id).unwrap().iter().map(|v| v.to_bits()).collect()).collect();
        rust_gpt::inference::round_linear_weights_to_bf16(&gpt).unwrap();
        let mut plain = Decoder::new(&gpt);
        let want: Vec<Vec<u32>> = ids.iter().map(|&id| plain.feed(id).unwrap().iter().map(|v| v.to_bits()).collect()).collect();
        assert_eq!(got, want);
    }
}

/// Long contexts split attention across threads (one head per task): the logits keep their
/// bits for any thread count, with `f32` and `bf16` weights.
#[test]
fn threaded_attention_keeps_the_bits() {
    use rust_math::parallel::{set_num_threads, DEFAULT_THREADS};
    let c = GptConfig { block_size: 160, n_embd: 64, n_head: 4, ..config_for(NormPosition::Pre, Architecture::Llama) };
    let gpt = Gpt::<f32>::new(c).unwrap();
    let ids: Vec<usize> = (0..160).map(|i| (i * 7 + 3) % 9).collect();
    let run = |threads: usize, bf16: bool| {
        set_num_threads(threads);
        // bf16 weights and a bf16 cache, or neither
        let mut dec = if bf16 { Decoder::with_bf16_weights(&gpt).with_bf16_cache() } else { Decoder::new(&gpt) };
        let bits: Vec<u32> = ids.iter().flat_map(|&id| dec.feed(id).unwrap().iter().map(|v| v.to_bits()).collect::<Vec<_>>()).collect();
        set_num_threads(DEFAULT_THREADS);
        bits
    };
    for bf16 in [false, true] {
        let serial = run(1, bf16);
        for threads in [2, 4] {
            assert!(run(threads, bf16) == serial, "{threads} threads, bf16 {bf16}");
        }
    }
}

/// A `bf16` key/value cache rounds every cached key and value once: logits stay close to the
/// `T` cache (but not equal), and the cache's bookkeeping is unchanged.
#[test]
fn bf16_cache_stays_close() {
    for c in bf16_configs() {
        let gpt = Gpt::<f64>::new(GptConfig { n_embd: 32, ..c }).unwrap();
        let ids = [3, 1, 4, 1, 5, 0, 2, 6];
        let mut plain = Decoder::new(&gpt);
        let mut half = Decoder::new(&gpt);
        half.feed(1).unwrap();
        let mut half = half.with_bf16_cache();
        assert!(half.uses_bf16_cache() && !plain.uses_bf16_cache() && half.is_empty(), "switching forgets all positions");
        let mut worst = 0.0f64;
        for &id in &ids {
            let (a, b) = (plain.feed(id).unwrap().to_vec(), half.feed(id).unwrap());
            worst = a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(worst, f64::max);
        }
        assert!(worst > 0.0 && worst < 0.05, "{:?} moe {}: {worst}", c.arch, c.moe.is_some());
        assert!(half.is_full());
        half.reset();
        assert!(half.is_empty() && half.uses_bf16_cache());
    }
}
