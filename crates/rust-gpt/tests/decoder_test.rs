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
