use rust_gpt::inference::{generate, generate_naive};
use rust_gpt::model::{Architecture, Gpt, GptConfig, KvCache, NormPosition};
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
    GptConfig { vocab_size: 9, block_size: 8, n_layer: 2, n_head: 2, n_embd: 8, dropout: 0.0, norm, arch, seed: 3, moe: None }
}

fn close(a: &[f64], b: &[f64]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| (x - y).abs() < 1e-10)
}

#[test]
fn incremental_logits_match_full_forward() {
    for (norm, arch) in VARIANTS {
        let gpt = Gpt::<f64>::new(config_for(norm, arch)).unwrap();
        let ids = [1, 4, 2, 8, 0, 3, 3, 5];
        let full = gpt.forward(&ids, 1).unwrap().value().clone();
        let v = 9;
        // one token at a time, and in chunks of 3 + 4 + 1
        for chunks in [vec![1; 8], vec![3, 4, 1]] {
            let mut cache = KvCache::new(gpt.config());
            let mut start = 0;
            for len in chunks {
                let out = gpt.forward_cached(&ids[start..start + len], 1, &mut cache).unwrap();
                assert!(!out.requires_grad(), "no graph during inference");
                assert!(close(out.value().as_slice(), &full.as_slice()[start * v..(start + len) * v]), "{norm:?} {arch:?}");
                start += len;
                assert_eq!(cache.len(), start);
            }
        }
    }
}

#[test]
fn batched_cache() {
    for arch in [Architecture::Gpt2, Architecture::Llama] {
        batched_cache_for(arch);
    }
}

fn batched_cache_for(arch: Architecture) {
    let gpt = Gpt::<f64>::new(config_for(NormPosition::Pre, arch)).unwrap();
    let (a, b) = ([1, 2, 3, 4], [5, 6, 7, 8]);
    let full = gpt.forward(&[a, b].concat(), 2).unwrap().value().clone();
    let mut cache = KvCache::new(gpt.config());
    let first = gpt.forward_cached(&[1, 2, 3, 5, 6, 7], 2, &mut cache).unwrap().value().clone();
    let last = gpt.forward_cached(&[4, 8], 2, &mut cache).unwrap().value().clone();
    let v = 9;
    // sequence a positions 0..3 and 3; sequence b likewise
    assert!(close(&first.as_slice()[..3 * v], &full.as_slice()[..3 * v]));
    assert!(close(&first.as_slice()[3 * v..], &full.as_slice()[4 * v..7 * v]));
    assert!(close(&last.as_slice()[..v], &full.as_slice()[3 * v..4 * v]));
    assert!(close(&last.as_slice()[v..], &full.as_slice()[7 * v..]));
}

#[test]
fn cache_bookkeeping_and_errors() {
    let gpt = Gpt::<f32>::new(config(NormPosition::Pre)).unwrap();
    let mut cache = KvCache::new(gpt.config());
    assert!(cache.is_empty());
    assert_eq!(cache.capacity(), 8);
    gpt.forward_cached(&[1; 6], 1, &mut cache).unwrap();
    assert_eq!(cache.len(), 6);
    // overflow is rejected and leaves the cache as it was
    assert!(matches!(gpt.forward_cached(&[1; 3], 1, &mut cache), Err(Error::Config(_))));
    assert_eq!(cache.len(), 6);
    // a different batch size is an error and clears the cache
    assert!(matches!(gpt.forward_cached(&[1, 1], 2, &mut cache), Err(Error::Math(_))));
    assert!(cache.is_empty());
    // bad id: cleared too
    gpt.forward_cached(&[1], 1, &mut cache).unwrap();
    assert!(matches!(gpt.forward_cached(&[9], 1, &mut cache), Err(Error::Math(MathError::OutOfBounds { .. }))));
    assert!(cache.is_empty());
    // cache of another model
    let other = Gpt::<f32>::new(GptConfig { n_layer: 1, ..config(NormPosition::Pre) }).unwrap();
    let mut foreign = KvCache::new(other.config());
    assert!(matches!(gpt.forward_cached(&[1], 1, &mut foreign), Err(Error::Config(_))));
    gpt.forward_cached(&[1, 2], 1, &mut cache).unwrap();
    cache.clear();
    assert!(cache.is_empty());
}

#[test]
fn cached_generation_equals_naive_within_the_window() {
    for (norm, arch) in VARIANTS {
        let gpt = Gpt::<f64>::new(GptConfig { dropout: 0.3, ..config_for(norm, arch) }).unwrap();
        for sampler in [Sampler::greedy(), Sampler::temperature(1.0), Sampler::top_k(3, 0.7)] {
            let cached = generate(&gpt, &[2, 7], 6, &sampler, &mut Rng::new(11)).unwrap();
            let naive = generate_naive(&gpt, &[2, 7], 6, &sampler, &mut Rng::new(11)).unwrap();
            assert_eq!(cached, naive, "{norm:?} {arch:?} {sampler:?}");
            assert_eq!(cached.len(), 8, "exactly fills block_size");
        }
        assert!(gpt.is_training(), "mode restored");
    }
}

#[test]
fn generation_beyond_the_window() {
    let gpt = Gpt::<f32>::new(config(NormPosition::Pre)).unwrap();
    // prompt longer than the window, then 20 more tokens: the cache is rebuilt twice or more
    let prompt: Vec<usize> = (0..12).map(|i| i % 9).collect();
    let out = generate(&gpt, &prompt, 20, &Sampler::greedy(), &mut Rng::new(0)).unwrap();
    assert_eq!(out.len(), 32);
    assert_eq!(&out[..12], &prompt[..]);
    assert!(out.iter().all(|&t| t < 9));
    let naive = generate_naive(&gpt, &prompt, 20, &Sampler::greedy(), &mut Rng::new(0)).unwrap();
    assert_eq!(naive.len(), 32);
    // the first new token sees the same (full-window) context in both
    assert_eq!(out[12], naive[12]);
}
