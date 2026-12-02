//! Autoregressive generation (stage 17).

use rust_math::{Float, Rng};

use crate::model::{Gpt, KvCache};
use crate::sampling::Sampler;
use crate::{Error, Result};

/// Extends `prompt` by `max_new_tokens` tokens and returns prompt + continuation.
/// See [`generate_with`].
///
/// # Errors
/// As [`generate_with`].
pub fn generate<T: Float>(
    gpt: &Gpt<T>,
    prompt: &[usize],
    max_new_tokens: usize,
    sampler: &Sampler,
    rng: &mut Rng,
) -> Result<Vec<usize>> {
    generate_with(gpt, prompt, max_new_tokens, sampler, rng, |_| {})
}

/// Like [`generate`], calling `on_token` with each new token as soon as it is chosen
/// (for streaming output).
///
/// Uses a [`KvCache`]: the prompt is processed once, then each step feeds only the new
/// token. Results are identical to [`generate_naive`] as long as prompt and output fit
/// in `block_size`. When the cache is full it is rebuilt from the last `block_size / 2`
/// tokens, so beyond the context window the model sees between half and a full window
/// of context, instead of always a full window as in `generate_naive`.
///
/// The model runs in evaluation mode without recording a graph; its previous mode is
/// restored.
///
/// # Errors
/// * [`Error::Config`] if `prompt` is empty or the sampler is invalid.
/// * [`Error::Math`] if `prompt` contains an id `>= vocab_size`.
pub fn generate_with<T: Float>(
    gpt: &Gpt<T>,
    prompt: &[usize],
    max_new_tokens: usize,
    sampler: &Sampler,
    rng: &mut Rng,
    mut on_token: impl FnMut(usize),
) -> Result<Vec<usize>> {
    check(prompt, sampler)?;
    with_eval(gpt, || {
        let (block, vocab) = (gpt.config().block_size, gpt.config().vocab_size);
        let mut cache = KvCache::new(gpt.config());
        let mut ids = prompt.to_vec();
        let window = &ids[ids.len().saturating_sub(block)..];
        let mut logits = gpt.forward_cached(window, 1, &mut cache)?.value().clone();
        for step in 0..max_new_tokens {
            let rows = logits.len() / vocab;
            let next = sampler.sample(&logits.as_slice()[(rows - 1) * vocab..], rng)?;
            on_token(next);
            ids.push(next);
            if step + 1 == max_new_tokens {
                break;
            }
            let input: &[usize] = if cache.len() == block {
                cache.clear();
                &ids[ids.len() - (block / 2).max(1)..]
            } else {
                &ids[ids.len() - 1..]
            };
            logits = gpt.forward_cached(input, 1, &mut cache)?.value().clone();
        }
        Ok(ids)
    })
}

/// Reference implementation without a KV cache: every step recomputes the last
/// `block_size` tokens. Slower; kept for testing and comparison.
///
/// # Errors
/// As [`generate_with`].
pub fn generate_naive<T: Float>(
    gpt: &Gpt<T>,
    prompt: &[usize],
    max_new_tokens: usize,
    sampler: &Sampler,
    rng: &mut Rng,
) -> Result<Vec<usize>> {
    check(prompt, sampler)?;
    with_eval(gpt, || {
        let (block, vocab) = (gpt.config().block_size, gpt.config().vocab_size);
        let mut ids = prompt.to_vec();
        for _ in 0..max_new_tokens {
            let window = &ids[ids.len().saturating_sub(block)..];
            let logits = rust_grad::no_grad(|| gpt.forward(window, 1))?;
            let logits = logits.value();
            let next = sampler.sample(&logits.as_slice()[(window.len() - 1) * vocab..], rng)?;
            ids.push(next);
        }
        Ok(ids)
    })
}

fn check(prompt: &[usize], sampler: &Sampler) -> Result<()> {
    if prompt.is_empty() {
        return Err(Error::Config("prompt must contain at least one token".into()));
    }
    sampler.validate()
}

/// Runs `f` in evaluation mode and restores the previous mode afterwards.
fn with_eval<T: Float, R>(gpt: &Gpt<T>, f: impl FnOnce() -> Result<R>) -> Result<R> {
    let was_training = gpt.is_training();
    gpt.set_training(false);
    let result = f();
    gpt.set_training(was_training);
    result
}
