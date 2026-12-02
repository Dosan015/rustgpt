//! A slice-based, allocation-free decoder for generation.

use rust_grad::nn::functional::gelu_scalar;
use rust_grad::nn::{LayerNorm, Linear};
use rust_math::{blas, Float, MathError, Shape};

use crate::model::{Gpt, NormPosition};
use crate::{Error, Result};

/// Runs a [`Gpt`] one token at a time without building autograd graphs or allocating:
/// the key/value cache (`[layers][heads × block_size × head_dim]`) and every
/// intermediate vector are allocated once in [`Decoder::new`].
///
/// The arithmetic mirrors the model's own ops (statistics in `f64` for LayerNorm and
/// softmax, bias added after the product), so logits match
/// [`Gpt::forward`]: exactly in `f64`, to rounding in `f32`.
///
/// Weights are read from the model at every step, so the decoder always sees the
/// current parameters; dropout is never applied.
#[derive(Debug)]
pub struct Decoder<'a, T: Float> {
    gpt: &'a Gpt<T>,
    keys: Vec<Vec<T>>,
    values: Vec<Vec<T>>,
    len: usize,
    x: Vec<T>,
    normed: Vec<T>,
    q: Vec<T>,
    k: Vec<T>,
    v: Vec<T>,
    att: Vec<T>,
    y: Vec<T>,
    hidden: Vec<T>,
    scores: Vec<T>,
    logits: Vec<T>,
}

impl<'a, T: Float> Decoder<'a, T> {
    /// Allocates all buffers for `gpt`.
    pub fn new(gpt: &'a Gpt<T>) -> Self {
        let c = gpt.config();
        let d = c.n_embd;
        let cache = vec![T::ZERO; c.block_size * d];
        Self {
            gpt,
            keys: vec![cache.clone(); c.n_layer],
            values: vec![cache; c.n_layer],
            len: 0,
            x: vec![T::ZERO; d],
            normed: vec![T::ZERO; d],
            q: vec![T::ZERO; d],
            k: vec![T::ZERO; d],
            v: vec![T::ZERO; d],
            att: vec![T::ZERO; d],
            y: vec![T::ZERO; d],
            hidden: vec![T::ZERO; 4 * d],
            scores: vec![T::ZERO; c.block_size],
            logits: vec![T::ZERO; c.vocab_size],
        }
    }

    /// Number of positions processed so far.
    pub fn len(&self) -> usize {
        self.len
    }

    /// Returns `true` before the first token.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Returns `true` when `block_size` positions are cached and no further token fits.
    pub fn is_full(&self) -> bool {
        self.len == self.gpt.config().block_size
    }

    /// Logits after the last fed token (all zeros before the first).
    pub fn logits(&self) -> &[T] {
        &self.logits
    }

    /// Forgets all positions (the buffers are kept).
    pub fn reset(&mut self) {
        self.len = 0;
    }

    /// Feeds several tokens and returns the logits after the last one.
    ///
    /// # Errors
    /// As [`Decoder::feed`]; [`Error::Config`] if `tokens` is empty.
    pub fn feed_all(&mut self, tokens: &[usize]) -> Result<&[T]> {
        let Some((&last, rest)) = tokens.split_last() else {
            return Err(Error::Config("no tokens to feed".into()));
        };
        for &t in rest {
            self.feed(t)?;
        }
        self.feed(last)
    }

    /// Processes the next token and returns the logits `[vocab]` for the following one.
    ///
    /// # Errors
    /// * [`Error::Math`] (`OutOfBounds`) if `token >= vocab_size`.
    /// * [`Error::Config`] if the decoder is full ([`Decoder::is_full`]); call
    ///   [`Decoder::reset`] and re-feed a shorter context.
    pub fn feed(&mut self, token: usize) -> Result<&[T]> {
        let gpt = self.gpt;
        let c = gpt.config();
        let (d, pos) = (c.n_embd, self.len);
        if token >= c.vocab_size {
            return Err(MathError::OutOfBounds { index: vec![token], shape: Shape::Matrix(c.vocab_size, d) }.into());
        }
        if self.is_full() {
            return Err(Error::Config(format!("decoder holds block_size = {} positions already", c.block_size)));
        }
        let parts = gpt.parts();
        {
            let (wte, wpe) = (parts.token_embedding.weight().value(), parts.position_embedding.weight().value());
            let (te, pe) = (&wte.as_slice()[token * d..(token + 1) * d], &wpe.as_slice()[pos * d..(pos + 1) * d]);
            for ((x, &a), &b) in self.x.iter_mut().zip(te).zip(pe) {
                *x = a + b;
            }
        }
        for (layer, block) in parts.blocks.iter().enumerate() {
            let (ln1, attn, ln2, mlp, norm) = block.parts();
            let ([wq, wk, wv, wo], n_head) = attn.parts();
            let (fc, proj) = mlp.parts();
            let mut attention = |input: &[T], out: &mut [T]| -> Result<()> {
                linear(input, wq, &mut self.q)?;
                linear(input, wk, &mut self.k)?;
                linear(input, wv, &mut self.v)?;
                attend(
                    &self.q,
                    &self.k,
                    &self.v,
                    &mut self.keys[layer],
                    &mut self.values[layer],
                    &mut self.scores,
                    &mut self.att,
                    n_head,
                    c.block_size,
                    pos,
                );
                linear(&self.att, wo, out)
            };
            match norm {
                NormPosition::Pre => {
                    layer_norm(&self.x, ln1, &mut self.normed);
                    attention(&self.normed, &mut self.y)?;
                    add_into(&mut self.x, &self.y);
                    layer_norm(&self.x, ln2, &mut self.normed);
                    feed_forward(&self.normed, fc, proj, &mut self.hidden, &mut self.y)?;
                    add_into(&mut self.x, &self.y);
                }
                NormPosition::Post => {
                    attention(&self.x, &mut self.y)?;
                    add_into(&mut self.x, &self.y);
                    layer_norm(&self.x, ln1, &mut self.normed);
                    feed_forward(&self.normed, fc, proj, &mut self.hidden, &mut self.y)?;
                    add_into(&mut self.normed, &self.y);
                    layer_norm(&self.normed, ln2, &mut self.x);
                }
            }
        }
        let final_input = match parts.ln_f {
            Some(ln) => {
                layer_norm(&self.x, ln, &mut self.normed);
                &self.normed
            }
            None => &self.x,
        };
        linear(final_input, parts.lm_head, &mut self.logits)?;
        self.len += 1;
        Ok(&self.logits)
    }
}

/// `out = x · W + b` for one row.
fn linear<T: Float>(x: &[T], layer: &Linear<T>, out: &mut [T]) -> Result<()> {
    let w = layer.weight().value();
    let (k, n) = (x.len(), out.len());
    out.fill(T::ZERO);
    blas::gemm_acc(x, w.as_slice(), out, 1, k, n)?;
    if let Some(b) = layer.bias() {
        for (o, &bv) in out.iter_mut().zip(b.value().iter()) {
            *o = *o + bv;
        }
    }
    Ok(())
}

fn add_into<T: Float>(x: &mut [T], y: &[T]) {
    for (a, &b) in x.iter_mut().zip(y) {
        *a = *a + b;
    }
}

/// LayerNorm of one row, with the same `f64` statistics as `Var::layer_norm`.
fn layer_norm<T: Float>(x: &[T], ln: &LayerNorm<T>, out: &mut [T]) {
    let (gamma, beta) = (ln.gamma().value(), ln.beta().value());
    let n = x.len() as f64;
    let mean = x.iter().map(|v| v.to_f64()).sum::<f64>() / n;
    let var = x.iter().map(|v| (v.to_f64() - mean).powi(2)).sum::<f64>() / n;
    let rstd = 1.0 / (var + ln.eps().to_f64()).sqrt();
    for (((o, &v), &g), &b) in out.iter_mut().zip(x).zip(gamma.iter()).zip(beta.iter()) {
        *o = T::from_f64((v.to_f64() - mean) * rstd * g.to_f64() + b.to_f64());
    }
}

fn feed_forward<T: Float>(x: &[T], fc: &Linear<T>, proj: &Linear<T>, hidden: &mut [T], out: &mut [T]) -> Result<()> {
    linear(x, fc, hidden)?;
    hidden.iter_mut().for_each(|h| *h = gelu_scalar(*h));
    linear(hidden, proj, out)
}

/// Stores this position's keys/values and computes multi-head attention over positions
/// `0..=pos` into `att` (heads concatenated).
#[allow(clippy::too_many_arguments)]
fn attend<T: Float>(
    q: &[T],
    k: &[T],
    v: &[T],
    keys: &mut [T],
    values: &mut [T],
    scores: &mut [T],
    att: &mut [T],
    n_head: usize,
    block: usize,
    pos: usize,
) {
    let hd = q.len() / n_head;
    let scale = T::from_f64(1.0 / (hd as f64).sqrt());
    for h in 0..n_head {
        let (head_keys, head_values) = (&mut keys[h * block * hd..(h + 1) * block * hd], &mut values[h * block * hd..(h + 1) * block * hd]);
        head_keys[pos * hd..(pos + 1) * hd].copy_from_slice(&k[h * hd..(h + 1) * hd]);
        head_values[pos * hd..(pos + 1) * hd].copy_from_slice(&v[h * hd..(h + 1) * hd]);
        let qh = &q[h * hd..(h + 1) * hd];
        let s = &mut scores[..=pos];
        for (j, sj) in s.iter_mut().enumerate() {
            let kj = &head_keys[j * hd..(j + 1) * hd];
            *sj = qh.iter().zip(kj).fold(T::ZERO, |acc, (&a, &b)| acc + a * b) * scale;
        }
        // softmax as in the fused op: exp(x − max), f64 sum, multiply by 1/sum
        let max = s.iter().fold(T::NEG_INFINITY, |m, &x| if x > m { x } else { m });
        let mut total = 0.0f64;
        for sj in s.iter_mut() {
            *sj = (*sj - max).exp();
            total += sj.to_f64();
        }
        let inv = T::from_f64(1.0 / total);
        s.iter_mut().for_each(|sj| *sj = *sj * inv);
        let out = &mut att[h * hd..(h + 1) * hd];
        out.fill(T::ZERO);
        for (j, &p) in s.iter().enumerate() {
            for (o, &vv) in out.iter_mut().zip(&head_values[j * hd..(j + 1) * hd]) {
                *o = *o + p * vv;
            }
        }
    }
}
