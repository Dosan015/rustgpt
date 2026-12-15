//! A slice-based, allocation-free decoder for generation.

use rust_math::vmath::exp_slice;
use rust_grad::nn::functional::{gelu_slice, rms_norm_slice, rope_slice, silu_slice};
use rust_grad::nn::{LayerNorm, Linear, Rope};
use rust_math::{blas, Float, MathError, Shape};

use crate::model::{Gpt, NormPosition};
use crate::transformer::{top_k_biased, Mlp, Norm};
use crate::{Error, Result};

/// Runs a [`Gpt`] one token at a time without building autograd graphs or allocating:
/// the key/value cache (`[layers][heads × block_size × head_dim]`) and every
/// intermediate vector are allocated once in [`Decoder::new`].
///
/// The arithmetic mirrors the model's own ops (statistics in `f64` for the norms and
/// softmax, bias added after the product, the same RoPE tables and SiLU), so logits match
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
    gate: Vec<T>,
    /// Mixture of experts: router probabilities and one expert's output.
    probs: Vec<T>,
    expert_out: Vec<T>,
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
            hidden: vec![T::ZERO; c.moe.map_or(c.ffn_hidden(), |m| m.hidden.max(m.shared))],
            gate: vec![T::ZERO; c.moe.map_or(c.ffn_hidden(), |m| m.hidden.max(m.shared))],
            probs: vec![T::ZERO; c.moe.map_or(0, |m| m.experts)],
            expert_out: vec![T::ZERO; d],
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
            let wte = parts.token_embedding.weight().value();
            self.x.copy_from_slice(&wte.as_slice()[token * d..(token + 1) * d]);
            if let Some(table) = parts.position_embedding {
                add_into(&mut self.x, &table.weight().value().as_slice()[pos * d..(pos + 1) * d]);
            }
        }
        for (layer, block) in parts.blocks.iter().enumerate() {
            let (ln1, attn, ln2, mlp, position) = block.parts();
            let ([wq, wk, wv, wo], n_head, rope) = attn.parts();
            let mut attention = |input: &[T], out: &mut [T]| -> Result<()> {
                linear(input, wq, &mut self.q)?;
                linear(input, wk, &mut self.k)?;
                linear(input, wv, &mut self.v)?;
                if let Some(rope) = rope {
                    rotate(&mut self.q, rope, pos)?;
                    rotate(&mut self.k, rope, pos)?;
                }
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
            match position {
                NormPosition::Pre => {
                    norm(&self.x, ln1, &mut self.normed)?;
                    attention(&self.normed, &mut self.y)?;
                    add_into(&mut self.x, &self.y);
                    norm(&self.x, ln2, &mut self.normed)?;
                    let mut b = MlpBuffers { gated: &mut self.gate, hidden: &mut self.hidden, probs: &mut self.probs, expert_out: &mut self.expert_out };
                    mlp_forward(&self.normed, mlp, &mut b, &mut self.y)?;
                    add_into(&mut self.x, &self.y);
                }
                NormPosition::Post => {
                    attention(&self.x, &mut self.y)?;
                    add_into(&mut self.x, &self.y);
                    norm(&self.x, ln1, &mut self.normed)?;
                    let mut b = MlpBuffers { gated: &mut self.gate, hidden: &mut self.hidden, probs: &mut self.probs, expert_out: &mut self.expert_out };
                    mlp_forward(&self.normed, mlp, &mut b, &mut self.y)?;
                    add_into(&mut self.normed, &self.y);
                    norm(&self.normed, ln2, &mut self.x)?;
                }
            }
        }
        let final_input = match parts.ln_f {
            Some(ln) => {
                norm(&self.x, ln, &mut self.normed)?;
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

/// The architecture's norm of one row.
fn norm<T: Float>(x: &[T], norm: &Norm<T>, out: &mut [T]) -> Result<()> {
    match norm {
        Norm::Layer(ln) => layer_norm(x, ln, out),
        Norm::Rms(n) => rms_norm_slice(x, n.weight().value().as_slice(), n.eps(), out)?,
    }
    Ok(())
}

/// RoPE of all heads of one position.
fn rotate<T: Float>(x: &mut [T], rope: &Rope<T>, pos: usize) -> Result<()> {
    let half = rope.head_dim() / 2;
    let (cos, sin) = (rope.cos().as_slice(), rope.sin().as_slice());
    Ok(rope_slice(x, &cos[pos * half..(pos + 1) * half], &sin[pos * half..(pos + 1) * half])?)
}

/// Work buffers of [`mlp_forward`].
struct MlpBuffers<'a, T> {
    gated: &'a mut [T],
    hidden: &'a mut [T],
    probs: &'a mut [T],
    expert_out: &'a mut [T],
}

/// A block's MLP for one row. A mixture of experts as `MixtureOfExperts::forward`: softmax of
/// the router (as the fused op), the `top_k` experts (by `p + bias`), weights `p / Σ p` (sum in `f64`), and
/// the weighted outputs added in ascending expert order, then the shared expert's output.
fn mlp_forward<T: Float>(x: &[T], mlp: &Mlp<T>, b: &mut MlpBuffers<'_, T>, out: &mut [T]) -> Result<()> {
    let moe = match mlp {
        Mlp::Dense(f) => {
            let (gate, fc, proj) = f.parts();
            let h = fc.weight().value().shape().dims()[1];
            return feed_forward(x, gate, fc, proj, &mut b.gated[..h], &mut b.hidden[..h], out);
        }
        Mlp::Moe(m) => m,
    };
    let (router, experts, shared, config) = moe.parts();
    linear(x, router, b.probs)?;
    let max = b.probs.iter().fold(T::NEG_INFINITY, |m, &v| if v > m { v } else { m });
    b.probs.iter_mut().for_each(|p| *p = *p - max);
    exp_slice(b.probs);
    let inv = T::from_f64(1.0 / b.probs.iter().map(|p| p.to_f64()).sum::<f64>());
    b.probs.iter_mut().for_each(|p| *p = *p * inv);
    let mut chosen = moe.with_bias(|bias| top_k_biased(b.probs, bias, config.top_k));
    let denom = T::from_f64(chosen.iter().map(|&e| b.probs[e].to_f64()).sum::<f64>());
    chosen.sort_unstable();
    let h = config.hidden;
    for (i, &e) in chosen.iter().enumerate() {
        let ex = &experts[e];
        let w = b.probs[e] / denom;
        feed_forward(x, Some(&ex.gate), &ex.up, &ex.proj, &mut b.gated[..h], &mut b.hidden[..h], b.expert_out)?;
        for (o, &y) in out.iter_mut().zip(&*b.expert_out) {
            *o = if i == 0 { y * w } else { *o + y * w };
        }
    }
    if let Some(s) = shared {
        let h = config.shared;
        feed_forward(x, Some(&s.gate), &s.up, &s.proj, &mut b.gated[..h], &mut b.hidden[..h], b.expert_out)?;
        for (o, &y) in out.iter_mut().zip(&*b.expert_out) {
            *o = *o + y;
        }
    }
    Ok(())
}

/// GPT-2: `proj(gelu(fc(x)))`; Llama: `proj(silu(gate(x)) ⊙ up(x))`.
#[allow(clippy::too_many_arguments)]
fn feed_forward<T: Float>(
    x: &[T],
    gate: Option<&Linear<T>>,
    fc: &Linear<T>,
    proj: &Linear<T>,
    gated: &mut [T],
    hidden: &mut [T],
    out: &mut [T],
) -> Result<()> {
    linear(x, fc, hidden)?;
    match gate {
        None => gelu_slice(hidden),
        Some(gate) => {
            linear(x, gate, gated)?;
            silu_slice(gated);
            for (h, &g) in hidden.iter_mut().zip(&*gated) {
                *h = g * *h;
            }
        }
    }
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
        s.iter_mut().for_each(|sj| *sj = *sj - max);
        exp_slice(s);
        let total: f64 = s.iter().map(|sj| sj.to_f64()).sum();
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
