//! A slice-based, allocation-free decoder for generation.

use rust_math::vmath::exp_slice;
use rust_grad::nn::functional::{gelu_slice, rms_norm_slice, rope_slice, silu_slice};
use rust_grad::nn::{LayerNorm, Linear, Rope};
use rust_math::{bf16, blas, Float, MathError, Shape};

use crate::model::{Gpt, NormPosition};
use crate::transformer::{top_k_biased, Mlp, Norm};
use crate::transformer::moe::Expert;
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
/// current parameters; dropout is never applied. [`Decoder::with_bf16_weights`] instead
/// keeps a `bf16` copy of the linear layers' weights, taken once (half the memory traffic per
/// token, which bounds generation speed); its logits match [`Gpt::forward`] after
/// [`round_linear_weights_to_bf16`].
#[derive(Debug)]
pub struct Decoder<'a, T: Float> {
    gpt: &'a Gpt<T>,
    bf16: Option<Bf16Weights>,
    cache: Cache<T>,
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
    /// Per head: `block_size` scores, then `head_dim` outputs (heads run on threads).
    heads: Vec<T>,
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
            bf16: None,
            cache: Cache::Full { keys: vec![cache.clone(); c.n_layer], values: vec![cache; c.n_layer] },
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
            heads: vec![T::ZERO; c.n_head * (c.block_size + d / c.n_head)],
            logits: vec![T::ZERO; c.vocab_size],
        }
    }

    /// Like [`Decoder::new`], with the weights of every linear layer (attention, MLP or
    /// experts and router, `lm_head`) stored as `bf16` (rounded to nearest even from `f32`). The
    /// embeddings, norms and biases stay in `T`; all arithmetic stays in `T`. The copy is taken
    /// now: later parameter changes are not seen.
    pub fn with_bf16_weights(gpt: &'a Gpt<T>) -> Self {
        let parts = gpt.parts();
        let blocks = parts
            .blocks
            .iter()
            .map(|block| {
                let (_, attn, _, mlp, _) = block.parts();
                let (w, _, _) = attn.parts();
                let mlp = match mlp {
                    Mlp::Dense(f) => {
                        let (gate, fc, proj) = f.parts();
                        Bf16Mlp::Dense(Bf16Ffn { gate: gate.map(to_bf16), fc: to_bf16(fc), proj: to_bf16(proj) })
                    }
                    Mlp::Moe(m) => {
                        let (router, experts, shared, _) = m.parts();
                        Bf16Mlp::Moe { router: to_bf16(router), experts: experts.iter().map(Bf16Ffn::expert).collect(), shared: shared.map(Bf16Ffn::expert) }
                    }
                };
                Bf16Block { attn: w.map(to_bf16), mlp }
            })
            .collect();
        Self { bf16: Some(Bf16Weights { blocks, lm_head: to_bf16(parts.lm_head) }), ..Self::new(gpt) }
    }

    /// Stores the attention keys and values as `bf16` (half the cache's memory and of what each
    /// step reads from it). Each key and value is rounded once when stored (via `f32`); the
    /// arithmetic stays in `T`. Forgets all positions.
    pub fn with_bf16_cache(mut self) -> Self {
        let c = self.gpt.config();
        let cache = vec![Bf16(0); c.block_size * c.n_embd];
        self.cache = Cache::Bf16 { keys: vec![cache.clone(); c.n_layer], values: vec![cache; c.n_layer] };
        self.len = 0;
        self
    }

    /// Whether keys and values are cached as `bf16` ([`Decoder::with_bf16_cache`]).
    pub fn uses_bf16_cache(&self) -> bool {
        matches!(self.cache, Cache::Bf16 { .. })
    }

    /// Whether the linear layers' weights are read from a `bf16` copy ([`Decoder::with_bf16_weights`]).
    pub fn uses_bf16_weights(&self) -> bool {
        self.bf16.is_some()
    }

    /// The model's context length (`block_size`): the most positions the decoder holds.
    pub fn block_size(&self) -> usize {
        self.gpt.config().block_size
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
            let w16 = self.bf16.as_ref().map(|w| &w.blocks[layer]);
            let a16 = |i: usize| w16.map(|b| &b.attn[i][..]);
            let m16 = w16.map(|b| &b.mlp);
            let mut attention = |input: &[T], out: &mut [T]| -> Result<()> {
                linear(input, wq, a16(0), &mut self.q)?;
                linear(input, wk, a16(1), &mut self.k)?;
                linear(input, wv, a16(2), &mut self.v)?;
                if let Some(rope) = rope {
                    rotate(&mut self.q, rope, pos)?;
                    rotate(&mut self.k, rope, pos)?;
                }
                let (qkv, heads, att) = ([&self.q[..], &self.k, &self.v], &mut self.heads[..], &mut self.att[..]);
                match &mut self.cache {
                    Cache::Full { keys, values } => attend(qkv, &mut keys[layer], &mut values[layer], heads, att, n_head, c.block_size, pos),
                    Cache::Bf16 { keys, values } => attend(qkv, &mut keys[layer], &mut values[layer], heads, att, n_head, c.block_size, pos),
                }
                linear(&self.att, wo, a16(3), out)
            };
            match position {
                NormPosition::Pre => {
                    norm(&self.x, ln1, &mut self.normed)?;
                    attention(&self.normed, &mut self.y)?;
                    add_into(&mut self.x, &self.y);
                    norm(&self.x, ln2, &mut self.normed)?;
                    let mut b = MlpBuffers { gated: &mut self.gate, hidden: &mut self.hidden, probs: &mut self.probs, expert_out: &mut self.expert_out };
                    mlp_forward(&self.normed, mlp, m16, &mut b, &mut self.y)?;
                    add_into(&mut self.x, &self.y);
                }
                NormPosition::Post => {
                    attention(&self.x, &mut self.y)?;
                    add_into(&mut self.x, &self.y);
                    norm(&self.x, ln1, &mut self.normed)?;
                    let mut b = MlpBuffers { gated: &mut self.gate, hidden: &mut self.hidden, probs: &mut self.probs, expert_out: &mut self.expert_out };
                    mlp_forward(&self.normed, mlp, m16, &mut b, &mut self.y)?;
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
        let head16 = self.bf16.as_ref().map(|w| &w.lm_head[..]);
        linear(final_input, parts.lm_head, head16, &mut self.logits)?;
        self.len += 1;
        Ok(&self.logits)
    }
}

/// `bf16` copies of a model's linear weights ([`Decoder::with_bf16_weights`]).
#[derive(Debug)]
struct Bf16Weights {
    blocks: Vec<Bf16Block>,
    lm_head: Vec<u16>,
}

/// One block's weights: query, key, value, output projection, then the MLP.
#[derive(Debug)]
struct Bf16Block {
    attn: [Vec<u16>; 4],
    mlp: Bf16Mlp,
}

#[derive(Debug)]
enum Bf16Mlp {
    Dense(Bf16Ffn),
    Moe { router: Vec<u16>, experts: Vec<Bf16Ffn>, shared: Option<Bf16Ffn> },
}

/// A feed-forward network's weights (an expert's `up` is `fc`).
#[derive(Debug)]
struct Bf16Ffn {
    gate: Option<Vec<u16>>,
    fc: Vec<u16>,
    proj: Vec<u16>,
}

impl Bf16Ffn {
    fn expert<T: Float>(e: &Expert<T>) -> Self {
        Self { gate: Some(to_bf16(&e.gate)), fc: to_bf16(&e.up), proj: to_bf16(&e.proj) }
    }
}

/// A layer's weight as `bf16` bits (via `f32`).
fn to_bf16<T: Float>(layer: &Linear<T>) -> Vec<u16> {
    layer.weight().value().iter().map(|v| bf16::from_f32(v.to_f64() as f32)).collect()
}

/// Rounds the weights of every linear layer of `gpt` (those [`Decoder::with_bf16_weights`]
/// stores as `bf16`) to `bf16` values in place, so [`Gpt::forward`] computes what the `bf16`
/// decoder does (e.g. to measure the quality cost with `eval`).
///
/// # Errors
/// [`Error::Math`] if a parameter cannot be updated (never for a model built by this crate).
pub fn round_linear_weights_to_bf16<T: Float>(gpt: &Gpt<T>) -> Result<()> {
    let round = |layer: &Linear<T>| -> Result<()> {
        let rounded = layer.weight().value().map(|v| T::from_f64(f64::from(bf16::round(v.to_f64() as f32))));
        Ok(layer.weight().set_value(rounded)?)
    };
    let parts = gpt.parts();
    for block in parts.blocks {
        let (_, attn, _, mlp, _) = block.parts();
        attn.parts().0.into_iter().try_for_each(round)?;
        match mlp {
            Mlp::Dense(f) => {
                let (gate, fc, proj) = f.parts();
                gate.into_iter().chain([fc, proj]).try_for_each(round)?;
            }
            Mlp::Moe(m) => {
                let (router, experts, shared, _) = m.parts();
                round(router)?;
                experts.iter().chain(shared).try_for_each(|e| [&e.gate, &e.up, &e.proj].into_iter().try_for_each(round))?;
            }
        }
    }
    round(parts.lm_head)
}

/// `out = x · W + b` for one row (`W` from its `bf16` copy `w16` if given).
fn linear<T: Float>(x: &[T], layer: &Linear<T>, w16: Option<&[u16]>, out: &mut [T]) -> Result<()> {
    let (k, n) = (x.len(), out.len());
    out.fill(T::ZERO);
    match w16 {
        Some(w) => blas::row_product_bf16(x, w, out, k, n)?,
        None => blas::row_product(x, layer.weight().value().as_slice(), out, k, n)?,
    }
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
fn mlp_forward<T: Float>(x: &[T], mlp: &Mlp<T>, w16: Option<&Bf16Mlp>, b: &mut MlpBuffers<'_, T>, out: &mut [T]) -> Result<()> {
    let (moe, router16, experts16, shared16) = match (mlp, w16) {
        (Mlp::Dense(f), w) => {
            let (gate, fc, proj) = f.parts();
            let h = fc.weight().value().shape().dims()[1];
            let w = match w {
                Some(Bf16Mlp::Dense(w)) => Some(w),
                _ => None,
            };
            return feed_forward(x, gate, fc, proj, w, &mut b.gated[..h], &mut b.hidden[..h], out);
        }
        (Mlp::Moe(m), Some(Bf16Mlp::Moe { router, experts, shared })) => (m, Some(&router[..]), Some(&experts[..]), shared.as_ref()),
        (Mlp::Moe(m), _) => (m, None, None, None),
    };
    let (router, experts, shared, config) = moe.parts();
    linear(x, router, router16, b.probs)?;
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
        feed_forward(x, Some(&ex.gate), &ex.up, &ex.proj, experts16.map(|w| &w[e]), &mut b.gated[..h], &mut b.hidden[..h], b.expert_out)?;
        for (o, &y) in out.iter_mut().zip(&*b.expert_out) {
            *o = if i == 0 { y * w } else { *o + y * w };
        }
    }
    if let Some(s) = shared {
        let h = config.shared;
        feed_forward(x, Some(&s.gate), &s.up, &s.proj, shared16, &mut b.gated[..h], &mut b.hidden[..h], b.expert_out)?;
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
    w16: Option<&Bf16Ffn>,
    gated: &mut [T],
    hidden: &mut [T],
    out: &mut [T],
) -> Result<()> {
    linear(x, fc, w16.map(|w| &w.fc[..]), hidden)?;
    match gate {
        None => gelu_slice(hidden),
        Some(gate) => {
            linear(x, gate, w16.and_then(|w| w.gate.as_deref()), gated)?;
            silu_slice(gated);
            for (h, &g) in hidden.iter_mut().zip(&*gated) {
                *h = g * *h;
            }
        }
    }
    linear(hidden, proj, w16.map(|w| &w.proj[..]), out)
}

/// Smallest attention (multiply-adds over all heads: scores and weighted values) that is
/// split across threads, one head per task.
const MIN_PARALLEL_ATTENTION: usize = 1 << 14;

/// The key/value cache: `[layers][heads × block_size × head_dim]`, in `T` or `bf16`.
#[derive(Debug)]
enum Cache<T> {
    Full { keys: Vec<Vec<T>>, values: Vec<Vec<T>> },
    Bf16 { keys: Vec<Vec<Bf16>>, values: Vec<Vec<Bf16>> },
}

/// A cached `bf16` value.
#[derive(Debug, Clone, Copy)]
struct Bf16(u16);

/// How a cache stores values of `T`.
trait CacheElem<T>: Copy + Send + Sync {
    fn put(x: T) -> Self;
    fn get(self) -> T;
}

impl<T: Float> CacheElem<T> for T {
    #[inline(always)]
    fn put(x: T) -> Self {
        x
    }
    #[inline(always)]
    fn get(self) -> T {
        self
    }
}

impl<T: Float> CacheElem<T> for Bf16 {
    #[inline(always)]
    fn put(x: T) -> Self {
        Bf16(bf16::from_f32(x.to_f64() as f32))
    }
    #[inline(always)]
    fn get(self) -> T {
        T::from_f64(f64::from(bf16::to_f32(self.0)))
    }
}

/// Stores this position's keys/values and computes multi-head attention over positions
/// `0..=pos` into `att` (heads concatenated). `heads` holds each head's scores and output;
/// heads are independent, so splitting them across threads keeps the bits.
#[allow(clippy::too_many_arguments)]
fn attend<T: Float, S: CacheElem<T>>(
    [q, k, v]: [&[T]; 3],
    keys: &mut [S],
    values: &mut [S],
    heads: &mut [T],
    att: &mut [T],
    n_head: usize,
    block: usize,
    pos: usize,
) {
    let hd = q.len() / n_head;
    for h in 0..n_head {
        let at = h * block * hd + pos * hd;
        for (d, &x) in keys[at..at + hd].iter_mut().zip(&k[h * hd..(h + 1) * hd]) {
            *d = S::put(x);
        }
        for (d, &x) in values[at..at + hd].iter_mut().zip(&v[h * hd..(h + 1) * hd]) {
            *d = S::put(x);
        }
    }
    let (keys, values) = (&*keys, &*values);
    let head = |h: usize, scratch: &mut [T]| {
        let (scores, out) = scratch.split_at_mut(block);
        attend_head(&q[h * hd..(h + 1) * hd], &keys[h * block * hd..], &values[h * block * hd..], &mut scores[..=pos], out);
    };
    let chunk = block + hd;
    if n_head > 1 && 2 * (pos + 1) * q.len() >= MIN_PARALLEL_ATTENTION {
        rust_math::parallel::for_each_chunk(heads, chunk, head);
    } else {
        heads.chunks_mut(chunk).enumerate().for_each(|(h, c)| head(h, c));
    }
    for (o, c) in att.chunks_mut(hd).zip(heads.chunks(chunk)) {
        o.copy_from_slice(&c[block..]);
    }
}

/// One head: scores of `q` against the first `s.len()` cached keys, softmax, and the weighted
/// sum of the values into `out`.
fn attend_head<T: Float, S: CacheElem<T>>(qh: &[T], head_keys: &[S], head_values: &[S], s: &mut [T], out: &mut [T]) {
    let hd = qh.len();
    let scale = T::from_f64(1.0 / (hd as f64).sqrt());
    {
        for (j, sj) in s.iter_mut().enumerate() {
            let kj = &head_keys[j * hd..(j + 1) * hd];
            *sj = qh.iter().zip(kj).fold(T::ZERO, |acc, (&a, &b)| acc + a * b.get()) * scale;
        }
        // softmax as in the fused op: exp(x − max), f64 sum, multiply by 1/sum
        let max = s.iter().fold(T::NEG_INFINITY, |m, &x| if x > m { x } else { m });
        s.iter_mut().for_each(|sj| *sj = *sj - max);
        exp_slice(s);
        let total: f64 = s.iter().map(|sj| sj.to_f64()).sum();
        let inv = T::from_f64(1.0 / total);
        s.iter_mut().for_each(|sj| *sj = *sj * inv);
        out.fill(T::ZERO);
        for (j, &p) in s.iter().enumerate() {
            for (o, &vv) in out.iter_mut().zip(&head_values[j * hd..(j + 1) * hd]) {
                *o = *o + p * vv.get();
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rust_math::Rng;

    /// With keys and values that are already `bf16` values, the `bf16` cache stores them exactly,
    /// so attention gives the bits of the `T` cache: the storage path itself adds no error.
    #[test]
    fn bf16_cache_is_exact_for_bf16_values() {
        let (n_head, hd, block) = (4, 16, 40);
        let d = n_head * hd;
        let mut rng = Rng::new(5);
        let mut round = |n: usize| -> Vec<f32> { (0..n).map(|_| bf16::round((rng.next_f64() * 4.0 - 2.0) as f32)).collect() };
        let steps: Vec<[Vec<f32>; 3]> = (0..block).map(|_| [round(d), round(d), round(d)]).collect();
        let (mut kf, mut vf) = (vec![0.0f32; block * d], vec![0.0f32; block * d]);
        let (mut kb, mut vb) = (vec![Bf16(0); block * d], vec![Bf16(0); block * d]);
        let mut heads = vec![0.0f32; n_head * (block + hd)];
        let (mut want, mut got) = (vec![0.0f32; d], vec![0.0f32; d]);
        for (pos, [q, k, v]) in steps.iter().enumerate() {
            attend([&q[..], k, v], &mut kf, &mut vf, &mut heads, &mut want, n_head, block, pos);
            attend([&q[..], k, v], &mut kb, &mut vb, &mut heads, &mut got, n_head, block, pos);
            assert_eq!(got.iter().map(|x| x.to_bits()).collect::<Vec<_>>(), want.iter().map(|x| x.to_bits()).collect::<Vec<_>>(), "pos {pos}");
        }
        // other values are rounded once to the nearest bf16
        assert_eq!(<Bf16 as CacheElem<f32>>::get(<Bf16 as CacheElem<f32>>::put(1.0 + 1.0 / 512.0)), 1.0);
        assert_eq!(<Bf16 as CacheElem<f64>>::get(<Bf16 as CacheElem<f64>>::put(-3.0)), -3.0);
    }
}
