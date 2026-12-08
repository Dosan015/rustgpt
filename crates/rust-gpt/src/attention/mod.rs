//! Causal multi-head self-attention.

use rust_grad::nn::{causal_mask, Dropout, Linear, Module, Rope};
use rust_grad::Var;
use rust_math::{Float, MathError, Rng, Tensor};

use crate::model::{Architecture, GptConfig, INIT_STD, ROPE_THETA};
use crate::Result;

/// Multi-head causal self-attention.
///
/// ```text
/// Q = X·Wq   K = X·Wk   V = X·Wv                    [B, T, D]
/// split heads                                       [B, H, T, D/H]
/// Llama: rotate Q and K by their positions (RoPE)
/// A = softmax(mask(Q·Kᵀ / √(D/H)))                  [B, H, T, T]
/// Y = concat_heads(A·V) · Wo                        [B, T, D]
/// ```
///
/// The causal mask hides future positions: position `i` only attends to `j ≤ i`.
/// GPT-2 projections have biases, Llama's do not.
#[derive(Debug)]
pub struct CausalSelfAttention<T: Float> {
    query: Linear<T>,
    key: Linear<T>,
    value: Linear<T>,
    proj: Linear<T>,
    n_head: usize,
    /// Llama only.
    rope: Option<Rope<T>>,
    attn_dropout: Dropout<T>,
    resid_dropout: Dropout<T>,
}

impl<T: Float> CausalSelfAttention<T> {
    /// Creates the layer for `config.n_embd` and `config.n_head`.
    ///
    /// # Errors
    /// [`Error::Config`](crate::Error::Config) for an invalid configuration.
    pub fn new(config: &GptConfig, rng: &mut Rng) -> Result<Self> {
        config.validate()?;
        let d = config.n_embd;
        let p = T::from_f64(config.dropout);
        let llama = config.arch == Architecture::Llama;
        let mut layer = |std: f64| -> Result<Linear<T>> {
            Ok(if llama { Linear::normal(d, d, false, T::from_f64(std), rng)? } else { Linear::new(d, d, true, rng)? })
        };
        let (query, key, value) = (layer(INIT_STD)?, layer(INIT_STD)?, layer(INIT_STD)?);
        let proj = layer(config.residual_init_std())?;
        Ok(Self {
            query,
            key,
            value,
            proj,
            n_head: config.n_head,
            rope: if llama { Some(Rope::new(config.head_dim(), config.block_size, ROPE_THETA)?) } else { None },
            attn_dropout: Dropout::new(p, rng.next_u64())?,
            resid_dropout: Dropout::new(p, rng.next_u64())?,
        })
    }

    /// Applies attention to `x: [B, T, D]`.
    ///
    /// # Errors
    /// [`Error::Math`](crate::Error::Math) with `DimensionMismatch` if `x` is not
    /// rank 3 or its last axis is not `D`.
    pub fn forward(&self, x: &Var<T>) -> Result<Var<T>> {
        let dims = x.shape().dims();
        let d = self.proj.weight().shape().dims()[0];
        if dims.len() != 3 {
            return Err(MathError::DimensionMismatch { expected: 3, found: dims.len() }.into());
        }
        if dims[2] != d {
            return Err(MathError::DimensionMismatch { expected: d, found: dims[2] }.into());
        }
        let (b, t) = (dims[0], dims[1]);
        let (h, hd) = (self.n_head, d / self.n_head);
        // [B, T, D] → [B, T, H, hd] → [B, H, T, hd]
        let heads = |v: Var<T>| -> Result<Var<T>> { Ok(v.reshape([b, t, h, hd])?.transpose(1, 2)?) };
        let q = self.rotate(heads(self.query.forward(x)?)?, 0)?;
        let k = self.rotate(heads(self.key.forward(x)?)?, 0)?;
        let v = heads(self.value.forward(x)?)?;

        let scale = T::from_f64(1.0 / (hd as f64).sqrt());
        let scores = q.matmul_nt(&k)?.scale(scale);
        let att = scores.masked_fill(&causal_mask(t)?, T::NEG_INFINITY)?.softmax(3)?;
        let att = self.attn_dropout.forward(&att)?;
        // [B, H, T, hd] → [B, T, H, hd] → [B, T, D]
        let y = att.matmul(&v)?.transpose(1, 2)?.reshape([b, t, d])?;
        Ok(self.resid_dropout.forward(&self.proj.forward(&y)?)?)
    }

    /// RoPE of heads `[B, H, t, D/H]` at positions `offset..offset + t` (Llama only).
    fn rotate(&self, x: Var<T>, offset: usize) -> Result<Var<T>> {
        Ok(match &self.rope {
            Some(rope) => rope.forward(&x, offset)?,
            None => x,
        })
    }

    /// Switches dropout between training and evaluation mode.
    pub fn set_training(&self, training: bool) {
        self.attn_dropout.set_training(training);
        self.resid_dropout.set_training(training);
    }

    pub(crate) fn dropouts(&self) -> [&Dropout<T>; 2] {
        [&self.attn_dropout, &self.resid_dropout]
    }
}

/// Keys and values of the positions seen so far by one attention layer,
/// each `[B, H, len, D/H]`. Filled by [`CausalSelfAttention::forward_cached`].
#[derive(Debug, Clone, Default)]
pub struct LayerCache<T: Float> {
    // Stored as constant `Var`s so each step copies the cache once (in `concat`) and
    // hands it to the attention maths without a second copy.
    keys: Option<Var<T>>,
    values: Option<Var<T>>,
}

impl<T: Float> LayerCache<T> {
    /// Number of cached positions.
    pub fn len(&self) -> usize {
        self.keys.as_ref().map_or(0, |k| k.value().layout().dims()[2])
    }

    /// Returns `true` if nothing is cached.
    pub fn is_empty(&self) -> bool {
        self.keys.is_none()
    }

    /// Forgets all cached positions.
    pub fn clear(&mut self) {
        self.keys = None;
        self.values = None;
    }
}

fn append<T: Float>(slot: &mut Option<Var<T>>, new: Tensor<T>) -> Result<Var<T>> {
    let all = match slot.as_ref() {
        Some(old) => Tensor::concat(&[&old.value(), &new], 2)?,
        None => new,
    };
    let var = Var::constant(all);
    *slot = Some(var.clone()); // shares the node: no copy
    Ok(var)
}

impl<T: Float> CausalSelfAttention<T> {
    /// Incremental attention for inference: `x: [B, t, D]` holds the `t` positions that
    /// follow the `cache.len()` positions already in `cache`. Their keys and values are
    /// appended to the cache, and each new position attends to every cached position and
    /// to the new positions up to itself. The result equals rows `past..past+t` of
    /// [`forward`](Self::forward) on the whole sequence.
    ///
    /// Gradients do not flow into cached keys/values; use it inside
    /// [`no_grad`](rust_grad::no_grad).
    ///
    /// # Errors
    /// As [`forward`](Self::forward); [`Error::Math`](crate::Error::Math) if the batch
    /// size differs from the cached one.
    pub fn forward_cached(&self, x: &Var<T>, cache: &mut LayerCache<T>) -> Result<Var<T>> {
        let dims = x.shape().dims();
        let d = self.proj.weight().shape().dims()[0];
        if dims.len() != 3 {
            return Err(MathError::DimensionMismatch { expected: 3, found: dims.len() }.into());
        }
        if dims[2] != d {
            return Err(MathError::DimensionMismatch { expected: d, found: dims[2] }.into());
        }
        let (b, t) = (dims[0], dims[1]);
        let (h, hd) = (self.n_head, d / self.n_head);
        let past = cache.len();
        let heads = |v: Var<T>| -> Result<Var<T>> { Ok(v.reshape([b, t, h, hd])?.transpose(1, 2)?) };
        let q = self.rotate(heads(self.query.forward(x)?)?, past)?;
        let k_new = self.rotate(heads(self.key.forward(x)?)?, past)?.value().clone();
        let v_new = heads(self.value.forward(x)?)?.value().clone();
        // Validate before mutating, so a failure leaves the cache intact.
        if let Some(old) = &cache.keys {
            let old = old.value();
            if old.layout().dims()[..2] != k_new.layout().dims()[..2] {
                return Err(MathError::ShapeMismatch { expected: old.shape().clone(), found: k_new.shape().clone() }.into());
            }
        }
        let k = append(&mut cache.keys, k_new)?;
        let v = append(&mut cache.values, v_new)?;

        let scale = T::from_f64(1.0 / (hd as f64).sqrt());
        let scores = q.matmul_nt(&k)?.scale(scale); // [B, H, t, past + t]
        let att = if t == 1 {
            // a single new position may see every cached one: nothing to mask
            scores.softmax(3)?
        } else {
            let total = past + t;
            // query i (absolute position past + i) may not see keys j > past + i
            let mask = Tensor::new(
                [t, total],
                (0..t * total).map(|idx| if idx % total > past + idx / total { T::ONE } else { T::ZERO }).collect(),
            )?;
            scores.masked_fill(&mask, T::NEG_INFINITY)?.softmax(3)?
        };
        let y = att.matmul(&v)?.transpose(1, 2)?.reshape([b, t, d])?;
        Ok(self.proj.forward(&y)?)
    }
}

impl<T: Float> CausalSelfAttention<T> {
    /// `(query, key, value, output)` projections, the number of heads and the RoPE tables.
    pub(crate) fn parts(&self) -> ([&Linear<T>; 4], usize, Option<&Rope<T>>) {
        ([&self.query, &self.key, &self.value, &self.proj], self.n_head, self.rope.as_ref())
    }
}

impl<T: Float> Module<T> for CausalSelfAttention<T> {
    fn parameters(&self) -> Vec<Var<T>> {
        [&self.query, &self.key, &self.value, &self.proj].iter().flat_map(|l| l.parameters()).collect()
    }
}
