//! Qwen3 (or Llama) with trainable LoRA corrections.

use std::collections::BTreeMap;
use std::ops::Range;
use std::rc::Rc;

use rust_grad::Var;
use rust_math::{Float, Rng, Tensor};

use super::adapter::{tensor_name, Adapter, LoraSpec};
use super::data::Example;
use super::ops::{attention, frozen_linear, lm_loss, rms_norm, rope, swiglu, Dense, FrozenMatrix, Heads, RopeTable};
use crate::qwen3::{LoraTarget, Matrix, Mixer, Qwen3, Qwen3Config};
use crate::{Error, Result};

/// A pair of per-head norm weights: queries, keys.
type HeadNorms<T> = (Rc<[T]>, Rc<[T]>);

struct BaseLayer<T> {
    input_norm: Rc<[T]>,
    post_norm: Rc<[T]>,
    /// Per-head query and key norms (Qwen3 only).
    qk_norm: Option<HeadNorms<T>>,
    /// Indexed by [`LoraTarget`].
    matrices: [Rc<dyn FrozenMatrix<T>>; 7],
}

/// The frozen weights of a Qwen3 model.
pub struct Base<T: Float> {
    config: Qwen3Config,
    embed: Rc<dyn FrozenMatrix<T>>,
    layers: Vec<BaseLayer<T>>,
    norm: Rc<[T]>,
    head: Rc<dyn FrozenMatrix<T>>,
    inv_freq: Vec<f64>,
}

impl Base<f32> {
    /// The weights of `model`, in their stored type.
    ///
    /// # Panics
    /// If `model` has DeltaNet layers (Qwen3.5): fine-tuning supports Qwen3 and Llama only.
    pub fn new(model: Qwen3) -> Self {
        Self::build(model, |m| Rc::new(m))
    }
}

impl Base<f64> {
    /// The weights of `model` in double precision, to check gradients on small models.
    ///
    /// # Panics
    /// As [`Base::new`].
    pub fn double(model: Qwen3) -> Self {
        Self::build(model, |m| Rc::new(Dense::from_matrix(&m)))
    }
}

impl<T: Float> Base<T> {
    fn build(model: Qwen3, wrap: impl Fn(Matrix) -> Rc<dyn FrozenMatrix<T>>) -> Self {
        let vector = |v: Vec<f32>| -> Rc<[T]> { v.into_iter().map(|x| T::from_f64(f64::from(x))).collect() };
        let embed = wrap(model.embed);
        let head = model.lm_head.map_or_else(|| Rc::clone(&embed), &wrap);
        let layers = model
            .layers
            .into_iter()
            .map(|l| {
                let Mixer::Attention(a) = l.mixer else { panic!("fine-tuning supports Qwen3 and Llama only") };
                BaseLayer {
                    input_norm: vector(l.input_norm),
                    post_norm: vector(l.post_norm),
                    qk_norm: a.qk_norm.map(|(q, k)| (vector(q), vector(k))),
                    matrices: [a.q, a.k, a.v, a.o, l.gate, l.up, l.down].map(&wrap),
                }
            })
            .collect();
        Self { config: model.config, embed, layers, norm: vector(model.norm), head, inv_freq: model.inv_freq }
    }
}

/// Qwen3 whose only trainable parameters are LoRA corrections.
pub struct LoraModel<T: Float> {
    base: Base<T>,
    spec: LoraSpec,
    /// `(layer, target)` → (`A`, `B`).
    params: BTreeMap<(usize, LoraTarget), (Var<T>, Var<T>)>,
}

impl<T: Float> LoraModel<T> {
    /// A fresh adapter: `A` uniform in `±1/√in`, `B` zero, so the model is unchanged at first.
    ///
    /// # Errors
    /// Only those of tensor construction (never in practice).
    pub fn new(base: Base<T>, spec: LoraSpec, seed: u64) -> Result<Self> {
        let mut rng = Rng::new(seed);
        let mut params = BTreeMap::new();
        for layer in 0..base.layers.len() {
            for &t in &spec.targets {
                let (rows, cols) = t.shape(&base.config);
                let bound = T::from_f64(1.0 / (cols as f64).sqrt());
                let a = Tensor::rand_uniform([spec.rank, cols], -bound, bound, &mut rng)?;
                params.insert((layer, t), (Var::param(a), Var::param(Tensor::zeros([rows, spec.rank])?)));
            }
        }
        Ok(Self { base, spec, params })
    }

    /// Replaces the parameters with those of a saved adapter.
    ///
    /// # Errors
    /// [`Error::Config`] if the adapter's shape differs from this model's.
    pub fn load_adapter(&mut self, adapter: &Adapter) -> Result<()> {
        adapter.check(&self.base.config)?;
        if adapter.spec != self.spec {
            return Err(Error::Config("the adapter has another rank, alpha or targets".into()));
        }
        let convert = |v: &[f32]| v.iter().map(|&x| T::from_f64(f64::from(x))).collect::<Vec<T>>();
        for (layer, t, a, b) in adapter.pairs() {
            let (va, vb) = &self.params[&(layer, t)];
            va.set_value(Tensor::new(va.shape(), convert(a))?)?;
            vb.set_value(Tensor::new(vb.shape(), convert(b))?)?;
        }
        Ok(())
    }

    /// The current parameters as an [`Adapter`].
    pub fn adapter(&self) -> Adapter {
        let convert = |v: &Var<T>| v.value().iter().map(|x| x.to_f64() as f32).collect::<Vec<f32>>();
        let matrices = self.params.iter().map(|(&key, (a, b))| (key, (convert(a), convert(b)))).collect();
        Adapter::new(self.spec.clone(), matrices)
    }

    /// The trainable parameters with their names, in a fixed order.
    pub fn parameters(&self) -> Vec<(String, Var<T>)> {
        self.params
            .iter()
            .flat_map(|(&(l, t), (a, b))| [(tensor_name(l, t, "a"), a.clone()), (tensor_name(l, t, "b"), b.clone())])
            .collect()
    }

    /// The model's configuration.
    pub fn config(&self) -> &Qwen3Config {
        &self.base.config
    }

    /// `W · x` of one matrix, plus its correction.
    fn linear(&self, layer: usize, target: LoraTarget, x: &Var<T>) -> Result<Var<T>> {
        let frozen = frozen_linear(&self.base.layers[layer].matrices[target as usize], x)?;
        let Some((a, b)) = self.params.get(&(layer, target)) else { return Ok(frozen) };
        let scale = T::from_f64(self.spec.alpha / self.spec.rank as f64);
        Ok(frozen.add(&x.matmul_nt(a)?.matmul_nt(b)?.scale(scale))?)
    }

    /// The normalised last hidden states of several sequences, `[all tokens, hidden]`.
    ///
    /// # Errors
    /// [`Error::Config`] if there are no tokens, a sequence is empty or too long, or a token
    /// is outside the embedding table.
    pub fn hidden(&self, sequences: &[&[u32]]) -> Result<Var<T>> {
        let (b, c) = (&self.base, &self.base.config);
        if sequences.is_empty() || sequences.iter().any(|s| s.is_empty() || s.len() > c.max_position_embeddings) {
            return Err(Error::Config(format!("sequences must have 1 to {} tokens", c.max_position_embeddings)));
        }
        let tokens: Vec<u32> = sequences.concat();
        if let Some(bad) = tokens.iter().find(|&&t| t as usize >= c.vocab_size) {
            return Err(Error::Config(format!("token id {bad} is outside the embedding table ({})", c.vocab_size)));
        }
        let mut start = 0;
        let segments: Rc<[Range<usize>]> = sequences
            .iter()
            .map(|s| {
                start += s.len();
                start - s.len()..start
            })
            .collect();
        let table = Rc::new(RopeTable::new(sequences.iter().flat_map(|s| 0..s.len()), &b.inv_freq));
        let heads = Heads { queries: c.num_heads, keys: c.num_kv_heads, dim: c.head_dim };
        let eps = f64::from(c.rms_norm_eps);
        let mut x = vec![T::ZERO; tokens.len() * c.hidden_size];
        for (row, &t) in x.chunks_exact_mut(c.hidden_size).zip(&tokens) {
            b.embed.row_into(t as usize, row);
        }
        let mut x = Var::constant(Tensor::new([tokens.len(), c.hidden_size], x)?);
        for (i, layer) in b.layers.iter().enumerate() {
            let h = rms_norm(&x, &layer.input_norm, eps)?;
            let (mut q, mut k) = (self.linear(i, LoraTarget::Q, &h)?, self.linear(i, LoraTarget::K, &h)?);
            if let Some((q_norm, k_norm)) = &layer.qk_norm {
                q = rms_norm(&q, q_norm, eps)?;
                k = rms_norm(&k, k_norm, eps)?;
            }
            let (q, k) = (rope(&q, &table)?, rope(&k, &table)?);
            let v = self.linear(i, LoraTarget::V, &h)?;
            let attn = attention(&q, &k, &v, &segments, heads)?;
            x = x.add(&self.linear(i, LoraTarget::O, &attn)?)?;
            let h = rms_norm(&x, &layer.post_norm, eps)?;
            let mlp = swiglu(&self.linear(i, LoraTarget::Gate, &h)?, &self.linear(i, LoraTarget::Up, &h)?)?;
            x = x.add(&self.linear(i, LoraTarget::Down, &mlp)?)?;
        }
        Ok(rms_norm(&x, &b.norm, eps)?)
    }

    /// `scale ·` the summed negative log-likelihood of the examples' target tokens.
    ///
    /// # Errors
    /// As [`LoraModel::hidden`]; [`Error::Config`] if an example has no target.
    pub fn loss(&self, examples: &[&Example], scale: f64) -> Result<Var<T>> {
        // The last token of a sequence is only predicted, never an input.
        let inputs: Vec<&[u32]> = examples.iter().map(|e| &e.tokens[..e.tokens.len().saturating_sub(1)]).collect();
        let h = self.hidden(&inputs)?;
        let mut targets = Vec::new();
        let mut start = 0;
        for e in examples {
            targets.extend((e.first_target.max(1)..e.tokens.len()).map(|i| (start + i - 1, e.tokens[i])));
            start += e.tokens.len() - 1;
        }
        Ok(lm_loss(&h, &self.base.head, &targets, scale)?)
    }
}
