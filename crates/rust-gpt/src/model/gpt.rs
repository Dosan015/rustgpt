use rust_grad::loss::cross_entropy_ignoring;
use rust_grad::nn::{Dropout, Embedding, Linear, Module};
use rust_grad::Var;
use rust_math::{Float, Rng};

use super::{Architecture, GptConfig, NormPosition, INIT_STD};
use crate::attention::LayerCache;
use crate::transformer::{update_bias, Block, MixtureOfExperts, Mlp, Norm};
use crate::{Error, Result};

/// A decoder-only transformer language model.
///
/// ```text
/// ids [B·T] → token embedding [B, T, D] (+ position embedding [T, D], GPT-2 only)
///           → Dropout → Block × n_layer → (final norm, pre-norm only)
///           → Linear(D, vocab) → logits [B, T, vocab]
/// ```
///
/// [`Architecture::Llama`] models encode positions with RoPE inside attention instead.
#[derive(Debug)]
pub struct Gpt<T: Float> {
    config: GptConfig,
    token_embedding: Embedding<T>,
    position_embedding: Option<Embedding<T>>,
    dropout: Dropout<T>,
    blocks: Vec<Block<T>>,
    ln_f: Option<Norm<T>>,
    lm_head: Linear<T>,
}

impl<T: Float> Gpt<T> {
    /// Builds a randomly initialised model (seeded by `config.seed`).
    ///
    /// # Errors
    /// [`Error::Config`] for an invalid configuration.
    pub fn new(config: GptConfig) -> Result<Self> {
        config.validate()?;
        let mut rng = Rng::new(config.seed);
        let d = config.n_embd;
        let blocks = (0..config.n_layer).map(|_| Block::new(&config, &mut rng)).collect::<Result<_>>()?;
        let token_embedding = Embedding::new(config.vocab_size, d, &mut rng)?;
        Ok(Self {
            token_embedding,
            position_embedding: match config.arch {
                Architecture::Gpt2 => Some(Embedding::new(config.block_size, d, &mut rng)?),
                Architecture::Llama => None,
            },
            dropout: Dropout::new(T::from_f64(config.dropout), rng.next_u64())?,
            blocks,
            ln_f: match config.norm {
                NormPosition::Pre => Some(Norm::new(&config)?),
                NormPosition::Post => None,
            },
            lm_head: match config.arch {
                Architecture::Gpt2 => Linear::new(d, config.vocab_size, false, &mut rng)?,
                Architecture::Llama => Linear::normal(d, config.vocab_size, false, T::from_f64(INIT_STD), &mut rng)?,
            },
            config,
        })
    }

    /// The configuration.
    pub fn config(&self) -> &GptConfig {
        &self.config
    }

    /// A copy of the model with `vocab_size` tokens (≥ the current number): the new tokens'
    /// embedding rows and output columns start as the mean of the existing ones, so they begin
    /// as an "average token"; every other weight is copied. Used to add the chat tokens to a
    /// pretrained model.
    ///
    /// # Errors
    /// [`Error::Config`] if `vocab_size` is smaller than the current one.
    pub fn with_vocab_size(&self, vocab_size: usize) -> Result<Self> {
        let old = self.config.vocab_size;
        if vocab_size < old {
            return Err(Error::Config(format!("cannot shrink the vocabulary from {old} to {vocab_size}")));
        }
        let grown = Self::new(GptConfig { vocab_size, ..self.config.clone() })?;
        grown.set_expert_biases(&self.expert_biases())?;
        for (from, to) in self.parameters().iter().zip(grown.parameters()) {
            let src = from.value();
            let dims = src.shape().dims();
            let want = to.shape().dims();
            let data: Vec<T> = if dims == want {
                src.as_slice().to_vec()
            } else if dims.len() == 2 && dims[0] == old && want == [vocab_size, dims[1]] {
                // embedding [vocab, D]: new rows = mean row
                let d = dims[1];
                let mean: Vec<T> = (0..d).map(|j| T::from_f64((0..old).map(|i| src.as_slice()[i * d + j].to_f64()).sum::<f64>() / old as f64)).collect();
                let mut v = src.as_slice().to_vec();
                (old..vocab_size).for_each(|_| v.extend_from_slice(&mean));
                v
            } else if dims.len() == 2 && dims[1] == old && want == [dims[0], vocab_size] {
                // output weight [D, vocab]: new columns = mean column
                src.as_slice()
                    .chunks_exact(old)
                    .flat_map(|row| {
                        let mean = T::from_f64(row.iter().map(|x| x.to_f64()).sum::<f64>() / old as f64);
                        row.iter().copied().chain(std::iter::repeat_n(mean, vocab_size - old))
                    })
                    .collect()
            } else {
                return Err(Error::Config(format!("unexpected parameter shape {dims:?} when growing the vocabulary")));
            };
            to.set_value(rust_math::Tensor::new(to.shape(), data)?)?;
        }
        Ok(grown)
    }

    /// Computes next-token logits `[batch_size, T, vocab]` for `ids`, which holds
    /// `batch_size` sequences of equal length `T` back to back.
    ///
    /// # Errors
    /// * [`Error::Config`] if `batch_size` is 0, does not divide `ids.len()`, or
    ///   `T` is 0 or exceeds `block_size`.
    /// * [`Error::Math`] with `OutOfBounds` for an id `>= vocab_size`.
    pub fn forward(&self, ids: &[usize], batch_size: usize) -> Result<Var<T>> {
        let t = self.sequence_length(ids.len(), batch_size)?;
        let d = self.config.n_embd;
        let tokens = self.token_embedding.forward(ids)?.reshape([batch_size, t, d])?;
        let mut x = self.dropout.forward(&self.add_positions(tokens, 0)?)?;
        for block in &self.blocks {
            x = block.forward(&x)?;
        }
        if let Some(ln) = &self.ln_f {
            x = ln.forward(&x)?;
        }
        Ok(self.lm_head.forward(&x)?)
    }

    /// Mean cross-entropy of predicting `targets` (same layout as `ids`); targets equal to
    /// [`IGNORE`](crate::dataset::IGNORE) are skipped (the mean runs over the others).
    ///
    /// # Errors
    /// As [`Gpt::forward`]; [`Error::Config`] if `targets.len() != ids.len()`;
    /// [`Error::Math`] for a target `>= vocab_size`.
    pub fn loss(&self, ids: &[usize], targets: &[usize], batch_size: usize) -> Result<Var<T>> {
        if targets.len() != ids.len() {
            return Err(Error::Config(format!(
                "{} targets for {} inputs",
                targets.len(),
                ids.len()
            )));
        }
        let logits = self.forward(ids, batch_size)?;
        let flat = logits.reshape([ids.len(), self.config.vocab_size])?;
        Ok(cross_entropy_ignoring(&flat, targets, crate::dataset::IGNORE)?)
    }

    /// The sum of the load-balancing losses that the mixture-of-experts layers recorded in
    /// the last training-mode forward pass ([`crate::transformer::MixtureOfExperts`]), taken
    /// out of the layers; `None` for dense models, in evaluation mode or with weight 0. The
    /// trainer adds it to the loss it differentiates, not to the loss it reports.
    ///
    /// # Errors
    /// [`Error::Math`] if adding fails (never for losses of one model).
    pub fn aux_loss(&self) -> Result<Option<Var<T>>> {
        let mut total: Option<Var<T>> = None;
        for aux in self.blocks.iter().filter_map(Block::take_aux) {
            total = Some(match total {
                None => aux,
                Some(t) => t.add(&aux)?,
            });
        }
        Ok(total)
    }

    /// The blocks (e.g. to read a mixture of experts' load).
    pub fn blocks(&self) -> &[Block<T>] {
        &self.blocks
    }

    /// The mixture-of-experts layers in block order (none in a dense model).
    pub fn moe_layers(&self) -> Vec<&MixtureOfExperts<T>> {
        self.blocks
            .iter()
            .filter_map(|b| match b.mlp() {
                Mlp::Moe(m) => Some(m),
                Mlp::Dense(_) => None,
            })
            .collect()
    }

    /// The end of a training step for the mixture-of-experts layers: takes every layer's load
    /// of the step's training-mode passes and, with [`super::MoeConfig::bias_rate`] > 0, moves
    /// its routing biases towards balance ([`update_bias`]). Returns the loads (one per MoE
    /// layer; empty for a dense model).
    pub fn balance_experts(&self) -> Vec<Vec<usize>> {
        let rate = self.config.moe.map_or(0.0, |m| m.bias_rate);
        self.moe_layers()
            .into_iter()
            .map(|m| {
                let load = m.take_step_load();
                if rate > 0.0 {
                    let mut bias = m.bias();
                    update_bias(&mut bias, &load, rate);
                    m.set_bias(&bias).expect("one finite bias per expert");
                }
                load
            })
            .collect()
    }

    /// The routing biases of every mixture-of-experts layer (see [`Gpt::balance_experts`]).
    pub fn expert_biases(&self) -> Vec<Vec<f32>> {
        self.moe_layers().iter().map(|m| m.bias()).collect()
    }

    /// Sets the routing biases of every mixture-of-experts layer.
    ///
    /// # Errors
    /// [`Error::Config`] unless there is one list of finite biases per layer and expert;
    /// nothing is changed then.
    pub fn set_expert_biases(&self, biases: &[Vec<f32>]) -> Result<()> {
        let layers = self.moe_layers();
        let experts = self.config.moe.map_or(0, |m| m.experts);
        if biases.len() != layers.len() || !biases.iter().all(|b| b.len() == experts && b.iter().all(|v| v.is_finite())) {
            return Err(Error::Config(format!("{} layers of {experts} finite routing biases expected", layers.len())));
        }
        for (m, b) in layers.into_iter().zip(biases) {
            m.set_bias(b)?;
        }
        Ok(())
    }

    /// Adds the embeddings of positions `offset..offset + T` to `tokens: [B, T, D]` (GPT-2;
    /// Llama returns `tokens` unchanged).
    fn add_positions(&self, tokens: Var<T>, offset: usize) -> Result<Var<T>> {
        let Some(table) = &self.position_embedding else { return Ok(tokens) };
        let t = tokens.shape().dims()[1];
        let positions: Vec<usize> = (offset..offset + t).collect();
        Ok(tokens.add(&table.forward(&positions)?)?) // [T, D] broadcasts over the batch
    }

    fn sequence_length(&self, len: usize, batch_size: usize) -> Result<usize> {
        if batch_size == 0 || !len.is_multiple_of(batch_size) {
            return Err(Error::Config(format!("{len} ids cannot form {batch_size} equal sequences")));
        }
        let t = len / batch_size;
        if t == 0 || t > self.config.block_size {
            return Err(Error::Config(format!(
                "sequence length {t} must be in 1..={}",
                self.config.block_size
            )));
        }
        Ok(t)
    }

    /// Returns `true` in training mode (dropout active). New models start in training mode.
    pub fn is_training(&self) -> bool {
        self.dropout.is_training()
    }

    /// Switches every dropout layer between training and evaluation mode.
    pub fn set_training(&self, training: bool) {
        self.dropout.set_training(training);
        for b in &self.blocks {
            b.set_training(training);
        }
    }
}

/// Borrowed views of a model's layers, for the slice-based [`Decoder`](crate::inference::Decoder).
pub(crate) struct Parts<'a, T: Float> {
    pub(crate) token_embedding: &'a Embedding<T>,
    pub(crate) position_embedding: Option<&'a Embedding<T>>,
    pub(crate) blocks: &'a [Block<T>],
    pub(crate) ln_f: Option<&'a Norm<T>>,
    pub(crate) lm_head: &'a Linear<T>,
}

impl<T: Float> Gpt<T> {
    /// Every dropout layer, in a fixed order.
    pub(crate) fn dropouts(&self) -> Vec<&Dropout<T>> {
        std::iter::once(&self.dropout).chain(self.blocks.iter().flat_map(Block::dropouts)).collect()
    }

    pub(crate) fn parts(&self) -> Parts<'_, T> {
        Parts {
            token_embedding: &self.token_embedding,
            position_embedding: self.position_embedding.as_ref(),
            blocks: &self.blocks,
            ln_f: self.ln_f.as_ref(),
            lm_head: &self.lm_head,
        }
    }
}

/// Per-layer key/value cache for incremental decoding with [`Gpt::forward_cached`].
#[derive(Debug, Clone)]
pub struct KvCache<T: Float> {
    layers: Vec<LayerCache<T>>,
    capacity: usize,
}

impl<T: Float> KvCache<T> {
    /// An empty cache for a model with `config`.
    pub fn new(config: &GptConfig) -> Self {
        Self { layers: vec![LayerCache::default(); config.n_layer], capacity: config.block_size }
    }

    /// Number of cached positions.
    pub fn len(&self) -> usize {
        self.layers.first().map_or(0, LayerCache::len)
    }

    /// Returns `true` if nothing is cached.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Maximum number of positions (the model's `block_size`).
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Forgets all cached positions.
    pub fn clear(&mut self) {
        self.layers.iter_mut().for_each(LayerCache::clear);
    }
}

impl<T: Float> Gpt<T> {
    /// Incremental forward for generation: `ids` holds `batch_size` sequences of `t`
    /// new tokens that continue the `cache.len()` positions already cached. Returns
    /// logits `[batch_size, t, vocab]` for the new positions only, equal to the
    /// corresponding rows of [`Gpt::forward`] on the whole sequence. Runs without
    /// recording a graph and without dropout. On error the cache is cleared.
    ///
    /// # Errors
    /// * [`Error::Config`] as in [`Gpt::forward`], or if `cache.len() + t > block_size`
    ///   or the cache belongs to a different model.
    /// * [`Error::Math`] for an id `>= vocab_size` or a batch size different from the cached one.
    pub fn forward_cached(&self, ids: &[usize], batch_size: usize, cache: &mut KvCache<T>) -> Result<Var<T>> {
        let t = self.sequence_length(ids.len(), batch_size)?;
        if cache.layers.len() != self.blocks.len() || cache.capacity != self.config.block_size {
            return Err(Error::Config("KV cache was created for a different model".into()));
        }
        let past = cache.len();
        if past + t > self.config.block_size {
            return Err(Error::Config(format!(
                "{past} cached + {t} new positions exceed block_size {}",
                self.config.block_size
            )));
        }
        let result = rust_grad::no_grad(|| -> Result<Var<T>> {
            let d = self.config.n_embd;
            let tokens = self.token_embedding.forward(ids)?.reshape([batch_size, t, d])?;
            let mut x = self.add_positions(tokens, past)?;
            for (block, layer) in self.blocks.iter().zip(&mut cache.layers) {
                x = block.forward_cached(&x, layer)?;
            }
            if let Some(ln) = &self.ln_f {
                x = ln.forward(&x)?;
            }
            Ok(self.lm_head.forward(&x)?)
        });
        if result.is_err() {
            cache.clear();
        }
        result
    }
}

impl<T: Float> Module<T> for Gpt<T> {
    fn parameters(&self) -> Vec<Var<T>> {
        let mut p = self.token_embedding.parameters();
        p.extend(self.position_embedding.iter().flat_map(Module::parameters));
        for b in &self.blocks {
            p.extend(b.parameters());
        }
        if let Some(ln) = &self.ln_f {
            p.extend(ln.parameters());
        }
        p.extend(self.lm_head.parameters());
        p
    }
}
