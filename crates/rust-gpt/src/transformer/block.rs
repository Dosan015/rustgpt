use rust_grad::nn::{Dropout, LayerNorm, Module};
use rust_grad::Var;
use rust_math::{Float, Rng};

use super::FeedForward;
use crate::attention::{CausalSelfAttention, LayerCache};
use crate::model::{GptConfig, NormPosition};
use crate::Result;

/// One transformer block: attention and MLP, each wrapped in a residual connection
/// and a LayerNorm placed according to [`NormPosition`].
///
/// ```text
/// Pre  (GPT-2):  x = x + Attn(LN₁(x));   x = x + MLP(LN₂(x))
/// Post:          x = LN₁(x + Attn(x));   x = LN₂(x + MLP(x))
/// ```
#[derive(Debug)]
pub struct Block<T: Float> {
    ln1: LayerNorm<T>,
    attn: CausalSelfAttention<T>,
    ln2: LayerNorm<T>,
    mlp: FeedForward<T>,
    norm: NormPosition,
}

impl<T: Float> Block<T> {
    /// Creates a block.
    ///
    /// # Errors
    /// [`Error::Config`](crate::Error::Config) for an invalid configuration.
    pub fn new(config: &GptConfig, rng: &mut Rng) -> Result<Self> {
        config.validate()?;
        Ok(Self {
            ln1: LayerNorm::new(config.n_embd)?,
            attn: CausalSelfAttention::new(config, rng)?,
            ln2: LayerNorm::new(config.n_embd)?,
            mlp: FeedForward::new(config, rng)?,
            norm: config.norm,
        })
    }

    /// Applies the block to `x: [B, T, D]`.
    ///
    /// # Errors
    /// Shape errors from the sub-layers.
    pub fn forward(&self, x: &Var<T>) -> Result<Var<T>> {
        Ok(match self.norm {
            NormPosition::Pre => {
                let x = x.add(&self.attn.forward(&self.ln1.forward(x)?)?)?;
                x.add(&self.mlp.forward(&self.ln2.forward(&x)?)?)?
            }
            NormPosition::Post => {
                let x = self.ln1.forward(&x.add(&self.attn.forward(x)?)?)?;
                self.ln2.forward(&x.add(&self.mlp.forward(&x)?)?)?
            }
        })
    }

    /// Incremental forward for inference (see [`CausalSelfAttention::forward_cached`]).
    /// Dropout is not applied.
    ///
    /// # Errors
    /// Shape errors from the sub-layers.
    pub fn forward_cached(&self, x: &Var<T>, cache: &mut LayerCache<T>) -> Result<Var<T>> {
        let was = self.mlp_is_training();
        self.mlp.set_training(false);
        let out = (|| {
            Ok(match self.norm {
                NormPosition::Pre => {
                    let x = x.add(&self.attn.forward_cached(&self.ln1.forward(x)?, cache)?)?;
                    x.add(&self.mlp.forward(&self.ln2.forward(&x)?)?)?
                }
                NormPosition::Post => {
                    let x = self.ln1.forward(&x.add(&self.attn.forward_cached(x, cache)?)?)?;
                    self.ln2.forward(&x.add(&self.mlp.forward(&x)?)?)?
                }
            })
        })();
        self.mlp.set_training(was);
        out
    }

    fn mlp_is_training(&self) -> bool {
        self.mlp.is_training()
    }

    /// Switches dropout between training and evaluation mode.
    pub fn set_training(&self, training: bool) {
        self.attn.set_training(training);
        self.mlp.set_training(training);
    }
}

impl<T: Float> Block<T> {
    pub(crate) fn dropouts(&self) -> [&Dropout<T>; 3] {
        let [attn, resid] = self.attn.dropouts();
        [attn, resid, self.mlp.dropout()]
    }

    /// `(ln1, attention, ln2, mlp, norm position)`.
    pub(crate) fn parts(&self) -> (&LayerNorm<T>, &CausalSelfAttention<T>, &LayerNorm<T>, &FeedForward<T>, NormPosition) {
        (&self.ln1, &self.attn, &self.ln2, &self.mlp, self.norm)
    }
}

impl<T: Float> Module<T> for Block<T> {
    fn parameters(&self) -> Vec<Var<T>> {
        let mut p = self.ln1.parameters();
        p.extend(self.attn.parameters());
        p.extend(self.ln2.parameters());
        p.extend(self.mlp.parameters());
        p
    }
}
