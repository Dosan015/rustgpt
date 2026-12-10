use rust_grad::nn::{Dropout, Module};
use rust_grad::Var;
use rust_math::{Float, Rng};

use super::{FeedForward, MixtureOfExperts, Norm};
use crate::attention::{CausalSelfAttention, LayerCache};
use crate::model::{GptConfig, NormPosition};
use crate::Result;

/// A block's MLP: dense, or a mixture of experts ([`GptConfig::moe`]).
#[derive(Debug)]
pub enum Mlp<T: Float> {
    /// [`FeedForward`].
    Dense(FeedForward<T>),
    /// [`MixtureOfExperts`].
    Moe(MixtureOfExperts<T>),
}

impl<T: Float> Mlp<T> {
    fn forward(&self, x: &Var<T>) -> Result<Var<T>> {
        match self {
            Mlp::Dense(f) => f.forward(x),
            Mlp::Moe(m) => m.forward(x),
        }
    }

    fn set_training(&self, training: bool) {
        match self {
            Mlp::Dense(f) => f.set_training(training),
            Mlp::Moe(m) => m.set_training(training),
        }
    }

    fn is_training(&self) -> bool {
        match self {
            Mlp::Dense(f) => f.is_training(),
            Mlp::Moe(m) => m.is_training(),
        }
    }

    fn dropout(&self) -> &Dropout<T> {
        match self {
            Mlp::Dense(f) => f.dropout(),
            Mlp::Moe(m) => m.dropout(),
        }
    }
}

impl<T: Float> Module<T> for Mlp<T> {
    fn parameters(&self) -> Vec<Var<T>> {
        match self {
            Mlp::Dense(f) => f.parameters(),
            Mlp::Moe(m) => m.parameters(),
        }
    }
}

/// One transformer block: attention and MLP, each wrapped in a residual connection
/// and a norm ([`Norm`]: LayerNorm or RMSNorm) placed according to [`NormPosition`].
///
/// ```text
/// Pre  (GPT-2):  x = x + Attn(LN₁(x));   x = x + MLP(LN₂(x))
/// Post:          x = LN₁(x + Attn(x));   x = LN₂(x + MLP(x))
/// ```
#[derive(Debug)]
pub struct Block<T: Float> {
    ln1: Norm<T>,
    attn: CausalSelfAttention<T>,
    ln2: Norm<T>,
    mlp: Mlp<T>,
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
            ln1: Norm::new(config)?,
            attn: CausalSelfAttention::new(config, rng)?,
            ln2: Norm::new(config)?,
            mlp: match config.moe {
                None => Mlp::Dense(FeedForward::new(config, rng)?),
                Some(_) => Mlp::Moe(MixtureOfExperts::new(config, rng)?),
            },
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

    /// The load-balancing loss of the last training-mode forward pass (mixture of experts).
    pub(crate) fn take_aux(&self) -> Option<Var<T>> {
        match &self.mlp {
            Mlp::Dense(_) => None,
            Mlp::Moe(m) => m.take_aux(),
        }
    }

    /// The block's MLP.
    pub fn mlp(&self) -> &Mlp<T> {
        &self.mlp
    }

    /// `(ln1, attention, ln2, mlp, norm position)`.
    pub(crate) fn parts(&self) -> (&Norm<T>, &CausalSelfAttention<T>, &Norm<T>, &Mlp<T>, NormPosition) {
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
