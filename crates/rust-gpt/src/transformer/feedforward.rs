use rust_grad::nn::{Dropout, Linear, Module};
use rust_grad::Var;
use rust_math::{Float, Rng};

use crate::model::GptConfig;
use crate::Result;

/// Position-wise MLP: `Linear(D, 4D) → GELU → Linear(4D, D) → Dropout`.
#[derive(Debug)]
pub struct FeedForward<T: Float> {
    fc: Linear<T>,
    proj: Linear<T>,
    dropout: Dropout<T>,
}

impl<T: Float> FeedForward<T> {
    /// Creates the MLP for `config.n_embd`.
    ///
    /// # Errors
    /// [`Error::Config`](crate::Error::Config) for an invalid configuration.
    pub fn new(config: &GptConfig, rng: &mut Rng) -> Result<Self> {
        config.validate()?;
        let d = config.n_embd;
        Ok(Self {
            fc: Linear::new(d, 4 * d, true, rng)?,
            proj: Linear::new(4 * d, d, true, rng)?,
            dropout: Dropout::new(T::from_f64(config.dropout), rng.next_u64())?,
        })
    }

    /// Applies the MLP to `x: [..., D]`.
    ///
    /// # Errors
    /// [`Error::Math`](crate::Error::Math) if the last axis of `x` is not `D`.
    pub fn forward(&self, x: &Var<T>) -> Result<Var<T>> {
        let h = self.fc.forward(x)?.gelu();
        Ok(self.dropout.forward(&self.proj.forward(&h)?)?)
    }

    /// Switches dropout between training and evaluation mode.
    pub fn set_training(&self, training: bool) {
        self.dropout.set_training(training);
    }

    /// Returns `true` in training mode.
    pub fn is_training(&self) -> bool {
        self.dropout.is_training()
    }
}

impl<T: Float> FeedForward<T> {
    pub(crate) fn dropout(&self) -> &Dropout<T> {
        &self.dropout
    }

    /// The `(expand, project)` layers.
    pub(crate) fn parts(&self) -> (&Linear<T>, &Linear<T>) {
        (&self.fc, &self.proj)
    }
}

impl<T: Float> Module<T> for FeedForward<T> {
    fn parameters(&self) -> Vec<Var<T>> {
        self.fc.parameters().into_iter().chain(self.proj.parameters()).collect()
    }
}
