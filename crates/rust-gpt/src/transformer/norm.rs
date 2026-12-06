use rust_grad::nn::{LayerNorm, Module, RmsNorm};
use rust_grad::Var;
use rust_math::Float;

use crate::model::{Architecture, GptConfig};
use crate::Result;

/// The normalisation layer of an architecture: LayerNorm (GPT-2) or RMSNorm (Llama).
#[derive(Debug)]
pub enum Norm<T: Float> {
    /// GPT-2.
    Layer(LayerNorm<T>),
    /// Llama.
    Rms(RmsNorm<T>),
}

impl<T: Float> Norm<T> {
    /// The norm of `config.arch` over `config.n_embd` features.
    ///
    /// # Errors
    /// [`Error::Config`](crate::Error::Config) for an invalid configuration.
    pub fn new(config: &GptConfig) -> Result<Self> {
        config.validate()?;
        Ok(match config.arch {
            Architecture::Gpt2 => Self::Layer(LayerNorm::new(config.n_embd)?),
            Architecture::Llama => Self::Rms(RmsNorm::new(config.n_embd)?),
        })
    }

    /// Normalises `x: [..., D]`.
    ///
    /// # Errors
    /// [`Error::Math`](crate::Error::Math) if the last axis of `x` is not `D`.
    pub fn forward(&self, x: &Var<T>) -> Result<Var<T>> {
        Ok(match self {
            Self::Layer(n) => n.forward(x)?,
            Self::Rms(n) => n.forward(x)?,
        })
    }
}

impl<T: Float> Module<T> for Norm<T> {
    fn parameters(&self) -> Vec<Var<T>> {
        match self {
            Self::Layer(n) => n.parameters(),
            Self::Rms(n) => n.parameters(),
        }
    }
}
