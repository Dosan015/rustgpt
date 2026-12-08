use rust_grad::nn::{Dropout, Linear, Module};
use rust_grad::Var;
use rust_math::{Float, Rng};

use crate::model::{Architecture, GptConfig, INIT_STD};
use crate::Result;

/// Position-wise MLP with hidden width `H` = [`GptConfig::ffn_hidden`]:
///
/// ```text
/// GPT-2:  Linear(D, 4D) → GELU → Linear(4D, D) → Dropout
/// Llama:  Linear(H, D)(SiLU(gate(x)) ⊙ up(x)) → Dropout    (gate, up: D → H, no biases)
/// ```
#[derive(Debug)]
pub struct FeedForward<T: Float> {
    /// Llama's gate projection; `None` for GPT-2.
    gate: Option<Linear<T>>,
    /// GPT-2's expansion, Llama's up projection.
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
        let (d, h) = (config.n_embd, config.ffn_hidden());
        if config.arch == Architecture::Llama {
            let std = T::from_f64(INIT_STD);
            return Ok(Self {
                gate: Some(Linear::normal(d, h, false, std, rng)?),
                fc: Linear::normal(d, h, false, std, rng)?,
                proj: Linear::normal(h, d, false, T::from_f64(config.residual_init_std()), rng)?,
                dropout: Dropout::new(T::from_f64(config.dropout), rng.next_u64())?,
            });
        }
        Ok(Self {
            gate: None,
            fc: Linear::new(d, h, true, rng)?,
            proj: Linear::new(h, d, true, rng)?,
            dropout: Dropout::new(T::from_f64(config.dropout), rng.next_u64())?,
        })
    }

    /// Applies the MLP to `x: [..., D]`.
    ///
    /// # Errors
    /// [`Error::Math`](crate::Error::Math) if the last axis of `x` is not `D`.
    pub fn forward(&self, x: &Var<T>) -> Result<Var<T>> {
        let h = match &self.gate {
            None => self.fc.forward(x)?.gelu(),
            Some(gate) => gate.forward(x)?.silu().mul(&self.fc.forward(x)?)?,
        };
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

    /// The `(gate, expand or up, project)` layers.
    pub(crate) fn parts(&self) -> (Option<&Linear<T>>, &Linear<T>, &Linear<T>) {
        (self.gate.as_ref(), &self.fc, &self.proj)
    }
}

impl<T: Float> Module<T> for FeedForward<T> {
    fn parameters(&self) -> Vec<Var<T>> {
        let gate = self.gate.iter().flat_map(Module::parameters);
        gate.chain(self.fc.parameters()).chain(self.proj.parameters()).collect()
    }
}
