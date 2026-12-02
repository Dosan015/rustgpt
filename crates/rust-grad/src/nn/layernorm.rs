use rust_math::{Float, MathError, Result, Tensor};

use super::{functional, Module};
use crate::var::Var;

/// Layer normalisation over the last axis with learnable `gamma` (ones) and `beta` (zeros).
#[derive(Debug, Clone)]
pub struct LayerNorm<T: Float> {
    gamma: Var<T>,
    beta: Var<T>,
    eps: T,
}

impl<T: Float> LayerNorm<T> {
    /// Creates a layer for feature size `dim` with `eps = 1e-5`.
    ///
    /// # Errors
    /// [`MathError::EmptyTensor`] if `dim == 0`.
    pub fn new(dim: usize) -> Result<Self> {
        Ok(Self {
            gamma: Var::param(Tensor::ones([dim])?),
            beta: Var::param(Tensor::zeros([dim])?),
            eps: T::from_f64(1e-5),
        })
    }

    /// Normalises `x: [..., dim]`.
    ///
    /// # Errors
    /// [`MathError::DimensionMismatch`] if the last axis of `x` is not `dim`
    /// (or `x` is a scalar).
    pub fn forward(&self, x: &Var<T>) -> Result<Var<T>> {
        let dim = self.gamma.value().len();
        let last = x.value().layout().dims().last().copied().unwrap_or(0);
        if last != dim {
            return Err(MathError::DimensionMismatch { expected: dim, found: last });
        }
        functional::layer_norm(x, &self.gamma, &self.beta, self.eps)
    }

    /// The scale `[dim]`.
    pub fn gamma(&self) -> &Var<T> {
        &self.gamma
    }

    /// The shift `[dim]`.
    pub fn beta(&self) -> &Var<T> {
        &self.beta
    }

    /// The `eps` added to the variance.
    pub fn eps(&self) -> T {
        self.eps
    }
}

impl<T: Float> Module<T> for LayerNorm<T> {
    fn parameters(&self) -> Vec<Var<T>> {
        vec![self.gamma.clone(), self.beta.clone()]
    }
}
