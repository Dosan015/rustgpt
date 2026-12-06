use rust_math::{Float, MathError, Result, Tensor};

use super::{functional, Module};
use crate::var::Var;

/// RMS normalisation over the last axis with a learnable `weight` (ones), as in Llama:
/// `x / sqrt(mean(x²) + eps) · weight`. No mean is subtracted and there is no shift.
#[derive(Debug, Clone)]
pub struct RmsNorm<T: Float> {
    weight: Var<T>,
    eps: T,
}

impl<T: Float> RmsNorm<T> {
    /// Creates a layer for feature size `dim` with `eps = 1e-5`.
    ///
    /// # Errors
    /// [`MathError::EmptyTensor`] if `dim == 0`.
    pub fn new(dim: usize) -> Result<Self> {
        Ok(Self { weight: Var::param(Tensor::ones([dim])?), eps: T::from_f64(1e-5) })
    }

    /// Normalises `x: [..., dim]`.
    ///
    /// # Errors
    /// [`MathError::DimensionMismatch`] if the last axis of `x` is not `dim`
    /// (or `x` is a scalar).
    pub fn forward(&self, x: &Var<T>) -> Result<Var<T>> {
        let dim = self.weight.value().len();
        let last = x.value().layout().dims().last().copied().unwrap_or(0);
        if last != dim {
            return Err(MathError::DimensionMismatch { expected: dim, found: last });
        }
        functional::rms_norm(x, &self.weight, self.eps)
    }

    /// The scale `[dim]`.
    pub fn weight(&self) -> &Var<T> {
        &self.weight
    }

    /// The `eps` added to the mean square.
    pub fn eps(&self) -> T {
        self.eps
    }
}

impl<T: Float> Module<T> for RmsNorm<T> {
    fn parameters(&self) -> Vec<Var<T>> {
        vec![self.weight.clone()]
    }
}
