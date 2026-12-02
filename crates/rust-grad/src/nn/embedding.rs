use rust_math::{Float, Result, Rng, Tensor};

use super::Module;
use crate::var::Var;

/// Lookup table `[vocab, dim]`: token id → vector. Initialised from `N(0, 0.02²)` as in GPT-2.
#[derive(Debug, Clone)]
pub struct Embedding<T: Float> {
    weight: Var<T>,
}

impl<T: Float> Embedding<T> {
    /// Creates a table for `vocab` ids of `dim` features each.
    ///
    /// # Errors
    /// [`MathError::EmptyTensor`](rust_math::MathError::EmptyTensor) if a size is 0.
    pub fn new(vocab: usize, dim: usize, rng: &mut Rng) -> Result<Self> {
        let weight = Var::param(Tensor::randn([vocab, dim], T::ZERO, T::from_f64(0.02), rng)?);
        Ok(Self { weight })
    }

    /// Looks up `ids`, giving `[ids.len(), dim]`. Reshape to `[B, T, dim]` for batches.
    ///
    /// # Errors
    /// As [`Var::index_select`] (empty ids, id `>= vocab`).
    pub fn forward(&self, ids: &[usize]) -> Result<Var<T>> {
        self.weight.index_select(ids)
    }

    /// The table `[vocab, dim]`.
    pub fn weight(&self) -> &Var<T> {
        &self.weight
    }
}

impl<T: Float> Module<T> for Embedding<T> {
    fn parameters(&self) -> Vec<Var<T>> {
        vec![self.weight.clone()]
    }
}
