//! Neural-network building blocks.
//!
//! Every layer exists twice: as a struct that owns its parameters (implementing
//! [`Module`]) and as a function in [`functional`] that takes them explicitly.
//! The functions are what [`gradcheck`](fn@crate::gradcheck) tests.

mod activation;
mod dropout;
mod embedding;
pub mod functional;
mod layernorm;
mod linear;
mod rmsnorm;
mod rope;

pub use activation::Activation;
pub use dropout::Dropout;
pub use embedding::Embedding;
pub use layernorm::LayerNorm;
pub use linear::Linear;
pub use rmsnorm::RmsNorm;
pub use rope::Rope;

use rust_math::{Float, Tensor};

use crate::var::Var;

/// Something with trainable parameters.
pub trait Module<T: Float> {
    /// Returns handles to every trainable parameter (shared with the module).
    fn parameters(&self) -> Vec<Var<T>>;

    /// Total number of trainable scalars.
    fn num_parameters(&self) -> usize {
        self.parameters().iter().map(|p| p.value().len()).sum()
    }

    /// Clears the gradient of every parameter.
    fn zero_grad(&self) {
        for p in self.parameters() {
            p.zero_grad();
        }
    }
}

/// Causal attention mask `[t, t]`: 1 where key position `j > i` (the future), else 0.
/// Use with [`Var::masked_fill`] and `-inf` before a softmax.
///
/// # Errors
/// [`MathError::EmptyTensor`](rust_math::MathError::EmptyTensor) if `t == 0`.
pub fn causal_mask<T: Float>(t: usize) -> rust_math::Result<Tensor<T>> {
    let data = (0..t * t).map(|k| if k % t > k / t { T::ONE } else { T::ZERO }).collect();
    Tensor::new([t, t], data)
}
