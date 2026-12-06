use rust_math::{Float, MathError, Result, Tensor};

use super::functional;
use crate::var::Var;

/// Rotary position embedding (RoPE, Llama's half-split layout) for positions
/// `0..max_positions`. Pair `i` of a head (elements `i` and `i + head_dim/2`) is rotated by
/// `position · theta^(−2i / head_dim)`; the angles are computed in `f64` once. It has no
/// parameters.
#[derive(Debug, Clone)]
pub struct Rope<T: Float> {
    cos: Tensor<T>,
    sin: Tensor<T>,
    head_dim: usize,
}

impl<T: Float> Rope<T> {
    /// Precomputes the tables `[max_positions, head_dim / 2]`.
    ///
    /// # Errors
    /// * [`MathError::InvalidArgument`] if `head_dim` is 0 or odd, or `theta` is not a finite
    ///   number > 1.
    /// * [`MathError::EmptyTensor`] if `max_positions == 0`.
    pub fn new(head_dim: usize, max_positions: usize, theta: f64) -> Result<Self> {
        if head_dim == 0 || !head_dim.is_multiple_of(2) {
            return Err(MathError::InvalidArgument { reason: format!("rope needs an even head dimension > 0, got {head_dim}") });
        }
        if !(theta.is_finite() && theta > 1.0) {
            return Err(MathError::InvalidArgument { reason: format!("rope theta must be a finite number > 1, got {theta}") });
        }
        let half = head_dim / 2;
        let inv_freq: Vec<f64> = (0..half).map(|i| theta.powf(-((2 * i) as f64) / head_dim as f64)).collect();
        let (mut cos, mut sin) = (Vec::with_capacity(max_positions * half), Vec::with_capacity(max_positions * half));
        for pos in 0..max_positions {
            for &f in &inv_freq {
                let (s, c) = (pos as f64 * f).sin_cos();
                cos.push(T::from_f64(c));
                sin.push(T::from_f64(s));
            }
        }
        Ok(Self { cos: Tensor::new([max_positions, half], cos)?, sin: Tensor::new([max_positions, half], sin)?, head_dim })
    }

    /// Rotates `x: [..., t, head_dim]`, whose rows are positions `offset .. offset + t`.
    ///
    /// # Errors
    /// * [`MathError::DimensionMismatch`] if `x` has rank < 2, or its last axis is not
    ///   `head_dim`.
    /// * [`MathError::OutOfBounds`] if `offset + t > max_positions`.
    pub fn forward(&self, x: &Var<T>, offset: usize) -> Result<Var<T>> {
        let dims = x.shape().dims();
        if dims.len() < 2 {
            return Err(MathError::DimensionMismatch { expected: 2, found: dims.len() });
        }
        let (t, hd) = (dims[dims.len() - 2], dims[dims.len() - 1]);
        if hd != self.head_dim {
            return Err(MathError::DimensionMismatch { expected: self.head_dim, found: hd });
        }
        let (cos, sin) = (self.cos.narrow(0, offset, t)?, self.sin.narrow(0, offset, t)?);
        functional::rope(x, &cos, &sin)
    }

    /// Cosines `[max_positions, head_dim / 2]`.
    pub fn cos(&self) -> &Tensor<T> {
        &self.cos
    }

    /// Sines `[max_positions, head_dim / 2]`.
    pub fn sin(&self) -> &Tensor<T> {
        &self.sin
    }

    /// The width of one head.
    pub fn head_dim(&self) -> usize {
        self.head_dim
    }

    /// Number of positions in the tables.
    pub fn max_positions(&self) -> usize {
        self.cos.layout().dims()[0]
    }
}
