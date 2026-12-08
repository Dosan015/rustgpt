use rust_math::{Float, Result, Rng, Tensor};

use super::{functional, Module};
use crate::var::Var;

/// Fully connected layer `y = x · W + b` with `W: [in, out]`, `b: [out]`.
///
/// `W` is Xavier-uniform initialised, `b` starts at zero.
#[derive(Debug, Clone)]
pub struct Linear<T: Float> {
    weight: Var<T>,
    bias: Option<Var<T>>,
}

impl<T: Float> Linear<T> {
    /// Creates a layer mapping `in_features` to `out_features`.
    ///
    /// # Errors
    /// [`MathError::EmptyTensor`](rust_math::MathError::EmptyTensor) if a size is 0.
    pub fn new(in_features: usize, out_features: usize, bias: bool, rng: &mut Rng) -> Result<Self> {
        let weight = Var::param(Tensor::xavier_uniform([in_features, out_features], in_features, out_features, rng)?);
        let bias = if bias { Some(Var::param(Tensor::zeros([out_features])?)) } else { None };
        Ok(Self { weight, bias })
    }

    /// Like [`Linear::new`], but the weight is drawn from `N(0, std²)` (GPT-2/Llama
    /// initialisation; `new` uses Xavier). The bias, if any, starts at zero.
    ///
    /// # Errors
    /// [`MathError::EmptyTensor`](rust_math::MathError::EmptyTensor) if a size is 0;
    /// [`MathError::InvalidArgument`](rust_math::MathError::InvalidArgument) if `std` is negative or not finite.
    pub fn normal(in_features: usize, out_features: usize, bias: bool, std: T, rng: &mut Rng) -> Result<Self> {
        let weight = Var::param(Tensor::randn([in_features, out_features], T::ZERO, std, rng)?);
        let bias = if bias { Some(Var::param(Tensor::zeros([out_features])?)) } else { None };
        Ok(Self { weight, bias })
    }

    /// Applies the layer to `x: [..., in]` (rank ≥ 2), giving `[..., out]`.
    ///
    /// # Errors
    /// As [`functional::linear`].
    pub fn forward(&self, x: &Var<T>) -> Result<Var<T>> {
        functional::linear(x, &self.weight, self.bias.as_ref())
    }

    /// The weight `[in, out]`.
    pub fn weight(&self) -> &Var<T> {
        &self.weight
    }

    /// The bias `[out]`, if any.
    pub fn bias(&self) -> Option<&Var<T>> {
        self.bias.as_ref()
    }
}

impl<T: Float> Module<T> for Linear<T> {
    fn parameters(&self) -> Vec<Var<T>> {
        std::iter::once(self.weight.clone()).chain(self.bias.clone()).collect()
    }
}
