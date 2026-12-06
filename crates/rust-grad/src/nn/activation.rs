use rust_math::Float;

use crate::var::Var;

/// Element-wise activation functions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Activation {
    /// `max(x, 0)`.
    Relu,
    /// GELU, tanh approximation (GPT-2).
    Gelu,
    /// Hyperbolic tangent.
    Tanh,
    /// SiLU (swish), `x · σ(x)`.
    Silu,
    /// No-op.
    Identity,
}

impl Activation {
    /// Applies the activation.
    pub fn apply<T: Float>(self, x: &Var<T>) -> Var<T> {
        match self {
            Self::Relu => x.relu(),
            Self::Gelu => x.gelu(),
            Self::Tanh => x.tanh(),
            Self::Silu => x.silu(),
            Self::Identity => x.clone(),
        }
    }
}
