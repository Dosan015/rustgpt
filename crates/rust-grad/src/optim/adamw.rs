use rust_math::{Float, Result, Tensor};

use super::{check_non_negative, check_unit, zero_all, Optimizer};
use crate::var::Var;

/// Adam with decoupled weight decay (Loshchilov & Hutter):
///
/// ```text
/// m ← β₁·m + (1 − β₁)·g          m̂ = m / (1 − β₁ᵗ)
/// v ← β₂·v + (1 − β₂)·g²         v̂ = v / (1 − β₂ᵗ)
/// p ← p − lr · (m̂ / (√v̂ + ε) + weight_decay · p)
/// ```
///
/// With `weight_decay = 0` this is plain Adam.
/// Defaults: `lr = 1e-3`, `β = (0.9, 0.999)`, `ε = 1e-8`, `weight_decay = 0.01`.
#[derive(Debug)]
pub struct AdamW<T: Float> {
    params: Vec<Var<T>>,
    lr: T,
    beta1: T,
    beta2: T,
    eps: T,
    weight_decay: T,
    t: i32,
    moments: Vec<Option<(Tensor<T>, Tensor<T>)>>,
}

impl<T: Float> AdamW<T> {
    /// Creates AdamW with the default hyper-parameters and learning rate `lr`.
    ///
    /// # Errors
    /// [`MathError::InvalidArgument`](rust_math::MathError::InvalidArgument) if `lr` is negative or not finite.
    pub fn new(params: Vec<Var<T>>, lr: T) -> Result<Self> {
        check_non_negative("lr", lr)?;
        let moments = vec![None; params.len()];
        Ok(Self {
            params,
            lr,
            beta1: T::from_f64(0.9),
            beta2: T::from_f64(0.999),
            eps: T::from_f64(1e-8),
            weight_decay: T::from_f64(0.01),
            t: 0,
            moments,
        })
    }

    /// Sets `(β₁, β₂)`.
    ///
    /// # Errors
    /// [`MathError::InvalidArgument`](rust_math::MathError::InvalidArgument) unless both are in `[0, 1)`.
    pub fn with_betas(mut self, beta1: T, beta2: T) -> Result<Self> {
        check_unit("beta1", beta1)?;
        check_unit("beta2", beta2)?;
        (self.beta1, self.beta2) = (beta1, beta2);
        Ok(self)
    }

    /// Sets `ε`.
    ///
    /// # Errors
    /// [`MathError::InvalidArgument`](rust_math::MathError::InvalidArgument) if negative or not finite.
    pub fn with_eps(mut self, eps: T) -> Result<Self> {
        check_non_negative("eps", eps)?;
        self.eps = eps;
        Ok(self)
    }

    /// Sets the decoupled weight decay.
    ///
    /// # Errors
    /// [`MathError::InvalidArgument`](rust_math::MathError::InvalidArgument) if negative or not finite.
    pub fn with_weight_decay(mut self, weight_decay: T) -> Result<Self> {
        check_non_negative("weight_decay", weight_decay)?;
        self.weight_decay = weight_decay;
        Ok(self)
    }

    /// Number of steps taken so far.
    pub fn steps(&self) -> i32 {
        self.t
    }
}

impl<T: Float> Optimizer<T> for AdamW<T> {
    fn step(&mut self) -> Result<()> {
        self.t += 1;
        let (b1, b2, one) = (self.beta1, self.beta2, T::ONE);
        let c1 = one - b1.powf(T::from_f64(self.t as f64));
        let c2 = one - b2.powf(T::from_f64(self.t as f64));
        for (p, state) in self.params.iter().zip(&mut self.moments) {
            let Some(g) = p.grad() else { continue };
            let (m, v) = match state.take() {
                Some((m, v)) => (m, v),
                None => (Tensor::zeros(g.shape().clone())?, Tensor::zeros(g.shape().clone())?),
            };
            let m = m.zip_with(&g, |m, g| b1 * m + (one - b1) * g)?;
            let v = v.zip_with(&g, |v, g| b2 * v + (one - b2) * g * g)?;
            let step = m.zip_with(&v, |m, v| (m / c1) / ((v / c2).sqrt() + self.eps))?;
            let value = p.value().clone();
            let decayed = value.scale(one - self.lr * self.weight_decay);
            p.set_value(decayed.sub(&step.scale(self.lr))?)?;
            *state = Some((m, v));
        }
        Ok(())
    }

    fn zero_grad(&self) {
        zero_all(&self.params);
    }

    fn learning_rate(&self) -> T {
        self.lr
    }

    fn set_learning_rate(&mut self, lr: T) -> Result<()> {
        check_non_negative("lr", lr)?;
        self.lr = lr;
        Ok(())
    }
}
