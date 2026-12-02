use rust_math::{Float, Result, Tensor};

use super::{check_non_negative, check_unit, zero_all, Optimizer};
use crate::var::Var;

/// Stochastic gradient descent with optional momentum and (L2) weight decay:
///
/// ```text
/// g ← grad + weight_decay · p
/// v ← momentum · v + g          (v = g when momentum = 0)
/// p ← p − lr · v
/// ```
#[derive(Debug)]
pub struct Sgd<T: Float> {
    params: Vec<Var<T>>,
    lr: T,
    momentum: T,
    weight_decay: T,
    velocity: Vec<Option<Tensor<T>>>,
}

impl<T: Float> Sgd<T> {
    /// Creates plain SGD.
    ///
    /// # Errors
    /// [`MathError::InvalidArgument`](rust_math::MathError::InvalidArgument) if `lr` is negative or not finite.
    pub fn new(params: Vec<Var<T>>, lr: T) -> Result<Self> {
        check_non_negative("lr", lr)?;
        let velocity = vec![None; params.len()];
        Ok(Self { params, lr, momentum: T::ZERO, weight_decay: T::ZERO, velocity })
    }

    /// Sets the momentum factor.
    ///
    /// # Errors
    /// [`MathError::InvalidArgument`](rust_math::MathError::InvalidArgument) unless `0 ≤ momentum < 1`.
    pub fn with_momentum(mut self, momentum: T) -> Result<Self> {
        check_unit("momentum", momentum)?;
        self.momentum = momentum;
        Ok(self)
    }

    /// Sets the L2 weight decay.
    ///
    /// # Errors
    /// [`MathError::InvalidArgument`](rust_math::MathError::InvalidArgument) if negative or not finite.
    pub fn with_weight_decay(mut self, weight_decay: T) -> Result<Self> {
        check_non_negative("weight_decay", weight_decay)?;
        self.weight_decay = weight_decay;
        Ok(self)
    }
}

impl<T: Float> Optimizer<T> for Sgd<T> {
    fn step(&mut self) -> Result<()> {
        for (p, v) in self.params.iter().zip(&mut self.velocity) {
            let Some(mut g) = p.grad() else { continue };
            let value = p.value().clone();
            if self.weight_decay != T::ZERO {
                g = g.add(&value.scale(self.weight_decay))?;
            }
            let update = match v.take() {
                Some(prev) if self.momentum != T::ZERO => prev.scale(self.momentum).add(&g)?,
                _ => g,
            };
            p.set_value(value.sub(&update.scale(self.lr))?)?;
            if self.momentum != T::ZERO {
                *v = Some(update);
            }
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
