//! Optimisers: update parameters from their accumulated gradients.

mod adamw;
mod sgd;

pub use adamw::AdamW;
pub use sgd::Sgd;

use rust_math::{Float, MathError, Result};

use crate::var::Var;

/// Common optimiser interface.
pub trait Optimizer<T: Float> {
    /// Applies one update to every parameter that has a gradient.
    /// Parameters without a gradient are left untouched.
    ///
    /// # Errors
    /// Shape errors if a gradient does not match its parameter.
    fn step(&mut self) -> Result<()>;

    /// Clears the gradients of all managed parameters.
    fn zero_grad(&self);

    /// Current learning rate.
    fn learning_rate(&self) -> T;

    /// Changes the learning rate (e.g. for a schedule).
    ///
    /// # Errors
    /// [`MathError::InvalidArgument`] if `lr` is negative or not finite.
    fn set_learning_rate(&mut self, lr: T) -> Result<()>;
}

fn zero_all<T: Float>(params: &[Var<T>]) {
    for p in params {
        p.zero_grad();
    }
}

pub(crate) fn check_non_negative<T: Float>(name: &str, x: T) -> Result<()> {
    if x.to_f64().is_finite() && x >= T::ZERO {
        Ok(())
    } else {
        Err(MathError::InvalidArgument { reason: format!("{name} must be finite and >= 0, got {x}") })
    }
}

pub(crate) fn check_unit<T: Float>(name: &str, x: T) -> Result<()> {
    if x >= T::ZERO && x < T::ONE {
        Ok(())
    } else {
        Err(MathError::InvalidArgument { reason: format!("{name} must be in [0, 1), got {x}") })
    }
}
