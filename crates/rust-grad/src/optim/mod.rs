//! Optimisers: update parameters from their accumulated gradients.

mod adamw;
mod muon;
mod sgd;

pub use adamw::{AdamW, AdamWState, Moments};
pub use muon::{muon_scale, newton_schulz, Muon, MuonState, NS_COEFFICIENTS, NS_EPS, NS_STEPS};
pub use sgd::Sgd;

use rust_math::{Float, MathError, Result};

use crate::var::Var;

/// The saved state of an [`AdamW`] or a [`Muon`] optimiser.
#[derive(Debug, Clone, PartialEq)]
pub enum OptimizerState<T: Float> {
    /// [`AdamW::state`].
    AdamW(AdamWState<T>),
    /// [`Muon::state`].
    Muon(MuonState<T>),
}

impl<T: Float> OptimizerState<T> {
    /// Number of steps taken.
    pub fn steps(&self) -> i32 {
        match self {
            Self::AdamW(s) => s.steps,
            Self::Muon(s) => s.steps,
        }
    }
}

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

/// Scales all gradients so their global L2 norm is at most `max_norm`, and returns
/// the norm **before** clipping. Parameters without a gradient are ignored.
/// Prevents a single bad batch from blowing up training.
///
/// # Errors
/// [`MathError::InvalidArgument`] if `max_norm` is negative or not finite, or if a gradient
/// holds NaN or ±∞ (the norm is not finite); the gradients are then left as they are.
pub fn clip_grad_norm<T: Float>(params: &[Var<T>], max_norm: T) -> Result<T> {
    check_non_negative("max_norm", max_norm)?;
    let total: f64 = params
        .iter()
        .filter_map(Var::grad)
        .map(|g| g.iter().map(|&x| x.to_f64() * x.to_f64()).sum::<f64>())
        .sum::<f64>()
        .sqrt();
    if !total.is_finite() {
        return Err(MathError::InvalidArgument { reason: format!("clip_grad_norm: the gradient norm is {total}") });
    }
    let max = max_norm.to_f64();
    if total > max {
        let scale = T::from_f64(max / (total + 1e-12));
        for p in params {
            if let Some(g) = p.grad() {
                p.set_grad(Some(g.scale(scale)))?;
            }
        }
    }
    Ok(T::from_f64(total))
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
