use std::cell::{Cell, RefCell};

use rust_math::{Float, Result, Rng, RngState};

use super::{functional, Module};
use crate::var::Var;

/// Dropout layer with its own seeded RNG and a train/eval switch (training by default).
#[derive(Debug)]
pub struct Dropout<T: Float> {
    p: T,
    training: Cell<bool>,
    rng: RefCell<Rng>,
}

impl<T: Float> Dropout<T> {
    /// Creates a dropout layer with drop probability `p`.
    ///
    /// # Errors
    /// [`MathError::InvalidArgument`](rust_math::MathError::InvalidArgument) unless `0 ≤ p < 1`.
    pub fn new(p: T, seed: u64) -> Result<Self> {
        functional::check_probability(p)?;
        Ok(Self { p, training: Cell::new(true), rng: RefCell::new(Rng::new(seed)) })
    }

    /// Switches between training (drop) and evaluation (identity) mode.
    pub fn set_training(&self, training: bool) {
        self.training.set(training);
    }

    /// Returns `true` in training mode.
    pub fn is_training(&self) -> bool {
        self.training.get()
    }

    /// Snapshot of the layer's random generator.
    pub fn rng_state(&self) -> RngState {
        self.rng.borrow().state()
    }

    /// Restores a snapshot taken with [`Dropout::rng_state`].
    ///
    /// # Errors
    /// [`MathError::InvalidArgument`](rust_math::MathError::InvalidArgument) for an invalid state.
    pub fn set_rng_state(&self, state: RngState) -> Result<()> {
        *self.rng.borrow_mut() = Rng::from_state(state)?;
        Ok(())
    }

    /// Applies dropout in training mode; returns `x` unchanged in evaluation mode.
    ///
    /// # Errors
    /// Never in practice (the probability was validated in `new`).
    pub fn forward(&self, x: &Var<T>) -> Result<Var<T>> {
        if !self.is_training() {
            return Ok(x.clone());
        }
        functional::dropout(x, self.p, &mut self.rng.borrow_mut())
    }
}

impl<T: Float> Module<T> for Dropout<T> {
    fn parameters(&self) -> Vec<Var<T>> {
        Vec::new()
    }
}
