use rust_math::{Float, MathError, Result, Tensor};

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
    moments: Vec<Option<Moments<T>>>,
}

/// First and second moment `(m, v)` of one parameter.
pub type Moments<T> = (Tensor<T>, Tensor<T>);

/// The part of [`AdamW`] that changes during training, for saving and restoring.
#[derive(Debug, Clone, PartialEq)]
pub struct AdamWState<T: Float> {
    /// Number of steps taken.
    pub steps: i32,
    /// Moments per parameter; `None` if the parameter never had a gradient.
    pub moments: Vec<Option<Moments<T>>>,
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

    /// Snapshot of the step count and moments (hyper-parameters are not included).
    pub fn state(&self) -> AdamWState<T> {
        AdamWState { steps: self.t, moments: self.moments.clone() }
    }

    /// Restores a snapshot taken with [`AdamW::state`]. Nothing changes on error.
    ///
    /// # Errors
    /// * [`MathError::InvalidArgument`] if the step count is negative.
    /// * [`MathError::DimensionMismatch`] if the number of parameters differs.
    /// * [`MathError::ShapeMismatch`] if a moment does not have its parameter's shape.
    pub fn load_state(&mut self, state: AdamWState<T>) -> Result<()> {
        if state.steps < 0 {
            return Err(MathError::InvalidArgument { reason: format!("step count must be >= 0, got {}", state.steps) });
        }
        if state.moments.len() != self.params.len() {
            return Err(MathError::DimensionMismatch { expected: self.params.len(), found: state.moments.len() });
        }
        for (p, moments) in self.params.iter().zip(&state.moments) {
            let Some((m, v)) = moments else { continue };
            for t in [m, v] {
                if *t.shape() != p.shape() {
                    return Err(MathError::ShapeMismatch { expected: p.shape(), found: t.shape().clone() });
                }
            }
        }
        self.t = state.steps;
        self.moments = state.moments;
        Ok(())
    }

    /// Number of steps taken so far.
    pub fn steps(&self) -> i32 {
        self.t
    }
}

impl<T: Float> Optimizer<T> for AdamW<T> {
    fn step(&mut self) -> Result<()> {
        self.t += 1;
        let h = AdamHyper::at_step(self.lr, (self.beta1, self.beta2), self.eps, self.weight_decay, self.t);
        for (p, state) in self.params.iter().zip(&mut self.moments) {
            let Some(g) = p.grad() else { continue };
            adam_update(p, &g, state, &h)?;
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

/// Hyper-parameters of one AdamW update, with the bias corrections `c1 = 1 − β₁ᵗ`,
/// `c2 = 1 − β₂ᵗ` of its step (shared by [`AdamW`] and [`super::Muon`]).
pub(crate) struct AdamHyper<T> {
    pub lr: T,
    pub beta1: T,
    pub beta2: T,
    pub eps: T,
    pub weight_decay: T,
    pub c1: T,
    pub c2: T,
}

impl<T: Float> AdamHyper<T> {
    /// The hyper-parameters of step `t` (from 1).
    pub fn at_step(lr: T, (beta1, beta2): (T, T), eps: T, weight_decay: T, t: i32) -> Self {
        let c1 = T::ONE - beta1.powf(T::from_f64(t as f64));
        let c2 = T::ONE - beta2.powf(T::from_f64(t as f64));
        Self { lr, beta1, beta2, eps, weight_decay, c1, c2 }
    }
}

/// One AdamW update of `p` with gradient `g`; `state` holds the moments (zero if `None`).
pub(crate) fn adam_update<T: Float>(p: &Var<T>, g: &Tensor<T>, state: &mut Option<Moments<T>>, h: &AdamHyper<T>) -> Result<()> {
    let (b1, b2, one) = (h.beta1, h.beta2, T::ONE);
    let (m, v) = match state.take() {
        Some((m, v)) => (m, v),
        None => (Tensor::zeros(g.shape().clone())?, Tensor::zeros(g.shape().clone())?),
    };
    let m = m.zip_with(g, |m, g| b1 * m + (one - b1) * g)?;
    let v = v.zip_with(g, |v, g| b2 * v + (one - b2) * g * g)?;
    let step = m.zip_with(&v, |m, v| (m / h.c1) / ((v / h.c2).sqrt() + h.eps))?;
    let value = p.value().clone();
    let decayed = value.scale(one - h.lr * h.weight_decay);
    p.set_value(decayed.sub(&step.scale(h.lr))?)?;
    *state = Some((m, v));
    Ok(())
}
