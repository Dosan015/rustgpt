use rust_math::{Float, MathError, Result, Tensor};

use super::adamw::{adam_update, AdamHyper};
use super::{check_non_negative, check_unit, zero_all, Moments, Optimizer};
use crate::var::Var;

/// Coefficients `(a, b, c)` of the quintic Newton–Schulz iteration
/// `X ← a·X + (b·A + c·A²)·X` with `A = X·Xᵀ` (Keller Jordan's Muon): five steps take every
/// singular value of a normalised matrix into roughly `[0.7, 1.2]`.
pub const NS_COEFFICIENTS: (f64, f64, f64) = (3.4445, -4.7750, 2.0315);

/// Iterations of [`newton_schulz`] used by [`Muon`] by default.
pub const NS_STEPS: usize = 5;

/// Added to the Frobenius norm before [`newton_schulz`] divides by it.
pub const NS_EPS: f64 = 1e-7;

/// Approximately orthogonalises the matrix `g` (`U·Vᵀ` of its SVD `U·Σ·Vᵀ`): divides it by
/// its Frobenius norm (summed in `f64`) plus [`NS_EPS`], then runs `steps` iterations with
/// [`NS_COEFFICIENTS`]. A tall matrix (`rows > cols`) iterates on `A = Xᵀ·X` and
/// `X ← a·X + X·(b·A + c·A²)`, which equals iterating on its transpose.
///
/// # Errors
/// [`MathError::DimensionMismatch`] (`expected: 2`) if `g` is not a matrix.
pub fn newton_schulz<T: Float>(g: &Tensor<T>, steps: usize) -> Result<Tensor<T>> {
    let dims = g.shape().dims();
    if dims.len() != 2 {
        return Err(MathError::DimensionMismatch { expected: 2, found: dims.len() });
    }
    let tall = dims[0] > dims[1];
    let norm = g.iter().map(|&x| x.to_f64() * x.to_f64()).sum::<f64>().sqrt();
    let mut x = g.scale(T::from_f64(1.0 / (norm + NS_EPS)));
    let (a, b, c) = NS_COEFFICIENTS;
    let (a, b, c) = (T::from_f64(a), T::from_f64(b), T::from_f64(c));
    for _ in 0..steps {
        let gram = if tall { x.matmul_tn(&x)? } else { x.matmul_nt(&x)? };
        let poly = gram.matmul(&gram)?.zip_with(&gram, |aa, g| c * aa + b * g)?;
        let product = if tall { x.matmul(&poly)? } else { poly.matmul(&x)? };
        x = product.zip_with(&x, |p, x| p + a * x)?;
    }
    Ok(x)
}

/// The factor `0.2 · √max(rows, cols)` that gives an orthogonalised update the RMS of a
/// typical AdamW update (Moonshot AI, "Muon is Scalable for LLM Training"), so that Muon
/// and AdamW parameters share one learning rate and weight decay.
pub fn muon_scale(rows: usize, cols: usize) -> f64 {
    0.2 * (rows.max(cols) as f64).sqrt()
}

/// Muon for the hidden weight matrices, AdamW for every other parameter.
///
/// A Muon parameter `W` (`rows × cols`) with gradient `G` and momentum buffer `M`:
///
/// ```text
/// M ← μ·M + G
/// U = G + μ·M  (Nesterov; U = M without)
/// W ← W·(1 − lr·weight_decay) − lr·muon_scale(rows, cols)·newton_schulz(U)
/// ```
///
/// The other parameters take [`super::AdamW`]'s update with the same `lr` and
/// `weight_decay`. Defaults: `μ = 0.95`, Nesterov, [`NS_STEPS`] iterations, and AdamW's
/// `β = (0.9, 0.999)`, `ε = 1e-8`, `weight_decay = 0.01`.
#[derive(Debug)]
pub struct Muon<T: Float> {
    params: Vec<Var<T>>,
    orthogonal: Vec<bool>,
    lr: T,
    momentum: T,
    nesterov: bool,
    ns_steps: usize,
    beta1: T,
    beta2: T,
    eps: T,
    weight_decay: T,
    t: i32,
    buffers: Vec<Option<Tensor<T>>>,
    moments: Vec<Option<Moments<T>>>,
}

/// The part of [`Muon`] that changes during training, for saving and restoring. Both lists
/// have one entry per parameter: `momentum` is `None` for AdamW parameters, `moments` for
/// Muon parameters, and both for a parameter that never had a gradient.
#[derive(Debug, Clone, PartialEq)]
pub struct MuonState<T: Float> {
    /// Number of steps taken.
    pub steps: i32,
    /// Momentum buffers of the Muon parameters.
    pub momentum: Vec<Option<Tensor<T>>>,
    /// AdamW moments of the other parameters.
    pub moments: Vec<Option<Moments<T>>>,
}

impl<T: Float> Muon<T> {
    /// Creates Muon with the default hyper-parameters and learning rate `lr`;
    /// `orthogonal[i]` says whether `params[i]` takes the Muon update (it must be a matrix).
    ///
    /// # Errors
    /// * [`MathError::InvalidArgument`] if `lr` is negative or not finite, or an orthogonal
    ///   parameter is not a matrix.
    /// * [`MathError::DimensionMismatch`] if `orthogonal` and `params` differ in length.
    pub fn new(params: Vec<Var<T>>, orthogonal: Vec<bool>, lr: T) -> Result<Self> {
        check_non_negative("lr", lr)?;
        if orthogonal.len() != params.len() {
            return Err(MathError::DimensionMismatch { expected: params.len(), found: orthogonal.len() });
        }
        if let Some(i) = (0..params.len()).find(|&i| orthogonal[i] && params[i].shape().rank() != 2) {
            return Err(MathError::InvalidArgument { reason: format!("Muon parameter {i} has shape {}, not a matrix", params[i].shape()) });
        }
        let n = params.len();
        Ok(Self {
            params,
            orthogonal,
            lr,
            momentum: T::from_f64(0.95),
            nesterov: true,
            ns_steps: NS_STEPS,
            beta1: T::from_f64(0.9),
            beta2: T::from_f64(0.999),
            eps: T::from_f64(1e-8),
            weight_decay: T::from_f64(0.01),
            t: 0,
            buffers: vec![None; n],
            moments: vec![None; n],
        })
    }

    /// Sets the momentum `μ`.
    ///
    /// # Errors
    /// [`MathError::InvalidArgument`] unless `μ` is in `[0, 1)`.
    pub fn with_momentum(mut self, momentum: T) -> Result<Self> {
        check_unit("momentum", momentum)?;
        self.momentum = momentum;
        Ok(self)
    }

    /// Uses Nesterov momentum (the default) or plain momentum.
    pub fn with_nesterov(mut self, nesterov: bool) -> Self {
        self.nesterov = nesterov;
        self
    }

    /// Sets the number of Newton–Schulz iterations.
    ///
    /// # Errors
    /// [`MathError::InvalidArgument`] if `steps` is 0.
    pub fn with_ns_steps(mut self, steps: usize) -> Result<Self> {
        if steps == 0 {
            return Err(MathError::InvalidArgument { reason: "Newton–Schulz needs at least one step".into() });
        }
        self.ns_steps = steps;
        Ok(self)
    }

    /// Sets AdamW's `(β₁, β₂)`.
    ///
    /// # Errors
    /// [`MathError::InvalidArgument`] unless both are in `[0, 1)`.
    pub fn with_betas(mut self, beta1: T, beta2: T) -> Result<Self> {
        check_unit("beta1", beta1)?;
        check_unit("beta2", beta2)?;
        (self.beta1, self.beta2) = (beta1, beta2);
        Ok(self)
    }

    /// Sets AdamW's `ε`.
    ///
    /// # Errors
    /// [`MathError::InvalidArgument`] if negative or not finite.
    pub fn with_eps(mut self, eps: T) -> Result<Self> {
        check_non_negative("eps", eps)?;
        self.eps = eps;
        Ok(self)
    }

    /// Sets the decoupled weight decay of all parameters.
    ///
    /// # Errors
    /// [`MathError::InvalidArgument`] if negative or not finite.
    pub fn with_weight_decay(mut self, weight_decay: T) -> Result<Self> {
        check_non_negative("weight_decay", weight_decay)?;
        self.weight_decay = weight_decay;
        Ok(self)
    }

    /// Which parameters take the Muon update.
    pub fn orthogonal(&self) -> &[bool] {
        &self.orthogonal
    }

    /// Number of steps taken so far.
    pub fn steps(&self) -> i32 {
        self.t
    }

    /// Snapshot of the step count, momentum buffers and moments.
    pub fn state(&self) -> MuonState<T> {
        MuonState { steps: self.t, momentum: self.buffers.clone(), moments: self.moments.clone() }
    }

    /// Restores a snapshot taken with [`Muon::state`]. Nothing changes on error.
    ///
    /// # Errors
    /// * [`MathError::InvalidArgument`] if the step count is negative, or a buffer is given
    ///   for a parameter of the other kind.
    /// * [`MathError::DimensionMismatch`] if the number of parameters differs.
    /// * [`MathError::ShapeMismatch`] if a buffer does not have its parameter's shape.
    pub fn load_state(&mut self, state: MuonState<T>) -> Result<()> {
        if state.steps < 0 {
            return Err(MathError::InvalidArgument { reason: format!("step count must be >= 0, got {}", state.steps) });
        }
        for len in [state.momentum.len(), state.moments.len()] {
            if len != self.params.len() {
                return Err(MathError::DimensionMismatch { expected: self.params.len(), found: len });
            }
        }
        for (i, p) in self.params.iter().enumerate() {
            let (buffer, moments) = (&state.momentum[i], &state.moments[i]);
            if (self.orthogonal[i] && moments.is_some()) || (!self.orthogonal[i] && buffer.is_some()) {
                return Err(MathError::InvalidArgument { reason: format!("parameter {i} has a state of the other optimiser") });
            }
            let tensors = buffer.iter().chain(moments.iter().flat_map(|(m, v)| [m, v]));
            for t in tensors {
                if *t.shape() != p.shape() {
                    return Err(MathError::ShapeMismatch { expected: p.shape(), found: t.shape().clone() });
                }
            }
        }
        self.t = state.steps;
        self.buffers = state.momentum;
        self.moments = state.moments;
        Ok(())
    }

    fn muon_update(&self, p: &Var<T>, g: &Tensor<T>, buffer: &mut Option<Tensor<T>>) -> Result<()> {
        let mu = self.momentum;
        let m = match buffer.take() {
            Some(m) => m.zip_with(g, |m, g| mu * m + g)?,
            None => g.clone(),
        };
        let u = if self.nesterov { g.zip_with(&m, |g, m| g + mu * m)? } else { m.clone() };
        let o = newton_schulz(&u, self.ns_steps)?;
        let dims = g.shape().dims();
        let rate = self.lr * T::from_f64(muon_scale(dims[0], dims[1]));
        let decayed = p.value().scale(T::ONE - self.lr * self.weight_decay);
        p.set_value(decayed.sub(&o.scale(rate))?)?;
        *buffer = Some(m);
        Ok(())
    }
}

impl<T: Float> Optimizer<T> for Muon<T> {
    fn step(&mut self) -> Result<()> {
        self.t += 1;
        let h = AdamHyper::at_step(self.lr, (self.beta1, self.beta2), self.eps, self.weight_decay, self.t);
        for i in 0..self.params.len() {
            let Some(g) = self.params[i].grad() else { continue };
            if self.orthogonal[i] {
                let mut buffer = self.buffers[i].take();
                let result = self.muon_update(&self.params[i], &g, &mut buffer);
                self.buffers[i] = buffer;
                result?;
            } else {
                adam_update(&self.params[i], &g, &mut self.moments[i], &h)?;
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
