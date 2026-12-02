//! Stateless forms of the layers. Parameters are passed explicitly.

use rust_math::{Float, MathError, Result, Rng, Tensor};

use crate::var::Var;

/// `x · w + b` with `x: [..., in]`, `w: [in, out]`, `b: [out]`. Leading axes of `x`
/// are batch axes (rank ≥ 2 required by `matmul`).
///
/// # Errors
/// As [`Var::matmul`] and [`Var::add`].
pub fn linear<T: Float>(x: &Var<T>, w: &Var<T>, b: Option<&Var<T>>) -> Result<Var<T>> {
    let y = x.matmul(w)?;
    match b {
        Some(b) => y.add(b),
        None => Ok(y),
    }
}

/// Layer normalisation over the last axis:
/// `(x − mean) / sqrt(var + eps) · gamma + beta` (population variance).
/// A thin wrapper over the fused [`Var::layer_norm`].
///
/// # Errors
/// * [`MathError::DimensionMismatch`] if `x` is a scalar.
/// * [`MathError::ShapeMismatch`] unless `gamma`/`beta` are vectors of the last-axis length.
pub fn layer_norm<T: Float>(x: &Var<T>, gamma: &Var<T>, beta: &Var<T>, eps: T) -> Result<Var<T>> {
    x.layer_norm(gamma, beta, eps)
}

/// The unfused reference implementation of [`layer_norm`], built from primitive ops
/// (kept for testing the fused kernel).
///
/// # Errors
/// As [`layer_norm`]; `gamma`/`beta` may be anything that broadcasts.
pub fn layer_norm_reference<T: Float>(x: &Var<T>, gamma: &Var<T>, beta: &Var<T>, eps: T) -> Result<Var<T>> {
    let rank = x.value().rank();
    if rank == 0 {
        return Err(MathError::DimensionMismatch { expected: 1, found: 0 });
    }
    let last = rank - 1;
    let centered = x.sub(&x.mean_axis(last, true)?)?;
    let var = centered.mul(&centered)?.mean_axis(last, true)?;
    let eps = Var::constant(Tensor::new([1], vec![eps])?);
    let inv_std = var.add(&eps)?.powf(T::from_f64(-0.5));
    centered.mul(&inv_std)?.mul(gamma)?.add(beta)
}

/// GELU of every element in place (tanh approximation), exactly as [`Var::gelu`] computes
/// it; for code that works on plain slices.
pub fn gelu_slice<T: Float>(x: &mut [T]) {
    crate::ops::gelu_slice(x);
}

/// GELU of one value: [`gelu_slice`] of a one-element slice. Use the slice form for many.
pub fn gelu_scalar<T: Float>(x: T) -> T {
    let mut one = [x];
    crate::ops::gelu_slice(&mut one);
    one[0]
}

/// Inverted dropout: zeroes each element with probability `p` and scales the rest
/// by `1 / (1 − p)`, so the expected value is unchanged. `p == 0` returns `x` itself.
///
/// # Errors
/// [`MathError::InvalidArgument`] unless `0 ≤ p < 1`.
pub fn dropout<T: Float>(x: &Var<T>, p: T, rng: &mut Rng) -> Result<Var<T>> {
    check_probability(p)?;
    if p == T::ZERO {
        return Ok(x.clone());
    }
    let keep = T::ONE - p;
    let scale = T::ONE / keep;
    let shape = x.shape();
    let threshold = keep.to_f64();
    let mask: Vec<T> = (0..shape.num_elements())
        // indexing instead of branching: the outcome is unpredictable by design
        .map(|_| [T::ZERO, scale][usize::from(rng.next_f64() < threshold)])
        .collect();
    x.mul(&Var::constant(Tensor::new(shape, mask)?))
}

pub(crate) fn check_probability<T: Float>(p: T) -> Result<()> {
    if p >= T::ZERO && p < T::ONE {
        Ok(())
    } else {
        Err(MathError::InvalidArgument { reason: format!("dropout probability must be in [0, 1), got {p}") })
    }
}
