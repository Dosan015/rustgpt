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

/// RMS normalisation over the last axis: `x / sqrt(mean(x²) + eps) · weight`.
/// A thin wrapper over the fused [`Var::rms_norm`].
///
/// # Errors
/// * [`MathError::DimensionMismatch`] if `x` is a scalar.
/// * [`MathError::ShapeMismatch`] unless `weight` is a vector of the last-axis length.
pub fn rms_norm<T: Float>(x: &Var<T>, weight: &Var<T>, eps: T) -> Result<Var<T>> {
    x.rms_norm(weight, eps)
}

/// [`rms_norm`] of every `weight.len()` consecutive values of `x` into `out`, with the
/// same arithmetic as [`Var::rms_norm`]; for code that works on plain slices.
///
/// # Errors
/// [`MathError::DimensionMismatch`] if `weight` is empty, `out.len() != x.len()`, or
/// `x.len()` is not a multiple of `weight.len()`.
pub fn rms_norm_slice<T: Float>(x: &[T], weight: &[T], eps: T, out: &mut [T]) -> Result<()> {
    let d = weight.len();
    if d == 0 || out.len() != x.len() || !x.len().is_multiple_of(d) {
        return Err(MathError::DimensionMismatch { expected: d.max(1), found: x.len() });
    }
    for (row, o) in x.chunks_exact(d).zip(out.chunks_exact_mut(d)) {
        let rstd = crate::ops::rms_rstd(row, eps.to_f64());
        for ((o, &v), &w) in o.iter_mut().zip(row).zip(weight) {
            *o = T::from_f64(v.to_f64() * rstd * w.to_f64());
        }
    }
    Ok(())
}

/// SiLU of every element in place, exactly as [`Var::silu`] computes it; for code that
/// works on plain slices.
pub fn silu_slice<T: Float>(x: &mut [T]) {
    crate::ops::silu_slice(x);
}

/// Causal attention softmax: [`Var::causal_softmax`] of scores `x: [..., t, t]` scaled by `scale`.
///
/// # Errors
/// As [`Var::causal_softmax`].
pub fn causal_softmax<T: Float>(x: &Var<T>, scale: T) -> Result<Var<T>> {
    x.causal_softmax(scale)
}

/// SwiGLU gate: [`Var::swiglu`], `silu(gate) · up`.
///
/// # Errors
/// As [`Var::swiglu`].
pub fn swiglu<T: Float>(gate: &Var<T>, up: &Var<T>) -> Result<Var<T>> {
    gate.swiglu(up)
}

/// Rotary position embedding: [`Var::rope`] of `x: [..., t, head_dim]` with tables
/// `cos`, `sin`: `[t, head_dim / 2]`.
///
/// # Errors
/// As [`Var::rope`].
pub fn rope<T: Float>(x: &Var<T>, cos: &Tensor<T>, sin: &Tensor<T>) -> Result<Var<T>> {
    x.rope(cos, sin)
}

/// [`rope`] on a slice in place: `x` holds rows of `2 · cos.len()` values (all heads of
/// one position) and `cos`, `sin` are that position's angles (`head_dim / 2` each). The
/// arithmetic equals [`Var::rope`].
///
/// # Errors
/// [`MathError::DimensionMismatch`] if `cos` is empty, `sin.len() != cos.len()`, or
/// `x.len()` is not a multiple of `2 · cos.len()`.
pub fn rope_slice<T: Float>(x: &mut [T], cos: &[T], sin: &[T]) -> Result<()> {
    let half = cos.len();
    if half == 0 || sin.len() != half || !x.len().is_multiple_of(2 * half) {
        return Err(MathError::DimensionMismatch { expected: 2 * half.max(1), found: x.len() });
    }
    // every row is one head at the same position: rotate each with the one table row
    for head in x.chunks_exact_mut(2 * half) {
        crate::ops::rotate_half_split(head, cos, sin, half, false);
    }
    Ok(())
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
