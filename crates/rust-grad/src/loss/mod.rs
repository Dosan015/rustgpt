//! Loss functions. Each returns a scalar `Var` ready for `backward()`.

use rust_math::{Float, MathError, Result};

use crate::var::Var;

/// Mean cross-entropy between `logits: [n, classes]` and integer class `targets` (length `n`):
/// `−mean(log_softmax(logits)[r, targets[r]])`. For sequence models reshape
/// `[B, T, V]` logits to `[B·T, V]` first.
///
/// # Errors
/// * [`MathError::DimensionMismatch`] if `logits` is not rank 2 or `targets.len() != n`.
/// * [`MathError::OutOfBounds`] if a target is `>= classes`.
pub fn cross_entropy<T: Float>(logits: &Var<T>, targets: &[usize]) -> Result<Var<T>> {
    Ok(logits.log_softmax(1)?.pick(targets)?.mean()?.neg())
}

/// Mean squared error `mean((pred − target)²)`. Shapes must be equal (no broadcasting).
///
/// # Errors
/// [`MathError::ShapeMismatch`] if the shapes differ.
pub fn mse<T: Float>(pred: &Var<T>, target: &Var<T>) -> Result<Var<T>> {
    let (p, t) = (pred.shape(), target.shape());
    if p != t {
        return Err(MathError::ShapeMismatch { expected: p, found: t });
    }
    pred.sub(target)?.powf(T::from_f64(2.0)).mean()
}
