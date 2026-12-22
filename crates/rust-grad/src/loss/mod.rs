//! Loss functions. Each returns a scalar `Var` ready for `backward()`.

use rust_math::parallel::for_each_chunk;
use rust_math::vmath::exp_slice;
use rust_math::{Float, MathError, Result, Shape, Tensor};

use crate::ops::{exp_shifted, row_max, TASK_ELEMENTS};
use crate::var::Var;

/// Mean cross-entropy between `logits: [n, classes]` and integer class `targets` (length `n`):
/// `−mean(log_softmax(logits)[r, targets[r]])`. For sequence models reshape
/// `[B, T, V]` logits to `[B·T, V]` first.
///
/// # Errors
/// * [`MathError::DimensionMismatch`] if `logits` is not rank 2 or `targets.len() != n`.
/// * [`MathError::OutOfBounds`] if a target is `>= classes`.
///
/// One fused op, equal bit for bit to `logits.log_softmax(1)?.pick(targets)?.mean()?.neg()`
/// (forward and backward): log-probabilities are `(x − max) − ln Σ e^(x − max)`, so a large
/// common offset of a row's logits changes nothing. It keeps only each row's max and `ln Σ` instead of the `[n, classes]`
/// log-probabilities, and large inputs are split across [`rust_math::parallel`]'s threads by
/// whole rows, so the bits do not depend on the thread count.
pub fn cross_entropy<T: Float>(logits: &Var<T>, targets: &[usize]) -> Result<Var<T>> {
    fused_cross_entropy(logits, targets, None)
}

/// [`cross_entropy`] that skips every row whose target is `ignore` (PyTorch's
/// `ignore_index`): the mean runs over the other rows only, and skipped rows get a zero
/// gradient. Used to train on part of a sequence, e.g. only a chat model's replies. With
/// every row skipped the loss is 0 and so is its gradient.
///
/// # Errors
/// As [`cross_entropy`]; `ignore` itself may be any value (`usize::MAX` is never a class).
///
/// Its value and the gradients of the other rows are bit for bit those of [`cross_entropy`]
/// on just those rows (same order); with no row skipped it *is* [`cross_entropy`].
pub fn cross_entropy_ignoring<T: Float>(logits: &Var<T>, targets: &[usize], ignore: usize) -> Result<Var<T>> {
    fused_cross_entropy(logits, targets, Some(ignore))
}

fn fused_cross_entropy<T: Float>(logits: &Var<T>, targets: &[usize], ignore: Option<usize>) -> Result<Var<T>> {
    let x = logits.value();
    let dims = x.layout().dims();
    if dims.len() < 2 {
        // as `log_softmax(1)` reports it
        return Err(MathError::OutOfBounds { index: vec![1], shape: x.shape().clone() });
    }
    if dims.len() != 2 {
        return Err(MathError::DimensionMismatch { expected: 2, found: dims.len() });
    }
    let (n, c) = (dims[0], dims[1]);
    if targets.len() != n {
        return Err(MathError::DimensionMismatch { expected: n, found: targets.len() });
    }
    let skip = |i: usize| ignore == Some(i);
    if let Some((r, &i)) = targets.iter().enumerate().find(|&(_, &i)| i >= c && !skip(i)) {
        return Err(MathError::OutOfBounds { index: vec![r, i], shape: x.shape().clone() });
    }
    // per row: (max, ln Σ e^(x − max), log-probability of the target). The log-probability is
    // `(x − max) − ln Σ`, never `x − (max + ln Σ)`: the sum `max + ln Σ` would be rounded at the
    // magnitude of `max`, which loses the result when every logit carries a large common offset.
    let mut rows = vec![(T::ZERO, T::ZERO, T::ZERO); n];
    let xs = x.as_slice();
    for_each_row_task(&mut rows, c, |r0, part| {
        let mut scratch = vec![T::ZERO; c];
        for (k, row) in part.iter_mut().enumerate() {
            let r = r0 + k;
            if skip(targets[r]) {
                continue;
            }
            let xr = &xs[r * c..(r + 1) * c];
            let max = row_max(xr);
            let total = exp_shifted(xr, max, &mut scratch);
            let log_sum = T::from_f64(total.ln());
            *row = (max, log_sum, (xr[targets[r]] - max) - log_sum);
        }
    });
    let kept: Vec<T> = rows.iter().zip(targets).filter(|&(_, &t)| !skip(t)).map(|(&(_, _, y), _)| y).collect();
    let count = kept.len();
    let value = if count == 0 {
        Tensor::new(Shape::Scalar, vec![T::ZERO])?
    } else {
        -&Tensor::new(Shape::Scalar, vec![Tensor::new([count], kept)?.mean()])?
    };
    let shift: Vec<(T, T)> = rows.into_iter().map(|(m, l, _)| (m, l)).collect();
    let targets = targets.to_vec();
    drop(x);
    Ok(Var::from_op(value, vec![logits.clone()], move |g, inp, _| {
        // the gradient `neg` → `mean` → `pick` would hand to `log_softmax`
        let gm = -g.as_slice()[0] * (T::ONE / T::from_f64(count.max(1) as f64));
        let xs = inp[0].as_slice();
        let mut dx = vec![T::ZERO; n * c];
        for_each_chunk(&mut dx, rows_per_task(n, c) * c, |k, part| {
            let r0 = k * rows_per_task(n, c);
            for (q, d) in part.chunks_exact_mut(c).enumerate() {
                let r = r0 + q;
                let t = targets[r];
                if ignore == Some(t) {
                    continue; // stays zero
                }
                // log_softmax's backward sums the row of that gradient in f64: one non-zero
                let total = if gm != T::ZERO { gm.to_f64() } else { (0..c).map(|j| if j == t { gm.to_f64() } else { 0.0 }).sum::<f64>() };
                let total = T::from_f64(total);
                let (max, log_sum) = shift[r];
                for (o, &v) in d.iter_mut().zip(&xs[r * c..(r + 1) * c]) {
                    *o = (v - max) - log_sum;
                }
                exp_slice(d);
                for (j, o) in d.iter_mut().enumerate() {
                    let gv = if j == t { gm } else { T::ZERO };
                    *o = gv - *o * total;
                }
            }
        });
        Ok(vec![Tensor::new(inp[0].shape().clone(), dx)?])
    }))
}

/// Rows per task for `n` rows of `c` values: all of them below `4 · TASK_ELEMENTS` values.
fn rows_per_task(n: usize, c: usize) -> usize {
    if n * c < 4 * TASK_ELEMENTS { n.max(1) } else { (TASK_ELEMENTS / c).max(1) }
}

/// Runs `f(first_row, items)` over one item per row, in tasks of [`rows_per_task`] rows.
fn for_each_row_task<I: Send>(items: &mut [I], c: usize, f: impl Fn(usize, &mut [I]) + Sync) {
    let per = rows_per_task(items.len(), c);
    for_each_chunk(items, per, |k, part| f(k * per, part));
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
