//! Reduction kernels on row-major slices (crate-private).
//!
//! An axis splits a row-major buffer into `outer × len × inner` blocks; reducing
//! the axis collapses `len`. Accumulators are updated row by row along the
//! reduced axis so the inner loop always reads contiguous memory.
//!
//! Policies shared by every reduction:
//! * sums and variances accumulate in `f64`;
//! * variance is the population variance (divides by `n`), computed in two
//!   passes (mean, then squared deviations) for numerical stability;
//! * `max`/`min` propagate NaN; `argmax`/`argmin` return the first NaN's index
//!   if there is one, otherwise the first extreme value's index.

use crate::numeric::Float;

/// Splits `dims` around `axis` into `(outer, len, inner)`. Caller checks `axis < dims.len()`.
fn split(dims: &[usize], axis: usize) -> (usize, usize, usize) {
    let outer = dims[..axis].iter().product();
    let inner = dims[axis + 1..].iter().product();
    (outer, dims[axis], inner)
}

/// Generic axis fold. `init` builds an accumulator from the first element along
/// the axis; `step` folds in element number `l` (1-based position along the axis).
fn fold_axis<T: Copy, A>(
    data: &[T],
    dims: &[usize],
    axis: usize,
    init: impl Fn(T) -> A,
    step: impl Fn(&mut A, usize, T),
) -> Vec<A> {
    let (outer, len, inner) = split(dims, axis);
    let mut out = Vec::with_capacity(outer * inner);
    if inner == 1 {
        // Reducing the last axis (softmax, LayerNorm, whole-container totals):
        // each output reads one contiguous run, so fold it with a single accumulator.
        for block in data.chunks_exact(len) {
            let mut acc = init(block[0]);
            for (l, &x) in block.iter().enumerate().skip(1) {
                step(&mut acc, l, x);
            }
            out.push(acc);
        }
        return out;
    }
    for block in data.chunks_exact(len * inner) {
        let mut acc: Vec<A> = block[..inner].iter().map(|&x| init(x)).collect();
        for (l, row) in block.chunks_exact(inner).enumerate().skip(1) {
            for (a, &x) in acc.iter_mut().zip(row) {
                step(a, l, x);
            }
        }
        out.extend(acc);
    }
    out
}

pub(crate) fn sum_axis<T: Float>(data: &[T], dims: &[usize], axis: usize) -> Vec<T> {
    fold_axis(data, dims, axis, T::to_f64, |a, _, x| *a += x.to_f64())
        .into_iter()
        .map(T::from_f64)
        .collect()
}

pub(crate) fn mean_axis<T: Float>(data: &[T], dims: &[usize], axis: usize) -> Vec<T> {
    let n = dims[axis] as f64;
    fold_axis(data, dims, axis, T::to_f64, |a, _, x| *a += x.to_f64())
        .into_iter()
        .map(|s| T::from_f64(s / n))
        .collect()
}

/// Two-pass population variance: first the mean, then `Σ (x − mean)² / n`, both in `f64`.
/// As stable as Welford's algorithm but without a division per element.
pub(crate) fn variance_axis<T: Float>(data: &[T], dims: &[usize], axis: usize) -> Vec<T> {
    let n = dims[axis] as f64;
    let means: Vec<f64> = fold_axis(data, dims, axis, T::to_f64, |a, _, x| *a += x.to_f64())
        .into_iter()
        .map(|s| s / n)
        .collect();
    let (_, len, inner) = split(dims, axis);
    let mut sq = vec![0.0f64; means.len()];
    for (o, block) in data.chunks_exact(len * inner).enumerate() {
        let (mean, acc) = (&means[o * inner..(o + 1) * inner], &mut sq[o * inner..(o + 1) * inner]);
        for row in block.chunks_exact(inner) {
            for ((a, &m), &x) in acc.iter_mut().zip(mean).zip(row) {
                let d = x.to_f64() - m;
                *a += d * d;
            }
        }
    }
    sq.into_iter().map(|v| T::from_f64(v / n)).collect()
}

fn pick<T: Float>(current: T, x: T, better: fn(T, T) -> bool) -> T {
    if current.is_nan() || x.is_nan() {
        T::NAN
    } else if better(x, current) {
        x
    } else {
        current
    }
}

fn greater<T: Float>(x: T, y: T) -> bool {
    x > y
}

fn less<T: Float>(x: T, y: T) -> bool {
    x < y
}

pub(crate) fn max_axis<T: Float>(data: &[T], dims: &[usize], axis: usize) -> Vec<T> {
    fold_axis(data, dims, axis, |x| x, |a, _, x| *a = pick(*a, x, greater))
}

pub(crate) fn min_axis<T: Float>(data: &[T], dims: &[usize], axis: usize) -> Vec<T> {
    fold_axis(data, dims, axis, |x| x, |a, _, x| *a = pick(*a, x, less))
}

fn arg_axis<T: Float>(data: &[T], dims: &[usize], axis: usize, better: fn(T, T) -> bool) -> Vec<usize> {
    fold_axis(
        data,
        dims,
        axis,
        |x| (0usize, x),
        |(best_i, best), l, x| {
            if !best.is_nan() && (x.is_nan() || better(x, *best)) {
                *best_i = l;
                *best = x;
            }
        },
    )
    .into_iter()
    .map(|(i, _)| i)
    .collect()
}

pub(crate) fn argmax_axis<T: Float>(data: &[T], dims: &[usize], axis: usize) -> Vec<usize> {
    arg_axis(data, dims, axis, greater)
}

pub(crate) fn argmin_axis<T: Float>(data: &[T], dims: &[usize], axis: usize) -> Vec<usize> {
    arg_axis(data, dims, axis, less)
}

/// Whole-buffer reduction: treat `data` as a single axis of length `len`.
pub(crate) fn total<R>(data: &[impl Copy], f: impl Fn(&[usize]) -> Vec<R>) -> R {
    f(&[data.len()]).into_iter().next().expect("containers are never empty")
}
