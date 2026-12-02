//! Broadcasting: combining operands of different shapes (NumPy rules).
//!
//! Dimensions are compared from the right. Two dimensions are compatible when
//! they are equal or one of them is 1; a missing dimension counts as 1.
//!
//! ```text
//! [4, 1, 3]          (batch of column-ish blocks)
//!    [2, 1]          (aligned right → [1, 2, 1])
//! ---------
//! [4, 2, 3]
//! ```
//!
//! Typical uses in a transformer: adding a bias `[d]` to activations `[n, d]`,
//! or subtracting a per-row mean `[n, 1]` from `[n, d]` in LayerNorm.

use crate::error::{MathError, Result};
use crate::memory::row_major_strides;
use crate::shape::Shape;

/// Returns the shape that `a` and `b` broadcast to.
///
/// # Errors
/// [`MathError::ShapeMismatch`] (`expected: a`, `found: b`) if they are incompatible.
///
/// ```
/// use rust_math::{broadcast_shapes, Shape};
/// let s = broadcast_shapes(&Shape::Matrix(512, 768), &Shape::Vector(768))?;
/// assert_eq!(s, Shape::Matrix(512, 768));
/// # Ok::<(), rust_math::MathError>(())
/// ```
pub fn broadcast_shapes(a: &Shape, b: &Shape) -> Result<Shape> {
    broadcast_dims(&a.dims(), &b.dims())
        .map(Shape::from)
        .ok_or_else(|| MathError::ShapeMismatch { expected: a.clone(), found: b.clone() })
}

/// Broadcast result of two dimension lists, or `None` if incompatible.
pub(crate) fn broadcast_dims(a: &[usize], b: &[usize]) -> Option<Vec<usize>> {
    let rank = a.len().max(b.len());
    (0..rank)
        .map(|i| {
            let da = aligned(a, rank, i);
            let db = aligned(b, rank, i);
            match (da, db) {
                _ if da == db => Some(da),
                (1, _) => Some(db),
                (_, 1) => Some(da),
                _ => None,
            }
        })
        .collect()
}

fn aligned(dims: &[usize], rank: usize, i: usize) -> usize {
    let pad = rank - dims.len();
    if i < pad { 1 } else { dims[i - pad] }
}

/// Strides for reading `dims` as if it had shape `out`: broadcast axes get stride 0.
/// The caller guarantees `dims` broadcasts to `out`.
pub(crate) fn broadcast_strides(dims: &[usize], out: &[usize]) -> Vec<usize> {
    let strides = row_major_strides(dims);
    let pad = out.len() - dims.len();
    (0..out.len())
        .map(|i| if i < pad || dims[i - pad] != out[i] { 0 } else { strides[i - pad] })
        .collect()
}

/// Visits every index of `dims` in row-major order and passes `f` the matching
/// offset into each of the `N` sources described by `strides`.
pub(crate) fn walk<const N: usize>(
    dims: &[usize],
    strides: [&[usize]; N],
    mut f: impl FnMut([usize; N]),
) {
    let total: usize = dims.iter().product();
    let mut index = vec![0usize; dims.len()];
    let mut offsets = [0usize; N];
    for _ in 0..total {
        f(offsets);
        // Odometer increment: bump the last axis, carry into earlier ones.
        for axis in (0..dims.len()).rev() {
            index[axis] += 1;
            for (off, s) in offsets.iter_mut().zip(&strides) {
                *off += s[axis];
            }
            if index[axis] < dims[axis] {
                break;
            }
            for (off, s) in offsets.iter_mut().zip(&strides) {
                *off -= s[axis] * dims[axis];
            }
            index[axis] = 0;
        }
    }
}

/// Applies `f` element-wise to two row-major operands, broadcasting as needed.
pub(crate) fn zip_with<T: Copy>(
    a: &[T],
    a_shape: &Shape,
    b: &[T],
    b_shape: &Shape,
    f: impl Fn(T, T) -> T,
) -> Result<(Shape, Vec<T>)> {
    if a_shape == b_shape {
        let data = a.iter().zip(b).map(|(&x, &y)| f(x, y)).collect();
        return Ok((a_shape.canonical(), data));
    }
    let out = broadcast_shapes(a_shape, b_shape)?;
    let out_dims = out.dims();
    let sa = broadcast_strides(&a_shape.dims(), &out_dims);
    let sb = broadcast_strides(&b_shape.dims(), &out_dims);
    let mut data = Vec::with_capacity(out.num_elements());
    // Shapes differ, so the result has rank >= 1. Walk the outer axes with the
    // odometer and run the last axis as a tight loop: its stride is 1 (contiguous)
    // or 0 (broadcast), so each case is a simple slice/constant combination.
    let last = out_dims.len() - 1;
    let n = out_dims[last];
    let (step_a, step_b) = (sa[last], sb[last]);
    walk(&out_dims[..last], [&sa[..last], &sb[..last]], |[i, j]| match (step_a, step_b) {
        (0, 0) => data.extend(std::iter::repeat_n(f(a[i], b[j]), n)),
        (0, _) => data.extend(b[j..j + n].iter().map(|&y| f(a[i], y))),
        (_, 0) => data.extend(a[i..i + n].iter().map(|&x| f(x, b[j]))),
        _ => data.extend(a[i..i + n].iter().zip(&b[j..j + n]).map(|(&x, &y)| f(x, y))),
    });
    Ok((out, data))
}

/// Copies `src` (shape `from`) into a new buffer of shape `to`.
/// The caller guarantees `from` broadcasts to `to`.
pub(crate) fn expand<T: Copy>(src: &[T], from: &Shape, to: &Shape) -> Vec<T> {
    let to_dims = to.dims();
    let strides = broadcast_strides(&from.dims(), &to_dims);
    gather(src, &to_dims, &strides)
}

/// Reads `src` through `strides` into a new row-major buffer of shape `dims`. The last axis
/// runs as a tight loop.
pub(crate) fn gather<T: Copy>(src: &[T], dims: &[usize], strides: &[usize]) -> Vec<T> {
    let Some(last) = dims.len().checked_sub(1) else {
        return src[..1].to_vec(); // a scalar
    };
    let (n, step) = (dims[last], strides[last]);
    let mut data = Vec::with_capacity(dims.iter().product());
    walk(&dims[..last], [&strides[..last]], |[i]| match step {
        0 => data.extend(std::iter::repeat_n(src[i], n)),
        1 => data.extend_from_slice(&src[i..i + n]),
        _ => data.extend(src[i..].iter().step_by(step).take(n)),
    });
    data
}
