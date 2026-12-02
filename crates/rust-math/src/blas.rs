//! Matrix products on plain row-major slices, for callers that manage their own buffers
//! (e.g. an allocation-free decoder). Same kernels as [`Tensor::matmul`](crate::Tensor::matmul).

use crate::error::{MathError, Result};
use crate::numeric::Numeric;

/// `out += A(m×k) · B(k×n)`, all row-major slices. Single-threaded; uses the SIMD kernel
/// where available (see [`simd`](crate::simd)). With `m = 1` this is a vector–matrix product.
///
/// # Errors
/// [`MathError::DimensionMismatch`] if a slice length differs from `m·k`, `k·n` or `m·n`.
pub fn gemm_acc<T: Numeric>(a: &[T], b: &[T], out: &mut [T], m: usize, k: usize, n: usize) -> Result<()> {
    for (len, expected) in [(a.len(), m * k), (b.len(), k * n), (out.len(), m * n)] {
        if len != expected {
            return Err(MathError::DimensionMismatch { expected, found: len });
        }
    }
    crate::kernels::gemm_acc(a, b, out, m, k, n);
    Ok(())
}
