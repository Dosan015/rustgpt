//! Matrix products on plain row-major slices, for callers that manage their own buffers
//! (e.g. an allocation-free decoder). Same kernels as [`Tensor::matmul`](crate::Tensor::matmul).

use crate::error::{MathError, Result};
use crate::kernels::View;
use crate::numeric::{Float, Numeric};
use crate::parallel::{Op, Operands};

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

/// [`gemm_acc`] with large products split into row bands across [`parallel`](crate::parallel)
/// threads, as `matmul` does (one row: [`row_product`]). Results are **bit-identical** to
/// [`gemm_acc`] for any thread count.
///
/// # Errors
/// As [`gemm_acc`].
pub fn gemm_acc_parallel<T: Numeric>(a: &[T], b: &[T], out: &mut [T], m: usize, k: usize, n: usize) -> Result<()> {
    for (len, expected) in [(a.len(), m * k), (b.len(), k * n), (out.len(), m * n)] {
        if len != expected {
            return Err(MathError::DimensionMismatch { expected, found: len });
        }
    }
    if k > 0 {
        crate::parallel::batched_gemm(Operands { a, b, ta: Op::N, tb: Op::N, m, k, n }, out, &[(0, 0)]);
    }
    Ok(())
}

/// `out += a(1×k) · B(k×n)`, row-major slices: a vector–matrix product (e.g. one generation
/// step). Large products are split into column blocks across [`parallel`](crate::parallel)
/// threads; results are **bit-identical** to [`gemm_acc`] with `m = 1` for any thread count.
///
/// # Errors
/// [`MathError::DimensionMismatch`] if a slice length differs from `k`, `k·n` or `n`.
pub fn row_product<T: Numeric>(a: &[T], b: &[T], out: &mut [T], k: usize, n: usize) -> Result<()> {
    for (len, expected) in [(a.len(), k), (b.len(), k * n), (out.len(), n)] {
        if len != expected {
            return Err(MathError::DimensionMismatch { expected, found: len });
        }
    }
    if n == 0 || k == 0 {
        return Ok(());
    }
    crate::parallel::row_product(View::row_major(a, 0, k), View::row_major(b, 0, n), out, k, n);
    Ok(())
}

/// `out += a(1×k) · B(k×n)` with `B` stored as row-major [`bf16`](crate::bf16) bits: half the
/// memory traffic of [`row_product`]. Threaded like [`row_product`], and its results are
/// **bit-identical** to [`row_product`] on the widened (`f32`) matrix, for any thread count.
///
/// # Errors
/// [`MathError::DimensionMismatch`] if a slice length differs from `k`, `k·n` or `n`.
pub fn row_product_bf16<T: Float>(a: &[T], b: &[u16], out: &mut [T], k: usize, n: usize) -> Result<()> {
    for (len, expected) in [(a.len(), k), (b.len(), k * n), (out.len(), n)] {
        if len != expected {
            return Err(MathError::DimensionMismatch { expected, found: len });
        }
    }
    if n == 0 || k == 0 {
        return Ok(());
    }
    crate::parallel::row_product_bf16(a, b, out, k, n);
    Ok(())
}
