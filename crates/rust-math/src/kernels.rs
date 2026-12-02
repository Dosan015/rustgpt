//! Low-level numeric kernels on row-major slices. Callers validate shapes.

use crate::numeric::Numeric;

/// `Σ aᵢ·bᵢ`. Slices must have equal length.
pub(crate) fn dot<T: Numeric>(a: &[T], b: &[T]) -> T {
    debug_assert_eq!(a.len(), b.len());
    a.iter().zip(b).fold(T::ZERO, |acc, (&x, &y)| acc + x * y)
}

/// `out += A(m×k) · B(k×n)`, all row-major.
///
/// Loop order `i → p → j`: the inner loop walks a row of `B` and a row of `out`
/// contiguously, which is cache friendly and lets the compiler vectorise it.
pub(crate) fn gemm_acc<T: Numeric>(a: &[T], b: &[T], out: &mut [T], m: usize, k: usize, n: usize) {
    debug_assert_eq!(a.len(), m * k);
    debug_assert_eq!(b.len(), k * n);
    debug_assert_eq!(out.len(), m * n);
    for (a_row, out_row) in a.chunks_exact(k).zip(out.chunks_exact_mut(n)) {
        for (&aip, b_row) in a_row.iter().zip(b.chunks_exact(n)) {
            for (o, &bv) in out_row.iter_mut().zip(b_row) {
                *o = *o + aip * bv;
            }
        }
    }
}
