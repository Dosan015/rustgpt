//! Low-level numeric kernels on row-major slices. Callers validate shapes.

use crate::numeric::Numeric;

/// `Σ aᵢ·bᵢ`. Slices must have equal length.
pub(crate) fn dot<T: Numeric>(a: &[T], b: &[T]) -> T {
    debug_assert_eq!(a.len(), b.len());
    a.iter().zip(b).fold(T::ZERO, |acc, (&x, &y)| acc + x * y)
}

/// Rows per micro-tile.
pub(crate) const MR: usize = 4;
/// Columns per micro-tile (a multiple of the SIMD width for both `f32` and `f64`).
const NR: usize = 16;
/// Depth of a `k` block: an `KC × NR` panel of `B` (16 KiB in `f32`) stays in L1.
const KC: usize = 256;

/// Smallest `k` for which packing the ragged columns pays off (measured: 0.88× at `k = 1`).
const MIN_PAD_DEPTH: usize = 4;

/// A read-only strided matrix view: element `(r, c)` is `data[offset + r·rs + c·cs]`.
/// Row-major is `rs = cols, cs = 1`; its transpose is the same data with `rs = 1, cs = cols`.
#[derive(Debug, Clone, Copy)]
pub(crate) struct View<'a, T> {
    pub(crate) data: &'a [T],
    pub(crate) offset: usize,
    pub(crate) rs: usize,
    pub(crate) cs: usize,
}

impl<'a, T: Copy> View<'a, T> {
    /// Row-major `rows × cols` matrix starting at `offset`.
    pub(crate) fn row_major(data: &'a [T], offset: usize, cols: usize) -> Self {
        Self { data, offset, rs: cols, cs: 1 }
    }

    /// The transpose of a row-major matrix with `cols` columns, starting at `offset`.
    pub(crate) fn transposed(data: &'a [T], offset: usize, cols: usize) -> Self {
        Self { data, offset, rs: 1, cs: cols }
    }

    /// The view starting at row `r`.
    pub(crate) fn skip_rows(self, r: usize) -> Self {
        Self { offset: self.offset + r * self.rs, ..self }
    }

    /// The view starting at column `c`.
    pub(crate) fn skip_cols(self, c: usize) -> Self {
        Self { offset: self.offset + c * self.cs, ..self }
    }

    #[inline(always)]
    fn at(&self, r: usize, c: usize) -> T {
        self.data[self.offset + r * self.rs + c * self.cs]
    }
}

/// `out += A(m×k) · B(k×n)`, all row-major. See [`gemm_view`].
pub(crate) fn gemm_acc<T: Numeric>(a: &[T], b: &[T], out: &mut [T], m: usize, k: usize, n: usize) {
    debug_assert_eq!(a.len(), m * k);
    debug_assert_eq!(b.len(), k * n);
    gemm_view(View::row_major(a, 0, k), View::row_major(b, 0, n), out, m, k, n);
}

/// `out += A(m×k) · B(k×n)` for strided views `A` and `B` (so either may be a transposed
/// matrix, without copying it); `out` is row-major `m×n`.
///
/// Register-blocked: an `MR × NR` tile of `out` is accumulated in a local array (kept in
/// vector registers) while walking `p`, so each row of the `B` panel is reused `MR`
/// times. Loops run `k`-block → column tile → row tile, keeping the `B` panel in L1. If
/// `B`'s rows are not contiguous (a transposed operand), each `KC × NR` panel is first
/// packed into a small buffer, as BLAS libraries do.
///
/// Every element is accumulated as `((out + a₀b₀) + a₁b₁) + …` in increasing `p`, exactly
/// as a naive `i-p-j` loop would: results are bit-identical to it, whatever the strides.
pub(crate) fn gemm_view<T: Numeric>(a: View<'_, T>, b: View<'_, T>, out: &mut [T], m: usize, k: usize, n: usize) {
    gemm_view_with(crate::simd::enabled(), a, b, out, m, k, n);
}

/// [`gemm_view`] with an explicit choice of the SIMD tile kernel. `simd` is only a request:
/// the portable kernel runs if `T` is not `f32` or this CPU has no SIMD backend.
pub(crate) fn gemm_view_with<T: Numeric>(
    simd: bool,
    a: View<'_, T>,
    b: View<'_, T>,
    out: &mut [T],
    m: usize,
    k: usize,
    n: usize,
) {
    debug_assert_eq!(out.len(), m * n);
    let simd = simd && crate::simd::as_f32(a.data).is_some() && crate::simd::backend() != "portable";
    // With k = 1 the row stride of B is never used, but a transposed n×1 matrix reports
    // rs = 1, cs = 1. Give it the stride of a row-major 1×n matrix, which it equals.
    let b = if k == 1 && b.cs == 1 { View { rs: n, ..b } } else { b };
    let (m_full, n_full) = (m - m % MR, n - n % NR);
    // Pack B panels into a contiguous buffer unless they already are (ldb == NR) or the
    // product is a single tile row (packing would not be reused). For a row-major B with
    // a large power-of-two row stride, the unpacked panel rows alias the same L1 cache
    // sets; packing removes those conflict misses.
    let pack = b.cs != 1 || (b.rs != NR && m >= 2 * MR);
    // The ragged right columns of full tile rows run on SIMD tiles over a zero-padded panel.
    // This must not depend on `m` beyond the tile rows: the bottom `m % MR` rows always use
    // `edge`, because a thread's last band may consist of them alone.
    let pad = simd && n_full < n && m_full > 0 && k >= MIN_PAD_DEPTH;
    let mut panel = if pack || pad { vec![T::ZERO; k.min(KC) * NR] } else { Vec::new() };
    // A transposed A has a long stride along `p`: a tile would touch one cache line (and
    // often one page) per step. Pack it into MR-wide strips once and reuse them for every
    // column panel of B.
    let pack_a = simd && a.cs != 1 && m_full > 0 && n >= 2 * NR;
    let mut strips = if pack_a { vec![T::ZERO; m_full * k.min(KC)] } else { Vec::new() };
    for p0 in (0..k).step_by(KC) {
        let p1 = (p0 + KC).min(k);
        let depth = p1 - p0;
        if pack_a {
            pack_strips(a, &mut strips, m_full, p0..p1);
        }
        // Bottom rows over a row-major B may run on a whole-row kernel instead of tiles.
        let rows_done = simd && b.cs == 1 && (m_full..m).all(|i| simd_whole_row(a, b, out, i, p0, p1, n, n_full));
        for j in (0..n_full).step_by(NR) {
            // (data, index of element (p0, j), row stride) of a contiguous-row B panel
            let (data, start, ld) = if !pack {
                (b.data, b.offset + p0 * b.rs + j, b.rs)
            } else if b.cs == 1 {
                // row-major B: copy 16-value row segments
                for (pp, dst) in panel.chunks_exact_mut(NR).take(p1 - p0).enumerate() {
                    let at = b.offset + (p0 + pp) * b.rs + j;
                    dst.copy_from_slice(&b.data[at..at + NR]);
                }
                (&panel[..], 0, NR)
            } else {
                // Column-major walk: for a transposed operand (rs = 1) each column of
                // the panel is a contiguous run of the stored matrix; the strided
                // writes land in the small panel, which stays in L1.
                for c in 0..NR {
                    for pp in 0..p1 - p0 {
                        panel[pp * NR + c] = b.at(p0 + pp, j + c);
                    }
                }
                (&panel[..], 0, NR)
            };
            for i in (0..m_full).step_by(MR) {
                if simd {
                    simd_tile(tile_a(a, &strips, pack_a, i, p0, depth), data, start, ld, out, i, j, depth, n);
                } else {
                    micro_tile(a, data, start, ld, out, i, j, p0, p1, n);
                }
            }
            if simd && !rows_done {
                // bottom rows (all of them for a one-row product, e.g. a generation
                // step): 1×16 SIMD tiles on the same panel
                for i in m_full..m {
                    simd_row(a, data, start, ld, out, i, j, p0, p1, n);
                }
            }
        }
        // ragged right columns and bottom rows
        if pad {
            pack_padded(b, &mut panel, n_full..n, p0..p1);
            for i in (0..m_full).step_by(MR) {
                simd_padded_tile(tile_a(a, &strips, pack_a, i, p0, depth), &panel, out, i, n_full, depth, n);
            }
        } else {
            edge(a, b, out, 0..m_full, n_full..n, p0..p1, n);
        }
        let bottom_cols = if simd { n_full..n } else { 0..n };
        edge(a, b, out, m_full..m, bottom_cols, p0..p1, n);
    }
}

/// Columns of one widened `bf16` tile (a multiple of the SIMD tile width).
const BF16_COLS: usize = 64;
/// Rows of one widened `bf16` tile.
const BF16_ROWS: usize = 128;

/// `out += a · B[.., c0..c0 + out.len()]` for one row, where `B` is a row-major `k×n` matrix of
/// `bf16` bits. Tiles of `BF16_ROWS × BF16_COLS` are widened on the stack and multiplied by
/// [`gemm_view`], in increasing `p` and with the ragged columns in the last tile only, so every
/// element gets exactly the operations of the `f32` product on the widened matrix.
pub(crate) fn row_product_bf16<T: crate::numeric::Float>(a: &[T], b: &[u16], out: &mut [T], c0: usize, k: usize, n: usize) {
    debug_assert!(a.len() == k && b.len() == k * n && c0 + out.len() <= n);
    // f32 with SIMD: the streaming kernel on the whole tile columns, then the ragged columns
    // with the plain loop (as `edge` does them in the `f32` product)
    if crate::simd::enabled() && crate::simd::backend() != "portable" {
        let full = out.len().min((n - n % NR).saturating_sub(c0));
        let done = match (crate::simd::as_f32(a), crate::simd::as_f32_mut(&mut out[..full])) {
            (Some(a32), Some(o32)) => crate::simd::row_product_bf16(a32, b, c0, n, k, full, o32),
            _ => false,
        };
        if done {
            for (jj, o) in out.iter_mut().enumerate().skip(full) {
                for (p, &av) in a.iter().enumerate() {
                    *o = *o + av * T::from_f64(f64::from(crate::bf16::to_f32(b[p * n + c0 + jj])));
                }
            }
            return;
        }
    }
    let mut tile = [T::ZERO; BF16_ROWS * BF16_COLS];
    for (t, o) in out.chunks_mut(BF16_COLS).enumerate() {
        let (j, w) = (c0 + t * BF16_COLS, o.len());
        for p0 in (0..k).step_by(BF16_ROWS) {
            let depth = BF16_ROWS.min(k - p0);
            for (dst, src) in tile.chunks_exact_mut(w).zip(b[p0 * n + j..].chunks(n)).take(depth) {
                for (d, &s) in dst.iter_mut().zip(&src[..w]) {
                    *d = T::from_f64(f64::from(crate::bf16::to_f32(s)));
                }
            }
            gemm_view(View::row_major(&a[p0..p0 + depth], 0, depth), View::row_major(&tile[..depth * w], 0, w), o, 1, depth, w);
        }
    }
}

/// Packs rows `0..m_full` of `A`, steps `ps`, as `MR`-wide strips: strip `s` holds
/// `A[s·MR + r, p]` at `s·MR·depth + (p − p0)·MR + r`.
fn pack_strips<T: Numeric>(a: View<'_, T>, strips: &mut [T], m_full: usize, ps: std::ops::Range<usize>) {
    let depth = ps.len();
    // Four strips at a time: for a transposed `f32` A their 16 rows are one or two cache lines.
    const GROUP: usize = 4;
    for (g, group) in strips[..m_full * depth].chunks_mut(GROUP * MR * depth).enumerate() {
        for (pp, p) in ps.clone().enumerate() {
            let at = a.offset + g * GROUP * MR * a.rs + p * a.cs;
            for (s, strip) in group.chunks_exact_mut(MR * depth).enumerate() {
                for (r, d) in strip[pp * MR..(pp + 1) * MR].iter_mut().enumerate() {
                    *d = a.data[at + (s * MR + r) * a.rs];
                }
            }
        }
    }
}

/// `A` as a SIMD tile at row `i` reads it: element `(0, 0)` of the view is `A[i, p0]`.
fn tile_a<'a, T: Copy>(a: View<'a, T>, strips: &'a [T], packed: bool, i: usize, p0: usize, depth: usize) -> View<'a, T> {
    if packed {
        View { data: strips, offset: i * depth, rs: 1, cs: MR }
    } else {
        View { offset: a.offset + i * a.rs + p0 * a.cs, ..a }
    }
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn micro_tile<T: Numeric>(
    a: View<'_, T>,
    b: &[T],
    b_start: usize,
    ldb: usize,
    out: &mut [T],
    i: usize,
    j: usize,
    p0: usize,
    p1: usize,
    n: usize,
) {
    let mut acc = [[T::ZERO; NR]; MR];
    for (r, acc_row) in acc.iter_mut().enumerate() {
        acc_row.copy_from_slice(&out[(i + r) * n + j..(i + r) * n + j + NR]);
    }
    for (pp, p) in (p0..p1).enumerate() {
        let at = b_start + pp * ldb;
        let b_row: &[T; NR] = b[at..at + NR].try_into().expect("NR elements");
        for (r, acc_row) in acc.iter_mut().enumerate() {
            let av = a.at(i + r, p);
            for (c, &bv) in acc_row.iter_mut().zip(b_row) {
                *c = *c + av * bv;
            }
        }
    }
    for (r, acc_row) in acc.iter().enumerate() {
        out[(i + r) * n + j..(i + r) * n + j + NR].copy_from_slice(acc_row);
    }
}

/// Runs one tile with the SIMD kernel; `T` is known to be `f32`. `a` starts at the tile (see [`tile_a`]).
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn simd_tile<T: Numeric>(
    a: View<'_, T>,
    b: &[T],
    b_start: usize,
    ldb: usize,
    out: &mut [T],
    i: usize,
    j: usize,
    depth: usize,
    n: usize,
) {
    let (Some(a_data), Some(b_data), Some(out)) =
        (crate::simd::as_f32(a.data), crate::simd::as_f32(b), crate::simd::as_f32_mut(out))
    else {
        unreachable!("simd_tile is only used for f32");
    };
    let tile = crate::simd::Tile {
        a: a_data,
        a_at: a.offset,
        a_rs: a.rs,
        a_cs: a.cs,
        b: b_data,
        b_at: b_start,
        ldb,
        o_at: i * n + j,
        n,
        depth,
    };
    crate::simd::tile_4x16(&tile, out);
}

/// Packs the ragged columns `cols` (fewer than `NR`) of `B` into an `NR`-wide panel whose
/// remaining columns are zero.
fn pack_padded<T: Numeric>(b: View<'_, T>, panel: &mut [T], cols: std::ops::Range<usize>, ps: std::ops::Range<usize>) {
    let width = cols.len();
    let rows = panel.chunks_exact_mut(NR).zip(ps);
    for (dst, p) in rows {
        let (used, rest) = dst.split_at_mut(width);
        if b.cs == 1 {
            let at = b.offset + p * b.rs + cols.start;
            used.copy_from_slice(&b.data[at..at + width]);
        } else {
            for (d, j) in used.iter_mut().zip(cols.clone()) {
                *d = b.at(p, j);
            }
        }
        rest.fill(T::ZERO);
    }
}

/// Runs the tile at rows `i..i + MR` and ragged columns `j..n` on a panel from
/// [`pack_padded`], through a local `MR × NR` copy of `out`. The padding columns may compute
/// anything (`NaN` if `A` has infinities) and are discarded.
#[allow(clippy::too_many_arguments)]
fn simd_padded_tile<T: Numeric>(
    a: View<'_, T>,
    panel: &[T],
    out: &mut [T],
    i: usize,
    j: usize,
    depth: usize,
    n: usize,
) {
    let width = n - j;
    let mut local = [T::ZERO; MR * NR];
    for (r, row) in local.chunks_exact_mut(NR).enumerate() {
        row[..width].copy_from_slice(&out[(i + r) * n + j..(i + r) * n + n]);
    }
    // the local block is a 4×16 `out` of its own: tile row 0, column 0, stride NR
    simd_tile(a, panel, 0, NR, &mut local, 0, 0, depth, NR);
    for (r, row) in local.chunks_exact(NR).enumerate() {
        out[(i + r) * n + j..(i + r) * n + n].copy_from_slice(&row[..width]);
    }
}

/// Runs a one-row 1×16 tile with the SIMD kernel; `T` is known to be `f32`.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn simd_row<T: Numeric>(
    a: View<'_, T>,
    b: &[T],
    b_start: usize,
    ldb: usize,
    out: &mut [T],
    i: usize,
    j: usize,
    p0: usize,
    p1: usize,
    n: usize,
) {
    let (Some(a_data), Some(b_data), Some(out)) =
        (crate::simd::as_f32(a.data), crate::simd::as_f32(b), crate::simd::as_f32_mut(out))
    else {
        unreachable!("simd_row is only used for f32");
    };
    let tile = crate::simd::Tile {
        a: a_data,
        a_at: a.offset + i * a.rs + p0 * a.cs,
        a_rs: a.rs,
        a_cs: a.cs,
        b: b_data,
        b_at: b_start,
        ldb,
        o_at: i * n + j,
        n,
        depth: p1 - p0,
    };
    crate::simd::tile_1x16(&tile, out);
}

/// Runs columns `0..width` of row `i` with the whole-row SIMD kernel, if the target has one
/// (otherwise returns `false` and leaves `out` unchanged). `T` is known to be `f32`.
#[allow(clippy::too_many_arguments)]
fn simd_whole_row<T: Numeric>(
    a: View<'_, T>,
    b: View<'_, T>,
    out: &mut [T],
    i: usize,
    p0: usize,
    p1: usize,
    n: usize,
    width: usize,
) -> bool {
    let (Some(a_data), Some(b_data), Some(out)) =
        (crate::simd::as_f32(a.data), crate::simd::as_f32(b.data), crate::simd::as_f32_mut(out))
    else {
        unreachable!("simd_whole_row is only used for f32");
    };
    let row = crate::simd::Tile {
        a: a_data,
        a_at: a.offset + i * a.rs + p0 * a.cs,
        a_rs: a.rs,
        a_cs: a.cs,
        b: b_data,
        b_at: b.offset + p0 * b.rs,
        ldb: b.rs,
        o_at: i * n,
        n,
        depth: p1 - p0,
    };
    crate::simd::row_product(&row, width, out)
}

/// Plain `i-p-j` loop over a sub-rectangle (same per-element order as the tiles).
#[allow(clippy::too_many_arguments)]
fn edge<T: Numeric>(
    a: View<'_, T>,
    b: View<'_, T>,
    out: &mut [T],
    rows: std::ops::Range<usize>,
    cols: std::ops::Range<usize>,
    ps: std::ops::Range<usize>,
    n: usize,
) {
    if cols.is_empty() {
        return;
    }
    if b.rs == 1 && b.cs != 1 {
        return edge_transposed(a, b, out, rows, cols, ps, n);
    }
    for i in rows {
        let out_row = &mut out[i * n + cols.start..i * n + cols.end];
        for p in ps.clone() {
            let av = a.at(i, p);
            if b.cs == 1 {
                // contiguous B row: a vectorisable slice loop (the common case,
                // e.g. every one-row product during generation)
                let start = b.offset + p * b.rs + cols.start;
                for (o, &bv) in out_row.iter_mut().zip(&b.data[start..start + cols.len()]) {
                    *o = *o + av * bv;
                }
            } else {
                for (o, j) in out_row.iter_mut().zip(cols.clone()) {
                    *o = *o + av * b.at(p, j);
                }
            }
        }
    }
}

/// [`edge`] for a transposed `B` (stored rows run along `p`): loops `i → j → p` so each
/// stored row is read contiguously. Per element the order is still increasing `p`.
#[allow(clippy::too_many_arguments)]
fn edge_transposed<T: Numeric>(
    a: View<'_, T>,
    b: View<'_, T>,
    out: &mut [T],
    rows: std::ops::Range<usize>,
    cols: std::ops::Range<usize>,
    ps: std::ops::Range<usize>,
    n: usize,
) {
    for i in rows {
        for j in cols.clone() {
            let row = &b.data[b.offset + j * b.cs + ps.start..b.offset + j * b.cs + ps.end];
            let mut acc = out[i * n + j];
            for (p, &bv) in ps.clone().zip(row) {
                acc = acc + a.at(i, p) * bv;
            }
            out[i * n + j] = acc;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The original naive kernel: the reference for bit-exact comparison.
    fn reference<T: Numeric>(a: &[T], b: &[T], out: &mut [T], k: usize, n: usize) {
        for (a_row, out_row) in a.chunks_exact(k).zip(out.chunks_exact_mut(n)) {
            for (&aip, b_row) in a_row.iter().zip(b.chunks_exact(n)) {
                for (o, &bv) in out_row.iter_mut().zip(b_row) {
                    *o = *o + aip * bv;
                }
            }
        }
    }

    fn data(len: usize, seed: u32) -> Vec<f32> {
        // deterministic, irregular values so rounding differences would show
        (0..len).map(|i| ((i as u32).wrapping_mul(2654435761).wrapping_add(seed) % 2001) as f32 / 997.0 - 1.0).collect()
    }

    #[test]
    fn bit_identical_to_naive_for_all_edge_cases() {
        for (m, k, n) in [(1, 1, 1), (1, 128, 64), (2, 40, 33), (4, 3, 16), (5, 7, 17), (8, 256, 32), (9, 300, 33), (3, 600, 50), (13, 1, 70), (64, 257, 15)] {
            let a = data(m * k, 1);
            let b = data(k * n, 2);
            let init = data(m * n, 3); // non-zero start: accumulation semantics
            let mut fast = init.clone();
            let mut slow = init.clone();
            let mut simd = init;
            let (va, vb) = (View::row_major(&a, 0, k), View::row_major(&b, 0, n));
            gemm_view_with(false, va, vb, &mut fast, m, k, n);
            reference(&a, &b, &mut slow, k, n);
            assert!(fast.iter().zip(&slow).all(|(x, y)| x.to_bits() == y.to_bits()), "{m}×{k}×{n}");
            // SIMD (FMA) rounds differently but must agree closely
            gemm_view_with(true, va, vb, &mut simd, m, k, n);
            for (x, y) in simd.iter().zip(&slow) {
                assert!((x - y).abs() <= 1e-5 * (k as f32).sqrt() * y.abs().max(1.0), "{m}×{k}×{n}: {x} vs {y}");
            }
        }
        // f64 too
        let a: Vec<f64> = data(6 * 20, 4).into_iter().map(f64::from).collect();
        let b: Vec<f64> = data(20 * 19, 5).into_iter().map(f64::from).collect();
        let (mut fast, mut slow) = (vec![0.0; 6 * 19], vec![0.0; 6 * 19]);
        gemm_acc(&a, &b, &mut fast, 6, 20, 19); // f64: always the portable kernel
        reference(&a, &b, &mut slow, 20, 19);
        assert!(fast.iter().zip(&slow).all(|(x, y)| x.to_bits() == y.to_bits()));
    }

    /// Every SIMD element must be exactly `fma(a, b, acc)` in increasing `p`: this pins the
    /// tiles and the streaming row kernel to one another and to a scalar reference.
    #[test]
    fn simd_is_bit_identical_to_scalar_fma() {
        if crate::simd::backend() == "portable" {
            return;
        }
        // n is a multiple of NR, so no column takes the (non-FMA) edge path
        for (m, k, n) in [(1, 1, 16), (1, 7, 32), (1, 8, 16), (1, 300, 48), (3, 17, 64), (4, 5, 16), (6, 259, 32), (8, 64, 64), (11, 513, 80)] {
            let (a, b, init) = (data(m * k, 8), data(k * n, 9), data(m * n, 10));
            let mut want = init.clone();
            for i in 0..m {
                for p in 0..k {
                    for j in 0..n {
                        want[i * n + j] = a[i * k + p].mul_add(b[p * n + j], want[i * n + j]);
                    }
                }
            }
            let (at, bt) = (transpose(&a, m, k), transpose(&b, k, n));
            for va in [View::row_major(&a, 0, k), View::transposed(&at, 0, m)] {
                for vb in [View::row_major(&b, 0, n), View::transposed(&bt, 0, k)] {
                    let mut got = init.clone();
                    gemm_view_with(true, va, vb, &mut got, m, k, n);
                    assert!(got.iter().zip(&want).all(|(x, y)| x.to_bits() == y.to_bits()), "{m}×{k}×{n}");
                }
            }
        }
    }

    /// Ragged columns: full tile rows use FMA over a padded panel, the bottom rows and
    /// `k < MIN_PAD_DEPTH` use the plain loop.
    #[test]
    fn ragged_columns_match_their_scalar_references() {
        if crate::simd::backend() == "portable" {
            return;
        }
        for m in [1, 3, 4, 7, 8, 13] {
            for k in [1, 3, 4, 9, 256, 257, 520] {
                for n in [1, 5, 15, 17, 33, 65] {
                    let (mut a, b, init) = (data(m * k, 11), data(k * n, 12), data(m * n, 13));
                    a[0] = f32::INFINITY; // ∞·0 in the padding must not leak into `out`
                    let mut want = init.clone();
                    for i in 0..m {
                        let in_tile = i < m - m % MR;
                        for p in 0..k {
                            for j in 0..n {
                                // whole-panel columns are always FMA
                                let fma = j < n - n % NR || (in_tile && k >= MIN_PAD_DEPTH);
                                let (x, y, o) = (a[i * k + p], b[p * n + j], &mut want[i * n + j]);
                                *o = if fma { x.mul_add(y, *o) } else { *o + x * y };
                            }
                        }
                    }
                    let (at, bt) = (transpose(&a, m, k), transpose(&b, k, n));
                    for va in [View::row_major(&a, 0, k), View::transposed(&at, 0, m)] {
                        for vb in [View::row_major(&b, 0, n), View::transposed(&bt, 0, k)] {
                            let mut got = init.clone();
                            gemm_view_with(true, va, vb, &mut got, m, k, n);
                            let same = |(x, y): (&f32, &f32)| x.to_bits() == y.to_bits() || (x.is_nan() && y.is_nan());
                            assert!(got.iter().zip(&want).all(same), "{m}×{k}×{n}");
                        }
                    }
                }
            }
        }
    }

    /// Each kernel must reject (by panicking in safe code) a tile that is one element too
    /// long in any of `a`, `b` and `out`, and accept the exact fit.
    #[test]
    fn simd_kernels_check_every_bound() {
        use crate::simd::{Tile, backend, row_product, tile_1x16, tile_4x16};
        if backend() == "portable" {
            return;
        }
        let depth = 9;
        type Kernel = fn(&Tile<'_>, &mut [f32]);
        let kernels: [(usize, Kernel); 3] = [
            (4, tile_4x16),
            (1, tile_1x16),
            (1, |t, out| {
                // targets without a row kernel fall back to the tile
                if !row_product(t, 16, out) {
                    tile_1x16(t, out);
                }
            }),
        ];
        for (rows, kernel) in kernels {
            for short in [None, Some(0), Some(1), Some(2)] {
                let len = |which: usize, full: usize| full - usize::from(short == Some(which));
                let a = vec![1.0f32; len(0, rows * depth)];
                let b = vec![1.0f32; len(1, depth * 16)];
                let mut out = vec![0.0f32; len(2, rows * 16)];
                let t = Tile { a: &a, a_at: 0, a_rs: depth, a_cs: 1, b: &b, b_at: 0, ldb: 16, o_at: 0, n: 16, depth };
                let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| kernel(&t, &mut out)));
                assert_eq!(result.is_ok(), short.is_none(), "rows = {rows}, short = {short:?}");
                if short.is_none() {
                    assert!(out.iter().all(|&x| x == depth as f32));
                    // zero depth touches nothing
                    kernel(&Tile { depth: 0, ..t }, &mut out);
                    assert!(out.iter().all(|&x| x == depth as f32));
                }
            }
        }
    }

    /// The `bf16` row kernel must reject a row that is one element too long in `a`, `b` or
    /// `out`, accept the exact fit, and touch nothing at zero depth.
    #[test]
    fn bf16_row_kernel_checks_every_bound() {
        use crate::simd::row_product_bf16;
        let (depth, width) = (9, 32);
        let one = crate::bf16::from_f32(1.0);
        for short in [None, Some(0), Some(1), Some(2)] {
            let len = |which: usize, full: usize| full - usize::from(short == Some(which));
            let a = vec![1.0f32; len(0, depth)];
            let b = vec![one; len(1, depth * width)];
            let mut out = vec![0.0f32; len(2, width)];
            let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                row_product_bf16(&a, &b, 0, width, depth, width, &mut out)
            }));
            match result {
                Ok(false) => return, // no bf16 kernel on this target
                Ok(true) => {
                    assert!(short.is_none(), "short = {short:?}");
                    assert!(out.iter().all(|&x| x == depth as f32));
                    assert!(row_product_bf16(&a, &b, 0, width, 0, width, &mut out));
                    assert!(out.iter().all(|&x| x == depth as f32));
                }
                Err(_) => assert!(short.is_some()),
            }
        }
    }

    fn transpose(x: &[f32], rows: usize, cols: usize) -> Vec<f32> {
        (0..cols * rows).map(|idx| x[(idx % rows) * cols + idx / rows]).collect()
    }

    #[test]
    fn transposed_views_equal_materialised_transposes() {
        for (m, k, n) in [(5, 7, 17), (9, 300, 33), (16, 513, 48), (1, 3, 1), (1, 65, 32), (1, 32, 65), (2, 300, 40)] {
            let a = data(m * k, 6);
            let b = data(k * n, 7);
            let (at, bt) = (transpose(&a, m, k), transpose(&b, k, n)); // k×m, n×k
            let mut portable = vec![0.0f32; m * n];
            gemm_view_with(false, View::row_major(&a, 0, k), View::row_major(&b, 0, n), &mut portable, m, k, n);
            for simd in [false, true] {
                let mut want = vec![0.0f32; m * n];
                gemm_view_with(simd, View::row_major(&a, 0, k), View::row_major(&b, 0, n), &mut want, m, k, n);
                for (va, vb) in [
                    (View::row_major(&a, 0, k), View::transposed(&bt, 0, k)), // A·(Bᵀ)ᵀ
                    (View::transposed(&at, 0, m), View::row_major(&b, 0, n)), // (Aᵀ)ᵀ·B
                    (View::transposed(&at, 0, m), View::transposed(&bt, 0, k)),
                ] {
                    let mut got = vec![0.0f32; m * n];
                    gemm_view_with(simd, va, vb, &mut got, m, k, n);
                    assert!(got.iter().zip(&want).all(|(x, y)| x.to_bits() == y.to_bits()), "{m}×{k}×{n} simd={simd}");
                }
            }
            // a view starting at a row offset
            let mut part = vec![0.0f32; (m - 1) * n];
            gemm_view_with(false, View::row_major(&a, 0, k).skip_rows(1), View::row_major(&b, 0, n), &mut part, m - 1, k, n);
            assert!(part.iter().zip(&portable[n..]).all(|(x, y)| x.to_bits() == y.to_bits()));
        }
    }

    #[test]
    fn empty_dimensions() {
        let mut out: Vec<f32> = vec![];
        gemm_acc(&[], &[], &mut out, 0, 0, 0);
        let mut out = vec![1.0f32; 4];
        gemm_acc(&[], &[], &mut out, 2, 0, 2);
        assert_eq!(out, [1.0; 4]);
    }
}
