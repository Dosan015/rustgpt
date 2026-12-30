//! 8-bit block quantisation (`Q8_0`): vectors are cut into blocks of [`BLOCK`] values,
//! each stored as `i8`s with one `f32` scale, `v ≈ q · scale`.
//!
//! A dot product of two quantised vectors sums each block's integer products exactly
//! (in `i32`) and then adds the blocks' `sum · scale_a · scale_b` in block order, so the
//! result does not depend on how the integer part is computed (portable or SIMD).

use crate::{MathError, Result};
use crate::store::Store;

/// Values per block.
pub const BLOCK: usize = 32;

/// Quantises `values` (whose length must be a multiple of [`BLOCK`]) into `quants` and
/// `scales` (cleared first): `scale = max|v| / 127`, `q = round(v / scale)`. A block of
/// zeros gets scale 0.
///
/// # Errors
/// [`MathError::InvalidArgument`] if the length is not a multiple of [`BLOCK`] or a value is
/// not finite.
pub fn quantize_q8(values: &[f32], quants: &mut Vec<i8>, scales: &mut Vec<f32>) -> Result<()> {
    if !values.len().is_multiple_of(BLOCK) {
        return Err(MathError::InvalidArgument { reason: format!("length {} is not a multiple of {BLOCK}", values.len()) });
    }
    if let Some(bad) = values.iter().find(|v| !v.is_finite()) {
        return Err(MathError::InvalidArgument { reason: format!("cannot quantise {bad}") });
    }
    quants.clear();
    scales.clear();
    quants.reserve(values.len());
    scales.reserve(values.len() / BLOCK);
    for block in values.chunks_exact(BLOCK) {
        let max = block.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        let scale = max / 127.0;
        let inv = if scale == 0.0 { 0.0 } else { 1.0 / scale };
        quants.extend(block.iter().map(|&v| (v * inv).round().clamp(-127.0, 127.0) as i8));
        scales.push(scale);
    }
    Ok(())
}

/// Integer dot product of one block pair (exact).
pub(crate) fn block_dot_portable(a: &[i8], b: &[i8]) -> i32 {
    a.iter().zip(b).map(|(&x, &y)| i32::from(x) * i32::from(y)).sum()
}

/// Dot product of two quantised vectors of equal length: `Σ_blocks dot(qa, qb) · sa · sb`.
/// The blocks' integer sums come from [`crate::simd`] when it is enabled; the result is
/// the same either way.
///
/// # Errors
/// [`MathError::DimensionMismatch`] if the lengths differ or do not match the scales.
pub fn dot_q8(a: &[i8], a_scales: &[f32], b: &[i8], b_scales: &[f32]) -> Result<f32> {
    if a.len() != b.len() {
        return Err(MathError::DimensionMismatch { expected: a.len(), found: b.len() });
    }
    let blocks = a.len() / BLOCK;
    if a.len() != blocks * BLOCK || a_scales.len() != blocks || b_scales.len() != blocks {
        return Err(MathError::DimensionMismatch { expected: blocks, found: a_scales.len().max(b_scales.len()) });
    }
    Ok(dot_q8_unchecked(a, a_scales, b, b_scales))
}

/// [`dot_q8`] without the length checks (the caller guarantees them).
pub(crate) fn dot_q8_unchecked(a: &[i8], a_scales: &[f32], b: &[i8], b_scales: &[f32]) -> f32 {
    row_dot(QuantRow::Q8(a), a_scales, b, b_scales)
}

/// The quants of one row: `Q8_0` values, or packed `Q4_0` bytes.
#[derive(Clone, Copy)]
pub(crate) enum QuantRow<'a> {
    Q8(&'a [i8]),
    Q4(&'a [u8]),
}

/// Dot product of a quantised row with a `Q8_0` vector: each block's exact integer sum,
/// times `a_k · b_k`, is added to lane `k mod 4` (multiply, then add: no FMA), and the
/// result is `(l0 + l1) + (l2 + l3)`. The SIMD kernels compute exactly this where
/// available, so all give the same bits.
fn row_dot(a: QuantRow<'_>, a_scales: &[f32], b: &[i8], b_scales: &[f32]) -> f32 {
    if let Some(v) = crate::simd::row_dot_quant(a, a_scales, b, b_scales) {
        return v;
    }
    let mut lanes = [0.0f32; 4];
    for (k, (sa, sb)) in a_scales.iter().zip(b_scales).enumerate() {
        let x = &b[k * BLOCK..(k + 1) * BLOCK];
        let sum = match a {
            QuantRow::Q8(q) => block_dot_portable(&q[k * BLOCK..(k + 1) * BLOCK], x),
            QuantRow::Q4(p) => block_dot_portable(&unpack_q4(&p[k * Q4_BLOCK_BYTES..(k + 1) * Q4_BLOCK_BYTES]), x),
        };
        lanes[k % 4] += sum as f32 * (sa * sb);
    }
    (lanes[0] + lanes[1]) + (lanes[2] + lanes[3])
}

/// Quantised rows times `t` `Q8_0` vectors stored one after another in `xs` (each
/// `cols` quants, scales likewise in `xs_scales`): `out[i · t + j]` gets exactly
/// [`row_dot`] of `row(i)` with vector `j`. The SIMD kernels read each weight block once
/// for several vectors.
fn rows_dot_multi<'a>(row: impl Fn(usize) -> (QuantRow<'a>, &'a [f32]), cols: usize, xs: &[i8], xs_scales: &[f32], t: usize, out: &mut [f32]) {
    if crate::simd::rows_dot_quant_multi(&row, xs, xs_scales, t, out) {
        return;
    }
    let n = cols / BLOCK;
    for (i, o) in out.chunks_exact_mut(t).enumerate() {
        let (a, a_scales) = row(i);
        for (j, v) in o.iter_mut().enumerate() {
            *v = row_dot(a, a_scales, &xs[j * cols..(j + 1) * cols], &xs_scales[j * n..(j + 1) * n]);
        }
    }
}

/// Validates the arguments of a `matvec_rows_multi` and returns the number of vectors.
fn check_multi(rows: usize, cols: usize, first: usize, xs: &[i8], xs_scales: &[f32], out: &[f32]) -> Result<usize> {
    if xs.is_empty() || !xs.len().is_multiple_of(cols) {
        return Err(MathError::DimensionMismatch { expected: cols, found: xs.len() });
    }
    let t = xs.len() / cols;
    if xs_scales.len() != xs.len() / BLOCK {
        return Err(MathError::DimensionMismatch { expected: xs.len() / BLOCK, found: xs_scales.len() });
    }
    if !out.len().is_multiple_of(t) {
        return Err(MathError::DimensionMismatch { expected: t, found: out.len() });
    }
    let n = out.len() / t;
    if n > 0 && first + n > rows {
        return Err(MathError::OutOfBounds { index: vec![first + n - 1], shape: crate::Shape::Matrix(rows, cols) });
    }
    Ok(t)
}

/// A row-major matrix of `Q8_0` rows (`cols` a multiple of [`BLOCK`]).
#[derive(Debug, Clone, PartialEq)]
pub struct Q8Matrix {
    quants: Store<i8>,
    scales: Store<f32>,
    rows: usize,
    cols: usize,
}

impl Q8Matrix {
    /// Builds a matrix from its parts: `rows · cols` quants and `rows · cols / BLOCK` scales,
    /// owned (`Vec`) or shared ([`Store::Shared`], e.g. a memory-mapped file).
    ///
    /// # Errors
    /// [`MathError::InvalidArgument`] if `cols` is 0 or not a multiple of [`BLOCK`], or a
    /// scale is negative or not finite; [`MathError::DimensionMismatch`] if a length is wrong.
    pub fn from_parts(quants: impl Into<Store<i8>>, scales: impl Into<Store<f32>>, rows: usize, cols: usize) -> Result<Self> {
        let (quants, scales) = (quants.into(), scales.into());
        if cols == 0 || !cols.is_multiple_of(BLOCK) {
            return Err(MathError::InvalidArgument { reason: format!("{cols} columns are not a positive multiple of {BLOCK}") });
        }
        let n = rows.checked_mul(cols).ok_or_else(|| MathError::InvalidArgument { reason: "matrix too large".into() })?;
        if quants.len() != n {
            return Err(MathError::DimensionMismatch { expected: n, found: quants.len() });
        }
        if scales.len() != n / BLOCK {
            return Err(MathError::DimensionMismatch { expected: n / BLOCK, found: scales.len() });
        }
        if let Some(bad) = scales.iter().find(|s| !(s.is_finite() && **s >= 0.0)) {
            return Err(MathError::InvalidArgument { reason: format!("invalid scale {bad}") });
        }
        Ok(Self { quants, scales, rows, cols })
    }

    /// Quantises a row-major `f32` matrix.
    ///
    /// # Errors
    /// As [`quantize_q8`]; [`MathError::DimensionMismatch`] if `values.len() != rows · cols`.
    pub fn quantize(values: &[f32], rows: usize, cols: usize) -> Result<Self> {
        if values.len() != rows * cols {
            return Err(MathError::DimensionMismatch { expected: rows * cols, found: values.len() });
        }
        let (mut q, mut s) = (Vec::new(), Vec::new());
        quantize_q8(values, &mut q, &mut s)?;
        Self::from_parts(q, s, rows, cols)
    }

    /// Rows.
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// Columns.
    pub fn cols(&self) -> usize {
        self.cols
    }

    /// Whether the quants and scales are shared ([`Store::Shared`], e.g. a memory map).
    pub fn is_shared(&self) -> bool {
        self.quants.is_shared() && self.scales.is_shared()
    }

    /// The quants, row-major (`rows · cols`).
    pub fn quants(&self) -> &[i8] {
        &self.quants
    }

    /// The block scales, row-major (`rows · cols / BLOCK`).
    pub fn scales(&self) -> &[f32] {
        &self.scales
    }

    fn row_quants(&self, r: usize) -> &[i8] {
        &self.quants[r * self.cols..(r + 1) * self.cols]
    }

    fn row_scales(&self, r: usize) -> &[f32] {
        let b = self.cols / BLOCK;
        &self.scales[r * b..(r + 1) * b]
    }

    fn check_row(&self, r: usize) -> Result<()> {
        if r < self.rows {
            Ok(())
        } else {
            Err(MathError::OutOfBounds { index: vec![r], shape: crate::Shape::Matrix(self.rows, self.cols) })
        }
    }

    /// Writes row `r`, dequantised, into `out` (`cols` long).
    ///
    /// # Errors
    /// [`MathError::OutOfBounds`] if `r ≥ rows`; [`MathError::DimensionMismatch`] if
    /// `out.len() != cols`.
    pub fn dequantize_row(&self, r: usize, out: &mut [f32]) -> Result<()> {
        self.check_row(r)?;
        if out.len() != self.cols {
            return Err(MathError::DimensionMismatch { expected: self.cols, found: out.len() });
        }
        for ((o, q), s) in out.chunks_exact_mut(BLOCK).zip(self.row_quants(r).chunks_exact(BLOCK)).zip(self.row_scales(r)) {
            for (v, &qi) in o.iter_mut().zip(q) {
                *v = f32::from(qi) * s;
            }
        }
        Ok(())
    }

    /// A new matrix of the given rows of this one, in that order, stored exactly as here.
    ///
    /// # Errors
    /// [`MathError::EmptyTensor`] if `rows` is empty; [`MathError::OutOfBounds`] if a row
    /// is out of range.
    pub fn select_rows(&self, rows: &[usize]) -> Result<Self> {
        if rows.is_empty() {
            return Err(MathError::EmptyTensor);
        }
        let (mut quants, mut scales) = (Vec::with_capacity(rows.len() * self.cols), Vec::with_capacity(rows.len() * self.cols / BLOCK));
        for &r in rows {
            self.check_row(r)?;
            quants.extend_from_slice(self.row_quants(r));
            scales.extend_from_slice(self.row_scales(r));
        }
        Ok(Self { quants: quants.into(), scales: scales.into(), rows: rows.len(), cols: self.cols })
    }

    /// Rows `first .. first + out.len()` times a quantised vector `x` (`cols` quants and
    /// `cols / BLOCK` scales): `out[i] = row(first + i) · x`.
    ///
    /// # Errors
    /// [`MathError::OutOfBounds`] if the rows run past the matrix;
    /// [`MathError::DimensionMismatch`] if `x` or its scales have the wrong length.
    pub fn matvec_rows(&self, first: usize, x: &[i8], x_scales: &[f32], out: &mut [f32]) -> Result<()> {
        if out.is_empty() {
            return Ok(());
        }
        self.check_row(first + out.len() - 1)?;
        if x.len() != self.cols {
            return Err(MathError::DimensionMismatch { expected: self.cols, found: x.len() });
        }
        if x_scales.len() != self.cols / BLOCK {
            return Err(MathError::DimensionMismatch { expected: self.cols / BLOCK, found: x_scales.len() });
        }
        for (i, o) in out.iter_mut().enumerate() {
            *o = row_dot(QuantRow::Q8(self.row_quants(first + i)), self.row_scales(first + i), x, x_scales);
        }
        Ok(())
    }

    /// Rows `first .. first + n` times `t` quantised vectors stored one after another in
    /// `xs` (`t · cols` quants, `t · cols / BLOCK` scales), with `n = out.len() / t`:
    /// `out[i · t + j] = row(first + i) · x_j`, bit for bit what [`Q8Matrix::matvec_rows`]
    /// gives for each vector alone. Each weight row is read once for all `t` vectors, so a
    /// few tokens cost little more than one.
    ///
    /// # Errors
    /// [`MathError::OutOfBounds`] if the rows run past the matrix;
    /// [`MathError::DimensionMismatch`] if `xs` is empty or not a whole number of rows, its
    /// scales have the wrong length, or `out.len()` is not a multiple of `t`.
    pub fn matvec_rows_multi(&self, first: usize, xs: &[i8], xs_scales: &[f32], out: &mut [f32]) -> Result<()> {
        let t = check_multi(self.rows, self.cols, first, xs, xs_scales, out)?;
        if !out.is_empty() {
            rows_dot_multi(|i| (QuantRow::Q8(self.row_quants(first + i)), self.row_scales(first + i)), self.cols, xs, xs_scales, t, out);
        }
        Ok(())
    }

    /// Memory held by the quants and scales, in bytes.
    pub fn bytes(&self) -> usize {
        self.quants.len() + 4 * self.scales.len()
    }
}

/// Bytes of one `Q4_0` block: 32 four-bit values, two per byte.
pub const Q4_BLOCK_BYTES: usize = BLOCK / 2;

/// Quantises `values` (length a multiple of [`BLOCK`]) to 4 bits (`Q4_0`): per block, the
/// value of largest magnitude `m` gives `scale = |m| / 8`, and
/// `q = clamp(round(v / scale), −8, 7)` with the sign chosen so that `m` maps to `−8`
/// exactly. Byte `i` of a block holds `q[i] + 8` in its low nibble and `q[i + 16] + 8` in
/// its high nibble. `scales` gets the signed step (`m / −8`), so `v ≈ q · scale`.
///
/// # Errors
/// As [`quantize_q8`].
pub fn quantize_q4(values: &[f32], packed: &mut Vec<u8>, scales: &mut Vec<f32>) -> Result<()> {
    if !values.len().is_multiple_of(BLOCK) {
        return Err(MathError::InvalidArgument { reason: format!("length {} is not a multiple of {BLOCK}", values.len()) });
    }
    if let Some(bad) = values.iter().find(|v| !v.is_finite()) {
        return Err(MathError::InvalidArgument { reason: format!("cannot quantise {bad}") });
    }
    packed.clear();
    scales.clear();
    packed.reserve(values.len() / 2);
    scales.reserve(values.len() / BLOCK);
    for block in values.chunks_exact(BLOCK) {
        let m = block.iter().fold(0.0f32, |m, &v| if v.abs() > m.abs() { v } else { m });
        let scale = m / -8.0;
        let inv = if scale == 0.0 { 0.0 } else { 1.0 / scale };
        let q = |v: f32| ((v * inv).round().clamp(-8.0, 7.0) as i8 + 8) as u8;
        for i in 0..Q4_BLOCK_BYTES {
            packed.push(q(block[i]) | (q(block[i + Q4_BLOCK_BYTES]) << 4));
        }
        scales.push(scale);
    }
    Ok(())
}

/// Candidate steps of [`quantize_q4_weighted`]: the largest-magnitude value `m` of a block
/// maps to `m / scale = d` for `d` in these (in tenths: −9.0 … −6.5 and 6.5 … 7.5).
const Q4_CANDIDATES: [i32; 37] = [
    -90, -89, -88, -87, -86, -85, -84, -83, -82, -81, -80, -79, -78, -77, -76, -75, -74, -73, -72, -71, -70, -69, -68, -67,
    -66, -65, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75,
];

/// Like [`quantize_q4`] (the same `Q4_0` layout), but each block's scale is chosen to make
/// the **weighted** error `Σ wᵢ (vᵢ − qᵢ · scale)²` small, with `weights` (one per value,
/// ≥ 0) saying how much each value matters, e.g. the mean square of the activation it is
/// multiplied with.
///
/// Per block, several roundings are tried (the largest-magnitude value mapped to −9 … −6.5
/// or 6.5 … 7.5 steps, clipped to −8 … 7). For each, the scale is the weighted
/// least-squares fit `Σ wvq / Σ wq²` of those quants. [`quantize_q4`]'s own result is a
/// candidate too, so the weighted error is never larger than its. Deterministic.
///
/// # Errors
/// [`MathError::DimensionMismatch`] if `weights` and `values` differ in length;
/// [`MathError::InvalidArgument`] as [`quantize_q4`], or if a weight is negative or not
/// finite.
pub fn quantize_q4_weighted(values: &[f32], weights: &[f32], packed: &mut Vec<u8>, scales: &mut Vec<f32>) -> Result<()> {
    if weights.len() != values.len() {
        return Err(MathError::DimensionMismatch { expected: values.len(), found: weights.len() });
    }
    if let Some(bad) = weights.iter().find(|w| !(w.is_finite() && **w >= 0.0)) {
        return Err(MathError::InvalidArgument { reason: format!("weight {bad} must be finite and non-negative") });
    }
    // the plain quantisation, which also validates the values and fills the layout
    quantize_q4(values, packed, scales)?;
    let mut q = [0i8; BLOCK];
    let mut best_q = [0i8; BLOCK];
    for (b, (block, w)) in values.chunks_exact(BLOCK).zip(weights.chunks_exact(BLOCK)).enumerate() {
        let m = block.iter().fold(0.0f32, |m, &v| if v.abs() > m.abs() { v } else { m });
        if m == 0.0 {
            continue; // all zero: the plain result is exact
        }
        let error = |q: &[i8; BLOCK], scale: f32| -> f64 {
            block.iter().zip(w).zip(q).map(|((&v, &wi), &qi)| wi as f64 * (v as f64 - qi as f64 * scale as f64).powi(2)).sum()
        };
        // the plain candidate, as quantize_q4 stored it
        let plain = unpack_q4(&packed[b * Q4_BLOCK_BYTES..][..Q4_BLOCK_BYTES]);
        let mut best_scale = scales[b];
        let mut best = error(&plain, best_scale);
        best_q.copy_from_slice(&plain);
        for &tenths in &Q4_CANDIDATES {
            let inv = tenths as f32 / 10.0 / m;
            for (qi, &v) in q.iter_mut().zip(block) {
                *qi = (v * inv).round().clamp(-8.0, 7.0) as i8;
            }
            let (num, den) = block.iter().zip(w).zip(&q).fold((0.0f64, 0.0f64), |(n, d), ((&v, &wi), &qi)| {
                (n + wi as f64 * v as f64 * qi as f64, d + wi as f64 * (qi as f64).powi(2))
            });
            if den == 0.0 {
                continue;
            }
            let scale = (num / den) as f32;
            let e = error(&q, scale);
            if e < best {
                (best, best_scale) = (e, scale);
                best_q = q;
            }
        }
        scales[b] = best_scale;
        let out = &mut packed[b * Q4_BLOCK_BYTES..][..Q4_BLOCK_BYTES];
        for (i, byte) in out.iter_mut().enumerate() {
            *byte = (best_q[i] + 8) as u8 | (((best_q[i + Q4_BLOCK_BYTES] + 8) as u8) << 4);
        }
    }
    Ok(())
}

/// The 32 signed values of one packed `Q4_0` block.
fn unpack_q4(block: &[u8]) -> [i8; BLOCK] {
    let mut out = [0i8; BLOCK];
    for (i, &b) in block.iter().enumerate() {
        out[i] = (b & 0x0F) as i8 - 8;
        out[i + Q4_BLOCK_BYTES] = (b >> 4) as i8 - 8;
    }
    out
}

/// A row-major matrix of `Q4_0` rows (`cols` a multiple of [`BLOCK`]).
#[derive(Debug, Clone, PartialEq)]
pub struct Q4Matrix {
    packed: Store<u8>,
    scales: Store<f32>,
    rows: usize,
    cols: usize,
}

impl Q4Matrix {
    /// Builds a matrix from its parts: `rows · cols / 2` packed bytes and
    /// `rows · cols / BLOCK` scales.
    ///
    /// Like [`Q8Matrix::from_parts`], the parts may be owned or shared.
    ///
    /// # Errors
    /// [`MathError::InvalidArgument`] if `cols` is 0 or not a multiple of [`BLOCK`], or a
    /// scale is not finite; [`MathError::DimensionMismatch`] if a length is wrong.
    pub fn from_parts(packed: impl Into<Store<u8>>, scales: impl Into<Store<f32>>, rows: usize, cols: usize) -> Result<Self> {
        let (packed, scales) = (packed.into(), scales.into());
        if cols == 0 || !cols.is_multiple_of(BLOCK) {
            return Err(MathError::InvalidArgument { reason: format!("{cols} columns are not a positive multiple of {BLOCK}") });
        }
        let n = rows.checked_mul(cols).ok_or_else(|| MathError::InvalidArgument { reason: "matrix too large".into() })?;
        if packed.len() != n / 2 {
            return Err(MathError::DimensionMismatch { expected: n / 2, found: packed.len() });
        }
        if scales.len() != n / BLOCK {
            return Err(MathError::DimensionMismatch { expected: n / BLOCK, found: scales.len() });
        }
        if let Some(bad) = scales.iter().find(|s| !s.is_finite()) {
            return Err(MathError::InvalidArgument { reason: format!("invalid scale {bad}") });
        }
        Ok(Self { packed, scales, rows, cols })
    }

    /// Quantises a row-major `f32` matrix.
    ///
    /// # Errors
    /// As [`quantize_q4`]; [`MathError::DimensionMismatch`] if `values.len() != rows · cols`.
    pub fn quantize(values: &[f32], rows: usize, cols: usize) -> Result<Self> {
        if values.len() != rows * cols {
            return Err(MathError::DimensionMismatch { expected: rows * cols, found: values.len() });
        }
        let (mut p, mut s) = (Vec::new(), Vec::new());
        quantize_q4(values, &mut p, &mut s)?;
        Self::from_parts(p, s, rows, cols)
    }

    /// Rows.
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// Columns.
    pub fn cols(&self) -> usize {
        self.cols
    }

    /// Memory held by the packed values and scales, in bytes.
    pub fn bytes(&self) -> usize {
        self.packed.len() + 4 * self.scales.len()
    }

    /// Whether the packed values and scales are shared ([`Store::Shared`], e.g. a memory map).
    pub fn is_shared(&self) -> bool {
        self.packed.is_shared() && self.scales.is_shared()
    }

    /// The packed 4-bit values: 16 bytes per block of 32, row by row; byte `i` of a block
    /// holds value `i` (low nibble) and value `i + 16` (high nibble), each stored `+ 8`.
    pub fn packed(&self) -> &[u8] {
        &self.packed
    }

    /// One scale per block of 32 values, row by row.
    pub fn scales(&self) -> &[f32] {
        &self.scales
    }

    fn check_row(&self, r: usize) -> Result<()> {
        if r < self.rows {
            Ok(())
        } else {
            Err(MathError::OutOfBounds { index: vec![r], shape: crate::Shape::Matrix(self.rows, self.cols) })
        }
    }

    fn row(&self, r: usize) -> (&[u8], &[f32]) {
        let b = self.cols / BLOCK;
        (&self.packed[r * self.cols / 2..(r + 1) * self.cols / 2], &self.scales[r * b..(r + 1) * b])
    }

    /// Writes row `r`, dequantised, into `out` (`cols` long).
    ///
    /// # Errors
    /// [`MathError::OutOfBounds`] if `r ≥ rows`; [`MathError::DimensionMismatch`] if
    /// `out.len() != cols`.
    pub fn dequantize_row(&self, r: usize, out: &mut [f32]) -> Result<()> {
        self.check_row(r)?;
        if out.len() != self.cols {
            return Err(MathError::DimensionMismatch { expected: self.cols, found: out.len() });
        }
        let (packed, scales) = self.row(r);
        for ((o, block), s) in out.chunks_exact_mut(BLOCK).zip(packed.chunks_exact(Q4_BLOCK_BYTES)).zip(scales) {
            for (v, q) in o.iter_mut().zip(unpack_q4(block)) {
                *v = f32::from(q) * s;
            }
        }
        Ok(())
    }

    /// A new matrix of the given rows of this one, in that order, stored exactly as here.
    ///
    /// # Errors
    /// [`MathError::EmptyTensor`] if `rows` is empty; [`MathError::OutOfBounds`] if a row
    /// is out of range.
    pub fn select_rows(&self, rows: &[usize]) -> Result<Self> {
        if rows.is_empty() {
            return Err(MathError::EmptyTensor);
        }
        let (mut packed, mut scales) = (Vec::with_capacity(rows.len() * self.cols / 2), Vec::with_capacity(rows.len() * self.cols / BLOCK));
        for &r in rows {
            self.check_row(r)?;
            let (p, s) = self.row(r);
            packed.extend_from_slice(p);
            scales.extend_from_slice(s);
        }
        Ok(Self { packed: packed.into(), scales: scales.into(), rows: rows.len(), cols: self.cols })
    }

    /// Rows `first .. first + out.len()` times an 8-bit quantised vector `x` (see
    /// [`quantize_q8`]): `out[i] = row(first + i) · x`, with exact integer block sums.
    ///
    /// # Errors
    /// [`MathError::OutOfBounds`] if the rows run past the matrix;
    /// [`MathError::DimensionMismatch`] if `x` or its scales have the wrong length.
    pub fn matvec_rows(&self, first: usize, x: &[i8], x_scales: &[f32], out: &mut [f32]) -> Result<()> {
        if out.is_empty() {
            return Ok(());
        }
        self.check_row(first + out.len() - 1)?;
        if x.len() != self.cols {
            return Err(MathError::DimensionMismatch { expected: self.cols, found: x.len() });
        }
        if x_scales.len() != self.cols / BLOCK {
            return Err(MathError::DimensionMismatch { expected: self.cols / BLOCK, found: x_scales.len() });
        }
        for (i, o) in out.iter_mut().enumerate() {
            let (packed, scales) = self.row(first + i);
            *o = row_dot(QuantRow::Q4(packed), scales, x, x_scales);
        }
        Ok(())
    }

    /// [`Q8Matrix::matvec_rows_multi`] for `Q4_0` rows: `out[i · t + j] = row(first + i) · x_j`,
    /// bit for bit what [`Q4Matrix::matvec_rows`] gives for each vector alone.
    ///
    /// # Errors
    /// As [`Q8Matrix::matvec_rows_multi`].
    pub fn matvec_rows_multi(&self, first: usize, xs: &[i8], xs_scales: &[f32], out: &mut [f32]) -> Result<()> {
        let t = check_multi(self.rows, self.cols, first, xs, xs_scales, out)?;
        if !out.is_empty() {
            rows_dot_multi(
                |i| {
                    let (packed, scales) = self.row(first + i);
                    (QuantRow::Q4(packed), scales)
                },
                self.cols,
                xs,
                xs_scales,
                t,
                out,
            );
        }
        Ok(())
    }
}
