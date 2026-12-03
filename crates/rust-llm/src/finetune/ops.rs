//! Differentiable operations of the Qwen3 decoder. Tokens are rows: a value is
//! `[tokens, width]`, and several sequences are simply concatenated.

use std::ops::Range;
use std::rc::Rc;
use std::sync::Mutex;

use rust_grad::{is_grad_enabled, Var};
use rust_math::blas::gemm_acc;
use rust_math::parallel::for_each_chunk;
use rust_math::vmath::exp_slice;
use rust_math::{Float, MathError, Result, Tensor};

use crate::qwen3::Matrix;

/// A weight matrix `[rows, cols]` that is not trained.
pub trait FrozenMatrix<T: Float>: Sync {
    /// Rows (output width).
    fn rows(&self) -> usize;
    /// Columns (input width).
    fn cols(&self) -> usize;
    /// `out[t] = W · x[t]` for every token (`x`: `t × cols`, `out`: `t × rows`).
    fn forward(&self, x: &[T], out: &mut [T]);
    /// `out[t] = Wᵀ · g[t]` for every token (`g`: `t × rows`, `out`: `t × cols`).
    fn backward(&self, g: &[T], out: &mut [T]);
    /// Writes row `r` into `out` (`cols` long).
    fn row_into(&self, r: usize, out: &mut [T]);
}

/// Rows converted to floats at a time in [`FrozenMatrix::backward`].
const BACKWARD_ROWS: usize = 128;
/// Tokens per parallel task there (each task packs the weights again, so not too few).
const BACKWARD_TOKENS: usize = 64;

/// `out = G · W` where `row(r, buf)` yields row `r` of `W`. The split into tasks is fixed,
/// so the result does not depend on the number of threads.
fn transposed_product<T: Float>(rows: usize, cols: usize, g: &[T], out: &mut [T], row: impl Fn(usize, &mut [T]) + Sync) {
    let t = g.len() / rows;
    out.fill(T::ZERO);
    let mut w = vec![T::ZERO; BACKWARD_ROWS.min(rows) * cols];
    let mut gb = vec![T::ZERO; t * BACKWARD_ROWS.min(rows)];
    for first in (0..rows).step_by(BACKWARD_ROWS) {
        let n = BACKWARD_ROWS.min(rows - first);
        let w = &mut w[..n * cols];
        for_each_chunk(w, 16 * cols, |ci, chunk| {
            for (k, r) in chunk.chunks_exact_mut(cols).enumerate() {
                row(first + 16 * ci + k, r);
            }
        });
        let (w, gb) = (&*w, &mut gb[..t * n]);
        for (dst, src) in gb.chunks_exact_mut(n).zip(g.chunks_exact(rows)) {
            dst.copy_from_slice(&src[first..first + n]);
        }
        let gb = &*gb;
        for_each_chunk(out, BACKWARD_TOKENS * cols, |ci, chunk| {
            let tc = chunk.len() / cols;
            gemm_acc(&gb[ci * BACKWARD_TOKENS * n..][..tc * n], w, chunk, tc, n, cols).expect("block sizes match");
        });
    }
}

impl FrozenMatrix<f32> for Matrix {
    fn rows(&self) -> usize {
        Matrix::rows(self)
    }
    fn cols(&self) -> usize {
        Matrix::cols(self)
    }
    fn forward(&self, x: &[f32], out: &mut [f32]) {
        self.matmul(x, out);
    }
    fn backward(&self, g: &[f32], out: &mut [f32]) {
        transposed_product(Matrix::rows(self), Matrix::cols(self), g, out, |r, buf| Matrix::row_into(self, r, buf));
    }
    fn row_into(&self, r: usize, out: &mut [f32]) {
        Matrix::row_into(self, r, out);
    }
}

/// A frozen matrix of plain floats, row-major (used in `f64` to check gradients).
#[derive(Debug, Clone)]
pub struct Dense<T> {
    data: Vec<T>,
    cols: usize,
}

impl<T: Float> Dense<T> {
    /// A matrix with `cols` columns.
    ///
    /// # Errors
    /// [`MathError::InvalidArgument`] if `data` is empty or not a whole number of rows.
    pub fn new(data: Vec<T>, cols: usize) -> Result<Self> {
        if cols == 0 || data.is_empty() || !data.len().is_multiple_of(cols) {
            return Err(MathError::InvalidArgument { reason: format!("{} values do not form rows of {cols}", data.len()) });
        }
        Ok(Self { data, cols })
    }

    /// `matrix`, converted.
    pub fn from_matrix(matrix: &Matrix) -> Self {
        let (rows, cols) = (matrix.rows(), matrix.cols());
        let mut row = vec![0.0f32; cols];
        let mut data = Vec::with_capacity(rows * cols);
        for r in 0..rows {
            matrix.row_into(r, &mut row);
            data.extend(row.iter().map(|&v| T::from_f64(f64::from(v))));
        }
        Self { data, cols }
    }
}

impl<T: Float> FrozenMatrix<T> for Dense<T> {
    fn rows(&self) -> usize {
        self.data.len() / self.cols
    }
    fn cols(&self) -> usize {
        self.cols
    }
    fn forward(&self, x: &[T], out: &mut [T]) {
        let rows = self.rows();
        for (o, x) in out.chunks_exact_mut(rows).zip(x.chunks_exact(self.cols)) {
            o.fill(T::ZERO);
            gemm_acc(&self.data, x, o, rows, self.cols, 1).expect("sizes match");
        }
    }
    fn backward(&self, g: &[T], out: &mut [T]) {
        transposed_product(self.rows(), self.cols, g, out, |r, buf| self.row_into(r, buf));
    }
    fn row_into(&self, r: usize, out: &mut [T]) {
        out.copy_from_slice(&self.data[r * self.cols..(r + 1) * self.cols]);
    }
}

/// `[tokens, width]` of a value.
fn dims<T: Float>(x: &Tensor<T>, width: usize) -> Result<usize> {
    let d = x.shape().dims();
    match d.as_slice() {
        [t, w] if *w == width => Ok(*t),
        _ => Err(MathError::DimensionMismatch { expected: width, found: d.last().copied().unwrap_or(0) }),
    }
}

/// `W · x` for every token, with a frozen `W`.
///
/// # Errors
/// [`MathError::DimensionMismatch`] if `x` is not `[tokens, W.cols()]`.
pub fn frozen_linear<T: Float>(w: &Rc<dyn FrozenMatrix<T>>, x: &Var<T>) -> Result<Var<T>> {
    let (rows, cols) = (w.rows(), w.cols());
    let t = dims(&x.value(), cols)?;
    let mut out = vec![T::ZERO; t * rows];
    w.forward(x.value().as_slice(), &mut out);
    let w = Rc::clone(w);
    Ok(Var::custom(Tensor::new([t, rows], out)?, vec![x.clone()], move |g, _, _| {
        let mut dx = vec![T::ZERO; t * cols];
        w.backward(g.as_slice(), &mut dx);
        Ok(vec![Tensor::new([t, cols], dx)?])
    }))
}

/// `1 / √(mean(x²) + eps)`.
fn rms_scale<T: Float>(x: &[T], eps: f64) -> f64 {
    let mean = x.iter().map(|v| v.to_f64() * v.to_f64()).sum::<f64>() / x.len() as f64;
    1.0 / (mean + eps).sqrt()
}

/// RMSNorm of every `weight.len()` consecutive values (a whole token, or one head), with a
/// frozen weight.
///
/// # Errors
/// [`MathError::DimensionMismatch`] if the last axis is not a multiple of `weight.len()`.
pub fn rms_norm<T: Float>(x: &Var<T>, weight: &Rc<[T]>, eps: f64) -> Result<Var<T>> {
    let n = weight.len();
    let width = x.shape().dims().last().copied().unwrap_or(0);
    if n == 0 || !width.is_multiple_of(n) {
        return Err(MathError::DimensionMismatch { expected: n, found: width });
    }
    let mut out = x.value().as_slice().to_vec();
    for row in out.chunks_exact_mut(n) {
        let scale = T::from_f64(rms_scale(row, eps));
        for (v, &w) in row.iter_mut().zip(weight.iter()) {
            *v = *v * scale * w;
        }
    }
    let weight = Rc::clone(weight);
    Ok(Var::custom(Tensor::new(x.shape(), out)?, vec![x.clone()], move |g, inputs, _| {
        // y = x·s·w with s = (mean(x²) + eps)^(−½): dx = s·w·g − x · s³/n · Σ g·w·x
        let mut dx = vec![T::ZERO; g.len()];
        for ((dx, g), x) in dx.chunks_exact_mut(n).zip(g.as_slice().chunks_exact(n)).zip(inputs[0].as_slice().chunks_exact(n)) {
            let s = rms_scale(x, eps);
            let along: f64 = (0..n).map(|i| g[i].to_f64() * weight[i].to_f64() * x[i].to_f64()).sum();
            let (s1, s3) = (T::from_f64(s), T::from_f64(s * s * s / n as f64 * along));
            for i in 0..n {
                dx[i] = s1 * weight[i] * g[i] - x[i] * s3;
            }
        }
        Ok(vec![Tensor::new(inputs[0].shape().clone(), dx)?])
    }))
}

/// Cosines and sines of the rotary position embedding, for the position of every token.
#[derive(Debug, Clone)]
pub struct RopeTable<T> {
    /// `(cos, sin)`, `tokens × head_dim / 2`.
    angles: Vec<(T, T)>,
    half: usize,
}

impl<T: Float> RopeTable<T> {
    /// For tokens at `positions` and the model's inverse frequencies.
    pub fn new(positions: impl Iterator<Item = usize>, inv_freq: &[f64]) -> Self {
        let angle = |pos: usize, f: f64| {
            let (sin, cos) = (pos as f64 * f).sin_cos();
            (T::from_f64(cos), T::from_f64(sin))
        };
        Self { angles: positions.flat_map(|p| inv_freq.iter().map(move |&f| angle(p, f))).collect(), half: inv_freq.len() }
    }

    fn rotate(&self, x: &mut [T], heads: usize, backwards: bool) {
        let hd = 2 * self.half;
        for (token, angles) in x.chunks_exact_mut(heads * hd).zip(self.angles.chunks_exact(self.half)) {
            for head in token.chunks_exact_mut(hd) {
                for (i, &(cos, sin)) in angles.iter().enumerate() {
                    let sin = if backwards { -sin } else { sin };
                    let (a, b) = (head[i], head[i + self.half]);
                    head[i] = a * cos - b * sin;
                    head[i + self.half] = b * cos + a * sin;
                }
            }
        }
    }
}

/// Rotates every head of `x` (`[tokens, heads · head_dim]`).
///
/// # Errors
/// [`MathError::DimensionMismatch`] if `x` does not match the table.
pub fn rope<T: Float>(x: &Var<T>, table: &Rc<RopeTable<T>>) -> Result<Var<T>> {
    let hd = 2 * table.half;
    let width = x.shape().dims().last().copied().unwrap_or(0);
    let t = dims(&x.value(), width)?;
    if hd == 0 || !width.is_multiple_of(hd) || t * table.half != table.angles.len() {
        return Err(MathError::DimensionMismatch { expected: hd, found: width });
    }
    let heads = width / hd;
    let mut out = x.value().as_slice().to_vec();
    table.rotate(&mut out, heads, false);
    let table = Rc::clone(table);
    Ok(Var::custom(Tensor::new([t, width], out)?, vec![x.clone()], move |g, _, _| {
        let mut dx = g.as_slice().to_vec();
        table.rotate(&mut dx, heads, true); // the inverse of a rotation is its transpose
        Ok(vec![Tensor::new([t, width], dx)?])
    }))
}

/// Sizes of the attention heads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Heads {
    /// Query heads.
    pub queries: usize,
    /// Key/value heads (divides `queries`).
    pub keys: usize,
    /// Width of one head.
    pub dim: usize,
}

/// One head of one sequence, copied out of the concatenated values: `rows` tokens from
/// `first`, columns `head · dim ..`.
fn gather<T: Float>(x: &[T], width: usize, first: usize, rows: usize, head: usize, dim: usize) -> Vec<T> {
    (first..first + rows).flat_map(|r| x[r * width + head * dim..][..dim].iter().copied()).collect()
}

fn transpose<T: Float>(m: &[T], cols: usize) -> Vec<T> {
    let rows = m.len() / cols;
    (0..cols).flat_map(|c| (0..rows).map(move |r| m[r * cols + c])).collect()
}

/// `A(m×k) · B(k×n)`.
fn product<T: Float>(a: &[T], b: &[T], m: usize, k: usize, n: usize) -> Vec<T> {
    let mut out = vec![T::ZERO; m * n];
    gemm_acc(a, b, &mut out, m, k, n).expect("sizes match");
    out
}

/// Causal attention probabilities, `t × t`, zero above the diagonal.
fn probabilities<T: Float>(q: &[T], k: &[T], t: usize, dim: usize) -> Vec<T> {
    let scale = T::from_f64(1.0 / (dim as f64).sqrt());
    let mut p = product(q, &transpose(k, dim), t, dim, t);
    for (i, row) in p.chunks_exact_mut(t).enumerate() {
        let (seen, future) = row.split_at_mut(i + 1);
        future.fill(T::ZERO);
        let max = seen.iter().fold(T::NEG_INFINITY, |m, &v| if v > m { v } else { m });
        seen.iter_mut().for_each(|v| *v = (*v - max) * scale);
        exp_slice(seen);
        let inv = T::from_f64(1.0 / seen.iter().map(|v| v.to_f64()).sum::<f64>());
        seen.iter_mut().for_each(|v| *v = *v * inv);
    }
    p
}

/// Grouped-query causal attention within each sequence (`segments` are ranges of tokens that
/// cover all tokens in order): `softmax(q·kᵀ / √dim) · v`, as `[tokens, queries · dim]`.
///
/// # Errors
/// [`MathError::DimensionMismatch`] if a value has the wrong width or the segments do not
/// cover the tokens.
pub fn attention<T: Float>(q: &Var<T>, k: &Var<T>, v: &Var<T>, segments: &Rc<[Range<usize>]>, heads: Heads) -> Result<Var<T>> {
    let Heads { queries, keys, dim } = heads;
    let (qw, kw) = (queries * dim, keys * dim);
    let t = dims(&q.value(), qw)?;
    if dims(&k.value(), kw)? != t || dims(&v.value(), kw)? != t {
        return Err(MathError::DimensionMismatch { expected: t, found: k.shape().dims()[0] });
    }
    let end = segments.iter().try_fold(0, |at, s| (s.start == at && s.end > at).then_some(s.end));
    if end != Some(t) {
        return Err(MathError::DimensionMismatch { expected: t, found: end.unwrap_or(0) });
    }
    let group = queries / keys;
    let mut out = vec![T::ZERO; t * qw];
    {
        let (q, k, v) = (q.value(), k.value(), v.value());
        let (q, k, v) = (q.as_slice(), k.as_slice(), v.as_slice());
        for s in segments.iter() {
            let n = s.len();
            let mut by_head = vec![T::ZERO; queries * n * dim];
            for_each_chunk(&mut by_head, n * dim, |h, chunk| {
                let hq = gather(q, qw, s.start, n, h, dim);
                let hk = gather(k, kw, s.start, n, h / group, dim);
                let hv = gather(v, kw, s.start, n, h / group, dim);
                let p = probabilities(&hq, &hk, n, dim);
                gemm_acc(&p, &hv, chunk, n, n, dim).expect("sizes match");
            });
            for (h, values) in by_head.chunks_exact(n * dim).enumerate() {
                for (r, row) in values.chunks_exact(dim).enumerate() {
                    out[(s.start + r) * qw + h * dim..][..dim].copy_from_slice(row);
                }
            }
        }
    }
    let segments = Rc::clone(segments);
    Ok(Var::custom(Tensor::new([t, qw], out)?, vec![q.clone(), k.clone(), v.clone()], move |g, x, _| {
        let (g, q, k, v) = (g.as_slice(), x[0].as_slice(), x[1].as_slice(), x[2].as_slice());
        let scale = T::from_f64(1.0 / (dim as f64).sqrt());
        let (mut dq, mut dk, mut dv) = (vec![T::ZERO; t * qw], vec![T::ZERO; t * kw], vec![T::ZERO; t * kw]);
        for s in segments.iter() {
            let n = s.len();
            // per head: dq, dk, dv (n × dim each)
            let mut by_head = vec![T::ZERO; queries * 3 * n * dim];
            for_each_chunk(&mut by_head, 3 * n * dim, |h, chunk| {
                let hq = gather(q, qw, s.start, n, h, dim);
                let hk = gather(k, kw, s.start, n, h / group, dim);
                let hv = gather(v, kw, s.start, n, h / group, dim);
                let hg = gather(g, qw, s.start, n, h, dim);
                let p = probabilities(&hq, &hk, n, dim);
                // ∂probabilities = g·vᵀ, then through the softmax of every row
                let mut ds = product(&hg, &transpose(&hv, dim), n, dim, n);
                for (d, p) in ds.chunks_exact_mut(n).zip(p.chunks_exact(n)) {
                    let mean = T::from_f64(d.iter().zip(p).map(|(d, p)| d.to_f64() * p.to_f64()).sum());
                    for (d, &p) in d.iter_mut().zip(p) {
                        *d = p * (*d - mean) * scale;
                    }
                }
                let (cq, rest) = chunk.split_at_mut(n * dim);
                let (ck, cv) = rest.split_at_mut(n * dim);
                gemm_acc(&ds, &hk, cq, n, n, dim).expect("sizes match");
                gemm_acc(&transpose(&ds, n), &hq, ck, n, n, dim).expect("sizes match");
                gemm_acc(&transpose(&p, n), &hg, cv, n, n, dim).expect("sizes match");
            });
            for (h, values) in by_head.chunks_exact(3 * n * dim).enumerate() {
                let parts = values.chunks_exact(n * dim).zip([(&mut dq, qw, h), (&mut dk, kw, h / group), (&mut dv, kw, h / group)]);
                for (part, (total, width, head)) in parts {
                    for (r, row) in part.chunks_exact(dim).enumerate() {
                        for (a, &b) in total[(s.start + r) * width + head * dim..][..dim].iter_mut().zip(row) {
                            *a = *a + b;
                        }
                    }
                }
            }
        }
        Ok(vec![Tensor::new([t, qw], dq)?, Tensor::new([t, kw], dk)?, Tensor::new([t, kw], dv)?])
    }))
}

/// `SiLU(gate) ⊙ up`.
///
/// # Errors
/// [`MathError::ShapeMismatch`] if the shapes differ.
pub fn swiglu<T: Float>(gate: &Var<T>, up: &Var<T>) -> Result<Var<T>> {
    if gate.shape() != up.shape() {
        return Err(MathError::ShapeMismatch { expected: gate.shape(), found: up.shape() });
    }
    let sigmoid = |gate: &[T]| {
        let mut s: Vec<T> = gate.iter().map(|&g| -g).collect();
        for_each_chunk(&mut s, 1 << 14, |_, chunk| {
            exp_slice(chunk);
            chunk.iter_mut().for_each(|v| *v = T::ONE / (T::ONE + *v));
        });
        s
    };
    let mut out = sigmoid(gate.value().as_slice());
    {
        let (g, u) = (gate.value(), up.value());
        for ((o, &g), &u) in out.iter_mut().zip(g.as_slice()).zip(u.as_slice()) {
            *o = g * *o * u;
        }
    }
    Ok(Var::custom(Tensor::new(gate.shape(), out)?, vec![gate.clone(), up.clone()], move |grad, x, _| {
        let (grad, gate, up) = (grad.as_slice(), x[0].as_slice(), x[1].as_slice());
        let mut dgate = sigmoid(gate);
        let mut dup = vec![T::ZERO; grad.len()];
        for i in 0..grad.len() {
            let s = dgate[i];
            dup[i] = grad[i] * gate[i] * s;
            dgate[i] = grad[i] * up[i] * (s + gate[i] * s * (T::ONE - s)); // (g·σ)' = σ + g·σ·(1 − σ)
        }
        Ok(vec![Tensor::new(x[0].shape().clone(), dgate)?, Tensor::new(x[0].shape().clone(), dup)?])
    }))
}

/// Positions per block in [`lm_loss`] (each holds a row of logits).
const LOSS_ROWS: usize = 64;

/// `scale · Σ −ln softmax(head · h[row])[id]` over `targets` (`(row, id)`), as a scalar. Only
/// 64 rows of logits exist at a time: the gradient is computed along the way.
///
/// # Errors
/// [`MathError::DimensionMismatch`] if `h` is not `[tokens, head.cols()]`;
/// [`MathError::InvalidArgument`] if a target lies outside `h` or the vocabulary, or there
/// are none.
pub fn lm_loss<T: Float>(h: &Var<T>, head: &Rc<dyn FrozenMatrix<T>>, targets: &[(usize, u32)], scale: f64) -> Result<Var<T>> {
    let (vocab, d) = (head.rows(), head.cols());
    let t = dims(&h.value(), d)?;
    if targets.is_empty() || targets.iter().any(|&(row, id)| row >= t || id as usize >= vocab) {
        return Err(MathError::InvalidArgument { reason: format!("targets must lie within {t} rows and {vocab} tokens, and not be empty") });
    }
    let with_grad = is_grad_enabled() && h.requires_grad();
    let mut loss = 0.0;
    let mut dh = if with_grad { vec![T::ZERO; t * d] } else { Vec::new() };
    let value = h.value();
    for block in targets.chunks(LOSS_ROWS) {
        let x: Vec<T> = block.iter().flat_map(|&(row, _)| value.as_slice()[row * d..(row + 1) * d].iter().copied()).collect();
        let mut logits = vec![T::ZERO; block.len() * vocab];
        head.forward(&x, &mut logits);
        let losses: Vec<Mutex<f64>> = block.iter().map(|_| Mutex::new(0.0)).collect();
        for_each_chunk(&mut logits, vocab, |i, row| {
            let id = block[i].1 as usize;
            let max = row.iter().fold(T::NEG_INFINITY, |m, &v| if v > m { v } else { m });
            row.iter_mut().for_each(|v| *v = *v - max);
            let own = row[id].to_f64();
            exp_slice(row);
            let sum: f64 = row.iter().map(|v| v.to_f64()).sum();
            *losses[i].lock().expect("no panics while held") = sum.ln() - own;
            let inv = T::from_f64(scale / sum);
            row.iter_mut().for_each(|v| *v = *v * inv);
            row[id] = row[id] - T::from_f64(scale);
        });
        loss += losses.iter().map(|l| *l.lock().expect("no panics while held")).sum::<f64>();
        if with_grad {
            let mut dx = vec![T::ZERO; block.len() * d];
            head.backward(&logits, &mut dx);
            for (&(row, _), g) in block.iter().zip(dx.chunks_exact(d)) {
                for (a, &b) in dh[row * d..].iter_mut().zip(g) {
                    *a = *a + b;
                }
            }
        }
    }
    drop(value);
    let grad = if with_grad { Some(Tensor::new([t, d], dh)?) } else { None };
    Ok(Var::custom(Tensor::new([1], vec![T::from_f64(loss * scale)])?, vec![h.clone()], move |g, _, _| {
        let grad = grad.as_ref().expect("backward runs only when the gradient was computed");
        Ok(vec![grad.scale(g.as_slice()[0])])
    }))
}
