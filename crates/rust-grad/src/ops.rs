//! Differentiable operations on [`Var`]. Each forward computes a `rust-math`
//! value; each backward rule maps the output gradient to input gradients.

use rust_math::vmath::exp_slice;
use rust_math::parallel::for_each_chunk;
use rust_math::{broadcast_shapes, Float, MathError, Result, Shape, Tensor};

use crate::var::Var;

/// Sums a broadcast gradient back to `target`'s shape: removes leading axes the
/// input did not have and collapses axes where the input had size 1.
pub(crate) fn sum_to<T: Float>(grad: Tensor<T>, target: &Shape) -> Result<Tensor<T>> {
    let target_dims = target.dims();
    let mut g = grad;
    let extra = g.rank().saturating_sub(target_dims.len());
    if extra > 0 {
        // sum all leading axes at once
        let (lead, rest) = g.layout().dims().split_at(extra);
        let mut dims = vec![lead.iter().product()];
        dims.extend(rest);
        g = Tensor::new(dims, g.into_vec())?.sum_axis(0, false)?;
    }
    for (axis, &d) in target_dims.iter().enumerate() {
        if d == 1 && g.layout().dims()[axis] != 1 {
            g = g.sum_axis(axis, true)?;
        }
    }
    Ok(g)
}

fn scalar<T: Float>(x: f64) -> T {
    T::from_f64(x)
}

/// `√(2/π)`, used by the tanh approximation of GELU.
const GELU_K: f64 = 0.797_884_560_802_865_4;
/// Cubic coefficient of the GELU approximation.
const GELU_C: f64 = 0.044_715;

/// Elements per block of the GELU loops: the exponentials of a block go through a stack
/// buffer, so that [`exp_slice`] can vectorise them.
const BLOCK: usize = 64;

/// Writes `tanh(u)` for `u = k·(x + c·x³)` to `t`, via one `exp`: `1 − 2 / (1 + e^{2u})`.
/// Exact at the limits (`±1` when `e^{2u}` over/underflows) and several times faster than
/// `tanh` on `f32`. Its absolute error is about one ulp of 1, which is what GELU and its
/// derivative need. The slices have equal length.
fn gelu_tanh<T: Float>(x: &[T], t: &mut [T]) {
    let (k, c, two) = (scalar::<T>(GELU_K), scalar::<T>(GELU_C), T::ONE + T::ONE);
    for (t, &x) in t.iter_mut().zip(x) {
        *t = two * (k * (x + c * x * x * x));
    }
    exp_slice(t);
    for t in t {
        *t = T::ONE - two / (T::ONE + *t);
    }
}

/// GELU of every element, in place. The result of an element does not depend on its
/// position or on the slice length.
pub(crate) fn gelu_slice<T: Float>(x: &mut [T]) {
    let half = scalar::<T>(0.5);
    let mut buffer = [T::ZERO; BLOCK];
    for xs in x.chunks_mut(BLOCK) {
        let t = &mut buffer[..xs.len()];
        gelu_tanh(xs, t);
        for (x, &t) in xs.iter_mut().zip(&*t) {
            *x = half * *x * (T::ONE + t);
        }
    }
}

/// `out = g · gelu′(x)`; the slices have equal length.
fn gelu_backward<T: Float>(g: &[T], x: &[T], out: &mut [T]) {
    let (k, c, half) = (scalar::<T>(GELU_K), scalar::<T>(GELU_C), scalar::<T>(0.5));
    let three = scalar::<T>(3.0);
    let mut buffer = [T::ZERO; BLOCK];
    for ((gs, xs), outs) in g.chunks(BLOCK).zip(x.chunks(BLOCK)).zip(out.chunks_mut(BLOCK)) {
        let t = &mut buffer[..xs.len()];
        gelu_tanh(xs, t);
        for (((o, &g), &x), &t) in outs.iter_mut().zip(gs).zip(xs).zip(&*t) {
            let d = half * (T::ONE + t) + half * x * (T::ONE - t * t) * k * (T::ONE + three * c * x * x);
            *o = g * d;
        }
    }
}

/// Writes `σ(x) = 1 / (1 + e^{−x})` to `s` (slices of equal length), via [`exp_slice`].
/// Exact at the limits: `0` when `e^{−x}` overflows, `1` when it underflows.
fn sigmoid_into<T: Float>(x: &[T], s: &mut [T]) {
    for (s, &x) in s.iter_mut().zip(x) {
        *s = -x;
    }
    exp_slice(s);
    for s in s {
        *s = T::ONE / (T::ONE + *s);
    }
}

/// SiLU (`x · σ(x)`) of every element, in place. Like [`gelu_slice`], the result of an
/// element does not depend on its position or on the slice length.
pub(crate) fn silu_slice<T: Float>(x: &mut [T]) {
    let mut buffer = [T::ZERO; BLOCK];
    for xs in x.chunks_mut(BLOCK) {
        let s = &mut buffer[..xs.len()];
        sigmoid_into(xs, s);
        for (x, &s) in xs.iter_mut().zip(&*s) {
            *x = *x * s;
        }
    }
}

/// `out = g · silu′(x)` with `silu′(x) = σ(x) · (1 + x · (1 − σ(x)))`.
fn silu_backward<T: Float>(g: &[T], x: &[T], out: &mut [T]) {
    let mut buffer = [T::ZERO; BLOCK];
    for ((gs, xs), outs) in g.chunks(BLOCK).zip(x.chunks(BLOCK)).zip(out.chunks_mut(BLOCK)) {
        let s = &mut buffer[..xs.len()];
        sigmoid_into(xs, s);
        for (((o, &g), &x), &s) in outs.iter_mut().zip(gs).zip(xs).zip(&*s) {
            *o = g * (s * (T::ONE + x * (T::ONE - s)));
        }
    }
}

/// Rotary embedding of `x`, laid out as `[…, t, 2·half]`, with `[t, half]` tables: row `r`
/// of every `t × 2·half` block is split into halves `[a | b]` and rotated by row `r` of the
/// tables, `a' = a·cos − b·sin`, `b' = b·cos + a·sin`. With `inverse`, by `−angle`.
pub(crate) fn rotate_half_split<T: Float>(x: &mut [T], cos: &[T], sin: &[T], half: usize, inverse: bool) {
    for block in x.chunks_exact_mut(2 * cos.len()) {
        for ((row, c), s) in block.chunks_exact_mut(2 * half).zip(cos.chunks_exact(half)).zip(sin.chunks_exact(half)) {
            let (a, b) = row.split_at_mut(half);
            for i in 0..half {
                let (x, y, s) = (a[i], b[i], if inverse { -s[i] } else { s[i] });
                a[i] = x * c[i] - y * s;
                b[i] = y * c[i] + x * s;
            }
        }
    }
}

impl<T: Float> Var<T> {
    // ---------- element-wise binary (with broadcasting) ----------

    /// `self + other`, broadcasting.
    ///
    /// # Errors
    /// [`MathError::ShapeMismatch`](rust_math::MathError::ShapeMismatch) if the shapes cannot be broadcast.
    pub fn add(&self, other: &Var<T>) -> Result<Var<T>> {
        let value = self.value().add(&other.value())?;
        Ok(Var::from_op(value, vec![self.clone(), other.clone()], |g, x, _| {
            Ok(vec![sum_to(g.clone(), x[0].shape())?, sum_to(g.clone(), x[1].shape())?])
        }))
    }

    /// `self - other`, broadcasting.
    ///
    /// # Errors
    /// [`MathError::ShapeMismatch`](rust_math::MathError::ShapeMismatch) if the shapes cannot be broadcast.
    pub fn sub(&self, other: &Var<T>) -> Result<Var<T>> {
        let value = self.value().sub(&other.value())?;
        Ok(Var::from_op(value, vec![self.clone(), other.clone()], |g, x, _| {
            Ok(vec![sum_to(g.clone(), x[0].shape())?, sum_to(-g, x[1].shape())?])
        }))
    }

    /// Element-wise `self * other`, broadcasting.
    ///
    /// # Errors
    /// [`MathError::ShapeMismatch`](rust_math::MathError::ShapeMismatch) if the shapes cannot be broadcast.
    pub fn mul(&self, other: &Var<T>) -> Result<Var<T>> {
        let value = self.value().mul(&other.value())?;
        Ok(Var::from_op(value, vec![self.clone(), other.clone()], |g, x, _| {
            Ok(vec![sum_to(g.mul(x[1])?, x[0].shape())?, sum_to(g.mul(x[0])?, x[1].shape())?])
        }))
    }

    /// Element-wise `self / other`, broadcasting.
    ///
    /// # Errors
    /// [`MathError::ShapeMismatch`](rust_math::MathError::ShapeMismatch) if the shapes cannot be broadcast.
    pub fn div(&self, other: &Var<T>) -> Result<Var<T>> {
        let value = self.value().div(&other.value())?;
        Ok(Var::from_op(value, vec![self.clone(), other.clone()], |g, x, _| {
            let (a, b) = (x[0], x[1]);
            let da = g.div(b)?;
            // ∂(a/b)/∂b = −a/b²
            let db = -&g.mul(a)?.div(&b.mul(b)?)?;
            Ok(vec![sum_to(da, a.shape())?, sum_to(db, b.shape())?])
        }))
    }

    // ---------- element-wise unary ----------

    /// `-self`.
    pub fn neg(&self) -> Var<T> {
        let value = -&*self.value();
        Var::from_op(value, vec![self.clone()], |g, _, _| Ok(vec![-g]))
    }

    /// `self · c` for a constant `c`.
    pub fn scale(&self, c: T) -> Var<T> {
        let value = self.value().scale(c);
        Var::from_op(value, vec![self.clone()], move |g, _, _| Ok(vec![g.scale(c)]))
    }

    /// Element-wise `selfᵖ` for a constant exponent `p`.
    pub fn powf(&self, p: T) -> Var<T> {
        let value = self.value().powf(p);
        Var::from_op(value, vec![self.clone()], move |g, x, _| {
            Ok(vec![g.mul(&x[0].map(|v| p * v.powf(p - T::ONE)))?])
        })
    }

    /// Element-wise `eˣ`.
    pub fn exp(&self) -> Var<T> {
        let value = self.value().exp();
        Var::from_op(value, vec![self.clone()], |g, _, out| Ok(vec![g.mul(out)?]))
    }

    /// Element-wise natural logarithm.
    pub fn ln(&self) -> Var<T> {
        let value = self.value().ln();
        Var::from_op(value, vec![self.clone()], |g, x, _| Ok(vec![g.div(x[0])?]))
    }

    /// Element-wise hyperbolic tangent.
    pub fn tanh(&self) -> Var<T> {
        let value = self.value().tanh();
        Var::from_op(value, vec![self.clone()], |g, _, out| {
            Ok(vec![g.mul(&out.map(|y| T::ONE - y * y))?])
        })
    }

    /// Element-wise `max(x, 0)`. The gradient at exactly 0 is taken as 0.
    pub fn relu(&self) -> Var<T> {
        let value = self.value().map(|v| if v > T::ZERO { v } else { T::ZERO });
        Var::from_op(value, vec![self.clone()], |g, x, _| {
            Ok(vec![g.mul(&x[0].map(|v| if v > T::ZERO { T::ONE } else { T::ZERO }))?])
        })
    }

    /// Element-wise GELU, tanh approximation (as in GPT-2):
    /// `0.5·x·(1 + tanh(√(2/π)·(x + 0.044715·x³)))`.
    pub fn gelu(&self) -> Var<T> {
        let x = self.value();
        let mut y = x.as_slice().to_vec();
        gelu_slice(&mut y);
        let value = Tensor::new(x.shape().clone(), y).expect("same shape as the input");
        drop(x);
        Var::from_op(value, vec![self.clone()], |g, x, _| {
            let mut dx = vec![T::ZERO; g.len()];
            gelu_backward(g.as_slice(), x[0].as_slice(), &mut dx);
            Ok(vec![Tensor::new(g.shape().clone(), dx)?])
        })
    }

    /// Element-wise SiLU (swish): `x · σ(x) = x / (1 + e^{−x})`, as in Llama's SwiGLU MLP.
    pub fn silu(&self) -> Var<T> {
        let x = self.value();
        let mut y = x.as_slice().to_vec();
        silu_slice(&mut y);
        let value = Tensor::new(x.shape().clone(), y).expect("same shape as the input");
        drop(x);
        Var::from_op(value, vec![self.clone()], |g, x, _| {
            let mut dx = vec![T::ZERO; g.len()];
            silu_backward(g.as_slice(), x[0].as_slice(), &mut dx);
            Ok(vec![Tensor::new(g.shape().clone(), dx)?])
        })
    }

    // ---------- linear algebra ----------

    /// Batched matrix product (see [`Tensor::matmul`]): `(…, m, k) · (…, k, n)`.
    /// Gradients: `∂A = ∂C · Bᵀ`, `∂B = Aᵀ · ∂C` (computed with transpose-free kernels),
    /// summed over broadcast batch axes.
    ///
    /// # Errors
    /// As [`Tensor::matmul`].
    pub fn matmul(&self, other: &Var<T>) -> Result<Var<T>> {
        let value = self.value().matmul(&other.value())?;
        Ok(Var::from_op(value, vec![self.clone(), other.clone()], |g, x, _| {
            let (a, b) = (x[0], x[1]);
            // A weight matrix shared by all batches: one product instead of one per batch.
            let db = if b.rank() == 2 { a.matmul_tn_sum(g)? } else { sum_to(a.matmul_tn(g)?, b.shape())? };
            Ok(vec![sum_to(g.matmul_nt(b)?, a.shape())?, db])
        }))
    }

    /// `self · otherᵀ` over the last two axes without copying the transpose (see
    /// [`Tensor::matmul_nt`]): `(…, m, k) · (…, n, k)ᵀ → (…, m, n)`, e.g. attention scores
    /// `Q·Kᵀ`. Gradients: `∂A = ∂C · B`, `∂B = ∂Cᵀ · A`.
    ///
    /// # Errors
    /// As [`Tensor::matmul_nt`].
    pub fn matmul_nt(&self, other: &Var<T>) -> Result<Var<T>> {
        let value = self.value().matmul_nt(&other.value())?;
        Ok(Var::from_op(value, vec![self.clone(), other.clone()], |g, x, _| {
            let (a, b) = (x[0], x[1]);
            Ok(vec![sum_to(g.matmul(b)?, a.shape())?, sum_to(g.matmul_tn(a)?, b.shape())?])
        }))
    }

    // ---------- reductions ----------

    /// Sum of all elements, as a scalar.
    ///
    /// # Errors
    /// Never in practice; kept fallible for uniformity with tensor construction.
    pub fn sum(&self) -> Result<Var<T>> {
        let value = Tensor::new(Shape::Scalar, vec![self.value().sum()])?;
        Ok(Var::from_op(value, vec![self.clone()], |g, x, _| Ok(vec![g.broadcast_to(x[0].shape().clone())?])))
    }

    /// Mean of all elements, as a scalar.
    ///
    /// # Errors
    /// Never in practice; kept fallible for uniformity with tensor construction.
    pub fn mean(&self) -> Result<Var<T>> {
        let value = Tensor::new(Shape::Scalar, vec![self.value().mean()])?;
        Ok(Var::from_op(value, vec![self.clone()], |g, x, _| {
            let n = scalar::<T>(x[0].len() as f64);
            Ok(vec![g.broadcast_to(x[0].shape().clone())?.scale(T::ONE / n)])
        }))
    }

    /// Sum along `axis` (see [`Tensor::sum_axis`]).
    ///
    /// # Errors
    /// [`MathError::OutOfBounds`](rust_math::MathError::OutOfBounds) if `axis >= rank`.
    pub fn sum_axis(&self, axis: usize, keepdim: bool) -> Result<Var<T>> {
        let value = self.value().sum_axis(axis, keepdim)?;
        Ok(Var::from_op(value, vec![self.clone()], move |g, x, _| {
            Ok(vec![expand_axis(g, x[0].shape(), axis)?])
        }))
    }

    /// Mean along `axis` (see [`Tensor::mean_axis`]).
    ///
    /// # Errors
    /// [`MathError::OutOfBounds`](rust_math::MathError::OutOfBounds) if `axis >= rank`.
    pub fn mean_axis(&self, axis: usize, keepdim: bool) -> Result<Var<T>> {
        let value = self.value().mean_axis(axis, keepdim)?;
        Ok(Var::from_op(value, vec![self.clone()], move |g, x, _| {
            let n = scalar::<T>(x[0].layout().dims()[axis] as f64);
            Ok(vec![expand_axis(g, x[0].shape(), axis)?.scale(T::ONE / n)])
        }))
    }

    // ---------- shape ----------

    /// Same data, new shape (see [`Tensor::reshape`]).
    ///
    /// # Errors
    /// As [`Tensor::reshape`].
    pub fn reshape(&self, shape: impl Into<Shape>) -> Result<Var<T>> {
        let value = self.value().reshape(shape)?;
        Ok(Var::from_op(value, vec![self.clone()], |g, x, _| Ok(vec![g.reshape(x[0].shape().clone())?])))
    }

    /// Swaps two axes (see [`Tensor::transpose`]).
    ///
    /// # Errors
    /// As [`Tensor::transpose`].
    pub fn transpose(&self, axis_a: usize, axis_b: usize) -> Result<Var<T>> {
        let value = self.value().transpose(axis_a, axis_b)?;
        Ok(Var::from_op(value, vec![self.clone()], move |g, _, _| Ok(vec![g.transpose(axis_a, axis_b)?])))
    }
}

/// Gradient of a reduction over `axis`: re-insert the axis (size 1) and
/// broadcast back to the input shape.
fn expand_axis<T: Float>(g: &Tensor<T>, input: &Shape, axis: usize) -> Result<Tensor<T>> {
    let mut dims = input.dims();
    dims[axis] = 1;
    g.reshape(dims)?.broadcast_to(input.clone())
}

macro_rules! var_binop {
    ($trait:ident, $method:ident) => {
        /// Operator form of the method with the same name; returns a `Result`.
        impl<T: Float> std::ops::$trait for &Var<T> {
            type Output = Result<Var<T>>;

            fn $method(self, rhs: &Var<T>) -> Result<Var<T>> {
                Var::$method(self, rhs)
            }
        }
    };
}

var_binop!(Add, add);
var_binop!(Sub, sub);
var_binop!(Mul, mul);
var_binop!(Div, div);

impl<T: Float> std::ops::Neg for &Var<T> {
    type Output = Var<T>;

    fn neg(self) -> Var<T> {
        Var::neg(self)
    }
}

// ---------- v0.2.0: ops needed by nn layers and losses ----------

impl<T: Float> Var<T> {
    /// Log-softmax along `axis`, computed stably as `s − ln Σ eˢ` with `s = x − max(x)`.
    /// Backward: `∂x = g − softmax(x) · Σ g`.
    ///
    /// # Errors
    /// [`MathError::OutOfBounds`](rust_math::MathError::OutOfBounds) if `axis >= rank`.
    pub fn log_softmax(&self, axis: usize) -> Result<Var<T>> {
        let x = self.value();
        if axis + 1 == x.rank() {
            // Fused last-axis kernel: one pass per row, no temporaries.
            let value = map_rows(&x, log_softmax_row)?;
            drop(x);
            return Ok(Var::from_op(value, vec![self.clone()], |g, _, y| {
                Ok(vec![map_rows2(g, y, |gr, yr, dx| {
                    let total = gr.iter().map(|v| v.to_f64()).sum::<f64>();
                    dx.copy_from_slice(yr);
                    exp_slice(dx);
                    for (d, &gv) in dx.iter_mut().zip(gr) {
                        *d = gv - *d * T::from_f64(total);
                    }
                })?])
            }));
        }
        let value = log_softmax(&x, axis)?;
        drop(x);
        Ok(Var::from_op(value, vec![self.clone()], move |g, _, out| {
            Ok(vec![g.sub(&out.exp().mul(&g.sum_axis(axis, true)?)?)?])
        }))
    }

    /// Softmax along `axis` (stable). Backward: `∂x = y · (g − Σ g·y)`.
    /// A slice that is entirely `-inf` yields NaN. The last axis uses a fused kernel.
    ///
    /// # Errors
    /// [`MathError::OutOfBounds`](rust_math::MathError::OutOfBounds) if `axis >= rank`.
    pub fn softmax(&self, axis: usize) -> Result<Var<T>> {
        let x = self.value();
        if axis + 1 == x.rank() {
            let value = map_rows(&x, softmax_row)?;
            drop(x);
            return Ok(Var::from_op(value, vec![self.clone()], |g, _, y| {
                Ok(vec![map_rows2(g, y, |gr, yr, dx| {
                    let dot = gr.iter().zip(yr).map(|(&a, &b)| a.to_f64() * b.to_f64()).sum::<f64>();
                    let dot = T::from_f64(dot);
                    for ((d, &gv), &yv) in dx.iter_mut().zip(gr).zip(yr) {
                        *d = yv * (gv - dot);
                    }
                })?])
            }));
        }
        let value = log_softmax(&x, axis)?.exp();
        drop(x);
        Ok(Var::from_op(value, vec![self.clone()], move |g, _, y| {
            let dot = g.mul(y)?.sum_axis(axis, true)?;
            Ok(vec![y.mul(&g.sub(&dot)?)?])
        }))
    }

    /// Layer normalisation over the last axis, fused into one op:
    /// `y = (x − mean) / sqrt(var + eps) · gamma + beta` (population variance, statistics
    /// in `f64`). Backward uses the closed form
    /// `∂x = rstd · (ĝ − mean(ĝ) − x̂ · mean(ĝ · x̂))` with `ĝ = ∂y · gamma`.
    ///
    /// # Errors
    /// * [`MathError::DimensionMismatch`](rust_math::MathError::DimensionMismatch) if `self` is a scalar.
    /// * [`MathError::ShapeMismatch`](rust_math::MathError::ShapeMismatch) unless `gamma` and `beta`
    ///   are vectors of the last-axis length.
    pub fn layer_norm(&self, gamma: &Var<T>, beta: &Var<T>, eps: T) -> Result<Var<T>> {
        let x = self.value();
        let Some(&d) = x.layout().dims().last() else {
            return Err(MathError::DimensionMismatch { expected: 1, found: 0 });
        };
        for p in [gamma, beta] {
            if p.shape() != Shape::Vector(d) {
                return Err(MathError::ShapeMismatch { expected: Shape::Vector(d), found: p.shape() });
            }
        }
        let (gv, bv) = (gamma.value(), beta.value());
        let (gs, bs) = (gv.as_slice(), bv.as_slice());
        let eps64 = eps.to_f64();
        let value = map_rows(&x, |row, out| {
            let (mean, rstd) = row_stats(row, eps64);
            for (((o, &v), &g), &b) in out.iter_mut().zip(row).zip(gs).zip(bs) {
                *o = T::from_f64((v.to_f64() - mean) * rstd * g.to_f64() + b.to_f64());
            }
        })?;
        drop((x, gv, bv));
        Ok(Var::from_op(value, vec![self.clone(), gamma.clone(), beta.clone()], move |g, inp, _| {
            let (x, gamma) = (inp[0], inp[1].as_slice());
            let mut dgamma = vec![0.0f64; d];
            let mut dbeta = vec![0.0f64; d];
            let mut dx = vec![T::ZERO; x.len()];
            let mut xhat = vec![0.0f64; d];
            for ((row, gr), dxr) in x.as_slice().chunks_exact(d).zip(g.as_slice().chunks_exact(d)).zip(dx.chunks_exact_mut(d)) {
                let (mean, rstd) = row_stats(row, eps64);
                let (mut m1, mut m2) = (0.0, 0.0);
                for i in 0..d {
                    xhat[i] = (row[i].to_f64() - mean) * rstd;
                    let gi = gr[i].to_f64();
                    let dxhat = gi * gamma[i].to_f64();
                    m1 += dxhat;
                    m2 += dxhat * xhat[i];
                    dgamma[i] += gi * xhat[i];
                    dbeta[i] += gi;
                }
                let (m1, m2) = (m1 / d as f64, m2 / d as f64);
                for i in 0..d {
                    let dxhat = gr[i].to_f64() * gamma[i].to_f64();
                    dxr[i] = T::from_f64(rstd * (dxhat - m1 - xhat[i] * m2));
                }
            }
            let to_t = |v: Vec<f64>| Tensor::new([d], v.into_iter().map(T::from_f64).collect());
            Ok(vec![Tensor::new(x.shape().clone(), dx)?, to_t(dgamma)?, to_t(dbeta)?])
        }))
    }

    /// RMS normalisation over the last axis, fused into one op (Llama):
    /// `y = x / sqrt(mean(x²) + eps) · weight` (statistics in `f64`). Backward uses the
    /// closed form `∂x = rstd · (ĝ − x̂ · mean(ĝ · x̂))` with `x̂ = x · rstd`, `ĝ = ∂y · weight`.
    ///
    /// # Errors
    /// * [`MathError::DimensionMismatch`](rust_math::MathError::DimensionMismatch) if `self` is a scalar.
    /// * [`MathError::ShapeMismatch`](rust_math::MathError::ShapeMismatch) unless `weight` is a
    ///   vector of the last-axis length.
    pub fn rms_norm(&self, weight: &Var<T>, eps: T) -> Result<Var<T>> {
        let x = self.value();
        let Some(&d) = x.layout().dims().last() else {
            return Err(MathError::DimensionMismatch { expected: 1, found: 0 });
        };
        if weight.shape() != Shape::Vector(d) {
            return Err(MathError::ShapeMismatch { expected: Shape::Vector(d), found: weight.shape() });
        }
        let wv = weight.value();
        let ws = wv.as_slice();
        let eps64 = eps.to_f64();
        let xs = x.as_slice();
        let mut out = vec![T::ZERO; x.len()];
        for_each_rows(&mut out, d, |r0, chunk| {
            for (k, out) in chunk.chunks_exact_mut(d).enumerate() {
                let row = &xs[(r0 + k) * d..(r0 + k + 1) * d];
                let rstd = rms_rstd(row, eps64);
                for ((o, &v), &w) in out.iter_mut().zip(row).zip(ws) {
                    *o = T::from_f64(v.to_f64() * rstd * w.to_f64());
                }
            }
        });
        let value = Tensor::new(x.shape().clone(), out)?;
        drop((x, wv));
        Ok(Var::from_op(value, vec![self.clone(), weight.clone()], move |g, inp, _| {
            let (x, weight) = (inp[0], inp[1].as_slice());
            let (xs, gs) = (x.as_slice(), g.as_slice());
            let n = x.len() / d;
            let mut rstds = vec![0.0f64; n];
            let mut dx = vec![T::ZERO; x.len()];
            // rows in tasks: each row's ∂x and its 1/rms
            let per = chunk_len(x.len(), d) / d;
            let mut parts: Vec<(usize, &mut [T], &mut [f64])> =
                dx.chunks_mut(per * d).zip(rstds.chunks_mut(per)).enumerate().map(|(k, (a, b))| (k * per, a, b)).collect();
            for_each_chunk(&mut parts, 1, |_, part| {
                let (r0, dx, rstds) = &mut part[0];
                for (k, (dxr, rs)) in dx.chunks_exact_mut(d).zip(rstds.iter_mut()).enumerate() {
                    let r = *r0 + k;
                    let (row, gr) = (&xs[r * d..(r + 1) * d], &gs[r * d..(r + 1) * d]);
                    let rstd = rms_rstd(row, eps64);
                    *rs = rstd;
                    let mut along = 0.0;
                    for i in 0..d {
                        let (xhat, gi) = (row[i].to_f64() * rstd, gr[i].to_f64());
                        along += gi * weight[i].to_f64() * xhat;
                    }
                    let along = along / d as f64;
                    for i in 0..d {
                        let xhat = row[i].to_f64() * rstd;
                        dxr[i] = T::from_f64(rstd * (gr[i].to_f64() * weight[i].to_f64() - xhat * along));
                    }
                }
            });
            // ∂weight: column tasks, each summing its columns over the rows in order (the
            // order of the single-threaded loop, so the same bits)
            let mut dweight = vec![0.0f64; d];
            let cols = if x.len() < 4 * TASK_ELEMENTS { d } else { 16 };
            for_each_chunk(&mut dweight, cols, |k, acc| {
                let c0 = k * cols;
                for (r, &rstd) in rstds.iter().enumerate() {
                    let (row, gr) = (&xs[r * d + c0..r * d + c0 + acc.len()], &gs[r * d + c0..r * d + c0 + acc.len()]);
                    for ((a, &v), &gv) in acc.iter_mut().zip(row).zip(gr) {
                        *a += gv.to_f64() * (v.to_f64() * rstd);
                    }
                }
            });
            let dweight = Tensor::new([d], dweight.into_iter().map(T::from_f64).collect())?;
            Ok(vec![Tensor::new(x.shape().clone(), dx)?, dweight])
        }))
    }

    /// Rotary position embedding (RoPE) with the half-split layout of Llama: `self` is
    /// `[…, t, head_dim]` and `cos`, `sin` are `[t, head_dim / 2]` (the angles of the `t`
    /// positions). Every row is split into halves `[a | b]` and rotated pair-wise:
    /// `a' = a·cos − b·sin`, `b' = b·cos + a·sin`. The gradient is the inverse rotation.
    ///
    /// # Errors
    /// * [`MathError::DimensionMismatch`](rust_math::MathError::DimensionMismatch) if `self` has
    ///   rank < 2 (`expected: 2`).
    /// * [`MathError::InvalidArgument`](rust_math::MathError::InvalidArgument) if `head_dim` is odd.
    /// * [`MathError::ShapeMismatch`](rust_math::MathError::ShapeMismatch) unless `cos` and `sin`
    ///   are `[t, head_dim / 2]`.
    pub fn rope(&self, cos: &Tensor<T>, sin: &Tensor<T>) -> Result<Var<T>> {
        let x = self.value();
        let dims = x.layout().dims();
        if dims.len() < 2 {
            return Err(MathError::DimensionMismatch { expected: 2, found: dims.len() });
        }
        let (t, hd) = (dims[dims.len() - 2], dims[dims.len() - 1]);
        if !hd.is_multiple_of(2) {
            return Err(MathError::InvalidArgument { reason: format!("rope needs an even head dimension, got {hd}") });
        }
        let half = hd / 2;
        let table = Shape::Matrix(t, half);
        for s in [cos, sin] {
            if *s.shape() != table {
                return Err(MathError::ShapeMismatch { expected: table, found: s.shape().clone() });
            }
        }
        let value = Tensor::new(x.shape().clone(), par_rotate(x.as_slice(), cos.as_slice(), sin.as_slice(), half, false))?;
        drop(x);
        let (cos, sin) = (cos.clone(), sin.clone());
        Ok(Var::from_op(value, vec![self.clone()], move |g, _, _| {
            Ok(vec![Tensor::new(g.shape().clone(), par_rotate(g.as_slice(), cos.as_slice(), sin.as_slice(), half, true))?])
        }))
    }

    /// Selects entries along axis 0: the result has shape `[indices.len(), …rest]`.
    /// This is an embedding lookup when `self` is the `[vocab, dim]` table.
    /// Repeated indices receive the sum of their gradients.
    ///
    /// # Errors
    /// * [`MathError::DimensionMismatch`](rust_math::MathError::DimensionMismatch) if `self` is a scalar.
    /// * [`MathError::EmptyTensor`](rust_math::MathError::EmptyTensor) if `indices` is empty.
    /// * [`MathError::OutOfBounds`](rust_math::MathError::OutOfBounds) if an index is `>=` the first dimension.
    pub fn index_select(&self, indices: &[usize]) -> Result<Var<T>> {
        let value = index_select(&self.value(), indices)?;
        let indices = indices.to_vec();
        Ok(Var::from_op(value, vec![self.clone()], move |g, x, _| {
            let rows = x[0].layout().dims()[0];
            let row = x[0].len() / rows;
            let mut out = vec![T::ZERO; x[0].len()];
            for (k, &i) in indices.iter().enumerate() {
                let src = &g.as_slice()[k * row..(k + 1) * row];
                for (o, &v) in out[i * row..(i + 1) * row].iter_mut().zip(src) {
                    *o = *o + v;
                }
            }
            Ok(vec![Tensor::new(x[0].shape().clone(), out)?])
        }))
    }

    /// The transpose of [`Var::index_select`]: for `self` of shape `[n, …rest]`, returns
    /// `[rows, …rest]` with entry `indices[k]` holding the sum of the entries `k` sent there
    /// (in order of `k`, starting from zero), and zero for rows nobody is sent to. A
    /// mixture-of-experts layer adds its experts' outputs back into the token rows with it.
    /// The gradient of entry `k` is the gradient of row `indices[k]`.
    ///
    /// # Errors
    /// * [`MathError::DimensionMismatch`](rust_math::MathError::DimensionMismatch) if `self` is a scalar
    ///   (`expected: 1`) or `indices.len() != n` (`expected: n`).
    /// * [`MathError::InvalidArgument`](rust_math::MathError::InvalidArgument) if `rows` is 0.
    /// * [`MathError::OutOfBounds`](rust_math::MathError::OutOfBounds) if an index is `>= rows`.
    pub fn scatter_rows(&self, indices: &[usize], rows: usize) -> Result<Var<T>> {
        let value = scatter_rows(&self.value(), indices, rows)?;
        let indices = indices.to_vec();
        Ok(Var::from_op(value, vec![self.clone()], move |g, _, _| Ok(vec![index_select(g, &indices)?])))
    }

    /// For a `[n, c]` matrix, picks `self[r, indices[r]]` for every row, giving `[n]`.
    /// Cross-entropy uses it to read the log-probability of each target class.
    ///
    /// # Errors
    /// * [`MathError::DimensionMismatch`](rust_math::MathError::DimensionMismatch) if `self` is not rank 2
    ///   (`expected: 2`) or `indices.len() != n` (`expected: n`).
    /// * [`MathError::OutOfBounds`](rust_math::MathError::OutOfBounds) if an index is `>= c`.
    pub fn pick(&self, indices: &[usize]) -> Result<Var<T>> {
        let value = pick(&self.value(), indices)?;
        let indices = indices.to_vec();
        Ok(Var::from_op(value, vec![self.clone()], move |g, x, _| {
            let c = x[0].layout().dims()[1];
            let mut out = vec![T::ZERO; x[0].len()];
            for (r, (&i, &gv)) in indices.iter().zip(g.as_slice()).enumerate() {
                out[r * c + i] = gv;
            }
            Ok(vec![Tensor::new(x[0].shape().clone(), out)?])
        }))
    }

    /// Replaces elements where `mask` is non-zero with `value` (e.g. `-inf` before a
    /// softmax to hide future tokens). `mask` must broadcast to `self`'s shape; masked
    /// positions receive zero gradient.
    ///
    /// # Errors
    /// [`MathError::ShapeMismatch`](rust_math::MathError::ShapeMismatch) if `mask` does not broadcast to `self`.
    pub fn masked_fill(&self, mask: &Tensor<T>, value: T) -> Result<Var<T>> {
        let x = self.value();
        // The mask is broadcast on the fly: check that it does not enlarge the result.
        if !broadcast_shapes(mask.shape(), x.shape()).is_ok_and(|s| s == *x.shape()) {
            return Err(MathError::ShapeMismatch { expected: x.shape().clone(), found: mask.shape().clone() });
        }
        let mask = mask.clone();
        let out = x.zip_with(&mask, |a, m| if m != T::ZERO { value } else { a })?;
        drop(x);
        Ok(Var::from_op(out, vec![self.clone()], move |g, _, _| {
            Ok(vec![g.zip_with(&mask, |gv, m| if m != T::ZERO { T::ZERO } else { gv })?])
        }))
    }
}

// ---------- fused attention softmax and SwiGLU (v0.15.0) ----------

impl<T: Float> Var<T> {
    /// Causal softmax of attention scores `[…, t, t]`, fused into one op: row `i` of every
    /// `t × t` block is `softmax(x[i, ..=i] · scale)`, followed by zeros. Equal, bit for bit,
    /// to `self.scale(scale).masked_fill(&causal_mask(t), -inf).softmax(last)` (the same
    /// operations in the same order, without the masked elements), in about a third of the
    /// time: the masked half is never exponentiated, and large inputs are split across
    /// [`rust_math::parallel`]'s threads by whole rows, so the bits do not depend on the
    /// thread count.
    ///
    /// Backward: `∂x = (y · (g − Σ g·y)) · scale` on `..=i`, zero above the diagonal.
    ///
    /// # Errors
    /// [`MathError::DimensionMismatch`](rust_math::MathError::DimensionMismatch) if `self` has
    /// rank < 2 (`expected: 2`) or its last two axes differ (`expected`: the last axis).
    pub fn causal_softmax(&self, scale: T) -> Result<Var<T>> {
        let x = self.value();
        let dims = x.layout().dims();
        if dims.len() < 2 {
            return Err(MathError::DimensionMismatch { expected: 2, found: dims.len() });
        }
        let t = dims[dims.len() - 1];
        if dims[dims.len() - 2] != t {
            return Err(MathError::DimensionMismatch { expected: t, found: dims[dims.len() - 2] });
        }
        let mut out = vec![T::ZERO; x.len()];
        let xs = x.as_slice();
        for_each_rows(&mut out, t, |row0, chunk| {
            for (r, o) in chunk.chunks_exact_mut(t).enumerate() {
                let (row, i) = (row0 + r, (row0 + r) % t);
                let (o, xr) = (&mut o[..=i], &xs[row * t..=row * t + i]);
                for (o, &v) in o.iter_mut().zip(xr) {
                    *o = v * scale;
                }
                let max = row_max(o);
                for o in o.iter_mut() {
                    *o = *o - max;
                }
                exp_slice(o);
                let total: f64 = o.iter().map(|v| v.to_f64()).sum();
                let inv = T::from_f64(1.0 / total);
                o.iter_mut().for_each(|o| *o = *o * inv);
            }
        });
        let value = Tensor::new(x.shape().clone(), out)?;
        drop(x);
        Ok(Var::from_op(value, vec![self.clone()], move |g, _, y| {
            let (gs, ys) = (g.as_slice(), y.as_slice());
            let mut dx = vec![T::ZERO; g.len()];
            for_each_rows(&mut dx, t, |row0, chunk| {
                for (r, d) in chunk.chunks_exact_mut(t).enumerate() {
                    let (row, i) = (row0 + r, (row0 + r) % t);
                    let (gr, yr) = (&gs[row * t..=row * t + i], &ys[row * t..=row * t + i]);
                    let dot = gr.iter().zip(yr).map(|(&a, &b)| a.to_f64() * b.to_f64()).sum::<f64>();
                    let dot = T::from_f64(dot);
                    for ((d, &gv), &yv) in d.iter_mut().zip(gr).zip(yr) {
                        *d = yv * (gv - dot) * scale;
                    }
                }
            });
            Ok(vec![Tensor::new(g.shape().clone(), dx)?])
        }))
    }

    /// Llama's SwiGLU gate, fused into one op: `silu(self) · up` element-wise (shapes must
    /// be equal). Equal, bit for bit, to `self.silu().mul(up)`, with `σ` computed once per
    /// element in each direction and large inputs split across threads.
    ///
    /// Backward: `∂up = g · silu(x)`, `∂x = (g · up) · σ(x) · (1 + x · (1 − σ(x)))`.
    ///
    /// # Errors
    /// [`MathError::ShapeMismatch`](rust_math::MathError::ShapeMismatch) if `up`'s shape differs
    /// from `self`'s.
    pub fn swiglu(&self, up: &Var<T>) -> Result<Var<T>> {
        let (x, u) = (self.value(), up.value());
        if u.shape() != x.shape() {
            return Err(MathError::ShapeMismatch { expected: x.shape().clone(), found: u.shape().clone() });
        }
        let mut out = x.as_slice().to_vec();
        let us = u.as_slice();
        for_each_rows(&mut out, 1, |start, chunk| {
            silu_slice(chunk);
            for (o, &uv) in chunk.iter_mut().zip(&us[start..]) {
                *o = *o * uv;
            }
        });
        let value = Tensor::new(x.shape().clone(), out)?;
        drop((x, u));
        Ok(Var::from_op(value, vec![self.clone(), up.clone()], |g, inp, _| {
            let (gs, xs, us) = (g.as_slice(), inp[0].as_slice(), inp[1].as_slice());
            let (mut dx, mut du) = (vec![T::ZERO; g.len()], vec![T::ZERO; g.len()]);
            let mut parts: Vec<(usize, &mut [T], &mut [T])> = Vec::new();
            let len = chunk_len(g.len(), 1);
            for (k, (a, b)) in dx.chunks_mut(len).zip(du.chunks_mut(len)).enumerate() {
                parts.push((k * len, a, b));
            }
            for_each_chunk(&mut parts, 1, |_, part| {
                let (start, dx, du) = &mut part[0];
                let n = dx.len();
                swiglu_backward(&gs[*start..*start + n], &xs[*start..*start + n], &us[*start..*start + n], dx, du);
            });
            Ok(vec![Tensor::new(g.shape().clone(), dx)?, Tensor::new(g.shape().clone(), du)?])
        }))
    }
}

impl<T: Float> Var<T> {
    /// Splits the last axis into attention heads and moves them in front of the sequence:
    /// `[b, t, heads·hd] → [b, heads, t, hd]`. Equal to
    /// `self.reshape([b, t, heads, hd])?.transpose(1, 2)` (a pure copy, so the same bits),
    /// in one pass instead of two, split across threads for large inputs. Backward:
    /// [`Var::merge_heads`] of the gradient.
    ///
    /// # Errors
    /// * [`MathError::DimensionMismatch`](rust_math::MathError::DimensionMismatch) unless `self`
    ///   has rank 3 (`expected: 3`).
    /// * [`MathError::InvalidArgument`](rust_math::MathError::InvalidArgument) if `heads` is 0 or
    ///   does not divide the last axis.
    pub fn split_heads(&self, heads: usize) -> Result<Var<T>> {
        let x = self.value();
        let dims = x.layout().dims();
        if dims.len() != 3 {
            return Err(MathError::DimensionMismatch { expected: 3, found: dims.len() });
        }
        let (b, t, d) = (dims[0], dims[1], dims[2]);
        if heads == 0 || !d.is_multiple_of(heads) {
            return Err(MathError::InvalidArgument { reason: format!("{heads} heads do not divide the width {d}") });
        }
        let hd = d / heads;
        let value = Tensor::new([b, heads, t, hd], move_heads(x.as_slice(), b, t, heads, hd, true))?;
        drop(x);
        Ok(Var::from_op(value, vec![self.clone()], move |g, _, _| {
            Ok(vec![Tensor::new([b, t, d], move_heads(g.as_slice(), b, t, heads, hd, false))?])
        }))
    }

    /// The inverse of [`Var::split_heads`]: `[b, heads, t, hd] → [b, t, heads·hd]`, equal to
    /// `self.transpose(1, 2)?.reshape([b, t, heads·hd])` (same bits), in one pass.
    ///
    /// # Errors
    /// [`MathError::DimensionMismatch`](rust_math::MathError::DimensionMismatch) unless `self` has
    /// rank 4 (`expected: 4`).
    pub fn merge_heads(&self) -> Result<Var<T>> {
        let x = self.value();
        let dims = x.layout().dims();
        if dims.len() != 4 {
            return Err(MathError::DimensionMismatch { expected: 4, found: dims.len() });
        }
        let (b, heads, t, hd) = (dims[0], dims[1], dims[2], dims[3]);
        let value = Tensor::new([b, t, heads * hd], move_heads(x.as_slice(), b, t, heads, hd, false))?;
        drop(x);
        Ok(Var::from_op(value, vec![self.clone()], move |g, _, _| {
            Ok(vec![Tensor::new([b, heads, t, hd], move_heads(g.as_slice(), b, t, heads, hd, true))?])
        }))
    }
}

/// [`rotate_half_split`] of a copy of `x`, in tasks of whole `t × 2·half` blocks.
fn par_rotate<T: Float>(x: &[T], cos: &[T], sin: &[T], half: usize, inverse: bool) -> Vec<T> {
    let block = 2 * cos.len();
    let mut out = vec![T::ZERO; x.len()];
    for_each_rows(&mut out, block, |b0, chunk| {
        chunk.copy_from_slice(&x[b0 * block..b0 * block + chunk.len()]);
        rotate_half_split(chunk, cos, sin, half, inverse);
    });
    out
}

/// Copies `[b, t, heads, hd]` data to `[b, heads, t, hd]` (`split`) or back, one `hd` run at
/// a time, in tasks of whole runs.
fn move_heads<T: Float>(src: &[T], b: usize, t: usize, heads: usize, hd: usize, split: bool) -> Vec<T> {
    let mut out = vec![T::ZERO; b * t * heads * hd];
    for_each_rows(&mut out, hd, |r0, chunk| {
        for (k, run) in chunk.chunks_exact_mut(hd).enumerate() {
            let r = r0 + k;
            // output run `r` and the input run it comes from
            let from = if split {
                let (bh, ti) = (r / t, r % t);
                (bh / heads * t + ti) * heads + bh % heads
            } else {
                let (bt, hi) = (r / heads, r % heads);
                (bt / t * heads + hi) * t + bt % t
            };
            run.copy_from_slice(&src[from * hd..(from + 1) * hd]);
        }
    });
    out
}

/// Elements below which the fused ops stay on the calling thread, and the size of one
/// task above it.
pub(crate) const TASK_ELEMENTS: usize = 1 << 13;

/// Length of one task for `len` elements in rows of `d`: whole rows, ≈ [`TASK_ELEMENTS`].
fn chunk_len(len: usize, d: usize) -> usize {
    if len < 4 * TASK_ELEMENTS { len.max(1) } else { (TASK_ELEMENTS / d).max(1) * d }
}

/// Runs `f(first_row, rows)` over `out` cut into tasks of whole rows of length `d`, on
/// [`for_each_chunk`]'s threads (one task, on this thread, for small inputs). The rows a
/// call sees depend only on its arguments, never on the thread count.
fn for_each_rows<T: Float>(out: &mut [T], d: usize, f: impl Fn(usize, &mut [T]) + Sync) {
    let len = chunk_len(out.len(), d);
    if len >= out.len() {
        return f(0, out);
    }
    for_each_chunk(out, len, |k, chunk| f(k * len / d, chunk));
}

/// `du = g · silu(x)`, `dx = (g · u) · silu′(x)`: the backward passes of `mul` and `silu`
/// with the same operations.
fn swiglu_backward<T: Float>(g: &[T], x: &[T], u: &[T], dx: &mut [T], du: &mut [T]) {
    let mut buffer = [T::ZERO; BLOCK];
    let blocks = g.chunks(BLOCK).zip(x.chunks(BLOCK)).zip(u.chunks(BLOCK)).zip(dx.chunks_mut(BLOCK).zip(du.chunks_mut(BLOCK)));
    for (((gs, xs), us), (dxs, dus)) in blocks {
        let s = &mut buffer[..xs.len()];
        sigmoid_into(xs, s);
        for i in 0..xs.len() {
            let (g, x, s) = (gs[i], xs[i], s[i]);
            dus[i] = g * (x * s);
            dxs[i] = g * us[i] * (s * (T::ONE + x * (T::ONE - s)));
        }
    }
}

/// Applies `f(row, out_row)` to every last-axis row of `x`.
fn map_rows<T: Float>(x: &Tensor<T>, f: impl Fn(&[T], &mut [T])) -> Result<Tensor<T>> {
    let d = *x.layout().dims().last().expect("rank >= 1");
    let mut out = vec![T::ZERO; x.len()];
    for (row, o) in x.as_slice().chunks_exact(d).zip(out.chunks_exact_mut(d)) {
        f(row, o);
    }
    Tensor::new(x.shape().clone(), out)
}

/// Like [`map_rows`] over two tensors of the same shape.
fn map_rows2<T: Float>(a: &Tensor<T>, b: &Tensor<T>, f: impl Fn(&[T], &[T], &mut [T])) -> Result<Tensor<T>> {
    let d = *a.layout().dims().last().expect("rank >= 1");
    let mut out = vec![T::ZERO; a.len()];
    for ((ra, rb), o) in a.as_slice().chunks_exact(d).zip(b.as_slice().chunks_exact(d)).zip(out.chunks_exact_mut(d)) {
        f(ra, rb, o);
    }
    Tensor::new(a.shape().clone(), out)
}

pub(crate) fn row_max<T: Float>(row: &[T]) -> T {
    row.iter().fold(T::NEG_INFINITY, |m, &v| if v > m { v } else { m })
}

/// `out = exp(row − max)`; returns the sum of `out`, accumulated in `f64`.
pub(crate) fn exp_shifted<T: Float>(row: &[T], max: T, out: &mut [T]) -> f64 {
    for (o, &v) in out.iter_mut().zip(row) {
        *o = v - max;
    }
    exp_slice(out);
    out.iter().map(|v| v.to_f64()).sum()
}

fn softmax_row<T: Float>(row: &[T], out: &mut [T]) {
    let max = row_max(row);
    let total = exp_shifted(row, max, out);
    let inv = T::from_f64(1.0 / total);
    out.iter_mut().for_each(|o| *o = *o * inv);
}

fn log_softmax_row<T: Float>(row: &[T], out: &mut [T]) {
    let max = row_max(row);
    let total = exp_shifted(row, max, out);
    // `(v − max) − ln Σ`, not `v − (max + ln Σ)`: that sum is rounded at the magnitude of `max`
    let log_sum = T::from_f64(total.ln());
    for (o, &v) in out.iter_mut().zip(row) {
        *o = (v - max) - log_sum;
    }
}

/// Mean and `1 / sqrt(var + eps)` of a row, in `f64`.
fn row_stats<T: Float>(row: &[T], eps: f64) -> (f64, f64) {
    let n = row.len() as f64;
    let mean = row.iter().map(|v| v.to_f64()).sum::<f64>() / n;
    let var = row.iter().map(|v| (v.to_f64() - mean).powi(2)).sum::<f64>() / n;
    (mean, 1.0 / (var + eps).sqrt())
}

/// `1 / sqrt(mean(x²) + eps)` of a row, in `f64`.
pub(crate) fn rms_rstd<T: Float>(row: &[T], eps: f64) -> f64 {
    let mean = row.iter().map(|v| v.to_f64() * v.to_f64()).sum::<f64>() / row.len() as f64;
    1.0 / (mean + eps).sqrt()
}

fn log_softmax<T: Float>(x: &Tensor<T>, axis: usize) -> Result<Tensor<T>> {
    let shifted = x.sub(&x.max_axis(axis, true)?)?;
    let log_sum = shifted.exp().sum_axis(axis, true)?.ln();
    shifted.sub(&log_sum)
}

fn index_select<T: Float>(x: &Tensor<T>, indices: &[usize]) -> Result<Tensor<T>> {
    if x.rank() == 0 {
        return Err(MathError::DimensionMismatch { expected: 1, found: 0 });
    }
    if indices.is_empty() {
        return Err(MathError::EmptyTensor);
    }
    let mut dims = x.layout().dims().to_vec();
    let rows = dims[0];
    let row = x.len() / rows;
    let mut data = Vec::with_capacity(indices.len() * row);
    for &i in indices {
        if i >= rows {
            return Err(MathError::OutOfBounds { index: vec![i], shape: x.shape().clone() });
        }
        data.extend_from_slice(&x.as_slice()[i * row..(i + 1) * row]);
    }
    dims[0] = indices.len();
    Tensor::new(dims, data)
}

fn scatter_rows<T: Float>(x: &Tensor<T>, indices: &[usize], rows: usize) -> Result<Tensor<T>> {
    if x.rank() == 0 {
        return Err(MathError::DimensionMismatch { expected: 1, found: 0 });
    }
    let mut dims = x.layout().dims().to_vec();
    if indices.len() != dims[0] {
        return Err(MathError::DimensionMismatch { expected: dims[0], found: indices.len() });
    }
    if rows == 0 {
        return Err(MathError::InvalidArgument { reason: "scatter_rows needs at least one output row".into() });
    }
    let row = x.len() / dims[0];
    dims[0] = rows;
    let mut out = vec![T::ZERO; rows * row];
    for (k, &i) in indices.iter().enumerate() {
        if i >= rows {
            return Err(MathError::OutOfBounds { index: vec![i], shape: Shape::from(dims.clone()) });
        }
        for (o, &v) in out[i * row..(i + 1) * row].iter_mut().zip(&x.as_slice()[k * row..(k + 1) * row]) {
            *o = *o + v;
        }
    }
    Tensor::new(dims, out)
}

fn pick<T: Float>(x: &Tensor<T>, indices: &[usize]) -> Result<Tensor<T>> {
    if x.rank() != 2 {
        return Err(MathError::DimensionMismatch { expected: 2, found: x.rank() });
    }
    let (n, c) = (x.layout().dims()[0], x.layout().dims()[1]);
    if indices.len() != n {
        return Err(MathError::DimensionMismatch { expected: n, found: indices.len() });
    }
    let mut data = Vec::with_capacity(n);
    for (r, &i) in indices.iter().enumerate() {
        if i >= c {
            return Err(MathError::OutOfBounds { index: vec![r, i], shape: x.shape().clone() });
        }
        data.push(x.as_slice()[r * c + i]);
    }
    Tensor::new([n], data)
}
