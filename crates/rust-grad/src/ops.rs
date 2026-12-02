//! Differentiable operations on [`Var`]. Each forward computes a `rust-math`
//! value; each backward rule maps the output gradient to input gradients.

use rust_math::{Float, Result, Shape, Tensor};

use crate::var::Var;

/// Sums a broadcast gradient back to `target`'s shape: removes leading axes the
/// input did not have and collapses axes where the input had size 1.
pub(crate) fn sum_to<T: Float>(grad: Tensor<T>, target: &Shape) -> Result<Tensor<T>> {
    let target_dims = target.dims();
    let mut g = grad;
    while g.rank() > target_dims.len() {
        g = g.sum_axis(0, false)?;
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

fn gelu<T: Float>(x: T) -> T {
    let x = x.to_f64();
    let t = (GELU_K * (x + GELU_C * x * x * x)).tanh();
    scalar(0.5 * x * (1.0 + t))
}

fn gelu_grad<T: Float>(x: T) -> T {
    let x = x.to_f64();
    let t = (GELU_K * (x + GELU_C * x * x * x)).tanh();
    scalar(0.5 * (1.0 + t) + 0.5 * x * (1.0 - t * t) * GELU_K * (1.0 + 3.0 * GELU_C * x * x))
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
        let value = self.value().map(gelu);
        Var::from_op(value, vec![self.clone()], |g, x, _| Ok(vec![g.mul(&x[0].map(gelu_grad))?]))
    }

    // ---------- linear algebra ----------

    /// Batched matrix product (see [`Tensor::matmul`]): `(…, m, k) · (…, k, n)`.
    /// Gradients: `∂A = ∂C · Bᵀ`, `∂B = Aᵀ · ∂C`, summed over broadcast batch axes.
    ///
    /// # Errors
    /// As [`Tensor::matmul`].
    pub fn matmul(&self, other: &Var<T>) -> Result<Var<T>> {
        let value = self.value().matmul(&other.value())?;
        Ok(Var::from_op(value, vec![self.clone(), other.clone()], |g, x, _| {
            let (a, b) = (x[0], x[1]);
            let bt = b.transpose(b.rank() - 2, b.rank() - 1)?;
            let at = a.transpose(a.rank() - 2, a.rank() - 1)?;
            Ok(vec![sum_to(g.matmul(&bt)?, a.shape())?, sum_to(at.matmul(g)?, b.shape())?])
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
        let value = log_softmax(&self.value(), axis)?;
        Ok(Var::from_op(value, vec![self.clone()], move |g, _, out| {
            Ok(vec![g.sub(&out.exp().mul(&g.sum_axis(axis, true)?)?)?])
        }))
    }

    /// Softmax along `axis` (stable). Backward: `∂x = y · (g − Σ g·y)`.
    /// A slice that is entirely `-inf` yields NaN.
    ///
    /// # Errors
    /// [`MathError::OutOfBounds`](rust_math::MathError::OutOfBounds) if `axis >= rank`.
    pub fn softmax(&self, axis: usize) -> Result<Var<T>> {
        let value = log_softmax(&self.value(), axis)?.exp();
        Ok(Var::from_op(value, vec![self.clone()], move |g, _, y| {
            let dot = g.mul(y)?.sum_axis(axis, true)?;
            Ok(vec![y.mul(&g.sub(&dot)?)?])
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
        let mask = mask.broadcast_to(x.shape().clone())?;
        let out = x.zip_with(&mask, |a, m| if m != T::ZERO { value } else { a })?;
        drop(x);
        Ok(Var::from_op(out, vec![self.clone()], move |g, _, _| {
            Ok(vec![g.zip_with(&mask, |gv, m| if m != T::ZERO { T::ZERO } else { gv })?])
        }))
    }
}

fn log_softmax<T: Float>(x: &Tensor<T>, axis: usize) -> Result<Tensor<T>> {
    let shifted = x.sub(&x.max_axis(axis, true)?)?;
    let log_sum = shifted.exp().sum_axis(axis, true)?.ln();
    shifted.sub(&log_sum)
}

fn index_select<T: Float>(x: &Tensor<T>, indices: &[usize]) -> Result<Tensor<T>> {
    use rust_math::MathError;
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

fn pick<T: Float>(x: &Tensor<T>, indices: &[usize]) -> Result<Tensor<T>> {
    use rust_math::MathError;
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
