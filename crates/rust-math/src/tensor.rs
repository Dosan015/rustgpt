//! Rank-N container.

use std::fmt;

use crate::broadcast;
use crate::dtype::DType;
use crate::error::{MathError, Result};
use crate::matrix::Matrix;
use crate::parallel::{Op, Operands};
use crate::memory::{Buffer, Layout};
use crate::numeric::Numeric;
use crate::scalar::Scalar;
use crate::shape::Shape;
use crate::vector::Vector;

/// A non-empty N-dimensional array stored contiguously in row-major order.
///
/// ```
/// use rust_math::{Shape, Tensor};
///
/// let t = Tensor::<f32>::zeros([2, 3, 4])?;
/// assert_eq!(t.shape(), &Shape::Tensor(vec![2, 3, 4]));
/// assert_eq!(t.len(), 24);
/// # Ok::<(), rust_math::MathError>(())
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct Tensor<T: Numeric> {
    layout: Layout,
    data: Buffer<T>,
}

impl<T: Numeric> Tensor<T> {
    /// Creates a tensor from row-major data.
    ///
    /// # Errors
    /// * [`MathError::EmptyTensor`] if any dimension is 0.
    /// * [`MathError::InvalidShape`] if the element count overflows `usize`.
    /// * [`MathError::DimensionMismatch`] if `data.len()` differs from the element count.
    pub fn new(shape: impl Into<Shape>, data: Vec<T>) -> Result<Self> {
        let shape = shape.into();
        shape.validate()?;
        if data.len() != shape.num_elements() {
            return Err(MathError::DimensionMismatch {
                expected: shape.num_elements(),
                found: data.len(),
            });
        }
        Ok(Self { layout: Layout::from_shape(shape), data: Buffer::from_vec(data) })
    }

    /// Creates a tensor with zeros.
    ///
    /// # Errors
    /// Same shape errors as [`Tensor::new`].
    pub fn zeros(shape: impl Into<Shape>) -> Result<Self> {
        Self::filled(shape, T::ZERO)
    }

    /// Creates a tensor with ones.
    ///
    /// # Errors
    /// Same shape errors as [`Tensor::new`].
    pub fn ones(shape: impl Into<Shape>) -> Result<Self> {
        Self::filled(shape, T::ONE)
    }

    /// Creates a tensor with every element set to `value`.
    ///
    /// # Errors
    /// Same shape errors as [`Tensor::new`].
    pub fn filled(shape: impl Into<Shape>, value: T) -> Result<Self> {
        let shape = shape.into();
        shape.validate()?;
        let data = Buffer::filled(shape.num_elements(), value);
        Ok(Self { layout: Layout::from_shape(shape), data })
    }

    /// Returns the shape (in canonical form).
    pub fn shape(&self) -> &Shape {
        self.layout.shape()
    }

    /// Returns the number of dimensions.
    pub fn rank(&self) -> usize {
        self.layout.dims().len()
    }

    /// Returns the number of elements.
    pub fn len(&self) -> usize {
        self.data.len()
    }

    /// Returns the element type.
    pub fn dtype(&self) -> DType {
        T::DTYPE
    }

    /// Returns the memory layout (dimensions and strides).
    pub fn layout(&self) -> &Layout {
        &self.layout
    }

    /// Returns the element at `index`.
    ///
    /// # Errors
    /// * [`MathError::DimensionMismatch`] if `index.len() != rank()`.
    /// * [`MathError::OutOfBounds`] if any component is too large.
    pub fn get(&self, index: &[usize]) -> Result<T> {
        let offset = self.layout.offset(index)?;
        self.data.get(offset).copied()
    }

    /// Overwrites the element at `index`.
    ///
    /// # Errors
    /// Same as [`Tensor::get`].
    pub fn set(&mut self, index: &[usize], value: T) -> Result<()> {
        let offset = self.layout.offset(index)?;
        *self.data.get_mut(offset)? = value;
        Ok(())
    }

    /// Returns a tensor with the same data and a new shape.
    ///
    /// # Errors
    /// * Shape errors from [`Shape::validate`].
    /// * [`MathError::ShapeMismatch`] if the new shape has a different element count
    ///   (`expected` is the current shape, `found` the requested one).
    pub fn reshape(&self, shape: impl Into<Shape>) -> Result<Self> {
        let shape = shape.into();
        shape.validate()?;
        if shape.num_elements() != self.len() {
            return Err(MathError::ShapeMismatch { expected: self.shape().clone(), found: shape });
        }
        Ok(Self { layout: Layout::row_major(&shape), data: self.data.clone() })
    }

    /// Returns a rank-1 tensor with the same data.
    pub fn flatten(&self) -> Self {
        Self { layout: Layout::row_major(&Shape::Vector(self.len())), data: self.data.clone() }
    }

    /// Returns an iterator over the elements in row-major order.
    pub fn iter(&self) -> std::slice::Iter<'_, T> {
        self.data.iter()
    }

    /// Returns the row-major elements as a slice.
    pub fn as_slice(&self) -> &[T] {
        self.data.as_slice()
    }

    /// Returns the underlying storage.
    pub fn buffer(&self) -> &Buffer<T> {
        &self.data
    }

    /// Consumes the tensor and returns its row-major elements.
    pub fn into_vec(self) -> Vec<T> {
        self.data.into_vec()
    }
}

impl<T: Numeric> From<Scalar<T>> for Tensor<T> {
    fn from(s: Scalar<T>) -> Self {
        Self { layout: Layout::row_major(&Shape::Scalar), data: Buffer::from_vec(vec![s.value()]) }
    }
}

impl<T: Numeric> From<Vector<T>> for Tensor<T> {
    fn from(v: Vector<T>) -> Self {
        Self { layout: Layout::row_major(&v.shape()), data: Buffer::from_vec(v.into_vec()) }
    }
}

impl<T: Numeric> From<Matrix<T>> for Tensor<T> {
    fn from(m: Matrix<T>) -> Self {
        Self { layout: Layout::row_major(&m.shape()), data: Buffer::from_vec(m.into_vec()) }
    }
}

fn expect_rank<T: Numeric>(t: &Tensor<T>, rank: usize) -> Result<()> {
    if t.rank() == rank {
        Ok(())
    } else {
        Err(MathError::DimensionMismatch { expected: rank, found: t.rank() })
    }
}

impl<T: Numeric> TryFrom<Tensor<T>> for Scalar<T> {
    type Error = MathError;

    /// # Errors
    /// [`MathError::DimensionMismatch`] if the tensor's rank is not 0.
    fn try_from(t: Tensor<T>) -> Result<Self> {
        expect_rank(&t, 0)?;
        Ok(Scalar::new(t.as_slice()[0]))
    }
}

impl<T: Numeric> TryFrom<Tensor<T>> for Vector<T> {
    type Error = MathError;

    /// # Errors
    /// [`MathError::DimensionMismatch`] if the tensor's rank is not 1.
    fn try_from(t: Tensor<T>) -> Result<Self> {
        expect_rank(&t, 1)?;
        Ok(Vector::from_buffer(t.data))
    }
}

impl<T: Numeric> TryFrom<Tensor<T>> for Matrix<T> {
    type Error = MathError;

    /// # Errors
    /// [`MathError::DimensionMismatch`] if the tensor's rank is not 2.
    fn try_from(t: Tensor<T>) -> Result<Self> {
        expect_rank(&t, 2)?;
        let (rows, cols) = (t.layout.dims()[0], t.layout.dims()[1]);
        Ok(Matrix::from_buffer(rows, cols, t.data))
    }
}

impl<T: Numeric> fmt::Display for Tensor<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        const PREVIEW: usize = 8;
        write!(f, "Tensor<{}>{} [", self.dtype(), self.shape())?;
        for (i, x) in self.iter().take(PREVIEW).enumerate() {
            if i > 0 {
                write!(f, ", ")?;
            }
            write!(f, "{x}")?;
        }
        if self.len() > PREVIEW {
            write!(f, ", … +{} more", self.len() - PREVIEW)?;
        }
        write!(f, "]")
    }
}

impl<T: Numeric> Tensor<T> {
    /// Builds a tensor from parts already known to be consistent.
    fn from_parts(shape: &Shape, data: Vec<T>) -> Self {
        debug_assert_eq!(shape.num_elements(), data.len());
        Self { layout: Layout::row_major(shape), data: Buffer::from_vec(data) }
    }

    /// Applies `f` to every element.
    pub fn map(&self, f: impl Fn(T) -> T) -> Self {
        Self::from_parts(self.shape(), self.iter().map(|&x| f(x)).collect())
    }

    /// Combines two tensors element-wise with `f`, broadcasting their shapes
    /// (see [`crate::broadcast`]).
    ///
    /// # Errors
    /// [`MathError::ShapeMismatch`] if the shapes cannot be broadcast.
    pub fn zip_with(&self, other: &Self, f: impl Fn(T, T) -> T) -> Result<Self> {
        let (shape, data) =
            broadcast::zip_with(self.as_slice(), self.shape(), other.as_slice(), other.shape(), f)?;
        Ok(Self::from_parts(&shape, data))
    }

    /// Materialises this tensor broadcast to `shape`.
    ///
    /// # Errors
    /// [`MathError::ShapeMismatch`] (`expected: shape`, `found: self.shape()`) if
    /// `self` cannot be broadcast to exactly `shape`.
    pub fn broadcast_to(&self, shape: impl Into<Shape>) -> Result<Self> {
        let target = shape.into();
        let mismatch = || MathError::ShapeMismatch { expected: target.clone(), found: self.shape().clone() };
        let out = broadcast::broadcast_shapes(self.shape(), &target).map_err(|_| mismatch())?;
        if out != target {
            return Err(mismatch());
        }
        Ok(Self::from_parts(&target, broadcast::expand(self.as_slice(), self.shape(), &target)))
    }

    /// Reorders the axes: axis `i` of the result is axis `axes[i]` of `self`.
    ///
    /// # Errors
    /// * [`MathError::DimensionMismatch`] if `axes.len() != rank()`.
    /// * [`MathError::InvalidShape`] if `axes` is not a permutation of `0..rank()`.
    pub fn permute(&self, axes: &[usize]) -> Result<Self> {
        let rank = self.rank();
        if axes.len() != rank {
            return Err(MathError::DimensionMismatch { expected: rank, found: axes.len() });
        }
        let mut seen = vec![false; rank];
        for &a in axes {
            if a >= rank || std::mem::replace(&mut seen[a], true) {
                return Err(MathError::InvalidShape {
                    reason: format!("{axes:?} is not a permutation of 0..{rank}"),
                });
            }
        }
        let (dims, strides) = (self.layout.dims(), self.layout.strides());
        let new_dims: Vec<usize> = axes.iter().map(|&a| dims[a]).collect();
        let src_strides: Vec<usize> = axes.iter().map(|&a| strides[a]).collect();
        let data = broadcast::gather(self.as_slice(), &new_dims, &src_strides);
        Ok(Self::from_parts(&Shape::from(new_dims), data))
    }

    /// Swaps two axes. `t.transpose(rank-2, rank-1)` transposes the trailing matrices
    /// (e.g. `K → Kᵀ` in attention).
    ///
    /// # Errors
    /// [`MathError::OutOfBounds`] if either axis is `>= rank()`.
    pub fn transpose(&self, axis_a: usize, axis_b: usize) -> Result<Self> {
        let rank = self.rank();
        for axis in [axis_a, axis_b] {
            if axis >= rank {
                return Err(MathError::OutOfBounds { index: vec![axis], shape: self.shape().clone() });
            }
        }
        let mut axes: Vec<usize> = (0..rank).collect();
        axes.swap(axis_a, axis_b);
        self.permute(&axes)
    }

    /// Matrix product over the last two axes, broadcasting the leading (batch) axes:
    /// `(…, m, k) · (…, k, n) → (…, m, n)`.
    ///
    /// Attention scores, for example: `(B, H, T, D) · (B, H, D, T) → (B, H, T, T)`;
    /// a shared weight broadcasts: `(B, T, D) · (D, E) → (B, T, E)`.
    ///
    /// # Errors
    /// * [`MathError::DimensionMismatch`] if an operand has rank < 2
    ///   (`expected: 2`) or the inner dimensions differ (`expected: k`).
    /// * [`MathError::ShapeMismatch`] if the batch axes cannot be broadcast.
    pub fn matmul(&self, other: &Self) -> Result<Self> {
        self.matmul_with(other, Op::N, Op::N)
    }

    /// `self · otherᵀ` over the last two axes, without materialising the transpose:
    /// `(…, m, k) · (…, n, k)ᵀ → (…, m, n)`. Equal bit for bit to
    /// `self.matmul(&other.transpose(r-2, r-1)?)`. Attention scores `Q·Kᵀ` use it.
    ///
    /// # Errors
    /// As [`Tensor::matmul`] (`k` is the last axis of both operands).
    pub fn matmul_nt(&self, other: &Self) -> Result<Self> {
        self.matmul_with(other, Op::N, Op::T)
    }

    /// `selfᵀ · other` over the last two axes, without materialising the transpose:
    /// `(…, k, m)ᵀ · (…, k, n) → (…, m, n)`. Equal bit for bit to
    /// `self.transpose(r-2, r-1)?.matmul(other)`. Weight gradients `Xᵀ·∂Y` use it.
    ///
    /// # Errors
    /// As [`Tensor::matmul`] (`k` is the second-to-last axis of both operands).
    pub fn matmul_tn(&self, other: &Self) -> Result<Self> {
        self.matmul_with(other, Op::T, Op::N)
    }

    /// `Σ Aᵀ·B` over all batches: `(…, m, k)ᵀ · (…, m, n) → (k, n)`, where the leading axes
    /// are equal. This is the gradient of a weight matrix shared by all batches; it equals
    /// [`Tensor::matmul_tn`] summed over the batch axes (up to rounding), as one product.
    ///
    /// # Errors
    /// * [`MathError::DimensionMismatch`] if an operand has rank < 2 (`expected: 2`), or the
    ///   row counts `m` differ.
    /// * [`MathError::ShapeMismatch`] if the leading axes differ.
    pub fn matmul_tn_sum(&self, other: &Self) -> Result<Self> {
        for t in [self, other] {
            if t.rank() < 2 {
                return Err(MathError::DimensionMismatch { expected: 2, found: t.rank() });
            }
        }
        let (a_batch, a_mat) = self.layout.dims().split_at(self.rank() - 2);
        let (b_batch, b_mat) = other.layout.dims().split_at(other.rank() - 2);
        if a_mat[0] != b_mat[0] {
            return Err(MathError::DimensionMismatch { expected: a_mat[0], found: b_mat[0] });
        }
        if a_batch != b_batch {
            return Err(MathError::ShapeMismatch { expected: Shape::from(a_batch), found: Shape::from(b_batch) });
        }
        let (m, n) = (a_mat[1], b_mat[1]);
        let mut out = vec![T::ZERO; m * n];
        let ops = Operands { a: self.as_slice(), b: other.as_slice(), ta: Op::T, tb: Op::N, m, k: self.len() / m, n };
        crate::parallel::batched_gemm(ops, &mut out, &[(0, 0)]);
        Ok(Self::from_parts(&Shape::Matrix(m, n), out))
    }

    fn matmul_with(&self, other: &Self, ta: Op, tb: Op) -> Result<Self> {
        for t in [self, other] {
            if t.rank() < 2 {
                return Err(MathError::DimensionMismatch { expected: 2, found: t.rank() });
            }
        }
        let (a_batch, a_mat) = self.layout.dims().split_at(self.rank() - 2);
        let (b_batch, b_mat) = other.layout.dims().split_at(other.rank() - 2);
        let (m, k) = if ta == Op::N { (a_mat[0], a_mat[1]) } else { (a_mat[1], a_mat[0]) };
        let (kb, n) = if tb == Op::N { (b_mat[0], b_mat[1]) } else { (b_mat[1], b_mat[0]) };
        if kb != k {
            return Err(MathError::DimensionMismatch { expected: k, found: kb });
        }
        if ta == Op::N && b_batch.is_empty() {
            // (…, m, k) · (k, n): all batches share B, so this is one product with more rows.
            let rows = self.len() / k;
            let mut out = vec![T::ZERO; rows * n];
            let ops = Operands { a: self.as_slice(), b: other.as_slice(), ta, tb, m: rows, k, n };
            crate::parallel::batched_gemm(ops, &mut out, &[(0, 0)]);
            let mut dims = a_batch.to_vec();
            dims.extend([m, n]);
            return Ok(Self::from_parts(&Shape::from(dims), out));
        }
        let batch = broadcast::broadcast_dims(a_batch, b_batch).ok_or_else(|| MathError::ShapeMismatch {
            expected: Shape::from(a_batch),
            found: Shape::from(b_batch),
        })?;
        // Strides in units of whole matrices: one step = one stored block.
        let sa = broadcast::broadcast_strides(a_batch, &batch);
        let sb = broadcast::broadcast_strides(b_batch, &batch);
        let mut pairs = Vec::with_capacity(batch.iter().product());
        broadcast::walk(&batch, [&sa, &sb], |[i, j]| pairs.push((i, j)));
        let mut out = vec![T::ZERO; pairs.len() * m * n];
        let ops = Operands { a: self.as_slice(), b: other.as_slice(), ta, tb, m, k, n };
        crate::parallel::batched_gemm(ops, &mut out, &pairs);
        let mut dims = batch;
        dims.extend([m, n]);
        Ok(Self::from_parts(&Shape::from(dims), out))
    }
}

elementwise_ops!(Tensor);

float_ops!(Tensor);

impl<T: crate::numeric::Float> Tensor<T> {
    /// Checks `axis` and returns the shape after reducing it.
    fn reduced_shape(&self, axis: usize, keepdim: bool) -> Result<Shape> {
        if axis >= self.rank() {
            return Err(MathError::OutOfBounds { index: vec![axis], shape: self.shape().clone() });
        }
        let mut dims = self.layout.dims().to_vec();
        if keepdim {
            dims[axis] = 1;
        } else {
            dims.remove(axis);
        }
        Ok(Shape::from(dims))
    }

    fn reduce(
        &self,
        axis: usize,
        keepdim: bool,
        kernel: fn(&[T], &[usize], usize) -> Vec<T>,
    ) -> Result<Self> {
        let shape = self.reduced_shape(axis, keepdim)?;
        Ok(Self::from_parts(&shape, kernel(self.as_slice(), self.layout.dims(), axis)))
    }

    /// Sum along `axis`. With `keepdim` the axis stays with size 1 (handy for
    /// broadcasting the result back), otherwise it is removed.
    ///
    /// # Errors
    /// [`MathError::OutOfBounds`] if `axis >= rank()`.
    pub fn sum_axis(&self, axis: usize, keepdim: bool) -> Result<Self> {
        self.reduce(axis, keepdim, crate::reduce::sum_axis)
    }

    /// Mean along `axis` (see [`Tensor::sum_axis`] for `keepdim`).
    ///
    /// # Errors
    /// [`MathError::OutOfBounds`] if `axis >= rank()`.
    pub fn mean_axis(&self, axis: usize, keepdim: bool) -> Result<Self> {
        self.reduce(axis, keepdim, crate::reduce::mean_axis)
    }

    /// Population variance along `axis` (see [`Tensor::sum_axis`] for `keepdim`).
    ///
    /// # Errors
    /// [`MathError::OutOfBounds`] if `axis >= rank()`.
    pub fn variance_axis(&self, axis: usize, keepdim: bool) -> Result<Self> {
        self.reduce(axis, keepdim, crate::reduce::variance_axis)
    }

    /// Maximum along `axis`; NaN propagates. Softmax uses
    /// `x - x.max_axis(last, true)` for numerical stability.
    ///
    /// # Errors
    /// [`MathError::OutOfBounds`] if `axis >= rank()`.
    pub fn max_axis(&self, axis: usize, keepdim: bool) -> Result<Self> {
        self.reduce(axis, keepdim, crate::reduce::max_axis)
    }

    /// Minimum along `axis`; NaN propagates.
    ///
    /// # Errors
    /// [`MathError::OutOfBounds`] if `axis >= rank()`.
    pub fn min_axis(&self, axis: usize, keepdim: bool) -> Result<Self> {
        self.reduce(axis, keepdim, crate::reduce::min_axis)
    }

    /// Index of the maximum along `axis`, one per position of the remaining axes,
    /// in row-major order (i.e. laid out like `max_axis(axis, false)`).
    ///
    /// # Errors
    /// [`MathError::OutOfBounds`] if `axis >= rank()`.
    pub fn argmax_axis(&self, axis: usize) -> Result<Vec<usize>> {
        self.reduced_shape(axis, false)?;
        Ok(crate::reduce::argmax_axis(self.as_slice(), self.layout.dims(), axis))
    }

    /// Index of the minimum along `axis` (see [`Tensor::argmax_axis`]).
    ///
    /// # Errors
    /// [`MathError::OutOfBounds`] if `axis >= rank()`.
    pub fn argmin_axis(&self, axis: usize) -> Result<Vec<usize>> {
        self.reduced_shape(axis, false)?;
        Ok(crate::reduce::argmin_axis(self.as_slice(), self.layout.dims(), axis))
    }
}

impl<T: crate::numeric::Float> Tensor<T> {
    /// Creates a tensor with samples from `U[low, high)`.
    ///
    /// # Errors
    /// * Shape errors as in [`Tensor::new`].
    /// * [`MathError::InvalidArgument`] for invalid bounds.
    pub fn rand_uniform(shape: impl Into<Shape>, low: T, high: T, rng: &mut crate::Rng) -> Result<Self> {
        let shape = shape.into();
        shape.validate()?;
        let dist = crate::random::Uniform::new(low, high)?;
        Ok(Self::from_parts(&shape, crate::random::fill(shape.num_elements(), || dist.sample(rng))))
    }

    /// Creates a tensor with samples from `N(mean, std²)`.
    ///
    /// # Errors
    /// * Shape errors as in [`Tensor::new`].
    /// * [`MathError::InvalidArgument`] for invalid parameters.
    pub fn randn(shape: impl Into<Shape>, mean: T, std: T, rng: &mut crate::Rng) -> Result<Self> {
        let shape = shape.into();
        shape.validate()?;
        let dist = crate::random::Normal::new(mean, std)?;
        Ok(Self::from_parts(&shape, crate::random::fill(shape.num_elements(), || dist.sample(rng))))
    }

    /// Xavier/Glorot uniform initialisation with explicit fans.
    ///
    /// # Errors
    /// * Shape errors as in [`Tensor::new`].
    /// * [`MathError::InvalidArgument`] if `fan_in + fan_out == 0`.
    pub fn xavier_uniform(
        shape: impl Into<Shape>,
        fan_in: usize,
        fan_out: usize,
        rng: &mut crate::Rng,
    ) -> Result<Self> {
        let b: T = crate::random::xavier_bound(fan_in, fan_out)?;
        Self::rand_uniform(shape, -b, b, rng)
    }

    /// Kaiming/He normal initialisation with an explicit `fan_in`.
    ///
    /// # Errors
    /// * Shape errors as in [`Tensor::new`].
    /// * [`MathError::InvalidArgument`] if `fan_in == 0`.
    pub fn kaiming_normal(shape: impl Into<Shape>, fan_in: usize, rng: &mut crate::Rng) -> Result<Self> {
        let std: T = crate::random::kaiming_std(fan_in)?;
        Self::randn(shape, T::ZERO, std, rng)
    }
}

/// Layout operations: joining and slicing along an axis.
impl<T: Numeric> Tensor<T> {
    fn check_axis(&self, axis: usize) -> Result<()> {
        if axis < self.rank() {
            Ok(())
        } else {
            Err(MathError::OutOfBounds { index: vec![axis], shape: self.shape().clone() })
        }
    }

    /// Number of elements in one step along `axis` (product of the trailing dims).
    fn inner(&self, axis: usize) -> usize {
        self.layout.dims()[axis + 1..].iter().product()
    }

    /// Joins tensors along an existing `axis`. All other dimensions must match.
    ///
    /// Multi-head attention concatenates the heads' outputs along the feature axis:
    /// `[T, d_h] × H → [T, H·d_h]`.
    ///
    /// # Errors
    /// * [`MathError::EmptyTensor`] if `tensors` is empty.
    /// * [`MathError::OutOfBounds`] if `axis >= rank`.
    /// * [`MathError::DimensionMismatch`] if the ranks differ (`expected`: first tensor's rank).
    /// * [`MathError::ShapeMismatch`] if a dimension other than `axis` differs
    ///   (`expected`: first tensor's shape).
    pub fn concat(tensors: &[&Tensor<T>], axis: usize) -> Result<Self> {
        let first = *tensors.first().ok_or(MathError::EmptyTensor)?;
        first.check_axis(axis)?;
        let dims = first.layout.dims();
        let mut axis_len = 0;
        for t in tensors {
            if t.rank() != first.rank() {
                return Err(MathError::DimensionMismatch { expected: first.rank(), found: t.rank() });
            }
            let other = t.layout.dims();
            if (0..dims.len()).any(|d| d != axis && dims[d] != other[d]) {
                return Err(MathError::ShapeMismatch {
                    expected: first.shape().clone(),
                    found: t.shape().clone(),
                });
            }
            axis_len += other[axis];
        }
        let outer: usize = dims[..axis].iter().product();
        let inner = first.inner(axis);
        let mut data = Vec::with_capacity(outer * axis_len * inner);
        for o in 0..outer {
            for t in tensors {
                let run = t.layout.dims()[axis] * inner;
                data.extend_from_slice(&t.as_slice()[o * run..(o + 1) * run]);
            }
        }
        let mut out_dims = dims.to_vec();
        out_dims[axis] = axis_len;
        Ok(Self::from_parts(&Shape::from(out_dims), data))
    }

    /// Joins equally shaped tensors along a **new** axis inserted at `axis`
    /// (`0..=rank`). Stacking `B` sequences `[T]` along 0 gives a batch `[B, T]`.
    ///
    /// # Errors
    /// * [`MathError::EmptyTensor`] if `tensors` is empty.
    /// * [`MathError::OutOfBounds`] if `axis > rank`.
    /// * [`MathError::ShapeMismatch`] if the shapes differ.
    pub fn stack(tensors: &[&Tensor<T>], axis: usize) -> Result<Self> {
        let first = *tensors.first().ok_or(MathError::EmptyTensor)?;
        if axis > first.rank() {
            return Err(MathError::OutOfBounds { index: vec![axis], shape: first.shape().clone() });
        }
        let mut dims = first.layout.dims().to_vec();
        dims.insert(axis, 1);
        let expanded: Vec<Tensor<T>> = tensors
            .iter()
            .map(|t| {
                if t.shape() == first.shape() {
                    Ok(Self { layout: Layout::row_major(&Shape::from(dims.as_slice())), data: t.data.clone() })
                } else {
                    Err(MathError::ShapeMismatch { expected: first.shape().clone(), found: t.shape().clone() })
                }
            })
            .collect::<Result<_>>()?;
        Self::concat(&expanded.iter().collect::<Vec<_>>(), axis)
    }

    /// Returns the sub-tensor `start .. start + len` along `axis` (a copy).
    ///
    /// # Errors
    /// * [`MathError::OutOfBounds`] if `axis >= rank` or `start + len` exceeds the axis
    ///   (`index`: `[axis, start + len]`).
    /// * [`MathError::EmptyTensor`] if `len == 0`.
    pub fn narrow(&self, axis: usize, start: usize, len: usize) -> Result<Self> {
        self.check_axis(axis)?;
        let dims = self.layout.dims();
        let end = start.checked_add(len).filter(|&e| e <= dims[axis]).ok_or_else(|| {
            MathError::OutOfBounds { index: vec![axis, start.saturating_add(len)], shape: self.shape().clone() }
        })?;
        if len == 0 {
            return Err(MathError::EmptyTensor);
        }
        let inner = self.inner(axis);
        let block = dims[axis] * inner;
        let mut data = Vec::with_capacity(self.len() / dims[axis] * len);
        for chunk in self.as_slice().chunks_exact(block) {
            data.extend_from_slice(&chunk[start * inner..end * inner]);
        }
        let mut out_dims = dims.to_vec();
        out_dims[axis] = len;
        Ok(Self::from_parts(&Shape::from(out_dims), data))
    }

    /// Splits along `axis` into pieces of the given sizes (inverse of [`Tensor::concat`]).
    ///
    /// # Errors
    /// * [`MathError::OutOfBounds`] if `axis >= rank`.
    /// * [`MathError::EmptyTensor`] if `sizes` is empty or contains 0.
    /// * [`MathError::DimensionMismatch`] if the sizes do not add up to the axis length.
    pub fn split(&self, axis: usize, sizes: &[usize]) -> Result<Vec<Self>> {
        self.check_axis(axis)?;
        if sizes.is_empty() || sizes.contains(&0) {
            return Err(MathError::EmptyTensor);
        }
        let total = sizes.iter().try_fold(0usize, |a, &s| a.checked_add(s)).unwrap_or(usize::MAX);
        if total != self.layout.dims()[axis] {
            return Err(MathError::DimensionMismatch { expected: self.layout.dims()[axis], found: total });
        }
        let mut start = 0;
        sizes
            .iter()
            .map(|&len| {
                let piece = self.narrow(axis, start, len);
                start += len;
                piece
            })
            .collect()
    }

    /// Splits along `axis` into `n` equal pieces, e.g. a fused QKV projection
    /// `[T, 3·d]` into Q, K, V.
    ///
    /// # Errors
    /// * [`MathError::OutOfBounds`] if `axis >= rank`.
    /// * [`MathError::InvalidArgument`] if `n == 0` or `n` does not divide the axis length.
    pub fn chunk(&self, axis: usize, n: usize) -> Result<Vec<Self>> {
        self.check_axis(axis)?;
        let len = self.layout.dims()[axis];
        if n == 0 || !len.is_multiple_of(n) {
            return Err(MathError::InvalidArgument {
                reason: format!("chunk: axis {axis} of length {len} cannot be split into {n} equal parts"),
            });
        }
        self.split(axis, &vec![len / n; n])
    }
}
