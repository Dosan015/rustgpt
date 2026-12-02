//! Rank-N container.

use std::fmt;

use crate::broadcast;
use crate::dtype::DType;
use crate::error::{MathError, Result};
use crate::kernels;
use crate::matrix::Matrix;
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
        Ok(Self { layout: Layout::row_major(&shape), data: Buffer::from_vec(data) })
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
        Ok(Self { layout: Layout::row_major(&shape), data })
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
        let src = self.as_slice();
        let mut data = Vec::with_capacity(self.len());
        broadcast::walk(&new_dims, [&src_strides], |[i]| data.push(src[i]));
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
        for t in [self, other] {
            if t.rank() < 2 {
                return Err(MathError::DimensionMismatch { expected: 2, found: t.rank() });
            }
        }
        let (a_batch, a_mat) = self.layout.dims().split_at(self.rank() - 2);
        let (b_batch, b_mat) = other.layout.dims().split_at(other.rank() - 2);
        let (m, k, n) = (a_mat[0], a_mat[1], b_mat[1]);
        if b_mat[0] != k {
            return Err(MathError::DimensionMismatch { expected: k, found: b_mat[0] });
        }
        let batch = broadcast::broadcast_dims(a_batch, b_batch).ok_or_else(|| MathError::ShapeMismatch {
            expected: Shape::from(a_batch),
            found: Shape::from(b_batch),
        })?;
        // Strides in units of whole matrices: one step = one m×k (or k×n) block.
        let sa = broadcast::broadcast_strides(a_batch, &batch);
        let sb = broadcast::broadcast_strides(b_batch, &batch);
        let (a, b) = (self.as_slice(), other.as_slice());
        let mut out = vec![T::ZERO; batch.iter().product::<usize>() * m * n];
        let mut blocks = out.chunks_exact_mut(m * n);
        broadcast::walk(&batch, [&sa, &sb], |[i, j]| {
            let block = blocks.next().expect("one output block per batch index");
            kernels::gemm_acc(&a[i * m * k..(i + 1) * m * k], &b[j * k * n..(j + 1) * k * n], block, m, k, n);
        });
        let mut dims = batch;
        dims.extend([m, n]);
        Ok(Self::from_parts(&Shape::from(dims), out))
    }
}

elementwise_ops!(Tensor);
