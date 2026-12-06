//! Rank-2 container.

use std::fmt;

use crate::broadcast;
use crate::dtype::DType;
use crate::error::{MathError, Result};
use crate::kernels;
use crate::memory::Buffer;
use crate::numeric::Numeric;
use crate::shape::Shape;
use crate::vector::Vector;

/// A non-empty `rows × cols` matrix stored row-major.
///
/// ```text
/// 1 2
/// 3 4      is stored as   [1, 2, 3, 4]
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct Matrix<T: Numeric> {
    rows: usize,
    cols: usize,
    data: Buffer<T>,
}

impl<T: Numeric> Matrix<T> {
    /// Creates a matrix from row-major data.
    ///
    /// # Errors
    /// * [`MathError::EmptyTensor`] if `rows` or `cols` is 0.
    /// * [`MathError::DimensionMismatch`] if `data.len() != rows * cols`.
    pub fn new(rows: usize, cols: usize, data: Vec<T>) -> Result<Self> {
        Shape::Matrix(rows, cols).validate()?;
        if data.len() != rows * cols {
            return Err(MathError::DimensionMismatch { expected: rows * cols, found: data.len() });
        }
        Ok(Self { rows, cols, data: Buffer::from_vec(data) })
    }

    /// Creates a matrix with zeros.
    ///
    /// # Errors
    /// [`MathError::EmptyTensor`] if `rows` or `cols` is 0.
    pub fn zeros(rows: usize, cols: usize) -> Result<Self> {
        Self::filled(rows, cols, T::ZERO)
    }

    /// Creates a matrix with ones.
    ///
    /// # Errors
    /// [`MathError::EmptyTensor`] if `rows` or `cols` is 0.
    pub fn ones(rows: usize, cols: usize) -> Result<Self> {
        Self::filled(rows, cols, T::ONE)
    }

    /// Creates a matrix with every element set to `value`.
    ///
    /// # Errors
    /// [`MathError::EmptyTensor`] if `rows` or `cols` is 0.
    pub fn filled(rows: usize, cols: usize, value: T) -> Result<Self> {
        Shape::Matrix(rows, cols).validate()?;
        Ok(Self { rows, cols, data: Buffer::filled(rows * cols, value) })
    }

    /// Creates a matrix from a list of rows.
    ///
    /// # Errors
    /// * [`MathError::EmptyTensor`] if there are no rows or the rows are empty.
    /// * [`MathError::InvalidShape`] if the rows have different lengths.
    pub fn from_rows(rows: &[Vec<T>]) -> Result<Self> {
        let cols = rows.first().map_or(0, Vec::len);
        let mut data = Vec::with_capacity(rows.len() * cols);
        for (i, row) in rows.iter().enumerate() {
            if row.len() != cols {
                return Err(MathError::InvalidShape {
                    reason: format!("row {i} has length {}, expected {cols}", row.len()),
                });
            }
            data.extend_from_slice(row);
        }
        Self::new(rows.len(), cols, data)
    }

    /// Wraps a buffer whose length is known to be `rows * cols`.
    pub(crate) fn from_buffer(rows: usize, cols: usize, data: Buffer<T>) -> Self {
        debug_assert_eq!(data.len(), rows * cols);
        Self { rows, cols, data }
    }

    /// Returns the number of rows.
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// Returns the number of columns.
    pub fn cols(&self) -> usize {
        self.cols
    }

    /// Returns `Shape::Matrix(rows, cols)`.
    pub fn shape(&self) -> Shape {
        Shape::Matrix(self.rows, self.cols)
    }

    /// Returns the number of elements (`rows * cols`).
    pub fn len(&self) -> usize {
        self.data.len()
    }

    /// Returns the element type.
    pub fn dtype(&self) -> DType {
        T::DTYPE
    }

    fn offset(&self, row: usize, col: usize) -> Result<usize> {
        if row < self.rows && col < self.cols {
            Ok(row * self.cols + col)
        } else {
            Err(MathError::OutOfBounds { index: vec![row, col], shape: self.shape() })
        }
    }

    /// Returns the element at (`row`, `col`).
    ///
    /// # Errors
    /// [`MathError::OutOfBounds`] if the position is outside the matrix.
    pub fn get(&self, row: usize, col: usize) -> Result<T> {
        let offset = self.offset(row, col)?;
        self.data.get(offset).copied()
    }

    /// Overwrites the element at (`row`, `col`).
    ///
    /// # Errors
    /// [`MathError::OutOfBounds`] if the position is outside the matrix.
    pub fn set(&mut self, row: usize, col: usize, value: T) -> Result<()> {
        let offset = self.offset(row, col)?;
        *self.data.get_mut(offset)? = value;
        Ok(())
    }

    /// Returns row `row` as a slice (no copy: rows are contiguous in memory).
    ///
    /// # Errors
    /// [`MathError::OutOfBounds`] if `row >= rows()`.
    pub fn row(&self, row: usize) -> Result<&[T]> {
        let start = self.offset(row, 0)?;
        Ok(&self.data.as_slice()[start..start + self.cols])
    }

    /// Returns column `col` as a new vector (copied: columns are strided in memory).
    ///
    /// # Errors
    /// [`MathError::OutOfBounds`] if `col >= cols()`.
    pub fn column(&self, col: usize) -> Result<Vector<T>> {
        self.offset(0, col)?;
        let data = self.data.iter().skip(col).step_by(self.cols).copied().collect();
        Ok(Vector::from_buffer(Buffer::from_vec(data)))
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

    /// Consumes the matrix and returns its row-major elements.
    pub fn into_vec(self) -> Vec<T> {
        self.data.into_vec()
    }
}

impl<T: Numeric> fmt::Display for Matrix<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "[")?;
        for row in self.data.as_slice().chunks(self.cols) {
            write!(f, "  ")?;
            for (i, x) in row.iter().enumerate() {
                if i > 0 {
                    write!(f, ", ")?;
                }
                write!(f, "{x}")?;
            }
            writeln!(f)?;
        }
        write!(f, "]")
    }
}

impl<T: Numeric> Matrix<T> {
    /// Applies `f` to every element.
    pub fn map(&self, f: impl Fn(T) -> T) -> Self {
        let data = self.data.iter().map(|&x| f(x)).collect::<Vec<_>>();
        Self::from_buffer(self.rows, self.cols, data.into())
    }

    /// Combines two matrices element-wise with `f`, broadcasting dimensions of size 1:
    /// `(n×d) ∘ (1×d)` (bias per column), `(n×d) ∘ (n×1)` (value per row), `(n×d) ∘ (1×1)`.
    ///
    /// # Errors
    /// [`MathError::ShapeMismatch`] if the shapes cannot be broadcast.
    pub fn zip_with(&self, other: &Self, f: impl Fn(T, T) -> T) -> Result<Self> {
        let (shape, data) =
            broadcast::zip_with(self.as_slice(), &self.shape(), other.as_slice(), &other.shape(), f)?;
        let dims = shape.dims();
        Ok(Self::from_buffer(dims[0], dims[1], data.into()))
    }

    /// Matrix product `self (m×k) · other (k×n) → (m×n)`.
    ///
    /// # Errors
    /// [`MathError::DimensionMismatch`] if `self.cols() != other.rows()`.
    pub fn matmul(&self, other: &Self) -> Result<Self> {
        if self.cols != other.rows {
            return Err(MathError::DimensionMismatch { expected: self.cols, found: other.rows });
        }
        let mut out = vec![T::ZERO; self.rows * other.cols];
        let ops = crate::parallel::Operands {
            a: self.as_slice(),
            b: other.as_slice(),
            ta: crate::parallel::Op::N,
            tb: crate::parallel::Op::N,
            m: self.rows,
            k: self.cols,
            n: other.cols,
        };
        crate::parallel::batched_gemm(ops, &mut out, &[(0, 0)]);
        Ok(Self::from_buffer(self.rows, other.cols, out.into()))
    }

    /// Matrix–vector product `self (m×n) · v (n) → (m)`.
    ///
    /// # Errors
    /// [`MathError::DimensionMismatch`] if `self.cols() != v.len()`.
    pub fn matvec(&self, v: &Vector<T>) -> Result<Vector<T>> {
        if self.cols != v.len() {
            return Err(MathError::DimensionMismatch { expected: self.cols, found: v.len() });
        }
        let data: Vec<T> =
            self.data.as_slice().chunks_exact(self.cols).map(|row| kernels::dot(row, v.as_slice())).collect();
        Ok(Vector::from_buffer(data.into()))
    }

    /// Returns the transpose (`cols × rows`).
    pub fn transpose(&self) -> Self {
        // Tiled copy: both the reads and the writes of a tile stay in cache. 16, not 32: the
        // writes of a tile are `rows` apart, and with a power-of-two `rows` 32 such lines share
        // too few L1 sets (512×768 on x86: 2.26 → 0.66 ns per element).
        const TILE: usize = 16;
        let (rows, cols) = (self.rows, self.cols);
        let src = self.as_slice();
        let mut data = vec![T::ZERO; src.len()];
        for r0 in (0..rows).step_by(TILE) {
            for c0 in (0..cols).step_by(TILE) {
                for r in r0..(r0 + TILE).min(rows) {
                    for c in c0..(c0 + TILE).min(cols) {
                        data[c * rows + r] = src[r * cols + c];
                    }
                }
            }
        }
        Self::from_buffer(cols, rows, data.into())
    }

    /// Returns a matrix with the same row-major data and a new shape.
    ///
    /// # Errors
    /// * [`MathError::EmptyTensor`] if `rows` or `cols` is 0.
    /// * [`MathError::ShapeMismatch`] if `rows * cols != len()`.
    pub fn reshape(&self, rows: usize, cols: usize) -> Result<Self> {
        let shape = Shape::Matrix(rows, cols);
        shape.validate()?;
        if rows * cols != self.len() {
            return Err(MathError::ShapeMismatch { expected: self.shape(), found: shape });
        }
        Ok(Self::from_buffer(rows, cols, self.data.clone()))
    }
}

elementwise_ops!(Matrix);

float_ops!(Matrix);

impl<T: crate::numeric::Float> Matrix<T> {
    /// Checks `axis` (0 = down the rows, 1 = along each row).
    fn check_axis(&self, axis: usize) -> Result<()> {
        if axis < 2 {
            Ok(())
        } else {
            Err(MathError::OutOfBounds { index: vec![axis], shape: self.shape() })
        }
    }

    /// Reduces one axis, keeping it with size 1:
    /// axis 0 → `1 × cols` (one value per column), axis 1 → `rows × 1` (one value per row).
    fn reduce(&self, axis: usize, kernel: fn(&[T], &[usize], usize) -> Vec<T>) -> Result<Self> {
        self.check_axis(axis)?;
        let data = kernel(self.as_slice(), &[self.rows, self.cols], axis);
        let (rows, cols) = if axis == 0 { (1, self.cols) } else { (self.rows, 1) };
        Ok(Self::from_buffer(rows, cols, data.into()))
    }

    /// Sum along `axis` (kept with size 1). Axis 0 → `1 × cols`, axis 1 → `rows × 1`.
    ///
    /// # Errors
    /// [`MathError::OutOfBounds`] if `axis > 1`.
    pub fn sum_axis(&self, axis: usize) -> Result<Self> {
        self.reduce(axis, crate::reduce::sum_axis)
    }

    /// Mean along `axis` (kept with size 1).
    ///
    /// # Errors
    /// [`MathError::OutOfBounds`] if `axis > 1`.
    pub fn mean_axis(&self, axis: usize) -> Result<Self> {
        self.reduce(axis, crate::reduce::mean_axis)
    }

    /// Population variance along `axis` (kept with size 1). LayerNorm uses axis 1.
    ///
    /// # Errors
    /// [`MathError::OutOfBounds`] if `axis > 1`.
    pub fn variance_axis(&self, axis: usize) -> Result<Self> {
        self.reduce(axis, crate::reduce::variance_axis)
    }

    /// Maximum along `axis` (kept with size 1). NaN propagates.
    ///
    /// # Errors
    /// [`MathError::OutOfBounds`] if `axis > 1`.
    pub fn max_axis(&self, axis: usize) -> Result<Self> {
        self.reduce(axis, crate::reduce::max_axis)
    }

    /// Minimum along `axis` (kept with size 1). NaN propagates.
    ///
    /// # Errors
    /// [`MathError::OutOfBounds`] if `axis > 1`.
    pub fn min_axis(&self, axis: usize) -> Result<Self> {
        self.reduce(axis, crate::reduce::min_axis)
    }

    /// Index of the maximum along `axis`: axis 1 gives one column index per row
    /// (e.g. the predicted token per position), axis 0 one row index per column.
    ///
    /// # Errors
    /// [`MathError::OutOfBounds`] if `axis > 1`.
    pub fn argmax_axis(&self, axis: usize) -> Result<Vec<usize>> {
        self.check_axis(axis)?;
        Ok(crate::reduce::argmax_axis(self.as_slice(), &[self.rows, self.cols], axis))
    }

    /// Index of the minimum along `axis` (see [`Matrix::argmax_axis`]).
    ///
    /// # Errors
    /// [`MathError::OutOfBounds`] if `axis > 1`.
    pub fn argmin_axis(&self, axis: usize) -> Result<Vec<usize>> {
        self.check_axis(axis)?;
        Ok(crate::reduce::argmin_axis(self.as_slice(), &[self.rows, self.cols], axis))
    }
}

impl<T: crate::numeric::Float> Matrix<T> {
    /// Creates a matrix with samples from `U[low, high)`.
    ///
    /// # Errors
    /// * [`MathError::EmptyTensor`] if `rows` or `cols` is 0.
    /// * [`MathError::InvalidArgument`] for invalid bounds.
    pub fn rand_uniform(rows: usize, cols: usize, low: T, high: T, rng: &mut crate::Rng) -> Result<Self> {
        Shape::Matrix(rows, cols).validate()?;
        let dist = crate::random::Uniform::new(low, high)?;
        Ok(Self::from_buffer(rows, cols, crate::random::fill(rows * cols, || dist.sample(rng)).into()))
    }

    /// Creates a matrix with samples from `N(mean, std²)`.
    ///
    /// # Errors
    /// * [`MathError::EmptyTensor`] if `rows` or `cols` is 0.
    /// * [`MathError::InvalidArgument`] for invalid parameters.
    pub fn randn(rows: usize, cols: usize, mean: T, std: T, rng: &mut crate::Rng) -> Result<Self> {
        Shape::Matrix(rows, cols).validate()?;
        let dist = crate::random::Normal::new(mean, std)?;
        Ok(Self::from_buffer(rows, cols, crate::random::fill(rows * cols, || dist.sample(rng)).into()))
    }

    /// Xavier/Glorot uniform weights for `Y = X·W` with `W: rows × cols`
    /// (`fan_in = rows`, `fan_out = cols`).
    ///
    /// # Errors
    /// [`MathError::EmptyTensor`] if `rows` or `cols` is 0.
    pub fn xavier_uniform(rows: usize, cols: usize, rng: &mut crate::Rng) -> Result<Self> {
        Shape::Matrix(rows, cols).validate()?;
        let b: T = crate::random::xavier_bound(rows, cols)?;
        Self::rand_uniform(rows, cols, -b, b, rng)
    }

    /// Kaiming/He normal weights for `Y = X·W` with `W: rows × cols` (`fan_in = rows`).
    ///
    /// # Errors
    /// [`MathError::EmptyTensor`] if `rows` or `cols` is 0.
    pub fn kaiming_normal(rows: usize, cols: usize, rng: &mut crate::Rng) -> Result<Self> {
        Shape::Matrix(rows, cols).validate()?;
        let std: T = crate::random::kaiming_std(rows)?;
        Self::randn(rows, cols, T::ZERO, std, rng)
    }
}
