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
        kernels::gemm_acc(self.as_slice(), other.as_slice(), &mut out, self.rows, self.cols, other.cols);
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
        // Tiled copy: both the reads and the writes of a 32×32 tile stay in cache.
        const TILE: usize = 32;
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
