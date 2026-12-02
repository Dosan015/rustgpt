//! Rank-2 container.

use std::fmt;

use crate::dtype::DType;
use crate::error::{MathError, Result};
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
