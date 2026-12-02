//! Memory layout: contiguous row-major storage.
//!
//! A matrix
//!
//! ```text
//! 1 2 3
//! 4 5 6
//! ```
//!
//! is stored as `[1, 2, 3, 4, 5, 6]`. For shape `[d0, d1, …, dn]` the element at
//! index `[i0, i1, …, in]` lives at offset `Σ ik · stride_k`, where
//! `stride_n = 1` and `stride_k = stride_{k+1} · d_{k+1}`.

use crate::error::{MathError, Result};
use crate::shape::Shape;

/// Contiguous, growable element storage. All containers keep their data in a `Buffer`.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Buffer<T> {
    data: Vec<T>,
}

impl<T> Buffer<T> {
    /// Creates an empty buffer.
    pub fn new() -> Self {
        Self { data: Vec::new() }
    }

    /// Creates an empty buffer with room for `capacity` elements.
    pub fn with_capacity(capacity: usize) -> Self {
        Self { data: Vec::with_capacity(capacity) }
    }

    /// Wraps an existing vector without copying.
    pub fn from_vec(data: Vec<T>) -> Self {
        Self { data }
    }

    /// Returns the number of stored elements.
    pub fn len(&self) -> usize {
        self.data.len()
    }

    /// Returns the number of elements the buffer can hold without reallocating.
    pub fn capacity(&self) -> usize {
        self.data.capacity()
    }

    /// Returns `true` if the buffer holds no elements.
    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }

    /// Appends an element.
    pub fn push(&mut self, value: T) {
        self.data.push(value);
    }

    /// Returns a reference to the element at `offset`.
    ///
    /// # Errors
    /// [`MathError::OutOfBounds`] if `offset >= len()`.
    pub fn get(&self, offset: usize) -> Result<&T> {
        let len = self.len();
        self.data.get(offset).ok_or_else(|| out_of_bounds(offset, len))
    }

    /// Returns a mutable reference to the element at `offset`.
    ///
    /// # Errors
    /// [`MathError::OutOfBounds`] if `offset >= len()`.
    pub fn get_mut(&mut self, offset: usize) -> Result<&mut T> {
        let len = self.len();
        self.data.get_mut(offset).ok_or_else(|| out_of_bounds(offset, len))
    }

    /// Returns the elements as a slice.
    pub fn as_slice(&self) -> &[T] {
        &self.data
    }

    /// Returns the elements as a mutable slice.
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        &mut self.data
    }

    /// Returns an iterator over the elements.
    pub fn iter(&self) -> std::slice::Iter<'_, T> {
        self.data.iter()
    }

    /// Consumes the buffer and returns the underlying vector.
    pub fn into_vec(self) -> Vec<T> {
        self.data
    }
}

impl<T: Clone> Buffer<T> {
    /// Creates a buffer of `len` copies of `value`.
    pub fn filled(len: usize, value: T) -> Self {
        Self { data: vec![value; len] }
    }
}

impl<T> From<Vec<T>> for Buffer<T> {
    fn from(data: Vec<T>) -> Self {
        Self::from_vec(data)
    }
}

fn out_of_bounds(offset: usize, len: usize) -> MathError {
    MathError::OutOfBounds { index: vec![offset], shape: Shape::Vector(len) }
}

/// Maps multi-dimensional indices to offsets in a [`Buffer`] (row-major).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Layout {
    shape: Shape,
    dims: Vec<usize>,
    strides: Vec<usize>,
}

impl Layout {
    /// Creates the row-major layout for `shape`. The stored shape is canonicalised.
    pub fn row_major(shape: &Shape) -> Self {
        Self::from_shape(shape.clone())
    }

    /// Like [`Layout::row_major`], taking ownership of the shape (no copy of its dimensions).
    pub fn from_shape(shape: Shape) -> Self {
        let shape = shape.into_canonical();
        let dims = shape.dims();
        let strides = row_major_strides(&dims);
        Self { shape, dims, strides }
    }

    /// Returns the shape this layout describes.
    pub fn shape(&self) -> &Shape {
        &self.shape
    }

    /// Returns the dimensions, outermost first.
    pub fn dims(&self) -> &[usize] {
        &self.dims
    }

    /// Returns the strides: how many elements to skip to advance one step along each axis.
    pub fn strides(&self) -> &[usize] {
        &self.strides
    }

    /// Returns the number of elements described by the layout.
    pub fn num_elements(&self) -> usize {
        self.shape.num_elements()
    }

    /// Converts a multi-dimensional index into a buffer offset.
    ///
    /// # Errors
    /// * [`MathError::DimensionMismatch`] if `index.len()` differs from the rank.
    /// * [`MathError::OutOfBounds`] if any component is too large.
    pub fn offset(&self, index: &[usize]) -> Result<usize> {
        if index.len() != self.dims.len() {
            return Err(MathError::DimensionMismatch {
                expected: self.dims.len(),
                found: index.len(),
            });
        }
        let mut offset = 0;
        for ((&i, &d), &s) in index.iter().zip(&self.dims).zip(&self.strides) {
            if i >= d {
                return Err(MathError::OutOfBounds {
                    index: index.to_vec(),
                    shape: self.shape.clone(),
                });
            }
            offset += i * s;
        }
        Ok(offset)
    }
}

/// Row-major strides for `dims`: `[2, 3, 4]` → `[12, 4, 1]`.
pub(crate) fn row_major_strides(dims: &[usize]) -> Vec<usize> {
    let mut strides = vec![1; dims.len()];
    for k in (0..dims.len().saturating_sub(1)).rev() {
        strides[k] = strides[k + 1] * dims[k + 1];
    }
    strides
}
