//! Rank-1 container.

use std::fmt;

use crate::broadcast;
use crate::dtype::DType;
use crate::error::{MathError, Result};
use crate::kernels;
use crate::memory::Buffer;
use crate::numeric::Numeric;
use crate::shape::Shape;

/// A non-empty, contiguous list of numbers. Shape [`Shape::Vector`].
#[derive(Debug, Clone, PartialEq)]
pub struct Vector<T: Numeric> {
    data: Buffer<T>,
}

impl<T: Numeric> Vector<T> {
    /// Creates a vector from the given elements.
    ///
    /// # Errors
    /// [`MathError::EmptyTensor`] if `data` is empty.
    pub fn new(data: Vec<T>) -> Result<Self> {
        if data.is_empty() {
            return Err(MathError::EmptyTensor);
        }
        Ok(Self { data: Buffer::from_vec(data) })
    }

    /// Creates a vector with zeros.
    ///
    /// # Errors
    /// [`MathError::EmptyTensor`] if `len == 0`.
    pub fn zeros(len: usize) -> Result<Self> {
        Self::filled(len, T::ZERO)
    }

    /// Creates a vector with ones.
    ///
    /// # Errors
    /// [`MathError::EmptyTensor`] if `len == 0`.
    pub fn ones(len: usize) -> Result<Self> {
        Self::filled(len, T::ONE)
    }

    /// Creates a vector with `len` copies of `value`.
    ///
    /// # Errors
    /// [`MathError::EmptyTensor`] if `len == 0`.
    pub fn filled(len: usize, value: T) -> Result<Self> {
        Shape::Vector(len).validate()?;
        Ok(Self { data: Buffer::filled(len, value) })
    }

    /// Wraps a buffer that is known to be non-empty.
    pub(crate) fn from_buffer(data: Buffer<T>) -> Self {
        debug_assert!(!data.is_empty());
        Self { data }
    }

    /// Returns the number of elements.
    pub fn len(&self) -> usize {
        self.data.len()
    }

    /// Returns `Shape::Vector(len)`.
    pub fn shape(&self) -> Shape {
        Shape::Vector(self.len())
    }

    /// Returns the element type.
    pub fn dtype(&self) -> DType {
        T::DTYPE
    }

    /// Returns the element at `index`.
    ///
    /// # Errors
    /// [`MathError::OutOfBounds`] if `index >= len()`.
    pub fn get(&self, index: usize) -> Result<T> {
        self.data.get(index).copied()
    }

    /// Overwrites the element at `index`.
    ///
    /// # Errors
    /// [`MathError::OutOfBounds`] if `index >= len()`.
    pub fn set(&mut self, index: usize, value: T) -> Result<()> {
        *self.data.get_mut(index)? = value;
        Ok(())
    }

    /// Returns an iterator over the elements.
    pub fn iter(&self) -> std::slice::Iter<'_, T> {
        self.data.iter()
    }

    /// Returns the elements as a slice.
    pub fn as_slice(&self) -> &[T] {
        self.data.as_slice()
    }

    /// Returns the underlying storage.
    pub fn buffer(&self) -> &Buffer<T> {
        &self.data
    }

    /// Consumes the vector and returns its elements.
    pub fn into_vec(self) -> Vec<T> {
        self.data.into_vec()
    }
}

impl<T: Numeric> TryFrom<Vec<T>> for Vector<T> {
    type Error = MathError;

    fn try_from(data: Vec<T>) -> Result<Self> {
        Self::new(data)
    }
}

impl<'a, T: Numeric> IntoIterator for &'a Vector<T> {
    type Item = &'a T;
    type IntoIter = std::slice::Iter<'a, T>;

    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

impl<T: Numeric> fmt::Display for Vector<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "[")?;
        for (i, x) in self.iter().enumerate() {
            if i > 0 {
                write!(f, ", ")?;
            }
            write!(f, "{x}")?;
        }
        write!(f, "]")
    }
}

impl<T: Numeric> Vector<T> {
    /// Applies `f` to every element.
    pub fn map(&self, f: impl Fn(T) -> T) -> Self {
        Self::from_buffer(self.iter().map(|&x| f(x)).collect::<Vec<_>>().into())
    }

    /// Combines two vectors element-wise with `f`. A length-1 vector broadcasts.
    ///
    /// # Errors
    /// [`MathError::ShapeMismatch`] if the lengths differ and neither is 1.
    pub fn zip_with(&self, other: &Self, f: impl Fn(T, T) -> T) -> Result<Self> {
        let (_, data) =
            broadcast::zip_with(self.as_slice(), &self.shape(), other.as_slice(), &other.shape(), f)?;
        Ok(Self::from_buffer(data.into()))
    }

    /// Dot product `Σ aᵢ·bᵢ`.
    ///
    /// # Errors
    /// [`MathError::DimensionMismatch`] if the lengths differ.
    pub fn dot(&self, other: &Self) -> Result<T> {
        if self.len() != other.len() {
            return Err(MathError::DimensionMismatch { expected: self.len(), found: other.len() });
        }
        Ok(kernels::dot(self.as_slice(), other.as_slice()))
    }
}

elementwise_ops!(Vector);

float_ops!(Vector);

impl<T: crate::numeric::Float> Vector<T> {
    /// Creates a vector with samples from `U[low, high)`.
    ///
    /// # Errors
    /// * [`MathError::EmptyTensor`] if `len == 0`.
    /// * [`MathError::InvalidArgument`] for invalid bounds (see [`Rng::uniform`](crate::Rng::uniform)).
    pub fn rand_uniform(len: usize, low: T, high: T, rng: &mut crate::Rng) -> Result<Self> {
        Shape::Vector(len).validate()?;
        let dist = crate::random::Uniform::new(low, high)?;
        Ok(Self::from_buffer(crate::random::fill(len, || dist.sample(rng)).into()))
    }

    /// Creates a vector with samples from `N(mean, std²)`.
    ///
    /// # Errors
    /// * [`MathError::EmptyTensor`] if `len == 0`.
    /// * [`MathError::InvalidArgument`] for invalid parameters (see [`Rng::normal`](crate::Rng::normal)).
    pub fn randn(len: usize, mean: T, std: T, rng: &mut crate::Rng) -> Result<Self> {
        Shape::Vector(len).validate()?;
        let dist = crate::random::Normal::new(mean, std)?;
        Ok(Self::from_buffer(crate::random::fill(len, || dist.sample(rng)).into()))
    }
}
