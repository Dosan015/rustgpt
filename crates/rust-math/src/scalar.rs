//! Rank-0 container.

use std::fmt;

use crate::dtype::DType;
use crate::numeric::Numeric;
use crate::shape::Shape;

/// A single number. Rank 0, shape [`Shape::Scalar`].
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Scalar<T: Numeric> {
    value: T,
}

impl<T: Numeric> Scalar<T> {
    /// Creates a scalar holding `value`.
    pub fn new(value: T) -> Self {
        Self { value }
    }

    /// Creates a scalar holding zero.
    pub fn zero() -> Self {
        Self::new(T::ZERO)
    }

    /// Creates a scalar holding one.
    pub fn one() -> Self {
        Self::new(T::ONE)
    }

    /// Returns the stored value.
    pub fn value(&self) -> T {
        self.value
    }

    /// Replaces the stored value.
    pub fn set(&mut self, value: T) {
        self.value = value;
    }

    /// Returns [`Shape::Scalar`].
    pub fn shape(&self) -> Shape {
        Shape::Scalar
    }

    /// Returns 0.
    pub fn rank(&self) -> usize {
        0
    }

    /// Returns the element type.
    pub fn dtype(&self) -> DType {
        T::DTYPE
    }
}

impl<T: Numeric> From<T> for Scalar<T> {
    fn from(value: T) -> Self {
        Self::new(value)
    }
}

impl<T: Numeric> fmt::Display for Scalar<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.value)
    }
}
