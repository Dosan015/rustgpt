//! Error type shared by the whole crate.

use std::fmt;

use crate::shape::Shape;

/// Errors returned by fallible operations in `rust-math`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MathError {
    /// A count did not match, e.g. the length of the data vs. the number of
    /// elements in the shape, or the rank of an index vs. the rank of a tensor.
    DimensionMismatch {
        /// The count that was required.
        expected: usize,
        /// The count that was given.
        found: usize,
    },
    /// Two shapes are incompatible, e.g. `reshape` into a shape with a different element count.
    ShapeMismatch {
        /// The shape that was required (or compatible with).
        expected: Shape,
        /// The shape that was given.
        found: Shape,
    },
    /// An index lies outside the container.
    OutOfBounds {
        /// The offending index.
        index: Vec<usize>,
        /// The shape it was checked against.
        shape: Shape,
    },
    /// A shape is malformed, e.g. ragged rows or an element count that overflows `usize`.
    InvalidShape {
        /// Human-readable explanation.
        reason: String,
    },
    /// A container would have no elements (empty data or a zero-sized dimension).
    EmptyTensor,
    /// A non-shape argument is invalid, e.g. `low > high` for a uniform
    /// distribution, a negative standard deviation, or `n == 0` for a range.
    InvalidArgument {
        /// Human-readable explanation.
        reason: String,
    },
}

/// Convenience alias: `Result<T, MathError>`.
pub type Result<T> = std::result::Result<T, MathError>;

impl fmt::Display for MathError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DimensionMismatch { expected, found } => {
                write!(f, "dimension mismatch: expected {expected}, found {found}")
            }
            Self::ShapeMismatch { expected, found } => {
                write!(f, "shape mismatch: expected {expected}, found {found}")
            }
            Self::OutOfBounds { index, shape } => {
                write!(f, "index {index:?} is out of bounds for shape {shape}")
            }
            Self::InvalidShape { reason } => write!(f, "invalid shape: {reason}"),
            Self::EmptyTensor => write!(f, "tensor has no elements"),
            Self::InvalidArgument { reason } => write!(f, "invalid argument: {reason}"),
        }
    }
}

impl std::error::Error for MathError {}
