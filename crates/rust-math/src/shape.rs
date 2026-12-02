//! Container dimensions.

use std::fmt;
use std::hash::{Hash, Hasher};

use crate::error::{MathError, Result};

/// Dimensions of a container.
///
/// ```
/// use rust_math::Shape;
///
/// let s = Shape::Tensor(vec![2, 8, 512, 768]);
/// assert_eq!(s.rank(), 4);
/// assert_eq!(s.num_elements(), 2 * 8 * 512 * 768);
///
/// // Shapes compare by their dimensions, whatever variant built them.
/// assert_eq!(Shape::Tensor(vec![512, 768]), Shape::Matrix(512, 768));
/// ```
#[derive(Debug, Clone)]
pub enum Shape {
    /// Rank 0: a single value.
    Scalar,
    /// Rank 1: `len` elements.
    Vector(usize),
    /// Rank 2: `rows × cols`.
    Matrix(usize, usize),
    /// Any rank, dimensions listed outermost first.
    Tensor(Vec<usize>),
}

impl Shape {
    /// Creates a validated shape in canonical form (see [`Shape::canonical`]).
    ///
    /// # Errors
    /// See [`Shape::validate`].
    pub fn new(dims: &[usize]) -> Result<Shape> {
        let shape = Shape::from(dims);
        shape.validate()?;
        Ok(shape)
    }

    /// Returns the dimensions, outermost first. Empty for a scalar.
    pub fn dims(&self) -> Vec<usize> {
        match self {
            Self::Scalar => vec![],
            Self::Vector(n) => vec![*n],
            Self::Matrix(r, c) => vec![*r, *c],
            Self::Tensor(d) => d.clone(),
        }
    }

    /// Calls `f` with the dimensions as a slice, without allocating (unlike [`Shape::dims`]).
    pub fn with_dims<R>(&self, f: impl FnOnce(&[usize]) -> R) -> R {
        match self {
            Self::Scalar => f(&[]),
            Self::Vector(n) => f(std::slice::from_ref(n)),
            Self::Matrix(r, c) => f(&[*r, *c]),
            Self::Tensor(d) => f(d),
        }
    }

    /// Converts into canonical form without copying the dimension list.
    pub(crate) fn into_canonical(self) -> Shape {
        match self {
            Self::Tensor(d) if d.len() <= 2 => Shape::from(d.as_slice()),
            other => other,
        }
    }

    /// Returns the size of dimension `axis`.
    ///
    /// # Errors
    /// [`MathError::OutOfBounds`] if `axis >= rank()`.
    pub fn dim(&self, axis: usize) -> Result<usize> {
        self.dims().get(axis).copied().ok_or_else(|| MathError::OutOfBounds {
            index: vec![axis],
            shape: self.clone(),
        })
    }

    /// Returns the number of dimensions.
    pub fn rank(&self) -> usize {
        match self {
            Self::Scalar => 0,
            Self::Vector(_) => 1,
            Self::Matrix(..) => 2,
            Self::Tensor(d) => d.len(),
        }
    }

    /// Returns the total number of elements (product of the dimensions, 1 for a scalar).
    pub fn num_elements(&self) -> usize {
        match self {
            Self::Scalar => 1,
            Self::Vector(n) => *n,
            Self::Matrix(r, c) => r * c,
            Self::Tensor(d) => d.iter().product(),
        }
    }

    /// Returns `true` if the rank is 0.
    pub fn is_scalar(&self) -> bool {
        self.rank() == 0
    }

    /// Returns `true` if the rank is 1.
    pub fn is_vector(&self) -> bool {
        self.rank() == 1
    }

    /// Returns `true` if the rank is 2.
    pub fn is_matrix(&self) -> bool {
        self.rank() == 2
    }

    /// Returns the same shape using the most specific variant:
    /// rank 0 → `Scalar`, 1 → `Vector`, 2 → `Matrix`, otherwise `Tensor`.
    pub fn canonical(&self) -> Shape {
        self.clone().into_canonical()
    }

    /// Checks that the shape can back a container.
    ///
    /// # Errors
    /// * [`MathError::EmptyTensor`] if any dimension is 0.
    /// * [`MathError::InvalidShape`] if the element count overflows `usize`.
    pub fn validate(&self) -> Result<()> {
        self.with_dims(|dims| {
            if dims.contains(&0) {
                return Err(MathError::EmptyTensor);
            }
            dims.iter().try_fold(1usize, |acc, &d| acc.checked_mul(d)).ok_or_else(|| MathError::InvalidShape {
                reason: format!("number of elements in {self} overflows usize"),
            })?;
            Ok(())
        })
    }
}

impl PartialEq for Shape {
    fn eq(&self, other: &Self) -> bool {
        self.with_dims(|a| other.with_dims(|b| a == b))
    }
}

impl Eq for Shape {}

impl Hash for Shape {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.with_dims(|d| d.hash(state));
    }
}

impl From<&[usize]> for Shape {
    fn from(dims: &[usize]) -> Self {
        match *dims {
            [] => Self::Scalar,
            [n] => Self::Vector(n),
            [r, c] => Self::Matrix(r, c),
            _ => Self::Tensor(dims.to_vec()),
        }
    }
}

impl From<Vec<usize>> for Shape {
    fn from(dims: Vec<usize>) -> Self {
        Shape::from(dims.as_slice())
    }
}

impl<const N: usize> From<[usize; N]> for Shape {
    fn from(dims: [usize; N]) -> Self {
        Shape::from(dims.as_slice())
    }
}

impl From<usize> for Shape {
    fn from(len: usize) -> Self {
        Self::Vector(len)
    }
}

impl From<(usize, usize)> for Shape {
    fn from((rows, cols): (usize, usize)) -> Self {
        Self::Matrix(rows, cols)
    }
}

impl fmt::Display for Shape {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:?}", self.dims())
    }
}
