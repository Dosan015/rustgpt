//! The [`Numeric`] element trait.

use std::fmt::{Debug, Display};
use std::ops::{Add, Div, Mul, Neg, Sub};

use crate::dtype::DType;

/// Number types that can be stored in `rust-math` containers.
///
/// Implemented for `f32` and `f64`. Integer types will follow; since unsigned
/// integers have no `Neg`, that bound will then move into a separate
/// `Signed` trait.
pub trait Numeric:
    Copy
    + Clone
    + Default
    + PartialEq
    + Debug
    + Display
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Div<Output = Self>
    + Neg<Output = Self>
    + Send
    + Sync
    + 'static
{
    /// Runtime tag of this type.
    const DTYPE: DType;
    /// Additive identity.
    const ZERO: Self;
    /// Multiplicative identity.
    const ONE: Self;
}

macro_rules! impl_numeric {
    ($t:ty, $dtype:expr) => {
        impl Numeric for $t {
            const DTYPE: DType = $dtype;
            const ZERO: Self = 0.0;
            const ONE: Self = 1.0;
        }
    };
}

impl_numeric!(f32, DType::F32);
impl_numeric!(f64, DType::F64);
