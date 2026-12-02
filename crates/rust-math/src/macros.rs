//! Internal macros shared by the container types.

/// Generates `add`/`sub`/`mul`/`div`/`scale` methods and the matching `&a op &b`
/// operators for a container that has `zip_with` and `map` methods.
macro_rules! elementwise_ops {
    ($ty:ident) => {
        #[allow(clippy::should_implement_trait)]
        impl<T: $crate::numeric::Numeric> $ty<T> {
            /// Element-wise addition with broadcasting.
            ///
            /// # Errors
            /// [`MathError::ShapeMismatch`](crate::MathError::ShapeMismatch) if the shapes cannot be broadcast.
            pub fn add(&self, other: &Self) -> $crate::error::Result<Self> {
                self.zip_with(other, |a, b| a + b)
            }

            /// Element-wise subtraction with broadcasting.
            ///
            /// # Errors
            /// [`MathError::ShapeMismatch`](crate::MathError::ShapeMismatch) if the shapes cannot be broadcast.
            pub fn sub(&self, other: &Self) -> $crate::error::Result<Self> {
                self.zip_with(other, |a, b| a - b)
            }

            /// Element-wise (Hadamard) multiplication with broadcasting.
            ///
            /// # Errors
            /// [`MathError::ShapeMismatch`](crate::MathError::ShapeMismatch) if the shapes cannot be broadcast.
            pub fn mul(&self, other: &Self) -> $crate::error::Result<Self> {
                self.zip_with(other, |a, b| a * b)
            }

            /// Element-wise division with broadcasting. Division by zero follows IEEE-754 (`inf`/`NaN`).
            ///
            /// # Errors
            /// [`MathError::ShapeMismatch`](crate::MathError::ShapeMismatch) if the shapes cannot be broadcast.
            pub fn div(&self, other: &Self) -> $crate::error::Result<Self> {
                self.zip_with(other, |a, b| a / b)
            }

            /// Multiplies every element by `factor`.
            pub fn scale(&self, factor: T) -> Self {
                self.map(|x| x * factor)
            }
        }

        elementwise_ops!(@op $ty, Add, add);
        elementwise_ops!(@op $ty, Sub, sub);
        elementwise_ops!(@op $ty, Mul, mul);
        elementwise_ops!(@op $ty, Div, div);

        impl<T: $crate::numeric::Numeric> std::ops::Neg for &$ty<T> {
            type Output = $ty<T>;

            fn neg(self) -> $ty<T> {
                self.map(|x| -x)
            }
        }
    };
    (@op $ty:ident, $trait:ident, $method:ident) => {
        /// Element-wise operator with broadcasting; returns a `Result`, so use `(&a op &b)?`.
        impl<T: $crate::numeric::Numeric> std::ops::$trait for &$ty<T> {
            type Output = $crate::error::Result<$ty<T>>;

            fn $method(self, rhs: &$ty<T>) -> Self::Output {
                $ty::$method(self, rhs)
            }
        }
    };
}
