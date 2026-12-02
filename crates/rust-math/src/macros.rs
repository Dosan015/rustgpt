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

/// Generates whole-container reductions and element-wise float functions for a
/// container with `as_slice` and `map`. Requires `T: Float`.
macro_rules! float_ops {
    ($ty:ident) => {
        impl<T: $crate::numeric::Float> $ty<T> {
            /// Sum of all elements (accumulated in `f64`).
            pub fn sum(&self) -> T {
                let d = self.as_slice();
                $crate::reduce::total(d, |dims| $crate::reduce::sum_axis(d, dims, 0))
            }

            /// Arithmetic mean of all elements (accumulated in `f64`).
            pub fn mean(&self) -> T {
                let d = self.as_slice();
                $crate::reduce::total(d, |dims| $crate::reduce::mean_axis(d, dims, 0))
            }

            /// Population variance of all elements (divides by `n`; two-pass, `f64`).
            pub fn variance(&self) -> T {
                let d = self.as_slice();
                $crate::reduce::total(d, |dims| $crate::reduce::variance_axis(d, dims, 0))
            }

            /// Largest element. Returns NaN if any element is NaN.
            pub fn max(&self) -> T {
                let d = self.as_slice();
                $crate::reduce::total(d, |dims| $crate::reduce::max_axis(d, dims, 0))
            }

            /// Smallest element. Returns NaN if any element is NaN.
            pub fn min(&self) -> T {
                let d = self.as_slice();
                $crate::reduce::total(d, |dims| $crate::reduce::min_axis(d, dims, 0))
            }

            /// Row-major (flat) index of the largest element: the first NaN if
            /// there is one, otherwise the first occurrence of the maximum.
            pub fn argmax(&self) -> usize {
                let d = self.as_slice();
                $crate::reduce::total(d, |dims| $crate::reduce::argmax_axis(d, dims, 0))
            }

            /// Row-major (flat) index of the smallest element: the first NaN if
            /// there is one, otherwise the first occurrence of the minimum.
            pub fn argmin(&self) -> usize {
                let d = self.as_slice();
                $crate::reduce::total(d, |dims| $crate::reduce::argmin_axis(d, dims, 0))
            }

            /// Element-wise `eˣ`.
            pub fn exp(&self) -> Self {
                self.map(T::exp)
            }

            /// Element-wise natural logarithm (`ln 0 = -inf`, negative → NaN).
            pub fn ln(&self) -> Self {
                self.map(T::ln)
            }

            /// Element-wise square root (negative → NaN).
            pub fn sqrt(&self) -> Self {
                self.map(T::sqrt)
            }

            /// Element-wise power `xᵖ`.
            pub fn powf(&self, p: T) -> Self {
                self.map(|x| x.powf(p))
            }

            /// Element-wise hyperbolic tangent.
            pub fn tanh(&self) -> Self {
                self.map(T::tanh)
            }

            /// Element-wise absolute value.
            pub fn abs(&self) -> Self {
                self.map(T::abs)
            }
        }
    };
}
