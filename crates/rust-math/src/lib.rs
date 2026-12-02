//! # rust-math — v0.2.0 Operations
//!
//! Data model for the RustGPT math stack, written with the Rust standard library only
//! (no `ndarray`, `nalgebra`, `tch`, `burn` or `candle`).
//!
//! v0.1.0 defined *how numbers are stored*; v0.2.0 adds the core operations:
//! element-wise `add`/`sub`/`mul`/`div` with NumPy-style [broadcasting](broadcast),
//! `dot`, `matmul` (including batched tensors), `transpose`/`permute`, `reshape`
//! and `broadcast_to`.
//!
//! | Type | Purpose |
//! |---|---|
//! | [`Numeric`] | Element trait implemented by supported number types (`f32`, `f64`) |
//! | [`DType`] | Runtime tag of an element type |
//! | [`Shape`] | Dimensions of a container (`Scalar`, `Vector`, `Matrix`, `Tensor`) |
//! | [`Buffer`], [`Layout`] | Contiguous row-major storage and index → offset mapping |
//! | [`Scalar`], [`Vector`], [`Matrix`], [`Tensor`] | Containers |
//! | [`MathError`] | Error type returned by every fallible function |
//!
//! ## Invariants
//!
//! * Data is always stored contiguously in row-major order.
//! * Containers are never empty: every dimension is at least 1.
//!   Creating an empty container returns [`MathError::EmptyTensor`].
//! * Operations never panic on bad input: shape problems are returned as [`MathError`].
//!   Floating-point edge cases (division by zero, overflow) follow IEEE-754
//!   and yield `inf`/`NaN` rather than an error.
//!
//! ## Example
//!
//! ```
//! use rust_math::{Matrix, MathError};
//!
//! let x = Matrix::from_rows(&[vec![1.0f32, 2.0], vec![3.0, 4.0]])?;
//! let w = Matrix::from_rows(&[vec![1.0f32, 0.0], vec![0.0, 1.0]])?;
//! let b = Matrix::from_rows(&[vec![10.0f32, 20.0]])?; // 1×2 bias, broadcast over rows
//! let y = (&x.matmul(&w)? + &b)?;
//! assert_eq!(y.as_slice(), &[11.0, 22.0, 13.0, 24.0]);
//! # Ok::<(), MathError>(())
//! ```

#![warn(missing_docs)]
// `Vector`, `Matrix` and `Tensor` are never empty by construction, so `is_empty` would always be false.
#![allow(clippy::len_without_is_empty)]

#[macro_use]
mod macros;

pub mod broadcast;
pub mod dtype;
pub mod error;
mod kernels;
pub mod matrix;
pub mod memory;
pub mod numeric;
pub mod scalar;
pub mod shape;
pub mod tensor;
pub mod vector;

pub use broadcast::broadcast_shapes;
pub use dtype::DType;
pub use error::{MathError, Result};
pub use matrix::Matrix;
pub use memory::{Buffer, Layout};
pub use numeric::Numeric;
pub use scalar::Scalar;
pub use shape::Shape;
pub use tensor::Tensor;
pub use vector::Vector;
