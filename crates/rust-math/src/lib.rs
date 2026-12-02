//! # rust-math — v0.1.0 Foundation
//!
//! Data model for the RustGPT math stack, written with the Rust standard library only
//! (no `ndarray`, `nalgebra`, `tch`, `burn` or `candle`).
//!
//! This release defines *how numbers are stored*, not how they are computed:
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
//! Arithmetic (`add`, `matmul`, `broadcast`, …) arrives in v0.2.0.
//!
//! ## Invariants
//!
//! * Data is always stored contiguously in row-major order.
//! * Containers are never empty: every dimension is at least 1.
//!   Creating an empty container returns [`MathError::EmptyTensor`].

#![warn(missing_docs)]
// `Vector`, `Matrix` and `Tensor` are never empty by construction, so `is_empty` would always be false.
#![allow(clippy::len_without_is_empty)]

pub mod dtype;
pub mod error;
pub mod matrix;
pub mod memory;
pub mod numeric;
pub mod scalar;
pub mod shape;
pub mod tensor;
pub mod vector;

pub use dtype::DType;
pub use error::{MathError, Result};
pub use matrix::Matrix;
pub use memory::{Buffer, Layout};
pub use numeric::Numeric;
pub use scalar::Scalar;
pub use shape::Shape;
pub use tensor::Tensor;
pub use vector::Vector;
