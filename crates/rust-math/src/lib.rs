//! # rust-math — v0.14.0 NEON/AVX2 matmul + slice BLAS
//!
//! Data model for the RustGPT math stack, written with the Rust standard library only
//! (no `ndarray`, `nalgebra`, `tch`, `burn` or `candle`).
//!
//! v0.1.0 defined *how numbers are stored*; v0.2.0 adds the core operations:
//! element-wise `add`/`sub`/`mul`/`div` with NumPy-style [broadcasting](broadcast),
//! `dot`, `matmul` (including batched tensors), `transpose`/`permute`, `reshape`
//! and `broadcast_to`. v0.3.0 adds reductions (`sum`, `mean`, `variance`, `max`,
//! `min`, `argmax`, whole-container or per axis) and element-wise `exp`, `ln`,
//! `sqrt`, `powf`, `tanh`, `abs` for [`Float`] element types. v0.4.0 adds a
//! deterministic [`Rng`] with uniform/normal/Xavier/Kaiming initialisers and
//! `concat`, `stack`, `split`, `chunk`, `narrow` on tensors. v0.5.0 runs large
//! `matmul`s on several threads (see [`parallel`]) with bit-identical results.
//! v0.6.0 replaces the matmul kernel with a register-blocked 4×16 micro-kernel
//! (≈ 1.65× faster, still bit-identical to the naive loop). v0.7.0 adds
//! [`Tensor::matmul_nt`] (`A·Bᵀ`) and [`Tensor::matmul_tn`] (`Aᵀ·B`), which read the
//! transposed operand through strides instead of copying it. v0.8.0 adds a NEON FMA
//! micro-kernel for `f32` on `aarch64` (see [`simd`]; the crate's only `unsafe` code).
//! v0.9.0 adds 1×16 SIMD tiles for one-row products (generation) and cuts allocations
//! when building tensors ([`Shape::with_dims`], [`Layout::from_shape`]). v0.10.0 exposes
//! [`blas::gemm_acc`] on plain slices for callers that manage their own buffers.
//! v0.11.0 adds the same kernels for `x86_64` with AVX2 + FMA, detected at run time.
//! v0.12.0 runs the ragged right columns (`n % 16`) on SIMD tiles too.
//! v0.13.0 adds a vectorised `exp` on slices ([`vmath::exp_slice`]).
//! v0.14.0 computes products with a matrix shared by all batches as one product, and adds
//! [`Tensor::matmul_tn_sum`] for their gradient.
//!
//! | Type | Purpose |
//! |---|---|
//! | [`Numeric`] | Element trait implemented by supported number types (`f32`, `f64`) |
//! | [`Float`] | `Numeric` plus ordering, `exp`/`ln`/`sqrt`/…, `f64` conversion |
//! | [`DType`] | Runtime tag of an element type |
//! | [`Shape`] | Dimensions of a container (`Scalar`, `Vector`, `Matrix`, `Tensor`) |
//! | [`Buffer`], [`Layout`] | Contiguous row-major storage and index → offset mapping |
//! | [`Scalar`], [`Vector`], [`Matrix`], [`Tensor`] | Containers |
//! | [`Rng`] | Deterministic random numbers (xoshiro256**) |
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

pub mod bf16;
pub mod blas;
pub mod broadcast;
pub mod dtype;
pub mod error;
mod kernels;
mod reduce;
pub mod matrix;
pub mod memory;
pub mod numeric;
pub mod parallel;
pub mod quant;
pub mod random;
pub mod scalar;
pub mod shape;
pub mod simd;
pub mod store;
pub mod tensor;
pub mod vector;
pub mod vmath;

pub use broadcast::broadcast_shapes;
pub use dtype::DType;
pub use error::{MathError, Result};
pub use matrix::Matrix;
pub use memory::{Buffer, Layout};
pub use numeric::{Float, Numeric};
pub use random::{Rng, RngState};
pub use scalar::Scalar;
pub use shape::Shape;
pub use tensor::Tensor;
pub use vector::Vector;
