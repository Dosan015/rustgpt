//! # rust-grad — Autograd, layers, losses, optimisers
//!
//! Tensor-level reverse-mode automatic differentiation on top of `rust-math`,
//! written with the standard library only.
//!
//! A [`Var`] wraps a [`Tensor`](rust_math::Tensor) and remembers how it was computed.
//! Calling [`Var::backward`] on a scalar result walks that graph in reverse
//! topological order and accumulates `∂result/∂leaf` into every leaf that
//! requires a gradient.
//!
//! ```
//! use rust_grad::Var;
//! use rust_math::{MathError, Tensor};
//!
//! // y = Σ (w·x + b)²
//! let x = Var::constant(Tensor::new([2], vec![1.0f64, 2.0])?);
//! let w = Var::param(Tensor::new([2], vec![3.0, -1.0])?);
//! let b = Var::param(Tensor::new([1], vec![0.5])?);
//! let y = w.mul(&x)?.add(&b)?.powf(2.0).sum()?;
//! y.backward()?;
//!
//! // ∂y/∂w = 2(w·x + b)·x,  ∂y/∂b = Σ 2(w·x + b)   (b was broadcast)
//! assert_eq!(w.grad().unwrap().as_slice(), &[7.0, -6.0]);
//! assert_eq!(b.grad().unwrap().as_slice(), &[4.0]);
//! # Ok::<(), MathError>(())
//! ```
//!
//! On top of the autograd core, v0.2.0 adds:
//!
//! * [`nn`]: [`Linear`](nn::Linear), [`Embedding`](nn::Embedding),
//!   [`LayerNorm`](nn::LayerNorm), [`Dropout`](nn::Dropout), [`Activation`](nn::Activation),
//!   the [`Module`](nn::Module) trait and functional forms in [`nn::functional`];
//! * [`loss`]: [`cross_entropy`](loss::cross_entropy), [`cross_entropy_ignoring`](loss::cross_entropy_ignoring), [`mse`](loss::mse);
//! * [`optim`]: [`Sgd`](optim::Sgd) (momentum, weight decay), [`AdamW`](optim::AdamW)
//!   and [`clip_grad_norm`](optim::clip_grad_norm) (v0.3.0, with [`Var::set_grad`]);
//! * ops `log_softmax`, `softmax`, `index_select`, `pick`, `masked_fill`;
//! * v0.5.0: fused kernels for last-axis `softmax`/`log_softmax` and
//!   [`Var::layer_norm`], and an `exp`-based GELU (≈ 4.8× faster on `f32`);
//! * v0.6.0: [`Var::matmul_nt`], and a `matmul` backward that uses transpose-free kernels;
//! * v0.7.0: [`nn::functional::gelu_scalar`] and [`nn::LayerNorm::eps`], for slice-based inference;
//! * v0.11.0: [`Var::custom`], for operations defined in other crates;
//! * v0.12.0: Llama layers: [`Var::rms_norm`] ([`nn::RmsNorm`]), [`Var::silu`], [`Var::rope`]
//!   ([`nn::Rope`]) and their slice forms in [`nn::functional`].
//!
//! ## Semantics
//!
//! * Results of operations require a gradient iff any input does; otherwise no
//!   graph is recorded. Inside [`no_grad`] nothing is recorded at all (v0.4.0).
//! * Gradients accumulate in leaves across `backward` calls; call
//!   [`Var::zero_grad`] between optimisation steps. Intermediate gradients are
//!   not retained.
//! * Broadcast inputs receive gradients summed back to their own shape.
//! * The graph reads leaf values when `backward` runs: do not change a leaf's
//!   value (e.g. an optimiser step) between a forward pass and its `backward`.
//! * `Var` uses `Rc`/`RefCell` and is therefore not `Send`.
//! * Errors are [`rust_math::MathError`].

#![warn(missing_docs)]

pub mod gradcheck;
pub mod loss;
pub mod nn;
pub mod optim;
mod ops;
mod var;

pub use gradcheck::gradcheck;
pub use var::{is_grad_enabled, no_grad, Var};
