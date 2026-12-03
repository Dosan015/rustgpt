//! LoRA fine-tuning (stage L7): the model's own weights stay frozen in their stored type
//! (`Q8`, …), and every adapted matrix `W` becomes `W + (α / r) · B · A` with small trainable
//! `A` (`r × in`) and `B` (`out × r`, zero at the start).
//!
//! * [`ops`]: the model's operations as differentiable [`rust_grad::Var`] operations, and
//!   [`FrozenMatrix`](ops::FrozenMatrix) for the frozen weights;
//! * [`LoraModel`]: Qwen3 on these operations, generic over the float type so that the
//!   gradients of the whole model can be checked in `f64`;
//! * [`Adapter`]: the trained matrices and their file;
//! * [`data`]: training examples; [`trainer`]: the training loop, resumable bit for bit.

mod adapter;
pub mod data;
mod model;
pub mod ops;
pub mod trainer;

pub use adapter::{Adapter, LoraSpec};
pub use model::{Base, LoraModel};
