//! # rust-vulkan
//!
//! Runs RustGPT kernels on any GPU with a Vulkan driver, **std only** (SPEC §5g): integrated
//! GPUs such as Intel UHD/Iris Xe (Mesa ANV) and AMD APUs, discrete cards, phone GPUs, and
//! Mesa's CPU implementation (lavapipe). There are no crates and no build script: the
//! Vulkan loader (`libvulkan.so.1`) and shaderc (`libshaderc_shared.so.1`, the GLSL → SPIR-V
//! compiler) are loaded at run time with `dlopen`, so the crate builds everywhere and
//! reports [`Error::Unavailable`] where they are missing.
//!
//! v0.1.0 (stage V1) is the foundation:
//! * [`Device`]: a device's queue, with [`DeviceInfo`] for every device the loader lists;
//! * [`Buffer`]: typed storage buffers in host-visible memory (on an integrated GPU the
//!   CPU's own RAM, so uploads and downloads are plain copies);
//! * [`Device::compile`] → [`Kernel`]: GLSL compute shaders compiled by shaderc at run time;
//!   their buffers, push constants and workgroup size are read from the SPIR-V, and every
//!   dispatch is checked against them;
//! * [`Commands`]: batches of dispatches with a barrier between each, timed on the GPU;
//! * [`Ops::gemm`]: `f32` matrix products whose results equal a sequential fused
//!   multiply-add loop bit for bit.
//!
//! v0.2.0 (stage V2) adds the training kernels of a Llama model on [`Ops`]: products in
//! every layout ([`Gemm`]: transposes, batches, strides, offsets, accumulation), `add`,
//! `axpy`, `scale`, SwiGLU, the embedding ([`Tokens`]), RMSNorm, RoPE ([`RopeTables`]),
//! `permute_heads`, the causal softmax, cross-entropy, AdamW ([`AdamWStep`]) and
//! `sum_squares`, forward and backward. See [`Ops`] for which of them give the CPU's bits.
//!
//! v0.3.0 (stage V3) adds [`GpuModel`]: a dense Llama `rust_gpt::Gpt` on the device, its
//! forward pass, loss and backward pass recorded into one batch per training step.
//!
//! v0.4.0 (stage V4) trains it: [`train::train_resumable`] (the CPU trainer's loop with
//! AdamW on the device, resumable bit for bit) and the `rustgpt-vk` command line ([`cli`]),
//! with `rustgpt train`'s options and files. [`Ops::dropout`] gives rust-cuda's masks.
//!
//! v0.14.0 (SPEC §5i E6) adds [`VkGraph`]: rust-llm's graph engine on the device, so Qwen3,
//! Llama, Qwen3.5, Mistral and Gemma 3 models with `Q8_0`, `Q4_0`, bf16 or `f32` matrices run on
//! any Vulkan GPU (`rustllm-vk --engine graph`).
//!
//! Devices are opened with `robustBufferAccess`: a kernel that indexes past the end of a
//! buffer reads zeros or values of that buffer and cannot write outside it.
//!
//! ```no_run
//! use rust_vulkan::Device;
//! let dev = Device::best()?;
//! let add = dev.compile(r#"
//!     #version 450
//!     layout(local_size_x = 64) in;
//!     layout(std430, binding = 0) readonly buffer A { float a[]; };
//!     layout(std430, binding = 1) readonly buffer B { float b[]; };
//!     layout(std430, binding = 2) writeonly buffer C { float c[]; };
//!     layout(push_constant) uniform P { uint n; } p;
//!     void main() {
//!         uint i = gl_GlobalInvocationID.x;
//!         if (i < p.n) c[i] = a[i] + b[i];
//!     }"#, "add.comp", &[])?;
//! let (a, b) = (dev.upload(&[1.0f32, 2.0])?, dev.upload(&[3.0f32, 4.0])?);
//! let c = dev.alloc::<f32>(2)?;
//! dev.run(&add, [1, 1, 1], &[a.arg(), b.arg(), c.arg(), 2u32.into()])?;
//! assert_eq!(c.download()?, [4.0, 6.0]);
//! # Ok::<(), rust_vulkan::Error>(())
//! ```
//!
//! `unsafe` code lives only in the private `sys` (the C entry points and structures) and
//! `driver` (their safe wrappers) modules; everything else is safe Rust.

#![warn(missing_docs)]
#![deny(unsafe_code)]

mod buffer;
mod decode;
pub mod cli;
mod device;
#[allow(unsafe_code)]
mod driver;
mod error;
pub mod graph;
mod kernel;
pub mod llm;
mod model;
mod ops;
mod spirv;
pub mod train;
#[allow(unsafe_code)]
mod sys;

pub use buffer::Buffer;
pub use decode::{GpuDecoder, GpuQwen3};
pub use device::{Device, DeviceInfo, DeviceKind};
pub use driver::DeviceCopy;
pub use error::{Error, Result};
pub use graph::{VkGraph, VkGraphEngine};
pub use kernel::{Commands, Kernel, KernelArg, Scalar};
pub use model::GpuModel;
pub use ops::{AdamWStep, Gemm, Ops, Q8Vector, Q8Weights, RopeTables, Targets, Tokens, GEMM_TILE, Q8_BLOCK, Q8_PART_BYTES};
