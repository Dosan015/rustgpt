//! # rust-cuda
//!
//! Runs RustGPT on NVIDIA GPUs, **std only** (SPEC §5d). There are no crates and no build
//! script: the CUDA driver (`libcuda.so.1`) and NVRTC (`libnvrtc.so`) are loaded at run
//! time with `dlopen`, so the crate builds everywhere and reports
//! [`Error::Unavailable`] on machines without CUDA. Kernels are CUDA C source compiled by
//! NVRTC for the device at hand; no cuBLAS or cuDNN.
//!
//! v0.1.0 (stage G1) is the foundation:
//! * [`Device`]: a GPU's primary context and its [`DeviceInfo`];
//! * [`DeviceBuffer`]: typed device memory with checked copies;
//! * [`Device::compile`] → [`Module`] → [`Kernel`]: NVRTC compilation and launches with
//!   typed [`KernelArg`]s, checked against the kernel's parameters;
//! * [`Event`]: GPU-side timing.
//!
//! v0.2.0 (stage G2) adds the training kernels, [`Ops`]: GEMM ([`Gemm`]: NN/NT/TN, batched,
//! split-K), RMSNorm, RoPE, SwiGLU, causal softmax, cross-entropy, embedding, dropout and
//! AdamW, forward and backward, each checked against the CPU reference.
//!
//! v0.3.0 (stage G3) runs the model: [`GpuModel`] is `rust_gpt::Gpt`'s Llama architecture
//! (forward pass, cross-entropy, backward pass) on the device, matching the CPU's loss
//! and gradients.
//!
//! v0.4.0 (stage G4) trains it: [`train::train_resumable`] is `rust_gpt`'s training loop
//! with the AdamW moments on the device ([`train::GpuAdamW`]), saving the same checkpoint
//! files, and [`cli`] is the `rustgpt-gpu train` command line.
//!
//! v0.5.0 (stage G5) makes it fast: bf16 tensor-core products ([`Gemm::bf16`],
//! [`GpuModel::set_bf16`]), fused causal attention ([`Ops::flash_attention`]) and float
//! row reductions; weights, gradients and optimiser state stay f32. v0.6.0 fuses the
//! element-wise work after a product into it ([`Ops::gemm_with`], [`Epilogue`]: residual +
//! dropout, SwiGLU and its gradient, RoPE) and the inverse RoPE into the attention backward.
//!
//! v0.7.0 (stage G6) trains on several GPUs: [`DataParallel`] keeps a replica of the model
//! on every device, deals out the micro-batches and sums the gradients through page-locked
//! host memory while the backward pass runs ([`train::train_data_parallel`],
//! `rustgpt-gpu train --device 0,1`).
//!
//! v0.8.0 (stage G7) stores activations in bf16: [`Ops::gemm_bf16`] multiplies [`Bf16`]
//! matrices whose tiles are copied with `cp.async` in a three-stage pipeline (f32 or bf16
//! output, the same epilogues), and RMSNorm, dropout, cross-entropy and the fused attention
//! read and write bf16 tensors ([`Activation`]). [`GpuModel`] keeps every product operand in
//! bf16 ([`GpuModel::uses_bf16_activations`]); the residual stream, weights, gradients and
//! optimiser stay f32.
//!
//! v0.9.0 projects q, k and v with one product of packed weights (RoPE on its first two
//! thirds, [`Epilogue::Rope`]'s `columns`) that the fused attention reads in place
//! ([`Ops::flash_attention_packed`]), keeps the SwiGLU inputs g and u in bf16 ([`Input`]),
//! and can exchange gradients between GPUs as bf16 ([`DataParallel::set_bf16_gradients`]).
//!
//! ```no_run
//! use rust_cuda::{Device, LaunchConfig};
//! let dev = Device::new(0)?;
//! let module = dev.compile(r#"
//!     extern "C" __global__ void add(const float* a, const float* b, float* c, unsigned n) {
//!         unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
//!         if (i < n) c[i] = a[i] + b[i];
//!     }"#, "add.cu", &[])?;
//! let (a, b) = (dev.upload(&[1.0f32, 2.0])?, dev.upload(&[3.0f32, 4.0])?);
//! let c = dev.alloc::<f32>(2)?;
//! module.kernel("add")?.launch(LaunchConfig::linear(2, 256), &[a.arg(), b.arg(), c.arg(), 2u32.into()])?;
//! assert_eq!(c.download()?, [4.0, 6.0]);
//! # Ok::<(), rust_cuda::Error>(())
//! ```
//!
//! `unsafe` code lives only in the private `sys` (the C entry points) and `driver` (their
//! safe wrappers) modules; everything else is safe Rust.

#![warn(missing_docs)]
#![deny(unsafe_code)]

mod buffer;
mod device;
#[allow(unsafe_code)]
mod driver;
mod error;
pub mod fp8;
mod kernel;
mod model;
mod ops;
mod parallel;
#[allow(unsafe_code)]
mod sys;
pub mod train;
pub mod cli;
pub mod eval;
pub mod llm;
pub mod graph;

pub use buffer::DeviceBuffer;
pub use device::{Device, DeviceInfo, Event};
pub use driver::{Bf16, DeviceCopy};
pub use error::{Error, Result};
pub use kernel::{Kernel, KernelArg, LaunchConfig, Module};
pub use model::GpuModel;
pub use parallel::{DataParallel, MicroBatch};
pub use fp8::{Fp8Format, GroupScales, FP8_GROUP};
pub use ops::{Activation, AdamWStep, Epilogue, Fp8Operand, Fp8Scale, Gemm, Input, MoeRouting, Ops, Output, RmsBackward, RopeTables, Tokens, FLASH_HEAD_DIM, FP8_SCALE_LEN};
