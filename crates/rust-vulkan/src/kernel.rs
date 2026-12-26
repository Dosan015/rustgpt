use crate::driver::{Allocation, Pipeline, Recorder};
use crate::error::{Error, Result};
use crate::spirv::Reflection;
use crate::Device;
use std::rc::Rc;
use std::time::Duration;

/// A shader's 32-bit element or push-constant type.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Scalar {
    /// `float`.
    F32,
    /// `uint`.
    U32,
    /// `int`.
    I32,
}

/// A compiled compute kernel: one GLSL `main`, its pipeline and its interface (found by
/// reading the SPIR-V).
pub struct Kernel {
    pub(crate) pipeline: Rc<Pipeline>,
    pub(crate) reflection: Reflection,
    pub(crate) name: String,
}

impl Kernel {
    /// The name given to [`Device::compile`].
    pub fn name(&self) -> &str {
        &self.name
    }

    /// `local_size_x/y/z`.
    pub fn workgroup_size(&self) -> [u32; 3] {
        self.reflection.workgroup
    }

    /// The element type of each storage buffer, in binding order.
    pub fn buffer_types(&self) -> &[Scalar] {
        &self.reflection.bindings
    }

    /// The push constants' types, in order.
    pub fn push_types(&self) -> &[Scalar] {
        &self.reflection.push
    }

    /// Bytes of `shared` memory the kernel declares (tightly packed).
    pub fn shared_bytes(&self) -> u64 {
        self.reflection.shared_bytes
    }

    /// Whether the kernel was compiled for `device`.
    pub fn is_on(&self, device: &Device) -> bool {
        self.pipeline.same_context(&device.ctx)
    }
}

impl std::fmt::Debug for Kernel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Kernel").field("name", &self.name).field("reflection", &self.reflection).finish()
    }
}

/// One argument of a dispatch: a buffer (from [`crate::Buffer::arg`]) or a push constant
/// (`u32`, `i32` or `f32`, via `From`). Buffers come first, in binding order, then the
/// push constants in their order.
#[derive(Clone, Copy)]
pub struct KernelArg<'a>(pub(crate) Arg<'a>);

#[derive(Clone, Copy)]
pub(crate) enum Arg<'a> {
    Buffer { alloc: &'a Rc<Allocation>, scalar: Scalar },
    U32(u32),
    I32(i32),
    F32(f32),
}

impl KernelArg<'_> {
    /// The argument's element or value type.
    pub fn scalar(&self) -> Scalar {
        match self.0 {
            Arg::Buffer { scalar, .. } => scalar,
            Arg::U32(_) => Scalar::U32,
            Arg::I32(_) => Scalar::I32,
            Arg::F32(_) => Scalar::F32,
        }
    }

    /// Whether the argument is a buffer.
    pub fn is_buffer(&self) -> bool {
        matches!(self.0, Arg::Buffer { .. })
    }
}

impl From<u32> for KernelArg<'_> {
    fn from(v: u32) -> Self {
        Self(Arg::U32(v))
    }
}

impl From<i32> for KernelArg<'_> {
    fn from(v: i32) -> Self {
        Self(Arg::I32(v))
    }
}

impl From<f32> for KernelArg<'_> {
    fn from(v: f32) -> Self {
        Self(Arg::F32(v))
    }
}

/// A batch of dispatches that runs on [`Commands::submit`]. Every dispatch sees the writes
/// of the ones before it. Buffers are read and written when the batch runs, not when it is
/// recorded, and stay alive until then even if dropped.
pub struct Commands {
    pub(crate) device: Device,
    pub(crate) recorder: Recorder,
}

impl Commands {
    /// Records `kernel` over `groups` workgroups (each count ≥ 1 and within
    /// [`crate::DeviceInfo::max_workgroup_count`]).
    ///
    /// # Errors
    /// [`Error::Config`] if the kernel or a buffer belongs to another device, the number or
    /// kind of arguments does not match the kernel, a type differs from the kernel's, or a
    /// workgroup count is out of range.
    pub fn dispatch(&mut self, kernel: &Kernel, groups: [u32; 3], args: &[KernelArg<'_>]) -> Result<()> {
        let name = &kernel.name;
        if !kernel.is_on(&self.device) {
            return Err(Error::Config(format!("{name}: the kernel belongs to another device")));
        }
        let max = self.device.info().max_workgroup_count;
        if groups.iter().zip(&max).any(|(&g, &m)| g == 0 || g > m) {
            return Err(Error::Config(format!("{name}: workgroup counts {groups:?} must be in 1..={max:?}")));
        }
        let r = &kernel.reflection;
        let (nb, np) = (r.bindings.len(), r.push.len());
        if args.len() != nb + np {
            return Err(Error::Config(format!("{name}: expected {nb} buffers and {np} push constants, got {} arguments", args.len())));
        }
        let mut buffers = Vec::with_capacity(nb);
        for (i, (arg, want)) in args[..nb].iter().zip(&r.bindings).enumerate() {
            let Arg::Buffer { alloc, scalar } = arg.0 else {
                return Err(Error::Config(format!("{name}: argument {i} must be a buffer (binding {i})")));
            };
            if scalar != *want {
                return Err(Error::Config(format!("{name}: binding {i} holds {want:?}, the buffer {scalar:?}")));
            }
            if !alloc.same_context(&self.device.ctx) {
                return Err(Error::Config(format!("{name}: the buffer for binding {i} belongs to another device")));
            }
            buffers.push(alloc);
        }
        let mut push = Vec::with_capacity(4 * np);
        for (j, (arg, want)) in args[nb..].iter().zip(&r.push).enumerate() {
            let bytes = match arg.0 {
                Arg::Buffer { .. } => return Err(Error::Config(format!("{name}: argument {} must be a push constant", nb + j))),
                Arg::U32(v) => v.to_ne_bytes(),
                Arg::I32(v) => v.to_ne_bytes(),
                Arg::F32(v) => v.to_ne_bytes(),
            };
            if arg.scalar() != *want {
                return Err(Error::Config(format!("{name}: push constant {j} is {want:?}, got {:?}", arg.scalar())));
            }
            push.extend_from_slice(&bytes);
        }
        self.recorder.dispatch(&kernel.pipeline, &buffers, &r.access, &push, groups, name)
    }

    /// The number of dispatches recorded.
    pub fn len(&self) -> usize {
        self.recorder.dispatches()
    }

    /// The number of barriers recorded between dispatches: a dispatch gets one only when it reads
    /// a buffer written since the last barrier, or writes one read or written since then (by the
    /// kernels' `readonly`/`writeonly` qualifiers), or in a profiled batch
    /// ([`Device::set_profiling`](crate::Device::set_profiling)).
    pub fn barriers(&self) -> usize {
        self.recorder.barriers()
    }

    /// Whether nothing has been recorded.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Starts running what is recorded so far without waiting; recording goes on, and
    /// [`Commands::submit`] waits for everything. The host can so record the rest while the
    /// GPU works. Until that submit, reading or writing any buffer of the device is an
    /// [`Error::Config`]. Does nothing in a profiled batch.
    ///
    /// # Errors
    /// [`Error::Vulkan`] if submitting fails.
    pub fn flush(&mut self) -> Result<()> {
        self.recorder.flush()
    }

    /// Runs the batch and waits for it. Returns the GPU time from the batch's start to its
    /// end (timestamp queries), or the wall time of the submission if the device has no
    /// timestamps.
    ///
    /// # Errors
    /// [`Error::Vulkan`] if submitting or waiting fails (e.g. `VK_ERROR_DEVICE_LOST`; the
    /// device is unusable afterwards).
    pub fn submit(self) -> Result<Duration> {
        self.recorder.submit()
    }
}
