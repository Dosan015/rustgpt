//! Kernels: CUDA C compiled with NVRTC, looked up by name and launched with typed
//! arguments.

use crate::device::Device;
use crate::driver;
use crate::error::Result;
use std::rc::Rc;

/// One kernel argument: a device pointer or a scalar. Its size must match the kernel's
/// parameter (checked at launch).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum KernelArg {
    /// A device address (`T*` in CUDA C), from [`crate::DeviceBuffer::arg`].
    Ptr(u64),
    /// `int`.
    I32(i32),
    /// `unsigned int`.
    U32(u32),
    /// `long long`.
    I64(i64),
    /// `unsigned long long` / `size_t`.
    U64(u64),
    /// `float`.
    F32(f32),
    /// `double`.
    F64(f64),
}

impl KernelArg {
    /// The size in bytes.
    pub fn size(&self) -> usize {
        match self {
            Self::I32(_) | Self::U32(_) | Self::F32(_) => 4,
            Self::Ptr(_) | Self::I64(_) | Self::U64(_) | Self::F64(_) => 8,
        }
    }

    /// The value in the first `size()` bytes of a `u64`, in native byte order.
    pub(crate) fn to_bits(self) -> u64 {
        let mut b = [0u8; 8];
        match self {
            Self::Ptr(v) | Self::U64(v) => b = v.to_ne_bytes(),
            Self::I64(v) => b = v.to_ne_bytes(),
            Self::F64(v) => b = v.to_ne_bytes(),
            Self::I32(v) => b[..4].copy_from_slice(&v.to_ne_bytes()),
            Self::U32(v) => b[..4].copy_from_slice(&v.to_ne_bytes()),
            Self::F32(v) => b[..4].copy_from_slice(&v.to_ne_bytes()),
        }
        u64::from_ne_bytes(b)
    }
}

impl From<i32> for KernelArg {
    fn from(v: i32) -> Self {
        Self::I32(v)
    }
}

impl From<u32> for KernelArg {
    fn from(v: u32) -> Self {
        Self::U32(v)
    }
}

impl From<i64> for KernelArg {
    fn from(v: i64) -> Self {
        Self::I64(v)
    }
}

impl From<u64> for KernelArg {
    fn from(v: u64) -> Self {
        Self::U64(v)
    }
}

impl From<f32> for KernelArg {
    fn from(v: f32) -> Self {
        Self::F32(v)
    }
}

impl From<f64> for KernelArg {
    fn from(v: f64) -> Self {
        Self::F64(v)
    }
}

/// Grid and block dimensions and dynamic shared memory of a launch.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LaunchConfig {
    /// Blocks in x, y, z.
    pub grid: [u32; 3],
    /// Threads per block in x, y, z.
    pub block: [u32; 3],
    /// Dynamic shared memory per block in bytes (`extern __shared__`).
    pub shared_bytes: u32,
}

impl LaunchConfig {
    /// One-dimensional: enough blocks of `block` threads to cover `n` elements.
    pub fn linear(n: usize, block: u32) -> Self {
        let block = block.max(1);
        let blocks = n.div_ceil(block as usize).clamp(1, u32::MAX as usize) as u32;
        Self { grid: [blocks, 1, 1], block: [block, 1, 1], shared_bytes: 0 }
    }
}

/// A compiled CUDA C module.
pub struct Module {
    inner: Rc<driver::Module>,
}

impl Module {
    pub(crate) fn compile(device: &Device, source: &str, name: &str, options: &[String]) -> Result<Self> {
        Ok(Self { inner: driver::Module::compile(device.context(), source, name, options)? })
    }

    /// The `extern "C" __global__` function `name`.
    ///
    /// # Errors
    /// `Error::Driver` (`CUDA_ERROR_NOT_FOUND`) if the module has no such kernel,
    /// `Error::Config` if `name` contains a NUL byte.
    pub fn kernel(&self, name: &str) -> Result<Kernel> {
        Ok(Kernel { func: driver::Function::new(&self.inner, name)?, name: name.to_string() })
    }

    /// Whether the module was loaded on `device`.
    pub fn is_on(&self, device: &Device) -> bool {
        Rc::ptr_eq(self.inner.context(), device.context())
    }
}

/// A kernel ready to launch. It keeps its module (and device) alive.
pub struct Kernel {
    func: driver::Function,
    name: String,
}

impl Kernel {
    /// The kernel's name.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// The byte size of each parameter, in order.
    pub fn param_sizes(&self) -> &[usize] {
        self.func.params()
    }

    /// Allows the kernel to use up to `bytes` of dynamic shared memory per block; needed
    /// above 48 KiB, up to [`crate::DeviceInfo::max_shared_per_block_optin`].
    ///
    /// # Errors
    /// `Error::Driver` if the device does not allow that much.
    pub fn set_max_dynamic_shared(&self, bytes: u32) -> Result<()> {
        self.func.set_max_dynamic_shared(bytes)
    }

    /// Launches the kernel on the device's default stream. Launches are asynchronous:
    /// errors inside the kernel show up at the next synchronising call.
    ///
    /// # Errors
    /// `Error::Config` if the number or sizes of `args` do not match the kernel's
    /// parameters or a dimension is 0; `Error::Driver` if the driver rejects the launch
    /// (e.g. too many threads per block or too much shared memory).
    pub fn launch(&self, config: LaunchConfig, args: &[KernelArg]) -> Result<()> {
        self.func.launch(config.grid, config.block, config.shared_bytes, args)
    }

    /// [`Kernel::launch`] on `stream` instead of the default stream.
    pub(crate) fn launch_on(&self, stream: &driver::Stream, config: LaunchConfig, args: &[KernelArg]) -> Result<()> {
        self.func.launch_on(Some(stream), config.grid, config.block, config.shared_bytes, args)
    }
}
