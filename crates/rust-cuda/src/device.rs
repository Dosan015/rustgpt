//! A GPU, its properties, and timing events.

use crate::buffer::DeviceBuffer;
use crate::driver::{self, Context, DeviceCopy};
use crate::error::{Error, Result};
use crate::kernel::Module;
use crate::sys::attr;
use std::rc::Rc;

/// Properties of a device.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeviceInfo {
    /// The ordinal passed to [`Device::new`].
    pub ordinal: usize,
    /// The product name, e.g. "NVIDIA A10G".
    pub name: String,
    /// Compute capability (major, minor), e.g. (8, 6).
    pub compute_capability: (u32, u32),
    /// Total memory in bytes.
    pub total_memory: usize,
    /// Streaming multiprocessors.
    pub multiprocessors: u32,
    /// Maximum threads per block.
    pub max_threads_per_block: u32,
    /// Shared memory per block without opt-in, in bytes.
    pub max_shared_per_block: u32,
    /// Shared memory per block with [`crate::Kernel::set_max_dynamic_shared`], in bytes.
    pub max_shared_per_block_optin: u32,
    /// Threads per warp.
    pub warp_size: u32,
    /// Peak memory clock in kHz (0 if the driver does not report it).
    pub memory_clock_khz: u32,
    /// Memory bus width in bits (0 if the driver does not report it).
    pub memory_bus_bits: u32,
}

impl DeviceInfo {
    /// Theoretical memory bandwidth in GB/s (double data rate), 0 if unknown.
    pub fn peak_bandwidth_gbs(&self) -> f64 {
        2.0 * self.memory_clock_khz as f64 * 1e3 * (self.memory_bus_bits as f64 / 8.0) / 1e9
    }

    /// The NVRTC architecture option for this device, e.g. `--gpu-architecture=sm_86`.
    pub fn arch_option(&self) -> String {
        format!("--gpu-architecture={}", self.sm())
    }

    /// The architecture name, e.g. "sm_75" for a Tesla T4.
    pub fn sm(&self) -> String {
        format!("sm_{}{}", self.compute_capability.0, self.compute_capability.1)
    }

    /// `Ok` if the device has at least compute capability `min`.
    ///
    /// # Errors
    /// `Error::Config` "`feature` requires sm_XY+ (this GPU: sm_AB)" on an older device.
    pub fn require(&self, feature: &str, min: (u32, u32)) -> Result<()> {
        if self.compute_capability >= min {
            Ok(())
        } else {
            Err(Error::Config(format!("{feature} requires sm_{}{}+ (this GPU: {})", min.0, min.1, self.sm())))
        }
    }
}

/// A CUDA device (its primary context). Buffers, modules and events keep it alive, so they
/// may outlive this value. Clones share the context. Not `Send`: use one `Device` per thread.
#[derive(Clone)]
pub struct Device {
    ctx: Rc<Context>,
    info: DeviceInfo,
}

impl Device {
    /// The number of CUDA devices.
    ///
    /// # Errors
    /// `Error::Unavailable` if the driver is missing or there is no GPU.
    pub fn count() -> Result<usize> {
        driver::device_count()
    }

    /// The CUDA driver version, e.g. 13020 for CUDA 13.2.
    ///
    /// # Errors
    /// `Error::Unavailable` if the driver is missing.
    pub fn driver_version() -> Result<i32> {
        driver::driver_version()
    }

    /// The NVRTC version (major, minor).
    ///
    /// # Errors
    /// `Error::Unavailable` if NVRTC cannot be loaded (set `RUST_CUDA_NVRTC` to its path,
    /// or `CUDA_HOME`).
    pub fn nvrtc_version() -> Result<(i32, i32)> {
        driver::nvrtc_version()
    }

    /// Opens device `ordinal`.
    ///
    /// # Errors
    /// `Error::Unavailable` if CUDA cannot be used here; `Error::Config` if there is no
    /// device `ordinal`; `Error::Driver` if a driver call fails.
    pub fn new(ordinal: usize) -> Result<Self> {
        let ctx = Context::new(ordinal)?;
        let a = |id| ctx.attribute(id).map(|v| v.max(0) as u32);
        let info = DeviceInfo {
            ordinal,
            name: ctx.name()?,
            compute_capability: (a(attr::COMPUTE_CAPABILITY_MAJOR)?, a(attr::COMPUTE_CAPABILITY_MINOR)?),
            total_memory: ctx.total_memory()?,
            multiprocessors: a(attr::MULTIPROCESSOR_COUNT)?,
            max_threads_per_block: a(attr::MAX_THREADS_PER_BLOCK)?,
            max_shared_per_block: a(attr::MAX_SHARED_MEMORY_PER_BLOCK)?,
            max_shared_per_block_optin: a(attr::MAX_SHARED_MEMORY_PER_BLOCK_OPTIN)?,
            warp_size: a(attr::WARP_SIZE)?,
            memory_clock_khz: a(attr::MEMORY_CLOCK_RATE).unwrap_or(0),
            memory_bus_bits: a(attr::GLOBAL_MEMORY_BUS_WIDTH).unwrap_or(0),
        };
        Ok(Self { ctx, info })
    }

    pub(crate) fn context(&self) -> &Rc<Context> {
        &self.ctx
    }

    /// The device's properties.
    pub fn info(&self) -> &DeviceInfo {
        &self.info
    }

    /// Free and total memory in bytes.
    ///
    /// # Errors
    /// `Error::Driver` if the driver call fails.
    pub fn memory_info(&self) -> Result<(usize, usize)> {
        self.ctx.memory_info()
    }

    /// Waits until all launched work has finished. Errors from earlier asynchronous
    /// launches are reported here.
    ///
    /// # Errors
    /// `Error::Driver` if the device reports an error.
    pub fn synchronize(&self) -> Result<()> {
        self.ctx.synchronize()
    }

    /// A zero-filled buffer of `len` elements.
    ///
    /// # Errors
    /// `Error::Config` if `len` is 0 or the size overflows; `Error::Driver` if the device
    /// is out of memory.
    pub fn alloc<T: DeviceCopy>(&self, len: usize) -> Result<DeviceBuffer<T>> {
        DeviceBuffer::zeroed(&self.ctx, len)
    }

    /// A buffer holding a copy of `data`.
    ///
    /// # Errors
    /// `Error::Config` if `data` is empty; `Error::Driver` if the device is out of memory.
    pub fn upload<T: DeviceCopy>(&self, data: &[T]) -> Result<DeviceBuffer<T>> {
        DeviceBuffer::from_slice(&self.ctx, data)
    }

    /// Compiles CUDA C `source` (with `extern "C" __global__` kernels) for this device.
    /// `name` labels the source in compiler messages; `options` are extra NVRTC options
    /// (the architecture is added).
    ///
    /// # Errors
    /// `Error::Compile` with the compiler log if the source does not compile;
    /// `Error::Unavailable` if NVRTC cannot be loaded; `Error::Config` if a string contains
    /// a NUL byte; `Error::Driver` if loading fails.
    pub fn compile(&self, source: &str, name: &str, options: &[&str]) -> Result<Module> {
        let mut opts = vec![self.info.arch_option()];
        opts.extend(options.iter().map(|o| o.to_string()));
        Module::compile(self, source, name, &opts)
    }

    /// A timing event.
    ///
    /// # Errors
    /// `Error::Driver` if the driver call fails.
    pub fn event(&self) -> Result<Event> {
        Ok(Event { inner: driver::Event::new(&self.ctx)? })
    }
}

/// A point in the device's work queue, for timing.
pub struct Event {
    inner: driver::Event,
}

impl Event {
    /// Marks the current end of the queue.
    ///
    /// # Errors
    /// `Error::Driver` if the driver call fails.
    pub fn record(&self) -> Result<()> {
        self.inner.record()
    }

    /// Milliseconds from `start` to this event (waits for this event first). Both must
    /// have been recorded.
    ///
    /// # Errors
    /// `Error::Config` if the events belong to different devices; `Error::Driver` if one
    /// was not recorded.
    pub fn elapsed_ms(&self, start: &Event) -> Result<f32> {
        self.inner.elapsed_ms(&start.inner)
    }
}

impl std::fmt::Debug for Device {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Device").field("info", &self.info).finish()
    }
}

/// Fails with `Error::Config` unless `a == b`; used for length checks.
pub(crate) fn same_len(what: &str, expected: usize, found: usize) -> Result<()> {
    if expected == found { Ok(()) } else { Err(Error::Config(format!("{what}: expected {expected} elements, found {found}"))) }
}
