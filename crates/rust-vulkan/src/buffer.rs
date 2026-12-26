use crate::driver::{Allocation, DeviceCopy};
use crate::error::{Error, Result};
use crate::kernel::{Arg, KernelArg};
use crate::Device;
use std::marker::PhantomData;
use std::rc::Rc;

/// A typed storage buffer of `len > 0` elements in memory that both the host and the GPU
/// can reach (on an integrated GPU the same RAM, so copies are plain `memcpy`s).
pub struct Buffer<T: DeviceCopy> {
    pub(crate) alloc: Rc<Allocation>,
    len: usize,
    _t: PhantomData<T>,
}

impl<T: DeviceCopy> Buffer<T> {
    pub(crate) fn new(device: &Device, len: usize) -> Result<Self> {
        if len == 0 {
            return Err(Error::Config("buffers cannot be empty".into()));
        }
        let bytes = len.checked_mul(size_of::<T>()).filter(|&b| b as u64 <= device.info().max_buffer_bytes);
        let Some(bytes) = bytes else {
            return Err(Error::Config(format!("{len} elements exceed the device's largest storage buffer ({} bytes)", device.info().max_buffer_bytes)));
        };
        Ok(Self { alloc: Rc::new(Allocation::new(&device.ctx, bytes)?), len, _t: PhantomData })
    }

    /// Another handle to the same memory (crate-internal scratch space only: public
    /// buffers have one owner, so `&mut` methods are exclusive).
    pub(crate) fn share(&self) -> Self {
        Self { alloc: Rc::clone(&self.alloc), len: self.len, _t: PhantomData }
    }

    /// The number of elements.
    pub fn len(&self) -> usize {
        self.len
    }

    /// Always `false`: buffers are never empty.
    pub fn is_empty(&self) -> bool {
        false
    }

    /// This buffer as a kernel argument.
    pub fn arg(&self) -> KernelArg<'_> {
        KernelArg(Arg::Buffer { alloc: &self.alloc, scalar: T::SCALAR })
    }

    /// Copies the buffer into a new `Vec`.
    ///
    /// # Errors
    /// [`Error::Vulkan`] if the device was lost.
    pub fn download(&self) -> Result<Vec<T>> {
        let mut v = vec![T::default(); self.len];
        self.alloc.read(0, &mut v)?;
        Ok(v)
    }

    /// Copies the buffer into `dst`, which must have the same length.
    ///
    /// # Errors
    /// [`Error::Config`] on a length mismatch; [`Error::Vulkan`] if the device was lost.
    pub fn copy_to_host(&self, dst: &mut [T]) -> Result<()> {
        self.same_len(dst.len())?;
        self.alloc.read(0, dst)
    }

    /// Copies `src`, which must have the same length, into the buffer.
    ///
    /// # Errors
    /// [`Error::Config`] on a length mismatch; [`Error::Vulkan`] if the device was lost.
    pub fn copy_from_host(&mut self, src: &[T]) -> Result<()> {
        self.same_len(src.len())?;
        self.alloc.write(0, src)
    }

    /// Copies `src` into elements `at .. at + src.len()`.
    ///
    /// # Errors
    /// [`Error::Config`] if that range is outside the buffer; [`Error::Vulkan`] if the device was lost.
    pub(crate) fn copy_from_host_at(&mut self, at: usize, src: &[T]) -> Result<()> {
        if at.checked_add(src.len()).is_none_or(|end| end > self.len) {
            return Err(Error::Config(format!("buffer has {} elements, cannot write {} at {at}", self.len, src.len())));
        }
        self.alloc.write(at, src)
    }

    /// Sets every element to zero.
    ///
    /// # Errors
    /// [`Error::Vulkan`] if the device was lost.
    pub fn zero(&mut self) -> Result<()> {
        self.alloc.zero()
    }

    /// Whether the buffer belongs to `device`.
    pub fn is_on(&self, device: &Device) -> bool {
        self.alloc.same_context(&device.ctx)
    }

    fn same_len(&self, n: usize) -> Result<()> {
        if n == self.len { Ok(()) } else { Err(Error::Config(format!("buffer has {} elements, host slice {n}", self.len))) }
    }
}

impl<T: DeviceCopy> std::fmt::Debug for Buffer<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Buffer<{}>[{}]", std::any::type_name::<T>(), self.len)
    }
}
