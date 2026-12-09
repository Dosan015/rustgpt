//! Typed device memory.

use crate::device::same_len;
use crate::driver::{Allocation, Context, DeviceCopy};
use crate::error::{Error, Result};
use crate::kernel::KernelArg;
use std::marker::PhantomData;
use std::rc::Rc;

/// `len` elements of `T` in device memory (never empty), freed on drop.
pub struct DeviceBuffer<T: DeviceCopy> {
    mem: Allocation,
    len: usize,
    _t: PhantomData<T>,
}

impl<T: DeviceCopy> DeviceBuffer<T> {
    fn uninit(ctx: &Rc<Context>, len: usize) -> Result<Self> {
        if len == 0 {
            return Err(Error::Config("a device buffer cannot be empty".into()));
        }
        let bytes = len.checked_mul(size_of::<T>()).ok_or_else(|| Error::Config(format!("{len} elements overflow usize")))?;
        Ok(Self { mem: Allocation::new(ctx, bytes)?, len, _t: PhantomData })
    }

    pub(crate) fn zeroed(ctx: &Rc<Context>, len: usize) -> Result<Self> {
        let b = Self::uninit(ctx, len)?;
        b.mem.zero()?;
        Ok(b)
    }

    pub(crate) fn from_slice(ctx: &Rc<Context>, data: &[T]) -> Result<Self> {
        let b = Self::uninit(ctx, data.len())?;
        b.mem.write(0, data)?;
        Ok(b)
    }

    pub(crate) fn mem(&self) -> &Allocation {
        &self.mem
    }

    /// The number of elements.
    pub fn len(&self) -> usize {
        self.len
    }

    /// Always `false`: buffers are never empty.
    pub fn is_empty(&self) -> bool {
        false
    }

    /// The buffer as a kernel argument (`T*`).
    pub fn arg(&self) -> KernelArg {
        KernelArg::Ptr(self.mem.ptr())
    }

    /// A copy of the contents. Waits for earlier work on the device.
    ///
    /// # Errors
    /// `Error::Driver` if the copy fails, including errors of earlier kernels.
    pub fn download(&self) -> Result<Vec<T>> {
        let mut v = vec![T::default(); self.len];
        self.mem.read(0, &mut v)?;
        Ok(v)
    }

    /// Copies the contents into `dst`, which must have the same length.
    ///
    /// # Errors
    /// `Error::Config` on a length mismatch; `Error::Driver` if the copy fails.
    pub fn copy_to_host(&self, dst: &mut [T]) -> Result<()> {
        same_len("copy_to_host", self.len, dst.len())?;
        self.mem.read(0, dst)
    }

    /// Overwrites the contents with `src`, which must have the same length.
    ///
    /// # Errors
    /// `Error::Config` on a length mismatch; `Error::Driver` if the copy fails.
    pub fn copy_from_host(&mut self, src: &[T]) -> Result<()> {
        same_len("copy_from_host", self.len, src.len())?;
        self.mem.write(0, src)
    }

    /// Overwrites the first `src.len()` elements with `src` (at most `len()`).
    pub(crate) fn copy_prefix_from_host(&mut self, src: &[T]) -> Result<()> {
        if src.len() > self.len {
            return Err(Error::Config(format!("copy_prefix_from_host: {} elements into a buffer of {}", src.len(), self.len)));
        }
        self.mem.write(0, src)
    }

    /// Overwrites the contents with those of `src` (same device, same length).
    ///
    /// # Errors
    /// `Error::Config` on a length mismatch or if `src` is on another device;
    /// `Error::Driver` if the copy fails.
    pub fn copy_from(&mut self, src: &DeviceBuffer<T>) -> Result<()> {
        same_len("copy_from", self.len, src.len)?;
        self.mem.copy_from(0, &src.mem, 0, self.len * size_of::<T>())
    }

    /// Sets every element to zero.
    ///
    /// # Errors
    /// `Error::Driver` if the driver call fails.
    pub fn zero(&mut self) -> Result<()> {
        self.mem.zero()
    }

    /// Whether the buffer lives on `device`.
    pub fn is_on(&self, device: &crate::Device) -> bool {
        Rc::ptr_eq(self.mem.context(), device.context())
    }
}

impl<T: DeviceCopy> std::fmt::Debug for DeviceBuffer<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "DeviceBuffer<{}>[{}]", std::any::type_name::<T>(), self.len)
    }
}
