//! Read-only memory maps of weight files (SPEC §5h P2-5): the only `unsafe` code of
//! `rust-llm` (approved by the user on 2026-12-28).
//!
//! A [`Mapping`] maps a whole file `PROT_READ`, `MAP_PRIVATE`. Matrices then read their
//! weights straight from the page cache through [`store`], without a copy: the pages are
//! file-backed and clean, so under memory pressure the kernel drops them and reads them
//! again later instead of swapping them out.
//!
//! **The file must not change while it is mapped.** Writing to it changes the weights a
//! running model reads; truncating it makes a later read fault with `SIGBUS` (the process
//! ends). Every tensor is checked against its checksum when it is first mapped
//! ([`Rglm`](crate::rglm::Rglm)), exactly as when it is read.
//!
//! Soundness rules, checked here in safe code before any `unsafe` block:
//! * the mapping's address and length come only from a successful `mmap` of the whole file
//!   and are unmapped once, by `Drop`, when the last [`Arc`] is gone;
//! * a view is created only for a range inside the mapping, at an address aligned for its
//!   element type, and holds an `Arc` to the mapping;
//! * element types are plain numbers for which every bit pattern is valid (`u8`, `i8`,
//!   `u16`, `f32`), read only on little-endian targets (the files are little-endian).

use std::fs::File;
use std::marker::PhantomData;
use std::sync::Arc;

use rust_math::store::{Region, Store};

/// A read-only map of a whole file.
pub struct Mapping {
    /// Start address (page aligned).
    addr: usize,
    /// Length in bytes (> 0).
    len: usize,
}

#[cfg(any(target_os = "linux", target_os = "android"))]
mod sys {
    use std::ffi::c_void;

    pub const PROT_READ: i32 = 1;
    pub const MAP_PRIVATE: i32 = 2;
    pub const MADV_WILLNEED: i32 = 3;

    unsafe extern "C" {
        pub fn mmap(addr: *mut c_void, len: usize, prot: i32, flags: i32, fd: i32, offset: i64) -> *mut c_void;
        pub fn munmap(addr: *mut c_void, len: usize) -> i32;
        pub fn madvise(addr: *mut c_void, len: usize, advice: i32) -> i32;
    }
}

impl Mapping {
    /// Maps all of `file` (opened for reading) read-only.
    ///
    /// # Errors
    /// The `mmap` error; [`std::io::ErrorKind::InvalidInput`] for an empty file;
    /// [`std::io::ErrorKind::Unsupported`] on targets other than Linux/Android.
    pub fn new(file: &File) -> std::io::Result<Self> {
        let len = usize::try_from(file.metadata()?.len()).map_err(|_| std::io::Error::new(std::io::ErrorKind::InvalidInput, "file too large to map"))?;
        if len == 0 {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidInput, "cannot map an empty file"));
        }
        Self::map(file, len)
    }

    #[cfg(any(target_os = "linux", target_os = "android"))]
    fn map(file: &File, len: usize) -> std::io::Result<Self> {
        use std::os::fd::AsRawFd;
        // SAFETY: a fresh read-only private mapping chosen by the kernel (null hint) of a file
        // descriptor that is open for the whole call; no existing memory is touched. The
        // result is checked against MAP_FAILED before use.
        let p = unsafe { sys::mmap(std::ptr::null_mut(), len, sys::PROT_READ, sys::MAP_PRIVATE, file.as_raw_fd(), 0) };
        if p as isize == -1 || p.is_null() {
            return Err(std::io::Error::last_os_error());
        }
        Ok(Self { addr: p as usize, len })
    }

    #[cfg(not(any(target_os = "linux", target_os = "android")))]
    fn map(_: &File, _: usize) -> std::io::Result<Self> {
        Err(std::io::Error::new(std::io::ErrorKind::Unsupported, "memory maps need Linux or Android"))
    }

    /// Length in bytes.
    pub fn len(&self) -> usize {
        self.len
    }

    /// Always `false`: empty files are not mapped.
    pub fn is_empty(&self) -> bool {
        false
    }

    /// The mapped bytes.
    pub fn bytes(&self) -> &[u8] {
        // SAFETY: `addr..addr + len` is the live read-only mapping owned by `self` (unmapped
        // only in `Drop`); `u8` has no alignment or validity requirement.
        unsafe { std::slice::from_raw_parts(self.addr as *const u8, self.len) }
    }

    /// Asks the kernel to read `len` bytes at `offset` ahead (`MADV_WILLNEED`); a hint only,
    /// errors are ignored.
    pub fn will_need(&self, offset: usize, len: usize) {
        assert!(offset.checked_add(len).is_some_and(|end| end <= self.len), "range outside the mapping");
        #[cfg(any(target_os = "linux", target_os = "android"))]
        {
            let page = 4096;
            let start = offset / page * page;
            // SAFETY: madvise only gives advice about pages inside our own mapping (the range
            // was checked above; `start` is rounded down within it); it never changes them.
            unsafe { sys::madvise((self.addr + start) as *mut std::ffi::c_void, len + (offset - start), sys::MADV_WILLNEED) };
        }
    }
}

impl Drop for Mapping {
    fn drop(&mut self) {
        #[cfg(any(target_os = "linux", target_os = "android"))]
        // SAFETY: unmaps exactly the region `new` mapped, once; every view holds an `Arc` to
        // `self`, so no slice into it outlives this call.
        unsafe {
            sys::munmap(self.addr as *mut std::ffi::c_void, self.len);
        }
    }
}

// SAFETY: the mapping is read-only memory with no interior mutability; sharing or moving the
// address between threads is like sharing a `&[u8]`.
unsafe impl Send for Mapping {}
// SAFETY: as above.
unsafe impl Sync for Mapping {}

impl std::fmt::Debug for Mapping {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Mapping({} bytes)", self.len)
    }
}

/// Element types a mapped file can be read as.
pub trait Plain: Copy + Send + Sync + 'static + private::Sealed {}
impl Plain for u8 {}
impl Plain for i8 {}
impl Plain for u16 {}
impl Plain for f32 {}

mod private {
    pub trait Sealed {}
    impl Sealed for u8 {}
    impl Sealed for i8 {}
    impl Sealed for u16 {}
    impl Sealed for f32 {}
}

/// `count` elements of type `T` at byte `offset` of a [`Mapping`].
struct View<T: Plain> {
    map: Arc<Mapping>,
    offset: usize,
    count: usize,
    _t: PhantomData<T>,
}

impl<T: Plain> Region<T> for View<T> {
    fn slice(&self) -> &[T] {
        // SAFETY: `store` checked that `offset + count · size_of::<T>()` lies inside the
        // mapping and that the address is aligned for `T`; the mapping lives as long as
        // `self.map`; every bit pattern is a valid `T` (`Plain`), little-endian like the file.
        unsafe { std::slice::from_raw_parts((self.map.addr + self.offset) as *const T, self.count) }
    }
}

/// A [`Store`] over `count` elements of `T` at byte `offset` of `map`, or `None` if the range
/// leaves the mapping, the address is not aligned for `T`, or the target is big-endian.
pub fn store<T: Plain>(map: &Arc<Mapping>, offset: usize, count: usize) -> Option<Store<T>> {
    let size = std::mem::size_of::<T>();
    let end = count.checked_mul(size).and_then(|n| n.checked_add(offset))?;
    if cfg!(target_endian = "big") || end > map.len || !(map.addr + offset).is_multiple_of(std::mem::align_of::<T>()) {
        return None;
    }
    Some(Store::shared(Arc::new(View::<T> { map: Arc::clone(map), offset, count, _t: PhantomData })))
}
