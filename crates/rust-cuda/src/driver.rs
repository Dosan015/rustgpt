//! Safe wrappers around [`crate::sys`]: the only module that calls CUDA (SPEC §5d).
//!
//! Every function here is sound for any arguments. Host memory is only ever passed to CUDA
//! as a Rust slice with its exact byte length. Driver handles (contexts, modules,
//! functions, events) never leave their owning types, which keep what they depend on
//! alive through `Rc`. Kernel arguments are checked against the kernel's parameter list
//! (`cuFuncGetParamInfo`) before a launch, so the driver never reads past the argument
//! array.
//!
//! Asynchronous copies go only to and from [`PinnedHost`] memory, which Rust code never
//! reads or writes: it has no slice view, only offsets checked against its size. Before it
//! is freed, every context that copied to or from it is synchronised, so no copy is in
//! flight when the memory goes back to the system.
//!
//! Device memory is not Rust memory: a wrong kernel can corrupt a device buffer or fault
//! (the driver then reports an error), but it cannot break host memory safety, because no
//! host memory is mapped into the device.

use crate::error::{Error, Result};
use crate::kernel::KernelArg;
use crate::sys::{self, CuContext, CuDevice, CuDevicePtr, CuEvent, CuFunction, CuModule, CuResult, CuStream, Driver, NvrtcProgram, NvrtcResult};
use std::cell::RefCell;
use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::ptr;
use std::rc::Rc;

mod sealed {
    pub trait Sealed {}
}

/// Element types that can live in device memory: plain numbers whose every bit pattern is
/// a valid value and which have no padding, so bytes can be copied in both directions.
/// Implemented for the primitive integer and float types only (sealed).
pub trait DeviceCopy: sealed::Sealed + Copy + Default + 'static {}

macro_rules! device_copy {
    ($($t:ty),*) => {$(
        impl sealed::Sealed for $t {}
        impl DeviceCopy for $t {}
    )*};
}
device_copy!(u8, i8, u16, i16, u32, i32, u64, i64, f32, f64, Bf16);

/// A bfloat16 number: the upper 16 bits of an `f32` (8 exponent bits, 7 mantissa bits), as
/// the bf16 kernels store activations and weight copies.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
#[repr(transparent)]
pub struct Bf16(pub u16);

impl Bf16 {
    /// `x` rounded to the nearest bf16, ties to even (as the kernels' `cvt.rn.bf16.f32`);
    /// NaN stays NaN.
    pub fn from_f32(x: f32) -> Self {
        let bits = x.to_bits();
        if x.is_nan() {
            return Self(((bits >> 16) as u16) | 0x40);
        }
        let round = 0x7fff + ((bits >> 16) & 1);
        Self((bits.wrapping_add(round) >> 16) as u16)
    }

    /// The exact `f32` value.
    pub fn to_f32(self) -> f32 {
        f32::from_bits(u32::from(self.0) << 16)
    }
}

fn cstr_to_string(p: *const c_char) -> String {
    if p.is_null() {
        return "?".into();
    }
    // SAFETY: CUDA and NVRTC return NUL-terminated static strings; `p` is not null.
    unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned()
}

fn driver_error(d: &Driver, call: &'static str, code: CuResult) -> Error {
    let (mut name, mut text) = (ptr::null(), ptr::null());
    // SAFETY: both functions write one static string pointer (or leave it null for an
    // unknown code) into the given out-pointers.
    unsafe {
        (d.get_error_name)(code, &mut name);
        (d.get_error_string)(code, &mut text);
    }
    Error::Driver { call, code, message: format!("{}: {}", cstr_to_string(name), cstr_to_string(text)) }
}

fn check(d: &Driver, call: &'static str, code: CuResult) -> Result<()> {
    if code == sys::CUDA_SUCCESS { Ok(()) } else { Err(driver_error(d, call, code)) }
}

/// The CUDA driver version, e.g. 13020 for 13.2.
pub(crate) fn driver_version() -> Result<i32> {
    let d = sys::driver()?;
    let mut v = 0;
    // SAFETY: writes one int.
    check(d, "cuDriverGetVersion", unsafe { (d.driver_get_version)(&mut v) })?;
    Ok(v)
}

/// The number of CUDA devices.
pub(crate) fn device_count() -> Result<usize> {
    let d = sys::driver()?;
    let mut n = 0;
    // SAFETY: writes one int.
    check(d, "cuDeviceGetCount", unsafe { (d.device_get_count)(&mut n) })?;
    Ok(n.max(0) as usize)
}

/// A device's primary context, retained for the life of this value.
pub(crate) struct Context {
    d: &'static Driver,
    device: CuDevice,
    ctx: CuContext,
}

impl Context {
    /// Retains the primary context of device `ordinal`.
    pub(crate) fn new(ordinal: usize) -> Result<Rc<Self>> {
        let count = device_count()?;
        if count == 0 {
            return Err(Error::Unavailable("no CUDA device".into()));
        }
        if ordinal >= count {
            return Err(Error::Config(format!("device {ordinal} does not exist ({count} devices)")));
        }
        let d = sys::driver()?;
        let mut device = 0;
        // SAFETY: writes one device handle; the ordinal is in range.
        check(d, "cuDeviceGet", unsafe { (d.device_get)(&mut device, ordinal as c_int) })?;
        let mut ctx = ptr::null_mut();
        // SAFETY: writes one context handle for a valid device.
        check(d, "cuDevicePrimaryCtxRetain", unsafe { (d.primary_ctx_retain)(&mut ctx, device) })?;
        Ok(Rc::new(Self { d, device, ctx }))
    }

    /// Makes this context current on the calling thread.
    fn bind(&self) -> Result<()> {
        // SAFETY: `ctx` is a retained primary context, alive until `self` drops.
        check(self.d, "cuCtxSetCurrent", unsafe { (self.d.ctx_set_current)(self.ctx) })
    }

    /// The device name.
    pub(crate) fn name(&self) -> Result<String> {
        let mut buf = [0 as c_char; 256];
        // SAFETY: the driver writes at most `len` bytes, NUL-terminated, into `buf`.
        check(self.d, "cuDeviceGetName", unsafe { (self.d.device_get_name)(buf.as_mut_ptr(), buf.len() as c_int, self.device) })?;
        buf[buf.len() - 1] = 0;
        Ok(cstr_to_string(buf.as_ptr()))
    }

    /// A `CUdevice_attribute` (see [`sys::attr`]).
    pub(crate) fn attribute(&self, attribute: i32) -> Result<i32> {
        let mut v = 0;
        // SAFETY: writes one int; an unknown attribute is reported as an error.
        check(self.d, "cuDeviceGetAttribute", unsafe { (self.d.device_get_attribute)(&mut v, attribute, self.device) })?;
        Ok(v)
    }

    /// Total device memory in bytes.
    pub(crate) fn total_memory(&self) -> Result<usize> {
        let mut v = 0;
        // SAFETY: writes one size_t.
        check(self.d, "cuDeviceTotalMem_v2", unsafe { (self.d.device_total_mem)(&mut v, self.device) })?;
        Ok(v)
    }

    /// Free and total device memory in bytes.
    pub(crate) fn memory_info(&self) -> Result<(usize, usize)> {
        self.bind()?;
        let (mut free, mut total) = (0, 0);
        // SAFETY: writes two size_t values; the context is current.
        check(self.d, "cuMemGetInfo_v2", unsafe { (self.d.mem_get_info)(&mut free, &mut total) })?;
        Ok((free, total))
    }

    /// Makes the legacy default stream (where [`Function::launch`] runs) wait until `event`,
    /// of any context, has completed. An event that was never recorded is complete.
    pub(crate) fn default_stream_wait(&self, event: &Event) -> Result<()> {
        self.bind()?;
        // SAFETY: the null stream of the current context and a live event.
        check(self.d, "cuStreamWaitEvent", unsafe { (self.d.stream_wait_event)(ptr::null_mut(), event.event, 0) })
    }

    /// Waits for all work on the device.
    pub(crate) fn synchronize(&self) -> Result<()> {
        self.bind()?;
        // SAFETY: no arguments; the context is current.
        check(self.d, "cuCtxSynchronize", unsafe { (self.d.ctx_synchronize)() })
    }
}

impl Drop for Context {
    fn drop(&mut self) {
        // SAFETY: releases the retain taken in `new`, once.
        unsafe { (self.d.primary_ctx_release)(self.device) };
    }
}

/// A device allocation of `bytes` bytes, freed on drop.
pub(crate) struct Allocation {
    ctx: Rc<Context>,
    ptr: CuDevicePtr,
    bytes: usize,
}

impl Allocation {
    /// Allocates `bytes` (> 0) bytes of device memory, uninitialised.
    pub(crate) fn new(ctx: &Rc<Context>, bytes: usize) -> Result<Self> {
        if bytes == 0 {
            return Err(Error::Config("cannot allocate 0 bytes".into()));
        }
        ctx.bind()?;
        let mut ptr = 0;
        // SAFETY: writes one device pointer; the context is current.
        check(ctx.d, "cuMemAlloc_v2", unsafe { (ctx.d.mem_alloc)(&mut ptr, bytes) })?;
        Ok(Self { ctx: Rc::clone(ctx), ptr, bytes })
    }

    /// The device address.
    pub(crate) fn ptr(&self) -> CuDevicePtr {
        self.ptr
    }

    /// The context the memory belongs to.
    pub(crate) fn context(&self) -> &Rc<Context> {
        &self.ctx
    }

    fn range(&self, offset: usize, bytes: usize) -> Result<CuDevicePtr> {
        match offset.checked_add(bytes) {
            Some(end) if end <= self.bytes => Ok(self.ptr + offset as u64),
            _ => Err(Error::Config(format!("bytes {offset}..+{bytes} are outside an allocation of {}", self.bytes))),
        }
    }

    /// Copies `src` to device bytes starting at `offset`.
    pub(crate) fn write<T: DeviceCopy>(&self, offset: usize, src: &[T]) -> Result<()> {
        let bytes = size_of_val(src);
        let dst = self.range(offset, bytes)?;
        self.ctx.bind()?;
        // SAFETY: the driver reads exactly `bytes` bytes from `src`, a live slice of that
        // size; the destination range lies inside this allocation.
        check(self.ctx.d, "cuMemcpyHtoD_v2", unsafe { (self.ctx.d.memcpy_htod)(dst, src.as_ptr().cast(), bytes) })
    }

    /// Copies device bytes starting at `offset` into `dst`.
    pub(crate) fn read<T: DeviceCopy>(&self, offset: usize, dst: &mut [T]) -> Result<()> {
        let bytes = size_of_val(dst);
        let src = self.range(offset, bytes)?;
        self.ctx.bind()?;
        // SAFETY: the driver writes exactly `bytes` bytes into `dst`, a live, exclusively
        // borrowed slice of that size. `T: DeviceCopy` is a primitive number for which
        // every bit pattern is a valid value.
        check(self.ctx.d, "cuMemcpyDtoH_v2", unsafe { (self.ctx.d.memcpy_dtoh)(dst.as_mut_ptr().cast(), src, bytes) })
    }

    /// Copies `bytes` bytes from `src` (at `src_offset`) to `self` (at `offset`).
    pub(crate) fn copy_from(&self, offset: usize, src: &Allocation, src_offset: usize, bytes: usize) -> Result<()> {
        if !Rc::ptr_eq(&self.ctx, &src.ctx) {
            return Err(Error::Config("cannot copy between buffers of different devices".into()));
        }
        let dst = self.range(offset, bytes)?;
        let from = src.range(src_offset, bytes)?;
        self.ctx.bind()?;
        // SAFETY: both ranges lie inside live allocations of this context; no host memory
        // is touched.
        check(self.ctx.d, "cuMemcpyDtoD_v2", unsafe { (self.ctx.d.memcpy_dtod)(dst, from, bytes) })
    }

    /// Queues a copy of `bytes` device bytes at `offset` to `host` at `host_offset` on `stream`.
    pub(crate) fn read_async(&self, offset: usize, host: &PinnedHost, host_offset: usize, bytes: usize, stream: &Stream) -> Result<()> {
        let src = self.range(offset, bytes)?;
        let dst = host.range(host_offset, bytes)?;
        stream.same_context(&self.ctx)?;
        host.used_by(&self.ctx);
        self.ctx.bind()?;
        // SAFETY: the device range lies inside this allocation and the host range inside the
        // pinned allocation, which Rust never accesses and which is not freed before this
        // context has been synchronised (`PinnedHost::drop`). The stream belongs to this context.
        check(self.ctx.d, "cuMemcpyDtoHAsync_v2", unsafe { (self.ctx.d.memcpy_dtoh_async)(dst, src, bytes, stream.stream) })
    }

    /// Queues a copy of `bytes` bytes of `host` at `host_offset` to device bytes at `offset`
    /// on `stream`.
    pub(crate) fn write_async(&self, offset: usize, host: &PinnedHost, host_offset: usize, bytes: usize, stream: &Stream) -> Result<()> {
        let dst = self.range(offset, bytes)?;
        let src = host.range(host_offset, bytes)?;
        stream.same_context(&self.ctx)?;
        host.used_by(&self.ctx);
        self.ctx.bind()?;
        // SAFETY: as `read_async`; the driver only reads the host range.
        check(self.ctx.d, "cuMemcpyHtoDAsync_v2", unsafe { (self.ctx.d.memcpy_htod_async)(dst, src, bytes, stream.stream) })
    }

    /// Sets every byte to zero.
    pub(crate) fn zero(&self) -> Result<()> {
        self.ctx.bind()?;
        // SAFETY: the range is exactly this allocation.
        check(self.ctx.d, "cuMemsetD8_v2", unsafe { (self.ctx.d.memset_d8)(self.ptr, 0, self.bytes) })
    }
}

impl Drop for Allocation {
    fn drop(&mut self) {
        if self.ctx.bind().is_ok() {
            // SAFETY: `ptr` came from `cuMemAlloc_v2` in this context and is freed once.
            unsafe { (self.ctx.d.mem_free)(self.ptr) };
        }
    }
}

fn nvrtc_error(n: &sys::Nvrtc, call: &'static str, code: NvrtcResult) -> Error {
    // SAFETY: returns a static string for any code.
    let text = cstr_to_string(unsafe { (n.get_error_string)(code) });
    Error::Driver { call, code, message: text }
}

/// The NVRTC version as (major, minor).
pub(crate) fn nvrtc_version() -> Result<(i32, i32)> {
    let n = sys::nvrtc()?;
    let (mut major, mut minor) = (0, 0);
    // SAFETY: writes two ints.
    let r = unsafe { (n.version)(&mut major, &mut minor) };
    if r != sys::NVRTC_SUCCESS {
        return Err(nvrtc_error(n, "nvrtcVersion", r));
    }
    Ok((major, minor))
}

/// An NVRTC program, destroyed on drop.
struct Program {
    n: &'static sys::Nvrtc,
    prog: NvrtcProgram,
}

impl Program {
    fn check(&self, call: &'static str, r: NvrtcResult) -> Result<()> {
        if r == sys::NVRTC_SUCCESS { Ok(()) } else { Err(nvrtc_error(self.n, call, r)) }
    }

    fn log(&self) -> Result<String> {
        let mut size = 0;
        // SAFETY: writes one size_t for a live program.
        self.check("nvrtcGetProgramLogSize", unsafe { (self.n.get_program_log_size)(self.prog, &mut size) })?;
        let mut buf = vec![0u8; size.max(1)];
        // SAFETY: NVRTC writes exactly `size` bytes (the log and its NUL) into `buf`.
        self.check("nvrtcGetProgramLog", unsafe { (self.n.get_program_log)(self.prog, buf.as_mut_ptr().cast()) })?;
        let end = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
        Ok(String::from_utf8_lossy(&buf[..end]).into_owned())
    }
}

impl Drop for Program {
    fn drop(&mut self) {
        // SAFETY: destroys a live program once and nulls the handle.
        unsafe { (self.n.destroy_program)(&mut self.prog) };
    }
}

/// Compiles CUDA C `source` to a cubin with NVRTC.
fn compile(source: &str, name: &str, options: &[String]) -> Result<Vec<u8>> {
    let n = sys::nvrtc()?;
    let nul = |what: &str| Error::Config(format!("the kernel {what} contains a NUL byte"));
    let src = CString::new(source).map_err(|_| nul("source"))?;
    let cname = CString::new(name).map_err(|_| nul("name"))?;
    let opts = options.iter().map(|o| CString::new(o.as_str())).collect::<std::result::Result<Vec<_>, _>>().map_err(|_| nul("options"))?;
    let opt_ptrs: Vec<*const c_char> = opts.iter().map(|o| o.as_ptr()).collect();
    let mut prog = ptr::null_mut();
    // SAFETY: `src` and `cname` are NUL-terminated and outlive the call; no headers.
    let r = unsafe { (n.create_program)(&mut prog, src.as_ptr(), cname.as_ptr(), 0, ptr::null(), ptr::null()) };
    if r != sys::NVRTC_SUCCESS {
        return Err(nvrtc_error(n, "nvrtcCreateProgram", r));
    }
    let program = Program { n, prog };
    // SAFETY: `opt_ptrs` holds `opts.len()` pointers to NUL-terminated strings that
    // outlive the call.
    let r = unsafe { (n.compile_program)(program.prog, opt_ptrs.len() as c_int, opt_ptrs.as_ptr()) };
    if r == sys::NVRTC_ERROR_COMPILATION {
        return Err(Error::Compile { log: program.log()? });
    }
    program.check("nvrtcCompileProgram", r)?;
    let mut size = 0;
    // SAFETY: writes one size_t.
    program.check("nvrtcGetCUBINSize", unsafe { (n.get_cubin_size)(program.prog, &mut size) })?;
    if size == 0 {
        return Err(Error::Config("NVRTC produced no cubin: give a real architecture (sm_XY)".into()));
    }
    let mut cubin = vec![0u8; size];
    // SAFETY: NVRTC writes exactly `size` bytes into `cubin`.
    program.check("nvrtcGetCUBIN", unsafe { (n.get_cubin)(program.prog, cubin.as_mut_ptr().cast()) })?;
    Ok(cubin)
}

/// A loaded module, unloaded on drop.
pub(crate) struct Module {
    ctx: Rc<Context>,
    module: CuModule,
}

impl Module {
    /// Compiles `source` with NVRTC and loads the result. Compilation and loading are one
    /// step so that only NVRTC's own output ever reaches `cuModuleLoadData`.
    pub(crate) fn compile(ctx: &Rc<Context>, source: &str, name: &str, options: &[String]) -> Result<Rc<Self>> {
        let cubin = compile(source, name, options)?;
        ctx.bind()?;
        let mut module = ptr::null_mut();
        // SAFETY: `cubin` is a complete cubin image produced by NVRTC; the driver reads it
        // within its ELF size, which is `cubin.len()`.
        check(ctx.d, "cuModuleLoadData", unsafe { (ctx.d.module_load_data)(&mut module, cubin.as_ptr().cast()) })?;
        Ok(Rc::new(Self { ctx: Rc::clone(ctx), module }))
    }

    /// The context the module is loaded in.
    pub(crate) fn context(&self) -> &Rc<Context> {
        &self.ctx
    }
}

impl Drop for Module {
    fn drop(&mut self) {
        if self.ctx.bind().is_ok() {
            // SAFETY: unloads a module loaded in this context, once. Functions keep the
            // module alive, so none of them outlives it.
            unsafe { (self.ctx.d.module_unload)(self.module) };
        }
    }
}

/// A kernel of a module, with the byte size of each parameter.
pub(crate) struct Function {
    module: Rc<Module>,
    func: CuFunction,
    params: Vec<usize>,
}

impl Function {
    /// Looks up the `extern "C"` kernel `name`.
    pub(crate) fn new(module: &Rc<Module>, name: &str) -> Result<Self> {
        let ctx = &module.ctx;
        let cname = CString::new(name).map_err(|_| Error::Config("the kernel name contains a NUL byte".into()))?;
        ctx.bind()?;
        let mut func = ptr::null_mut();
        // SAFETY: writes one function handle; `cname` is NUL-terminated; the module is live.
        check(ctx.d, "cuModuleGetFunction", unsafe { (ctx.d.module_get_function)(&mut func, module.module, cname.as_ptr()) })?;
        let mut params = Vec::new();
        loop {
            let (mut offset, mut size) = (0, 0);
            // SAFETY: writes two size_t values; an index past the last parameter returns
            // CUDA_ERROR_INVALID_VALUE.
            let r = unsafe { (ctx.d.func_get_param_info)(func, params.len(), &mut offset, &mut size) };
            match r {
                sys::CUDA_SUCCESS => params.push(size),
                sys::CUDA_ERROR_INVALID_VALUE => break,
                code => return Err(driver_error(ctx.d, "cuFuncGetParamInfo", code)),
            }
        }
        Ok(Self { module: Rc::clone(module), func, params })
    }

    /// The byte size of each parameter.
    pub(crate) fn params(&self) -> &[usize] {
        &self.params
    }

    /// Allows up to `bytes` of dynamic shared memory per block.
    pub(crate) fn set_max_dynamic_shared(&self, bytes: u32) -> Result<()> {
        let ctx = &self.module.ctx;
        let value = c_int::try_from(bytes).map_err(|_| Error::Config(format!("{bytes} bytes of shared memory")))?;
        ctx.bind()?;
        // SAFETY: sets an integer attribute of a live function.
        check(ctx.d, "cuFuncSetAttribute", unsafe { (ctx.d.func_set_attribute)(self.func, sys::FUNC_MAX_DYNAMIC_SHARED_SIZE_BYTES, value) })
    }

    /// Launches the kernel on the default stream.
    pub(crate) fn launch(&self, grid: [u32; 3], block: [u32; 3], shared_bytes: u32, args: &[KernelArg]) -> Result<()> {
        self.launch_on(None, grid, block, shared_bytes, args)
    }

    /// Launches the kernel on `stream` (of the kernel's context), or on the default stream.
    pub(crate) fn launch_on(&self, stream: Option<&Stream>, grid: [u32; 3], block: [u32; 3], shared_bytes: u32, args: &[KernelArg]) -> Result<()> {
        if let Some(s) = stream {
            s.same_context(&self.module.ctx)?;
        }
        let stream = stream.map_or(ptr::null_mut(), |s| s.stream);
        if args.len() != self.params.len() {
            return Err(Error::Config(format!("the kernel takes {} arguments, got {}", self.params.len(), args.len())));
        }
        for (i, (arg, &size)) in args.iter().zip(&self.params).enumerate() {
            if arg.size() != size {
                return Err(Error::Config(format!("argument {i} is {} bytes, the kernel parameter is {size}", arg.size())));
            }
        }
        if grid.contains(&0) || block.contains(&0) {
            return Err(Error::Config(format!("empty launch: grid {grid:?}, block {block:?}")));
        }
        let mut values: Vec<u64> = args.iter().map(|a| a.to_bits()).collect();
        let mut pointers: Vec<*mut c_void> = values.iter_mut().map(|v| (v as *mut u64).cast()).collect();
        let params = if pointers.is_empty() { ptr::null_mut() } else { pointers.as_mut_ptr() };
        let ctx = &self.module.ctx;
        ctx.bind()?;
        // SAFETY: `pointers` has exactly one entry per kernel parameter (checked against
        // `cuFuncGetParamInfo` above), each pointing to a live, aligned 8-byte value whose
        // first `size` bytes hold the argument in native byte order. The stream is null (the
        // default one) or a live stream of this context, and `extra` is null.
        let r = unsafe {
            (ctx.d.launch_kernel)(self.func, grid[0], grid[1], grid[2], block[0], block[1], block[2], shared_bytes, stream, params, ptr::null_mut())
        };
        check(ctx.d, "cuLaunchKernel", r)
    }
}

/// A timing event, destroyed on drop.
pub(crate) struct Event {
    ctx: Rc<Context>,
    event: CuEvent,
}

impl Event {
    /// Creates an event with timing enabled.
    pub(crate) fn new(ctx: &Rc<Context>) -> Result<Self> {
        ctx.bind()?;
        let mut event = ptr::null_mut();
        // SAFETY: writes one event handle; flags 0 = default (timing enabled).
        check(ctx.d, "cuEventCreate", unsafe { (ctx.d.event_create)(&mut event, 0) })?;
        Ok(Self { ctx: Rc::clone(ctx), event })
    }

    /// Creates an event for ordering only (no timing).
    pub(crate) fn new_marker(ctx: &Rc<Context>) -> Result<Self> {
        ctx.bind()?;
        let mut event = ptr::null_mut();
        // SAFETY: writes one event handle.
        check(ctx.d, "cuEventCreate", unsafe { (ctx.d.event_create)(&mut event, sys::EVENT_DISABLE_TIMING) })?;
        Ok(Self { ctx: Rc::clone(ctx), event })
    }

    /// Records the event on the default stream.
    pub(crate) fn record(&self) -> Result<()> {
        self.record_on(None)
    }

    /// Records the event on `stream` (of the event's context), or on the default stream.
    pub(crate) fn record_on(&self, stream: Option<&Stream>) -> Result<()> {
        if let Some(s) = stream {
            s.same_context(&self.ctx)?;
        }
        let stream = stream.map_or(ptr::null_mut(), |s| s.stream);
        self.ctx.bind()?;
        // SAFETY: a live event and a null or live stream of its context.
        check(self.ctx.d, "cuEventRecord", unsafe { (self.ctx.d.event_record)(self.event, stream) })
    }

    /// Milliseconds from `start` to `self`, after waiting for `self`.
    pub(crate) fn elapsed_ms(&self, start: &Event) -> Result<f32> {
        if !Rc::ptr_eq(&self.ctx, &start.ctx) {
            return Err(Error::Config("events of different devices".into()));
        }
        self.ctx.bind()?;
        // SAFETY: a live event.
        check(self.ctx.d, "cuEventSynchronize", unsafe { (self.ctx.d.event_synchronize)(self.event) })?;
        let mut ms = 0.0;
        // SAFETY: writes one float; both events are live and of this context.
        check(self.ctx.d, "cuEventElapsedTime", unsafe { (self.ctx.d.event_elapsed_time)(&mut ms, start.event, self.event) })?;
        Ok(ms)
    }
}

impl Drop for Event {
    fn drop(&mut self) {
        if self.ctx.bind().is_ok() {
            // SAFETY: destroys a live event once.
            unsafe { (self.ctx.d.event_destroy)(self.event) };
        }
    }
}

/// A non-blocking stream: it runs alongside the default stream, ordered against it only
/// through events. Destroyed on drop (queued work still completes).
pub(crate) struct Stream {
    ctx: Rc<Context>,
    stream: CuStream,
}

impl Stream {
    /// Creates a stream in `ctx`.
    pub(crate) fn new(ctx: &Rc<Context>) -> Result<Self> {
        ctx.bind()?;
        let mut stream = ptr::null_mut();
        // SAFETY: writes one stream handle.
        check(ctx.d, "cuStreamCreate", unsafe { (ctx.d.stream_create)(&mut stream, sys::STREAM_NON_BLOCKING) })?;
        Ok(Self { ctx: Rc::clone(ctx), stream })
    }

    fn same_context(&self, ctx: &Rc<Context>) -> Result<()> {
        if self.ctx.ctx == ctx.ctx { Ok(()) } else { Err(Error::Config("a stream of another device".into())) }
    }

    /// Makes the stream wait until `event`, of any context, has completed. An event that was
    /// never recorded is complete.
    pub(crate) fn wait(&self, event: &Event) -> Result<()> {
        self.ctx.bind()?;
        // SAFETY: a live stream and a live event.
        check(self.ctx.d, "cuStreamWaitEvent", unsafe { (self.ctx.d.stream_wait_event)(self.stream, event.event, 0) })
    }
}

impl Drop for Stream {
    fn drop(&mut self) {
        if self.ctx.bind().is_ok() {
            // SAFETY: destroys a live stream once; the driver finishes its queued work first.
            unsafe { (self.ctx.d.stream_destroy)(self.stream) };
        }
    }
}

/// Page-locked host memory for asynchronous copies. Rust code never reads or writes it:
/// only the device copies into and out of it, at checked offsets.
pub(crate) struct PinnedHost {
    d: &'static Driver,
    ptr: *mut c_void,
    bytes: usize,
    /// Contexts that have queued copies with this memory; synchronised before it is freed.
    users: RefCell<Vec<Rc<Context>>>,
}

impl PinnedHost {
    /// Allocates `bytes` (> 0) bytes, pinned for every context.
    pub(crate) fn new(ctx: &Rc<Context>, bytes: usize) -> Result<Self> {
        if bytes == 0 {
            return Err(Error::Config("cannot allocate 0 bytes".into()));
        }
        ctx.bind()?;
        let mut ptr = ptr::null_mut();
        // SAFETY: writes one host pointer to `bytes` bytes of pinned memory.
        check(ctx.d, "cuMemHostAlloc", unsafe { (ctx.d.mem_host_alloc)(&mut ptr, bytes, sys::MEMHOSTALLOC_PORTABLE) })?;
        Ok(Self { d: ctx.d, ptr, bytes, users: RefCell::new(Vec::new()) })
    }

    fn range(&self, offset: usize, bytes: usize) -> Result<*mut c_void> {
        match offset.checked_add(bytes) {
            // `offset + bytes <= self.bytes`: the pointer stays inside the allocation; it is
            // only handed to the driver.
            Some(end) if end <= self.bytes => Ok(self.ptr.wrapping_byte_add(offset)),
            _ => Err(Error::Config(format!("bytes {offset}..+{bytes} are outside a pinned allocation of {}", self.bytes))),
        }
    }

    fn used_by(&self, ctx: &Rc<Context>) {
        let mut users = self.users.borrow_mut();
        if !users.iter().any(|c| Rc::ptr_eq(c, ctx)) {
            users.push(Rc::clone(ctx));
        }
    }
}

impl Drop for PinnedHost {
    fn drop(&mut self) {
        for ctx in self.users.borrow().iter() {
            // a failed synchronisation (a faulted context) cannot copy any more
            let _ = ctx.synchronize();
        }
        // SAFETY: frees memory from `cuMemHostAlloc` once; no copy with it is in flight.
        unsafe { (self.d.mem_free_host)(self.ptr) };
    }
}
