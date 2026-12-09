//! Raw entry points of the CUDA driver (`libcuda.so.1`) and NVRTC (`libnvrtc.so`), loaded at
//! run time with `dlopen`, so the crate builds and its tests run (and skip) on machines
//! without CUDA. The signatures follow `cuda.h` and `nvrtc.h` of CUDA 12.4+ (the first with
//! `cuFuncGetParamInfo`).
//!
//! Only [`crate::driver`] calls these pointers. This module and `driver` are the only places
//! with `unsafe` code in the crate (SPEC §5d).

use crate::error::{Error, Result};
use std::ffi::{c_char, c_int, c_uint, c_void};
use std::sync::OnceLock;

pub(crate) type CuResult = c_int;
pub(crate) type CuDevice = c_int;
pub(crate) type CuDevicePtr = u64;
pub(crate) type CuContext = *mut c_void;
pub(crate) type CuModule = *mut c_void;
pub(crate) type CuFunction = *mut c_void;
pub(crate) type CuStream = *mut c_void;
pub(crate) type CuEvent = *mut c_void;
pub(crate) type NvrtcResult = c_int;
pub(crate) type NvrtcProgram = *mut c_void;

pub(crate) const CUDA_SUCCESS: CuResult = 0;
pub(crate) const CUDA_ERROR_INVALID_VALUE: CuResult = 1;
pub(crate) const CUDA_ERROR_NO_DEVICE: CuResult = 100;
pub(crate) const NVRTC_SUCCESS: NvrtcResult = 0;
pub(crate) const NVRTC_ERROR_COMPILATION: NvrtcResult = 6;

/// `CUdevice_attribute` values.
pub(crate) mod attr {
    pub(crate) const MAX_THREADS_PER_BLOCK: i32 = 1;
    pub(crate) const MAX_SHARED_MEMORY_PER_BLOCK: i32 = 8;
    pub(crate) const WARP_SIZE: i32 = 10;
    pub(crate) const MULTIPROCESSOR_COUNT: i32 = 16;
    pub(crate) const MEMORY_CLOCK_RATE: i32 = 36;
    pub(crate) const GLOBAL_MEMORY_BUS_WIDTH: i32 = 37;
    pub(crate) const COMPUTE_CAPABILITY_MAJOR: i32 = 75;
    pub(crate) const COMPUTE_CAPABILITY_MINOR: i32 = 76;
    pub(crate) const MAX_SHARED_MEMORY_PER_BLOCK_OPTIN: i32 = 97;
}

/// `CU_STREAM_NON_BLOCKING`: no implicit synchronisation with the legacy default stream.
pub(crate) const STREAM_NON_BLOCKING: c_uint = 1;
/// `CU_EVENT_DISABLE_TIMING`: an event for ordering only.
pub(crate) const EVENT_DISABLE_TIMING: c_uint = 2;
/// `CU_MEMHOSTALLOC_PORTABLE`: pinned for every context.
pub(crate) const MEMHOSTALLOC_PORTABLE: c_uint = 1;

/// `CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES`.
pub(crate) const FUNC_MAX_DYNAMIC_SHARED_SIZE_BYTES: c_int = 8;

/// The CUDA driver functions this crate uses.
pub(crate) struct Driver {
    pub(crate) init: unsafe extern "C" fn(c_uint) -> CuResult,
    pub(crate) driver_get_version: unsafe extern "C" fn(*mut c_int) -> CuResult,
    pub(crate) get_error_name: unsafe extern "C" fn(CuResult, *mut *const c_char) -> CuResult,
    pub(crate) get_error_string: unsafe extern "C" fn(CuResult, *mut *const c_char) -> CuResult,
    pub(crate) device_get_count: unsafe extern "C" fn(*mut c_int) -> CuResult,
    pub(crate) device_get: unsafe extern "C" fn(*mut CuDevice, c_int) -> CuResult,
    pub(crate) device_get_name: unsafe extern "C" fn(*mut c_char, c_int, CuDevice) -> CuResult,
    pub(crate) device_get_attribute: unsafe extern "C" fn(*mut c_int, c_int, CuDevice) -> CuResult,
    pub(crate) device_total_mem: unsafe extern "C" fn(*mut usize, CuDevice) -> CuResult,
    pub(crate) primary_ctx_retain: unsafe extern "C" fn(*mut CuContext, CuDevice) -> CuResult,
    pub(crate) primary_ctx_release: unsafe extern "C" fn(CuDevice) -> CuResult,
    pub(crate) ctx_set_current: unsafe extern "C" fn(CuContext) -> CuResult,
    pub(crate) ctx_synchronize: unsafe extern "C" fn() -> CuResult,
    pub(crate) mem_get_info: unsafe extern "C" fn(*mut usize, *mut usize) -> CuResult,
    pub(crate) mem_alloc: unsafe extern "C" fn(*mut CuDevicePtr, usize) -> CuResult,
    pub(crate) mem_free: unsafe extern "C" fn(CuDevicePtr) -> CuResult,
    pub(crate) memcpy_htod: unsafe extern "C" fn(CuDevicePtr, *const c_void, usize) -> CuResult,
    pub(crate) memcpy_dtoh: unsafe extern "C" fn(*mut c_void, CuDevicePtr, usize) -> CuResult,
    pub(crate) memcpy_dtod: unsafe extern "C" fn(CuDevicePtr, CuDevicePtr, usize) -> CuResult,
    pub(crate) memset_d8: unsafe extern "C" fn(CuDevicePtr, u8, usize) -> CuResult,
    pub(crate) module_load_data: unsafe extern "C" fn(*mut CuModule, *const c_void) -> CuResult,
    pub(crate) module_unload: unsafe extern "C" fn(CuModule) -> CuResult,
    pub(crate) module_get_function: unsafe extern "C" fn(*mut CuFunction, CuModule, *const c_char) -> CuResult,
    pub(crate) func_get_param_info: unsafe extern "C" fn(CuFunction, usize, *mut usize, *mut usize) -> CuResult,
    pub(crate) func_set_attribute: unsafe extern "C" fn(CuFunction, c_int, c_int) -> CuResult,
    #[allow(clippy::type_complexity)]
    pub(crate) launch_kernel: unsafe extern "C" fn(
        CuFunction,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        CuStream,
        *mut *mut c_void,
        *mut *mut c_void,
    ) -> CuResult,
    pub(crate) event_create: unsafe extern "C" fn(*mut CuEvent, c_uint) -> CuResult,
    pub(crate) event_destroy: unsafe extern "C" fn(CuEvent) -> CuResult,
    pub(crate) event_record: unsafe extern "C" fn(CuEvent, CuStream) -> CuResult,
    pub(crate) event_synchronize: unsafe extern "C" fn(CuEvent) -> CuResult,
    pub(crate) event_elapsed_time: unsafe extern "C" fn(*mut f32, CuEvent, CuEvent) -> CuResult,
    pub(crate) stream_create: unsafe extern "C" fn(*mut CuStream, c_uint) -> CuResult,
    pub(crate) stream_destroy: unsafe extern "C" fn(CuStream) -> CuResult,
    pub(crate) stream_wait_event: unsafe extern "C" fn(CuStream, CuEvent, c_uint) -> CuResult,
    pub(crate) mem_host_alloc: unsafe extern "C" fn(*mut *mut c_void, usize, c_uint) -> CuResult,
    pub(crate) mem_free_host: unsafe extern "C" fn(*mut c_void) -> CuResult,
    pub(crate) memcpy_htod_async: unsafe extern "C" fn(CuDevicePtr, *const c_void, usize, CuStream) -> CuResult,
    pub(crate) memcpy_dtoh_async: unsafe extern "C" fn(*mut c_void, CuDevicePtr, usize, CuStream) -> CuResult,
}

/// The NVRTC functions this crate uses.
pub(crate) struct Nvrtc {
    pub(crate) version: unsafe extern "C" fn(*mut c_int, *mut c_int) -> NvrtcResult,
    pub(crate) get_error_string: unsafe extern "C" fn(NvrtcResult) -> *const c_char,
    pub(crate) create_program: unsafe extern "C" fn(
        *mut NvrtcProgram,
        *const c_char,
        *const c_char,
        c_int,
        *const *const c_char,
        *const *const c_char,
    ) -> NvrtcResult,
    pub(crate) destroy_program: unsafe extern "C" fn(*mut NvrtcProgram) -> NvrtcResult,
    pub(crate) compile_program: unsafe extern "C" fn(NvrtcProgram, c_int, *const *const c_char) -> NvrtcResult,
    pub(crate) get_cubin_size: unsafe extern "C" fn(NvrtcProgram, *mut usize) -> NvrtcResult,
    pub(crate) get_cubin: unsafe extern "C" fn(NvrtcProgram, *mut c_char) -> NvrtcResult,
    pub(crate) get_program_log_size: unsafe extern "C" fn(NvrtcProgram, *mut usize) -> NvrtcResult,
    pub(crate) get_program_log: unsafe extern "C" fn(NvrtcProgram, *mut c_char) -> NvrtcResult,
}

/// The driver, loaded and initialised (`cuInit`) on first use.
pub(crate) fn driver() -> Result<&'static Driver> {
    static DRIVER: OnceLock<Result<Driver>> = OnceLock::new();
    DRIVER.get_or_init(load_driver).as_ref().map_err(Clone::clone)
}

/// NVRTC, loaded on first use.
pub(crate) fn nvrtc() -> Result<&'static Nvrtc> {
    static NVRTC: OnceLock<Result<Nvrtc>> = OnceLock::new();
    NVRTC.get_or_init(load_nvrtc).as_ref().map_err(Clone::clone)
}

/// Reinterprets a symbol address as the function pointer type `F`.
///
/// # Safety
/// `F` must be an `unsafe extern "C" fn` type matching the C signature of the function at `p`.
unsafe fn as_fn<F: Copy>(p: *mut c_void) -> F {
    assert_eq!(size_of::<F>(), size_of::<*mut c_void>(), "not a function pointer type");
    // SAFETY: same size (checked); the caller guarantees that `F` is the pointer type of
    // the function at `p`.
    unsafe { std::mem::transmute_copy(&p) }
}

/// Looks up a symbol as a function pointer of the field's type.
macro_rules! sym {
    ($lib:expr, $($name:literal),+) => {{
        let p = $lib.symbol(&[$($name),+])?;
        // SAFETY: `p` is the non-null address of the exported C function of this name in
        // the CUDA library. The field's type is that function's signature in `cuda.h` /
        // `nvrtc.h` (CUDA 12.4+; a `_v2` name has the same signature as its fallback).
        unsafe { as_fn(p) }
    }};
}

fn load_driver() -> Result<Driver> {
    let lib = dl::Library::open(&["libcuda.so.1".to_string(), "libcuda.so".to_string()])?;
    let d = Driver {
        init: sym!(lib, "cuInit"),
        driver_get_version: sym!(lib, "cuDriverGetVersion"),
        get_error_name: sym!(lib, "cuGetErrorName"),
        get_error_string: sym!(lib, "cuGetErrorString"),
        device_get_count: sym!(lib, "cuDeviceGetCount"),
        device_get: sym!(lib, "cuDeviceGet"),
        device_get_name: sym!(lib, "cuDeviceGetName"),
        device_get_attribute: sym!(lib, "cuDeviceGetAttribute"),
        device_total_mem: sym!(lib, "cuDeviceTotalMem_v2"),
        primary_ctx_retain: sym!(lib, "cuDevicePrimaryCtxRetain"),
        primary_ctx_release: sym!(lib, "cuDevicePrimaryCtxRelease_v2"),
        ctx_set_current: sym!(lib, "cuCtxSetCurrent"),
        ctx_synchronize: sym!(lib, "cuCtxSynchronize"),
        mem_get_info: sym!(lib, "cuMemGetInfo_v2"),
        mem_alloc: sym!(lib, "cuMemAlloc_v2"),
        mem_free: sym!(lib, "cuMemFree_v2"),
        memcpy_htod: sym!(lib, "cuMemcpyHtoD_v2"),
        memcpy_dtoh: sym!(lib, "cuMemcpyDtoH_v2"),
        memcpy_dtod: sym!(lib, "cuMemcpyDtoD_v2"),
        memset_d8: sym!(lib, "cuMemsetD8_v2"),
        module_load_data: sym!(lib, "cuModuleLoadData"),
        module_unload: sym!(lib, "cuModuleUnload"),
        module_get_function: sym!(lib, "cuModuleGetFunction"),
        func_get_param_info: sym!(lib, "cuFuncGetParamInfo"),
        func_set_attribute: sym!(lib, "cuFuncSetAttribute"),
        launch_kernel: sym!(lib, "cuLaunchKernel"),
        event_create: sym!(lib, "cuEventCreate"),
        event_destroy: sym!(lib, "cuEventDestroy_v2"),
        event_record: sym!(lib, "cuEventRecord"),
        event_synchronize: sym!(lib, "cuEventSynchronize"),
        event_elapsed_time: sym!(lib, "cuEventElapsedTime_v2", "cuEventElapsedTime"),
        stream_create: sym!(lib, "cuStreamCreate"),
        stream_destroy: sym!(lib, "cuStreamDestroy_v2"),
        stream_wait_event: sym!(lib, "cuStreamWaitEvent"),
        mem_host_alloc: sym!(lib, "cuMemHostAlloc"),
        mem_free_host: sym!(lib, "cuMemFreeHost"),
        memcpy_htod_async: sym!(lib, "cuMemcpyHtoDAsync_v2"),
        memcpy_dtoh_async: sym!(lib, "cuMemcpyDtoHAsync_v2"),
    };
    // SAFETY: `cuInit` takes a flags word, which must be 0.
    let r = unsafe { (d.init)(0) };
    match r {
        CUDA_SUCCESS => Ok(d),
        CUDA_ERROR_NO_DEVICE => Err(Error::Unavailable("no CUDA device".into())),
        code => Err(Error::Unavailable(format!("cuInit failed with code {code}"))),
    }
}

fn load_nvrtc() -> Result<Nvrtc> {
    let mut names = Vec::new();
    if let Ok(path) = std::env::var("RUST_CUDA_NVRTC") {
        names.push(path);
    }
    for var in ["CUDA_HOME", "CUDA_PATH"] {
        if let Ok(dir) = std::env::var(var) {
            names.push(format!("{dir}/lib64/libnvrtc.so"));
        }
    }
    names.extend(["/usr/local/cuda/lib64/libnvrtc.so", "libnvrtc.so", "libnvrtc.so.13", "libnvrtc.so.12"].map(String::from));
    let lib = dl::Library::open(&names)?;
    Ok(Nvrtc {
        version: sym!(lib, "nvrtcVersion"),
        get_error_string: sym!(lib, "nvrtcGetErrorString"),
        create_program: sym!(lib, "nvrtcCreateProgram"),
        destroy_program: sym!(lib, "nvrtcDestroyProgram"),
        compile_program: sym!(lib, "nvrtcCompileProgram"),
        get_cubin_size: sym!(lib, "nvrtcGetCUBINSize"),
        get_cubin: sym!(lib, "nvrtcGetCUBIN"),
        get_program_log_size: sym!(lib, "nvrtcGetProgramLogSize"),
        get_program_log: sym!(lib, "nvrtcGetProgramLog"),
    })
}

#[cfg(all(target_os = "linux", target_env = "gnu"))]
mod dl {
    use crate::error::{Error, Result};
    use std::ffi::{c_char, c_int, c_void, CStr, CString};

    const RTLD_NOW: c_int = 2;

    unsafe extern "C" {
        fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
        fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
        fn dlerror() -> *mut c_char;
    }

    /// A library opened for the life of the process (never closed: the function pointers
    /// taken from it live in statics).
    pub(super) struct Library {
        handle: *mut c_void,
        name: String,
    }

    fn last_error() -> String {
        // SAFETY: `dlerror` returns null or a NUL-terminated string valid until the next
        // dl call on this thread; it is copied at once.
        let e = unsafe { dlerror() };
        if e.is_null() { "unknown error".into() } else { unsafe { CStr::from_ptr(e) }.to_string_lossy().into_owned() }
    }

    impl Library {
        /// Opens the first of `names` that loads.
        pub(super) fn open(names: &[String]) -> Result<Self> {
            let mut errors = Vec::new();
            for name in names {
                let Ok(c) = CString::new(name.as_str()) else { continue };
                // SAFETY: `c` is a NUL-terminated path. Loading runs the library's
                // initialisers; the libraries opened here are NVIDIA's CUDA libraries.
                let handle = unsafe { dlopen(c.as_ptr(), RTLD_NOW) };
                if handle.is_null() {
                    errors.push(last_error());
                } else {
                    return Ok(Self { handle, name: name.clone() });
                }
            }
            Err(Error::Unavailable(errors.join("; ")))
        }

        /// The address of the first of `names` the library exports.
        pub(super) fn symbol(&self, names: &[&str]) -> Result<*mut c_void> {
            for name in names {
                let c = CString::new(*name).expect("symbol names have no NUL");
                // SAFETY: `handle` came from a successful `dlopen` and is never closed;
                // `c` is NUL-terminated.
                let p = unsafe { dlsym(self.handle, c.as_ptr()) };
                if !p.is_null() {
                    return Ok(p);
                }
            }
            Err(Error::Unavailable(format!("{} has no {}", self.name, names.join(" or "))))
        }
    }
}

#[cfg(not(all(target_os = "linux", target_env = "gnu")))]
mod dl {
    use crate::error::{Error, Result};
    use std::ffi::c_void;

    pub(super) struct Library;

    impl Library {
        pub(super) fn open(_names: &[String]) -> Result<Self> {
            Err(Error::Unavailable("CUDA is only supported on Linux with glibc".into()))
        }

        pub(super) fn symbol(&self, _names: &[&str]) -> Result<*mut c_void> {
            Err(Error::Unavailable("CUDA is only supported on Linux with glibc".into()))
        }
    }
}
