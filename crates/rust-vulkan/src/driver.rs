//! Safe wrappers around the raw Vulkan and shaderc entry points of [`crate::sys`].
//!
//! Soundness rests on a few rules, enforced here and nowhere else:
//! * every handle lives inside an owning type whose `Drop` destroys it, and keeps the
//!   objects it depends on alive through `Rc` (a buffer keeps its device, a device its
//!   instance, a command recorder every pipeline and buffer it has recorded);
//! * host memory reaches Vulkan only as a slice with its exact byte length, and mapped
//!   device memory is touched only by copies whose bounds are checked with `assert!`;
//! * the GPU runs only inside [`Recorder::submit`], which waits for the work to finish
//!   before it returns, or after [`Recorder::flush`], which counts the batch as in flight until
//!   that recorder's `submit` (or drop) has waited for it; host copies refuse to run while
//!   any batch is in flight, so they never overlap GPU access (every type here is `!Send`, so
//!   no other thread can hold them);
//! * shader modules come only from shaderc's output ([`Spirv`] has no public constructor),
//!   and pipelines are created with the binding count and push-constant size that the
//!   module's own reflection reports, which [`Recorder::dispatch`] then requires;
//! * devices are created with `robustBufferAccess`, so a kernel's out-of-bounds buffer
//!   access cannot reach memory outside the buffer;
//! * a module that declares an integer dot product capability becomes a pipeline only on a
//!   device opened with `VK_KHR_shader_integer_dot_product` and its feature enabled.

use crate::error::{Error, Result};
use crate::spirv::{self, Access, Reflection};
use crate::sys::{self, *};
use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::ffi::{c_char, c_void, CStr, CString};
use std::ptr::{null, null_mut};
use std::rc::Rc;
use std::time::{Duration, Instant};

fn check(call: &'static str, code: VkResult) -> Result<()> {
    if code == SUCCESS { Ok(()) } else { Err(Error::Vulkan { call, code, message: sys::result_name(code).into() }) }
}

/// Checks a `vkGetQueryPoolResults` call made after the batch's fence signalled. The results
/// must be available then; `VK_NOT_READY` means the driver skipped part of the batch, and results
/// computed by it cannot be trusted, so the device is treated as lost. Seen on Adreno 512
/// (2026-12-27): with batches of 128 dispatches of 25+ prompt rows the fence signalled but the
/// first command buffer's timestamp never became available (`VK_QUERY_RESULT_WAIT_BIT` waited
/// forever); presumably the driver stops a command buffer that runs too long (≈ 2 s) and goes
/// on with the next ones.
fn stamps_written(ctx: &Context, code: VkResult) -> Result<()> {
    if code == sys::NOT_READY {
        ctx.lost.set(true);
        return Err(Error::Vulkan { call: "vkGetQueryPoolResults", code, message: "the device skipped part of a finished batch (the driver may have stopped a long submission)".into() });
    }
    check("vkGetQueryPoolResults", code)
}

mod sealed {
    pub trait Sealed {}
}

/// Element types a [`crate::Buffer`] can hold: plain 32-bit values for which every bit
/// pattern is valid, so they can be copied to and from device memory as bytes.
pub trait DeviceCopy: sealed::Sealed + Copy + Default + 'static {
    /// The matching shader type.
    const SCALAR: crate::Scalar;
}

macro_rules! device_copy {
    ($($t:ty => $s:ident),*) => {$(
        impl sealed::Sealed for $t {}
        impl DeviceCopy for $t {
            const SCALAR: crate::Scalar = crate::Scalar::$s;
        }
    )*};
}
device_copy!(f32 => F32, u32 => U32, i32 => I32);

/// A `VkInstance` and its functions.
pub(crate) struct Instance {
    handle: Dispatchable,
    fns: InstanceFns,
}

impl Drop for Instance {
    fn drop(&mut self) {
        // SAFETY: `handle` is a live instance; every object made from it (devices) holds an
        // `Rc<Instance>`, so none is left when this runs.
        unsafe { (self.fns.destroy_instance)(self.handle, null()) };
    }
}

thread_local! {
    static INSTANCE: RefCell<Option<Rc<Instance>>> = const { RefCell::new(None) };
}

/// This thread's instance, created on first use.
pub(crate) fn instance() -> Result<Rc<Instance>> {
    INSTANCE.with(|cell| {
        if let Some(i) = cell.borrow().as_ref() {
            return Ok(i.clone());
        }
        let i = Rc::new(Instance::new()?);
        *cell.borrow_mut() = Some(i.clone());
        Ok(i)
    })
}

impl Instance {
    fn new() -> Result<Self> {
        let loader = sys::loader()?;
        let app = ApplicationInfo {
            s_type: stype::APPLICATION_INFO,
            next: null(),
            application_name: c"rust-vulkan".as_ptr(),
            application_version: 0,
            engine_name: c"rustgpt".as_ptr(),
            engine_version: 0,
            api_version: API_1_1,
        };
        let info = InstanceCreateInfo {
            s_type: stype::INSTANCE_CREATE_INFO,
            next: null(),
            flags: 0,
            application_info: &app,
            layer_count: 0,
            layers: null(),
            extension_count: 0,
            extensions: null(),
        };
        let mut handle = null_mut();
        // SAFETY: `info` and `app` are valid for the call; `handle` receives the instance.
        let code = unsafe { (loader.create_instance)(&info, null(), &mut handle) };
        if code != SUCCESS {
            return Err(Error::Unavailable(format!("vkCreateInstance failed: {}", sys::result_name(code))));
        }
        let get = loader.get_instance_proc_addr;
        // SAFETY: `handle` is a live instance and each name is NUL-terminated.
        let fns = InstanceFns::load(|name| unsafe { get(handle, name.as_ptr()) });
        match fns {
            Ok(fns) => Ok(Self { handle, fns }),
            Err(e) => {
                // SAFETY: `vkDestroyInstance` is a core 1.0 command of every instance.
                let destroy = unsafe { get(handle, c"vkDestroyInstance".as_ptr()) };
                if !destroy.is_null() {
                    // SAFETY: the instance has no children; the signature is `vkDestroyInstance`'s.
                    let destroy: unsafe extern "C" fn(Dispatchable, *const c_void) = unsafe { std::mem::transmute(destroy) };
                    unsafe { destroy(handle, null()) };
                }
                Err(e)
            }
        }
    }

    /// Every physical device with the properties this crate reads.
    pub(crate) fn physical_devices(&self) -> Result<Vec<Physical>> {
        let f = &self.fns;
        let mut count = 0u32;
        // SAFETY: a null array asks for the count.
        check("vkEnumeratePhysicalDevices", unsafe { (f.enumerate_physical_devices)(self.handle, &mut count, null_mut()) })?;
        let mut handles = vec![null_mut(); count as usize];
        // SAFETY: `handles` has room for `count` handles.
        let code = unsafe { (f.enumerate_physical_devices)(self.handle, &mut count, handles.as_mut_ptr()) };
        if code != SUCCESS && code != INCOMPLETE {
            check("vkEnumeratePhysicalDevices", code)?;
        }
        handles.truncate(count as usize);
        handles.into_iter().map(|h| self.describe(h)).collect()
    }

    fn describe(&self, handle: Dispatchable) -> Result<Physical> {
        let f = &self.fns;
        let mut subgroup = PhysicalDeviceSubgroupProperties {
            s_type: stype::PHYSICAL_DEVICE_SUBGROUP_PROPERTIES,
            next: null_mut(),
            subgroup_size: 0,
            supported_stages: 0,
            supported_operations: 0,
            quad_operations_in_all_stages: 0,
        };
        let mut props = PhysicalDeviceProperties2 {
            s_type: stype::PHYSICAL_DEVICE_PROPERTIES_2,
            next: (&mut subgroup as *mut PhysicalDeviceSubgroupProperties).cast(),
            // SAFETY: plain integers and arrays; all-zero is a valid value.
            properties: unsafe { std::mem::zeroed() },
        };
        // SAFETY: `props` and the chained `subgroup` are writable structures of the types
        // the command expects.
        unsafe { (f.get_physical_device_properties2)(handle, &mut props) };

        let mut n = 0u32;
        // SAFETY: a null array asks for the count.
        unsafe { (f.get_queue_family_properties)(handle, &mut n, null_mut()) };
        let mut families = vec![QueueFamilyProperties::default(); n as usize];
        // SAFETY: `families` has room for `n` entries.
        unsafe { (f.get_queue_family_properties)(handle, &mut n, families.as_mut_ptr()) };
        families.truncate(n as usize);

        // SAFETY: plain integers; all-zero is valid, and the command fills it.
        let mut memory: MemoryProperties = unsafe { std::mem::zeroed() };
        unsafe { (f.get_memory_properties)(handle, &mut memory) };

        let mut features = [0u32; FEATURE_COUNT];
        // SAFETY: `features` is a `VkPhysicalDeviceFeatures` (55 `VkBool32`s).
        unsafe { (f.get_features)(handle, &mut features) };

        let mut n = 0u32;
        // SAFETY: a null layer name and a null array ask for the count.
        check("vkEnumerateDeviceExtensionProperties", unsafe { (f.enumerate_device_extensions)(handle, null(), &mut n, null_mut()) })?;
        let mut exts = vec![ExtensionProperties { name: [0; 256], spec_version: 0 }; n as usize];
        // SAFETY: `exts` has room for `n` entries.
        let code = unsafe { (f.enumerate_device_extensions)(handle, null(), &mut n, exts.as_mut_ptr()) };
        if code != SUCCESS && code != INCOMPLETE {
            check("vkEnumerateDeviceExtensionProperties", code)?;
        }
        exts.truncate(n as usize);
        let extensions: Vec<String> = exts.iter().map(|e| c_string(&e.name)).collect();

        // integer dot products: only asked of a driver that lists the extension (an unknown
        // structure in a chain is invalid)
        let (mut integer_dot_product, mut integer_dot_accelerated) = (false, false);
        if extensions.iter().any(|e| e == INTEGER_DOT_PRODUCT_EXTENSION) {
            let mut dot = PhysicalDeviceShaderIntegerDotProductFeatures { s_type: stype::PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES, next: null_mut(), shader_integer_dot_product: 0 };
            let mut features2 = PhysicalDeviceFeatures2 { s_type: stype::PHYSICAL_DEVICE_FEATURES_2, next: (&mut dot as *mut PhysicalDeviceShaderIntegerDotProductFeatures).cast(), features: [0; FEATURE_COUNT] };
            // SAFETY: `features2` and the chained `dot` are writable structures of the types the
            // command expects; the extension that defines `dot` is supported.
            unsafe { (f.get_features2)(handle, &mut features2) };
            let mut dot_props = PhysicalDeviceShaderIntegerDotProductProperties { s_type: stype::PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_PROPERTIES, next: null_mut(), accelerated: [0; 30] };
            let mut props2 = PhysicalDeviceProperties2 {
                s_type: stype::PHYSICAL_DEVICE_PROPERTIES_2,
                next: (&mut dot_props as *mut PhysicalDeviceShaderIntegerDotProductProperties).cast(),
                // SAFETY: plain integers and arrays; all-zero is a valid value.
                properties: unsafe { std::mem::zeroed() },
            };
            // SAFETY: as above, for the properties.
            unsafe { (f.get_physical_device_properties2)(handle, &mut props2) };
            integer_dot_product = dot.shader_integer_dot_product != 0;
            integer_dot_accelerated = integer_dot_product && dot_props.accelerated[DOT_4X8_PACKED_SIGNED_ACCELERATED] != 0;
        }

        Ok(Physical {
            handle,
            properties: props.properties,
            subgroup_size: subgroup.subgroup_size,
            memory,
            families,
            extensions,
            robust_buffer_access: features[0] != 0,
            float64: features[sys::FEATURE_SHADER_FLOAT64] != 0,
            integer_dot_product,
            integer_dot_accelerated,
        })
    }
}

/// A NUL-terminated `char` array as a `String` (lossy; the whole array if there is no NUL).
pub(crate) fn c_string(chars: &[c_char]) -> String {
    // `c_char` is `i8` on x86_64 and `u8` on aarch64: take the byte either way.
    let bytes: Vec<u8> = chars.iter().map(|&c| c.to_ne_bytes()[0]).take_while(|&b| b != 0).collect();
    String::from_utf8_lossy(&bytes).into_owned()
}

/// A `u32` field of `VkPhysicalDeviceLimits` at a byte offset from [`sys::limits`].
pub(crate) fn limit_u32(props: &PhysicalDeviceProperties, offset: usize) -> u32 {
    assert!(offset.is_multiple_of(4) && offset + 4 <= props.limits.len() * 8);
    let bytes = props.limits[offset / 8].to_ne_bytes();
    let i = offset % 8;
    u32::from_ne_bytes([bytes[i], bytes[i + 1], bytes[i + 2], bytes[i + 3]])
}

/// A physical device as enumerated (valid while its instance lives).
#[derive(Clone)]
pub(crate) struct Physical {
    handle: Dispatchable,
    pub(crate) properties: PhysicalDeviceProperties,
    pub(crate) subgroup_size: u32,
    pub(crate) memory: MemoryProperties,
    pub(crate) families: Vec<QueueFamilyProperties>,
    pub(crate) extensions: Vec<String>,
    pub(crate) robust_buffer_access: bool,
    pub(crate) float64: bool,
    /// `VK_KHR_shader_integer_dot_product` with `shaderIntegerDotProduct` (enabled when present).
    pub(crate) integer_dot_product: bool,
    /// Signed 4×8-bit packed dot products are fast instructions, not emulated.
    pub(crate) integer_dot_accelerated: bool,
}

impl Physical {
    /// The first queue family that supports compute.
    pub(crate) fn compute_family(&self) -> Option<u32> {
        self.families.iter().position(|q| q.flags & QUEUE_COMPUTE != 0 && q.count > 0).map(|i| i as u32)
    }

    /// Why this device cannot be used, if it cannot.
    pub(crate) fn missing(&self) -> Option<String> {
        let v = self.properties.api_version;
        if (v >> 22, (v >> 12) & 0x3ff) < (1, 1) {
            return Some(format!("Vulkan {}.{} (1.1 needed)", v >> 22, (v >> 12) & 0x3ff));
        }
        if self.compute_family().is_none() {
            return Some("no compute queue".into());
        }
        if !self.extensions.iter().any(|e| e == PUSH_DESCRIPTOR_EXTENSION) {
            return Some(format!("no {PUSH_DESCRIPTOR_EXTENSION}"));
        }
        if !self.robust_buffer_access {
            return Some("no robustBufferAccess".into());
        }
        if !self.memory.types[..self.memory.type_count.min(32) as usize].iter().any(|t| t.flags & (MEMORY_HOST_VISIBLE | MEMORY_HOST_COHERENT) == MEMORY_HOST_VISIBLE | MEMORY_HOST_COHERENT) {
            return Some("no host-visible coherent memory".into());
        }
        None
    }
}

/// A logical device with one compute queue, its command pool, a fence and a timestamp
/// query pool.
pub(crate) struct Context {
    _instance: Rc<Instance>,
    device: Dispatchable,
    queue: Dispatchable,
    fns: DeviceFns,
    pool: Handle,
    fence: Handle,
    queries: Handle,
    timestamp_mask: u64,
    timestamp_period: f32,
    memory: MemoryProperties,
    max_groups: [u32; 3],
    lost: Cell<bool>,
    /// Whether the device was opened with integer dot products.
    integer_dot_product: bool,
    /// Profiling ([`Context::set_profiling`]): a timestamp pool of [`PROFILE_QUERIES`] made on
    /// first use, whether recorders write a timestamp after every dispatch, and the dispatch times
    /// of the finished batches (kernel name, nanoseconds).
    profile_pool: Cell<Handle>,
    profiling: Cell<bool>,
    profile: RefCell<Vec<(Rc<str>, f64)>>,
    /// Command buffers submitted by [`Recorder::flush`] whose recorder has not yet waited.
    in_flight: Cell<usize>,
}

/// Timestamps a profiled batch can hold (its start and one after each dispatch); dispatches
/// beyond the last go unmeasured.
pub(crate) const PROFILE_QUERIES: u32 = 8192;

/// How long [`Recorder::submit`] waits for a batch before it reports `VK_TIMEOUT` and treats
/// the device as lost, so a driver that never finishes a batch gives an error instead of a
/// process that waits forever. (The Adreno 512 hang of 2026-12-27 was not this: there the fence
/// signalled and the timestamps were missing, see `stamps_written`.)
pub(crate) const FENCE_TIMEOUT_NS: u64 = 120_000_000_000;

impl Drop for Context {
    fn drop(&mut self) {
        // SAFETY: every child object (buffers, pipelines, recorders) holds an `Rc<Context>`,
        // so none is left; the device is idle after `vkDeviceWaitIdle` (or lost). Destroying
        // a null handle is a no-op.
        unsafe {
            (self.fns.device_wait_idle)(self.device);
            (self.fns.destroy_query_pool)(self.device, self.queries, null());
            (self.fns.destroy_query_pool)(self.device, self.profile_pool.get(), null());
            (self.fns.destroy_fence)(self.device, self.fence, null());
            (self.fns.destroy_command_pool)(self.device, self.pool, null());
            (self.fns.destroy_device)(self.device, null());
        }
    }
}

impl Context {
    /// Turns per-dispatch timing on or off for the batches recorded from now on: each then
    /// writes a timestamp after every dispatch, and [`Context::take_profile`] returns the time
    /// from the previous timestamp (barrier and launch included). For diagnosis: it adds a
    /// little time to every dispatch.
    pub(crate) fn set_profiling(&self, on: bool) -> Result<()> {
        if on && self.profile_pool.get() == 0 {
            if self.queries == 0 {
                return Err(Error::Unavailable("the compute queue has no timestamps".into()));
            }
            let info = QueryPoolCreateInfo { s_type: stype::QUERY_POOL_CREATE_INFO, next: null(), flags: 0, query_type: QUERY_TYPE_TIMESTAMP, count: PROFILE_QUERIES, statistics: 0 };
            let mut pool = 0;
            // SAFETY: valid create info; the handle is kept in `profile_pool` and destroyed by `Drop`.
            check("vkCreateQueryPool", unsafe { (self.fns.create_query_pool)(self.device, &info, null(), &mut pool) })?;
            self.profile_pool.set(pool);
        }
        self.profiling.set(on);
        Ok(())
    }

    /// The dispatch times of the profiled batches finished since the last call, in order.
    pub(crate) fn take_profile(&self) -> Vec<(String, Duration)> {
        self.profile.borrow_mut().drain(..).map(|(name, ns)| (name.to_string(), Duration::from_nanos(ns as u64))).collect()
    }

    /// Opens `phys` (which must come from `instance` and have no [`Physical::missing`]).
    pub(crate) fn new(instance: Rc<Instance>, phys: &Physical) -> Result<Rc<Self>> {
        if let Some(why) = phys.missing() {
            return Err(Error::Unavailable(why));
        }
        let family = phys.compute_family().expect("checked by missing()");
        let priority = 1.0f32;
        let queue_info = DeviceQueueCreateInfo {
            s_type: stype::DEVICE_QUEUE_CREATE_INFO,
            next: null(),
            flags: 0,
            family,
            count: 1,
            priorities: &priority,
        };
        let push = CString::new(PUSH_DESCRIPTOR_EXTENSION).expect("no NUL");
        let dot_name = CString::new(INTEGER_DOT_PRODUCT_EXTENSION).expect("no NUL");
        let mut ext_ptrs = vec![push.as_ptr()];
        let mut dot = PhysicalDeviceShaderIntegerDotProductFeatures { s_type: stype::PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES, next: null_mut(), shader_integer_dot_product: 1 };
        let mut next: *const c_void = null();
        if phys.integer_dot_product {
            ext_ptrs.push(dot_name.as_ptr());
            next = (&mut dot as *mut PhysicalDeviceShaderIntegerDotProductFeatures).cast_const().cast();
        }
        let mut features = [0u32; FEATURE_COUNT];
        features[0] = 1; // robustBufferAccess
        let info = DeviceCreateInfo {
            s_type: stype::DEVICE_CREATE_INFO,
            next,
            flags: 0,
            queue_count: 1,
            queues: &queue_info,
            layer_count: 0,
            layers: null(),
            extension_count: ext_ptrs.len() as u32,
            extensions: ext_ptrs.as_ptr(),
            features: &features,
        };
        let mut device = null_mut();
        // SAFETY: `phys.handle` belongs to `instance` (alive); every pointer in `info` is
        // valid for the call.
        check("vkCreateDevice", unsafe { (instance.fns.create_device)(phys.handle, &info, null(), &mut device) })?;
        let gdpa = instance.fns.get_device_proc_addr;
        // SAFETY: `device` is live and each name is NUL-terminated.
        let fns = match DeviceFns::load(|name| unsafe { gdpa(device, name.as_ptr()) }) {
            Ok(f) => f,
            Err(e) => {
                // SAFETY: `vkDestroyDevice` is core; the device has no children yet.
                let p = unsafe { gdpa(device, c"vkDestroyDevice".as_ptr()) };
                if !p.is_null() {
                    let destroy: unsafe extern "C" fn(Dispatchable, *const c_void) = unsafe { std::mem::transmute(p) };
                    unsafe { destroy(device, null()) };
                }
                return Err(e);
            }
        };
        let mut queue = null_mut();
        // SAFETY: queue 0 of `family` was requested at creation.
        unsafe { (fns.get_device_queue)(device, family, 0, &mut queue) };
        let bits = phys.families[family as usize].timestamp_valid_bits;
        let mut ctx = Self {
            _instance: instance,
            device,
            queue,
            fns,
            pool: 0,
            fence: 0,
            queries: 0,
            timestamp_mask: if bits >= 64 { u64::MAX } else { (1u64 << bits).wrapping_sub(1) },
            timestamp_period: f32::from_bits(limit_u32(&phys.properties, sys::limits::TIMESTAMP_PERIOD)),
            memory: phys.memory,
            max_groups: std::array::from_fn(|i| limit_u32(&phys.properties, sys::limits::MAX_COMPUTE_WORK_GROUP_COUNT + 4 * i)),
            lost: Cell::new(false),
            integer_dot_product: phys.integer_dot_product,
            profile_pool: Cell::new(0),
            profiling: Cell::new(false),
            profile: RefCell::new(Vec::new()),
            in_flight: Cell::new(0),
        };
        // From here on `ctx`'s `Drop` destroys whatever was created.
        let pool_info = CommandPoolCreateInfo { s_type: stype::COMMAND_POOL_CREATE_INFO, next: null(), flags: COMMAND_POOL_RESET_BUFFER, family };
        // SAFETY: valid create info; the handle is written to `ctx.pool`.
        check("vkCreateCommandPool", unsafe { (ctx.fns.create_command_pool)(device, &pool_info, null(), &mut ctx.pool) })?;
        let fence_info = FenceCreateInfo { s_type: stype::FENCE_CREATE_INFO, next: null(), flags: 0 };
        // SAFETY: as above.
        check("vkCreateFence", unsafe { (ctx.fns.create_fence)(device, &fence_info, null(), &mut ctx.fence) })?;
        if bits > 0 {
            let query_info = QueryPoolCreateInfo { s_type: stype::QUERY_POOL_CREATE_INFO, next: null(), flags: 0, query_type: QUERY_TYPE_TIMESTAMP, count: 2, statistics: 0 };
            // SAFETY: as above.
            check("vkCreateQueryPool", unsafe { (ctx.fns.create_query_pool)(device, &query_info, null(), &mut ctx.queries) })?;
        }
        Ok(Rc::new(ctx))
    }

    fn alive(&self) -> Result<()> {
        if self.lost.get() { Err(Error::Vulkan { call: "vkWaitForFences", code: -4, message: "the device was lost by an earlier submission".into() }) } else { Ok(()) }
    }

    /// [`Context::alive`] and no batch in flight: host copies may touch mapped memory.
    fn idle(&self) -> Result<()> {
        self.alive()?;
        if self.in_flight.get() != 0 {
            return Err(Error::Config("a buffer cannot be read or written while a flushed batch runs: submit the commands first".into()));
        }
        Ok(())
    }

    /// The memory type for buffers: host-visible and coherent, preferring device-local and
    /// cached; `None` if `allowed` has none.
    fn memory_type(&self, allowed: u32) -> Option<u32> {
        let needed = MEMORY_HOST_VISIBLE | MEMORY_HOST_COHERENT;
        let types = &self.memory.types[..self.memory.type_count.min(32) as usize];
        (0..types.len())
            .filter(|&i| allowed & (1 << i) != 0 && types[i].flags & needed == needed)
            .max_by_key(|&i| (types[i].flags & MEMORY_DEVICE_LOCAL != 0, types[i].flags & MEMORY_HOST_CACHED != 0, usize::MAX - i))
            .map(|i| i as u32)
    }

    /// The total size of the device-local heaps.
    pub(crate) fn device_local_bytes(memory: &MemoryProperties) -> u64 {
        memory.heaps[..memory.heap_count.min(16) as usize].iter().filter(|h| h.flags & HEAP_DEVICE_LOCAL != 0).map(|h| h.size).sum()
    }
}

/// A storage buffer bound to host-visible, coherent memory that stays mapped.
pub(crate) struct Allocation {
    ctx: Rc<Context>,
    buffer: Handle,
    memory: Handle,
    ptr: *mut u8,
    bytes: usize,
}

impl Drop for Allocation {
    fn drop(&mut self) {
        // SAFETY: no submitted work can use the buffer: recorders hold an `Rc` to every
        // buffer they record and `submit` waits for completion. Freeing mapped memory
        // unmaps it; null handles are no-ops.
        unsafe {
            (self.ctx.fns.destroy_buffer)(self.ctx.device, self.buffer, null());
            (self.ctx.fns.free_memory)(self.ctx.device, self.memory, null());
        }
    }
}

impl Allocation {
    /// A zero-filled buffer of `bytes > 0` bytes.
    pub(crate) fn new(ctx: &Rc<Context>, bytes: usize) -> Result<Self> {
        assert!(bytes > 0, "Vulkan buffers cannot be empty");
        ctx.alive()?;
        let f = &ctx.fns;
        let mut a = Self { ctx: ctx.clone(), buffer: 0, memory: 0, ptr: null_mut(), bytes };
        let info = BufferCreateInfo {
            s_type: stype::BUFFER_CREATE_INFO,
            next: null(),
            flags: 0,
            size: bytes as u64,
            usage: BUFFER_USAGE_STORAGE,
            sharing_mode: 0,
            family_count: 0,
            families: null(),
        };
        // SAFETY: valid create info; `a`'s `Drop` destroys the handle.
        check("vkCreateBuffer", unsafe { (f.create_buffer)(ctx.device, &info, null(), &mut a.buffer) })?;
        let mut req = MemoryRequirements::default();
        // SAFETY: `a.buffer` is live.
        unsafe { (f.get_buffer_memory_requirements)(ctx.device, a.buffer, &mut req) };
        let Some(type_index) = ctx.memory_type(req.type_bits) else {
            return Err(Error::Unavailable("no host-visible memory type for storage buffers".into()));
        };
        let alloc = MemoryAllocateInfo { s_type: stype::MEMORY_ALLOCATE_INFO, next: null(), size: req.size, type_index };
        // SAFETY: valid allocate info; `a`'s `Drop` frees it.
        check("vkAllocateMemory", unsafe { (f.allocate_memory)(ctx.device, &alloc, null(), &mut a.memory) })?;
        // SAFETY: fresh buffer and memory of the required size and an allowed type.
        check("vkBindBufferMemory", unsafe { (f.bind_buffer_memory)(ctx.device, a.buffer, a.memory, 0) })?;
        let mut ptr = null_mut();
        // SAFETY: the memory is host-visible and not mapped yet; `VK_WHOLE_SIZE` maps all of
        // it (`req.size >= bytes`).
        check("vkMapMemory", unsafe { (f.map_memory)(ctx.device, a.memory, 0, u64::MAX, 0, &mut ptr) })?;
        a.ptr = ptr.cast();
        // SAFETY: `ptr` maps at least `bytes` bytes, and the GPU has not seen the buffer.
        unsafe { std::ptr::write_bytes(a.ptr, 0, bytes) };
        Ok(a)
    }

    /// Whether both belong to the same device.
    pub(crate) fn same_context(&self, ctx: &Rc<Context>) -> bool {
        Rc::ptr_eq(&self.ctx, ctx)
    }

    /// Copies `src` into the buffer at element offset `at`.
    pub(crate) fn write<T: DeviceCopy>(&self, at: usize, src: &[T]) -> Result<()> {
        self.ctx.idle()?;
        let start = at.checked_mul(size_of::<T>()).expect("offset overflow");
        let len = std::mem::size_of_val(src);
        assert!(start <= self.bytes && len <= self.bytes - start, "write out of bounds");
        // SAFETY: the range is inside the mapping (asserted); the GPU is idle (work runs only
        // inside `Recorder::submit`, which waits, or after a flush, and `idle` checked that
        // none is in flight); `src` cannot overlap mapped memory, which Rust never references.
        unsafe { std::ptr::copy_nonoverlapping(src.as_ptr().cast::<u8>(), self.ptr.add(start), len) };
        Ok(())
    }

    /// Copies the buffer's elements from element offset `at` into `dst`.
    pub(crate) fn read<T: DeviceCopy>(&self, at: usize, dst: &mut [T]) -> Result<()> {
        self.ctx.idle()?;
        let start = at.checked_mul(size_of::<T>()).expect("offset overflow");
        let len = std::mem::size_of_val(dst);
        assert!(start <= self.bytes && len <= self.bytes - start, "read out of bounds");
        // SAFETY: as in `write`; every bit pattern is a valid `T` (`DeviceCopy`).
        unsafe { std::ptr::copy_nonoverlapping(self.ptr.add(start), dst.as_mut_ptr().cast::<u8>(), len) };
        Ok(())
    }

    /// Sets every byte to zero.
    pub(crate) fn zero(&self) -> Result<()> {
        self.ctx.idle()?;
        // SAFETY: the whole mapping, while the GPU is idle (see `write`).
        unsafe { std::ptr::write_bytes(self.ptr, 0, self.bytes) };
        Ok(())
    }
}

/// SPIR-V produced by shaderc, with its reflection. Only [`compile_glsl`] makes one.
pub(crate) struct Spirv {
    words: Vec<u32>,
    pub(crate) reflection: Reflection,
}

/// Compiles a GLSL compute shader (entry point `main`) for Vulkan 1.1 with shaderc.
pub(crate) fn compile_glsl(source: &str, name: &str, defines: &[(&str, &str)]) -> Result<Spirv> {
    let sc = sys::shaderc()?;
    let file = CString::new(name).map_err(|_| Error::Config("kernel name contains NUL".into()))?;
    // SAFETY: shaderc's constructors take no arguments; null results are checked.
    let compiler = unsafe { (sc.compiler_initialize)() };
    let options = unsafe { (sc.options_initialize)() };
    if compiler.is_null() || options.is_null() {
        // SAFETY: release functions accept the handles they returned (null is checked).
        unsafe {
            if !compiler.is_null() { (sc.compiler_release)(compiler) }
            if !options.is_null() { (sc.options_release)(options) }
        }
        return Err(Error::Unavailable("shaderc could not create a compiler".into()));
    }
    // SAFETY: `options` is live; names and values are passed with their lengths and only
    // read during the call.
    unsafe {
        (sc.options_set_optimization)(options, SHADERC_OPTIMIZE_PERFORMANCE);
        (sc.options_set_target_env)(options, SHADERC_TARGET_VULKAN, API_1_1);
        for (k, v) in defines {
            (sc.options_add_macro)(options, k.as_ptr().cast(), k.len(), v.as_ptr().cast(), v.len());
        }
    }
    // SAFETY: `source` is passed with its length; `file` and the entry name are
    // NUL-terminated; `compiler` and `options` are live.
    let result = unsafe { (sc.compile_into_spv)(compiler, source.as_ptr().cast(), source.len(), SHADERC_COMPUTE, file.as_ptr(), c"main".as_ptr(), options) };
    let out = if result.is_null() {
        Err(Error::Unavailable("shaderc returned no result".into()))
    } else if unsafe { (sc.result_get_status)(result) } != SHADERC_SUCCESS {
        // SAFETY: `result` is live; the message is NUL-terminated (or null) and copied.
        let msg = unsafe { (sc.result_get_error_message)(result) };
        let log = if msg.is_null() { String::new() } else { unsafe { CStr::from_ptr(msg) }.to_string_lossy().into_owned() };
        Err(Error::Compile { log: format!("{name}: {log}") })
    } else {
        // SAFETY: `result` is live; its bytes are `len` long and copied before release.
        let len = unsafe { (sc.result_get_length)(result) };
        let ptr = unsafe { (sc.result_get_bytes)(result) };
        let bytes = if ptr.is_null() || len == 0 { &[][..] } else { unsafe { std::slice::from_raw_parts(ptr.cast::<u8>(), len) } };
        let words: Vec<u32> = bytes.chunks_exact(4).map(|w| u32::from_le_bytes([w[0], w[1], w[2], w[3]])).collect();
        if !len.is_multiple_of(4) || words.is_empty() {
            Err(Error::Compile { log: format!("{name}: shaderc returned {len} bytes, not SPIR-V words") })
        } else {
            spirv::reflect(&words).map(|reflection| Spirv { words, reflection }).map_err(|log| Error::Compile { log: format!("{name}: {log}") })
        }
    };
    // SAFETY: each handle is released once, after its last use.
    unsafe {
        if !result.is_null() { (sc.result_release)(result) }
        (sc.options_release)(options);
        (sc.compiler_release)(compiler);
    }
    out
}

/// A compute pipeline whose single descriptor set is pushed per dispatch.
pub(crate) struct Pipeline {
    ctx: Rc<Context>,
    set_layout: Handle,
    layout: Handle,
    pipeline: Handle,
    bindings: u32,
    push_bytes: u32,
}

impl Drop for Pipeline {
    fn drop(&mut self) {
        // SAFETY: recorders keep an `Rc<Pipeline>` until their work has finished; null
        // handles are no-ops.
        unsafe {
            (self.ctx.fns.destroy_pipeline)(self.ctx.device, self.pipeline, null());
            (self.ctx.fns.destroy_pipeline_layout)(self.ctx.device, self.layout, null());
            (self.ctx.fns.destroy_descriptor_set_layout)(self.ctx.device, self.set_layout, null());
        }
    }
}

impl Pipeline {
    /// Builds the pipeline for `spirv` with the layout its reflection describes.
    pub(crate) fn new(ctx: &Rc<Context>, spirv: &Spirv) -> Result<Self> {
        ctx.alive()?;
        let f = &ctx.fns;
        let r = &spirv.reflection;
        if r.integer_dot_product && !ctx.integer_dot_product {
            return Err(Error::Compile { log: "the kernel uses integer dot products, which this device does not support".into() });
        }
        let bindings = r.bindings.len() as u32;
        let push_bytes = 4 * r.push.len() as u32;
        let mut p = Self { ctx: ctx.clone(), set_layout: 0, layout: 0, pipeline: 0, bindings, push_bytes };
        let slots: Vec<DescriptorSetLayoutBinding> = (0..bindings)
            .map(|binding| DescriptorSetLayoutBinding { binding, descriptor_type: DESCRIPTOR_STORAGE_BUFFER, count: 1, stages: SHADER_STAGE_COMPUTE, immutable_samplers: null() })
            .collect();
        let set_info = DescriptorSetLayoutCreateInfo {
            s_type: stype::DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
            next: null(),
            flags: SET_LAYOUT_PUSH_DESCRIPTOR,
            binding_count: bindings,
            bindings: slots.as_ptr(),
        };
        // SAFETY: valid create info (`slots` outlives the call); `p`'s `Drop` destroys it.
        check("vkCreateDescriptorSetLayout", unsafe { (f.create_descriptor_set_layout)(ctx.device, &set_info, null(), &mut p.set_layout) })?;
        let range = PushConstantRange { stages: SHADER_STAGE_COMPUTE, offset: 0, size: push_bytes };
        let layout_info = PipelineLayoutCreateInfo {
            s_type: stype::PIPELINE_LAYOUT_CREATE_INFO,
            next: null(),
            flags: 0,
            set_layout_count: 1,
            set_layouts: &p.set_layout,
            push_range_count: (push_bytes > 0) as u32,
            push_ranges: &range,
        };
        // SAFETY: as above.
        check("vkCreatePipelineLayout", unsafe { (f.create_pipeline_layout)(ctx.device, &layout_info, null(), &mut p.layout) })?;
        let module_info = ShaderModuleCreateInfo {
            s_type: stype::SHADER_MODULE_CREATE_INFO,
            next: null(),
            flags: 0,
            code_size: spirv.words.len() * 4,
            code: spirv.words.as_ptr(),
        };
        let mut module = 0;
        // SAFETY: `words` is shaderc's SPIR-V output, passed with its byte length.
        check("vkCreateShaderModule", unsafe { (f.create_shader_module)(ctx.device, &module_info, null(), &mut module) })?;
        let info = ComputePipelineCreateInfo {
            s_type: stype::COMPUTE_PIPELINE_CREATE_INFO,
            next: null(),
            flags: 0,
            stage: PipelineShaderStageCreateInfo {
                s_type: stype::PIPELINE_SHADER_STAGE_CREATE_INFO,
                next: null(),
                flags: 0,
                stage: SHADER_STAGE_COMPUTE,
                module,
                name: c"main".as_ptr(),
                specialization: null(),
            },
            layout: p.layout,
            base_pipeline: 0,
            base_pipeline_index: -1,
        };
        // SAFETY: the module's interface (storage buffers 0..bindings in set 0, a push block
        // of `push_bytes`) is what reflection found, which matches the layout built above.
        let code = unsafe { (f.create_compute_pipelines)(ctx.device, 0, 1, &info, null(), &mut p.pipeline) };
        // SAFETY: the module is no longer needed once the pipeline exists (or failed).
        unsafe { (f.destroy_shader_module)(ctx.device, module, null()) };
        check("vkCreateComputePipelines", code)?;
        Ok(p)
    }

    /// Whether the pipeline belongs to `ctx`.
    pub(crate) fn same_context(&self, ctx: &Rc<Context>) -> bool {
        Rc::ptr_eq(&self.ctx, ctx)
    }
}

/// A command buffer being recorded: dispatches separated by full compute barriers.
pub(crate) struct Recorder {
    ctx: Rc<Context>,
    cb: Dispatchable,
    /// Every pipeline and buffer recorded, by address (kept alive until the work finishes; a map,
    /// since a token of a model records hundreds of buffers and a list search per dispatch grew
    /// quadratically).
    pipelines: HashMap<*const Pipeline, Rc<Pipeline>>,
    buffers: HashMap<*const Allocation, Rc<Allocation>>,
    dispatches: usize,
    pending: bool,
    /// Whether this batch writes a timestamp after each dispatch, and the dispatches' names.
    profiled: bool,
    labels: Vec<Rc<str>>,
    /// The buffers written and read since the last barrier (by allocation): a dispatch that
    /// reads one written there, or writes one read or written there, gets a barrier first.
    written: Vec<*const Allocation>,
    read: Vec<*const Allocation>,
    /// Barriers recorded.
    barriers: usize,
    /// Command buffers submitted by [`Recorder::flush`] (with what they reference), not yet
    /// waited for; counted in the context's `in_flight`.
    flushed: Vec<Flushed>,
}

/// A command buffer [`Recorder::flush`] submitted, and the objects it references.
struct Flushed {
    cb: Dispatchable,
    pipelines: HashMap<*const Pipeline, Rc<Pipeline>>,
    buffers: HashMap<*const Allocation, Rc<Allocation>>,
}

impl Drop for Recorder {
    fn drop(&mut self) {
        if !self.flushed.is_empty() {
            // never submitted to the end (an error): wait for the flushed batches first, unless
            // the submission already timed out or the device was lost (waiting could then
            // hang): everything stays pending and is leaked below
            if !self.pending && !self.ctx.lost.get() {
                // SAFETY: the device is live; waiting has no other precondition.
                let code = unsafe { (self.ctx.fns.device_wait_idle)(self.ctx.device) };
                if code != SUCCESS {
                    self.ctx.lost.set(true);
                }
            }
            if self.ctx.lost.get() {
                self.pending = true;
            }
            self.ctx.in_flight.set(self.ctx.in_flight.get() - self.flushed.len());
            for f in std::mem::take(&mut self.flushed) {
                if self.pending {
                    std::mem::forget(f.pipelines);
                    std::mem::forget(f.buffers);
                } else {
                    // SAFETY: the device is idle, so the buffer is no longer pending.
                    unsafe { (self.ctx.fns.free_command_buffers)(self.ctx.device, self.ctx.pool, 1, &f.cb) };
                }
            }
        }
        if self.pending {
            // The device was lost mid-submission: the buffer may still be pending, so it is
            // leaked (with the objects it references) rather than freed.
            std::mem::forget(std::mem::take(&mut self.pipelines));
            std::mem::forget(std::mem::take(&mut self.buffers));
            return;
        }
        // SAFETY: the command buffer is not pending (`submit` waited for it, or it was never
        // submitted).
        unsafe { (self.ctx.fns.free_command_buffers)(self.ctx.device, self.ctx.pool, 1, &self.cb) };
    }
}

impl Recorder {
    /// Starts recording a fresh command buffer.
    pub(crate) fn new(ctx: &Rc<Context>) -> Result<Self> {
        ctx.alive()?;
        let f = &ctx.fns;
        let info = CommandBufferAllocateInfo { s_type: stype::COMMAND_BUFFER_ALLOCATE_INFO, next: null(), pool: ctx.pool, level: 0, count: 1 };
        let mut cb = null_mut();
        // SAFETY: valid allocate info for one primary buffer.
        check("vkAllocateCommandBuffers", unsafe { (f.allocate_command_buffers)(ctx.device, &info, &mut cb) })?;
        let profiled = ctx.profiling.get() && ctx.profile_pool.get() != 0;
        let r = Self { ctx: ctx.clone(), cb, pipelines: HashMap::new(), buffers: HashMap::new(), dispatches: 0, pending: false, profiled, labels: Vec::new(), written: Vec::new(), read: Vec::new(), barriers: 0, flushed: Vec::new() };
        let begin = CommandBufferBeginInfo { s_type: stype::COMMAND_BUFFER_BEGIN_INFO, next: null(), flags: 0, inheritance: null() };
        // SAFETY: a freshly allocated command buffer in the initial state.
        check("vkBeginCommandBuffer", unsafe { (f.begin_command_buffer)(cb, &begin) })?;
        if ctx.queries != 0 {
            // SAFETY: recording; the pool has two timestamp queries.
            unsafe {
                (f.cmd_reset_query_pool)(cb, ctx.queries, 0, 2);
                (f.cmd_write_timestamp)(cb, STAGE_TOP_OF_PIPE, ctx.queries, 0);
            }
        }
        if profiled {
            // SAFETY: recording; the profile pool has PROFILE_QUERIES timestamp queries.
            unsafe {
                (f.cmd_reset_query_pool)(cb, ctx.profile_pool.get(), 0, PROFILE_QUERIES);
                (f.cmd_write_timestamp)(cb, STAGE_TOP_OF_PIPE, ctx.profile_pool.get(), 0);
            }
        }
        Ok(r)
    }

    /// The number of dispatches recorded.
    pub(crate) fn dispatches(&self) -> usize {
        self.dispatches
    }

    /// The number of barriers recorded between dispatches.
    pub(crate) fn barriers(&self) -> usize {
        self.barriers
    }

    /// Records `pipeline` over `groups` workgroups with `buffers` bound in order (used as
    /// `access` says) and `push` as its push constants. Every earlier dispatch's writes are
    /// visible to it: a full compute barrier goes before it when it reads a buffer written since
    /// the last barrier or writes one read or written since then (always in a profiled batch),
    /// so independent dispatches may run at the same time.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn dispatch(&mut self, pipeline: &Rc<Pipeline>, buffers: &[&Rc<Allocation>], access: &[Access], push: &[u8], groups: [u32; 3], label: &str) -> Result<()> {
        let ctx = &self.ctx;
        if !pipeline.same_context(ctx) || buffers.iter().any(|b| !b.same_context(ctx)) {
            return Err(Error::Config("the kernel and every buffer must belong to the device that records the commands".into()));
        }
        assert_eq!(buffers.len(), pipeline.bindings as usize, "one buffer per binding");
        assert_eq!(access.len(), buffers.len(), "one access per binding");
        let ids: Vec<*const Allocation> = buffers.iter().map(|b| Rc::as_ptr(b)).collect();
        let hazard = ids.iter().zip(access).any(|(id, a)| (a.read && self.written.contains(id)) || (a.write && (self.written.contains(id) || self.read.contains(id))));
        let barrier = self.dispatches > 0 && (hazard || self.profiled);
        assert_eq!(push.len(), pipeline.push_bytes as usize, "push constants of the kernel's size");
        assert!(groups.iter().zip(&ctx.max_groups).all(|(&g, &max)| g >= 1 && g <= max), "workgroup counts within the device's limits");
        let f = &ctx.fns;
        let infos: Vec<DescriptorBufferInfo> = buffers.iter().map(|b| DescriptorBufferInfo { buffer: b.buffer, offset: 0, range: u64::MAX }).collect();
        let writes: Vec<WriteDescriptorSet> = infos
            .iter()
            .enumerate()
            .map(|(i, info)| WriteDescriptorSet {
                s_type: stype::WRITE_DESCRIPTOR_SET,
                next: null(),
                set: 0,
                binding: i as u32,
                array_element: 0,
                count: 1,
                descriptor_type: DESCRIPTOR_STORAGE_BUFFER,
                image_info: null(),
                buffer_info: info,
                texel_buffer_view: null(),
            })
            .collect();
        // SAFETY: recording; pipeline and buffers are live and belong to this device (and
        // are kept alive below until the work finishes); the binding count and push size
        // match the pipeline layout (asserted); `infos`, `writes` and `push` outlive the calls.
        unsafe {
            if barrier {
                let barrier = MemoryBarrier { s_type: stype::MEMORY_BARRIER, next: null(), src_access: ACCESS_SHADER_WRITE, dst_access: ACCESS_SHADER_READ | ACCESS_SHADER_WRITE };
                (f.cmd_pipeline_barrier)(self.cb, STAGE_COMPUTE, STAGE_COMPUTE, 0, 1, &barrier, 0, null(), 0, null());
            }
            (f.cmd_bind_pipeline)(self.cb, PIPELINE_BIND_POINT_COMPUTE, pipeline.pipeline);
            if !writes.is_empty() {
                (f.cmd_push_descriptor_set)(self.cb, PIPELINE_BIND_POINT_COMPUTE, pipeline.layout, 0, writes.len() as u32, writes.as_ptr());
            }
            if !push.is_empty() {
                (f.cmd_push_constants)(self.cb, pipeline.layout, SHADER_STAGE_COMPUTE, 0, push.len() as u32, push.as_ptr().cast());
            }
            (f.cmd_dispatch)(self.cb, groups[0], groups[1], groups[2]);
            if self.profiled && self.labels.len() + 1 < PROFILE_QUERIES as usize {
                // query `labels.len() + 1` < PROFILE_QUERIES: in the pool, reset in `new`
                (f.cmd_write_timestamp)(self.cb, STAGE_BOTTOM_OF_PIPE, ctx.profile_pool.get(), self.labels.len() as u32 + 1);
            }
        }
        if self.profiled && self.labels.len() + 1 < PROFILE_QUERIES as usize {
            self.labels.push(Rc::from(label));
        }
        self.pipelines.entry(Rc::as_ptr(pipeline)).or_insert_with(|| pipeline.clone());
        for b in buffers {
            self.buffers.entry(Rc::as_ptr(b)).or_insert_with(|| (*b).clone());
        }
        if barrier {
            self.written.clear();
            self.read.clear();
            self.barriers += 1;
        }
        for (id, a) in ids.into_iter().zip(access) {
            if a.write && !self.written.contains(&id) {
                self.written.push(id);
            }
            if a.read && !self.read.contains(&id) {
                self.read.push(id);
            }
        }
        self.dispatches += 1;
        Ok(())
    }

    /// Submits what is recorded so far without waiting and goes on recording into a fresh
    /// command buffer, so the host records the rest while the GPU runs this part. Later
    /// dispatches still see this part's writes (the barriers' scope covers earlier submissions
    /// to the queue), and [`Recorder::submit`] waits for everything (a fence covers all earlier
    /// submissions). Until then host copies of every buffer refuse to run. Does nothing in a
    /// profiled batch or when nothing new was recorded.
    pub(crate) fn flush(&mut self) -> Result<()> {
        let ctx = self.ctx.clone();
        ctx.alive()?;
        if self.profiled || self.pipelines.is_empty() {
            return Ok(());
        }
        let f = &ctx.fns;
        // SAFETY: recording ends here.
        check("vkEndCommandBuffer", unsafe { (f.end_command_buffer)(self.cb) })?;
        let info = CommandBufferAllocateInfo { s_type: stype::COMMAND_BUFFER_ALLOCATE_INFO, next: null(), pool: ctx.pool, level: 0, count: 1 };
        let mut next = null_mut();
        // SAFETY: valid allocate info for one primary buffer.
        check("vkAllocateCommandBuffers", unsafe { (f.allocate_command_buffers)(ctx.device, &info, &mut next) })?;
        let submit = SubmitInfo {
            s_type: stype::SUBMIT_INFO,
            next: null(),
            wait_count: 0,
            waits: null(),
            wait_stages: null(),
            command_buffer_count: 1,
            command_buffers: &self.cb,
            signal_count: 0,
            signals: null(),
        };
        // SAFETY: an executable command buffer, submitted without a fence: the recorder keeps
        // it and every object it references until a later fenced submission (or a device wait)
        // has finished.
        let code = unsafe { (f.queue_submit)(ctx.queue, 1, &submit, 0) };
        if code != SUCCESS {
            // SAFETY: `next` was just allocated and is not in use.
            unsafe { (f.free_command_buffers)(ctx.device, ctx.pool, 1, &next) };
            return check("vkQueueSubmit", code);
        }
        let done = std::mem::replace(&mut self.cb, next);
        self.flushed.push(Flushed { cb: done, pipelines: std::mem::take(&mut self.pipelines), buffers: std::mem::take(&mut self.buffers) });
        ctx.in_flight.set(ctx.in_flight.get() + 1);
        let begin = CommandBufferBeginInfo { s_type: stype::COMMAND_BUFFER_BEGIN_INFO, next: null(), flags: 0, inheritance: null() };
        // SAFETY: a freshly allocated command buffer in the initial state.
        check("vkBeginCommandBuffer", unsafe { (f.begin_command_buffer)(self.cb, &begin) })
    }

    /// Runs the recorded work and waits for it. Returns the GPU time between the start and
    /// the end of the command buffer (timestamps), or the wall time of submit + wait if the
    /// queue has no timestamps.
    pub(crate) fn submit(mut self) -> Result<Duration> {
        let ctx = self.ctx.clone();
        ctx.alive()?;
        let f = &ctx.fns;
        // SAFETY: still recording; the final barrier makes shader writes visible to the host.
        unsafe {
            let barrier = MemoryBarrier { s_type: stype::MEMORY_BARRIER, next: null(), src_access: ACCESS_SHADER_WRITE, dst_access: ACCESS_HOST_READ };
            (f.cmd_pipeline_barrier)(self.cb, STAGE_COMPUTE, STAGE_HOST, 0, 1, &barrier, 0, null(), 0, null());
            if ctx.queries != 0 {
                (f.cmd_write_timestamp)(self.cb, STAGE_BOTTOM_OF_PIPE, ctx.queries, 1);
            }
        }
        // SAFETY: recording ends here.
        check("vkEndCommandBuffer", unsafe { (f.end_command_buffer)(self.cb) })?;
        let submit = SubmitInfo {
            s_type: stype::SUBMIT_INFO,
            next: null(),
            wait_count: 0,
            waits: null(),
            wait_stages: null(),
            command_buffer_count: 1,
            command_buffers: &self.cb,
            signal_count: 0,
            signals: null(),
        };
        let start = Instant::now();
        // SAFETY: an executable command buffer; the fence is unsignalled (reset after every
        // wait) and no other submission uses it (`submit` waits before returning, and the
        // context is `!Send`).
        check("vkQueueSubmit", unsafe { (f.queue_submit)(ctx.queue, 1, &submit, ctx.fence) })?;
        self.pending = true;
        // SAFETY: waits for the fence just submitted.
        let code = unsafe { (f.wait_for_fences)(ctx.device, 1, &ctx.fence, 1, FENCE_TIMEOUT_NS) };
        if code != SUCCESS {
            // also on VK_TIMEOUT: the batch may still run, so it stays pending and the device
            // is treated as lost (nothing touches its memory again, `Drop` waits for nothing)
            ctx.lost.set(true);
            let message = if code == sys::TIMEOUT {
                format!("the device did not finish a batch in {} s (the driver may have stopped a long submission)", FENCE_TIMEOUT_NS / 1_000_000_000)
            } else {
                sys::result_name(code).into()
            };
            return Err(Error::Vulkan { call: "vkWaitForFences", code, message });
        }
        self.pending = false;
        // the fence covers the flushed batches too (earlier submissions to the queue)
        ctx.in_flight.set(ctx.in_flight.get() - self.flushed.len());
        for done in std::mem::take(&mut self.flushed) {
            // SAFETY: finished (the fence of a later submission to the same queue signalled).
            unsafe { (f.free_command_buffers)(ctx.device, ctx.pool, 1, &done.cb) };
        }
        let wall = start.elapsed();
        // SAFETY: the fence is signalled and not in use.
        check("vkResetFences", unsafe { (f.reset_fences)(ctx.device, 1, &ctx.fence) })?;
        if self.profiled && !self.labels.is_empty() {
            let n = self.labels.len() + 1;
            let mut stamps = vec![0u64; n];
            // SAFETY: `n` ≤ PROFILE_QUERIES 64-bit results into `stamps` (8·n bytes, stride 8);
            // the finished command buffer wrote queries 0 .. n.
            stamps_written(&ctx, unsafe {
                (f.get_query_pool_results)(ctx.device, ctx.profile_pool.get(), 0, n as u32, 8 * n, stamps.as_mut_ptr().cast(), 8, QUERY_RESULT_64)
            })?;
            let mut profile = ctx.profile.borrow_mut();
            for (k, label) in self.labels.iter().enumerate() {
                let ticks = stamps[k + 1].wrapping_sub(stamps[k]) & ctx.timestamp_mask;
                profile.push((label.clone(), ticks as f64 * f64::from(ctx.timestamp_period)));
            }
        }
        if ctx.queries == 0 {
            return Ok(wall);
        }
        let mut stamps = [0u64; 2];
        // SAFETY: two 64-bit results into `stamps` (16 bytes, stride 8); the queries were
        // written by the finished command buffer.
        stamps_written(&ctx, unsafe {
            (f.get_query_pool_results)(ctx.device, ctx.queries, 0, 2, 16, stamps.as_mut_ptr().cast(), 8, QUERY_RESULT_64)
        })?;
        let ticks = stamps[1].wrapping_sub(stamps[0]) & ctx.timestamp_mask;
        Ok(Duration::from_nanos((ticks as f64 * ctx.timestamp_period as f64) as u64))
    }
}
