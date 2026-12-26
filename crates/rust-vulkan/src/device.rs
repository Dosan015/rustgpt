use crate::driver::{self, compile_glsl, limit_u32, Context, DeviceCopy, Physical, Pipeline, Recorder};
use crate::error::{Error, Result};
use crate::kernel::{Commands, Kernel, KernelArg};
use crate::sys::{self, limits};
use crate::Buffer;
use std::cell::OnceCell;
use std::rc::Rc;
use std::time::Duration;

/// `fma(x, x, c)` with x = 1 + 2⁻¹², c = −(1 + 2⁻¹¹): x² = 1 + 2⁻¹¹ + 2⁻²⁴ exactly, which a
/// separate f32 multiply rounds (a tie, to even) to 1 + 2⁻¹¹. So the result is 2⁻²⁴ with one
/// rounding and 0 with two. The operands come from push constants so the compiler cannot
/// fold them.
const FMA_PROBE: &str = r"#version 450
layout(local_size_x = 1) in;
layout(std430, binding = 0) writeonly buffer BufO { float o[]; };
layout(push_constant) uniform P { float x; float c; } p;
void main() { o[0] = fma(p.x, p.x, p.c); }
";

/// What kind of device a Vulkan implementation reports.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeviceKind {
    /// A GPU sharing the CPU's memory (Intel UHD/Iris Xe, AMD APUs, phone GPUs).
    Integrated,
    /// A GPU with its own memory.
    Discrete,
    /// A virtualised GPU.
    Virtual,
    /// A CPU implementation (Mesa's llvmpipe/lavapipe).
    Cpu,
    /// Anything else.
    Other,
}

/// A Vulkan device's name, kind and the limits that matter for compute.
#[derive(Clone, Debug, PartialEq)]
pub struct DeviceInfo {
    /// Its position in [`Device::list`].
    pub index: usize,
    /// The driver's name for it, e.g. `Intel(R) UHD Graphics (TGL GT2)`.
    pub name: String,
    /// Integrated, discrete, CPU, ….
    pub kind: DeviceKind,
    /// PCI vendor id (`0x8086` Intel, `0x1002` AMD, `0x10de` NVIDIA, `0x5143` Qualcomm).
    pub vendor_id: u32,
    /// PCI device id.
    pub device_id: u32,
    /// Supported Vulkan version (major, minor, patch).
    pub api_version: (u32, u32, u32),
    /// Driver version (vendor-specific encoding).
    pub driver_version: u32,
    /// Default subgroup (SIMD) width.
    pub subgroup_size: u32,
    /// Most invocations in one workgroup.
    pub max_workgroup_invocations: u32,
    /// Largest `local_size` per dimension.
    pub max_workgroup_size: [u32; 3],
    /// Most workgroups per dispatch, per dimension.
    pub max_workgroup_count: [u32; 3],
    /// Bytes of `shared` memory per workgroup.
    pub max_shared_memory: u32,
    /// Bytes of push constants.
    pub max_push_constants: u32,
    /// Largest storage buffer in bytes.
    pub max_buffer_bytes: u64,
    /// Total size of the device-local memory heaps.
    pub device_memory: u64,
    /// Whether buffers live in memory that is both device-local and host-visible (true on
    /// integrated GPUs: host copies are plain memory copies).
    pub unified_memory: bool,
    /// Whether shaders can use `double` (`shaderFloat64`).
    pub float64: bool,
    /// Whether kernels can use integer dot products (`VK_KHR_shader_integer_dot_product`,
    /// GLSL `GL_EXT_integer_dot_product`); the device is opened with them when present.
    pub integer_dot_product: bool,
    /// Whether signed 4 × 8-bit packed dot products are accelerated (a hardware instruction
    /// such as DP4A) rather than emulated.
    pub integer_dot_accelerated: bool,
    /// Nanoseconds per timestamp tick, or 0 if the compute queue has no timestamps.
    pub timestamp_period_ns: f32,
    /// Why the device cannot be opened, if it cannot.
    pub unsupported: Option<String>,
}

impl DeviceInfo {
    fn from_physical(index: usize, p: &Physical) -> Self {
        let props = &p.properties;
        let kind = match props.device_type {
            1 => DeviceKind::Integrated,
            2 => DeviceKind::Discrete,
            3 => DeviceKind::Virtual,
            4 => DeviceKind::Cpu,
            _ => DeviceKind::Other,
        };
        let v = props.api_version;
        let lim = |off| limit_u32(props, off);
        let types = &p.memory.types[..p.memory.type_count.min(32) as usize];
        let unified = sys::MEMORY_DEVICE_LOCAL | sys::MEMORY_HOST_VISIBLE | sys::MEMORY_HOST_COHERENT;
        let timestamps = p.compute_family().is_some_and(|f| p.families[f as usize].timestamp_valid_bits > 0);
        Self {
            index,
            name: driver::c_string(&props.device_name),
            kind,
            vendor_id: props.vendor_id,
            device_id: props.device_id,
            api_version: (v >> 22, (v >> 12) & 0x3ff, v & 0xfff),
            driver_version: props.driver_version,
            subgroup_size: p.subgroup_size,
            max_workgroup_invocations: lim(limits::MAX_COMPUTE_WORK_GROUP_INVOCATIONS),
            max_workgroup_size: std::array::from_fn(|i| lim(limits::MAX_COMPUTE_WORK_GROUP_SIZE + 4 * i)),
            max_workgroup_count: std::array::from_fn(|i| lim(limits::MAX_COMPUTE_WORK_GROUP_COUNT + 4 * i)),
            max_shared_memory: lim(limits::MAX_COMPUTE_SHARED_MEMORY_SIZE),
            max_push_constants: lim(limits::MAX_PUSH_CONSTANTS_SIZE),
            max_buffer_bytes: u64::from(lim(limits::MAX_STORAGE_BUFFER_RANGE)),
            device_memory: Context::device_local_bytes(&p.memory),
            unified_memory: types.iter().any(|t| t.flags & unified == unified),
            float64: p.float64,
            integer_dot_product: p.integer_dot_product,
            integer_dot_accelerated: p.integer_dot_accelerated,
            timestamp_period_ns: if timestamps { f32::from_bits(lim(limits::TIMESTAMP_PERIOD)) } else { 0.0 },
            unsupported: p.missing(),
        }
    }

    /// Whether [`Device::new`] can open this device.
    pub fn is_supported(&self) -> bool {
        self.unsupported.is_none()
    }
}

/// An opened Vulkan device with one compute queue. Cloning shares it.
#[derive(Clone)]
pub struct Device {
    pub(crate) ctx: Rc<Context>,
    info: Rc<DeviceInfo>,
    fused_fma: Rc<OnceCell<bool>>,
}

impl Device {
    /// Every device the Vulkan loader reports, supported or not.
    ///
    /// # Errors
    /// [`Error::Unavailable`] without a Vulkan loader or driver; [`Error::Vulkan`] if
    /// enumeration fails.
    pub fn list() -> Result<Vec<DeviceInfo>> {
        let inst = driver::instance()?;
        Ok(inst.physical_devices()?.iter().enumerate().map(|(i, p)| DeviceInfo::from_physical(i, p)).collect())
    }

    /// Opens device `index` of [`Device::list`].
    ///
    /// # Errors
    /// [`Error::Config`] if there is no such device; [`Error::Unavailable`] if it lacks
    /// something this crate needs (see [`DeviceInfo::unsupported`]) or Vulkan is missing;
    /// [`Error::Vulkan`] if creating it fails.
    pub fn new(index: usize) -> Result<Self> {
        let inst = driver::instance()?;
        let phys = inst.physical_devices()?;
        let Some(p) = phys.get(index) else {
            return Err(Error::Config(format!("no Vulkan device {index} ({} found)", phys.len())));
        };
        let info = DeviceInfo::from_physical(index, p);
        let ctx = Context::new(inst.clone(), p)?;
        Ok(Self { ctx, info: Rc::new(info), fused_fma: Rc::new(OnceCell::new()) })
    }

    /// Opens the most capable supported device: a discrete GPU, else an integrated one, else
    /// a virtual one, else any other, a CPU implementation last; the first of equals.
    ///
    /// # Errors
    /// [`Error::Unavailable`] if no device is supported or Vulkan is missing.
    pub fn best() -> Result<Self> {
        let list = Self::list()?;
        let rank = |k: DeviceKind| match k {
            DeviceKind::Discrete => 0,
            DeviceKind::Integrated => 1,
            DeviceKind::Virtual => 2,
            DeviceKind::Other => 3,
            DeviceKind::Cpu => 4,
        };
        let best = list.iter().filter(|d| d.is_supported()).min_by_key(|d| (rank(d.kind), d.index));
        match best {
            Some(d) => Self::new(d.index),
            None if list.is_empty() => Err(Error::Unavailable("no Vulkan device".into())),
            None => Err(Error::Unavailable(list.iter().map(|d| format!("{}: {}", d.name, d.unsupported.as_deref().unwrap_or(""))).collect::<Vec<_>>().join("; "))),
        }
    }

    /// The device's description.
    pub fn info(&self) -> &DeviceInfo {
        &self.info
    }

    /// Whether GLSL `fma` rounds once on this device, as `f32::mul_add` does (Mesa ANV,
    /// lavapipe), or twice, as `a * b + c` (Qualcomm Adreno 512: Vulkan does not require a
    /// fused `fma`). [`Ops::gemm`](crate::Ops::gemm) accumulates with `fma`, so its results
    /// equal the `mul_add` loop when this is true and the loop `acc = a * b + acc` when it is
    /// false. Measured once by a one-thread kernel, then remembered.
    ///
    /// # Errors
    /// As [`Device::compile`] and [`Device::run`]; [`Error::Unavailable`] if the probe
    /// gives neither the fused nor the unfused result.
    pub fn fused_fma(&self) -> Result<bool> {
        if let Some(&f) = self.fused_fma.get() {
            return Ok(f);
        }
        let k = self.compile(FMA_PROBE, "fma_probe", &[])?;
        let out = self.alloc::<f32>(1)?;
        let x = 1.0 + 2f32.powi(-12);
        let c = -(1.0 + 2f32.powi(-11));
        self.run(&k, [1, 1, 1], &[out.arg(), KernelArg::from(x), KernelArg::from(c)])?;
        let r = out.download()?[0];
        let fused = if r == 2f32.powi(-24) {
            true
        } else if r == 0.0 {
            false
        } else {
            return Err(Error::Unavailable(format!("fma({x}, {x}, {c}) gave {r}: neither one rounding (2^-24) nor two (0)")));
        };
        Ok(*self.fused_fma.get_or_init(|| fused))
    }

    /// A zero-filled buffer of `len` elements.
    ///
    /// # Errors
    /// [`Error::Config`] if `len` is 0 or the buffer exceeds
    /// [`DeviceInfo::max_buffer_bytes`]; [`Error::Vulkan`] if allocation fails.
    pub fn alloc<T: DeviceCopy>(&self, len: usize) -> Result<Buffer<T>> {
        Buffer::new(self, len)
    }

    /// A buffer holding a copy of `data`.
    ///
    /// # Errors
    /// As [`Device::alloc`].
    pub fn upload<T: DeviceCopy>(&self, data: &[T]) -> Result<Buffer<T>> {
        let mut b = Buffer::new(self, data.len())?;
        b.copy_from_host(data)?;
        Ok(b)
    }

    /// Compiles a GLSL compute shader (`#version 450`, entry point `main`) with shaderc
    /// for Vulkan 1.1, after defining the macros `defines` (`#define name value`). `name`
    /// labels errors.
    ///
    /// The shader's interface must be: storage buffers `binding = 0, 1, …` in set 0, each a
    /// block with one runtime array of 32-bit scalars or vectors; at most one push-constant
    /// block of 32-bit scalars. [`Commands::dispatch`] checks arguments against it.
    ///
    /// # Errors
    /// [`Error::Compile`] with the compiler log, or if the interface is unsupported or the
    /// workgroup exceeds the device's limits; [`Error::Unavailable`] without shaderc;
    /// [`Error::Vulkan`] if the driver cannot build the pipeline.
    pub fn compile(&self, source: &str, name: &str, defines: &[(&str, &str)]) -> Result<Kernel> {
        let spirv = compile_glsl(source, name, defines)?;
        let r = &spirv.reflection;
        let info = &self.info;
        let wg = r.workgroup;
        let fail = |log: String| Err(Error::Compile { log: format!("{name}: {log}") });
        if wg.contains(&0) || wg.iter().zip(&info.max_workgroup_size).any(|(s, m)| s > m) || wg.iter().map(|&s| u64::from(s)).product::<u64>() > u64::from(info.max_workgroup_invocations) {
            return fail(format!("workgroup {wg:?} exceeds the device's {:?} / {} invocations", info.max_workgroup_size, info.max_workgroup_invocations));
        }
        if r.shared_bytes > u64::from(info.max_shared_memory) {
            return fail(format!("{} bytes of shared memory exceed the device's {}", r.shared_bytes, info.max_shared_memory));
        }
        if 4 * r.push.len() as u64 > u64::from(info.max_push_constants) {
            return fail(format!("{} bytes of push constants exceed the device's {}", 4 * r.push.len(), info.max_push_constants));
        }
        let pipeline = Pipeline::new(&self.ctx, &spirv)?;
        Ok(Kernel { pipeline: Rc::new(pipeline), reflection: spirv.reflection, name: name.to_string() })
    }

    /// Turns per-dispatch timing on or off for the batches recorded from now on (a diagnostic:
    /// every dispatch is followed by a timestamp, which costs a little time). Read the times
    /// with [`Device::take_profile`].
    ///
    /// # Errors
    /// [`Error::Unavailable`] if the compute queue has no timestamps; [`Error::Vulkan`] from
    /// making the timestamp pool.
    pub fn set_profiling(&self, on: bool) -> Result<()> {
        self.ctx.set_profiling(on)
    }

    /// The times of the dispatches of the profiled batches submitted since the last call, in
    /// order: the kernel's name and the time from the end of the previous dispatch (or the
    /// batch's start) to the end of this one, so barriers and launches are included.
    pub fn take_profile(&self) -> Vec<(String, Duration)> {
        self.ctx.take_profile()
    }

    /// Starts a batch of dispatches.
    ///
    /// # Errors
    /// [`Error::Vulkan`] if the command buffer cannot be allocated or the device was lost.
    pub fn commands(&self) -> Result<Commands> {
        Ok(Commands { device: self.clone(), recorder: Recorder::new(&self.ctx)? })
    }

    /// Runs one dispatch and waits for it; returns its GPU time (see [`Commands::submit`]).
    ///
    /// # Errors
    /// As [`Commands::dispatch`] and [`Commands::submit`].
    pub fn run(&self, kernel: &Kernel, groups: [u32; 3], args: &[KernelArg<'_>]) -> Result<Duration> {
        let mut c = self.commands()?;
        c.dispatch(kernel, groups, args)?;
        c.submit()
    }
}

impl std::fmt::Debug for Device {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Device({}: {})", self.info.index, self.info.name)
    }
}
