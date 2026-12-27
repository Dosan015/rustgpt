//! Raw entry points of the Vulkan loader (`libvulkan.so.1`) and shaderc
//! (`libshaderc_shared.so.1`), loaded at run time with `dlopen`, so the crate builds and its
//! tests run (and skip) on machines without them.
//!
//! The structures follow `vulkan_core.h` (Vulkan-Headers); their sizes were measured with
//! `gcc` from the official header (`sizeof`, `offsetof`) and are pinned by the `const`
//! assertions below. shaderc's signatures follow `libshaderc/include/shaderc/shaderc.h`.
//!
//! Only [`crate::driver`] calls these pointers. This module and `driver` are the only places
//! with `unsafe` code in the crate (SPEC §5g).

use crate::error::{Error, Result};
use std::ffi::{c_char, c_void};
use std::sync::OnceLock;

pub(crate) type VkResult = i32;
/// A dispatchable handle (`VkInstance`, `VkPhysicalDevice`, `VkDevice`, `VkQueue`,
/// `VkCommandBuffer`): a pointer.
pub(crate) type Dispatchable = *mut c_void;
/// A non-dispatchable handle (`VkBuffer`, `VkPipeline`, …): a 64-bit value.
pub(crate) type Handle = u64;
type Alloc = *const c_void; // `const VkAllocationCallbacks*`, always null

pub(crate) const SUCCESS: VkResult = 0;
/// `VK_TIMEOUT`: a wait ran out of time.
pub(crate) const TIMEOUT: VkResult = 2;
/// `VK_NOT_READY`: query results are not yet available.
pub(crate) const NOT_READY: VkResult = 1;
pub(crate) const INCOMPLETE: VkResult = 5;

/// The Vulkan version this crate asks for: 1.1 (SPIR-V 1.3), the newest the phone's Adreno 512 driver offers.
pub(crate) const API_1_1: u32 = (1 << 22) | (1 << 12);

/// `VkStructureType` values.
pub(crate) mod stype {
    pub(crate) const APPLICATION_INFO: u32 = 0;
    pub(crate) const INSTANCE_CREATE_INFO: u32 = 1;
    pub(crate) const DEVICE_QUEUE_CREATE_INFO: u32 = 2;
    pub(crate) const DEVICE_CREATE_INFO: u32 = 3;
    pub(crate) const SUBMIT_INFO: u32 = 4;
    pub(crate) const MEMORY_ALLOCATE_INFO: u32 = 5;
    pub(crate) const FENCE_CREATE_INFO: u32 = 8;
    pub(crate) const QUERY_POOL_CREATE_INFO: u32 = 11;
    pub(crate) const BUFFER_CREATE_INFO: u32 = 12;
    pub(crate) const SHADER_MODULE_CREATE_INFO: u32 = 16;
    pub(crate) const PIPELINE_SHADER_STAGE_CREATE_INFO: u32 = 18;
    pub(crate) const COMPUTE_PIPELINE_CREATE_INFO: u32 = 29;
    pub(crate) const PIPELINE_LAYOUT_CREATE_INFO: u32 = 30;
    pub(crate) const DESCRIPTOR_SET_LAYOUT_CREATE_INFO: u32 = 32;
    pub(crate) const WRITE_DESCRIPTOR_SET: u32 = 35;
    pub(crate) const COMMAND_POOL_CREATE_INFO: u32 = 39;
    pub(crate) const COMMAND_BUFFER_ALLOCATE_INFO: u32 = 40;
    pub(crate) const COMMAND_BUFFER_BEGIN_INFO: u32 = 42;
    pub(crate) const MEMORY_BARRIER: u32 = 46;
    pub(crate) const PHYSICAL_DEVICE_FEATURES_2: u32 = 1_000_059_000;
    pub(crate) const PHYSICAL_DEVICE_PROPERTIES_2: u32 = 1_000_059_001;
    pub(crate) const PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES: u32 = 1_000_280_000;
    pub(crate) const PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_PROPERTIES: u32 = 1_000_280_001;
    pub(crate) const PHYSICAL_DEVICE_SUBGROUP_PROPERTIES: u32 = 1_000_094_000;
}

pub(crate) const QUEUE_COMPUTE: u32 = 0x2;
pub(crate) const MEMORY_DEVICE_LOCAL: u32 = 0x1;
pub(crate) const MEMORY_HOST_VISIBLE: u32 = 0x2;
pub(crate) const MEMORY_HOST_COHERENT: u32 = 0x4;
pub(crate) const MEMORY_HOST_CACHED: u32 = 0x8;
pub(crate) const HEAP_DEVICE_LOCAL: u32 = 0x1;
pub(crate) const BUFFER_USAGE_STORAGE: u32 = 0x20;
pub(crate) const DESCRIPTOR_STORAGE_BUFFER: u32 = 7;
pub(crate) const SHADER_STAGE_COMPUTE: u32 = 0x20;
pub(crate) const PIPELINE_BIND_POINT_COMPUTE: u32 = 1;
pub(crate) const SET_LAYOUT_PUSH_DESCRIPTOR: u32 = 0x1;
pub(crate) const COMMAND_POOL_RESET_BUFFER: u32 = 0x2;
pub(crate) const STAGE_TOP_OF_PIPE: u32 = 0x1;
pub(crate) const STAGE_COMPUTE: u32 = 0x800;
pub(crate) const STAGE_BOTTOM_OF_PIPE: u32 = 0x2000;
pub(crate) const STAGE_HOST: u32 = 0x4000;
pub(crate) const ACCESS_SHADER_READ: u32 = 0x20;
pub(crate) const ACCESS_SHADER_WRITE: u32 = 0x40;
pub(crate) const ACCESS_HOST_READ: u32 = 0x2000;
pub(crate) const QUERY_TYPE_TIMESTAMP: u32 = 2;
pub(crate) const QUERY_RESULT_64: u32 = 0x1;
pub(crate) const PUSH_DESCRIPTOR_EXTENSION: &str = "VK_KHR_push_descriptor";
pub(crate) const INTEGER_DOT_PRODUCT_EXTENSION: &str = "VK_KHR_shader_integer_dot_product";
/// Index of `integerDotProduct4x8BitPackedSignedAccelerated` among the 30 `VkBool32`s of
/// `VkPhysicalDeviceShaderIntegerDotProductProperties`.
pub(crate) const DOT_4X8_PACKED_SIGNED_ACCELERATED: usize = 4;
/// `VkPhysicalDeviceFeatures` is 55 `VkBool32`s; `robustBufferAccess` is the first.
pub(crate) const FEATURE_COUNT: usize = 55;
/// Index of `shaderFloat64` in `VkPhysicalDeviceFeatures`.
pub(crate) const FEATURE_SHADER_FLOAT64: usize = 39;

/// The name of a `VkResult`.
pub(crate) fn result_name(code: VkResult) -> &'static str {
    match code {
        0 => "VK_SUCCESS",
        1 => "VK_NOT_READY",
        2 => "VK_TIMEOUT",
        5 => "VK_INCOMPLETE",
        -1 => "VK_ERROR_OUT_OF_HOST_MEMORY",
        -2 => "VK_ERROR_OUT_OF_DEVICE_MEMORY",
        -3 => "VK_ERROR_INITIALIZATION_FAILED",
        -4 => "VK_ERROR_DEVICE_LOST",
        -5 => "VK_ERROR_MEMORY_MAP_FAILED",
        -6 => "VK_ERROR_LAYER_NOT_PRESENT",
        -7 => "VK_ERROR_EXTENSION_NOT_PRESENT",
        -8 => "VK_ERROR_FEATURE_NOT_PRESENT",
        -9 => "VK_ERROR_INCOMPATIBLE_DRIVER",
        -10 => "VK_ERROR_TOO_MANY_OBJECTS",
        -11 => "VK_ERROR_FORMAT_NOT_SUPPORTED",
        -13 => "VK_ERROR_UNKNOWN",
        _ => "unknown VkResult",
    }
}

#[repr(C)]
pub(crate) struct ApplicationInfo {
    pub(crate) s_type: u32,
    pub(crate) next: *const c_void,
    pub(crate) application_name: *const c_char,
    pub(crate) application_version: u32,
    pub(crate) engine_name: *const c_char,
    pub(crate) engine_version: u32,
    pub(crate) api_version: u32,
}

#[repr(C)]
pub(crate) struct InstanceCreateInfo {
    pub(crate) s_type: u32,
    pub(crate) next: *const c_void,
    pub(crate) flags: u32,
    pub(crate) application_info: *const ApplicationInfo,
    pub(crate) layer_count: u32,
    pub(crate) layers: *const *const c_char,
    pub(crate) extension_count: u32,
    pub(crate) extensions: *const *const c_char,
}

#[repr(C)]
pub(crate) struct DeviceQueueCreateInfo {
    pub(crate) s_type: u32,
    pub(crate) next: *const c_void,
    pub(crate) flags: u32,
    pub(crate) family: u32,
    pub(crate) count: u32,
    pub(crate) priorities: *const f32,
}

#[repr(C)]
pub(crate) struct DeviceCreateInfo {
    pub(crate) s_type: u32,
    pub(crate) next: *const c_void,
    pub(crate) flags: u32,
    pub(crate) queue_count: u32,
    pub(crate) queues: *const DeviceQueueCreateInfo,
    pub(crate) layer_count: u32,
    pub(crate) layers: *const *const c_char,
    pub(crate) extension_count: u32,
    pub(crate) extensions: *const *const c_char,
    pub(crate) features: *const [u32; FEATURE_COUNT],
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct QueueFamilyProperties {
    pub(crate) flags: u32,
    pub(crate) count: u32,
    pub(crate) timestamp_valid_bits: u32,
    pub(crate) granularity: [u32; 3],
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct MemoryType {
    pub(crate) flags: u32,
    pub(crate) heap: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct MemoryHeap {
    pub(crate) size: u64,
    pub(crate) flags: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct MemoryProperties {
    pub(crate) type_count: u32,
    pub(crate) types: [MemoryType; 32],
    pub(crate) heap_count: u32,
    pub(crate) heaps: [MemoryHeap; 16],
}

/// `VkPhysicalDeviceProperties`. `limits` (`VkPhysicalDeviceLimits`, 504 bytes) is kept as
/// raw words and read at the header's offsets ([`limits`]).
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct PhysicalDeviceProperties {
    pub(crate) api_version: u32,
    pub(crate) driver_version: u32,
    pub(crate) vendor_id: u32,
    pub(crate) device_id: u32,
    pub(crate) device_type: u32,
    pub(crate) device_name: [c_char; 256],
    pub(crate) pipeline_cache_uuid: [u8; 16],
    pub(crate) limits: [u64; 63],
    pub(crate) sparse: [u32; 5],
}

/// Byte offsets of the `VkPhysicalDeviceLimits` fields this crate reads.
pub(crate) mod limits {
    pub(crate) const MAX_STORAGE_BUFFER_RANGE: usize = 28;
    pub(crate) const MAX_PUSH_CONSTANTS_SIZE: usize = 32;
    pub(crate) const MAX_COMPUTE_SHARED_MEMORY_SIZE: usize = 216;
    pub(crate) const MAX_COMPUTE_WORK_GROUP_COUNT: usize = 220;
    pub(crate) const MAX_COMPUTE_WORK_GROUP_INVOCATIONS: usize = 232;
    pub(crate) const MAX_COMPUTE_WORK_GROUP_SIZE: usize = 236;
    pub(crate) const TIMESTAMP_PERIOD: usize = 424;
}

#[repr(C)]
pub(crate) struct PhysicalDeviceProperties2 {
    pub(crate) s_type: u32,
    pub(crate) next: *mut c_void,
    pub(crate) properties: PhysicalDeviceProperties,
}

/// `VkPhysicalDeviceFeatures2`.
#[repr(C)]
pub(crate) struct PhysicalDeviceFeatures2 {
    pub(crate) s_type: u32,
    pub(crate) next: *mut c_void,
    pub(crate) features: [u32; FEATURE_COUNT],
}

/// `VkPhysicalDeviceShaderIntegerDotProductFeatures` (`VK_KHR_shader_integer_dot_product`).
#[repr(C)]
pub(crate) struct PhysicalDeviceShaderIntegerDotProductFeatures {
    pub(crate) s_type: u32,
    pub(crate) next: *mut c_void,
    pub(crate) shader_integer_dot_product: u32,
}

/// `VkPhysicalDeviceShaderIntegerDotProductProperties`: 30 `VkBool32`s, "accelerated" flags.
#[repr(C)]
pub(crate) struct PhysicalDeviceShaderIntegerDotProductProperties {
    pub(crate) s_type: u32,
    pub(crate) next: *mut c_void,
    pub(crate) accelerated: [u32; 30],
}

#[repr(C)]
pub(crate) struct PhysicalDeviceSubgroupProperties {
    pub(crate) s_type: u32,
    pub(crate) next: *mut c_void,
    pub(crate) subgroup_size: u32,
    pub(crate) supported_stages: u32,
    pub(crate) supported_operations: u32,
    pub(crate) quad_operations_in_all_stages: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct ExtensionProperties {
    pub(crate) name: [c_char; 256],
    pub(crate) spec_version: u32,
}

#[repr(C)]
pub(crate) struct BufferCreateInfo {
    pub(crate) s_type: u32,
    pub(crate) next: *const c_void,
    pub(crate) flags: u32,
    pub(crate) size: u64,
    pub(crate) usage: u32,
    pub(crate) sharing_mode: u32,
    pub(crate) family_count: u32,
    pub(crate) families: *const u32,
}

#[repr(C)]
#[derive(Default)]
pub(crate) struct MemoryRequirements {
    pub(crate) size: u64,
    pub(crate) alignment: u64,
    pub(crate) type_bits: u32,
}

#[repr(C)]
pub(crate) struct MemoryAllocateInfo {
    pub(crate) s_type: u32,
    pub(crate) next: *const c_void,
    pub(crate) size: u64,
    pub(crate) type_index: u32,
}

#[repr(C)]
pub(crate) struct ShaderModuleCreateInfo {
    pub(crate) s_type: u32,
    pub(crate) next: *const c_void,
    pub(crate) flags: u32,
    pub(crate) code_size: usize,
    pub(crate) code: *const u32,
}

#[repr(C)]
pub(crate) struct DescriptorSetLayoutBinding {
    pub(crate) binding: u32,
    pub(crate) descriptor_type: u32,
    pub(crate) count: u32,
    pub(crate) stages: u32,
    pub(crate) immutable_samplers: *const c_void,
}

#[repr(C)]
pub(crate) struct DescriptorSetLayoutCreateInfo {
    pub(crate) s_type: u32,
    pub(crate) next: *const c_void,
    pub(crate) flags: u32,
    pub(crate) binding_count: u32,
    pub(crate) bindings: *const DescriptorSetLayoutBinding,
}

#[repr(C)]
pub(crate) struct PushConstantRange {
    pub(crate) stages: u32,
    pub(crate) offset: u32,
    pub(crate) size: u32,
}

#[repr(C)]
pub(crate) struct PipelineLayoutCreateInfo {
    pub(crate) s_type: u32,
    pub(crate) next: *const c_void,
    pub(crate) flags: u32,
    pub(crate) set_layout_count: u32,
    pub(crate) set_layouts: *const Handle,
    pub(crate) push_range_count: u32,
    pub(crate) push_ranges: *const PushConstantRange,
}

#[repr(C)]
pub(crate) struct PipelineShaderStageCreateInfo {
    pub(crate) s_type: u32,
    pub(crate) next: *const c_void,
    pub(crate) flags: u32,
    pub(crate) stage: u32,
    pub(crate) module: Handle,
    pub(crate) name: *const c_char,
    pub(crate) specialization: *const c_void,
}

#[repr(C)]
pub(crate) struct ComputePipelineCreateInfo {
    pub(crate) s_type: u32,
    pub(crate) next: *const c_void,
    pub(crate) flags: u32,
    pub(crate) stage: PipelineShaderStageCreateInfo,
    pub(crate) layout: Handle,
    pub(crate) base_pipeline: Handle,
    pub(crate) base_pipeline_index: i32,
}

#[repr(C)]
pub(crate) struct DescriptorBufferInfo {
    pub(crate) buffer: Handle,
    pub(crate) offset: u64,
    pub(crate) range: u64,
}

#[repr(C)]
pub(crate) struct WriteDescriptorSet {
    pub(crate) s_type: u32,
    pub(crate) next: *const c_void,
    pub(crate) set: Handle,
    pub(crate) binding: u32,
    pub(crate) array_element: u32,
    pub(crate) count: u32,
    pub(crate) descriptor_type: u32,
    pub(crate) image_info: *const c_void,
    pub(crate) buffer_info: *const DescriptorBufferInfo,
    pub(crate) texel_buffer_view: *const c_void,
}

#[repr(C)]
pub(crate) struct CommandPoolCreateInfo {
    pub(crate) s_type: u32,
    pub(crate) next: *const c_void,
    pub(crate) flags: u32,
    pub(crate) family: u32,
}

#[repr(C)]
pub(crate) struct CommandBufferAllocateInfo {
    pub(crate) s_type: u32,
    pub(crate) next: *const c_void,
    pub(crate) pool: Handle,
    pub(crate) level: u32,
    pub(crate) count: u32,
}

#[repr(C)]
pub(crate) struct CommandBufferBeginInfo {
    pub(crate) s_type: u32,
    pub(crate) next: *const c_void,
    pub(crate) flags: u32,
    pub(crate) inheritance: *const c_void,
}

#[repr(C)]
pub(crate) struct MemoryBarrier {
    pub(crate) s_type: u32,
    pub(crate) next: *const c_void,
    pub(crate) src_access: u32,
    pub(crate) dst_access: u32,
}

#[repr(C)]
pub(crate) struct FenceCreateInfo {
    pub(crate) s_type: u32,
    pub(crate) next: *const c_void,
    pub(crate) flags: u32,
}

#[repr(C)]
pub(crate) struct QueryPoolCreateInfo {
    pub(crate) s_type: u32,
    pub(crate) next: *const c_void,
    pub(crate) flags: u32,
    pub(crate) query_type: u32,
    pub(crate) count: u32,
    pub(crate) statistics: u32,
}

#[repr(C)]
pub(crate) struct SubmitInfo {
    pub(crate) s_type: u32,
    pub(crate) next: *const c_void,
    pub(crate) wait_count: u32,
    pub(crate) waits: *const Handle,
    pub(crate) wait_stages: *const u32,
    pub(crate) command_buffer_count: u32,
    pub(crate) command_buffers: *const Dispatchable,
    pub(crate) signal_count: u32,
    pub(crate) signals: *const Handle,
}

// Sizes from `vulkan_core.h` on x86_64 and aarch64 (LP64), measured with gcc.
const _: () = {
    assert!(size_of::<ApplicationInfo>() == 48);
    assert!(size_of::<InstanceCreateInfo>() == 64);
    assert!(size_of::<DeviceQueueCreateInfo>() == 40);
    assert!(size_of::<DeviceCreateInfo>() == 72);
    assert!(size_of::<QueueFamilyProperties>() == 24);
    assert!(size_of::<MemoryType>() == 8);
    assert!(size_of::<MemoryHeap>() == 16);
    assert!(size_of::<MemoryProperties>() == 520);
    assert!(size_of::<PhysicalDeviceProperties>() == 824);
    assert!(std::mem::offset_of!(PhysicalDeviceProperties, device_name) == 20);
    assert!(std::mem::offset_of!(PhysicalDeviceProperties, limits) == 296);
    assert!(size_of::<PhysicalDeviceProperties2>() == 840);
    assert!(size_of::<PhysicalDeviceSubgroupProperties>() == 32);
    assert!(size_of::<PhysicalDeviceFeatures2>() == 240 && std::mem::offset_of!(PhysicalDeviceFeatures2, features) == 16);
    assert!(size_of::<PhysicalDeviceShaderIntegerDotProductFeatures>() == 24 && std::mem::offset_of!(PhysicalDeviceShaderIntegerDotProductFeatures, shader_integer_dot_product) == 16);
    assert!(size_of::<PhysicalDeviceShaderIntegerDotProductProperties>() == 136 && std::mem::offset_of!(PhysicalDeviceShaderIntegerDotProductProperties, accelerated) + 4 * DOT_4X8_PACKED_SIGNED_ACCELERATED == 32);
    assert!(size_of::<ExtensionProperties>() == 260);
    assert!(size_of::<BufferCreateInfo>() == 56);
    assert!(size_of::<MemoryRequirements>() == 24);
    assert!(size_of::<MemoryAllocateInfo>() == 32);
    assert!(size_of::<ShaderModuleCreateInfo>() == 40);
    assert!(size_of::<DescriptorSetLayoutBinding>() == 24);
    assert!(size_of::<DescriptorSetLayoutCreateInfo>() == 32);
    assert!(size_of::<PushConstantRange>() == 12);
    assert!(size_of::<PipelineLayoutCreateInfo>() == 48);
    assert!(size_of::<PipelineShaderStageCreateInfo>() == 48);
    assert!(size_of::<ComputePipelineCreateInfo>() == 96);
    assert!(size_of::<DescriptorBufferInfo>() == 24);
    assert!(size_of::<WriteDescriptorSet>() == 64);
    assert!(size_of::<CommandPoolCreateInfo>() == 24);
    assert!(size_of::<CommandBufferAllocateInfo>() == 32);
    assert!(size_of::<CommandBufferBeginInfo>() == 32);
    assert!(size_of::<MemoryBarrier>() == 24);
    assert!(size_of::<FenceCreateInfo>() == 24);
    assert!(size_of::<QueryPoolCreateInfo>() == 32);
    assert!(size_of::<SubmitInfo>() == 72);
};

type GetInstanceProcAddr = unsafe extern "C" fn(Dispatchable, *const c_char) -> *mut c_void;

/// The loader's global entry points.
pub(crate) struct Loader {
    pub(crate) get_instance_proc_addr: GetInstanceProcAddr,
    pub(crate) create_instance: unsafe extern "C" fn(*const InstanceCreateInfo, Alloc, *mut Dispatchable) -> VkResult,
}

/// Declares a table of Vulkan functions and its loader. `$get` is called with the handle
/// and each function's NUL-terminated name.
macro_rules! vulkan_functions {
    ($table:ident, $($field:ident = $name:literal : fn($($arg:ty),*) $(-> $ret:ty)?;)*) => {
        pub(crate) struct $table {
            $(pub(crate) $field: unsafe extern "C" fn($($arg),*) $(-> $ret)?,)*
        }

        impl $table {
            /// Loads every function through `get`, which returns null for a missing one.
            pub(crate) fn load(mut get: impl FnMut(&std::ffi::CStr) -> *mut c_void) -> Result<Self> {
                Ok(Self {
                    $($field: {
                        let name = std::ffi::CStr::from_bytes_with_nul(concat!($name, "\0").as_bytes()).expect("NUL-terminated");
                        let p = get(name);
                        if p.is_null() {
                            return Err(Error::Unavailable(format!("the Vulkan driver has no {}", $name)));
                        }
                        // SAFETY: `p` is the non-null address the loader returned for this
                        // name; the field's type is the function's signature in
                        // `vulkan_core.h`.
                        unsafe { as_fn(p) }
                    },)*
                })
            }
        }
    };
}

vulkan_functions! {
    InstanceFns,
    destroy_instance = "vkDestroyInstance": fn(Dispatchable, Alloc);
    enumerate_physical_devices = "vkEnumeratePhysicalDevices": fn(Dispatchable, *mut u32, *mut Dispatchable) -> VkResult;
    get_physical_device_properties2 = "vkGetPhysicalDeviceProperties2": fn(Dispatchable, *mut PhysicalDeviceProperties2);
    get_queue_family_properties = "vkGetPhysicalDeviceQueueFamilyProperties": fn(Dispatchable, *mut u32, *mut QueueFamilyProperties);
    get_memory_properties = "vkGetPhysicalDeviceMemoryProperties": fn(Dispatchable, *mut MemoryProperties);
    get_features = "vkGetPhysicalDeviceFeatures": fn(Dispatchable, *mut [u32; FEATURE_COUNT]);
    get_features2 = "vkGetPhysicalDeviceFeatures2": fn(Dispatchable, *mut PhysicalDeviceFeatures2);
    enumerate_device_extensions = "vkEnumerateDeviceExtensionProperties": fn(Dispatchable, *const c_char, *mut u32, *mut ExtensionProperties) -> VkResult;
    create_device = "vkCreateDevice": fn(Dispatchable, *const DeviceCreateInfo, Alloc, *mut Dispatchable) -> VkResult;
    get_device_proc_addr = "vkGetDeviceProcAddr": fn(Dispatchable, *const c_char) -> *mut c_void;
}

vulkan_functions! {
    DeviceFns,
    destroy_device = "vkDestroyDevice": fn(Dispatchable, Alloc);
    device_wait_idle = "vkDeviceWaitIdle": fn(Dispatchable) -> VkResult;
    get_device_queue = "vkGetDeviceQueue": fn(Dispatchable, u32, u32, *mut Dispatchable);
    create_buffer = "vkCreateBuffer": fn(Dispatchable, *const BufferCreateInfo, Alloc, *mut Handle) -> VkResult;
    destroy_buffer = "vkDestroyBuffer": fn(Dispatchable, Handle, Alloc);
    get_buffer_memory_requirements = "vkGetBufferMemoryRequirements": fn(Dispatchable, Handle, *mut MemoryRequirements);
    allocate_memory = "vkAllocateMemory": fn(Dispatchable, *const MemoryAllocateInfo, Alloc, *mut Handle) -> VkResult;
    free_memory = "vkFreeMemory": fn(Dispatchable, Handle, Alloc);
    bind_buffer_memory = "vkBindBufferMemory": fn(Dispatchable, Handle, Handle, u64) -> VkResult;
    map_memory = "vkMapMemory": fn(Dispatchable, Handle, u64, u64, u32, *mut *mut c_void) -> VkResult;
    create_shader_module = "vkCreateShaderModule": fn(Dispatchable, *const ShaderModuleCreateInfo, Alloc, *mut Handle) -> VkResult;
    destroy_shader_module = "vkDestroyShaderModule": fn(Dispatchable, Handle, Alloc);
    create_descriptor_set_layout = "vkCreateDescriptorSetLayout": fn(Dispatchable, *const DescriptorSetLayoutCreateInfo, Alloc, *mut Handle) -> VkResult;
    destroy_descriptor_set_layout = "vkDestroyDescriptorSetLayout": fn(Dispatchable, Handle, Alloc);
    create_pipeline_layout = "vkCreatePipelineLayout": fn(Dispatchable, *const PipelineLayoutCreateInfo, Alloc, *mut Handle) -> VkResult;
    destroy_pipeline_layout = "vkDestroyPipelineLayout": fn(Dispatchable, Handle, Alloc);
    create_compute_pipelines = "vkCreateComputePipelines": fn(Dispatchable, Handle, u32, *const ComputePipelineCreateInfo, Alloc, *mut Handle) -> VkResult;
    destroy_pipeline = "vkDestroyPipeline": fn(Dispatchable, Handle, Alloc);
    create_command_pool = "vkCreateCommandPool": fn(Dispatchable, *const CommandPoolCreateInfo, Alloc, *mut Handle) -> VkResult;
    destroy_command_pool = "vkDestroyCommandPool": fn(Dispatchable, Handle, Alloc);
    allocate_command_buffers = "vkAllocateCommandBuffers": fn(Dispatchable, *const CommandBufferAllocateInfo, *mut Dispatchable) -> VkResult;
    free_command_buffers = "vkFreeCommandBuffers": fn(Dispatchable, Handle, u32, *const Dispatchable);
    begin_command_buffer = "vkBeginCommandBuffer": fn(Dispatchable, *const CommandBufferBeginInfo) -> VkResult;
    end_command_buffer = "vkEndCommandBuffer": fn(Dispatchable) -> VkResult;
    cmd_bind_pipeline = "vkCmdBindPipeline": fn(Dispatchable, u32, Handle);
    cmd_push_descriptor_set = "vkCmdPushDescriptorSetKHR": fn(Dispatchable, u32, Handle, u32, u32, *const WriteDescriptorSet);
    cmd_push_constants = "vkCmdPushConstants": fn(Dispatchable, Handle, u32, u32, u32, *const c_void);
    cmd_dispatch = "vkCmdDispatch": fn(Dispatchable, u32, u32, u32);
    cmd_pipeline_barrier = "vkCmdPipelineBarrier": fn(Dispatchable, u32, u32, u32, u32, *const MemoryBarrier, u32, *const c_void, u32, *const c_void);
    cmd_reset_query_pool = "vkCmdResetQueryPool": fn(Dispatchable, Handle, u32, u32);
    cmd_write_timestamp = "vkCmdWriteTimestamp": fn(Dispatchable, u32, Handle, u32);
    create_fence = "vkCreateFence": fn(Dispatchable, *const FenceCreateInfo, Alloc, *mut Handle) -> VkResult;
    destroy_fence = "vkDestroyFence": fn(Dispatchable, Handle, Alloc);
    reset_fences = "vkResetFences": fn(Dispatchable, u32, *const Handle) -> VkResult;
    wait_for_fences = "vkWaitForFences": fn(Dispatchable, u32, *const Handle, u32, u64) -> VkResult;
    queue_submit = "vkQueueSubmit": fn(Dispatchable, u32, *const SubmitInfo, Handle) -> VkResult;
    create_query_pool = "vkCreateQueryPool": fn(Dispatchable, *const QueryPoolCreateInfo, Alloc, *mut Handle) -> VkResult;
    destroy_query_pool = "vkDestroyQueryPool": fn(Dispatchable, Handle, Alloc);
    get_query_pool_results = "vkGetQueryPoolResults": fn(Dispatchable, Handle, u32, u32, usize, *mut c_void, u64, u32) -> VkResult;
}

/// shaderc's opaque handles.
pub(crate) type ShadercCompiler = *mut c_void;
pub(crate) type ShadercOptions = *mut c_void;
pub(crate) type ShadercResult = *mut c_void;

/// `shaderc_compute_shader`.
pub(crate) const SHADERC_COMPUTE: i32 = 2;
/// `shaderc_optimization_level_performance`.
pub(crate) const SHADERC_OPTIMIZE_PERFORMANCE: i32 = 2;
/// `shaderc_target_env_vulkan`.
pub(crate) const SHADERC_TARGET_VULKAN: i32 = 0;
/// `shaderc_compilation_status_success`.
pub(crate) const SHADERC_SUCCESS: i32 = 0;

/// The shaderc functions this crate uses.
pub(crate) struct Shaderc {
    pub(crate) compiler_initialize: unsafe extern "C" fn() -> ShadercCompiler,
    pub(crate) compiler_release: unsafe extern "C" fn(ShadercCompiler),
    pub(crate) options_initialize: unsafe extern "C" fn() -> ShadercOptions,
    pub(crate) options_release: unsafe extern "C" fn(ShadercOptions),
    pub(crate) options_add_macro: unsafe extern "C" fn(ShadercOptions, *const c_char, usize, *const c_char, usize),
    pub(crate) options_set_optimization: unsafe extern "C" fn(ShadercOptions, i32),
    pub(crate) options_set_target_env: unsafe extern "C" fn(ShadercOptions, i32, u32),
    #[allow(clippy::type_complexity)]
    pub(crate) compile_into_spv: unsafe extern "C" fn(ShadercCompiler, *const c_char, usize, i32, *const c_char, *const c_char, ShadercOptions) -> ShadercResult,
    pub(crate) result_release: unsafe extern "C" fn(ShadercResult),
    pub(crate) result_get_length: unsafe extern "C" fn(ShadercResult) -> usize,
    pub(crate) result_get_status: unsafe extern "C" fn(ShadercResult) -> i32,
    pub(crate) result_get_bytes: unsafe extern "C" fn(ShadercResult) -> *const c_char,
    pub(crate) result_get_error_message: unsafe extern "C" fn(ShadercResult) -> *const c_char,
}

/// The Vulkan loader, opened on first use.
pub(crate) fn loader() -> Result<&'static Loader> {
    static LOADER: OnceLock<Result<Loader>> = OnceLock::new();
    LOADER.get_or_init(load_loader).as_ref().map_err(Clone::clone)
}

/// shaderc, opened on first use.
pub(crate) fn shaderc() -> Result<&'static Shaderc> {
    static SHADERC: OnceLock<Result<Shaderc>> = OnceLock::new();
    SHADERC.get_or_init(load_shaderc).as_ref().map_err(Clone::clone)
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
    ($lib:expr, $name:literal) => {{
        let p = $lib.symbol($name)?;
        // SAFETY: `p` is the non-null address of the exported C function of this name; the
        // field's type is its signature in `vulkan_core.h` / `shaderc.h`.
        unsafe { as_fn(p) }
    }};
}

fn load_loader() -> Result<Loader> {
    let mut names = Vec::new();
    if let Ok(path) = std::env::var("RUST_VULKAN_LIBRARY") {
        names.push(path);
    }
    names.extend(["libvulkan.so.1", "libvulkan.so"].map(String::from));
    let lib = dl::Library::open(&names)?;
    let get_instance_proc_addr: GetInstanceProcAddr = sym!(lib, "vkGetInstanceProcAddr");
    // SAFETY: a null instance is how global commands are looked up; the name is
    // NUL-terminated.
    let p = unsafe { get_instance_proc_addr(std::ptr::null_mut(), c"vkCreateInstance".as_ptr()) };
    if p.is_null() {
        return Err(Error::Unavailable("the Vulkan loader has no vkCreateInstance".into()));
    }
    // SAFETY: `p` is `vkCreateInstance`, whose signature is the field's type.
    let create_instance = unsafe { as_fn(p) };
    Ok(Loader { get_instance_proc_addr, create_instance })
}

fn load_shaderc() -> Result<Shaderc> {
    let mut names = Vec::new();
    if let Ok(path) = std::env::var("RUST_VULKAN_SHADERC") {
        names.push(path);
    }
    names.extend(["libshaderc_shared.so.1", "libshaderc_shared.so", "libshaderc.so"].map(String::from));
    let lib = dl::Library::open(&names)?;
    Ok(Shaderc {
        compiler_initialize: sym!(lib, "shaderc_compiler_initialize"),
        compiler_release: sym!(lib, "shaderc_compiler_release"),
        options_initialize: sym!(lib, "shaderc_compile_options_initialize"),
        options_release: sym!(lib, "shaderc_compile_options_release"),
        options_add_macro: sym!(lib, "shaderc_compile_options_add_macro_definition"),
        options_set_optimization: sym!(lib, "shaderc_compile_options_set_optimization_level"),
        options_set_target_env: sym!(lib, "shaderc_compile_options_set_target_env"),
        compile_into_spv: sym!(lib, "shaderc_compile_into_spv"),
        result_release: sym!(lib, "shaderc_result_release"),
        result_get_length: sym!(lib, "shaderc_result_get_length"),
        result_get_status: sym!(lib, "shaderc_result_get_compilation_status"),
        result_get_bytes: sym!(lib, "shaderc_result_get_bytes"),
        result_get_error_message: sym!(lib, "shaderc_result_get_error_message"),
    })
}

#[cfg(any(target_os = "linux", target_os = "android"))]
mod dl {
    use crate::error::{Error, Result};
    use std::ffi::{c_char, c_int, c_void, CStr, CString};

    const RTLD_NOW: c_int = 2;

    #[cfg_attr(target_os = "android", link(name = "dl"))]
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
                // initialisers; the libraries opened here are the system's Vulkan loader
                // and shaderc.
                let handle = unsafe { dlopen(c.as_ptr(), RTLD_NOW) };
                if handle.is_null() {
                    errors.push(last_error());
                } else {
                    return Ok(Self { handle, name: name.clone() });
                }
            }
            Err(Error::Unavailable(errors.join("; ")))
        }

        /// The address of `name` in the library.
        pub(super) fn symbol(&self, name: &str) -> Result<*mut c_void> {
            let c = CString::new(name).expect("symbol names have no NUL");
            // SAFETY: `handle` came from a successful `dlopen` and is never closed; `c` is
            // NUL-terminated.
            let p = unsafe { dlsym(self.handle, c.as_ptr()) };
            if p.is_null() {
                return Err(Error::Unavailable(format!("{} has no {name}", self.name)));
            }
            Ok(p)
        }
    }
}

#[cfg(not(any(target_os = "linux", target_os = "android")))]
mod dl {
    use crate::error::{Error, Result};
    use std::ffi::c_void;

    pub(super) struct Library;

    impl Library {
        pub(super) fn open(_names: &[String]) -> Result<Self> {
            Err(Error::Unavailable("rust-vulkan is only supported on Linux and Android".into()))
        }

        pub(super) fn symbol(&self, _name: &str) -> Result<*mut c_void> {
            Err(Error::Unavailable("rust-vulkan is only supported on Linux and Android".into()))
        }
    }
}
