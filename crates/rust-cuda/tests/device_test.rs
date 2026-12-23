//! Device, buffers, compilation and launches. Without CUDA every test prints "skipped" and
//! passes, unless `RUST_CUDA_REQUIRED=1` is set (then unavailability fails).

use rust_cuda::{Device, Error, KernelArg, LaunchConfig};

fn device() -> Option<Device> {
    match Device::new(0) {
        Ok(d) => Some(d),
        Err(Error::Unavailable(msg)) if std::env::var("RUST_CUDA_REQUIRED").as_deref() != Ok("1") => {
            eprintln!("skipped: {msg}");
            None
        }
        Err(e) => panic!("{e}"),
    }
}

const ADD: &str = r#"
extern "C" __global__ void add(const float* a, const float* b, float* c, unsigned n) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) c[i] = a[i] + b[i];
}
"#;

#[test]
fn info_is_sane() {
    let Some(dev) = device() else { return };
    let info = dev.info();
    assert!(!info.name.is_empty());
    assert!(info.compute_capability.0 >= 5, "{:?}", info.compute_capability);
    assert!(info.total_memory > 1 << 28);
    assert!(info.multiprocessors > 0);
    assert!(info.max_threads_per_block >= 512);
    assert!(info.max_shared_per_block >= 48 * 1024);
    assert!(info.max_shared_per_block_optin >= info.max_shared_per_block);
    assert_eq!(info.warp_size, 32);
    assert!(info.arch_option().starts_with("--gpu-architecture=sm_"));
    assert!(Device::count().unwrap() >= 1);
    assert!(Device::driver_version().unwrap() >= 12040);
    let (major, _) = Device::nvrtc_version().unwrap();
    assert!(major >= 12);
    let (free, total) = dev.memory_info().unwrap();
    assert!(free <= total && total == info.total_memory, "{free} {total} {}", info.total_memory);
    assert!(format!("{dev:?}").contains(&info.name));
}

#[test]
fn unknown_device_is_a_config_error() {
    let Some(_dev) = device() else { return };
    let n = Device::count().unwrap();
    assert!(matches!(Device::new(n), Err(Error::Config(_))));
}

#[test]
fn round_trips_every_type() {
    let Some(dev) = device() else { return };
    let f: Vec<f32> = (0..1001).map(|i| i as f32 * 0.37 - 100.0).collect();
    assert_eq!(dev.upload(&f).unwrap().download().unwrap(), f);
    let d: Vec<f64> = (0..33).map(|i| (i as f64).sin()).collect();
    assert_eq!(dev.upload(&d).unwrap().download().unwrap(), d);
    let b: Vec<u8> = (0..1003).map(|i| (i * 7) as u8).collect();
    assert_eq!(dev.upload(&b).unwrap().download().unwrap(), b);
    let h: Vec<u16> = (0..5).map(|i| i * 4000).collect();
    assert_eq!(dev.upload(&h).unwrap().download().unwrap(), h);
    let i: Vec<i32> = vec![-1, i32::MIN, i32::MAX];
    assert_eq!(dev.upload(&i).unwrap().download().unwrap(), i);
    let u: Vec<u64> = vec![u64::MAX, 1];
    assert_eq!(dev.upload(&u).unwrap().download().unwrap(), u);
    let z = dev.alloc::<i64>(17).unwrap();
    assert_eq!(z.len(), 17);
    assert!(!z.is_empty());
    assert_eq!(z.download().unwrap(), vec![0i64; 17]);
    assert_eq!(format!("{z:?}"), "DeviceBuffer<i64>[17]");
}

#[test]
fn empty_buffers_are_rejected() {
    let Some(dev) = device() else { return };
    assert!(matches!(dev.alloc::<f32>(0), Err(Error::Config(_))));
    assert!(matches!(dev.upload::<f32>(&[]), Err(Error::Config(_))));
    assert!(matches!(dev.alloc::<f64>(usize::MAX / 4), Err(Error::Config(_))));
}

#[test]
fn too_large_allocation_is_a_driver_error() {
    let Some(dev) = device() else { return };
    let too_much = dev.info().total_memory * 2;
    assert!(matches!(dev.alloc::<u8>(too_much), Err(Error::Driver { call: "cuMemAlloc_v2", .. })));
    // The device stays usable.
    assert_eq!(dev.upload(&[1u8, 2]).unwrap().download().unwrap(), [1, 2]);
}

#[test]
fn copies_check_lengths() {
    let Some(dev) = device() else { return };
    let mut a = dev.upload(&[1.0f32, 2.0, 3.0]).unwrap();
    let b = dev.upload(&[4.0f32, 5.0]).unwrap();
    assert!(matches!(a.copy_from_host(&[1.0]), Err(Error::Config(_))));
    assert!(matches!(a.copy_to_host(&mut [0.0; 4]), Err(Error::Config(_))));
    assert!(matches!(a.copy_from(&b), Err(Error::Config(_))));
    a.copy_from_host(&[7.0, 8.0, 9.0]).unwrap();
    let mut out = [0.0f32; 3];
    a.copy_to_host(&mut out).unwrap();
    assert_eq!(out, [7.0, 8.0, 9.0]);
}

#[test]
fn device_copy_and_zero() {
    let Some(dev) = device() else { return };
    let src = dev.upload(&[1u32, 2, 3, 4]).unwrap();
    let mut dst = dev.alloc::<u32>(4).unwrap();
    dst.copy_from(&src).unwrap();
    assert_eq!(dst.download().unwrap(), [1, 2, 3, 4]);
    dst.zero().unwrap();
    assert_eq!(dst.download().unwrap(), [0; 4]);
    assert_eq!(src.download().unwrap(), [1, 2, 3, 4]);
    assert!(src.is_on(&dev));
}

#[test]
fn vector_add_matches_the_cpu() {
    let Some(dev) = device() else { return };
    let module = dev.compile(ADD, "add.cu", &[]).unwrap();
    assert!(module.is_on(&dev));
    let kernel = module.kernel("add").unwrap();
    assert_eq!(kernel.name(), "add");
    assert_eq!(kernel.param_sizes(), [8, 8, 8, 4]);
    let n = 1_000_003;
    let a: Vec<f32> = (0..n).map(|i| (i as f32).sqrt()).collect();
    let b: Vec<f32> = (0..n).map(|i| 1.0 / (i as f32 + 1.0)).collect();
    let (da, db) = (dev.upload(&a).unwrap(), dev.upload(&b).unwrap());
    let dc = dev.alloc::<f32>(n).unwrap();
    kernel.launch(LaunchConfig::linear(n, 256), &[da.arg(), db.arg(), dc.arg(), KernelArg::U32(n as u32)]).unwrap();
    let c = dc.download().unwrap();
    // IEEE single-precision addition is exact-rounded on both sides.
    assert!(c.iter().zip(a.iter().zip(&b)).all(|(c, (a, b))| c.to_bits() == (a + b).to_bits()));
}

#[test]
fn scalar_arguments_arrive_intact() {
    let Some(dev) = device() else { return };
    let src = r#"
    extern "C" __global__ void args(double* out, int a, unsigned b, float c, double d, long long e, unsigned long long f) {
        out[0] = a; out[1] = b; out[2] = c; out[3] = d; out[4] = (double)e; out[5] = (double)f;
    }"#;
    let kernel = dev.compile(src, "args.cu", &[]).unwrap().kernel("args").unwrap();
    assert_eq!(kernel.param_sizes(), [8, 4, 4, 4, 8, 8, 8]);
    let out = dev.alloc::<f64>(6).unwrap();
    let args = [out.arg(), (-7i32).into(), 4_000_000_000u32.into(), 1.5f32.into(), 0.1f64.into(), (-(1i64 << 40)).into(), (1u64 << 50).into()];
    kernel.launch(LaunchConfig::linear(1, 1), &args).unwrap();
    assert_eq!(out.download().unwrap(), [-7.0, 4e9, 1.5, 0.1, -(2f64.powi(40)), 2f64.powi(50)]);
}

#[test]
fn two_dimensional_grid() {
    let Some(dev) = device() else { return };
    let src = r#"
    extern "C" __global__ void index2d(unsigned* out, unsigned w, unsigned h) {
        unsigned x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
        if (x < w && y < h) out[y * w + x] = y * 1000 + x;
    }"#;
    let kernel = dev.compile(src, "index2d.cu", &[]).unwrap().kernel("index2d").unwrap();
    let (w, h) = (37u32, 21u32);
    let out = dev.alloc::<u32>((w * h) as usize).unwrap();
    let config = LaunchConfig { grid: [w.div_ceil(16), h.div_ceil(8), 1], block: [16, 8, 1], shared_bytes: 0 };
    kernel.launch(config, &[out.arg(), w.into(), h.into()]).unwrap();
    let expected: Vec<u32> = (0..h).flat_map(|y| (0..w).map(move |x| y * 1000 + x)).collect();
    assert_eq!(out.download().unwrap(), expected);
}

#[test]
fn compile_errors_carry_the_log() {
    let Some(dev) = device() else { return };
    match dev.compile("extern \"C\" __global__ void broken( { }", "broken.cu", &[]) {
        Err(Error::Compile { log }) => assert!(log.contains("broken.cu") && log.contains("error"), "{log}"),
        other => panic!("{:?}", other.map(|_| ())),
    }
    assert!(matches!(dev.compile("a\0b", "nul.cu", &[]), Err(Error::Config(_))));
    assert!(matches!(dev.compile(ADD, "add.cu", &["--no-such-option"]), Err(Error::Driver { .. } | Error::Compile { .. })));
}

#[test]
fn missing_kernel_is_not_found() {
    let Some(dev) = device() else { return };
    let module = dev.compile(ADD, "add.cu", &[]).unwrap();
    assert!(matches!(module.kernel("sub"), Err(Error::Driver { call: "cuModuleGetFunction", code: 500, .. })));
    assert!(matches!(module.kernel("a\0"), Err(Error::Config(_))));
}

#[test]
fn launch_arguments_are_checked() {
    let Some(dev) = device() else { return };
    let kernel = dev.compile(ADD, "add.cu", &[]).unwrap().kernel("add").unwrap();
    let a = dev.alloc::<f32>(4).unwrap();
    let one = LaunchConfig::linear(4, 32);
    // Too few, too many, wrong size (u64 for unsigned).
    assert!(matches!(kernel.launch(one, &[a.arg(), a.arg(), a.arg()]), Err(Error::Config(_))));
    assert!(matches!(kernel.launch(one, &[a.arg(), a.arg(), a.arg(), 4u32.into(), 1u32.into()]), Err(Error::Config(_))));
    assert!(matches!(kernel.launch(one, &[a.arg(), a.arg(), a.arg(), 4u64.into()]), Err(Error::Config(_))));
    assert!(matches!(kernel.launch(one, &[a.arg(), a.arg(), 1.0f32.into(), 4u32.into()]), Err(Error::Config(_))));
    // Empty dimensions.
    let empty = LaunchConfig { grid: [1, 0, 1], block: [32, 1, 1], shared_bytes: 0 };
    assert!(matches!(kernel.launch(empty, &[a.arg(), a.arg(), a.arg(), 4u32.into()]), Err(Error::Config(_))));
    // Too many threads per block: the driver refuses, the device stays usable.
    let max = dev.info().max_threads_per_block;
    let huge = LaunchConfig { grid: [1, 1, 1], block: [max * 2, 1, 1], shared_bytes: 0 };
    assert!(matches!(kernel.launch(huge, &[a.arg(), a.arg(), a.arg(), 4u32.into()]), Err(Error::Driver { call: "cuLaunchKernel", .. })));
    kernel.launch(one, &[a.arg(), a.arg(), a.arg(), 4u32.into()]).unwrap();
    dev.synchronize().unwrap();
}

#[test]
fn large_dynamic_shared_memory_needs_opt_in() {
    let Some(dev) = device() else { return };
    let src = r#"
    extern "C" __global__ void reverse(const float* in, float* out, unsigned n) {
        extern __shared__ float s[];
        for (unsigned i = threadIdx.x; i < n; i += blockDim.x) s[i] = in[i];
        __syncthreads();
        for (unsigned i = threadIdx.x; i < n; i += blockDim.x) out[i] = s[n - 1 - i];
    }"#;
    let kernel = dev.compile(src, "reverse.cu", &[]).unwrap().kernel("reverse").unwrap();
    let optin = dev.info().max_shared_per_block_optin;
    let n = (optin as usize / 4).min(16 * 1024);
    let bytes = (n * 4) as u32;
    if bytes <= 48 * 1024 {
        eprintln!("skipped: the device allows only {optin} bytes of shared memory");
        return;
    }
    let data: Vec<f32> = (0..n).map(|i| i as f32).collect();
    let (input, output) = (dev.upload(&data).unwrap(), dev.alloc::<f32>(n).unwrap());
    let config = LaunchConfig { grid: [1, 1, 1], block: [256, 1, 1], shared_bytes: bytes };
    let args = [input.arg(), output.arg(), (n as u32).into()];
    assert!(matches!(kernel.launch(config, &args), Err(Error::Driver { .. })));
    kernel.set_max_dynamic_shared(bytes).unwrap();
    kernel.launch(config, &args).unwrap();
    let rev: Vec<f32> = data.iter().rev().copied().collect();
    assert_eq!(output.download().unwrap(), rev);
    assert!(matches!(kernel.set_max_dynamic_shared(optin + 1024), Err(Error::Driver { .. })));
    assert!(matches!(kernel.set_max_dynamic_shared(u32::MAX), Err(Error::Config(_))));
}

#[test]
fn events_time_kernels() {
    let Some(dev) = device() else { return };
    let kernel = dev.compile(ADD, "add.cu", &[]).unwrap().kernel("add").unwrap();
    let n = 1 << 22;
    let a = dev.alloc::<f32>(n).unwrap();
    let (start, end) = (dev.event().unwrap(), dev.event().unwrap());
    start.record().unwrap();
    for _ in 0..10 {
        kernel.launch(LaunchConfig::linear(n, 256), &[a.arg(), a.arg(), a.arg(), (n as u32).into()]).unwrap();
    }
    end.record().unwrap();
    let ms = end.elapsed_ms(&start).unwrap();
    assert!(ms > 0.0 && ms.is_finite(), "{ms}");
    // An event that was never recorded cannot be timed.
    let never = dev.event().unwrap();
    assert!(matches!(never.elapsed_ms(&start), Err(Error::Driver { .. })));
}

#[test]
fn resources_outlive_the_device_handle() {
    let Some(dev) = device() else { return };
    let kernel = dev.compile(ADD, "add.cu", &[]).unwrap().kernel("add").unwrap();
    let a = dev.upload(&[1.0f32, 2.0]).unwrap();
    let c = dev.alloc::<f32>(2).unwrap();
    drop(dev);
    kernel.launch(LaunchConfig::linear(2, 32), &[a.arg(), a.arg(), c.arg(), 2u32.into()]).unwrap();
    assert_eq!(c.download().unwrap(), [2.0, 4.0]);
}

#[test]
fn threads_use_their_own_handles() {
    if device().is_none() {
        return;
    }
    let handles: Vec<_> = (0..4)
        .map(|t| {
            std::thread::spawn(move || {
                let dev = Device::new(0).unwrap();
                let kernel = dev.compile(ADD, "add.cu", &[]).unwrap().kernel("add").unwrap();
                let n = 10_000 + t;
                let a: Vec<f32> = (0..n).map(|i| (i * (t + 1)) as f32).collect();
                let da = dev.upload(&a).unwrap();
                let dc = dev.alloc::<f32>(n).unwrap();
                kernel.launch(LaunchConfig::linear(n, 128), &[da.arg(), da.arg(), dc.arg(), (n as u32).into()]).unwrap();
                assert_eq!(dc.download().unwrap(), a.iter().map(|x| x + x).collect::<Vec<_>>());
            })
        })
        .collect();
    for h in handles {
        h.join().unwrap();
    }
}

#[test]
fn launch_config_linear() {
    assert_eq!(LaunchConfig::linear(1000, 256).grid, [4, 1, 1]);
    assert_eq!(LaunchConfig::linear(1024, 256).grid, [4, 1, 1]);
    assert_eq!(LaunchConfig::linear(0, 256).grid, [1, 1, 1]);
    assert_eq!(LaunchConfig::linear(5, 0).block, [1, 1, 1]);
    assert_eq!(KernelArg::from(1.0f64).size(), 8);
    assert_eq!(KernelArg::from(1i32).size(), 4);
}

#[test]
fn errors_display() {
    let e = Error::Driver { call: "cuX", code: 2, message: "CUDA_ERROR_OUT_OF_MEMORY: out of memory".into() };
    assert_eq!(e.to_string(), "cuX failed (2): CUDA_ERROR_OUT_OF_MEMORY: out of memory");
    assert!(Error::Unavailable("x".into()).to_string().contains("not available"));
    assert!(Error::Compile { log: "l".into() }.to_string().ends_with("l"));
    assert!(Error::Config("c".into()).to_string().contains("invalid"));
}

/// No GPU needed: the architecture name and the refusal of features a device is too old for
/// (a Tesla T4 is sm_75; the bf16/cp.async kernels need sm_80, FP8 sm_89).
#[test]
fn architecture_requirements_name_both_architectures() {
    let t4 = rust_cuda::DeviceInfo {
        ordinal: 0,
        name: "Tesla T4".into(),
        compute_capability: (7, 5),
        total_memory: 15 << 30,
        multiprocessors: 40,
        max_threads_per_block: 1024,
        max_shared_per_block: 48 << 10,
        max_shared_per_block_optin: 64 << 10,
        warp_size: 32,
        memory_clock_khz: 5_001_000,
        memory_bus_bits: 256,
    };
    assert_eq!(t4.sm(), "sm_75");
    assert_eq!(t4.arch_option(), "--gpu-architecture=sm_75");
    assert!(t4.require("f32 training", (7, 5)).is_ok());
    let err = t4.require("the bf16 path", (8, 0)).unwrap_err();
    assert!(matches!(&err, Error::Config(m) if m == "the bf16 path requires sm_80+ (this GPU: sm_75)"), "{err}");
    let l40s = rust_cuda::DeviceInfo { compute_capability: (8, 9), name: "NVIDIA L40S".into(), ..t4 };
    assert_eq!(l40s.sm(), "sm_89");
    assert!(l40s.require("the bf16 path", (8, 0)).is_ok() && l40s.require("the FP8 path", (8, 9)).is_ok());
    assert!(rust_cuda::DeviceInfo { compute_capability: (8, 6), ..l40s }.require("the FP8 path", (8, 9)).is_err());
}
