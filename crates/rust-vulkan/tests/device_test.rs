//! Device, buffers, compilation, reflection and dispatches. Without Vulkan or shaderc every
//! test prints "skipped" and passes, unless `RUST_VULKAN_REQUIRED=1` is set (then
//! unavailability fails).

use rust_vulkan::{Device, Error, Kernel, Scalar};

fn required() -> bool {
    std::env::var("RUST_VULKAN_REQUIRED").as_deref() == Ok("1")
}

fn device() -> Option<Device> {
    match Device::best() {
        Ok(d) => Some(d),
        Err(Error::Unavailable(msg)) if !required() => {
            eprintln!("skipped: {msg}");
            None
        }
        Err(e) => panic!("{e}"),
    }
}

/// Compiles `src`, or `None` (skip) if shaderc is missing.
fn compile(dev: &Device, src: &str, name: &str, defines: &[(&str, &str)]) -> Option<Kernel> {
    match dev.compile(src, name, defines) {
        Ok(k) => Some(k),
        Err(Error::Unavailable(msg)) if !required() => {
            eprintln!("skipped: {msg}");
            None
        }
        Err(e) => panic!("{e}"),
    }
}

const ADD: &str = r#"
#version 450
layout(local_size_x = 64) in;
layout(std430, binding = 0) readonly buffer A { float a[]; };
layout(std430, binding = 1) readonly buffer B { float b[]; };
layout(std430, binding = 2) writeonly buffer C { float c[]; };
layout(push_constant) uniform P { uint n; } p;
void main() {
    uint i = gl_GlobalInvocationID.x;
    if (i < p.n) c[i] = a[i] + b[i];
}
"#;

/// x[i] = x[i] * s + 1, in place.
const AFFINE: &str = r#"
#version 450
layout(local_size_x = 64) in;
layout(std430, binding = 0) buffer X { float x[]; };
layout(push_constant) uniform P { uint n; float s; } p;
void main() {
    uint i = gl_GlobalInvocationID.x;
    if (i < p.n) x[i] = x[i] * p.s + 1.0;
}
"#;

#[test]
fn info_is_sane() {
    let Some(dev) = device() else { return };
    let list = Device::list().unwrap();
    let info = dev.info();
    assert_eq!(&list[info.index], info);
    assert!(info.is_supported());
    assert!(!info.name.is_empty());
    assert!(info.api_version >= (1, 1, 0), "{:?}", info.api_version);
    assert!(info.subgroup_size >= 1);
    assert!(info.max_workgroup_invocations >= 128);
    assert!(info.max_workgroup_size[0] >= 128);
    assert!(info.max_workgroup_count.iter().all(|&c| c >= 65535));
    assert!(info.max_shared_memory >= 16 * 1024);
    assert!(info.max_push_constants >= 128);
    assert!(info.max_buffer_bytes >= 1 << 27);
    assert!(info.timestamp_period_ns >= 0.0);
    assert!(format!("{dev:?}").contains(&info.name));
}

#[test]
fn unknown_device_is_a_config_error() {
    let Some(_dev) = device() else { return };
    let n = Device::list().unwrap().len();
    assert!(matches!(Device::new(n), Err(Error::Config(_))));
}

#[test]
fn round_trips_every_type() {
    let Some(dev) = device() else { return };
    let f: Vec<f32> = (0..1001).map(|i| i as f32 * 0.37 - 100.0).chain([f32::NAN, f32::INFINITY, -0.0, f32::MIN_POSITIVE / 4.0]).collect();
    let back = dev.upload(&f).unwrap().download().unwrap();
    assert!(f.iter().zip(&back).all(|(x, y)| x.to_bits() == y.to_bits()));
    let u: Vec<u32> = (0..77).map(|i| i * 0x0101_0101).collect();
    assert_eq!(dev.upload(&u).unwrap().download().unwrap(), u);
    let s: Vec<i32> = (-40..40).collect();
    assert_eq!(dev.upload(&s).unwrap().download().unwrap(), s);

    let mut b = dev.alloc::<f32>(5).unwrap();
    assert_eq!(b.len(), 5);
    assert!(!b.is_empty());
    assert_eq!(b.download().unwrap(), [0.0; 5], "fresh buffers are zeroed");
    b.copy_from_host(&[1.0, 2.0, 3.0, 4.0, 5.0]).unwrap();
    let mut out = [0.0f32; 5];
    b.copy_to_host(&mut out).unwrap();
    assert_eq!(out, [1.0, 2.0, 3.0, 4.0, 5.0]);
    b.zero().unwrap();
    assert_eq!(b.download().unwrap(), [0.0; 5]);
    assert!(b.is_on(&dev));
    assert_eq!(format!("{b:?}"), "Buffer<f32>[5]");
}

#[test]
fn buffer_errors_are_config_errors() {
    let Some(dev) = device() else { return };
    assert!(matches!(dev.alloc::<f32>(0), Err(Error::Config(_))));
    assert!(matches!(dev.upload::<u32>(&[]), Err(Error::Config(_))));
    assert!(matches!(dev.alloc::<f32>(usize::MAX), Err(Error::Config(_))));
    let too_big = (dev.info().max_buffer_bytes / 4 + 1) as usize;
    assert!(matches!(dev.alloc::<f32>(too_big), Err(Error::Config(_))));
    let mut b = dev.alloc::<i32>(3).unwrap();
    assert!(matches!(b.copy_from_host(&[1, 2]), Err(Error::Config(_))));
    assert!(matches!(b.copy_to_host(&mut [0; 4]), Err(Error::Config(_))));
}

#[test]
fn reflection_reads_the_interface() {
    let Some(dev) = device() else { return };
    let src = r#"
        #version 450
        layout(local_size_x = WG, local_size_y = 2) in;
        layout(std430, binding = 2) buffer Z { int z[]; };
        layout(std430, binding = 0) readonly buffer X { vec4 x[]; };
        layout(std430, binding = 1) buffer Y { uint y[]; };
        layout(push_constant) uniform P { uint n; float s; int d; } p;
        shared float tile[16][17];
        void main() {
            uint i = gl_GlobalInvocationID.x;
            tile[i % 16u][i % 17u] = x[i].x * p.s;
            barrier();
            if (i < p.n) { y[i] = uint(tile[0][i % 17u]); z[i] = p.d; }
        }
    "#;
    let Some(k) = compile(&dev, src, "reflect.comp", &[("WG", "32")]) else { return };
    assert_eq!(k.name(), "reflect.comp");
    assert_eq!(k.workgroup_size(), [32, 2, 1]);
    assert_eq!(k.buffer_types(), [Scalar::F32, Scalar::U32, Scalar::I32]);
    assert_eq!(k.push_types(), [Scalar::U32, Scalar::F32, Scalar::I32]);
    assert_eq!(k.shared_bytes(), 16 * 17 * 4);
    assert!(k.is_on(&dev));
    assert!(format!("{k:?}").contains("reflect.comp"));
}

#[test]
fn compile_errors_carry_the_log() {
    let Some(dev) = device() else { return };
    let err = |src: &str| match dev.compile(src, "bad.comp", &[]) {
        Err(Error::Compile { log }) => log,
        Err(Error::Unavailable(msg)) if !required() => {
            eprintln!("skipped: {msg}");
            String::new()
        }
        other => panic!("expected a compile error, got {other:?}"),
    };
    let log = err("#version 450\nlayout(local_size_x = 1) in;\nvoid main() { undefined_name = 1; }\n");
    if log.is_empty() {
        return;
    }
    assert!(log.starts_with("bad.comp") && log.contains("undefined_name"), "{log}");
    let log = err("#version 450\nlayout(local_size_x = 1) in;\nlayout(binding = 0) uniform U { float u; };\nlayout(std430, binding = 1) buffer O { float o[]; };\nvoid main() { o[0] = u; }\n");
    assert!(log.contains("uniform buffers"), "{log}");
    let log = err("#version 450\nlayout(local_size_x = 1) in;\nlayout(std430, binding = 0) buffer O { float o[]; };\nlayout(std430, binding = 2) buffer Q { float q[]; };\nvoid main() { o[0] = q[0]; }\n");
    assert!(log.contains("without gaps"), "{log}");
    let wide = format!("#version 450\nlayout(local_size_x = {}) in;\nvoid main() {{}}\n", dev.info().max_workgroup_invocations * 2);
    let log = err(&wide);
    assert!(log.contains("workgroup") || log.contains("local_size"), "{log}");
    let shared = format!("#version 450\nlayout(local_size_x = 1) in;\nlayout(std430, binding = 0) buffer O {{ float o[]; }};\nshared float big[{}];\nvoid main() {{ big[0] = 1.0; o[0] = big[0]; }}\n", dev.info().max_shared_memory / 4 + 1024);
    let log = err(&shared);
    assert!(log.contains("shared"), "{log}");
}

#[test]
fn vector_add_runs() {
    let Some(dev) = device() else { return };
    let Some(add) = compile(&dev, ADD, "add.comp", &[]) else { return };
    let n = 1000;
    let a: Vec<f32> = (0..n).map(|i| i as f32 * 0.5).collect();
    let b: Vec<f32> = (0..n).map(|i| 1.0 - i as f32).collect();
    let (ga, gb, gc) = (dev.upload(&a).unwrap(), dev.upload(&b).unwrap(), dev.alloc::<f32>(n).unwrap());
    dev.run(&add, [(n as u32).div_ceil(64), 1, 1], &[ga.arg(), gb.arg(), gc.arg(), (n as u32).into()]).unwrap();
    let want: Vec<f32> = a.iter().zip(&b).map(|(x, y)| x + y).collect();
    assert_eq!(gc.download().unwrap(), want);
}

#[test]
fn dispatch_checks_arguments() {
    let Some(dev) = device() else { return };
    let Some(add) = compile(&dev, ADD, "add.comp", &[]) else { return };
    let (a, b, c) = (dev.alloc::<f32>(4).unwrap(), dev.alloc::<f32>(4).unwrap(), dev.alloc::<f32>(4).unwrap());
    let u = dev.alloc::<u32>(4).unwrap();
    let mut cmd = dev.commands().unwrap();
    let bad = |cmd: &mut rust_vulkan::Commands, groups, args: &[rust_vulkan::KernelArg<'_>]| match cmd.dispatch(&add, groups, args) {
        Err(Error::Config(msg)) => assert!(msg.starts_with("add.comp"), "{msg}"),
        other => panic!("expected a config error, got {other:?}"),
    };
    bad(&mut cmd, [1, 1, 1], &[a.arg(), b.arg(), c.arg()]);
    bad(&mut cmd, [1, 1, 1], &[a.arg(), b.arg(), c.arg(), 4u32.into(), 1u32.into()]);
    bad(&mut cmd, [1, 1, 1], &[a.arg(), 4u32.into(), c.arg(), 4u32.into()]);
    bad(&mut cmd, [1, 1, 1], &[a.arg(), b.arg(), c.arg(), c.arg()]);
    bad(&mut cmd, [1, 1, 1], &[a.arg(), u.arg(), c.arg(), 4u32.into()]);
    bad(&mut cmd, [1, 1, 1], &[a.arg(), b.arg(), c.arg(), 4i32.into()]);
    bad(&mut cmd, [1, 1, 1], &[a.arg(), b.arg(), c.arg(), 4.0f32.into()]);
    bad(&mut cmd, [0, 1, 1], &[a.arg(), b.arg(), c.arg(), 4u32.into()]);
    bad(&mut cmd, [1, dev.info().max_workgroup_count[1] + 1, 1], &[a.arg(), b.arg(), c.arg(), 4u32.into()]);
    assert!(cmd.is_empty(), "failed dispatches record nothing");
    cmd.dispatch(&add, [1, 1, 1], &[a.arg(), b.arg(), c.arg(), 4u32.into()]).unwrap();
    assert_eq!(cmd.len(), 1);
    cmd.submit().unwrap();
    let arg: rust_vulkan::KernelArg<'_> = 1.5f32.into();
    assert_eq!(arg.scalar(), Scalar::F32);
    assert!(!arg.is_buffer() && u.arg().is_buffer() && u.arg().scalar() == Scalar::U32);
}

#[test]
fn batches_see_earlier_writes() {
    let Some(dev) = device() else { return };
    let Some(k) = compile(&dev, AFFINE, "affine.comp", &[]) else { return };
    let n = 300;
    let x0: Vec<f32> = (0..n).map(|i| i as f32 / 7.0).collect();
    let x = dev.upload(&x0).unwrap();
    let mut cmd = dev.commands().unwrap();
    for step in 0..10 {
        cmd.dispatch(&k, [(n as u32).div_ceil(64), 1, 1], &[x.arg(), (n as u32).into(), (0.5 + step as f32 * 0.125).into()]).unwrap();
    }
    assert_eq!(cmd.len(), 10);
    let t = cmd.submit().unwrap();
    assert!(t.as_secs_f64() < 10.0);
    let mut want = x0;
    for step in 0..10 {
        let s = 0.5 + step as f32 * 0.125;
        // GLSL may contract `x * s + 1.0` into an fma: accept either rounding.
        want.iter_mut().for_each(|v| *v = *v * s + 1.0);
    }
    let got = x.download().unwrap();
    for (g, w) in got.iter().zip(&want) {
        assert!((g - w).abs() <= 1e-5 * w.abs().max(1.0), "{g} vs {w}");
    }
}

/// Barriers go only where a dispatch depends on an earlier one in the batch (it reads what
/// was written, or writes what was read or written since the last barrier), by the kernels'
/// `readonly`/`writeonly` qualifiers; independent dispatches share none, and the results are
/// those of a fully ordered batch.
#[test]
fn barriers_only_between_dependent_dispatches() {
    let Some(dev) = device() else { return };
    let (Some(add), Some(affine)) = (compile(&dev, ADD, "add.comp", &[]), compile(&dev, AFFINE, "affine.comp", &[])) else { return };
    let n = 300usize;
    let a0: Vec<f32> = (0..n).map(|i| i as f32).collect();
    let b0: Vec<f32> = (0..n).map(|i| 0.5 * i as f32).collect();
    let (a, b) = (dev.upload(&a0).unwrap(), dev.upload(&b0).unwrap());
    let (c1, c2, c3) = (dev.alloc::<f32>(n).unwrap(), dev.alloc::<f32>(n).unwrap(), dev.alloc::<f32>(n).unwrap());
    let g = [(n as u32).div_ceil(64), 1, 1];
    let nu = (n as u32).into();
    let mut cmd = dev.commands().unwrap();
    cmd.dispatch(&add, g, &[a.arg(), b.arg(), c1.arg(), nu]).unwrap(); // c1 = a + b
    cmd.dispatch(&add, g, &[a.arg(), a.arg(), c2.arg(), nu]).unwrap(); // c2 = a + a: independent
    assert_eq!(cmd.barriers(), 0, "two dispatches that only read a, b and write c1, c2");
    cmd.dispatch(&add, g, &[c1.arg(), c2.arg(), c3.arg(), nu]).unwrap(); // reads c1, c2: barrier
    assert_eq!(cmd.barriers(), 1);
    cmd.dispatch(&add, g, &[a.arg(), b.arg(), c1.arg(), nu]).unwrap(); // writes c1, read since: barrier
    assert_eq!(cmd.barriers(), 2);
    cmd.dispatch(&affine, g, &[c2.arg(), nu, 2.0f32.into()]).unwrap(); // read-write c2 (read before the last barrier): none
    assert_eq!(cmd.barriers(), 2);
    cmd.dispatch(&affine, g, &[c2.arg(), nu, 1.0f32.into()]).unwrap(); // c2 again: barrier
    assert_eq!(cmd.barriers(), 3);
    cmd.submit().unwrap();
    let (c1, c2, c3) = (c1.download().unwrap(), c2.download().unwrap(), c3.download().unwrap());
    for i in 0..n {
        let (x, y) = (a0[i], b0[i]);
        assert_eq!(c1[i], x + y);
        assert_eq!(c3[i], (x + y) + (x + x));
        let once = (x + x) * 2.0 + 1.0;
        assert!((c2[i] - (once + 1.0)).abs() <= 1e-4 * once.abs().max(1.0), "{} vs {}", c2[i], once + 1.0);
    }
    // a profiled batch puts a barrier between every two dispatches (each is timed alone)
    if dev.set_profiling(true).is_ok() {
        dev.take_profile();
        let mut cmd = dev.commands().unwrap();
        cmd.dispatch(&add, g, &[a.arg(), b.arg(), c1_again(&dev, n).arg(), nu]).unwrap();
        cmd.dispatch(&add, g, &[a.arg(), a.arg(), c1_again(&dev, n).arg(), nu]).unwrap();
        assert_eq!(cmd.barriers(), 1);
        cmd.submit().unwrap();
        dev.set_profiling(false).unwrap();
        let p = dev.take_profile();
        assert_eq!(p.len(), 2);
        assert!(p.iter().all(|(name, _)| name == "add.comp"));
        assert!(dev.take_profile().is_empty());
    }
}

/// `Commands::flush` starts the recorded part early: later dispatches see its writes, host
/// copies are refused until the submit, and a batch dropped after a flush waits for the device.
#[test]
fn flushed_batches_run_in_order_and_block_host_copies() {
    let Some(dev) = device() else { return };
    let Some(k) = compile(&dev, AFFINE, "affine.comp", &[]) else { return };
    let n = 500usize;
    let x0: Vec<f32> = (0..n).map(|i| i as f32 / 3.0).collect();
    let x = dev.upload(&x0).unwrap();
    let g = [(n as u32).div_ceil(64), 1, 1];
    let mut cmd = dev.commands().unwrap();
    for step in 0..12 {
        cmd.dispatch(&k, g, &[x.arg(), (n as u32).into(), (0.5 + step as f32 * 0.0625).into()]).unwrap();
        if step % 4 == 3 {
            cmd.flush().unwrap();
            assert!(matches!(x.download(), Err(Error::Config(_))), "a host copy while a flushed batch runs");
        }
    }
    cmd.flush().unwrap(); // nothing new since the last flush: no change
    cmd.submit().unwrap();
    let mut want = x0.clone();
    for step in 0..12 {
        let s = 0.5 + step as f32 * 0.0625;
        want.iter_mut().for_each(|v| *v = *v * s + 1.0);
    }
    for (g, w) in x.download().unwrap().iter().zip(&want) {
        assert!((g - w).abs() <= 1e-4 * w.abs().max(1.0), "{g} vs {w}");
    }
    // dropped after a flush, never submitted: the drop waits, and the device stays usable
    let mut cmd = dev.commands().unwrap();
    cmd.dispatch(&k, g, &[x.arg(), (n as u32).into(), 1.0f32.into()]).unwrap();
    cmd.flush().unwrap();
    drop(cmd);
    let after = x.download().unwrap();
    for (a, w) in after.iter().zip(&want) {
        assert!((a - (w + 1.0)).abs() <= 1e-4 * w.abs().max(1.0), "{a} vs {}", w + 1.0);
    }
}

fn c1_again(dev: &Device, n: usize) -> rust_vulkan::Buffer<f32> {
    dev.alloc::<f32>(n).unwrap()
}

#[test]
fn another_devices_buffers_and_kernels_are_rejected() {
    let Some(dev) = device() else { return };
    let other = Device::new(dev.info().index).unwrap();
    let Some(add) = compile(&dev, ADD, "add.comp", &[]) else { return };
    let mine = dev.alloc::<f32>(4).unwrap();
    let theirs = other.alloc::<f32>(4).unwrap();
    assert!(!theirs.is_on(&dev) && theirs.is_on(&other) && !add.is_on(&other));
    let mut cmd = dev.commands().unwrap();
    assert!(matches!(cmd.dispatch(&add, [1, 1, 1], &[mine.arg(), theirs.arg(), mine.arg(), 4u32.into()]), Err(Error::Config(_))));
    let mut cmd2 = other.commands().unwrap();
    assert!(matches!(cmd2.dispatch(&add, [1, 1, 1], &[theirs.arg(), theirs.arg(), theirs.arg(), 4u32.into()]), Err(Error::Config(_))));
}

#[test]
fn out_of_bounds_writes_stay_inside_the_buffer() {
    let Some(dev) = device() else { return };
    let src = r#"
        #version 450
        layout(local_size_x = 64) in;
        layout(std430, binding = 0) buffer O { float o[]; };
        layout(push_constant) uniform P { uint offset; } p;
        void main() { o[gl_GlobalInvocationID.x + p.offset] = 7.0; }
    "#;
    let Some(k) = compile(&dev, src, "oob.comp", &[]) else { return };
    let before = dev.upload(&[1.0f32; 256]).unwrap();
    let small = dev.alloc::<f32>(16).unwrap();
    let after = dev.upload(&[2.0f32; 256]).unwrap();
    for offset in [16u32, 1000, 1 << 20, u32::MAX - 4096] {
        dev.run(&k, [4, 1, 1], &[small.arg(), offset.into()]).unwrap();
    }
    assert_eq!(before.download().unwrap(), [1.0; 256]);
    assert_eq!(after.download().unwrap(), [2.0; 256]);
}

#[test]
fn recorded_buffers_live_until_the_batch_runs() {
    let Some(dev) = device() else { return };
    let Some(add) = compile(&dev, ADD, "add.comp", &[]) else { return };
    let c = dev.alloc::<f32>(3).unwrap();
    let mut cmd = dev.commands().unwrap();
    {
        let a = dev.upload(&[1.0f32, 2.0, 3.0]).unwrap();
        let b = dev.upload(&[10.0f32, 20.0, 30.0]).unwrap();
        cmd.dispatch(&add, [1, 1, 1], &[a.arg(), b.arg(), c.arg(), 3u32.into()]).unwrap();
    }
    drop(add);
    cmd.submit().unwrap();
    assert_eq!(c.download().unwrap(), [11.0, 22.0, 33.0]);
}

#[test]
fn fused_fma_is_measured_and_remembered() {
    let Some(dev) = device() else { return };
    let fused = dev.fused_fma().unwrap();
    assert_eq!(dev.clone().fused_fma().unwrap(), fused);
    let info = dev.info();
    // Measured with examples/vk_float_probe: Mesa ANV rounds once, the phone's Adreno 512
    // (Qualcomm, vendor 0x5143) twice (2026-12-15). lavapipe depends on the machine: once on
    // Fedora's Intel CPU and on the phone, twice on an AMD EPYC (2026-12-31), so it may be either.
    if info.vendor_id == 0x8086 {
        assert!(fused, "{}", info.name);
    }
    if info.name.contains("Adreno (TM) 512") {
        assert!(!fused, "{}", info.name);
    }
}
