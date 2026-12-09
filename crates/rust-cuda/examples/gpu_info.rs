//! Prints the GPU's properties and measures copy bandwidth.
//!
//! ```sh
//! cargo run -p rust-cuda --release --example gpu_info
//! ```

use rust_cuda::{Device, LaunchConfig, Result};
use std::time::Instant;

const COPY: &str = r#"
extern "C" __global__ void copy4(const float4* in, float4* out, unsigned n4) {
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += gridDim.x * blockDim.x) out[i] = in[i];
}
"#;

fn main() -> Result<()> {
    let dev = Device::new(0)?;
    let info = dev.info();
    let (nvrtc_major, nvrtc_minor) = Device::nvrtc_version()?;
    let driver = Device::driver_version()?;
    println!("{} (sm_{}{}), {} SMs", info.name, info.compute_capability.0, info.compute_capability.1, info.multiprocessors);
    println!("driver CUDA {}.{}, NVRTC {nvrtc_major}.{nvrtc_minor}", driver / 1000, driver % 1000 / 10);
    let (free, total) = dev.memory_info()?;
    println!("memory {:.1} GB free of {:.1} GB, peak {:.0} GB/s", free as f64 / 1e9, total as f64 / 1e9, info.peak_bandwidth_gbs());
    println!("shared memory per block {} KiB ({} KiB opt-in), {} threads per block", info.max_shared_per_block / 1024, info.max_shared_per_block_optin / 1024, info.max_threads_per_block);

    let n = 64 << 20; // 256 MB of f32
    let host: Vec<f32> = (0..n).map(|i| i as f32).collect();
    let mut buf = dev.alloc::<f32>(n)?;
    let mut back = vec![0.0f32; n];
    let gb = (n * 4) as f64 / 1e9;
    let (mut up, mut down) = (f64::MAX, f64::MAX);
    for _ in 0..3 {
        let t = Instant::now();
        buf.copy_from_host(&host)?;
        up = up.min(t.elapsed().as_secs_f64());
        let t = Instant::now();
        buf.copy_to_host(&mut back)?;
        down = down.min(t.elapsed().as_secs_f64());
    }
    assert_eq!(back, host);
    println!("host → device {:.1} GB/s, device → host {:.1} GB/s (pageable memory)", gb / up, gb / down);

    let kernel = dev.compile(COPY, "copy.cu", &[])?.kernel("copy4")?;
    let out = dev.alloc::<f32>(n)?;
    let n4 = (n / 4) as u32;
    let config = LaunchConfig { grid: [info.multiprocessors * 8, 1, 1], block: [256, 1, 1], shared_bytes: 0 };
    kernel.launch(config, &[buf.arg(), out.arg(), n4.into()])?;
    let (start, end) = (dev.event()?, dev.event()?);
    let reps = 20;
    start.record()?;
    for _ in 0..reps {
        kernel.launch(config, &[buf.arg(), out.arg(), n4.into()])?;
    }
    end.record()?;
    let ms = end.elapsed_ms(&start)? as f64 / reps as f64;
    assert_eq!(out.download()?, host);
    println!("device copy kernel {:.0} GB/s (read + write)", 2.0 * gb / (ms / 1e3));
    Ok(())
}
