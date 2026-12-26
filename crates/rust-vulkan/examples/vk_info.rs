//! Lists the Vulkan devices and their compute limits, then runs a tiny kernel on the best one.
//!
//! `cargo run -p rust-vulkan --release --example vk_info`

use rust_vulkan::{Device, Gemm, Ops};

fn main() -> rust_vulkan::Result<()> {
    for d in Device::list()? {
        let (ma, mi, pa) = d.api_version;
        println!("#{} {} ({:?}, vendor {:#06x}, Vulkan {ma}.{mi}.{pa})", d.index, d.name, d.kind, d.vendor_id);
        println!(
            "    subgroup {}, workgroup ≤ {} ({:?}), shared {} KB, push {} B, buffer ≤ {} MB, device memory {} MB{}, timestamp {} ns, float64 {}, int8 dot {}",
            d.subgroup_size,
            d.max_workgroup_invocations,
            d.max_workgroup_size,
            d.max_shared_memory / 1024,
            d.max_push_constants,
            d.max_buffer_bytes >> 20,
            d.device_memory >> 20,
            if d.unified_memory { " (unified)" } else { "" },
            d.timestamp_period_ns,
            d.float64,
            match (d.integer_dot_product, d.integer_dot_accelerated) {
                (false, _) => "no",
                (true, false) => "yes (emulated)",
                (true, true) => "yes (accelerated)",
            },
        );
        if let Some(why) = &d.unsupported {
            println!("    unsupported: {why}");
        }
    }
    let dev = Device::best()?;
    println!("\nbest: {dev:?}, fma rounds {}", if dev.fused_fma()? { "once (fused)" } else { "twice (a * b + c)" });
    let ops = Ops::new(&dev)?;
    ops.compile_all()?; // not inside the timed product
    let a = dev.upload(&[1.0f32, 2.0, 3.0, 4.0])?;
    let b = dev.upload(&[5.0f32, 6.0, 7.0, 8.0])?;
    let c = dev.alloc::<f32>(4)?;
    let mut cmd = dev.commands()?;
    ops.gemm(&mut cmd, &Gemm::new(2, 2, 2), &a, &b, &c)?;
    let t = cmd.submit()?;
    println!("[[1,2],[3,4]] · [[5,6],[7,8]] = {:?} ({:.1} µs on the GPU)", c.download()?, t.as_secs_f64() * 1e6);
    Ok(())
}
