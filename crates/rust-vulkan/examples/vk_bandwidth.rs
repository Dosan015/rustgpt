//! Memory read bandwidth of the GPU against the CPU, interleaved in one process.
//!
//! Token generation of a quantised LLM reads every weight once per token, so its speed is
//! bounded by read bandwidth. This measures how fast the GPU can stream a large buffer
//! (a grid-stride `uvec4` sum, as a Q8/Q4 GEMV would read its weights) and compares it
//! with the CPU reading the same amount with 1 and `T` threads.
//!
//! `cargo run -p rust-vulkan --release --example vk_bandwidth [-- MB [CPU_THREADS]]`

use rust_vulkan::{Device, KernelArg};
use std::hint::black_box;
use std::time::Instant;

const SOURCE: &str = r"#version 450
layout(local_size_x = WG) in;
layout(std430, binding = 0) readonly buffer BufA { uvec4 a[]; };
layout(std430, binding = 1) writeonly buffer BufO { uint o[]; };
layout(push_constant) uniform P { uint n; } p;
void main() {
    uint i = gl_GlobalInvocationID.x;
    uint stride = gl_NumWorkGroups.x * WG;
    uvec4 s = uvec4(0);
    for (; i < p.n; i += stride) s += a[i];
    o[gl_GlobalInvocationID.x] = s.x + s.y + s.z + s.w;
}
";

/// Wrapping sum of `words` with `threads` threads; returns (sum, seconds).
fn cpu_sum(words: &[u32], threads: usize) -> (u32, f64) {
    let t = Instant::now();
    let chunk = words.len().div_ceil(threads);
    let sum = std::thread::scope(|s| {
        let hs: Vec<_> = words.chunks(chunk).map(|c| s.spawn(move || {
            // Eight lanes so the compiler vectorises and the loop is bound by memory.
            let mut l = [0u32; 8];
            let mut it = c.chunks_exact(8);
            for w in &mut it {
                for k in 0..8 { l[k] = l[k].wrapping_add(w[k]); }
            }
            let mut r = it.remainder().iter().fold(0u32, |a, &b| a.wrapping_add(b));
            for v in l { r = r.wrapping_add(v); }
            r
        })).collect();
        hs.into_iter().fold(0u32, |a, h| a.wrapping_add(h.join().expect("worker")))
    });
    (sum, t.elapsed().as_secs_f64())
}

fn main() -> rust_vulkan::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let mb: usize = args.get(1).and_then(|s| s.parse().ok()).unwrap_or(256);
    let cpu_threads: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(4);
    let words = (mb << 20) / 4 / 4 * 4;
    let bytes = (words * 4) as f64;
    let dev = Device::best()?;
    println!("{dev:?}, {mb} MB");

    let host: Vec<u32> = (0..words as u32).map(|i| i.wrapping_mul(2_654_435_761)).collect();
    let expected = host.iter().fold(0u32, |a, &b| a.wrapping_add(b));
    let a = dev.upload(&host)?;
    let n = (words / 4) as u32;

    let configs: [(u32, u32); 6] = [(64, 256), (128, 256), (256, 256), (128, 1024), (256, 1024), (128, 4096)];
    let kernels = configs
        .iter()
        .map(|&(wg, _)| dev.compile(SOURCE, &format!("bandwidth{wg}"), &[("WG", &wg.to_string())]))
        .collect::<rust_vulkan::Result<Vec<_>>>()?;
    let mut best_gpu = vec![f64::INFINITY; configs.len()];
    let (mut best1, mut best_t) = (f64::INFINITY, f64::INFINITY);
    for _round in 0..5 {
        for (j, (&(wg, groups), k)) in configs.iter().zip(&kernels).enumerate() {
            let o = dev.alloc::<u32>((wg * groups) as usize)?;
            let t = dev.run(k, [groups, 1, 1], &[a.arg(), o.arg(), KernelArg::from(n)])?;
            let sum = o.download()?.iter().fold(0u32, |x, &y| x.wrapping_add(y));
            assert_eq!(sum, expected, "GPU sum is wrong for wg {wg}, groups {groups}");
            best_gpu[j] = best_gpu[j].min(t.as_secs_f64());
        }
        let (s1, t1) = cpu_sum(black_box(&host), 1);
        let (st, tt) = cpu_sum(black_box(&host), cpu_threads);
        assert_eq!((s1, st), (expected, expected), "CPU sum is wrong");
        best1 = best1.min(t1);
        best_t = best_t.min(tt);
    }
    for (&(wg, groups), t) in configs.iter().zip(&best_gpu) {
        println!("GPU wg {wg:4} × {groups:5} groups: {:6.2} GB/s ({:.2} ms)", bytes / t / 1e9, t * 1e3);
    }
    println!("CPU 1 thread:          {:6.2} GB/s ({:.2} ms)", bytes / best1 / 1e9, best1 * 1e3);
    println!("CPU {cpu_threads} threads:         {:6.2} GB/s ({:.2} ms)", bytes / best_t / 1e9, best_t * 1e3);
    Ok(())
}
