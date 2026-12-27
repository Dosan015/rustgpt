//! `Q4_0` matrix × `Q8_0` vector (one generated token through a 4-bit layer) on the GPU: kernel
//! variants against each other and against rust-math's CPU kernel (`Q4Matrix::matvec_rows`).
//!
//! Every GPU result must have the CPU's exact bits: each block's integer sum Σ (n − 8) · x is
//! exact, its term `sum · (s_w · s_x)` is multiplied, then added (no FMA) to lane `k mod 4` in
//! increasing `k`, and the row is `(l0 + l1) + (l2 + l3)`. A row's four lanes are four
//! invocations' ordered chains; an invocation keeps the lanes of `ROWS` rows, so it unpacks each
//! block of `x` once for all of them. Variants:
//! * `TILE`: the weights are reordered ([`tile_rows`]) so the invocations of a subgroup read
//!   neighbouring `uvec4`s (one `Q4_0` block is one `uvec4`), else the CPU's row-major order;
//! * `FLOAT`: block sums with float products of exact small integers (|sum| ≤ 32 · 8 · 127 <
//!   2^24) on `x` quants stored as floats, else 32-bit integer products on packed `x` bytes.
//!
//! `1i` is the graph's `Q4_MATVEC` up to v0.20.1, `4fh` the one since v0.20.2 (Adreno 512,
//! 2026-12-27: Qwen3-1.7B layers 644 → 365 ms a token), `2fh` on Intel since v0.20.4 (Intel UHD,
//! 2026-12-27: 31.0 → 26.8 ms; `4fh` 33.9). Times are the best of 7 rounds of
//! batches of [`REPEAT`] products (the GPU only clocks up under sustained work).
//!
//! `cargo run -p rust-vulkan --release --example vk_q4_gemv [-- [--gpu-only] [--threads T] ROWS COLS ...]`
//! (pairs; default: the per-layer matrices of Qwen3-1.7B and one token's estimate over 28 layers).

use rust_math::parallel;
use rust_math::quant::{quantize_q4, quantize_q8, Q4Matrix, BLOCK};
use rust_vulkan::{Buffer, Device, Kernel, KernelArg};
use std::hint::black_box;
use std::time::Instant;

const SOURCE: &str = r"#version 450
layout(local_size_x = WG) in;
layout(std430, binding = 0) readonly buffer Bw { uvec4 w[]; };   // weights, one uvec4 a block
layout(std430, binding = 1) readonly buffer Bs { float s[]; };   // weight scales
#if HOIST
layout(std430, binding = 2) readonly buffer Bx { uvec4 x[]; };   // vector quants, 2 uvec4 a block
#elif FLOAT
layout(std430, binding = 2) readonly buffer Bx { vec4 x[]; };    // vector quants as floats, 8 a block
#else
layout(std430, binding = 2) readonly buffer Bx { uint x[]; };    // vector quants, 8 words a block
#endif
layout(std430, binding = 3) readonly buffer Bt { float xs[]; };  // vector scales
layout(std430, binding = 4) writeonly buffer Bo { float o[]; };
layout(push_constant) uniform P { uint rows; uint blocks; } p;

int sbyte(uint word, uint j) {
    return int(word << (24u - 8u * j)) >> 24;
}

// Block sum Σ (n_i − 8) · x_i of one Q4_0 block (byte i: value i low, value i + 16 high, + 8).
#if HOIST
// The block of x is loaded (two uvec4) and unpacked to floats once for all ROWS rows (as the Q8
// kernel does); xv[j] holds values 4j .. 4j + 3.
vec4 bytes4f(uint a) {
    return vec4(ivec4(int(a << 24), int(a << 16), int(a << 8), int(a)) >> 24);
}
float block_sum_x(uvec4 q, vec4 xv[8]) {
    float sum = 0.0;
    for (uint j = 0u; j < 4u; j++) {
        uint pw = q[j];
        uvec4 lo = uvec4(pw, pw >> 8u, pw >> 16u, pw >> 24u) & 15u, hi = uvec4(pw >> 4u, pw >> 12u, pw >> 20u, pw >> 28u) & 15u;
#if MAGIC
        vec4 nl = uintBitsToFloat(lo | 0x4b000000u) - 8388616.0, nh = uintBitsToFloat(hi | 0x4b000000u) - 8388616.0;
#else
        vec4 nl = vec4(lo) - 8.0, nh = vec4(hi) - 8.0;
#endif
        sum += dot(nl, xv[j]) + dot(nh, xv[4u + j]);
    }
    return sum;
}
#elif FLOAT && DIAG
// Diagnostic only (wrong results): one conversion a word instead of unpacking eight nibbles.
float block_sum(uvec4 q, uint k) {
    float sum = 0.0;
    for (uint j = 0u; j < 4u; j++) {
        vec4 n = vec4(float(q[j] & 15u));
        sum += dot(n, x[8u * k + j]) + dot(n, x[8u * k + 4u + j]);
    }
    return sum;
}
#elif FLOAT
float block_sum(uvec4 q, uint k) {
    float sum = 0.0;
    for (uint j = 0u; j < 4u; j++) {
        uint pw = q[j];
        uvec4 lo = uvec4(pw, pw >> 8u, pw >> 16u, pw >> 24u) & 15u, hi = uvec4(pw >> 4u, pw >> 12u, pw >> 20u, pw >> 28u) & 15u;
#if MAGIC
        // 2^23 + n as a float's bits, minus 2^23 + 8: n − 8 exactly, without a conversion
        vec4 nl = uintBitsToFloat(lo | 0x4b000000u) - 8388616.0, nh = uintBitsToFloat(hi | 0x4b000000u) - 8388616.0;
#else
        vec4 nl = vec4(lo) - 8.0, nh = vec4(hi) - 8.0;
#endif
        sum += dot(nl, x[8u * k + j]) + dot(nh, x[8u * k + 4u + j]);
    }
    return sum;
}
#else
float block_sum(uvec4 q, uint k) {
    int sum = 0;
    for (uint j = 0u; j < 4u; j++) {
        uint pw = q[j];
        uint lo = x[8u * k + j], hi = x[8u * k + 4u + j];
        for (uint b = 0u; b < 4u; b++) {
            int nl = int((pw >> (8u * b)) & 15u) - 8, nh = int((pw >> (8u * b + 4u)) & 15u) - 8;
            sum += nl * sbyte(lo, b) + nh * sbyte(hi, b);
        }
    }
    return float(sum);
}
#endif

const uint RPW = uint(WG) / 4u * ROWS;
shared float lanes[WG * ROWS];

void main() {
    uint t = gl_LocalInvocationID.x;
    uint l = t % 4u;
    uint groups = (p.rows + ROWS - 1u) / ROWS;
    for (uint r0 = gl_WorkGroupID.x * RPW; r0 < p.rows; r0 += gl_NumWorkGroups.x * RPW) {
        uint g = r0 / ROWS + t / 4u;
        uint first = g * ROWS;
        precise float acc[ROWS];
        for (uint r = 0u; r < ROWS; r++) acc[r] = 0.0;
        if (first < p.rows) {
            uint n = min(uint(ROWS), p.rows - first);
            for (uint k = l; k < p.blocks; k += 4u) {
                float sx = xs[k];
#if HOIST
                vec4 xv[8];
                uvec4 x0 = x[2u * k], x1 = x[2u * k + 1u];
                for (uint j = 0u; j < 4u; j++) {
                    xv[j] = bytes4f(x0[j]);
                    xv[4u + j] = bytes4f(x1[j]);
                }
#endif
                for (uint r = 0u; r < n; r++) {
#if TILE
                    uint b = (((k / 4u) * ROWS + r) * groups + g) * 4u + l;
#else
                    uint b = (first + r) * p.blocks + k;
#endif
                    precise float scale = s[b] * sx;
#if HOIST
                    precise float term = block_sum_x(w[b], xv) * scale;
#else
                    precise float term = block_sum(w[b], k) * scale;
#endif
                    acc[r] = acc[r] + term;
                }
            }
        }
        for (uint r = 0u; r < ROWS; r++) lanes[(t / 4u * ROWS + r) * 4u + l] = acc[r];
        barrier();
        for (uint i = t; i < RPW && r0 + i < p.rows; i += WG) {
            precise float res = (lanes[4u * i] + lanes[4u * i + 1u]) + (lanes[4u * i + 2u] + lanes[4u * i + 3u]);
            o[r0 + i] = res;
        }
        barrier();
    }
}
";

/// `(ROWS, TILE, FLOAT, MAGIC, DIAG, HOIST)`: rows per group of four lane invocations, tiled
/// weights, float block sums, nibbles to floats through the exponent bits instead of a conversion,
/// the diagnostic without unpacking (wrong results, not checked: the cost of everything else), and
/// the block of x loaded as two uvec4 and unpacked once for all ROWS rows (float sums).
type Variant = (u32, bool, bool, bool, bool, bool);
const VARIANTS: [Variant; 5] = [
    (1, false, false, false, false, false),
    (2, false, true, false, false, true),
    (4, false, true, false, false, true),
    (8, false, true, false, false, true),
    (4, true, true, false, false, true),
];
fn label(&(r, tile, float, magic, diag, hoist): &Variant) -> String {
    let f = |b: bool, c: &'static str| if b { c } else { "" };
    format!("{r}{}{}{}{}{}", if float { "f" } else { "i" }, f(tile, "t"), f(magic, "m"), f(diag, "d"), f(hoist, "h"))
}

/// Workgroup size (as the graph's `MATVEC_WG`).
const WG: u32 = 64;

/// Most workgroups per product (each strides over the rows).
const MAX_GROUPS: usize = 256;

/// Products per timed GPU batch.
const REPEAT: usize = 16;

/// Rows of the CPU's parallel tasks (rust-llm's `ROWS_PER_TASK`).
const ROWS_PER_TASK: usize = 16;

/// Qwen3-1.7B: hidden 2048, 16 query and 8 key/value heads of 128, MLP 6144, 28 layers.
const LAYER: [(&str, usize, usize); 7] =
    [("q", 2048, 2048), ("k", 1024, 2048), ("v", 1024, 2048), ("o", 2048, 2048), ("gate", 6144, 2048), ("up", 6144, 2048), ("down", 2048, 6144)];
const LAYERS: usize = 28;

struct Rand(u64);

impl Rand {
    /// Uniform in [−0.5, 0.5).
    fn next(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        ((self.0 >> 40) as f32 / (1u64 << 24) as f32) - 0.5
    }
}

/// Little-endian `u32` words of bytes (4 per word).
fn words(b: &[u8]) -> Vec<u32> {
    b.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}

/// Reorders row-major `Q4_0` blocks (4 words each) and scales for the `TILE` kernel with
/// `rows_per` rows per lane group: block `k = 4i + l` of row `g · rows_per + r` goes to uvec4
/// `((i · rows_per + r) · G + g) · 4 + l`, its scale to the same index, with
/// `G = ⌈rows / rows_per⌉`; the rest is zero.
fn tile_rows(words: &[u32], scales: &[f32], rows: usize, blocks: usize, rows_per: usize) -> (Vec<u32>, Vec<f32>) {
    let (groups, steps) = (rows.div_ceil(rows_per), blocks.div_ceil(4));
    let n = steps * rows_per * groups * 4;
    let (mut q, mut s) = (vec![0u32; n * 4], vec![0.0f32; n]);
    for row in 0..rows {
        let (g, r) = (row / rows_per, row % rows_per);
        for k in 0..blocks {
            let dst = (((k / 4) * rows_per + r) * groups + g) * 4 + k % 4;
            let src = row * blocks + k;
            q[4 * dst..4 * dst + 4].copy_from_slice(&words[4 * src..4 * src + 4]);
            s[dst] = scales[src];
        }
    }
    (q, s)
}

/// rust-llm's one-token product: row tasks of `ROWS_PER_TASK` on rust-math's pool.
fn cpu_matvec(m: &Q4Matrix, q: &[i8], s: &[f32], out: &mut [f32]) {
    parallel::for_each_chunk(out, ROWS_PER_TASK, |ci, chunk| {
        m.matvec_rows(ci * ROWS_PER_TASK, q, s, chunk).expect("shapes match");
    });
}

/// CPU time of one product with `threads` threads, from [`REPEAT`] back-to-back products after
/// an untimed one (the pool's workers then spin between products, as in generation).
fn cpu_batch(m: &Q4Matrix, q: &[i8], s: &[f32], out: &mut [f32], threads: usize) -> f64 {
    parallel::set_num_threads(threads);
    cpu_matvec(m, q, s, out);
    let t = Instant::now();
    for _ in 0..REPEAT {
        cpu_matvec(m, black_box(q), s, out);
    }
    t.elapsed().as_secs_f64() / REPEAT as f64
}

/// GPU time of one product, from a batch of [`REPEAT`].
fn batch(dev: &Device, k: &Kernel, groups: [u32; 3], args: &[KernelArg<'_>]) -> rust_vulkan::Result<f64> {
    let mut c = dev.commands()?;
    for _ in 0..REPEAT {
        c.dispatch(k, groups, args)?;
    }
    Ok(c.submit()?.as_secs_f64() / REPEAT as f64)
}

/// Weights and scales on the device.
type Weights = (Buffer<u32>, Buffer<f32>);

/// Best times in seconds: per variant, CPU with 1 and `T` threads.
struct Timing {
    gpu: Vec<f64>,
    cpu1: f64,
    cpu_t: f64,
}

fn bench(dev: &Device, kernels: &[Kernel], rows: usize, cols: usize, threads: usize, gpu_only: bool, rnd: &mut Rand) -> rust_vulkan::Result<Timing> {
    assert!(cols.is_multiple_of(BLOCK), "COLS must be a multiple of {BLOCK}");
    let blocks = cols / BLOCK;
    let values: Vec<f32> = (0..rows * cols).map(|_| rnd.next()).collect();
    let (mut packed, mut ws) = (Vec::new(), Vec::new());
    quantize_q4(&values, &mut packed, &mut ws).expect("finite");
    drop(values);
    let xv: Vec<f32> = (0..cols).map(|_| rnd.next()).collect();
    let (mut xq, mut xs) = (Vec::new(), Vec::new());
    quantize_q8(&xv, &mut xq, &mut xs).expect("finite");

    let wwords = words(&packed);
    let plain = (dev.upload(&wwords)?, dev.upload(&ws)?);
    let mut tiled: Vec<(u32, Weights)> = Vec::new();
    for &(r, tile, ..) in &VARIANTS {
        if tile && !tiled.iter().any(|(rr, _)| *rr == r) {
            let (q, s) = tile_rows(&wwords, &ws, rows, blocks, r as usize);
            tiled.push((r, (dev.upload(&q)?, dev.upload(&s)?)));
        }
    }
    drop(wwords);
    let xbytes: Vec<u8> = xq.iter().map(|&v| v as u8).collect();
    let gx = dev.upload(&words(&xbytes))?;
    let xf: Vec<f32> = xq.iter().map(|&v| f32::from(v)).collect();
    let gxf = dev.upload(&xf)?;
    let gxs = dev.upload(&xs)?;
    let mut go = dev.alloc::<f32>(rows)?;
    let m = Q4Matrix::from_parts(packed, ws, rows, cols).expect("valid parts");
    let mut expected = vec![0.0f32; rows];
    parallel::set_num_threads(1);
    cpu_matvec(&m, &xq, &xs, &mut expected);
    let mut out = vec![0.0f32; rows];
    let dims = [KernelArg::from(rows as u32), KernelArg::from(blocks as u32)];

    let mut t = Timing { gpu: vec![f64::INFINITY; VARIANTS.len()], cpu1: f64::INFINITY, cpu_t: f64::INFINITY };
    for _round in 0..7 {
        for (i, (&(r, tile, float, magic, diag, hoist), k)) in VARIANTS.iter().zip(kernels).enumerate() {
            go.zero()?;
            let groups = [rows.div_ceil((WG / 4 * r) as usize).min(MAX_GROUPS) as u32, 1, 1];
            let (bw, bs) = if tile { let b = &tiled.iter().find(|(rr, _)| *rr == r).expect("uploaded").1; (&b.0, &b.1) } else { (&plain.0, &plain.1) };
            let x = if float && !hoist { gxf.arg() } else { gx.arg() };
            let args = [bw.arg(), bs.arg(), x, gxs.arg(), go.arg(), dims[0], dims[1]];
            dev.run(k, groups, &args)?;
            go.copy_to_host(&mut out)?;
            let same = out.iter().zip(&expected).all(|(a, b)| a.to_bits() == b.to_bits());
            assert!(same || diag, "ROWS {r} TILE {tile} FLOAT {float} MAGIC {magic} HOIST {hoist}: the GPU result differs from the CPU's bits at {rows}×{cols}");
            t.gpu[i] = t.gpu[i].min(batch(dev, k, groups, &args)?);
        }
        if !gpu_only {
            t.cpu1 = t.cpu1.min(cpu_batch(&m, &xq, &xs, &mut out, 1));
            t.cpu_t = t.cpu_t.min(cpu_batch(&m, &xq, &xs, &mut out, threads));
            assert!(out.iter().zip(&expected).all(|(a, b)| a.to_bits() == b.to_bits()), "CPU results differ between thread counts");
        }
    }
    parallel::set_num_threads(parallel::DEFAULT_THREADS);
    Ok(t)
}

fn main() -> rust_vulkan::Result<()> {
    let (mut gpu_only, mut threads, mut dims) = (false, 4usize, Vec::new());
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--gpu-only" => gpu_only = true,
            "--threads" => threads = args.next().and_then(|v| v.parse().ok()).expect("--threads N"),
            _ => dims.push(a.parse::<usize>().expect("dimensions are integers")),
        }
    }
    assert!(dims.len().is_multiple_of(2), "give ROWS COLS pairs");
    let model = dims.is_empty();
    let shapes: Vec<(&str, usize, usize)> = if model { LAYER.to_vec() } else { dims.chunks(2).map(|c| ("", c[0], c[1])).collect() };

    let dev = Device::best()?;
    println!("{dev:?}");
    let kernels = VARIANTS
        .iter()
        .map(|&(r, tile, float, magic, diag, hoist)| {
            let flag = |b: bool| u32::from(b).to_string();
            let defines = [("WG", WG.to_string()), ("ROWS", r.to_string()), ("TILE", flag(tile)), ("FLOAT", flag(float)), ("MAGIC", flag(magic)), ("DIAG", flag(diag)), ("HOIST", flag(hoist))];
            let defines: Vec<(&str, &str)> = defines.iter().map(|(n, v)| (*n, v.as_str())).collect();
            dev.compile(SOURCE, &format!("q4_gemv_{r}_{tile}_{float}_{magic}_{diag}_{hoist}"), &defines)
        })
        .collect::<rust_vulkan::Result<Vec<_>>>()?;

    println!("µs per product (GPU, ROWS + i/f = integer/float block sums + t = tiled weights + m = exponent-bit conversion + d = diagnostic, wrong results + h = x loaded once per block; 1i = the graph's Q4_MATVEC up to v0.20.1, 4fh since v0.20.2); every other GPU result has the CPU's bits; GB/s of weights + scales (best checked variant)");
    print!("{:>16} {:>6} |", "shape", "MB");
    for v in &VARIANTS {
        print!(" {:>8}", label(v));
    }
    println!(" | {:>5} | {:>7} {:>7}", "GB/s", "CPU 1", format!("CPU {threads}"));

    let mut rnd = Rand(0x9e37_79b9_7f4a_7c15);
    let mut token = vec![0.0; VARIANTS.len()];
    let mut token_cpu = 0.0;
    for &(name, rows, cols) in &shapes {
        let t = bench(&dev, &kernels, rows, cols, threads, gpu_only, &mut rnd)?;
        let bytes = (rows * cols / 2 + 4 * rows * cols / BLOCK) as f64;
        let best = t.gpu.iter().zip(&VARIANTS).filter(|(_, v)| !v.4).map(|(g, _)| *g).fold(f64::INFINITY, f64::min);
        print!("{:>16} {:>6.2} |", format!("{name} {rows}×{cols}").trim_start(), bytes / 1e6);
        for g in &t.gpu {
            print!(" {:>8.1}", g * 1e6);
        }
        print!(" | {:>5.1} |", bytes / best / 1e9);
        if gpu_only {
            println!();
        } else {
            println!(" {:>7.1} {:>7.1}", t.cpu1 * 1e6, t.cpu_t * 1e6);
        }
        let times = if model { LAYERS as f64 } else { 1.0 };
        for (s, g) in token.iter_mut().zip(&t.gpu) {
            *s += times * g;
        }
        token_cpu += times * t.cpu1.min(t.cpu_t);
    }
    if model {
        print!("One token's layer products ({LAYERS} layers), ms: ");
        for (v, s) in VARIANTS.iter().zip(&token) {
            print!(" {} {:.1}", label(v), s * 1e3);
        }
        if !gpu_only {
            print!(" | CPU {:.1}", token_cpu * 1e3);
        }
        println!();
    }
    Ok(())
}
