//! `Q8_0` matrix–vector product (one generated token through a quantised layer) on the GPU
//! against rust-math's CPU kernel (`Q8Matrix::matvec_rows`, as rust-llm calls it) with 1 and
//! `T` threads, interleaved per shape (best of the rounds).
//!
//! Every GPU result must have the CPU's exact bits: each block's integer sum is exact, its
//! term `sum · (s_w · s_x)` is multiplied, then added (no FMA) to lane `k mod 4` in increasing
//! `k`, and the row is `(l0 + l1) + (l2 + l3)`, exactly as in `rust_math::quant`. So each of a
//! row's four lanes is one thread's ordered chain; a thread keeps the lanes of `ROWS` rows,
//! so that it loads each block of `x` once for all of them. The weights are either in the
//! CPU's row-major order or reordered ([`tile_rows`]) so that the threads of a subgroup read
//! neighbouring `uvec4`s. A fixed grid of workgroups strides over the rows.
//!
//! "Ops" is the library's [`Ops::q8_matvec`] (the 64/4ft kernel), checked the same way; "Ops NM"
//! the same with parts of at most N MiB ([`OPS_LIMITS`]).
//!
//! "read" is a plain streaming read of the same quants (the bandwidth ceiling). The GPU only
//! reaches its clock under sustained work (Adreno 512: 16 MB alone 4.6 GB/s, 256 MB 10.6), so
//! kernel times come from batches of [`REPEAT`] products; "wall" is the host's
//! submit-and-wait time of one product by itself.
//!
//! `cargo run -p rust-vulkan --release --example vk_q8_gemv [-- [--gpu-only] [--threads T] ROWS COLS ...]`
//! (pairs; default: the per-layer matrices of Qwen3-1.7B and a 32768-row output head, and an
//! estimate of one token's products through all 28 layers).

use rust_math::parallel;
use rust_math::quant::{quantize_q8, Q8Matrix, BLOCK};
use rust_vulkan::{Buffer, Device, Kernel, KernelArg, Ops};
use std::hint::black_box;
use std::time::Instant;

const SOURCE: &str = r"#version 450
layout(local_size_x = WG) in;
layout(std430, binding = 0) readonly buffer Bq { uvec4 q[]; };   // weight quants, 2 per block
layout(std430, binding = 1) readonly buffer Bs { float s[]; };   // weight scales
layout(std430, binding = 2) readonly buffer Bx { uvec4 x[]; };   // vector quants, 2 per block
layout(std430, binding = 3) readonly buffer Bt { float xs[]; };  // vector scales
layout(std430, binding = 4) writeonly buffer Bo { float o[]; };
layout(push_constant) uniform P { uint rows; uint blocks; } p;

#if STREAM
void main() {
    uint n = 2 * p.rows * p.blocks;
    uvec4 a = uvec4(0);
    for (uint i = gl_GlobalInvocationID.x; i < n; i += gl_NumWorkGroups.x * WG) a += q[i];
    // Never true for these inputs; keeps the loads and every binding alive.
    if (a.x == 0x9e3779b9u && a.y == 0x7f4a7c15u) o[0] = s[0] + xs[0] + float(x[0].x);
}
#else
// The four signed bytes of a word.
ivec4 bytes4(uint a) {
    return ivec4(int(a << 24), int(a << 16), int(a << 8), int(a)) >> 24;
}

#if FLOAT
// Products of i8 values and their sums over a block are integers below 2^24, so float
// arithmetic (fused or not, in any order) gives the exact integer sum.
#define VEC vec4
#define SUM float
float dot4(uint a, vec4 vb) {
    return dot(vec4(bytes4(a)), vb);
}
#else
#define VEC ivec4
#define SUM int
int dot4(uint a, ivec4 vb) {
    ivec4 va = bytes4(a);
    return va.x * vb.x + va.y * vb.y + va.z * vb.z + va.w * vb.w;
}
#endif

// Dot product of 16 weight bytes with 16 unpacked vector values.
SUM dot16(uvec4 a, VEC b0, VEC b1, VEC b2, VEC b3) {
    return dot4(a.x, b0) + dot4(a.y, b1) + dot4(a.z, b2) + dot4(a.w, b3);
}

// Thread t keeps lane t mod 4 of the ROWS rows of group t / 4.
const uint RPW = uint(WG) / 4u * ROWS;
shared float lanes[WG * ROWS];

void main() {
    uint t = gl_LocalInvocationID.x;
    uint l = t % 4u;
    uint groups = (p.rows + ROWS - 1) / ROWS;
    for (uint r0 = gl_WorkGroupID.x * RPW; r0 < p.rows; r0 += gl_NumWorkGroups.x * RPW) {
        uint g = r0 / ROWS + t / 4u;
        uint first = g * ROWS;
        precise float acc[ROWS];
        for (uint r = 0; r < ROWS; r++) acc[r] = 0.0;
        if (first < p.rows) {
            uint n = min(uint(ROWS), p.rows - first);
            for (uint k = l; k < p.blocks; k += 4) {
                // Unpacked once for all ROWS rows.
                uvec4 x0 = x[2 * k], x1 = x[2 * k + 1];
                VEC v0 = VEC(bytes4(x0.x)), v1 = VEC(bytes4(x0.y)), v2 = VEC(bytes4(x0.z)), v3 = VEC(bytes4(x0.w));
                VEC v4 = VEC(bytes4(x1.x)), v5 = VEC(bytes4(x1.y)), v6 = VEC(bytes4(x1.z)), v7 = VEC(bytes4(x1.w));
                float sx = xs[k];
                for (uint r = 0; r < n; r++) {
#if TILE
                    uint i = (k / 4) * ROWS + r;
                    uint h0 = ((2 * i) * groups + g) * 4 + l, h1 = ((2 * i + 1) * groups + g) * 4 + l;
                    uint sb = (i * groups + g) * 4 + l;
#else
                    uint b = (first + r) * p.blocks + k;
                    uint h0 = 2 * b, h1 = 2 * b + 1, sb = b;
#endif
                    precise float scale = s[sb] * sx;
                    precise float term = float(dot16(q[h0], v0, v1, v2, v3) + dot16(q[h1], v4, v5, v6, v7)) * scale;
                    acc[r] = acc[r] + term;
                }
            }
        }
        for (uint r = 0; r < ROWS; r++) lanes[(t / 4u * ROWS + r) * 4 + l] = acc[r];
        barrier();
        for (uint i = t; i < RPW && r0 + i < p.rows; i += WG) {
            precise float res = (lanes[4 * i] + lanes[4 * i + 1]) + (lanes[4 * i + 2] + lanes[4 * i + 3]);
            o[r0 + i] = res;
        }
        barrier();
    }
}
#endif
";

/// `(WG, ROWS, TILE, FLOAT)`: workgroup size, rows per group of four lane threads, whether
/// the weights are in [`tile_rows`] order (otherwise the CPU's row-major order), and whether
/// block sums use float multiply-adds (otherwise 32-bit integer products).
const VARIANTS: [(u32, u32, bool, bool); 6] =
    [(64, 1, false, false), (64, 4, false, false), (64, 1, false, true), (64, 4, false, true), (128, 4, false, true), (64, 4, true, true)];

/// Part limits of the "Ops" columns ([`Ops::q8_weights_with_limit`]; 0 = the device's largest
/// buffer, as [`Ops::q8_weights`]): the tiled order puts a row group's consecutive blocks
/// `groups · 64` bytes apart, so smaller parts keep its reads closer together.
const OPS_LIMITS: [u64; 3] = [0, 16 << 20, 4 << 20];

/// Most workgroups per product (each strides over the rows).
const MAX_GROUPS: usize = 256;

/// The streaming read: workgroup size and workgroups (as in `vk_bandwidth`).
const STREAM: (u32, u32) = (128, 1024);

/// Products per timed GPU batch.
const REPEAT: usize = 16;

/// Rows of the CPU's parallel tasks (rust-llm's `ROWS_PER_TASK`).
const ROWS_PER_TASK: usize = 16;

/// Qwen3-1.7B: hidden 2048, 16 query and 8 key/value heads of 128, MLP 6144, 28 layers.
const LAYER: [(&str, usize, usize); 7] =
    [("q", 2048, 2048), ("k", 1024, 2048), ("v", 1024, 2048), ("o", 2048, 2048), ("gate", 6144, 2048), ("up", 6144, 2048), ("down", 2048, 6144)];
const LAYERS: usize = 28;
const HEAD: (&str, usize, usize) = ("head", 32768, 2048);

struct Rand(u64);

impl Rand {
    /// Uniform in [−0.5, 0.5).
    fn next(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        ((self.0 >> 40) as f32 / (1u64 << 24) as f32) - 0.5
    }
}

/// Little-endian `u32` words of `i8` quants (4 per word).
fn words(q: &[i8]) -> Vec<u32> {
    q.chunks_exact(4).map(|c| u32::from_le_bytes([c[0] as u8, c[1] as u8, c[2] as u8, c[3] as u8])).collect()
}

/// Reorders row-major `Q8_0` quants (as `u32` words) and scales for the `TILE` kernel with
/// `rows_per` rows per lane group: half `h` of block `k = 4i + l` of row `g · rows_per + r`
/// goes to uvec4 `(((i · rows_per + r) · 2 + h) · G + g) · 4 + l`, its scale to
/// `((i · rows_per + r) · G + g) · 4 + l`, with `G = ⌈rows / rows_per⌉`; the rest is zero.
fn tile_rows(words: &[u32], scales: &[f32], rows: usize, blocks: usize, rows_per: usize) -> (Vec<u32>, Vec<f32>) {
    let (groups, steps) = (rows.div_ceil(rows_per), blocks.div_ceil(4));
    let (mut q, mut s) = (vec![0u32; steps * rows_per * 2 * groups * 4 * 4], vec![0.0f32; steps * rows_per * groups * 4]);
    for row in 0..rows {
        let (g, r) = (row / rows_per, row % rows_per);
        for k in 0..blocks {
            let (i, l) = (k / 4, k % 4);
            for h in 0..2 {
                let dst = ((((i * rows_per + r) * 2 + h) * groups + g) * 4 + l) * 4;
                let src = ((row * blocks + k) * 2 + h) * 4;
                q[dst..dst + 4].copy_from_slice(&words[src..src + 4]);
            }
            s[((i * rows_per + r) * groups + g) * 4 + l] = scales[row * blocks + k];
        }
    }
    (q, s)
}

/// rust-llm's one-token product: row tasks of `ROWS_PER_TASK` on rust-math's pool.
fn cpu_matvec(m: &Q8Matrix, q: &[i8], s: &[f32], out: &mut [f32]) {
    parallel::for_each_chunk(out, ROWS_PER_TASK, |ci, chunk| {
        m.matvec_rows(ci * ROWS_PER_TASK, q, s, chunk).expect("shapes match");
    });
}

/// CPU time of one product with `threads` threads, from [`REPEAT`] back-to-back products
/// after an untimed one. As in generation, the pool's workers then spin between products:
/// a single product after a pause starts alone while the sleeping workers wake up
/// (0.5–1.4 ms on the phone), which made several threads look no faster than one.
fn cpu_batch(m: &Q8Matrix, q: &[i8], s: &[f32], out: &mut [f32], threads: usize) -> f64 {
    parallel::set_num_threads(threads);
    cpu_matvec(m, q, s, out);
    let t = Instant::now();
    for _ in 0..REPEAT {
        cpu_matvec(m, black_box(q), s, out);
    }
    t.elapsed().as_secs_f64() / REPEAT as f64
}

/// Best times in seconds.
struct Timing {
    gpu: Vec<f64>,
    ops: Vec<f64>,
    wall: Vec<f64>,
    stream: f64,
    cpu1: f64,
    cpu_t: f64,
}

/// GPU time of one product, from a batch of [`REPEAT`].
fn batch(dev: &Device, k: &Kernel, groups: [u32; 3], args: &[KernelArg<'_>]) -> rust_vulkan::Result<f64> {
    let mut c = dev.commands()?;
    for _ in 0..REPEAT {
        c.dispatch(k, groups, args)?;
    }
    Ok(c.submit()?.as_secs_f64() / REPEAT as f64)
}

/// Quants and scales on the device.
type Weights = (Buffer<u32>, Buffer<f32>);

/// The device and its compiled kernels (one per variant, and the streaming read).
struct Gpu {
    dev: Device,
    kernels: Vec<Kernel>,
    stream: Kernel,
    ops: Ops,
}

fn bench(gpu: &Gpu, rows: usize, cols: usize, threads: usize, gpu_only: bool, rnd: &mut Rand) -> rust_vulkan::Result<Timing> {
    let Gpu { dev, kernels, stream, ops } = gpu;
    assert!(cols.is_multiple_of(BLOCK), "COLS must be a multiple of {BLOCK}");
    let blocks = cols / BLOCK;
    let values: Vec<f32> = (0..rows * cols).map(|_| rnd.next()).collect();
    let (mut wq, mut ws) = (Vec::new(), Vec::new());
    quantize_q8(&values, &mut wq, &mut ws).expect("finite");
    drop(values);
    let xv: Vec<f32> = (0..cols).map(|_| rnd.next()).collect();
    let (mut xq, mut xs) = (Vec::new(), Vec::new());
    quantize_q8(&xv, &mut xq, &mut xs).expect("finite");

    let wwords = words(&wq);
    let plain = (dev.upload(&wwords)?, dev.upload(&ws)?);
    let mut tiled: Vec<(u32, Weights)> = Vec::new();
    for &(_, r, tile, _) in &VARIANTS {
        if tile && !tiled.iter().any(|(rr, _)| *rr == r) {
            let (q, s) = tile_rows(&wwords, &ws, rows, blocks, r as usize);
            tiled.push((r, (dev.upload(&q)?, dev.upload(&s)?)));
        }
    }
    drop(wwords);
    let (gx, gxs) = (dev.upload(&words(&xq))?, dev.upload(&xs)?);
    let ow = OPS_LIMITS.iter().map(|&l| match l {
        0 => ops.q8_weights(&wq, &ws, rows, cols),
        l => ops.q8_weights_with_limit(&wq, &ws, rows, cols, l),
    }).collect::<rust_vulkan::Result<Vec<_>>>()?;
    let mut ox = ops.q8_vector(cols)?;
    ox.upload(&xq, &xs)?;
    let mut go = dev.alloc::<f32>(rows)?;
    let m = Q8Matrix::from_parts(wq, ws, rows, cols).expect("valid parts");
    let mut expected = vec![0.0f32; rows];
    parallel::set_num_threads(1);
    cpu_matvec(&m, &xq, &xs, &mut expected);
    let mut out = vec![0.0f32; rows];
    let dims = [KernelArg::from(rows as u32), KernelArg::from(blocks as u32)];

    let n = VARIANTS.len();
    let mut t = Timing { gpu: vec![f64::INFINITY; n], ops: vec![f64::INFINITY; OPS_LIMITS.len()], wall: vec![f64::INFINITY; n], stream: f64::INFINITY, cpu1: f64::INFINITY, cpu_t: f64::INFINITY };
    for _round in 0..7 {
        for (i, (&(wg, r, tile, float), k)) in VARIANTS.iter().zip(kernels).enumerate() {
            go.zero()?;
            let groups = [rows.div_ceil((wg / 4 * r) as usize).min(MAX_GROUPS) as u32, 1, 1];
            let (bq, bs) = if tile { let b = &tiled.iter().find(|(rr, _)| *rr == r).expect("uploaded").1; (&b.0, &b.1) } else { (&plain.0, &plain.1) };
            let args = [bq.arg(), bs.arg(), gx.arg(), gxs.arg(), go.arg(), dims[0], dims[1]];
            let w = Instant::now();
            dev.run(k, groups, &args)?;
            t.wall[i] = t.wall[i].min(w.elapsed().as_secs_f64());
            go.copy_to_host(&mut out)?;
            let same = out.iter().zip(&expected).all(|(a, b)| a.to_bits() == b.to_bits());
            assert!(same, "WG {wg} ROWS {r} TILE {tile} FLOAT {float}: the GPU result differs from the CPU's bits at {rows}×{cols}");
            t.gpu[i] = t.gpu[i].min(batch(dev, k, groups, &args)?);
        }
        for (w, best) in ow.iter().zip(t.ops.iter_mut()) {
            go.zero()?;
            let mut c = dev.commands()?;
            ops.q8_matvec(&mut c, w, &ox, &go)?;
            c.submit()?;
            go.copy_to_host(&mut out)?;
            assert!(out.iter().zip(&expected).all(|(a, b)| a.to_bits() == b.to_bits()), "Ops::q8_matvec differs from the CPU's bits at {rows}×{cols}");
            let mut c = dev.commands()?;
            for _ in 0..REPEAT {
                ops.q8_matvec(&mut c, w, &ox, &go)?;
            }
            *best = best.min(c.submit()?.as_secs_f64() / REPEAT as f64);
        }
        let args = [plain.0.arg(), plain.1.arg(), gx.arg(), gxs.arg(), go.arg(), dims[0], dims[1]];
        t.stream = t.stream.min(batch(dev, stream, [STREAM.1, 1, 1], &args)?);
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
    let shapes: Vec<(&str, usize, usize)> =
        if model { LAYER.iter().chain([&HEAD]).copied().collect() } else { dims.chunks(2).map(|c| ("", c[0], c[1])).collect() };

    let dev = Device::best()?;
    println!("{dev:?}");
    let compile = |name: String, defines: &[(&str, String)]| {
        let defines: Vec<(&str, &str)> = defines.iter().map(|(n, v)| (*n, v.as_str())).collect();
        dev.compile(SOURCE, &name, &defines)
    };
    let kernels = VARIANTS
        .iter()
        .map(|&(wg, r, tile, float)| {
            let flag = |b: bool| u32::from(b).to_string();
            let defines = [("WG", wg.to_string()), ("ROWS", r.to_string()), ("TILE", flag(tile)), ("FLOAT", flag(float)), ("STREAM", "0".into())];
            compile(format!("q8_gemv_{wg}_{r}_{tile}_{float}"), &defines)
        })
        .collect::<rust_vulkan::Result<Vec<_>>>()?;
    let stream = compile("q8_stream".into(), &[("WG", STREAM.0.to_string()), ("ROWS", "1".into()), ("TILE", "0".into()), ("FLOAT", "0".into()), ("STREAM", "1".into())])?;
    let gpu = Gpu { dev: dev.clone(), kernels, stream, ops: Ops::new(&dev)? };
    gpu.ops.compile_all()?; // not inside the first measurement

    println!("µs per product (GPU, WG/ROWS, i/f = integer/float products, t = tiled weights); every GPU result has the CPU's bits; GB/s of quants + scales");
    print!("{:>16} {:>6} |", "shape", "MB");
    for &(wg, r, tile, float) in &VARIANTS {
        print!(" {:>8}", format!("{wg}/{r}{}{}", if float { "f" } else { "i" }, if tile { "t" } else { "" }));
    }
    for l in OPS_LIMITS {
        print!(" {:>8}", if l == 0 { "Ops".to_string() } else { format!("Ops {}M", l >> 20) });
    }
    println!(" | {:>5} {:>5} {:>7} | {:>7} {:>7} {:>5}", "GB/s", "read", "wall", "CPU 1", format!("CPU {threads}"), "GB/s");

    let mut rnd = Rand(0x9e37_79b9_7f4a_7c15);
    let (mut token_gpu, mut token_wall, mut token_cpu) = (0.0, 0.0, 0.0);
    for &(name, rows, cols) in &shapes {
        let t = bench(&gpu, rows, cols, threads, gpu_only, &mut rnd)?;
        let bytes = (rows * cols + 4 * rows * cols / BLOCK) as f64;
        let (bi, best) = t.gpu.iter().enumerate().fold((0, f64::INFINITY), |b, (i, &v)| if v < b.1 { (i, v) } else { b });
        print!("{:>16} {:>6.2} |", format!("{name} {rows}×{cols}").trim_start(), bytes / 1e6);
        for g in &t.gpu {
            print!(" {:>8.1}", g * 1e6);
        }
        for o in &t.ops {
            print!(" {:>8.1}", o * 1e6);
        }
        print!(" | {:>5.1} {:>5.1} {:>7.1} |", bytes / best / 1e9, (rows * cols) as f64 / t.stream / 1e9, t.wall[bi] * 1e6);
        if gpu_only {
            println!();
        } else {
            println!(" {:>7.1} {:>7.1} {:>5.1}", t.cpu1 * 1e6, t.cpu_t * 1e6, bytes / t.cpu1.min(t.cpu_t) / 1e9);
        }
        let times = if model && name != HEAD.0 { LAYERS as f64 } else { 1.0 };
        token_gpu += times * best;
        token_wall += times * t.wall[bi];
        token_cpu += times * t.cpu1.min(t.cpu_t);
    }
    if model {
        let ms = |s: f64| format!("{:.1} ms ({:.1} tokens/s)", s * 1e3, 1.0 / s);
        println!("One token's products ({LAYERS} layers + head): GPU {}, one submit per product {}", ms(token_gpu), ms(token_wall));
        if !gpu_only {
            println!("{:>42} CPU {}", "", ms(token_cpu));
        }
    }
    Ok(())
}
