//! Probes how a device rounds `fma`, `*`, `+` and an fma chain, against CPU candidates.
//!
//! For each GPU operation it counts how many results equal, bit for bit, the CPU's
//! correctly rounded `mul_add` (one rounding) and the unfused `(a·b) + c` (two roundings),
//! and the largest distance in ulp from the fused result. This tells whether a driver fuses
//! GLSL `fma`, and whether a GEMM's fma chain can equal the CPU loop.
//!
//! `cargo run -p rust-vulkan --release --example vk_float_probe`

use rust_vulkan::{Device, KernelArg};

const SOURCE: &str = r"#version 450
layout(local_size_x = 64) in;
layout(std430, binding = 0) readonly buffer BufA { float a[]; };
layout(std430, binding = 1) readonly buffer BufB { float b[]; };
#if USES_C
layout(std430, binding = 2) readonly buffer BufC { float c[]; };
layout(std430, binding = 3) writeonly buffer BufO { float o[]; };
#else
layout(std430, binding = 2) writeonly buffer BufO { float o[]; };
#endif
layout(push_constant) uniform P { uint n; } p;
void main() {
    uint i = gl_GlobalInvocationID.x;
    if (i >= p.n) return;
#if OP == 0
    o[i] = fma(a[i], b[i], c[i]);
#elif OP == 1
    precise float r = fma(a[i], b[i], c[i]);
    o[i] = r;
#elif OP == 2
    o[i] = a[i] * b[i] + c[i];
#elif OP == 3
    precise float m = a[i] * b[i];
    precise float r = m + c[i];
    o[i] = r;
#elif OP == 4
    precise float r = a[i] * b[i];
    o[i] = r;
#elif OP == 5
    precise float r = a[i] + b[i];
    o[i] = r;
#elif OP == 6
    float acc = 0.0;
    for (uint k = 0u; k < 16u; k++) acc = fma(a[16u * i + k], b[16u * i + k], acc);
    o[i] = acc;
#endif
}
";

struct Xorshift(u64);

impl Xorshift {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    /// Uniform in [-1, 1) on a 2⁻²³ grid, as `tests/ops_test.rs` makes GEMM inputs.
    fn grid(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1u64 << 23) as f32 - 1.0
    }
    /// A random sign, a full 24-bit significand and an exponent in [-8, 8].
    fn wide(&mut self) -> f32 {
        let r = self.next();
        let m = 1.0 + ((r >> 40) & 0x7f_ffff) as f32 / (1u64 << 23) as f32;
        let e = ((r >> 8) % 17) as i32 - 8;
        let s = if r & 1 == 0 { 1.0 } else { -1.0 };
        s * m * 2f32.powi(e)
    }
}

/// Distance in ulp, through the ordered integer form of the bits.
fn ulps(x: f32, y: f32) -> u64 {
    let key = |v: f32| {
        let b = v.to_bits() as i64;
        if b < 0x8000_0000 { b } else { 0x8000_0000 - b }
    };
    key(x).abs_diff(key(y))
}

fn main() -> rust_vulkan::Result<()> {
    let dev = Device::best()?;
    println!("{dev:?}");
    let n = 1 << 20;
    for (label, wide) in [("grid inputs (as the GEMM tests)", false), ("wide inputs (full significands, 2^-8..2^8)", true)] {
        let mut rng = Xorshift(0x9e37_79b9_7f4a_7c15);
        let mut make = |len: usize| (0..len).map(|_| if wide { rng.wide() } else { rng.grid() }).collect::<Vec<f32>>();
        let (a, b, c) = (make(n), make(n), make(n));
        let (da, db, dc) = (dev.upload(&a)?, dev.upload(&b)?, dev.upload(&c)?);
        println!("\n{label}");
        let names = ["fma(a,b,c)", "precise fma", "a*b + c", "precise a*b then + c", "precise a*b", "precise a+b", "fma chain, 16 terms"];
        for (op, name) in names.iter().enumerate() {
            let chain = op == 6;
            let uses_c = op <= 3;
            let len = if chain { n / 16 } else { n };
            let k = dev.compile(SOURCE, "probe", &[("OP", &op.to_string()), ("USES_C", if uses_c { "1" } else { "0" })])?;
            let out = dev.alloc::<f32>(len)?;
            let groups = (len as u32).div_ceil(64);
            if uses_c {
                dev.run(&k, [groups, 1, 1], &[da.arg(), db.arg(), dc.arg(), out.arg(), KernelArg::from(len as u32)])?;
            } else {
                dev.run(&k, [groups, 1, 1], &[da.arg(), db.arg(), out.arg(), KernelArg::from(len as u32)])?;
            }
            let got = out.download()?;
            // CPU candidates: one rounding (fused) and two roundings (unfused).
            let (fused, unfused): (Vec<f32>, Vec<f32>) = (0..len)
                .map(|i| match op {
                    0..=3 => (a[i].mul_add(b[i], c[i]), a[i] * b[i] + c[i]),
                    4 => (a[i] * b[i], a[i] * b[i]),
                    5 => (a[i] + b[i], a[i] + b[i]),
                    _ => {
                        let (mut f, mut u) = (0f32, 0f32);
                        for k in 16 * i..16 * i + 16 {
                            f = a[k].mul_add(b[k], f);
                            u += a[k] * b[k]; // two roundings: Rust never contracts to an FMA
                        }
                        (f, u)
                    }
                })
                .unzip();
            let eq = |r: &[f32]| got.iter().zip(r).filter(|(g, w)| g.to_bits() == w.to_bits()).count();
            let worst = got.iter().zip(&fused).map(|(&g, &w)| ulps(g, w)).max().unwrap_or(0);
            println!(
                "  {name:24} = fused {:7.3}%  = unfused {:7.3}%  max {worst} ulp from fused",
                100.0 * eq(&fused) as f64 / len as f64,
                100.0 * eq(&unfused) as f64 / len as f64,
            );
        }
    }
    Ok(())
}
