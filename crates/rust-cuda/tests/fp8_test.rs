//! FP8 (stage A2): the host formats (`rust_cuda::fp8`) against an independent exact-rational
//! reference (`tests/fixtures/gen_fp8_fixtures.py`), which runs everywhere; and on a GPU of
//! compute capability 8.9+ the conversion kernels (bit for bit against the host) and the FP8
//! GEMM (against an f64 product of the decoded codes). Without CUDA or FP8 tensor cores the
//! GPU tests skip (below 8.9 also with `RUST_CUDA_REQUIRED=1`, which then only needs CUDA).

use rust_cuda::{Bf16, Device, DeviceBuffer, Epilogue, Error, Fp8Format, Fp8Operand, Fp8Scale, Gemm, GroupScales, Ops, Output, RmsBackward, FP8_SCALE_LEN};
use rust_math::Rng;
use std::sync::OnceLock;

const CASES: &str = include_str!("fixtures/fp8_cases.txt");

fn format(name: &str) -> Fp8Format {
    match name {
        "e4m3" => Fp8Format::E4M3,
        "e5m2" => Fp8Format::E5M2,
        _ => panic!("unknown format {name}"),
    }
}

#[test]
fn codes_decode_as_the_reference() {
    let mut seen = 0;
    for line in CASES.lines().filter(|l| l.starts_with("decode ")) {
        let f: Vec<&str> = line.split(' ').collect();
        let (fmt, code) = (format(f[1]), f[2].parse::<u8>().unwrap());
        let got = fmt.decode(code);
        match f[3] {
            "nan" => assert!(got.is_nan(), "{line}: {got}"),
            "inf" => assert_eq!(got, f32::INFINITY, "{line}"),
            "-inf" => assert_eq!(got, f32::NEG_INFINITY, "{line}"),
            bits => assert_eq!(got.to_bits(), u32::from_str_radix(bits, 16).unwrap(), "{line}: {got}"),
        }
        seen += 1;
    }
    assert_eq!(seen, 512);
    assert_eq!((Fp8Format::E4M3.max(), Fp8Format::E5M2.max()), (448.0, 57_344.0));
}

#[test]
fn values_encode_as_the_reference() {
    let mut seen = 0;
    for line in CASES.lines().filter(|l| l.starts_with("encode ")) {
        let f: Vec<&str> = line.split(' ').collect();
        let fmt = format(f[1]);
        let x = f32::from_bits(u32::from_str_radix(f[2], 16).unwrap());
        assert_eq!(fmt.encode(x), f[3].parse::<u8>().unwrap(), "{line}: {x:e}");
        seen += 1;
    }
    assert!(seen > 6000, "{seen}");
    // every finite code is its own encoding
    for fmt in [Fp8Format::E4M3, Fp8Format::E5M2] {
        for code in 0..=255u8 {
            let v = fmt.decode(code);
            if v.is_finite() {
                assert_eq!(fmt.encode(v), code, "{fmt:?} {code}");
            }
        }
    }
}

#[test]
fn scales_are_powers_of_two_that_fit() {
    for fmt in [Fp8Format::E4M3, Fp8Format::E5M2] {
        for amax in [1e-30f32, 3e-5, 0.37, 1.0, 2.0, 448.0, 449.0, 57_344.0, 1e20] {
            let q = fmt.scale_for(amax);
            assert_eq!(q.to_bits() & 0x007f_ffff, 0, "{amax}: {q} is a power of two");
            assert!(amax * q <= fmt.max() && amax * q * 2.0 > fmt.max(), "{fmt:?} {amax}: {q}");
        }
        for amax in [0.0, f32::INFINITY, f32::NAN, -1.0] {
            assert_eq!(fmt.scale_for(amax), 1.0);
        }
        assert_eq!(fmt.scale_for(1e-45), 2f32.powi(127), "clamped");
    }
    assert_eq!(Fp8Format::E4M3.scale_for(1.0), 256.0);
    assert_eq!(Fp8Format::E5M2.scale_for(1.0), 32_768.0);
}

// ---------------------------------------------------------------- GPU

/// Kernels on a device with FP8 tensor cores, or `None` (skipped).
fn ops() -> Option<Ops> {
    let skip = |msg: String| {
        if std::env::var("RUST_CUDA_REQUIRED").as_deref() == Ok("1") {
            panic!("{msg}");
        }
        static ONCE: OnceLock<()> = OnceLock::new();
        ONCE.get_or_init(|| eprintln!("skipped: {msg}"));
        None
    };
    match Device::new(0) {
        Ok(d) => {
            let ops = Ops::new(&d).unwrap();
            if ops.has_fp8() {
                return Some(ops);
            }
            // below 8.9 the FP8 entry points refuse; the tests skip even with
            // RUST_CUDA_REQUIRED=1, which only asks for a working CUDA (as bf16_test below 8.0)
            let x = d.alloc::<f32>(8).unwrap();
            let mut s = d.alloc::<f32>(FP8_SCALE_LEN).unwrap();
            let err = ops.fp8_scale(&x, Fp8Format::E4M3, &mut s).unwrap_err();
            assert!(matches!(&err, Error::Config(m) if m.contains("requires sm_89+ (this GPU: sm_")), "{err}");
            // every test says so (colab_t4.sh counts skipped tests by this line)
            eprintln!("skipped on {} ({}): the FP8 kernels need sm_89+", d.info().sm(), d.info().name);
            None
        }
        Err(Error::Unavailable(msg)) => skip(msg),
        Err(e) => panic!("{e}"),
    }
}

fn rand(n: usize, seed: u64, range: f32) -> Vec<f32> {
    let mut rng = Rng::new(seed);
    (0..n).map(|_| rng.uniform(-range, range).unwrap()).collect()
}

/// Scale and codes of `x` (rows of `cols`) on the device, optionally transposed.
fn quantize(ops: &Ops, x: &[f32], cols: usize, fmt: Fp8Format, transpose: bool) -> (DeviceBuffer<u8>, DeviceBuffer<f32>) {
    let dev = ops.device();
    let xd = dev.upload(x).unwrap();
    let mut scale = dev.alloc::<f32>(FP8_SCALE_LEN).unwrap();
    ops.fp8_scale(&xd, fmt, &mut scale).unwrap();
    let mut y = dev.alloc::<u8>(x.len()).unwrap();
    ops.fp8_cast(&xd, cols, &scale, fmt, &mut y, transpose).unwrap();
    (y, scale)
}

#[test]
fn scale_and_cast_match_the_host() {
    let Some(ops) = ops() else { return };
    let dev = ops.device();
    for (rows, cols, range, seed) in [(70, 45, 3.0, 1), (256, 512, 0.01, 2), (1, 1, 1000.0, 3), (33, 1000, 1e5, 4)] {
        let mut x = rand(rows * cols, seed, range);
        let at = seed as usize % x.len();
        x[at] = -range * 1.5; // the largest magnitude is negative
        let amax = x.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        for fmt in [Fp8Format::E4M3, Fp8Format::E5M2] {
            let q = fmt.scale_for(amax);
            for transpose in [false, true] {
                let (y, scale) = quantize(&ops, &x, cols, fmt, transpose);
                assert_eq!(scale.download().unwrap(), [q, 1.0 / q, amax], "{fmt:?} {rows}×{cols}");
                let y = y.download().unwrap();
                for r in 0..rows {
                    for c in 0..cols {
                        let at = if transpose { c * rows + r } else { r * cols + c };
                        assert_eq!(y[at], fmt.encode(x[r * cols + c] * q), "{fmt:?} {transpose} ({r}, {c})");
                    }
                }
            }
            // bf16 input: the same as its f32 value
            let x16: Vec<Bf16> = x.iter().map(|&v| Bf16::from_f32(v)).collect();
            let xd = dev.upload(&x16).unwrap();
            let mut scale = dev.alloc::<f32>(FP8_SCALE_LEN).unwrap();
            ops.fp8_scale(&xd, fmt, &mut scale).unwrap();
            let amax16 = x16.iter().fold(0.0f32, |m, v| m.max(v.to_f32().abs()));
            let q16 = fmt.scale_for(amax16);
            assert_eq!(scale.download().unwrap(), [q16, 1.0 / q16, amax16]);
            let mut y = dev.alloc::<u8>(x.len()).unwrap();
            ops.fp8_cast(&xd, cols, &scale, fmt, &mut y, false).unwrap();
            let want: Vec<u8> = x16.iter().map(|v| fmt.encode(v.to_f32() * q16)).collect();
            assert_eq!(y.download().unwrap(), want);
        }
    }
    // an all-zero tensor has scale 1
    let zeros = dev.upload(&[0.0f32; 40]).unwrap();
    let mut scale = dev.alloc::<f32>(FP8_SCALE_LEN).unwrap();
    ops.fp8_scale(&zeros, Fp8Format::E4M3, &mut scale).unwrap();
    assert_eq!(scale.download().unwrap(), [1.0, 1.0, 0.0]);
}

/// `alpha · sa · sb · A·Bᵀ (+ beta · C)` in f64 from the codes, and the error bound of every
/// output: the FP8 mma keeps 13 fraction bits of its largest term (the accumulator input
/// included) and truncates the rest, and the kernel promotes to f32 once per K tile of 64
/// (two chained mma), so a tile is off by less than `2⁻¹³ · (32·M₁ + 33·max(S₁, M₂))` (M: the
/// largest |product| of each half, S₁: the first half's Σ|product|; see gemm_fp8.cu). The
/// bound here is twice that, plus `1e-6 · Σ|a·b|` for the f32 adds; a layout error is off by
/// O(Σ|a·b|). It is a worst case: the promotion itself is checked on positive products.
#[allow(clippy::too_many_arguments)]
fn reference(a: &[u8], fa: Fp8Format, sa: f32, b: &[u8], fb: Fp8Format, sb: f32, [m, n, k]: [usize; 3], alpha: f32) -> (Vec<f64>, Vec<f64>) {
    let (mut out, mut bound) = (vec![0.0; m * n], vec![0.0; m * n]);
    for i in 0..m {
        for j in 0..n {
            let products: Vec<f64> = (0..k).map(|p| f64::from(fa.decode(a[i * k + p])) * f64::from(fb.decode(b[j * k + p]))).collect();
            let (mut sum, mut magnitude, mut mma) = (0.0, 0.0, 0.0);
            for tile in products.chunks(64) {
                let (first, second) = tile.split_at(tile.len().min(32));
                let max = |h: &[f64]| h.iter().fold(0.0f64, |m, v| m.max(v.abs()));
                let s1: f64 = first.iter().map(|v| v.abs()).sum();
                mma += 32.0 * max(first) + 33.0 * s1.max(max(second));
                sum += tile.iter().sum::<f64>();
                magnitude += tile.iter().map(|v| v.abs()).sum::<f64>();
            }
            let s = (f64::from(alpha) * f64::from(sa) * f64::from(sb)).abs();
            out[i * n + j] = sum * f64::from(alpha) * f64::from(sa) * f64::from(sb);
            bound[i * n + j] = s * (2.0 * mma * (-13.0f64).exp2() + 1e-6 * magnitude);
        }
    }
    (out, bound)
}

fn check_close(got: &[f32], want: &[f64], bound: &[f64], what: &str) {
    for (i, ((&g, &w), &b)) in got.iter().zip(want).zip(bound).enumerate() {
        assert!((f64::from(g) - w).abs() <= b + 1e-30, "{what}: output {i}: {g} vs {w} (bound {b:e})");
    }
}

#[test]
fn gemm_fp8_matches_the_decoded_product() {
    let Some(ops) = ops() else { return };
    let dev = ops.device();
    let formats = [Fp8Format::E4M3, Fp8Format::E5M2];
    // tile-sized, ragged m/n, a long K (split-K on a few tiles), a K that is not a multiple of 64
    // the last: positive products over a long K, which needs the promotion to f32
    for (m, n, k, positive) in [(128, 128, 64, false), (200, 136, 272, false), (64, 48, 4096, false), (130, 260, 80, false), (64, 64, 8192, true)] {
        for fa in formats {
            for fb in formats {
                let mut x = rand(m * k, (m + k) as u64, 2.0);
                let mut w = rand(n * k, (n * 3 + k) as u64, 0.05);
                if positive {
                    x.iter_mut().chain(w.iter_mut()).for_each(|v| *v = v.abs());
                }
                let (a, sa) = quantize(&ops, &x, k, fa, false);
                let (b, sb) = quantize(&ops, &w, k, fb, false);
                let (ah, bh) = (a.download().unwrap(), b.download().unwrap());
                let (sah, sbh) = (sa.download().unwrap()[1], sb.download().unwrap()[1]);
                let g = Gemm::new(m, n, k).trans_b().scale(0.5, 0.0);
                let mut c = dev.alloc::<f32>(m * n).unwrap();
                let op = |data, format, scale| Fp8Operand { data, format, scale: Fp8Scale::Tensor(scale) };
                ops.gemm_fp8(&g, op(&a, fa, &sa), op(&b, fb, &sb), Output::F32(&mut c), Epilogue::Plain).unwrap();
                let got = c.download().unwrap();
                let (want, mag) = reference(&ah, fa, sah, &bh, fb, sbh, [m, n, k], 0.5);
                check_close(&got, &want, &mag, &format!("{m}×{n}×{k} {fa:?}·{fb:?}"));
                if positive {
                    // the truncation is a bias: chained through 128 tiles it reached 2.2e-3
                    // (measured, L40S); promoted once per tile it stays near 2e-4
                    let rel = got.iter().zip(&want).map(|(&g, &w)| (f64::from(g) - w).abs() / w).fold(0.0, f64::max);
                    assert!(rel <= (-11.0f64).exp2(), "{fa:?}·{fb:?}: relative error {rel:e} over K = {k}");
                }
                // deterministic
                let mut again = dev.alloc::<f32>(m * n).unwrap();
                ops.gemm_fp8(&g, op(&a, fa, &sa), op(&b, fb, &sb), Output::F32(&mut again), Epilogue::Plain).unwrap();
                assert_eq!(again.download().unwrap().iter().map(|v| v.to_bits()).collect::<Vec<_>>(), got.iter().map(|v| v.to_bits()).collect::<Vec<_>>());
            }
        }
    }
}

#[test]
fn gemm_fp8_outputs_bf16_accumulates_and_batches() {
    let Some(ops) = ops() else { return };
    let dev = ops.device();
    let (m, n, k, batch) = (96, 80, 160, 3);
    let fmt = Fp8Format::E4M3;
    let a: Vec<u8> = rand(batch * m * k, 11, 400.0).iter().map(|&v| fmt.encode(v)).collect();
    let b: Vec<u8> = rand(batch * n * k, 12, 400.0).iter().map(|&v| fmt.encode(v)).collect();
    let (ad, bd) = (dev.upload(&a).unwrap(), dev.upload(&b).unwrap());
    let op = |data| Fp8Operand { data, format: fmt, scale: Fp8Scale::None };
    // batched f32 with beta
    let c0 = rand(batch * m * n, 13, 1.0);
    let mut c = dev.upload(&c0).unwrap();
    let g = Gemm::new(m, n, k).trans_b().batched(batch).scale(1e-4, 0.5);
    ops.gemm_fp8(&g, op(&ad), op(&bd), Output::F32(&mut c), Epilogue::Plain).unwrap();
    let got = c.download().unwrap();
    for z in 0..batch {
        let (want, mag) = reference(&a[z * m * k..][..m * k], fmt, 1.0, &b[z * n * k..][..n * k], fmt, 1.0, [m, n, k], 1e-4);
        let want: Vec<f64> = want.iter().zip(&c0[z * m * n..]).map(|(w, &c)| w + 0.5 * f64::from(c)).collect();
        let mag: Vec<f64> = mag.iter().map(|s| s + 1e-6).collect(); // the f32 C term
        check_close(&got[z * m * n..][..m * n], &want, &mag, &format!("batch {z}"));
    }
    // bf16 C: the f32 result rounded once
    let g1 = Gemm::new(m, n, k).trans_b().scale(1e-4, 0.0);
    let mut c32 = dev.alloc::<f32>(m * n).unwrap();
    let mut c16 = dev.alloc::<Bf16>(m * n).unwrap();
    ops.gemm_fp8(&g1, op(&ad), op(&bd), Output::F32(&mut c32), Epilogue::Plain).unwrap();
    ops.gemm_fp8(&g1, op(&ad), op(&bd), Output::Bf16(&mut c16), Epilogue::Plain).unwrap();
    let want: Vec<Bf16> = c32.download().unwrap().iter().map(|&v| Bf16::from_f32(v)).collect();
    assert_eq!(c16.download().unwrap(), want);
}

#[test]
fn gemm_fp8_rejects_bad_arguments() {
    let Some(ops) = ops() else { return };
    let dev = ops.device();
    let a = dev.alloc::<u8>(64 * 64).unwrap();
    let mut c = dev.alloc::<f32>(64 * 64).unwrap();
    let mut c16 = dev.alloc::<Bf16>(64 * 64).unwrap();
    let short = dev.alloc::<f32>(2).unwrap();
    let op = |scale| Fp8Operand { data: &a, format: Fp8Format::E4M3, scale };
    let good = Gemm::new(64, 64, 64).trans_b();
    assert!(ops.gemm_fp8(&good, op(Fp8Scale::None), op(Fp8Scale::None), Output::F32(&mut c), Epilogue::Plain).is_ok());
    for g in [Gemm::new(64, 64, 64), Gemm::new(64, 64, 64).trans_a().trans_b(), Gemm::new(64, 64, 56).trans_b(), Gemm::new(64, 64, 64).trans_b().offsets(8, 0, 0)] {
        assert!(matches!(ops.gemm_fp8(&g, op(Fp8Scale::None), op(Fp8Scale::None), Output::F32(&mut c), Epilogue::Plain), Err(Error::Config(_))), "{g:?}");
    }
    assert!(matches!(ops.gemm_fp8(&good.scale(1.0, 1.0), op(Fp8Scale::None), op(Fp8Scale::None), Output::Bf16(&mut c16), Epilogue::Plain), Err(Error::Config(_))));
    assert!(matches!(ops.gemm_fp8(&good, op(Fp8Scale::Tensor(&short)), op(Fp8Scale::None), Output::F32(&mut c), Epilogue::Plain), Err(Error::Config(_))));
    let big = Gemm::new(65, 64, 64).trans_b();
    assert!(matches!(ops.gemm_fp8(&big, op(Fp8Scale::None), op(Fp8Scale::None), Output::F32(&mut c), Epilogue::Plain), Err(Error::Config(_))), "A too short");
    // conversion arguments
    let x = dev.alloc::<f32>(60).unwrap();
    let mut y = dev.alloc::<u8>(60).unwrap();
    let mut scale = dev.alloc::<f32>(FP8_SCALE_LEN).unwrap();
    assert!(matches!(ops.fp8_cast(&x, 7, &scale, Fp8Format::E4M3, &mut y, false), Err(Error::Config(_))), "not rows of 7");
    assert!(matches!(ops.fp8_cast(&x, 6, &short, Fp8Format::E4M3, &mut y, false), Err(Error::Config(_))));
    let mut y2 = dev.alloc::<u8>(59).unwrap();
    assert!(matches!(ops.fp8_cast(&x, 6, &scale, Fp8Format::E4M3, &mut y2, false), Err(Error::Config(_))));
    let mut short_mut = dev.alloc::<f32>(2).unwrap();
    assert!(matches!(ops.fp8_scale(&x, Fp8Format::E4M3, &mut short_mut), Err(Error::Config(_))));
    assert!(ops.fp8_scale(&x, Fp8Format::E4M3, &mut scale).is_ok());
}

fn e4m3<'a>(data: &'a DeviceBuffer<u8>, scale: &'a DeviceBuffer<f32>) -> Fp8Operand<'a> {
    Fp8Operand { data, format: Fp8Format::E4M3, scale: Fp8Scale::Tensor(scale) }
}

fn bits(x: &[f32]) -> Vec<u32> {
    x.iter().map(|v| v.to_bits()).collect()
}

/// The FP8 product's fused epilogues (the bf16 kernels' code, on the dequantised sums) give
/// the bits of an unfused FP8 product followed by the separate ops.
#[test]
fn fp8_epilogues_give_the_bits_of_the_separate_ops() {
    let Some(ops) = ops() else { return };
    let dev = ops.device();
    let f = Fp8Format::E4M3;
    let op = e4m3;
    // ragged (n % 4 ≠ 0, partial tiles) and whole tiles; K < 512 is never split
    for (m, n, k) in [(200, 333, 80), (256, 256, 64), (70, 44, 448)] {
        let (a, sa) = quantize(&ops, &rand(m * k, 1, 2.0), k, f, false);
        let (b, sb) = quantize(&ops, &rand(n * k, 2, 0.1), k, f, false);
        let g = Gemm::new(m, n, k).trans_b();
        let case = format!("{m}×{n}×{k}");
        let zeros = || dev.alloc::<f32>(m * n).unwrap();
        let mut product = zeros();
        ops.gemm_fp8(&g, op(&a, &sa), op(&b, &sb), (&mut product).into(), Epilogue::Plain).unwrap();
        let x = dev.upload(&rand(m * n, 3, 1.0)).unwrap();
        let gate = dev.upload(&rand(m * n, 4, 6.0)).unwrap();
        let up_ = dev.upload(&rand(m * n, 5, 1.0)).unwrap();
        for p in [0.0, 0.3] {
            let mut tmp = dev.upload(&product.download().unwrap()).unwrap();
            if p > 0.0 {
                ops.dropout_in_place(&mut tmp, p, 77).unwrap();
            }
            let (mut separate, mut fused) = (zeros(), zeros());
            ops.add(&x, &tmp, &mut separate).unwrap();
            ops.gemm_fp8(&g, op(&a, &sa), op(&b, &sb), (&mut fused).into(), Epilogue::Residual { x: &x, p, seed: 77 }).unwrap();
            assert_eq!(bits(&fused.download().unwrap()), bits(&separate.download().unwrap()), "residual p {p}, {case}");
        }
        let (mut h, mut u, mut h_fused) = (zeros(), zeros(), zeros());
        ops.silu_mul(&gate, &product, &mut h).unwrap();
        ops.gemm_fp8(&g, op(&a, &sa), op(&b, &sb), (&mut u).into(), Epilogue::SwiGlu { gate: (&gate).into(), h: (&mut h_fused).into() }).unwrap();
        assert_eq!(bits(&u.download().unwrap()), bits(&product.download().unwrap()), "SwiGLU product, {case}");
        assert_eq!(bits(&h_fused.download().unwrap()), bits(&h.download().unwrap()), "SwiGLU, {case}");
        let (mut dg, mut du, mut dg_fused, mut du_fused) = (zeros(), zeros(), zeros(), zeros());
        ops.silu_mul_backward(&gate, &up_, &product, &mut dg, &mut du).unwrap();
        let swiglu = Epilogue::SwiGluBackward { gate: (&gate).into(), up: (&up_).into(), d_up: (&mut du_fused).into() };
        ops.gemm_fp8(&g, op(&a, &sa), op(&b, &sb), (&mut dg_fused).into(), swiglu).unwrap();
        assert_eq!(bits(&dg_fused.download().unwrap()), bits(&dg.download().unwrap()), "SwiGLU backward d(gate), {case}");
        assert_eq!(bits(&du_fused.download().unwrap()), bits(&du.download().unwrap()), "SwiGLU backward d(up), {case}");
        // a bf16 output is the f32 one rounded once
        let mut c16 = dev.alloc::<Bf16>(m * n).unwrap();
        ops.gemm_fp8(&g, op(&a, &sa), op(&b, &sb), (&mut c16).into(), Epilogue::Plain).unwrap();
        let want: Vec<Bf16> = product.download().unwrap().iter().map(|&v| Bf16::from_f32(v)).collect();
        assert_eq!(c16.download().unwrap(), want, "bf16 C, {case}");
    }
    // RoPE on the first two thirds of the columns (q and k of a packed q/k/v product)
    let (b, t, heads, hd, k) = (2, 70, 3, 64, 48);
    let (m, n) = (b * t, 3 * heads * hd);
    let rope = rust_grad::nn::Rope::<f32>::new(hd, t, 10_000.0).unwrap();
    let tables = ops.rope_tables(rope.cos().as_slice(), rope.sin().as_slice(), hd / 2).unwrap();
    let (a, sa) = quantize(&ops, &rand(m * k, 6, 1.0), k, f, false);
    let (w, sw) = quantize(&ops, &rand(n * k, 7, 1.0), k, f, false);
    let g = Gemm::new(m, n, k).trans_b();
    let (mut separate, mut fused) = (dev.alloc::<f32>(m * n).unwrap(), dev.alloc::<f32>(m * n).unwrap());
    ops.gemm_fp8(&g, op(&a, &sa), op(&w, &sw), (&mut separate).into(), Epilogue::Plain).unwrap();
    let mut rotated = separate.download().unwrap();
    for r in 0..m {
        // the separate RoPE on the q and k columns of each row
        let mut qk = dev.upload(&rotated[r * n..][..2 * heads * hd]).unwrap();
        ops.rope(&mut qk, &tables, [1, 1, 2 * heads, hd], r % t, false).unwrap();
        rotated[r * n..][..2 * heads * hd].copy_from_slice(&qk.download().unwrap());
    }
    ops.gemm_fp8(&g, op(&a, &sa), op(&w, &sw), (&mut fused).into(), Epilogue::Rope { tables: &tables, t, columns: 2 * heads * hd }).unwrap();
    assert_eq!(bits(&fused.download().unwrap()), bits(&rotated), "RoPE");
    // a fused epilogue needs beta 0
    let mut c = dev.alloc::<f32>(m * n).unwrap();
    let bad = Epilogue::Residual { x: &separate, p: 0.0, seed: 0 };
    assert!(matches!(ops.gemm_fp8(&g.accumulate(), op(&a, &sa), op(&w, &sw), (&mut c).into(), bad), Err(Error::Config(_))));
}

/// The FP8 product fused with an RMSNorm's backward pass (the model's d(x) products) gives
/// the bits of the separate product, backward pass and dropout.
#[test]
fn fp8_rms_backward_gives_the_bits_of_the_separate_ops() {
    let Some(ops) = ops() else { return };
    let dev = ops.device();
    let f = Fp8Format::E4M3;
    let op = e4m3;
    // split over K, unsplit, a row width without the one-pass kernel (d not a multiple of 4)
    for (rows, d, k) in [(64, 96, 4096), (256, 512, 64), (40, 10, 1024), (16, 576, 2048)] {
        let (a, sa) = quantize(&ops, &rand(rows * k, 1, 1.0), k, f, false);
        let (b, sb) = quantize(&ops, &rand(d * k, 2, 0.05), k, f, false);
        let x = dev.upload(&rand(rows * d, 3, 1.0)).unwrap();
        let w = dev.upload(&rand(d, 4, 0.5).iter().map(|v| 1.0 + v).collect::<Vec<f32>>()).unwrap();
        let (mut y, mut rstd) = (dev.alloc::<f32>(rows * d).unwrap(), dev.alloc::<f32>(rows).unwrap());
        ops.rms_norm(&x, &w, &mut y, &mut rstd, 1e-5).unwrap();
        let (dy0, dx0, dw0) = (rand(rows * d, 5, 1.0), rand(rows * d, 6, 1.0), rand(d, 7, 1.0));
        for (g, add, p) in [(Gemm::new(rows, d, k).trans_b(), false, 0.0), (Gemm::new(rows, d, k).trans_b().accumulate().scale(0.5, 1.0), true, 0.25)] {
            let seed = 99;
            let (mut dy, mut dx, mut dw) = (dev.upload(&dy0).unwrap(), dev.upload(&dx0).unwrap(), dev.upload(&dw0).unwrap());
            ops.gemm_fp8(&g, op(&a, &sa), op(&b, &sb), (&mut dy).into(), Epilogue::Plain).unwrap();
            if add {
                ops.rms_norm_backward_add(&x, &w, &rstd, &dy, &mut dx, &mut dw).unwrap();
            } else {
                ops.rms_norm_backward(&x, &w, &rstd, &dy, &mut dx, &mut dw).unwrap();
            }
            let mut z = dev.alloc::<Bf16>(rows * d).unwrap();
            ops.dropout(&dx, &mut z, p, seed).unwrap();
            let (mut dy2, mut dx2, mut dw2) = (dev.upload(&dy0).unwrap(), dev.upload(&dx0).unwrap(), dev.upload(&dw0).unwrap());
            let mut z2 = dev.alloc::<Bf16>(rows * d).unwrap();
            let norm = RmsBackward { x: &x, w: &w, rstd: &rstd, dx: &mut dx2, dw: &mut dw2, add, dropout: Some(((&mut z2).into(), p, seed)) };
            ops.gemm_fp8_rms_backward(&g, op(&a, &sa), op(&b, &sb), &mut dy2, norm).unwrap();
            let what = format!("{rows}×{d}×{k} {g:?}");
            assert_eq!(bits(&dx2.download().unwrap()), bits(&dx.download().unwrap()), "dx {what}");
            assert_eq!(bits(&dw2.download().unwrap()), bits(&dw.download().unwrap()), "dw {what}");
            assert_eq!(z2.download().unwrap(), z.download().unwrap(), "z {what}");
        }
    }
}

/// Rows whose groups of 64 columns differ in magnitude by up to 10⁶ (where one scale per
/// tensor would flush the small groups to zero).
fn uneven(rows: usize, cols: usize, seed: u64) -> Vec<f32> {
    let mut rng = Rng::new(seed);
    let mut x = rand(rows * cols, seed + 1, 1.0);
    for r in 0..rows {
        for g in 0..cols.div_ceil(64) {
            let m = 10f32.powi((rng.next_u64() % 7) as i32 - 3);
            x[r * cols + g * 64..][..(cols - g * 64).min(64)].iter_mut().for_each(|v| *v *= m);
        }
    }
    x
}

#[test]
fn group_quantisation_matches_the_host() {
    let Some(ops) = ops() else { return };
    let dev = ops.device();
    for (rows, cols, seed) in [(5, 70, 1), (33, 576, 2), (2, 333, 3), (7, 1, 4), (130, 1536, 5)] {
        let mut x = uneven(rows, cols, seed);
        x[cols - 1] = 0.0;
        if cols >= 64 {
            x[..64].iter_mut().for_each(|v| *v = 0.0); // an all-zero group: q = 1
        }
        if rows > 1 && cols >= 64 {
            x[cols..cols + 64].iter_mut().for_each(|v| *v *= 1e-38); // q clamped to 2¹²⁶
        }
        let layout = GroupScales { rows, cols };
        let groups = layout.groups();
        for fmt in [Fp8Format::E4M3, Fp8Format::E5M2] {
            for bf16 in [false, true] {
                let x: Vec<f32> = if bf16 { x.iter().map(|&v| Bf16::from_f32(v).to_f32()).collect() } else { x.clone() };
                let (mut y, mut dq) = (dev.alloc::<u8>(rows * cols).unwrap(), dev.alloc::<u8>(layout.len()).unwrap());
                if bf16 {
                    let x16: Vec<Bf16> = x.iter().map(|&v| Bf16::from_f32(v)).collect();
                    ops.fp8_quantize_groups(&dev.upload(&x16).unwrap(), cols, fmt, &mut y, &mut dq).unwrap();
                } else {
                    ops.fp8_quantize_groups(&dev.upload(&x).unwrap(), cols, fmt, &mut y, &mut dq).unwrap();
                }
                let (y, dq) = (y.download().unwrap(), dq.download().unwrap());
                for r in 0..rows {
                    for g in 0..groups {
                        let cells = r * cols + g * 64..r * cols + (g * 64 + 64).min(cols);
                        let amax = x[cells.clone()].iter().fold(0.0f32, |m, v| m.max(v.abs()));
                        let q = fmt.group_scale_for(amax);
                        assert_eq!(GroupScales::factor(dq[layout.index(r, g)]), 1.0 / q, "{fmt:?} {rows}×{cols} row {r} group {g}");
                        for i in cells {
                            assert_eq!(y[i], fmt.encode(x[i] * q), "{fmt:?} bf16 {bf16} {rows}×{cols} element {i}");
                        }
                    }
                }
            }
        }
    }
    let x = dev.alloc::<f32>(60).unwrap();
    let (mut y, mut dq) = (dev.alloc::<u8>(60).unwrap(), dev.alloc::<u8>(64).unwrap());
    assert!(matches!(ops.fp8_quantize_groups(&x, 7, Fp8Format::E4M3, &mut y, &mut dq), Err(Error::Config(_))), "not rows of 7");
    assert!(matches!(ops.fp8_quantize_groups(&x, 6, Fp8Format::E4M3, &mut y, &mut dq), Ok(())), "10 rows of 6: one block of 64");
    let x = dev.alloc::<f32>(65).unwrap();
    let mut y = dev.alloc::<u8>(65).unwrap();
    assert!(matches!(ops.fp8_quantize_groups(&x, 1, Fp8Format::E4M3, &mut y, &mut dq), Err(Error::Config(_))), "65 rows need two blocks of 64");
}

/// The factor layout covers every (row, group) once, inside the buffer, and puts a product
/// thread's eight rows (r, r + 8, …, r + 56 of a block of 64) in consecutive bytes.
#[test]
fn group_scale_layout_is_a_permutation() {
    for (rows, cols) in [(1, 1), (64, 64), (130, 200), (7, 1536)] {
        let layout = GroupScales { rows, cols };
        let mut seen = vec![false; layout.len()];
        for r in 0..rows {
            for g in 0..layout.groups() {
                let i = layout.index(r, g);
                assert!(!seen[i], "{rows}×{cols} ({r}, {g})");
                seen[i] = true;
                if r % 64 >= 8 {
                    assert_eq!(i, layout.index(r - 8, g) + 1);
                }
            }
        }
        assert_eq!(seen.iter().filter(|&&v| v).count(), rows * layout.groups());
    }
    assert_eq!(GroupScales::factor(127), 1.0);
    assert_eq!(GroupScales::factor(1), f32::MIN_POSITIVE);
    assert_eq!(Fp8Format::E4M3.group_scale_for(1e-38), 2.0f32.powi(126));
    assert_eq!(Fp8Format::E4M3.group_scale_for(1.0), Fp8Format::E4M3.scale_for(1.0));
}

/// A product with A in 1 × 64 groups (per-tensor B) against the f64 product of the decoded
/// codes, with the error bound of `reference` on the dequantised products.
#[test]
fn gemm_fp8_with_group_scales_matches_the_decoded_product() {
    let Some(ops) = ops() else { return };
    let dev = ops.device();
    let f = Fp8Format::E4M3;
    // unsplit with a ragged last group, split over K, partial tiles
    for (m, n, k) in [(200, 136, 272), (64, 48, 4096), (130, 260, 80)] {
        let x = uneven(m, k, 9);
        let layout = GroupScales { rows: m, cols: k };
        let (mut a, mut dqa) = (dev.alloc::<u8>(m * k).unwrap(), dev.alloc::<u8>(layout.len()).unwrap());
        ops.fp8_quantize_groups(&dev.upload(&x).unwrap(), k, f, &mut a, &mut dqa).unwrap();
        let (b, sb) = quantize(&ops, &rand(n * k, 10, 0.05), k, f, false);
        let g = Gemm::new(m, n, k).trans_b().scale(0.5, 0.0);
        let mut c = dev.alloc::<f32>(m * n).unwrap();
        let pa = Fp8Operand { data: &a, format: f, scale: Fp8Scale::Groups(&dqa) };
        ops.gemm_fp8(&g, pa, e4m3(&b, &sb), (&mut c).into(), Epilogue::Plain).unwrap();
        let (ah, bh, dqh, sbh) = (a.download().unwrap(), b.download().unwrap(), dqa.download().unwrap(), sb.download().unwrap()[1]);
        // the codes of A dequantised per group, as exact f32 values, then the tensor reference
        let mut want = vec![0.0; m * n];
        let mut bound = vec![0.0; m * n];
        for i in 0..m {
            for j in 0..n {
                let products: Vec<f64> = (0..k).map(|p| f64::from(f.decode(ah[i * k + p])) * f64::from(GroupScales::factor(dqh[layout.index(i, p / 64)])) * f64::from(f.decode(bh[j * k + p]))).collect();
                let (mut mma, mut magnitude) = (0.0, 0.0);
                for tile in products.chunks(64) {
                    let (first, second) = tile.split_at(tile.len().min(32));
                    let max = |h: &[f64]| h.iter().fold(0.0f64, |m, v| m.max(v.abs()));
                    mma += 32.0 * max(first) + 33.0 * first.iter().map(|v| v.abs()).sum::<f64>().max(max(second));
                    magnitude += tile.iter().map(|v| v.abs()).sum::<f64>();
                }
                let s = 0.5 * f64::from(sbh);
                want[i * n + j] = products.iter().sum::<f64>() * s;
                bound[i * n + j] = s * (2.0 * mma * (-13.0f64).exp2() + 1e-6 * magnitude);
            }
        }
        check_close(&c.download().unwrap(), &want, &bound, &format!("groups {m}×{n}×{k}"));
        // a fused epilogue with group scales: the bits of the plain product + residual
        if k < 512 {
            let x0 = dev.upload(&rand(m * n, 11, 1.0)).unwrap();
            let (mut fused, mut separate) = (dev.alloc::<f32>(m * n).unwrap(), dev.alloc::<f32>(m * n).unwrap());
            ops.gemm_fp8(&g, pa, e4m3(&b, &sb), (&mut fused).into(), Epilogue::Residual { x: &x0, p: 0.0, seed: 0 }).unwrap();
            ops.add(&x0, &c, &mut separate).unwrap();
            assert_eq!(bits(&fused.download().unwrap()), bits(&separate.download().unwrap()), "groups + residual {m}×{n}×{k}");
        }
        // group scales are for A only, with the right length
        let wrong = Fp8Operand { data: &b, format: f, scale: Fp8Scale::Groups(&dqa) };
        assert!(matches!(ops.gemm_fp8(&g, e4m3(&a, &sb), wrong, (&mut c).into(), Epilogue::Plain), Err(Error::Config(_))));
        let short = dev.alloc::<u8>(layout.len() - 1).unwrap();
        let pa_short = Fp8Operand { data: &a, format: f, scale: Fp8Scale::Groups(&short) };
        assert!(matches!(ops.gemm_fp8(&g, pa_short, e4m3(&b, &sb), (&mut c).into(), Epilogue::Plain), Err(Error::Config(_))));
    }
}
