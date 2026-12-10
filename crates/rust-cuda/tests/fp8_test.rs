//! FP8 (stage A2): the host formats (`rust_cuda::fp8`) against an independent exact-rational
//! reference (`tests/fixtures/gen_fp8_fixtures.py`), which runs everywhere; and on a GPU of
//! compute capability 8.9+ the conversion kernels (bit for bit against the host) and the FP8
//! GEMM (against an f64 product of the decoded codes). Without CUDA or FP8 tensor cores the
//! GPU tests skip, unless `RUST_CUDA_REQUIRED=1` (which then needs an FP8 GPU).

use rust_cuda::{Bf16, Device, DeviceBuffer, Error, Fp8Format, Fp8Operand, Gemm, Ops, Output, FP8_SCALE_LEN};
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
            // below 8.9 the FP8 entry points refuse
            let x = d.alloc::<f32>(8).unwrap();
            let mut s = d.alloc::<f32>(FP8_SCALE_LEN).unwrap();
            assert!(matches!(ops.fp8_scale(&x, Fp8Format::E4M3, &mut s), Err(Error::Config(_))));
            skip(format!("compute capability {:?} has no FP8 tensor cores", d.info().compute_capability))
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
                let op = |data, format, scale| Fp8Operand { data, format, scale: Some(scale) };
                ops.gemm_fp8(&g, op(&a, fa, &sa), op(&b, fb, &sb), Output::F32(&mut c)).unwrap();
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
                ops.gemm_fp8(&g, op(&a, fa, &sa), op(&b, fb, &sb), Output::F32(&mut again)).unwrap();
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
    let op = |data| Fp8Operand { data, format: fmt, scale: None };
    // batched f32 with beta
    let c0 = rand(batch * m * n, 13, 1.0);
    let mut c = dev.upload(&c0).unwrap();
    let g = Gemm::new(m, n, k).trans_b().batched(batch).scale(1e-4, 0.5);
    ops.gemm_fp8(&g, op(&ad), op(&bd), Output::F32(&mut c)).unwrap();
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
    ops.gemm_fp8(&g1, op(&ad), op(&bd), Output::F32(&mut c32)).unwrap();
    ops.gemm_fp8(&g1, op(&ad), op(&bd), Output::Bf16(&mut c16)).unwrap();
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
    assert!(ops.gemm_fp8(&good, op(None), op(None), Output::F32(&mut c)).is_ok());
    for g in [Gemm::new(64, 64, 64), Gemm::new(64, 64, 64).trans_a().trans_b(), Gemm::new(64, 64, 56).trans_b(), Gemm::new(64, 64, 64).trans_b().offsets(8, 0, 0)] {
        assert!(matches!(ops.gemm_fp8(&g, op(None), op(None), Output::F32(&mut c)), Err(Error::Config(_))), "{g:?}");
    }
    assert!(matches!(ops.gemm_fp8(&good.scale(1.0, 1.0), op(None), op(None), Output::Bf16(&mut c16)), Err(Error::Config(_))));
    assert!(matches!(ops.gemm_fp8(&good, op(Some(&short)), op(None), Output::F32(&mut c)), Err(Error::Config(_))));
    let big = Gemm::new(65, 64, 64).trans_b();
    assert!(matches!(ops.gemm_fp8(&big, op(None), op(None), Output::F32(&mut c)), Err(Error::Config(_))), "A too short");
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
