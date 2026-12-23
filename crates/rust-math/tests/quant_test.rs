use rust_math::quant::{dot_q8, quantize_q8, Q8Matrix, BLOCK};
use rust_math::{MathError, Rng};

fn random(n: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut rng = Rng::new(seed);
    (0..n).map(|_| (rng.next_f64() as f32 * 2.0 - 1.0) * scale).collect()
}

#[test]
fn quantizes_blocks() {
    let mut v: Vec<f32> = (0..BLOCK).map(|i| i as f32 - 16.0).collect(); // −16 … 15
    v.extend(vec![0.0; BLOCK]);
    let (mut q, mut s) = (vec![1], vec![1.0]);
    quantize_q8(&v, &mut q, &mut s).unwrap();
    assert_eq!(s, [16.0 / 127.0, 0.0], "max |v| maps to 127; a zero block has scale 0");
    assert_eq!(q[0], -127);
    assert_eq!(q[16], 0);
    assert_eq!(q[31], (15.0f32 * 127.0 / 16.0).round() as i8);
    assert!(q[BLOCK..].iter().all(|&x| x == 0));
    // the error of every value is at most half a step
    let v = random(4 * BLOCK, 1, 3.0);
    quantize_q8(&v, &mut q, &mut s).unwrap();
    for (k, block) in v.chunks(BLOCK).enumerate() {
        for (i, &x) in block.iter().enumerate() {
            let back = f32::from(q[k * BLOCK + i]) * s[k];
            assert!((back - x).abs() <= s[k] * 0.5 + 1e-6, "{x} → {back}");
        }
    }
}

#[test]
fn quantize_errors() {
    let (mut q, mut s) = (Vec::new(), Vec::new());
    assert!(matches!(quantize_q8(&[0.0; 31], &mut q, &mut s), Err(MathError::InvalidArgument { .. })));
    let mut v = vec![0.0; BLOCK];
    v[3] = f32::NAN;
    assert!(matches!(quantize_q8(&v, &mut q, &mut s), Err(MathError::InvalidArgument { .. })));
    v[3] = f32::INFINITY;
    assert!(quantize_q8(&v, &mut q, &mut s).is_err());
}

#[test]
fn dot_matches_the_dequantized_product() {
    for blocks in [1, 2, 7, 96] {
        let n = blocks * BLOCK;
        let (a, b) = (random(n, 2, 1.5), random(n, 3, 0.7));
        let (mut qa, mut sa, mut qb, mut sb) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        quantize_q8(&a, &mut qa, &mut sa).unwrap();
        quantize_q8(&b, &mut qb, &mut sb).unwrap();
        let reference: f64 = (0..n).map(|i| f64::from(qa[i]) * f64::from(sa[i / BLOCK]) * f64::from(qb[i]) * f64::from(sb[i / BLOCK])).sum();
        let got = dot_q8(&qa, &sa, &qb, &sb).unwrap();
        assert!((f64::from(got) - reference).abs() < 1e-4 * (1.0 + reference.abs()), "{blocks}: {got} vs {reference}");
        // and close to the unquantised product
        let exact: f64 = a.iter().zip(&b).map(|(&x, &y)| f64::from(x) * f64::from(y)).sum();
        assert!((f64::from(got) - exact).abs() < 0.02 * (n as f64).sqrt(), "{blocks}: {got} vs exact {exact}");
    }
    assert!(matches!(dot_q8(&[0; 32], &[1.0], &[0; 64], &[1.0, 1.0]), Err(MathError::DimensionMismatch { .. })));
    assert!(matches!(dot_q8(&[0; 32], &[1.0, 2.0], &[0; 32], &[1.0]), Err(MathError::DimensionMismatch { .. })));
    assert!(matches!(dot_q8(&[0; 33], &[1.0], &[0; 33], &[1.0]), Err(MathError::DimensionMismatch { .. })));
}

#[test]
fn matrix() {
    let (rows, cols) = (5, 2 * BLOCK);
    let w = random(rows * cols, 4, 1.0);
    let m = Q8Matrix::quantize(&w, rows, cols).unwrap();
    assert_eq!((m.rows(), m.cols(), m.bytes()), (5, 64, 5 * 64 + 4 * 10));
    let x = random(cols, 5, 1.0);
    let (mut xq, mut xs) = (Vec::new(), Vec::new());
    quantize_q8(&x, &mut xq, &mut xs).unwrap();
    let mut out = vec![0.0; 3];
    m.matvec_rows(2, &xq, &xs, &mut out).unwrap();
    let mut row = vec![0.0; cols];
    for (i, o) in out.iter().enumerate() {
        m.dequantize_row(2 + i, &mut row).unwrap();
        let exact: f32 = row.iter().zip(&x).map(|(a, b)| a * b).sum();
        assert!((o - exact).abs() < 0.05, "{o} vs {exact}");
    }
    m.matvec_rows(5, &xq, &xs, &mut []).unwrap();
    assert!(matches!(m.matvec_rows(3, &xq, &xs, &mut out), Err(MathError::OutOfBounds { .. })));
    assert!(matches!(m.matvec_rows(0, &xq[..32], &xs, &mut out), Err(MathError::DimensionMismatch { .. })));
    assert!(matches!(m.matvec_rows(0, &xq, &xs[..1], &mut out), Err(MathError::DimensionMismatch { .. })));
    assert!(matches!(m.dequantize_row(5, &mut row), Err(MathError::OutOfBounds { .. })));
    assert!(matches!(m.dequantize_row(0, &mut row[..3]), Err(MathError::DimensionMismatch { .. })));
    // from_parts validation
    assert!(Q8Matrix::from_parts(vec![0; 64], vec![1.0, 1.0], 1, 64).is_ok());
    assert!(matches!(Q8Matrix::from_parts(vec![0; 40], vec![1.0], 1, 40), Err(MathError::InvalidArgument { .. })));
    assert!(matches!(Q8Matrix::from_parts(vec![], vec![], 1, 0), Err(MathError::InvalidArgument { .. })));
    assert!(matches!(Q8Matrix::from_parts(vec![0; 63], vec![1.0, 1.0], 1, 64), Err(MathError::DimensionMismatch { .. })));
    assert!(matches!(Q8Matrix::from_parts(vec![0; 64], vec![1.0], 1, 64), Err(MathError::DimensionMismatch { .. })));
    assert!(matches!(Q8Matrix::from_parts(vec![0; 64], vec![1.0, -1.0], 1, 64), Err(MathError::InvalidArgument { .. })));
    assert!(matches!(Q8Matrix::from_parts(vec![0; 64], vec![1.0, f32::NAN], 1, 64), Err(MathError::InvalidArgument { .. })));
    assert!(matches!(Q8Matrix::from_parts(vec![], vec![], usize::MAX, 64), Err(MathError::InvalidArgument { .. })));
    assert!(matches!(Q8Matrix::quantize(&w, rows, cols + BLOCK), Err(MathError::DimensionMismatch { .. })));
}

#[test]
fn q4_quantization() {
    use rust_math::quant::{quantize_q4, Q4Matrix, Q4_BLOCK_BYTES};
    // the largest magnitude maps to −8 exactly; others to the nearest step
    let mut v: Vec<f32> = (0..BLOCK).map(|i| i as f32 * 0.1).collect();
    v[5] = -4.0;
    let (mut p, mut s) = (Vec::new(), Vec::new());
    quantize_q4(&v, &mut p, &mut s).unwrap();
    assert_eq!(p.len(), Q4_BLOCK_BYTES);
    assert_eq!(s, [0.5]);
    let m = Q4Matrix::quantize(&v, 1, BLOCK).unwrap();
    let mut back = vec![0.0; BLOCK];
    m.dequantize_row(0, &mut back).unwrap();
    assert_eq!(back[5], -4.0);
    for (x, b) in v.iter().zip(&back) {
        // values above 3.5 clip to 7 · 0.5
        let expected = (x / 0.5).round().clamp(-8.0, 7.0) * 0.5;
        assert_eq!(*b, expected, "{x}");
    }
    assert_eq!(m.bytes(), 16 + 4);
    // a zero block, errors
    quantize_q4(&[0.0; BLOCK], &mut p, &mut s).unwrap();
    assert_eq!((p[0], s[0]), (0x88, -0.0));
    assert!(quantize_q4(&[0.0; 33], &mut p, &mut s).is_err());
    assert!(quantize_q4(&[f32::NAN; BLOCK], &mut p, &mut s).is_err());
}

#[test]
fn q4_matvec_matches_the_dequantized_product() {
    use rust_math::quant::Q4Matrix;
    let (rows, cols) = (6, 3 * BLOCK);
    let w = random(rows * cols, 8, 1.0);
    let m = Q4Matrix::quantize(&w, rows, cols).unwrap();
    assert_eq!((m.rows(), m.cols()), (6, 96));
    let x = random(cols, 9, 1.0);
    let (mut xq, mut xs) = (Vec::new(), Vec::new());
    quantize_q8(&x, &mut xq, &mut xs).unwrap();
    let mut out = vec![0.0; rows];
    m.matvec_rows(0, &xq, &xs, &mut out).unwrap();
    let mut row = vec![0.0; cols];
    for (r, o) in out.iter().enumerate() {
        m.dequantize_row(r, &mut row).unwrap();
        // exact product of the two dequantised vectors
        let reference: f64 = (0..cols).map(|i| f64::from(row[i]) * f64::from(xq[i]) * f64::from(xs[i / BLOCK])).sum();
        assert!((f64::from(*o) - reference).abs() < 1e-4, "{o} vs {reference}");
    }
    m.matvec_rows(6, &xq, &xs, &mut []).unwrap();
    assert!(matches!(m.matvec_rows(1, &xq, &xs, &mut out), Err(MathError::OutOfBounds { .. })));
    assert!(matches!(m.matvec_rows(0, &xq[..32], &xs, &mut out[..1]), Err(MathError::DimensionMismatch { .. })));
    assert!(matches!(m.matvec_rows(0, &xq, &xs[..2], &mut out[..1]), Err(MathError::DimensionMismatch { .. })));
    assert!(matches!(m.dequantize_row(6, &mut row), Err(MathError::OutOfBounds { .. })));
    assert!(matches!(m.dequantize_row(0, &mut row[..4]), Err(MathError::DimensionMismatch { .. })));
    assert!(matches!(Q4Matrix::from_parts(vec![0; 16], vec![1.0], 1, 33), Err(MathError::InvalidArgument { .. })));
    assert!(matches!(Q4Matrix::from_parts(vec![0; 15], vec![1.0], 1, 32), Err(MathError::DimensionMismatch { .. })));
    assert!(matches!(Q4Matrix::from_parts(vec![0; 16], vec![], 1, 32), Err(MathError::DimensionMismatch { .. })));
    assert!(matches!(Q4Matrix::from_parts(vec![0; 16], vec![f32::INFINITY], 1, 32), Err(MathError::InvalidArgument { .. })));
    assert!(matches!(Q4Matrix::from_parts(vec![], vec![], usize::MAX, 64), Err(MathError::InvalidArgument { .. })));
    assert!(matches!(Q4Matrix::quantize(&w, rows, cols + BLOCK), Err(MathError::DimensionMismatch { .. })));
}

#[test]
fn simd_and_portable_give_identical_bits() {
    use rust_math::quant::Q4Matrix;
    use rust_math::simd::set_enabled;
    let (rows, cols) = (9, 8 * BLOCK);
    // extreme values too: −127/127 quants and −8 nibbles
    let mut w = random(rows * cols, 10, 2.0);
    w[0] = -2.0;
    w[1] = 2.0;
    let q8 = Q8Matrix::quantize(&w, rows, cols).unwrap();
    let q4 = Q4Matrix::quantize(&w, rows, cols).unwrap();
    let x = random(cols, 11, 1.0);
    let (mut xq, mut xs) = (Vec::new(), Vec::new());
    quantize_q8(&x, &mut xq, &mut xs).unwrap();
    let run = |enabled: bool| {
        set_enabled(enabled);
        let (mut a, mut b) = (vec![0.0; rows], vec![0.0; rows]);
        q8.matvec_rows(0, &xq, &xs, &mut a).unwrap();
        q4.matvec_rows(0, &xq, &xs, &mut b).unwrap();
        let d = dot_q8(&xq, &xs, &xq, &xs).unwrap();
        set_enabled(true);
        (a.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), b.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), d.to_bits())
    };
    assert_eq!(run(true), run(false));
    // every block count (the kernels take four blocks at a time) and the extreme bytes,
    // −128 included: only `quantize_q8` avoids it
    let mut rng = Rng::new(12);
    for blocks in 1..=9 {
        let n = blocks * BLOCK;
        let mut byte = || (rng.next_f64() * 256.0) as u8;
        let (mut a, mut b): (Vec<i8>, Vec<i8>) = (0..n).map(|_| (byte() as i8, byte() as i8)).unzip();
        a[..BLOCK].fill(-128);
        b[..BLOCK].fill(-128);
        let packed: Vec<u8> = (0..n / 2).map(|_| byte()).collect();
        let (sa, sb) = (random(blocks, 13, 1.0).iter().map(|v| v.abs()).collect::<Vec<_>>(), random(blocks, 14, 1.0));
        let q4 = Q4Matrix::from_parts(packed, sa.clone(), 1, n).unwrap();
        let dots = |enabled: bool| {
            set_enabled(enabled);
            let mut out = [0.0];
            q4.matvec_rows(0, &b, &sb, &mut out).unwrap();
            let d = dot_q8(&a, &sa, &b, &sb).unwrap();
            set_enabled(true);
            (d.to_bits(), out[0].to_bits())
        };
        assert_eq!(dots(true), dots(false), "{blocks} blocks");
    }
}

/// `Σ w (v − dequantised)²` of a `Q4_0` encoding.
fn q4_error(v: &[f32], w: &[f32], packed: &[u8], scales: &[f32]) -> f64 {
    use rust_math::quant::Q4Matrix;
    let m = Q4Matrix::from_parts(packed.to_vec(), scales.to_vec(), 1, v.len()).unwrap();
    let mut back = vec![0.0; v.len()];
    m.dequantize_row(0, &mut back).unwrap();
    v.iter().zip(w).zip(&back).map(|((&x, &wi), &b)| wi as f64 * (x as f64 - b as f64).powi(2)).sum()
}

#[test]
fn weighted_q4_quantization() {
    use rust_math::quant::{quantize_q4, quantize_q4_weighted};
    let n = 64 * BLOCK;
    let v = random(n, 11, 1.0);
    // per-value weights spanning four orders of magnitude, some zero
    let w: Vec<f32> = random(n, 12, 1.0).iter().enumerate().map(|(i, x)| if i % 29 == 0 { 0.0 } else { 10f32.powf(x * 2.0) }).collect();
    let (mut p, mut s) = (Vec::new(), Vec::new());
    quantize_q4(&v, &mut p, &mut s).unwrap();
    let (mut pw, mut sw) = (Vec::new(), Vec::new());
    quantize_q4_weighted(&v, &w, &mut pw, &mut sw).unwrap();
    assert_eq!((pw.len(), sw.len()), (p.len(), s.len()), "the same layout");
    // never worse than the plain rounding in any block, and clearly better overall
    for b in 0..n / BLOCK {
        let r = b * BLOCK..(b + 1) * BLOCK;
        let pr = b * BLOCK / 2..(b + 1) * BLOCK / 2;
        let plain = q4_error(&v[r.clone()], &w[r.clone()], &p[pr.clone()], &s[b..b + 1]);
        let weighted = q4_error(&v[r.clone()], &w[r], &pw[pr], &sw[b..b + 1]);
        assert!(weighted <= plain * (1.0 + 1e-6), "block {b}: {weighted} > {plain}");
    }
    let (plain, weighted) = (q4_error(&v, &w, &p, &s), q4_error(&v, &w, &pw, &sw));
    assert!(weighted < 0.8 * plain, "{weighted} vs {plain}");
    // equal weights: the plain mean square error is not beaten by chance only
    let ones = vec![1.0; n];
    quantize_q4_weighted(&v, &ones, &mut pw, &mut sw).unwrap();
    assert!(q4_error(&v, &ones, &pw, &sw) < q4_error(&v, &ones, &p, &s));
    // deterministic
    let (mut p2, mut s2) = (Vec::new(), Vec::new());
    quantize_q4_weighted(&v, &ones, &mut p2, &mut s2).unwrap();
    assert_eq!((p2, s2), (pw.clone(), sw.clone()));
    // zero blocks and zero weights keep the plain result
    quantize_q4_weighted(&[0.0; BLOCK], &[1.0; BLOCK], &mut pw, &mut sw).unwrap();
    assert_eq!((pw[0], sw[0]), (0x88, -0.0));
    let block = &v[..BLOCK];
    quantize_q4(block, &mut p, &mut s).unwrap();
    quantize_q4_weighted(block, &[0.0; BLOCK], &mut pw, &mut sw).unwrap();
    assert_eq!((&pw, &sw), (&p, &s));
}

#[test]
fn weighted_q4_errors() {
    use rust_math::quant::quantize_q4_weighted;
    let (mut p, mut s) = (Vec::new(), Vec::new());
    let v = [0.5; BLOCK];
    assert_eq!(quantize_q4_weighted(&v, &[1.0; 31], &mut p, &mut s), Err(MathError::DimensionMismatch { expected: 32, found: 31 }));
    for bad in [-1.0, f32::NAN, f32::INFINITY] {
        let mut w = [1.0; BLOCK];
        w[7] = bad;
        assert!(matches!(quantize_q4_weighted(&v, &w, &mut p, &mut s), Err(MathError::InvalidArgument { .. })), "{bad}");
    }
    assert!(matches!(quantize_q4_weighted(&[0.5; 33], &[1.0; 33], &mut p, &mut s), Err(MathError::InvalidArgument { .. })));
    let mut nan = [0.5; BLOCK];
    nan[0] = f32::NAN;
    assert!(matches!(quantize_q4_weighted(&nan, &[1.0; BLOCK], &mut p, &mut s), Err(MathError::InvalidArgument { .. })));
}

#[test]
fn selects_rows() {
    use rust_math::quant::Q4Matrix;
    let (rows, cols) = (5, 2 * BLOCK);
    let v = random(rows * cols, 21, 2.0);
    let (q8, q4) = (Q8Matrix::quantize(&v, rows, cols).unwrap(), Q4Matrix::quantize(&v, rows, cols).unwrap());
    let pick = [4, 0, 4, 2];
    let (s8, s4) = (q8.select_rows(&pick).unwrap(), q4.select_rows(&pick).unwrap());
    assert_eq!((s8.rows(), s8.cols(), s4.rows(), s4.cols()), (4, cols, 4, cols));
    let (mut a, mut b) = (vec![0.0; cols], vec![0.0; cols]);
    for (k, &r) in pick.iter().enumerate() {
        q8.dequantize_row(r, &mut a).unwrap();
        s8.dequantize_row(k, &mut b).unwrap();
        assert_eq!(a, b);
        q4.dequantize_row(r, &mut a).unwrap();
        s4.dequantize_row(k, &mut b).unwrap();
        assert_eq!(a, b);
    }
    // the same products, bit for bit
    let x = random(cols, 22, 1.0);
    let (mut xq, mut xs) = (Vec::new(), Vec::new());
    quantize_q8(&x, &mut xq, &mut xs).unwrap();
    let (mut full, mut part) = (vec![0.0; rows], vec![0.0; 4]);
    q4.matvec_rows(0, &xq, &xs, &mut full).unwrap();
    s4.matvec_rows(0, &xq, &xs, &mut part).unwrap();
    assert_eq!(part, pick.map(|r| full[r]));
    q8.matvec_rows(0, &xq, &xs, &mut full).unwrap();
    s8.matvec_rows(0, &xq, &xs, &mut part).unwrap();
    assert_eq!(part, pick.map(|r| full[r]));
    // errors
    assert_eq!(q8.select_rows(&[]), Err(MathError::EmptyTensor));
    assert_eq!(q4.select_rows(&[]), Err(MathError::EmptyTensor));
    let oob = MathError::OutOfBounds { index: vec![5], shape: rust_math::Shape::Matrix(rows, cols) };
    assert_eq!(q8.select_rows(&[0, 5]), Err(oob.clone()));
    assert_eq!(q4.select_rows(&[5]), Err(oob));
}

#[test]
fn matrix_parts_are_readable() {
    let v = random(3 * 64, 9, 1.0);
    let (mut q, mut s) = (Vec::new(), Vec::new());
    quantize_q8(&v, &mut q, &mut s).unwrap();
    let m = Q8Matrix::from_parts(q.clone(), s.clone(), 3, 64).unwrap();
    assert_eq!(m.quants(), q.as_slice());
    assert_eq!(m.scales(), s.as_slice());
}

#[test]
fn multi_vector_products_equal_one_vector_at_a_time() {
    use rust_math::quant::Q4Matrix;
    use rust_math::simd::set_enabled;
    let mut rng = Rng::new(20);
    // every block count (the kernels take four blocks at a time) and token counts across
    // the groups of four, extreme bytes included
    for blocks in [1, 3, 4, 5, 8, 9] {
        let (rows, cols) = (7, blocks * BLOCK);
        let mut w = random(rows * cols, 21 + blocks as u64, 2.0);
        w[0] = -2.0;
        w[1] = 2.0;
        let q8 = Q8Matrix::quantize(&w, rows, cols).unwrap();
        let q4 = Q4Matrix::quantize(&w, rows, cols).unwrap();
        for t in 1..=9 {
            let mut xq: Vec<i8> = (0..t * cols).map(|_| (rng.next_f64() * 256.0) as u8 as i8).collect();
            if t % 2 == 1 {
                xq[..BLOCK].fill(-128);
            } else {
                // no −128: the kernels may then add two products in 16 bits
                xq.iter_mut().for_each(|v| *v = (*v).max(-127));
            }
            let xs: Vec<f32> = random(t * blocks, 30 + t as u64, 1.0).iter().map(|v| v.abs()).collect();
            for enabled in [true, false] {
                set_enabled(enabled);
                for first in [0, 2] {
                    let n = rows - first;
                    let (mut m8, mut m4) = (vec![0.0f32; n * t], vec![0.0f32; n * t]);
                    q8.matvec_rows_multi(first, &xq, &xs, &mut m8).unwrap();
                    q4.matvec_rows_multi(first, &xq, &xs, &mut m4).unwrap();
                    for j in 0..t {
                        let (x, s) = (&xq[j * cols..(j + 1) * cols], &xs[j * blocks..(j + 1) * blocks]);
                        let (mut o8, mut o4) = (vec![0.0f32; n], vec![0.0f32; n]);
                        q8.matvec_rows(first, x, s, &mut o8).unwrap();
                        q4.matvec_rows(first, x, s, &mut o4).unwrap();
                        for i in 0..n {
                            assert_eq!(m8[i * t + j].to_bits(), o8[i].to_bits(), "q8 blocks {blocks} t {t} row {i} vector {j} simd {enabled}");
                            assert_eq!(m4[i * t + j].to_bits(), o4[i].to_bits(), "q4 blocks {blocks} t {t} row {i} vector {j} simd {enabled}");
                        }
                    }
                }
                set_enabled(true);
            }
        }
    }
}

/// The largest block sums, where a too narrow accumulator would wrap: weights and vectors all
/// −128 (never written by `quantize_q8`, but accepted by `from_parts`), −127 and 127.
#[test]
fn multi_vector_products_are_exact_at_the_extremes() {
    use rust_math::quant::Q4Matrix;
    let (blocks, t) = (5, 4);
    let cols = blocks * BLOCK;
    let scales = vec![1.0f32; blocks];
    for w in [-128i8, -127, 127] {
        let q8 = Q8Matrix::from_parts(vec![w; cols], scales.clone(), 1, cols).unwrap();
        for x in [-128i8, -127, 127] {
            let mut out = vec![0.0f32; t];
            q8.matvec_rows_multi(0, &vec![x; t * cols], &vec![1.0; t * blocks], &mut out).unwrap();
            assert_eq!(out, vec![(cols as i32 * i32::from(w) * i32::from(x)) as f32; t], "q8 {w} · {x}");
        }
    }
    for (byte, w) in [(0x00u8, -8i32), (0xFF, 7)] {
        let q4 = Q4Matrix::from_parts(vec![byte; cols / 2], scales.clone(), 1, cols).unwrap();
        for x in [-128i8, 127] {
            let mut out = vec![0.0f32; t];
            q4.matvec_rows_multi(0, &vec![x; t * cols], &vec![1.0; t * blocks], &mut out).unwrap();
            assert_eq!(out, vec![(cols as i32 * w * i32::from(x)) as f32; t], "q4 {w} · {x}");
        }
    }
}

#[test]
fn multi_vector_product_errors() {
    use rust_math::quant::Q4Matrix;
    let (rows, cols) = (4, 2 * BLOCK);
    let w = random(rows * cols, 40, 1.0);
    let q8 = Q8Matrix::quantize(&w, rows, cols).unwrap();
    let q4 = Q4Matrix::quantize(&w, rows, cols).unwrap();
    let (mut xq, mut xs) = (Vec::new(), Vec::new());
    quantize_q8(&random(3 * cols, 41, 1.0), &mut xq, &mut xs).unwrap();
    let mut out = vec![0.0f32; 2 * 3];
    // no rows asked: nothing to do
    q8.matvec_rows_multi(4, &xq, &xs, &mut []).unwrap();
    assert!(matches!(q8.matvec_rows_multi(3, &xq, &xs, &mut out), Err(MathError::OutOfBounds { .. })));
    assert!(matches!(q4.matvec_rows_multi(3, &xq, &xs, &mut out), Err(MathError::OutOfBounds { .. })));
    assert!(matches!(q8.matvec_rows_multi(0, &[], &[], &mut out), Err(MathError::DimensionMismatch { .. })));
    assert!(matches!(q8.matvec_rows_multi(0, &xq[..cols + BLOCK], &xs[..3], &mut out), Err(MathError::DimensionMismatch { .. })));
    assert!(matches!(q4.matvec_rows_multi(0, &xq, &xs[..5], &mut out), Err(MathError::DimensionMismatch { .. })));
    assert!(matches!(q8.matvec_rows_multi(0, &xq, &xs, &mut out[..5]), Err(MathError::DimensionMismatch { .. })));
    q4.matvec_rows_multi(2, &xq, &xs, &mut out).unwrap();
}
