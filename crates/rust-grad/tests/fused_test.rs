//! The fused ops give the bits of the unfused ones they replace, for any thread count.

use rust_grad::nn::causal_mask;
use rust_grad::Var;
use rust_math::parallel::{set_num_threads, DEFAULT_THREADS};
use rust_math::{Rng, Tensor};

/// The thread setting is process-wide: tests that change it run one at a time.
static SETTING: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn randn(shape: &[usize], seed: u64) -> Tensor<f32> {
    Tensor::randn(shape, 0.0, 1.0, &mut Rng::new(seed)).unwrap()
}

fn bits(t: &Tensor<f32>) -> Vec<u32> {
    t.iter().map(|v| v.to_bits()).collect()
}

/// Output, then the gradients of `inputs` for the upstream gradient `g`.
fn run(inputs: &[Tensor<f32>], g: &Tensor<f32>, f: impl Fn(&[Var<f32>]) -> Var<f32>) -> Vec<Vec<u32>> {
    let vars: Vec<Var<f32>> = inputs.iter().map(|t| Var::param(t.clone())).collect();
    let y = f(&vars);
    y.backward_with(g.clone()).unwrap();
    let mut out = vec![bits(&y.value())];
    out.extend(vars.iter().map(|v| bits(&v.grad().unwrap())));
    out
}

#[test]
fn causal_softmax_equals_scale_mask_softmax() {
    let _guard = SETTING.lock().unwrap_or_else(|e| e.into_inner());
    // small (one task) and large (split into tasks of whole rows, ragged last task) inputs
    for (shape, seed) in [(vec![2, 3, 17, 17], 1), (vec![3, 4, 70, 70], 2), (vec![1, 2, 257, 257], 3)] {
        let t = shape[shape.len() - 1];
        let x = randn(&shape, seed).scale(4.0);
        let g = randn(&shape, seed + 10);
        let mask = causal_mask::<f32>(t).unwrap();
        let scale = 0.125f32;
        set_num_threads(1);
        let want = run(std::slice::from_ref(&x), &g, |v| v[0].scale(scale).masked_fill(&mask, f32::NEG_INFINITY).unwrap().softmax(shape.len() - 1).unwrap());
        for threads in [1, 2, 4, 7] {
            set_num_threads(threads);
            assert_eq!(run(std::slice::from_ref(&x), &g, |v| v[0].causal_softmax(scale).unwrap()), want, "{shape:?}, {threads} threads");
        }
    }
    set_num_threads(DEFAULT_THREADS);
}

#[test]
fn swiglu_equals_silu_mul() {
    let _guard = SETTING.lock().unwrap_or_else(|e| e.into_inner());
    // 150 = two 64-element blocks and a remainder; 70 000 splits into tasks
    for (shape, seed) in [(vec![150], 4), (vec![10, 7000], 5)] {
        // gates out to where exp overflows
        let gate = randn(&shape, seed).scale(40.0);
        let up = randn(&shape, seed + 1);
        let g = randn(&shape, seed + 2);
        set_num_threads(1);
        let want = run(&[gate.clone(), up.clone()], &g, |v| v[0].silu().mul(&v[1]).unwrap());
        for threads in [1, 2, 4, 7] {
            set_num_threads(threads);
            assert_eq!(run(&[gate.clone(), up.clone()], &g, |v| v[0].swiglu(&v[1]).unwrap()), want, "{shape:?}, {threads} threads");
        }
    }
    set_num_threads(DEFAULT_THREADS);
}

#[test]
fn cross_entropy_equals_log_softmax_pick_mean_neg() {
    use rust_grad::loss::cross_entropy;
    let _guard = SETTING.lock().unwrap_or_else(|e| e.into_inner());
    // one task, and 300 rows of 1000 classes split into tasks (ragged last task)
    for (n, c, seed) in [(5, 7, 6), (300, 1000, 7), (1, 1, 8)] {
        let logits = randn(&[n, c], seed).scale(5.0);
        let targets: Vec<usize> = (0..n).map(|r| (r * 7919 + 3) % c).collect();
        // 1 as from `backward()`, 0.25 as with `--grad-accum 4`, and 0
        for seed_value in [1.0f32, 0.25, 0.0] {
            let g = Tensor::new(rust_math::Shape::Scalar, vec![seed_value]).unwrap();
            set_num_threads(1);
            let want = run(std::slice::from_ref(&logits), &g, |v| v[0].log_softmax(1).unwrap().pick(&targets).unwrap().mean().unwrap().neg());
            for threads in [1, 2, 4, 7] {
                set_num_threads(threads);
                let got = run(std::slice::from_ref(&logits), &g, |v| cross_entropy(&v[0], &targets).unwrap());
                assert_eq!(got, want, "{n}x{c}, seed {seed_value}, {threads} threads");
            }
        }
    }
    set_num_threads(DEFAULT_THREADS);
}

/// Skipping rows gives the bits of `cross_entropy` on the kept rows, and zero gradients for
/// the skipped ones; with nothing skipped it is `cross_entropy`.
#[test]
fn cross_entropy_ignoring_equals_cross_entropy_on_the_kept_rows() {
    use rust_grad::loss::{cross_entropy, cross_entropy_ignoring};
    const SKIP: usize = usize::MAX;
    let _guard = SETTING.lock().unwrap_or_else(|e| e.into_inner());
    for (n, c, seed) in [(6, 7, 10), (300, 1000, 11)] {
        let logits = randn(&[n, c], seed).scale(5.0);
        let all: Vec<usize> = (0..n).map(|r| (r * 7919 + 3) % c).collect();
        let targets: Vec<usize> = all.iter().enumerate().map(|(r, &t)| if r % 3 == 1 { SKIP } else { t }).collect();
        let kept: Vec<usize> = (0..n).filter(|r| r % 3 != 1).collect();
        let sub = Tensor::new([kept.len(), c], kept.iter().flat_map(|&r| logits.as_slice()[r * c..(r + 1) * c].to_vec()).collect()).unwrap();
        let sub_targets: Vec<usize> = kept.iter().map(|&r| all[r]).collect();
        for seed_value in [1.0f32, 0.25] {
            let g = Tensor::new(rust_math::Shape::Scalar, vec![seed_value]).unwrap();
            set_num_threads(1);
            let want = run(std::slice::from_ref(&sub), &g, |v| cross_entropy(&v[0], &sub_targets).unwrap());
            let plain = run(std::slice::from_ref(&logits), &g, |v| cross_entropy(&v[0], &all).unwrap());
            for threads in [1, 2, 4, 7] {
                set_num_threads(threads);
                let got = run(std::slice::from_ref(&logits), &g, |v| cross_entropy_ignoring(&v[0], &targets, SKIP).unwrap());
                assert_eq!(got[0], want[0], "value {n}x{c}, {threads} threads");
                let grad = &got[1];
                for r in 0..n {
                    let row = &grad[r * c..(r + 1) * c];
                    match kept.iter().position(|&k| k == r) {
                        Some(i) => assert_eq!(row, &want[1][i * c..(i + 1) * c], "row {r} {n}x{c}, {threads} threads"),
                        None => assert!(row.iter().all(|&b| b == 0), "skipped row {r}"),
                    }
                }
                let none = run(std::slice::from_ref(&logits), &g, |v| cross_entropy_ignoring(&v[0], &all, SKIP).unwrap());
                assert_eq!(none, plain, "nothing skipped {n}x{c}, {threads} threads");
            }
        }
    }
    set_num_threads(DEFAULT_THREADS);
    // every row skipped: loss 0, zero gradient
    let g = Tensor::new(rust_math::Shape::Scalar, vec![1.0f32]).unwrap();
    let got = run(&[randn(&[3, 4], 12)], &g, |v| cross_entropy_ignoring(&v[0], &[SKIP; 3], SKIP).unwrap());
    assert_eq!(got, vec![vec![0], vec![0; 12]]);
}

#[test]
fn cross_entropy_errors_equal_the_unfused_ones() {
    use rust_grad::loss::cross_entropy;
    let unfused = |x: &Var<f32>, t: &[usize]| x.log_softmax(1).and_then(|y| y.pick(t)).and_then(|y| y.mean()).map(|y| y.neg());
    let cases: Vec<(Vec<usize>, Vec<usize>)> = vec![(vec![3], vec![0]), (vec![2, 3, 4], vec![0, 0]), (vec![2, 3], vec![0]), (vec![2, 3], vec![0, 3])];
    for (shape, targets) in cases {
        let x = Var::param(randn(&shape, 9));
        assert_eq!(cross_entropy(&x, &targets).unwrap_err(), unfused(&x, &targets).unwrap_err(), "{shape:?} {targets:?}");
    }
}

#[test]
fn split_and_merge_heads_equal_reshape_and_transpose() {
    let _guard = SETTING.lock().unwrap_or_else(|e| e.into_inner());
    // small (one task) and large (split into tasks) inputs
    for (b, t, h, hd, seed) in [(2, 5, 3, 4, 11), (4, 130, 4, 64, 12)] {
        let d = h * hd;
        let x = randn(&[b, t, d], seed);
        let gx = randn(&[b, h, t, hd], seed + 1);
        let y = randn(&[b, h, t, hd], seed + 2);
        let gy = randn(&[b, t, d], seed + 3);
        set_num_threads(1);
        let want_split = run(std::slice::from_ref(&x), &gx, |v| v[0].reshape([b, t, h, hd]).unwrap().transpose(1, 2).unwrap());
        let want_merge = run(std::slice::from_ref(&y), &gy, |v| v[0].transpose(1, 2).unwrap().reshape([b, t, d]).unwrap());
        for threads in [1, 2, 4, 7] {
            set_num_threads(threads);
            assert_eq!(run(std::slice::from_ref(&x), &gx, |v| v[0].split_heads(h).unwrap()), want_split, "split {b}x{t}x{d}, {threads} threads");
            assert_eq!(run(std::slice::from_ref(&y), &gy, |v| v[0].merge_heads().unwrap()), want_merge, "merge {b}x{t}x{d}, {threads} threads");
        }
    }
    set_num_threads(DEFAULT_THREADS);
}

/// The single-threaded RMSNorm of rust-grad v0.14.0: `(y, ∂x, ∂weight)` for upstream `g`.
fn rms_norm_reference(x: &[f32], w: &[f32], g: &[f32], d: usize, eps: f64) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let rstd_of = |row: &[f32]| 1.0 / (row.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>() / row.len() as f64 + eps).sqrt();
    let mut y = vec![0.0f32; x.len()];
    for (row, out) in x.chunks_exact(d).zip(y.chunks_exact_mut(d)) {
        let rstd = rstd_of(row);
        for ((o, &v), &wv) in out.iter_mut().zip(row).zip(w) {
            *o = (f64::from(v) * rstd * f64::from(wv)) as f32;
        }
    }
    let mut dweight = vec![0.0f64; d];
    let mut dx = vec![0.0f32; x.len()];
    for ((row, gr), dxr) in x.chunks_exact(d).zip(g.chunks_exact(d)).zip(dx.chunks_exact_mut(d)) {
        let rstd = rstd_of(row);
        let mut along = 0.0;
        for i in 0..d {
            let (xhat, gi) = (f64::from(row[i]) * rstd, f64::from(gr[i]));
            along += gi * f64::from(w[i]) * xhat;
            dweight[i] += gi * xhat;
        }
        let along = along / d as f64;
        for i in 0..d {
            let xhat = f64::from(row[i]) * rstd;
            dxr[i] = (rstd * (f64::from(gr[i]) * f64::from(w[i]) - xhat * along)) as f32;
        }
    }
    (y, dx, dweight.into_iter().map(|v| v as f32).collect())
}

#[test]
fn threaded_rms_norm_keeps_the_single_threaded_bits() {
    let _guard = SETTING.lock().unwrap_or_else(|e| e.into_inner());
    // one task, and row and column tasks with ragged ends (130·4 rows, 264 columns)
    for (shape, seed) in [(vec![3, 5, 8], 21), (vec![4, 130, 264], 22)] {
        let d = shape[2];
        let (x, w, g) = (randn(&shape, seed), randn(&[d], seed + 1), randn(&shape, seed + 2));
        let (y, dx, dw) = rms_norm_reference(x.as_slice(), w.as_slice(), g.as_slice(), d, 1e-5);
        let want = vec![bits(&Tensor::new(shape.clone(), y).unwrap()), bits(&Tensor::new(shape.clone(), dx).unwrap()), bits(&Tensor::new([d], dw).unwrap())];
        for threads in [1, 2, 4, 7] {
            set_num_threads(threads);
            assert_eq!(run(&[x.clone(), w.clone()], &g, |v| v[0].rms_norm(&v[1], 1e-5).unwrap()), want, "{shape:?}, {threads} threads");
        }
    }
    set_num_threads(DEFAULT_THREADS);
}

#[test]
fn threaded_rope_keeps_the_single_threaded_bits() {
    let _guard = SETTING.lock().unwrap_or_else(|e| e.into_inner());
    for (shape, seed) in [(vec![2, 3, 5, 8], 31), (vec![4, 4, 130, 64], 32)] {
        let (t, hd) = (shape[2], shape[3]);
        let half = hd / 2;
        let (x, g) = (randn(&shape, seed), randn(&shape, seed + 1));
        let (cos, sin) = (randn(&[t, half], seed + 2), randn(&[t, half], seed + 3));
        // a′ = a·cos − b·sin, b′ = b·cos + a·sin per row; the gradient rotates by −angle
        let rotate = |src: &[f32], inverse: bool| -> Vec<f32> {
            let mut out = src.to_vec();
            for (r, row) in out.chunks_exact_mut(hd).enumerate() {
                let (c, s) = (&cos.as_slice()[(r % t) * half..], &sin.as_slice()[(r % t) * half..]);
                let (a, b) = row.split_at_mut(half);
                for i in 0..half {
                    let (x, y, s) = (a[i], b[i], if inverse { -s[i] } else { s[i] });
                    a[i] = x * c[i] - y * s;
                    b[i] = y * c[i] + x * s;
                }
            }
            out
        };
        let want = vec![bits(&Tensor::new(shape.clone(), rotate(x.as_slice(), false)).unwrap()), bits(&Tensor::new(shape.clone(), rotate(g.as_slice(), true)).unwrap())];
        for threads in [1, 2, 4, 7] {
            set_num_threads(threads);
            assert_eq!(run(std::slice::from_ref(&x), &g, |v| v[0].rope(&cos, &sin).unwrap()), want, "rope {shape:?}, {threads} threads");
        }
    }
    set_num_threads(DEFAULT_THREADS);
}
