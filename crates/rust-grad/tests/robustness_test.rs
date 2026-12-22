//! Robustness checks of the loss, the backward pass and gradient clipping.

use rust_grad::loss::{cross_entropy, cross_entropy_ignoring};
use rust_grad::Var;
use rust_math::{Rng, Tensor};

fn randn(shape: &[usize], seed: u64) -> Tensor<f64> {
    Tensor::randn(shape, 0.0, 1.0, &mut Rng::new(seed)).unwrap()
}

/// Softmax is shift-invariant: adding one large constant to every logit must change
/// neither the loss nor its gradient, and nothing may overflow to inf/NaN.
#[test]
fn cross_entropy_large_common_offset() {
    let targets = [2, 0, 4, 1];
    let base = randn(&[4, 5], 1);
    let loss_and_grad = |offset: f64| {
        let x = Var::param(Tensor::new([4, 5], base.as_slice().iter().map(|v| v + offset).collect()).unwrap());
        let loss = cross_entropy(&x, &targets).unwrap();
        loss.backward().unwrap();
        (loss.item().unwrap(), x.grad().unwrap().as_slice().to_vec())
    };
    let (l0, g0) = loss_and_grad(0.0);
    for offset in [1e3, 1e5, -1e5, 1e8] {
        let (l, g) = loss_and_grad(offset);
        assert!(l.is_finite() && g.iter().all(|v| v.is_finite()), "offset {offset}: non-finite");
        // the shifted inputs themselves are rounded: tolerance scales with the offset's ulp
        let tol = 1e-12f64.max(offset.abs() * 1e-15);
        assert!((l - l0).abs() < tol, "offset {offset}: loss {l} vs {l0}");
        for (a, b) in g.iter().zip(&g0) {
            assert!((a - b).abs() < tol, "offset {offset}: grad {a} vs {b}");
        }
    }
    // f32: values exactly representable after the offset (multiples of 1/4 below 2²¹)
    let small: Vec<f32> = vec![1.0, 2.0, 0.5, -1.25, 0.0, 3.0];
    let f32_loss = |offset: f32| {
        let x = Var::param(Tensor::new([2, 3], small.iter().map(|v| v + offset).collect()).unwrap());
        let loss = cross_entropy(&x, &[1, 2]).unwrap();
        loss.backward().unwrap();
        (loss.item().unwrap(), x.grad().unwrap().as_slice().to_vec())
    };
    let (l0, g0) = f32_loss(0.0);
    for offset in [1e4f32, -1e4, 1e6] {
        let (l, g) = f32_loss(offset);
        assert!(l.is_finite() && g.iter().all(|v| v.is_finite()), "f32 offset {offset}: non-finite");
        assert!((l - l0).abs() < 1e-6, "f32 offset {offset}: loss {l} vs {l0}");
        for (a, b) in g.iter().zip(&g0) {
            assert!((a - b).abs() < 1e-6, "f32 offset {offset}: grad {a} vs {b}");
        }
    }
}

/// ∂loss/∂logits of one row is (softmax − onehot)/n, so every row sums to zero.
#[test]
fn cross_entropy_gradient_sum_zero() {
    for (n, c, seed) in [(3usize, 4usize, 2u64), (8, 17, 3), (64, 300, 4)] {
        let x = Var::param(randn(&[n, c], seed).scale(3.0));
        let targets: Vec<usize> = (0..n).map(|r| (r * 7) % c).collect();
        cross_entropy(&x, &targets).unwrap().backward().unwrap();
        let g = x.grad().unwrap();
        for (r, row) in g.as_slice().chunks_exact(c).enumerate() {
            let sum: f64 = row.iter().sum();
            let scale: f64 = row.iter().map(|v| v.abs()).sum();
            assert!(sum.abs() <= 1e-15 * scale.max(1.0) * c as f64, "n {n} c {c} row {r}: sum {sum}");
            // the target entry is the only negative one
            for (j, &v) in row.iter().enumerate() {
                assert_eq!(v < 0.0, j == targets[r], "n {n} c {c} row {r} col {j}: {v}");
            }
        }
    }
}

/// Two masked micro-batches back-propagated into the same parameter: the gradient is the
/// sum of the two, ignored rows get exactly zero, and kept rows equal plain
/// `cross_entropy` on just those rows.
#[test]
fn masked_gradient_accumulation() {
    const IGNORE: usize = usize::MAX;
    let (n, c) = (6, 5);
    let value = randn(&[n, c], 5);
    let micro = [[1, IGNORE, 3, 0, IGNORE, 2], [IGNORE, 4, IGNORE, IGNORE, 1, 0]];

    let alone = |targets: &[usize]| {
        let x = Var::param(value.clone());
        cross_entropy_ignoring(&x, targets, IGNORE).unwrap().backward().unwrap();
        x.grad().unwrap().as_slice().to_vec()
    };
    let parts: Vec<Vec<f64>> = micro.iter().map(|t| alone(t)).collect();

    let x = Var::param(value.clone());
    for t in &micro {
        cross_entropy_ignoring(&x, t, IGNORE).unwrap().backward().unwrap();
    }
    let total = x.grad().unwrap();
    for (k, &v) in total.as_slice().iter().enumerate() {
        assert_eq!(v, parts[0][k] + parts[1][k], "entry {k}: accumulated gradient is not the sum");
    }

    for (m, targets) in micro.iter().enumerate() {
        let kept: Vec<usize> = (0..n).filter(|&r| targets[r] != IGNORE).collect();
        for r in 0..n {
            let row = &parts[m][r * c..(r + 1) * c];
            if targets[r] == IGNORE {
                assert!(row.iter().all(|&v| v == 0.0), "micro {m} row {r}: ignored row has a gradient");
            }
        }
        // the kept rows alone through plain cross_entropy
        let sub: Vec<f64> = kept.iter().flat_map(|&r| value.as_slice()[r * c..(r + 1) * c].to_vec()).collect();
        let xs = Var::param(Tensor::new([kept.len(), c], sub).unwrap());
        let ts: Vec<usize> = kept.iter().map(|&r| targets[r]).collect();
        cross_entropy(&xs, &ts).unwrap().backward().unwrap();
        let g = xs.grad().unwrap();
        for (i, &r) in kept.iter().enumerate() {
            assert_eq!(&parts[m][r * c..(r + 1) * c], &g.as_slice()[i * c..(i + 1) * c], "micro {m} row {r}");
        }
    }

    // zero_grad, then the same two micro-batches again: the same bits
    x.zero_grad();
    for t in &micro {
        cross_entropy_ignoring(&x, t, IGNORE).unwrap().backward().unwrap();
    }
    assert_eq!(x.grad().unwrap().as_slice(), total.as_slice());
}
