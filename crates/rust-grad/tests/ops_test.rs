//! Every differentiable op is checked against finite differences.

use rust_grad::{gradcheck, Var};
use rust_math::{MathError, Rng, Shape, Tensor};

const EPS: f64 = 1e-6;
const TOL: f64 = 1e-6;

fn randn(shape: &[usize], seed: u64) -> Tensor<f64> {
    Tensor::randn(shape, 0.0, 1.0, &mut Rng::new(seed)).unwrap()
}

/// Values in [lo, hi), for ops with a restricted domain (ln, powf, div).
fn uniform(shape: &[usize], lo: f64, hi: f64, seed: u64) -> Tensor<f64> {
    Tensor::rand_uniform(shape, lo, hi, &mut Rng::new(seed)).unwrap()
}

fn check(f: impl Fn(&[Var<f64>]) -> Result<Var<f64>, MathError>, inputs: &[Tensor<f64>]) {
    let err = gradcheck(f, inputs, EPS).unwrap();
    assert!(err < TOL, "gradient error {err}");
}

#[test]
fn binary_same_shape() {
    let (a, b) = (randn(&[3, 4], 1), uniform(&[3, 4], 0.5, 2.0, 2));
    check(|v| v[0].add(&v[1]), &[a.clone(), b.clone()]);
    check(|v| v[0].sub(&v[1]), &[a.clone(), b.clone()]);
    check(|v| v[0].mul(&v[1]), &[a.clone(), b.clone()]);
    check(|v| v[0].div(&v[1]), &[a, b]);
}

#[test]
fn binary_broadcasting() {
    let x = randn(&[2, 3, 4], 3);
    let row = uniform(&[4], 0.5, 2.0, 4); // bias over the last axis
    let col = uniform(&[3, 1], 0.5, 2.0, 5); // per-row value
    let s = uniform(&[1], 0.5, 2.0, 6);
    check(|v| v[0].add(&v[1]), &[x.clone(), row.clone()]);
    check(|v| v[1].sub(&v[0]), &[x.clone(), col.clone()]);
    check(|v| v[0].mul(&v[1]), &[x.clone(), col.clone()]);
    check(|v| v[0].div(&v[1]), &[x.clone(), row]);
    check(|v| v[1].div(&v[0]), &[uniform(&[2, 3, 4], 0.5, 2.0, 7), s]);
    // both sides broadcast: [3,1] ∘ [1,4] → [3,4]
    check(|v| v[0].mul(&v[1]), &[col, uniform(&[1, 4], -1.0, 1.0, 8)]);
}

#[test]
fn unary() {
    let x = randn(&[2, 5], 9);
    let pos = uniform(&[2, 5], 0.2, 3.0, 10);
    check(|v| Ok(v[0].neg()), std::slice::from_ref(&x));
    check(|v| Ok(v[0].scale(-2.5)), std::slice::from_ref(&x));
    check(|v| Ok(v[0].exp()), std::slice::from_ref(&x));
    check(|v| Ok(v[0].tanh()), std::slice::from_ref(&x));
    check(|v| Ok(v[0].gelu()), std::slice::from_ref(&x));
    check(|v| Ok(v[0].ln()), std::slice::from_ref(&pos));
    check(|v| Ok(v[0].powf(3.0)), std::slice::from_ref(&x));
    check(|v| Ok(v[0].powf(-0.5)), std::slice::from_ref(&pos));
    check(|v| Ok(v[0].powf(1.7)), &[pos]);
}

#[test]
fn relu_away_from_kink() {
    // The kink at 0 has no derivative; stay at least 0.1 away from it.
    let x = Tensor::new([6], vec![-2.0, -0.5, -0.1, 0.1, 0.7, 3.0]).unwrap();
    check(|v| Ok(v[0].relu()), &[x]);
}

#[test]
fn relu_and_gelu_values() {
    let x = Var::param(Tensor::new([4], vec![-1.0f64, 0.0, 0.5, 2.0]).unwrap());
    assert_eq!(x.relu().value().as_slice(), &[0.0, 0.0, 0.5, 2.0]);
    let g = x.gelu();
    let gv = g.value();
    // Reference values of the tanh-approximated GELU (computed independently in Python).
    let expected = [-0.158_808_009_4, 0.0, 0.345_714_009_8, 1.954_597_694_1];
    for (a, b) in gv.as_slice().iter().zip(expected) {
        assert!((a - b).abs() < 1e-9, "{a} vs {b}");
    }
    // relu gradient at exactly 0 is 0
    drop(gv);
    x.relu().sum().unwrap().backward().unwrap();
    assert_eq!(x.grad().unwrap().as_slice(), &[0.0, 0.0, 1.0, 1.0]);
}

#[test]
fn matmul_2d_and_batched() {
    check(|v| v[0].matmul(&v[1]), &[randn(&[3, 4], 11), randn(&[4, 2], 12)]);
    // attention-style batched product
    check(|v| v[0].matmul(&v[1]), &[randn(&[2, 3, 4, 5], 13), randn(&[2, 3, 5, 4], 14)]);
    // shared weight broadcast over the batch: (B, T, D)·(D, E)
    check(|v| v[0].matmul(&v[1]), &[randn(&[2, 3, 4], 15), randn(&[4, 2], 16)]);
    // batch broadcast on the left operand
    check(|v| v[0].matmul(&v[1]), &[randn(&[3, 4], 17), randn(&[5, 4, 2], 18)]);
}

#[test]
fn matmul_nt_gradients_and_values() -> Result<(), MathError> {
    // attention-style Q·Kᵀ, a broadcast right operand, and a broadcast left operand
    check(|v| v[0].matmul_nt(&v[1]), &[randn(&[2, 3, 4, 5], 80), randn(&[2, 3, 6, 5], 81)]);
    check(|v| v[0].matmul_nt(&v[1]), &[randn(&[2, 3, 4], 82), randn(&[5, 4], 83)]);
    check(|v| v[0].matmul_nt(&v[1]), &[randn(&[3, 4], 84), randn(&[2, 5, 4], 85)]);
    let (q, k) = (randn(&[2, 4, 3], 86), randn(&[2, 6, 3], 87));
    let nt = Var::param(q.clone()).matmul_nt(&Var::param(k.clone()))?;
    assert_eq!(*nt.value(), q.matmul(&k.transpose(1, 2)?)?);
    assert!(matches!(Var::param(q).matmul_nt(&Var::param(randn(&[2, 6, 4], 88))), Err(MathError::DimensionMismatch { .. })));
    Ok(())
}

#[test]
fn reductions() {
    let x = randn(&[2, 3, 4], 19);
    check(|v| v[0].sum(), std::slice::from_ref(&x));
    check(|v| v[0].mean(), std::slice::from_ref(&x));
    for axis in 0..3 {
        for keepdim in [false, true] {
            // weight the result so each output position gets a different gradient
            check(
                |v| {
                    let r = v[0].sum_axis(axis, keepdim)?;
                    r.mul(&r)
                },
                std::slice::from_ref(&x),
            );
            check(
                |v| {
                    let r = v[0].mean_axis(axis, keepdim)?;
                    r.mul(&r)
                },
                std::slice::from_ref(&x),
            );
        }
    }
}

#[test]
fn shape_ops() {
    let x = randn(&[2, 3, 4], 20);
    let w = randn(&[6, 4], 21);
    check(|v| v[0].reshape([6, 4])?.mul(&v[1]), &[x.clone(), w]);
    let w2 = randn(&[2, 4, 3], 22);
    check(|v| v[0].transpose(1, 2)?.mul(&v[1]), &[x, w2]);
}

#[test]
fn shapes_of_results() -> Result<(), MathError> {
    let x = Var::param(randn(&[2, 3], 23));
    assert_eq!(x.sum()?.shape(), Shape::Scalar);
    assert_eq!(x.mean()?.shape(), Shape::Scalar);
    assert_eq!(x.sum_axis(1, false)?.shape(), Shape::Vector(2));
    assert_eq!(x.mean_axis(0, true)?.shape(), Shape::Matrix(1, 3));
    assert_eq!(x.transpose(0, 1)?.shape(), Shape::Matrix(3, 2));
    Ok(())
}

#[test]
fn operators() -> Result<(), MathError> {
    let a = Var::param(Tensor::new([2], vec![6.0f64, 8.0])?);
    let b = Var::param(Tensor::new([2], vec![2.0f64, 4.0])?);
    assert_eq!((&a + &b)?.value().as_slice(), &[8.0, 12.0]);
    assert_eq!((&a - &b)?.value().as_slice(), &[4.0, 4.0]);
    assert_eq!((&a * &b)?.value().as_slice(), &[12.0, 32.0]);
    assert_eq!((&a / &b)?.value().as_slice(), &[3.0, 2.0]);
    assert_eq!((-&a).value().as_slice(), &[-6.0, -8.0]);
    Ok(())
}

#[test]
fn forward_errors_propagate() {
    let a = Var::param(randn(&[2, 3], 24));
    let b = Var::param(randn(&[3, 2], 25));
    for r in [a.add(&b), a.sub(&b), a.mul(&b), a.div(&b)] {
        assert!(matches!(r, Err(MathError::ShapeMismatch { .. })));
    }
    assert!(matches!(a.matmul(&a), Err(MathError::DimensionMismatch { .. })));
    assert!(matches!(a.sum_axis(2, false), Err(MathError::OutOfBounds { .. })));
    assert!(matches!(a.mean_axis(2, false), Err(MathError::OutOfBounds { .. })));
    assert!(matches!(a.reshape([5]), Err(MathError::ShapeMismatch { .. })));
    assert!(matches!(a.transpose(0, 2), Err(MathError::OutOfBounds { .. })));
}

#[test]
fn composite_softmax_cross_entropy() {
    // loss = −Σ y·log softmax(z), built from primitives with the max-shift trick.
    let logits = randn(&[4, 5], 26);
    let mut onehot = vec![0.0; 20];
    for (row, class) in [1usize, 0, 4, 2].iter().enumerate() {
        onehot[row * 5 + class] = 1.0;
    }
    let target = Tensor::new([4, 5], onehot).unwrap();
    let loss = |v: &[Var<f64>]| -> Result<Var<f64>, MathError> {
        let z = &v[0];
        let shift = Var::constant(z.value().max_axis(1, true)?); // constant w.r.t. the gradient
        let s = z.sub(&shift)?;
        let log_sum = s.exp().sum_axis(1, true)?.ln();
        let log_p = s.sub(&log_sum)?;
        Ok(Var::constant(target.clone()).mul(&log_p)?.sum()?.neg().scale(1.0 / 4.0))
    };
    check(loss, &[logits]);
}

#[test]
fn composite_mlp() {
    // tanh(x·W1 + b1)·W2 + b2, squared error
    let inputs = [
        randn(&[5, 3], 27), // x (also differentiated, to test input gradients)
        randn(&[3, 4], 28),
        randn(&[4], 29),
        randn(&[4, 2], 30),
        randn(&[2], 31),
    ];
    check(
        |v| {
            let h = v[0].matmul(&v[1])?.add(&v[2])?.tanh();
            let y = h.matmul(&v[3])?.add(&v[4])?;
            y.powf(2.0).mean()
        },
        &inputs,
    );
}

#[test]
fn gradcheck_handles_independent_result() {
    // f does not use its input: gradient is zero everywhere and gradcheck agrees.
    let err = gradcheck(|_| Ok(Var::constant(Tensor::ones([1])?)), &[randn(&[3], 32)], EPS).unwrap();
    assert_eq!(err, 0.0);
}

// ---------- v0.2.0 ops ----------

#[test]
fn log_softmax_and_softmax_gradients() {
    let x = randn(&[3, 4, 5], 40);
    for axis in 0..3 {
        // weight the outputs so the gradient is not trivially zero (Σ softmax = 1)
        let w = randn(&[3, 4, 5], 41 + axis as u64);
        check(|v| v[0].log_softmax(axis)?.mul(&v[1]), &[x.clone(), w.clone()]);
        check(|v| v[0].softmax(axis)?.mul(&v[1]), &[x.clone(), w]);
    }
}

#[test]
fn softmax_values_are_stable() -> Result<(), MathError> {
    let x = Var::param(Tensor::new([2, 3], vec![1.0f64, 2.0, 3.0, 1000.0, 1000.0, 1000.0])?);
    let p = x.softmax(1)?;
    let lp = x.log_softmax(1)?;
    let (pv, lv) = (p.value(), lp.value());
    assert!(pv.iter().chain(lv.iter()).all(|v| v.is_finite()));
    let sums = pv.sum_axis(1, false)?;
    assert!(sums.iter().all(|s| (s - 1.0).abs() < 1e-12));
    let z: f64 = [1f64, 2.0, 3.0].iter().map(|v| v.exp()).sum();
    assert!((lv.as_slice()[2] - (3.0 - z.ln())).abs() < 1e-12);
    assert!((lv.as_slice()[3] + 3f64.ln()).abs() < 1e-12);
    assert!(matches!(x.softmax(2), Err(MathError::OutOfBounds { .. })));
    assert!(matches!(x.log_softmax(2), Err(MathError::OutOfBounds { .. })));
    Ok(())
}

#[test]
fn index_select_values_and_gradient() -> Result<(), MathError> {
    let table = Tensor::new([4, 2], vec![0.0f64, 1.0, 10.0, 11.0, 20.0, 21.0, 30.0, 31.0])?;
    let t = Var::param(table.clone());
    let rows = t.index_select(&[2, 0, 2])?;
    assert_eq!(rows.shape(), Shape::Matrix(3, 2));
    assert_eq!(rows.value().as_slice(), &[20.0, 21.0, 0.0, 1.0, 20.0, 21.0]);
    rows.sum()?.backward()?;
    // row 2 used twice, row 0 once, rows 1 and 3 never
    assert_eq!(t.grad().unwrap().as_slice(), &[1.0, 1.0, 0.0, 0.0, 2.0, 2.0, 0.0, 0.0]);
    check(|v| v[0].index_select(&[3, 1, 1, 0])?.mul(&v[1]), &[table, randn(&[4, 2], 50)]);
    // rank-3 table: selects whole [2, 2] blocks
    let r3 = Var::param(randn(&[3, 2, 2], 51));
    assert_eq!(r3.index_select(&[1])?.shape(), Shape::Tensor(vec![1, 2, 2]));
    Ok(())
}

#[test]
fn index_select_errors() {
    let t = Var::param(randn(&[4, 2], 52));
    assert_eq!(
        t.index_select(&[4]).unwrap_err(),
        MathError::OutOfBounds { index: vec![4], shape: Shape::Matrix(4, 2) }
    );
    assert_eq!(t.index_select(&[]).unwrap_err(), MathError::EmptyTensor);
    let s = Var::param(Tensor::new(Shape::Scalar, vec![1.0f64]).unwrap());
    assert_eq!(s.index_select(&[0]).unwrap_err(), MathError::DimensionMismatch { expected: 1, found: 0 });
}

#[test]
fn scatter_rows_values_and_gradient() -> Result<(), MathError> {
    // rows 0 and 2 go to row 1, row 1 to row 3; rows 0 and 2 of the result stay zero
    let x = Tensor::new([3, 2], vec![1.0f64, 2.0, 10.0, 20.0, 100.0, 200.0])?;
    let v = Var::param(x.clone());
    let out = v.scatter_rows(&[1, 3, 1], 4)?;
    assert_eq!(out.shape(), Shape::Matrix(4, 2));
    assert_eq!(out.value().as_slice(), &[0.0, 0.0, 101.0, 202.0, 0.0, 0.0, 10.0, 20.0]);
    let w = Tensor::new([4, 2], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])?;
    out.mul(&Var::constant(w))?.sum()?.backward()?;
    // each row receives the weights of the row it was sent to
    assert_eq!(v.grad().unwrap().as_slice(), &[3.0, 4.0, 7.0, 8.0, 3.0, 4.0]);
    check(|v| v[0].scatter_rows(&[2, 0, 2, 1], 3)?.mul(&v[1]), &[randn(&[4, 2], 53), randn(&[3, 2], 54)]);
    // it is the transpose of index_select: <scatter(x), y> = <x, select(y)>
    let (a, b) = (randn(&[5, 3], 55), randn(&[4, 3], 56));
    let idx = [3, 0, 3, 2, 1];
    let lhs = Var::constant(a.clone()).scatter_rows(&idx, 4)?.mul(&Var::constant(b.clone()))?.sum()?.item()?;
    let rhs = Var::constant(b).index_select(&idx)?.mul(&Var::constant(a))?.sum()?.item()?;
    assert!((lhs - rhs).abs() < 1e-12);
    // rank 3: whole blocks
    let r3 = Var::param(randn(&[2, 2, 2], 57));
    assert_eq!(r3.scatter_rows(&[1, 1], 3)?.shape(), Shape::Tensor(vec![3, 2, 2]));
    Ok(())
}

#[test]
fn scatter_rows_errors() {
    let t = Var::param(randn(&[3, 2], 58));
    assert_eq!(t.scatter_rows(&[0, 4, 1], 4).unwrap_err(), MathError::OutOfBounds { index: vec![4], shape: Shape::Matrix(4, 2) });
    assert_eq!(t.scatter_rows(&[0, 1], 4).unwrap_err(), MathError::DimensionMismatch { expected: 3, found: 2 });
    assert!(matches!(t.scatter_rows(&[0, 0, 0], 0), Err(MathError::InvalidArgument { .. })));
    let s = Var::param(Tensor::new(Shape::Scalar, vec![1.0f64]).unwrap());
    assert_eq!(s.scatter_rows(&[0], 1).unwrap_err(), MathError::DimensionMismatch { expected: 1, found: 0 });
}

#[test]
fn pick_values_and_gradient() -> Result<(), MathError> {
    let x = Tensor::new([2, 3], vec![1.0f64, 2.0, 3.0, 4.0, 5.0, 6.0])?;
    let v = Var::param(x.clone());
    let p = v.pick(&[2, 0])?;
    assert_eq!(p.value().as_slice(), &[3.0, 4.0]);
    p.sum()?.backward()?;
    assert_eq!(v.grad().unwrap().as_slice(), &[0.0, 0.0, 1.0, 1.0, 0.0, 0.0]);
    check(|v| v[0].pick(&[1, 1])?.mul(&v[1]), &[x, randn(&[2], 53)]);
    Ok(())
}

#[test]
fn pick_errors() {
    let v = Var::param(randn(&[2, 3], 54));
    assert_eq!(v.pick(&[0]).unwrap_err(), MathError::DimensionMismatch { expected: 2, found: 1 });
    assert_eq!(
        v.pick(&[0, 3]).unwrap_err(),
        MathError::OutOfBounds { index: vec![1, 3], shape: Shape::Matrix(2, 3) }
    );
    let r3 = Var::param(randn(&[2, 3, 1], 55));
    assert_eq!(r3.pick(&[0, 0]).unwrap_err(), MathError::DimensionMismatch { expected: 2, found: 3 });
}

#[test]
fn masked_fill_causal_softmax() -> Result<(), MathError> {
    use rust_grad::nn::causal_mask;
    // scores [H=2, T=3, T=3]; the [3, 3] mask broadcasts over heads
    let scores = Var::param(randn(&[2, 3, 3], 56));
    let mask = causal_mask::<f64>(3)?;
    assert_eq!(mask.as_slice(), &[0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]);
    let att = scores.masked_fill(&mask, f64::NEG_INFINITY)?.softmax(2)?;
    let a = att.value();
    for h in 0..2 {
        for i in 0..3 {
            for j in 0..3 {
                let p = a.get(&[h, i, j])?;
                if j > i {
                    assert_eq!(p, 0.0, "future position leaked");
                } else {
                    assert!(p > 0.0);
                }
            }
        }
    }
    assert!(a.get(&[0, 0, 0])? == 1.0, "first query only sees itself");
    drop(a);
    // gradient: masked positions get none (finite fill value for gradcheck)
    check(|v| v[0].masked_fill(&mask, -5.0)?.mul(&v[1]), &[randn(&[2, 3, 3], 57), randn(&[2, 3, 3], 58)]);
    assert!(matches!(
        scores.masked_fill(&causal_mask(4)?, 0.0),
        Err(MathError::ShapeMismatch { .. })
    ));
    Ok(())
}

// ---------- fused kernels ----------

#[test]
fn fused_softmax_matches_general_path() -> Result<(), MathError> {
    // last axis (fused) vs. the same data permuted so the axis is not last (general path)
    let x = randn(&[3, 4, 6], 70);
    let fused = Var::param(x.clone()).softmax(2)?.value().clone();
    let general = Var::param(x.transpose(1, 2)?).softmax(1)?.value().transpose(1, 2)?;
    assert!(fused.iter().zip(general.iter()).all(|(a, b)| (a - b).abs() < 1e-14));
    let lf = Var::param(x.clone()).log_softmax(2)?.value().clone();
    let lg = Var::param(x.transpose(1, 2)?).log_softmax(1)?.value().transpose(1, 2)?;
    assert!(lf.iter().zip(lg.iter()).all(|(a, b)| (a - b).abs() < 1e-14));
    // -inf entries (masking) and an all -inf row
    let m = Var::param(Tensor::new([2, 3], vec![0.0, f64::NEG_INFINITY, 1.0, f64::NEG_INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY])?);
    let p = m.softmax(1)?;
    let p = p.value();
    assert_eq!(p.as_slice()[1], 0.0);
    assert!((p.as_slice()[0] + p.as_slice()[2] - 1.0).abs() < 1e-15);
    assert!(p.as_slice()[3..].iter().all(|v| v.is_nan()));
    Ok(())
}

#[test]
fn fused_layer_norm_matches_reference() -> Result<(), MathError> {
    use rust_grad::nn::functional::{layer_norm, layer_norm_reference};
    let (x, g, b) = (randn(&[2, 3, 7], 71).scale(4.0), randn(&[7], 72), randn(&[7], 73));
    let vars = |t: &Tensor<f64>| Var::param(t.clone());
    let (xf, gf, bf) = (vars(&x), vars(&g), vars(&b));
    let (xr, gr, br) = (vars(&x), vars(&g), vars(&b));
    let w = Var::constant(randn(&[2, 3, 7], 74));
    let yf = layer_norm(&xf, &gf, &bf, 1e-5)?;
    let yr = layer_norm_reference(&xr, &gr, &br, 1e-5)?;
    assert!(yf.value().iter().zip(yr.value().iter()).all(|(a, c)| (a - c).abs() < 1e-12));
    yf.mul(&w)?.sum()?.backward()?;
    yr.mul(&w)?.sum()?.backward()?;
    for (a, c) in [(&xf, &xr), (&gf, &gr), (&bf, &br)] {
        let (ga, gc) = (a.grad().unwrap(), c.grad().unwrap());
        assert!(ga.iter().zip(gc.iter()).all(|(p, q)| (p - q).abs() < 1e-10));
    }
    check(|v| layer_norm(&v[0], &v[1], &v[2], 1e-5)?.mul(&v[3]), &[x, g, b, randn(&[2, 3, 7], 75)]);
    // shape errors
    let bad = Var::param(randn(&[6], 76));
    assert!(matches!(xf.layer_norm(&bad, &bf, 1e-5), Err(MathError::ShapeMismatch { .. })));
    assert!(matches!(xf.layer_norm(&gf, &bad, 1e-5), Err(MathError::ShapeMismatch { .. })));
    Ok(())
}

#[test]
fn gelu_f32_is_the_same_for_every_position_and_form() {
    use rust_grad::nn::functional::{gelu_scalar, gelu_slice};
    // 150 elements: whole 64-element blocks and a remainder
    let xs: Vec<f32> = (0..150).map(|i| i as f32 * 0.11 - 8.0).collect();
    let mut slice = xs.clone();
    gelu_slice(&mut slice);
    let var = Var::param(Tensor::new([150], xs.clone()).unwrap());
    let y = var.gelu();
    y.sum().unwrap().backward().unwrap();
    let wide = Var::param(Tensor::new([150], xs.iter().map(|&x| f64::from(x)).collect()).unwrap());
    let wide_y = wide.gelu();
    wide_y.sum().unwrap().backward().unwrap();
    let (grad, wide_grad) = (var.grad().unwrap(), wide.grad().unwrap());
    for i in 0..150 {
        assert_eq!(slice[i].to_bits(), gelu_scalar(xs[i]).to_bits());
        assert_eq!(slice[i].to_bits(), y.value().as_slice()[i].to_bits());
        // f64 (which uses the scalar `exp`) is the reference
        assert!((f64::from(slice[i]) - wide_y.value().as_slice()[i]).abs() < 2e-6, "x = {}", xs[i]);
        assert!((f64::from(grad.as_slice()[i]) - wide_grad.as_slice()[i]).abs() < 4e-6, "x = {}", xs[i]);
    }
}

#[test]
fn masked_f32_softmax_matches_f64() {
    let n = 37;
    let x: Vec<f32> = (0..n * n).map(|e| if e % n > e / n { f32::NEG_INFINITY } else { (e * 7 % 23) as f32 * 0.4 }).collect();
    let wide = Var::param(Tensor::new([n, n], x.iter().map(|&v| f64::from(v)).collect()).unwrap()).softmax(1).unwrap();
    let p = Var::param(Tensor::new([n, n], x).unwrap()).softmax(1).unwrap();
    for (e, (&a, &b)) in p.value().iter().zip(wide.value().iter()).enumerate() {
        assert!((f64::from(a) - b).abs() < 2e-7, "{a} vs {b}");
        assert!(e % n <= e / n || a == 0.0); // masked entries are exactly zero
    }
}

#[test]
fn masked_fill_mask_must_broadcast_to_the_input() {
    let x = Var::param(randn(&[2, 3], 90));
    for dims in [vec![4], vec![2, 2, 3], vec![3, 1]] {
        let mask = Tensor::<f64>::zeros(dims).unwrap();
        let want = MathError::ShapeMismatch { expected: x.shape(), found: mask.shape().clone() };
        assert_eq!(x.masked_fill(&mask, 0.0).err(), Some(want));
    }
    // a mask of size 1 along an axis is broadcast
    let mask = Tensor::new([2, 1], vec![0.0, 1.0]).unwrap();
    let y = x.masked_fill(&mask, 9.0).unwrap();
    assert_eq!(y.value().as_slice()[3..], [9.0; 3]);
    y.sum().unwrap().backward().unwrap();
    assert_eq!(x.grad().unwrap().as_slice(), [1.0, 1.0, 1.0, 0.0, 0.0, 0.0]);
}

#[test]
fn silu_values_and_gradient() {
    let x = Tensor::new([5], vec![-3.0f64, -0.5, 0.0, 0.7, 2.5]).unwrap();
    // reference: Python, x / (1 + math.exp(-x))
    let want = [-0.14227761953270035, -0.1887703343990727, 0.0, 0.46773144051771626, 2.3103545499468914];
    let y = Var::param(x).silu();
    for (a, b) in y.value().iter().zip(want) {
        assert!((a - b).abs() < 1e-15, "{a} vs {b}");
    }
    check(|v| Ok(v[0].silu()), &[randn(&[3, 5], 81).scale(3.0)]);
}

#[test]
fn silu_f32_is_the_same_for_every_position_and_form() {
    use rust_grad::nn::functional::silu_slice;
    // 150 elements: whole 64-element blocks and a remainder, out to where exp overflows
    let xs: Vec<f32> = (0..150).map(|i| i as f32 * 1.4 - 105.0).collect();
    let mut slice = xs.clone();
    silu_slice(&mut slice);
    let var = Var::param(Tensor::new([150], xs.clone()).unwrap());
    let y = var.silu();
    y.sum().unwrap().backward().unwrap();
    let grad = var.grad().unwrap();
    for i in 0..150 {
        let x = f64::from(xs[i]);
        let mut one = [xs[i]];
        silu_slice(&mut one);
        assert_eq!(slice[i].to_bits(), one[0].to_bits());
        assert_eq!(slice[i].to_bits(), y.value().as_slice()[i].to_bits());
        let s = 1.0 / (1.0 + (-x).exp());
        assert!((f64::from(slice[i]) - x * s).abs() <= 2e-6 * x.abs().max(1.0), "x = {x}");
        let d = s * (1.0 + x * (1.0 - s));
        assert!((f64::from(grad.as_slice()[i]) - d).abs() < 4e-6, "x = {x}");
        assert!(grad.as_slice()[i].is_finite());
    }
}

#[test]
fn rms_norm_values_and_gradients() -> Result<(), MathError> {
    use rust_grad::nn::functional::{rms_norm, rms_norm_slice};
    let x = Tensor::new([2, 4], vec![1.0f64, -2.0, 3.0, 0.5, 0.1, 0.2, -0.3, 4.0])?;
    let w = Tensor::new([4], vec![0.5, 1.0, -1.0, 2.0])?;
    // reference: Python, x / sqrt(mean(x²) + 1e-5) · w
    let want = [
        0.26490609961523515, -1.0596243984609406, -1.5894365976914109, 0.5298121992304703,
        0.024891306735203664, 0.09956522694081466, 0.14934784041122195, 3.9826090776325858,
    ];
    let y = rms_norm(&Var::param(x.clone()), &Var::param(w.clone()), 1e-5)?;
    for (a, b) in y.value().iter().zip(want) {
        assert!((a - b).abs() < 1e-15, "{a} vs {b}");
    }
    let mut out = [0.0; 8];
    rms_norm_slice(x.as_slice(), w.as_slice(), 1e-5, &mut out)?;
    assert_eq!(out, y.value().as_slice());
    check(|v| rms_norm(&v[0], &v[1], 1e-5)?.mul(&v[2]), &[randn(&[2, 3, 7], 82).scale(3.0), randn(&[7], 83), randn(&[2, 3, 7], 84)]);
    // errors
    let xv = Var::param(x.clone());
    let bad = Var::param(randn(&[3], 85));
    assert!(matches!(xv.rms_norm(&bad, 1e-5), Err(MathError::ShapeMismatch { .. })));
    let scalar = Var::param(Tensor::new(Shape::Scalar, vec![1.0])?);
    assert!(matches!(scalar.rms_norm(&bad, 1e-5), Err(MathError::DimensionMismatch { expected: 1, found: 0 })));
    for (len, wlen, olen) in [(8, 3, 8), (8, 0, 8), (8, 4, 7)] {
        let mut o = vec![0.0; olen];
        let r = rms_norm_slice(&vec![1.0; len], &vec![1.0; wlen], 1e-5, &mut o);
        assert!(matches!(r, Err(MathError::DimensionMismatch { .. })), "{len} {wlen} {olen}");
    }
    Ok(())
}

#[test]
fn rope_gradient_and_slice_form() -> Result<(), MathError> {
    use rust_grad::nn::functional::{rope, rope_slice};
    let (cos, sin) = (uniform(&[3, 2], -1.0, 1.0, 86), uniform(&[3, 2], -1.0, 1.0, 87));
    check(|v| rope(&v[0], &cos, &sin)?.mul(&v[1]), &[randn(&[2, 2, 3, 4], 88), randn(&[2, 2, 3, 4], 89)]);
    // slice form: two heads at position 1 of a [2 heads, 3 positions, 4] tensor
    let x = randn(&[2, 3, 4], 90);
    let y = rope(&Var::param(x.clone()), &cos, &sin)?;
    let mut heads: Vec<f64> = (0..2).flat_map(|h| x.as_slice()[h * 12 + 4..h * 12 + 8].to_vec()).collect();
    rope_slice(&mut heads, &cos.as_slice()[2..4], &sin.as_slice()[2..4])?;
    for h in 0..2 {
        assert_eq!(heads[h * 4..h * 4 + 4], y.value().as_slice()[h * 12 + 4..h * 12 + 8]);
    }
    // errors
    let xv = Var::param(x);
    assert!(matches!(xv.rope(&randn(&[2, 2], 91), &sin), Err(MathError::ShapeMismatch { .. })));
    assert!(matches!(xv.rope(&cos, &randn(&[3, 3], 92)), Err(MathError::ShapeMismatch { .. })));
    let odd = Var::param(randn(&[3, 5], 93));
    assert!(matches!(odd.rope(&cos, &sin), Err(MathError::InvalidArgument { .. })));
    let flat = Var::param(randn(&[4], 94));
    assert_eq!(flat.rope(&cos, &sin).unwrap_err(), MathError::DimensionMismatch { expected: 2, found: 1 });
    for (len, c, s) in [(6, 2, 2), (8, 0, 0), (8, 2, 1)] {
        let r = rope_slice(&mut vec![1.0; len], &vec![1.0; c], &vec![0.0; s]);
        assert!(matches!(r, Err(MathError::DimensionMismatch { .. })), "{len} {c} {s}");
    }
    Ok(())
}

#[test]
fn causal_softmax_gradients_and_errors() {
    // [2, 3, 4, 4] blocks and a plain [5, 5] matrix, with a scale as in attention
    check(|v| v[0].causal_softmax(0.7), &[randn(&[2, 3, 4, 4], 91)]);
    check(|v| v[0].causal_softmax(1.0), &[randn(&[5, 5], 92)]);
    let x = Var::param(randn(&[3, 4], 93));
    assert_eq!(x.causal_softmax(1.0).unwrap_err(), MathError::DimensionMismatch { expected: 4, found: 3 });
    let v = Var::param(randn(&[4], 94));
    assert_eq!(v.causal_softmax(1.0).unwrap_err(), MathError::DimensionMismatch { expected: 2, found: 1 });
}

#[test]
fn causal_softmax_values() -> Result<(), MathError> {
    // reference: Python, row i = softmax(x[i, :i+1] * 0.5) followed by zeros
    let x = Tensor::new([3, 3], vec![1.0f64, 9.0, 9.0, 2.0, -1.0, 9.0, 0.5, 0.25, 3.0])?;
    let want = [
        1.0, 0.0, 0.0,
        0.8175744761936437, 0.18242552380635632, 0.0,
        0.18612131127082523, 0.16425148070148662, 0.6496272080276881,
    ];
    let y = Var::param(x).causal_softmax(0.5)?;
    for (a, b) in y.value().iter().zip(want) {
        assert!((a - b).abs() < 1e-15, "{a} vs {b}");
    }
    Ok(())
}

#[test]
fn swiglu_gradients_and_errors() {
    check(|v| v[0].swiglu(&v[1]), &[randn(&[3, 7], 95).scale(3.0), randn(&[3, 7], 96)]);
    let (a, b) = (Var::param(randn(&[2, 3], 97)), Var::param(randn(&[3, 2], 98)));
    assert_eq!(a.swiglu(&b).unwrap_err(), MathError::ShapeMismatch { expected: Shape::Matrix(2, 3), found: Shape::Matrix(3, 2) });
}

#[test]
fn split_and_merge_heads_gradients_and_errors() -> Result<(), MathError> {
    check(|v| v[0].split_heads(3), &[randn(&[2, 4, 6], 99)]);
    check(|v| v[0].merge_heads(), &[randn(&[2, 3, 4, 2], 100)]);
    // a round trip gives the input back; element (b, t, h·hd + j) lands at (b, h, t, j)
    let x = Var::param(randn(&[2, 4, 6], 101));
    let s = x.split_heads(3)?;
    assert_eq!(s.shape(), Shape::from([2, 3, 4, 2].as_slice()));
    assert_eq!(s.value().get(&[1, 2, 3, 1])?, x.value().get(&[1, 3, 5])?);
    assert_eq!(s.merge_heads()?.value().as_slice(), x.value().as_slice());
    assert_eq!(x.split_heads(4).unwrap_err(), MathError::InvalidArgument { reason: "4 heads do not divide the width 6".into() });
    assert!(matches!(x.split_heads(0), Err(MathError::InvalidArgument { .. })));
    assert_eq!(s.split_heads(1).unwrap_err(), MathError::DimensionMismatch { expected: 3, found: 4 });
    assert_eq!(x.merge_heads().unwrap_err(), MathError::DimensionMismatch { expected: 4, found: 3 });
    Ok(())
}
