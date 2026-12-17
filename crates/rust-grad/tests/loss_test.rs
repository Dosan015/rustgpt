use rust_grad::loss::{cross_entropy, cross_entropy_ignoring, mse};
use rust_grad::{gradcheck, Var};
use rust_math::{MathError, Rng, Shape, Tensor};

fn randn(shape: &[usize], seed: u64) -> Tensor<f64> {
    Tensor::randn(shape, 0.0, 1.0, &mut Rng::new(seed)).unwrap()
}

#[test]
fn cross_entropy_value() -> Result<(), MathError> {
    let logits = Tensor::new([2, 3], vec![1.0f64, 2.0, 3.0, 0.5, 0.5, 0.5])?;
    let loss = cross_entropy(&Var::param(logits), &[2, 0])?;
    // row 0: −log softmax(1,2,3)[2]; row 1: uniform → ln 3
    let z: f64 = [1f64, 2.0, 3.0].iter().map(|v| v.exp()).sum();
    let expected = ((z.ln() - 3.0) + 3f64.ln()) / 2.0;
    assert!((loss.item()? - expected).abs() < 1e-12);
    assert_eq!(loss.shape(), Shape::Scalar);
    Ok(())
}

#[test]
fn cross_entropy_gradient_is_softmax_minus_onehot() -> Result<(), MathError> {
    let x = Var::param(Tensor::new([1, 3], vec![1.0f64, 2.0, 3.0])?);
    cross_entropy(&x, &[1])?.backward()?;
    let e: Vec<f64> = [1f64, 2.0, 3.0].iter().map(|v| v.exp()).collect();
    let z: f64 = e.iter().sum();
    let expected = [e[0] / z, e[1] / z - 1.0, e[2] / z];
    for (g, t) in x.grad().unwrap().iter().zip(expected) {
        assert!((g - t).abs() < 1e-12);
    }
    let err = gradcheck(|v| cross_entropy(&v[0], &[4, 0, 2, 2]), &[randn(&[4, 5], 1)], 1e-6).unwrap();
    assert!(err < 1e-6, "{err}");
    Ok(())
}

#[test]
fn cross_entropy_errors() {
    let x = Var::param(randn(&[2, 3], 2));
    assert_eq!(cross_entropy(&x, &[0]).unwrap_err(), MathError::DimensionMismatch { expected: 2, found: 1 });
    assert!(matches!(cross_entropy(&x, &[0, 3]), Err(MathError::OutOfBounds { .. })));
    let r3 = Var::param(randn(&[2, 3, 4], 3));
    assert_eq!(cross_entropy(&r3, &[0, 0]).unwrap_err(), MathError::DimensionMismatch { expected: 2, found: 3 });
}

#[test]
fn cross_entropy_ignoring_gradients_and_errors() {
    // rows 1 and 3 skipped (one with a target that is no class, one that is)
    let err = gradcheck(|v| cross_entropy_ignoring(&v[0], &[4, usize::MAX, 2, usize::MAX], usize::MAX), &[randn(&[4, 5], 4)], 1e-6).unwrap();
    assert!(err < 1e-6, "{err}");
    let err = gradcheck(|v| cross_entropy_ignoring(&v[0], &[4, 0, 2, 0], 0), &[randn(&[4, 5], 5)], 1e-6).unwrap();
    assert!(err < 1e-6, "{err}");
    let x = Var::param(randn(&[2, 3], 6));
    assert_eq!(cross_entropy_ignoring(&x, &[0], 9).unwrap_err(), MathError::DimensionMismatch { expected: 2, found: 1 });
    assert_eq!(
        cross_entropy_ignoring(&x, &[0, 3], 9).unwrap_err(),
        MathError::OutOfBounds { index: vec![1, 3], shape: Shape::from([2, 3]) }
    );
    assert!(cross_entropy_ignoring(&x, &[0, 3], 3).is_ok());
}

#[test]
fn mse_value_gradient_errors() -> Result<(), MathError> {
    let p = Var::param(Tensor::new([3], vec![1.0f64, 2.0, 3.0])?);
    let t = Var::constant(Tensor::new([3], vec![1.0f64, 0.0, 6.0])?);
    let l = mse(&p, &t)?;
    assert_eq!(l.item()?, (0.0 + 4.0 + 9.0) / 3.0);
    l.backward()?;
    assert_eq!(p.grad().unwrap().as_slice(), &[0.0, 4.0 / 3.0, -2.0]);
    let err = gradcheck(|v| mse(&v[0], &v[1]), &[randn(&[2, 3], 4), randn(&[2, 3], 5)], 1e-6).unwrap();
    assert!(err < 1e-6);
    let wrong = Var::constant(Tensor::new([1], vec![0.0f64])?);
    assert_eq!(
        mse(&p, &wrong).unwrap_err(),
        MathError::ShapeMismatch { expected: Shape::Vector(3), found: Shape::Vector(1) }
    );
    Ok(())
}
