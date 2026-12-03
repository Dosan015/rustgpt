use rust_grad::{gradcheck, no_grad, Var};
use rust_math::{MathError, Tensor};

fn cube(x: &Var<f64>) -> Var<f64> {
    let value = x.value().map(|v| v * v * v);
    Var::custom(value, vec![x.clone()], |g, inputs, _| Ok(vec![g.zip_with(inputs[0], |g, x| 3.0 * g * x * x)?]))
}

#[test]
fn custom_operation() {
    let x = Tensor::new([3], vec![0.5, -1.0, 2.0]).unwrap();
    let err = gradcheck(|v| cube(&v[0]).mul(&v[0]), std::slice::from_ref(&x), 1e-6).unwrap();
    assert!(err < 1e-6, "{err}");
    assert!(!cube(&Var::constant(x.clone())).requires_grad());
    let p = Var::param(x);
    assert!(cube(&p).requires_grad());
    assert!(!no_grad(|| cube(&p)).requires_grad());
}

#[test]
fn wrong_gradients_are_errors() {
    let p = Var::param(Tensor::<f64>::ones([2]).unwrap());
    let none = Var::custom(Tensor::ones([1]).unwrap(), vec![p.clone()], |_, _, _| Ok(vec![]));
    assert_eq!(none.backward(), Err(MathError::DimensionMismatch { expected: 1, found: 0 }));
    let wrong = Var::custom(Tensor::ones([1]).unwrap(), vec![p.clone()], |_, _, _| Ok(vec![Tensor::ones([3])?]));
    assert!(matches!(wrong.backward(), Err(MathError::ShapeMismatch { .. })));
    assert!(p.grad().is_none());
}
