//! Graph semantics: leaves, accumulation, shared nodes, errors.

use rust_grad::Var;
use rust_math::{MathError, Shape, Tensor};

fn v(data: &[f64]) -> Tensor<f64> {
    Tensor::new([data.len()], data.to_vec()).unwrap()
}

#[test]
fn leaves() {
    let p = Var::param(v(&[1.0, 2.0]));
    let c = Var::constant(v(&[3.0]));
    assert!(p.requires_grad() && p.is_leaf());
    assert!(!c.requires_grad() && c.is_leaf());
    assert!(Var::new(v(&[1.0]), true).requires_grad());
    assert_eq!(p.shape(), Shape::Vector(2));
    assert_eq!(p.grad(), None);
    assert_eq!(c.item(), Ok(3.0));
    assert_eq!(p.item(), Err(MathError::DimensionMismatch { expected: 1, found: 2 }));
}

#[test]
fn ops_on_constants_record_nothing() {
    let a = Var::constant(v(&[1.0, 2.0]));
    let y = a.mul(&a).unwrap().exp();
    assert!(!y.requires_grad());
    assert!(y.is_leaf());
    assert!(matches!(y.sum().unwrap().backward(), Err(MathError::InvalidArgument { .. })));
}

#[test]
fn shared_node_gets_summed_gradient() {
    // y = x·x → dy/dx = 2x
    let x = Var::param(v(&[3.0, -2.0]));
    x.mul(&x).unwrap().sum().unwrap().backward().unwrap();
    assert_eq!(x.grad().unwrap().as_slice(), &[6.0, -4.0]);
}

#[test]
fn diamond_graph() {
    // a = 2x, b = x², y = a·b = 2x³ → dy/dx = 6x²
    let x = Var::param(v(&[2.0]));
    let a = x.scale(2.0);
    let b = x.powf(2.0);
    let y = a.mul(&b).unwrap();
    assert!(!y.is_leaf());
    y.backward().unwrap();
    assert_eq!(x.grad().unwrap().as_slice(), &[24.0]);
}

#[test]
fn constants_receive_no_gradient() {
    let x = Var::param(v(&[1.0, 2.0]));
    let c = Var::constant(v(&[5.0, 7.0]));
    x.mul(&c).unwrap().sum().unwrap().backward().unwrap();
    assert_eq!(x.grad().unwrap().as_slice(), &[5.0, 7.0]);
    assert_eq!(c.grad(), None);
}

#[test]
fn gradients_accumulate_until_zeroed() {
    let x = Var::param(v(&[1.0, 2.0]));
    let loss = x.mul(&x).unwrap().sum().unwrap();
    loss.backward().unwrap();
    loss.backward().unwrap(); // same graph again: leaf accumulates, intermediates do not double
    assert_eq!(x.grad().unwrap().as_slice(), &[4.0, 8.0]);
    x.zero_grad();
    assert_eq!(x.grad(), None);
    loss.backward().unwrap();
    assert_eq!(x.grad().unwrap().as_slice(), &[2.0, 4.0]);
}

#[test]
fn backward_on_a_leaf() {
    let x = Var::param(v(&[4.0]));
    x.backward().unwrap();
    assert_eq!(x.grad().unwrap().as_slice(), &[1.0]);
}

#[test]
fn backward_requires_one_element() {
    let x = Var::param(v(&[1.0, 2.0]));
    let y = x.scale(3.0);
    assert_eq!(y.backward(), Err(MathError::DimensionMismatch { expected: 1, found: 2 }));
}

#[test]
fn backward_with_seed() {
    let x = Var::param(v(&[1.0, 2.0]));
    let y = x.scale(3.0);
    y.backward_with(v(&[1.0, 10.0])).unwrap();
    assert_eq!(x.grad().unwrap().as_slice(), &[3.0, 30.0]);
    assert_eq!(
        y.backward_with(v(&[1.0])),
        Err(MathError::ShapeMismatch { expected: Shape::Vector(2), found: Shape::Vector(1) })
    );
}

#[test]
fn set_value_and_detach() {
    let w = Var::param(v(&[1.0, 2.0]));
    w.set_value(v(&[5.0, 6.0])).unwrap();
    assert_eq!(w.value().as_slice(), &[5.0, 6.0]);
    assert_eq!(
        w.set_value(v(&[1.0])),
        Err(MathError::ShapeMismatch { expected: Shape::Vector(2), found: Shape::Vector(1) })
    );
    let y = w.scale(2.0);
    assert!(matches!(y.set_value(v(&[0.0, 0.0])), Err(MathError::InvalidArgument { .. })));

    let d = y.detach();
    assert!(!d.requires_grad() && d.is_leaf());
    assert_eq!(d.value().as_slice(), &[10.0, 12.0]);
}

#[test]
fn deep_chain_does_not_overflow_the_stack() {
    // Both backward and dropping the graph must be iterative.
    let x = Var::param(v(&[1.0]));
    let mut y = x.clone();
    for _ in 0..200_000 {
        y = y.scale(1.0);
    }
    y.backward().unwrap();
    assert_eq!(x.grad().unwrap().as_slice(), &[1.0]);
    drop(y);
    assert!(x.grad().is_some(), "leaf survives the graph being dropped");
}

#[test]
fn clone_is_the_same_node() {
    let x = Var::param(v(&[2.0]));
    let alias = x.clone();
    alias.powf(2.0).backward().unwrap();
    assert_eq!(x.grad().unwrap().as_slice(), &[4.0]);
}

#[test]
fn debug_format() {
    let s = format!("{:?}", Var::param(v(&[1.0])));
    assert!(s.contains("Var") && s.contains("requires_grad: true") && s.contains("is_leaf: true"));
}

#[test]
fn works_with_f32() {
    let x = Var::param(Tensor::new([2], vec![1.0f32, -1.0]).unwrap());
    x.tanh().gelu().relu().sum().unwrap().backward().unwrap();
    assert_eq!(x.grad().unwrap().len(), 2);
}

#[test]
fn set_grad_checks_shape() {
    let x = Var::param(v(&[1.0, 2.0]));
    x.set_grad(Some(v(&[5.0, 6.0]))).unwrap();
    assert_eq!(x.grad().unwrap().as_slice(), &[5.0, 6.0]);
    assert_eq!(
        x.set_grad(Some(v(&[1.0]))),
        Err(MathError::ShapeMismatch { expected: Shape::Vector(2), found: Shape::Vector(1) })
    );
    x.set_grad(None).unwrap();
    assert!(x.grad().is_none());
}

#[test]
fn no_grad_records_nothing_and_restores() {
    use rust_grad::{is_grad_enabled, no_grad};
    let x = Var::param(v(&[2.0]));
    assert!(is_grad_enabled());
    let y = no_grad(|| {
        assert!(!is_grad_enabled());
        let inner = no_grad(|| x.mul(&x).unwrap()); // nesting
        assert!(!is_grad_enabled(), "inner no_grad does not re-enable");
        inner.exp()
    });
    assert!(is_grad_enabled());
    assert!(!y.requires_grad() && y.is_leaf());
    assert_eq!(y.value().as_slice(), &[4f64.exp()]);
    assert!(x.mul(&x).unwrap().requires_grad(), "recording resumes");

    // restored even when the closure panics
    let r = std::panic::catch_unwind(|| no_grad(|| panic!("boom")));
    assert!(r.is_err());
    assert!(is_grad_enabled());
}
