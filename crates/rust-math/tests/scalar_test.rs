use rust_math::{DType, Scalar, Shape};

#[test]
fn construct_and_access() {
    let mut s = Scalar::new(2.5f32);
    assert_eq!(s.value(), 2.5);
    s.set(-1.0);
    assert_eq!(s.value(), -1.0);
    assert_eq!(Scalar::<f64>::zero().value(), 0.0);
    assert_eq!(Scalar::<f64>::one().value(), 1.0);
    assert_eq!(Scalar::<f32>::default(), Scalar::zero());
    assert_eq!(Scalar::from(3.0f64), Scalar::new(3.0));
}

#[test]
fn metadata() {
    let s = Scalar::new(1.0f64);
    assert_eq!(s.shape(), Shape::Scalar);
    assert_eq!(s.rank(), 0);
    assert_eq!(s.dtype(), DType::F64);
    assert_eq!(Scalar::new(1.0f32).dtype(), DType::F32);
}

#[test]
fn display() {
    assert_eq!(Scalar::new(1.5f32).to_string(), "1.5");
}

#[test]
fn arithmetic() {
    let (a, b) = (Scalar::new(6.0f32), Scalar::new(2.0f32));
    assert_eq!((a + b).value(), 8.0);
    assert_eq!((a - b).value(), 4.0);
    assert_eq!((a * b).value(), 12.0);
    assert_eq!((a / b).value(), 3.0);
    assert_eq!((-a).value(), -6.0);
    assert!((a / Scalar::zero()).value().is_infinite());
}
