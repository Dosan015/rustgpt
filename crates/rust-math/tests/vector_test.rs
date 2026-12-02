use rust_math::{DType, MathError, Shape, Vector};

#[test]
fn constructors() {
    assert_eq!(Vector::<f32>::zeros(3).unwrap().as_slice(), &[0.0; 3]);
    assert_eq!(Vector::<f64>::ones(2).unwrap().as_slice(), &[1.0; 2]);
    assert_eq!(Vector::filled(2, 7.0f32).unwrap().into_vec(), vec![7.0, 7.0]);
    assert_eq!(Vector::new(vec![1.0f32, 2.0]).unwrap().as_slice(), &[1.0, 2.0]);
    let v: Vector<f32> = vec![4.0].try_into().unwrap();
    assert_eq!(v.len(), 1);
}

#[test]
fn empty_is_rejected() {
    assert_eq!(Vector::<f32>::new(vec![]), Err(MathError::EmptyTensor));
    assert_eq!(Vector::<f32>::zeros(0), Err(MathError::EmptyTensor));
    assert_eq!(Vector::<f32>::ones(0), Err(MathError::EmptyTensor));
    assert_eq!(Vector::<f32>::try_from(vec![]), Err(MathError::EmptyTensor));
}

#[test]
fn metadata() {
    let v = Vector::<f64>::zeros(768).unwrap();
    assert_eq!(v.len(), 768);
    assert_eq!(v.shape(), Shape::Vector(768));
    assert_eq!(v.dtype(), DType::F64);
    assert_eq!(v.buffer().len(), 768);
}

#[test]
fn get_set() {
    let mut v = Vector::new(vec![1.0f32, 2.0, 3.0]).unwrap();
    assert_eq!(v.get(2), Ok(3.0));
    v.set(2, 30.0).unwrap();
    assert_eq!(v.get(2), Ok(30.0));
    let oob = MathError::OutOfBounds { index: vec![3], shape: Shape::Vector(3) };
    assert_eq!(v.get(3), Err(oob.clone()));
    assert_eq!(v.set(3, 0.0), Err(oob));
}

#[test]
fn iteration() {
    let v = Vector::new(vec![1.0f32, 2.0, 3.0]).unwrap();
    assert_eq!(v.iter().copied().collect::<Vec<_>>(), vec![1.0, 2.0, 3.0]);
    let mut sum = 0.0;
    for x in &v {
        sum += x;
    }
    assert_eq!(sum, 6.0);
}

#[test]
fn display_and_debug() {
    let v = Vector::new(vec![1.0f32, 2.5]).unwrap();
    assert_eq!(v.to_string(), "[1, 2.5]");
    assert!(format!("{v:?}").contains("Vector"));
}

fn v(data: &[f32]) -> Vector<f32> {
    Vector::new(data.to_vec()).unwrap()
}

#[test]
fn elementwise() {
    let (a, b) = (v(&[1.0, 2.0, 3.0]), v(&[4.0, 5.0, 6.0]));
    assert_eq!(a.add(&b).unwrap(), v(&[5.0, 7.0, 9.0]));
    assert_eq!(b.sub(&a).unwrap(), v(&[3.0, 3.0, 3.0]));
    assert_eq!(a.mul(&b).unwrap(), v(&[4.0, 10.0, 18.0]));
    assert_eq!(b.div(&a).unwrap(), v(&[4.0, 2.5, 2.0]));
    assert_eq!(a.scale(2.0), v(&[2.0, 4.0, 6.0]));
    assert_eq!(a.map(|x| x * x), v(&[1.0, 4.0, 9.0]));
    assert_eq!(-&a, v(&[-1.0, -2.0, -3.0]));
}

#[test]
fn operators() -> Result<(), MathError> {
    let (a, b) = (v(&[1.0, 2.0]), v(&[3.0, 4.0]));
    assert_eq!((&a + &b)?, v(&[4.0, 6.0]));
    assert_eq!((&a - &b)?, v(&[-2.0, -2.0]));
    assert_eq!((&a * &b)?, v(&[3.0, 8.0]));
    assert_eq!((&b / &a)?, v(&[3.0, 2.0]));
    Ok(())
}

#[test]
fn length_one_broadcasts() {
    let a = v(&[1.0, 2.0, 3.0]);
    assert_eq!(a.mul(&v(&[10.0])).unwrap(), v(&[10.0, 20.0, 30.0]));
    assert_eq!(v(&[10.0]).sub(&a).unwrap(), v(&[9.0, 8.0, 7.0]));
}

#[test]
fn elementwise_mismatch() {
    let err = MathError::ShapeMismatch { expected: Shape::Vector(2), found: Shape::Vector(3) };
    assert_eq!(v(&[1.0, 2.0]).add(&v(&[1.0, 2.0, 3.0])), Err(err.clone()));
    assert_eq!(&v(&[1.0, 2.0]) / &v(&[1.0, 2.0, 3.0]), Err(err));
}

#[test]
fn dot() {
    assert_eq!(v(&[1.0, 2.0, 3.0]).dot(&v(&[4.0, 5.0, 6.0])), Ok(32.0));
    assert_eq!(
        v(&[1.0]).dot(&v(&[1.0, 2.0])),
        Err(MathError::DimensionMismatch { expected: 1, found: 2 })
    );
}

#[test]
fn division_by_zero_is_ieee() {
    let r = v(&[1.0, 0.0]).div(&v(&[0.0, 0.0])).unwrap();
    assert!(r.get(0).unwrap().is_infinite());
    assert!(r.get(1).unwrap().is_nan());
}
