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
