use rust_math::{DType, MathError, Matrix, Scalar, Shape, Tensor, Vector};

#[test]
fn constructors() {
    let z = Tensor::<f32>::zeros([2, 3, 4]).unwrap();
    assert_eq!(z.len(), 24);
    assert!(z.iter().all(|&x| x == 0.0));
    assert!(Tensor::<f64>::ones(Shape::Vector(3)).unwrap().iter().all(|&x| x == 1.0));
    assert_eq!(Tensor::filled(2, 5.0f32).unwrap().into_vec(), vec![5.0, 5.0]);
    let t = Tensor::new((2, 2), vec![1.0f32, 2.0, 3.0, 4.0]).unwrap();
    assert_eq!(t.as_slice(), &[1.0, 2.0, 3.0, 4.0]);
    let s = Tensor::new(Shape::Scalar, vec![7.0f32]).unwrap();
    assert_eq!((s.rank(), s.len()), (0, 1));
    assert_eq!(s.get(&[]), Ok(7.0));
}

#[test]
fn constructor_errors() {
    assert_eq!(Tensor::<f32>::zeros([2, 0, 3]), Err(MathError::EmptyTensor));
    assert_eq!(Tensor::<f32>::ones([0]), Err(MathError::EmptyTensor));
    assert_eq!(Tensor::<f32>::new([0], vec![]), Err(MathError::EmptyTensor));
    assert_eq!(
        Tensor::new([2, 2], vec![1.0f32; 3]),
        Err(MathError::DimensionMismatch { expected: 4, found: 3 })
    );
    assert_eq!(
        Tensor::new(Shape::Scalar, Vec::<f32>::new()),
        Err(MathError::DimensionMismatch { expected: 1, found: 0 })
    );
    assert!(matches!(
        Tensor::<f32>::zeros([usize::MAX, 2]),
        Err(MathError::InvalidShape { .. })
    ));
}

#[test]
fn metadata_and_layout() {
    let t = Tensor::<f64>::zeros(Shape::Tensor(vec![2, 8, 512, 768])).unwrap();
    assert_eq!(t.shape(), &Shape::Tensor(vec![2, 8, 512, 768]));
    assert_eq!(t.rank(), 4);
    assert_eq!(t.len(), 2 * 8 * 512 * 768);
    assert_eq!(t.dtype(), DType::F64);
    assert_eq!(t.layout().strides(), &[8 * 512 * 768, 512 * 768, 768, 1]);
    assert_eq!(t.buffer().len(), t.len());
    // Shape is stored canonically
    let m = Tensor::<f32>::zeros(Shape::Tensor(vec![2, 3])).unwrap();
    assert!(matches!(m.shape(), Shape::Matrix(2, 3)));
}

#[test]
fn get_set_row_major() {
    let data: Vec<f32> = (0..24).map(|x| x as f32).collect();
    let mut t = Tensor::new([2, 3, 4], data).unwrap();
    assert_eq!(t.get(&[0, 0, 0]), Ok(0.0));
    assert_eq!(t.get(&[0, 1, 2]), Ok(6.0));
    assert_eq!(t.get(&[1, 2, 3]), Ok(23.0));
    t.set(&[1, 0, 0], -1.0).unwrap();
    assert_eq!(t.as_slice()[12], -1.0);
}

#[test]
fn get_set_errors() {
    let mut t = Tensor::<f32>::zeros([2, 3]).unwrap();
    assert_eq!(t.get(&[0]), Err(MathError::DimensionMismatch { expected: 2, found: 1 }));
    assert_eq!(
        t.get(&[0, 3]),
        Err(MathError::OutOfBounds { index: vec![0, 3], shape: Shape::Matrix(2, 3) })
    );
    assert!(matches!(t.set(&[2, 0], 1.0), Err(MathError::OutOfBounds { .. })));
    assert!(matches!(t.set(&[0, 0, 0], 1.0), Err(MathError::DimensionMismatch { .. })));
}

#[test]
fn reshape_and_flatten() {
    let data: Vec<f32> = (0..24).map(|x| x as f32).collect();
    let t = Tensor::new([2, 3, 4], data.clone()).unwrap();
    let r = t.reshape([6, 4]).unwrap();
    assert_eq!(r.shape(), &Shape::Matrix(6, 4));
    assert_eq!(r.as_slice(), &data[..]);
    assert_eq!(r.get(&[5, 3]), Ok(23.0));
    let f = t.flatten();
    assert_eq!(f.shape(), &Shape::Vector(24));
    assert_eq!(f.rank(), 1);

    assert_eq!(
        t.reshape([5, 5]),
        Err(MathError::ShapeMismatch {
            expected: Shape::Tensor(vec![2, 3, 4]),
            found: Shape::Matrix(5, 5)
        })
    );
    assert_eq!(t.reshape([24, 0]), Err(MathError::EmptyTensor));
}

#[test]
fn conversions() {
    let s: Tensor<f32> = Scalar::new(3.0).into();
    assert_eq!(s.shape(), &Shape::Scalar);
    assert_eq!(Scalar::try_from(s).unwrap().value(), 3.0);

    let v: Tensor<f32> = Vector::new(vec![1.0, 2.0]).unwrap().into();
    assert_eq!(v.shape(), &Shape::Vector(2));
    assert_eq!(Vector::try_from(v).unwrap().as_slice(), &[1.0, 2.0]);

    let m: Tensor<f32> = Matrix::new(1, 2, vec![1.0, 2.0]).unwrap().into();
    assert_eq!(m.shape(), &Shape::Matrix(1, 2));
    let back = Matrix::try_from(m.clone()).unwrap();
    assert_eq!((back.rows(), back.cols()), (1, 2));

    let wrong = |expected, found| MathError::DimensionMismatch { expected, found };
    assert_eq!(Scalar::try_from(m.clone()), Err(wrong(0, 2)));
    assert_eq!(Vector::try_from(m), Err(wrong(1, 2)));
    let t3 = Tensor::<f32>::zeros([1, 1, 1]).unwrap();
    assert_eq!(Matrix::try_from(t3), Err(wrong(2, 3)));
}

#[test]
fn display() {
    let t = Tensor::new([2], vec![1.0f32, 2.0]).unwrap();
    assert_eq!(t.to_string(), "Tensor<f32>[2] [1, 2]");
    let big = Tensor::<f64>::zeros([2, 5]).unwrap();
    assert_eq!(big.to_string(), "Tensor<f64>[2, 5] [0, 0, 0, 0, 0, 0, 0, 0, … +2 more]");
}
