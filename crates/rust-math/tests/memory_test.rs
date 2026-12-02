use rust_math::{Buffer, Layout, MathError, Shape};

#[test]
fn buffer_basics() {
    let mut b: Buffer<f32> = Buffer::new();
    assert!(b.is_empty());
    assert_eq!(b.len(), 0);
    assert_eq!(b, Buffer::default());
    b.push(1.0);
    b.push(2.0);
    assert_eq!(b.len(), 2);
    assert!(!b.is_empty());
    assert!(b.capacity() >= 2);
    assert_eq!(b.as_slice(), &[1.0, 2.0]);
    b.as_mut_slice()[0] = 10.0;
    *b.get_mut(1).unwrap() = 20.0;
    assert_eq!(b.get(0), Ok(&10.0));
    assert_eq!(b.iter().copied().collect::<Vec<_>>(), vec![10.0, 20.0]);
    assert_eq!(b.into_vec(), vec![10.0, 20.0]);
}

#[test]
fn buffer_constructors() {
    let b: Buffer<u8> = Buffer::with_capacity(16);
    assert!(b.capacity() >= 16 && b.is_empty());
    assert_eq!(Buffer::filled(3, 1.5f64).as_slice(), &[1.5; 3]);
    assert_eq!(Buffer::from(vec![1, 2]), Buffer::from_vec(vec![1, 2]));
}

#[test]
fn buffer_out_of_bounds() {
    let mut b = Buffer::from_vec(vec![1.0f32]);
    let err = MathError::OutOfBounds { index: vec![1], shape: Shape::Vector(1) };
    assert_eq!(b.get(1), Err(err.clone()));
    assert_eq!(b.get_mut(1).map(|x| *x), Err(err));
}

#[test]
fn row_major_strides() {
    let l = Layout::row_major(&Shape::Tensor(vec![2, 3, 4]));
    assert_eq!(l.dims(), &[2, 3, 4]);
    assert_eq!(l.strides(), &[12, 4, 1]);
    assert_eq!(l.num_elements(), 24);
    assert_eq!(l.shape(), &Shape::Tensor(vec![2, 3, 4]));
    assert_eq!(Layout::row_major(&Shape::Vector(5)).strides(), &[1]);
    assert_eq!(Layout::row_major(&Shape::Scalar).strides(), &[] as &[usize]);
    // canonicalised
    assert!(matches!(Layout::row_major(&Shape::Tensor(vec![2, 2])).shape(), Shape::Matrix(2, 2)));
}

#[test]
fn offsets() {
    // 1 2 3
    // 4 5 6  -> [1, 2, 3, 4, 5, 6]
    let l = Layout::row_major(&Shape::Matrix(2, 3));
    assert_eq!(l.offset(&[0, 0]), Ok(0));
    assert_eq!(l.offset(&[0, 2]), Ok(2));
    assert_eq!(l.offset(&[1, 0]), Ok(3));
    assert_eq!(l.offset(&[1, 2]), Ok(5));
    assert_eq!(Layout::row_major(&Shape::Scalar).offset(&[]), Ok(0));
    assert_eq!(l.offset(&[1]), Err(MathError::DimensionMismatch { expected: 2, found: 1 }));
    assert_eq!(
        l.offset(&[2, 0]),
        Err(MathError::OutOfBounds { index: vec![2, 0], shape: Shape::Matrix(2, 3) })
    );
}
