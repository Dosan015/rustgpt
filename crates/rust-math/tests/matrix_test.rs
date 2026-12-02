use rust_math::{DType, MathError, Matrix, Shape};

fn sample() -> Matrix<f32> {
    Matrix::from_rows(&[vec![1.0, 2.0, 3.0], vec![4.0, 5.0, 6.0]]).unwrap()
}

#[test]
fn constructors() {
    assert_eq!(Matrix::<f32>::zeros(2, 2).unwrap().as_slice(), &[0.0; 4]);
    assert_eq!(Matrix::<f64>::ones(1, 3).unwrap().as_slice(), &[1.0; 3]);
    assert_eq!(Matrix::filled(2, 1, 9.0f32).unwrap().into_vec(), vec![9.0, 9.0]);
    let m = Matrix::new(2, 2, vec![1.0f32, 2.0, 3.0, 4.0]).unwrap();
    assert_eq!(m, Matrix::from_rows(&[vec![1.0, 2.0], vec![3.0, 4.0]]).unwrap());
}

#[test]
fn row_major_storage() {
    assert_eq!(sample().as_slice(), &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
}

#[test]
fn constructor_errors() {
    assert_eq!(Matrix::<f32>::zeros(0, 3), Err(MathError::EmptyTensor));
    assert_eq!(Matrix::<f32>::ones(3, 0), Err(MathError::EmptyTensor));
    assert_eq!(Matrix::<f32>::new(0, 0, vec![]), Err(MathError::EmptyTensor));
    assert_eq!(
        Matrix::new(2, 2, vec![1.0f32]),
        Err(MathError::DimensionMismatch { expected: 4, found: 1 })
    );
    assert_eq!(Matrix::<f32>::from_rows(&[]), Err(MathError::EmptyTensor));
    assert_eq!(Matrix::<f32>::from_rows(&[vec![]]), Err(MathError::EmptyTensor));
    assert!(matches!(
        Matrix::from_rows(&[vec![1.0f32, 2.0], vec![3.0]]),
        Err(MathError::InvalidShape { reason }) if reason == "row 1 has length 1, expected 2"
    ));
}

#[test]
fn metadata() {
    let m = sample();
    assert_eq!((m.rows(), m.cols(), m.len()), (2, 3, 6));
    assert_eq!(m.shape(), Shape::Matrix(2, 3));
    assert_eq!(m.dtype(), DType::F32);
    assert_eq!(m.buffer().len(), 6);
}

#[test]
fn get_set() {
    let mut m = sample();
    assert_eq!(m.get(1, 2), Ok(6.0));
    m.set(1, 2, 60.0).unwrap();
    assert_eq!(m.get(1, 2), Ok(60.0));
    let oob = |r, c| MathError::OutOfBounds { index: vec![r, c], shape: Shape::Matrix(2, 3) };
    assert_eq!(m.get(2, 0), Err(oob(2, 0)));
    assert_eq!(m.get(0, 3), Err(oob(0, 3)));
    assert_eq!(m.set(5, 5, 0.0), Err(oob(5, 5)));
}

#[test]
fn rows_and_columns() {
    let m = sample();
    assert_eq!(m.row(0), Ok(&[1.0, 2.0, 3.0][..]));
    assert_eq!(m.row(1), Ok(&[4.0, 5.0, 6.0][..]));
    assert!(matches!(m.row(2), Err(MathError::OutOfBounds { .. })));
    assert_eq!(m.column(1).unwrap().as_slice(), &[2.0, 5.0]);
    assert_eq!(m.column(2).unwrap().as_slice(), &[3.0, 6.0]);
    assert!(matches!(m.column(3), Err(MathError::OutOfBounds { .. })));
}

#[test]
fn display() {
    assert_eq!(sample().to_string(), "[\n  1, 2, 3\n  4, 5, 6\n]");
}
