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

fn m(rows: &[&[f32]]) -> Matrix<f32> {
    Matrix::from_rows(&rows.iter().map(|r| r.to_vec()).collect::<Vec<_>>()).unwrap()
}

#[test]
fn elementwise_and_broadcasting() -> Result<(), MathError> {
    let a = m(&[&[1.0, 2.0], &[3.0, 4.0]]);
    let bias = m(&[&[10.0, 20.0]]); // 1×2
    let per_row = m(&[&[1.0], &[2.0]]); // 2×1
    assert_eq!((&a + &bias)?, m(&[&[11.0, 22.0], &[13.0, 24.0]]));
    assert_eq!((&a - &per_row)?, m(&[&[0.0, 1.0], &[1.0, 2.0]]));
    assert_eq!((&a * &a)?, m(&[&[1.0, 4.0], &[9.0, 16.0]]));
    assert_eq!((&a / &per_row)?, m(&[&[1.0, 2.0], &[1.5, 2.0]]));
    assert_eq!(a.add(&m(&[&[1.0]]))?, m(&[&[2.0, 3.0], &[4.0, 5.0]]));
    // outer combination: (2×1) ∘ (1×2) → 2×2
    assert_eq!(per_row.mul(&bias)?, m(&[&[10.0, 20.0], &[20.0, 40.0]]));
    assert_eq!(a.sub(&a)?, Matrix::zeros(2, 2)?);
    assert_eq!(a.div(&a)?, Matrix::ones(2, 2)?);
    assert_eq!(a.scale(0.5), m(&[&[0.5, 1.0], &[1.5, 2.0]]));
    assert_eq!(-&a, a.map(|x| -x));
    Ok(())
}

#[test]
fn broadcast_mismatch() {
    assert_eq!(
        Matrix::<f32>::zeros(2, 3).unwrap().add(&Matrix::zeros(3, 2).unwrap()),
        Err(MathError::ShapeMismatch { expected: Shape::Matrix(2, 3), found: Shape::Matrix(3, 2) })
    );
}

#[test]
fn matmul() -> Result<(), MathError> {
    let a = sample(); // 2×3
    let b = m(&[&[7.0, 8.0], &[9.0, 10.0], &[11.0, 12.0]]); // 3×2
    assert_eq!(a.matmul(&b)?, m(&[&[58.0, 64.0], &[139.0, 154.0]]));
    let identity = Matrix::from_rows(&[vec![1.0, 0.0, 0.0], vec![0.0, 1.0, 0.0], vec![0.0, 0.0, 1.0]])?;
    assert_eq!(a.matmul(&identity)?, a);
    // (AB)ᵀ = BᵀAᵀ
    assert_eq!(a.matmul(&b)?.transpose(), b.transpose().matmul(&a.transpose())?);
    assert_eq!(a.matmul(&a), Err(MathError::DimensionMismatch { expected: 3, found: 2 }));
    Ok(())
}

#[test]
fn matvec() {
    let a = sample();
    let x = rust_math::Vector::new(vec![1.0, 0.0, -1.0]).unwrap();
    assert_eq!(a.matvec(&x).unwrap().as_slice(), &[-2.0, -2.0]);
    let bad = rust_math::Vector::new(vec![1.0f32; 2]).unwrap();
    assert_eq!(a.matvec(&bad), Err(MathError::DimensionMismatch { expected: 3, found: 2 }));
}

#[test]
fn transpose() {
    let t = sample().transpose();
    assert_eq!(t, m(&[&[1.0, 4.0], &[2.0, 5.0], &[3.0, 6.0]]));
    assert_eq!(t.transpose(), sample());
    assert_eq!(m(&[&[1.0, 2.0, 3.0]]).transpose(), m(&[&[1.0], &[2.0], &[3.0]]));
}

#[test]
fn transpose_across_tile_edges() {
    // sizes below, at and past whole tiles, ragged in both directions
    for (rows, cols) in [(1, 40), (15, 17), (16, 16), (37, 53), (64, 33)] {
        let data: Vec<f64> = (0..rows * cols).map(|i| i as f64).collect();
        let t = Matrix::new(rows, cols, data.clone()).unwrap().transpose();
        assert_eq!((t.rows(), t.cols()), (cols, rows));
        for r in 0..rows {
            for c in 0..cols {
                assert_eq!(t.as_slice()[c * rows + r], data[r * cols + c], "{rows}×{cols} at ({r}, {c})");
            }
        }
    }
}

#[test]
fn reshape() {
    let r = sample().reshape(3, 2).unwrap();
    assert_eq!(r, m(&[&[1.0, 2.0], &[3.0, 4.0], &[5.0, 6.0]]));
    assert_eq!(
        sample().reshape(4, 2),
        Err(MathError::ShapeMismatch { expected: Shape::Matrix(2, 3), found: Shape::Matrix(4, 2) })
    );
    assert_eq!(sample().reshape(0, 6), Err(MathError::EmptyTensor));
}

#[test]
fn transpose_larger_than_tile() {
    let (r, c) = (70, 45);
    let a = Matrix::from_rows(&(0..r).map(|i| (0..c).map(|j| (i * c + j) as f32).collect()).collect::<Vec<_>>()).unwrap();
    let t = a.transpose();
    assert_eq!((t.rows(), t.cols()), (c, r));
    for i in 0..r {
        for j in 0..c {
            assert_eq!(t.get(j, i), a.get(i, j));
        }
    }
}

#[test]
fn iter_row_major() {
    assert_eq!(sample().iter().copied().collect::<Vec<_>>(), vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
}
