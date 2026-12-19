use rust_math::{blas, MathError, Matrix, Rng};

#[test]
fn gemm_acc_matches_matrix_matmul_and_accumulates() {
    let mut rng = Rng::new(3);
    let a = Matrix::<f32>::randn(5, 40, 0.0, 1.0, &mut rng).unwrap();
    let b = Matrix::<f32>::randn(40, 33, 0.0, 1.0, &mut rng).unwrap();
    let mut out = vec![0.0f32; 5 * 33];
    blas::gemm_acc(a.as_slice(), b.as_slice(), &mut out, 5, 40, 33).unwrap();
    assert_eq!(out, a.matmul(&b).unwrap().into_vec());
    // `out +=`: a second call doubles exactly representable results
    let ones = vec![1.0f64; 6];
    let mut acc = vec![10.0f64; 4];
    blas::gemm_acc(&ones, &ones, &mut acc, 2, 3, 2).unwrap();
    assert_eq!(acc, [13.0; 4]);
    // one-row product (vector · matrix)
    let x = vec![1.0f32, 2.0];
    let w = vec![1.0f32, 0.0, 0.0, 1.0];
    let mut y = vec![0.0f32; 2];
    blas::gemm_acc(&x, &w, &mut y, 1, 2, 2).unwrap();
    assert_eq!(y, [1.0, 2.0]);
}

#[test]
fn gemm_acc_checks_lengths() {
    let mut out = vec![0.0f32; 4];
    let err = |e: usize, f: usize| Err(MathError::DimensionMismatch { expected: e, found: f });
    assert_eq!(blas::gemm_acc(&[0.0; 3], &[0.0; 4], &mut out, 2, 2, 2), err(4, 3));
    assert_eq!(blas::gemm_acc(&[0.0; 4], &[0.0; 5], &mut out, 2, 2, 2), err(4, 5));
    assert_eq!(blas::gemm_acc(&[0.0; 4], &[0.0; 4], &mut out[..3], 2, 2, 2), err(4, 3));
}

#[test]
fn row_product_accumulates_and_checks_lengths() {
    // out += x · W, with W = [[1, 2, 3], [4, 5, 6]]
    let mut y = vec![10.0f32, 20.0, 30.0];
    blas::row_product(&[1.0, 2.0], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &mut y, 2, 3).unwrap();
    assert_eq!(y, [19.0, 32.0, 45.0]);
    // empty dimensions leave `out` unchanged
    let mut z = vec![1.0f64; 2];
    blas::row_product(&[], &[], &mut z, 0, 2).unwrap();
    assert_eq!(z, [1.0; 2]);
    blas::row_product(&[1.0, 2.0], &[], &mut [], 2, 0).unwrap();
    let err = |e: usize, f: usize| Err(MathError::DimensionMismatch { expected: e, found: f });
    let mut out = vec![0.0f32; 3];
    assert_eq!(blas::row_product(&[0.0; 3], &[0.0; 6], &mut out, 2, 3), err(2, 3));
    assert_eq!(blas::row_product(&[0.0; 2], &[0.0; 5], &mut out, 2, 3), err(6, 5));
    assert_eq!(blas::row_product(&[0.0; 2], &[0.0; 6], &mut out[..2], 2, 3), err(3, 2));
}

#[test]
fn row_product_bf16_widens_and_checks_lengths() {
    use rust_math::bf16::from_f32_slice;
    let w = from_f32_slice(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    let mut y = vec![10.0f32, 20.0, 30.0];
    blas::row_product_bf16(&[1.0, 2.0], &w, &mut y, 2, 3).unwrap();
    assert_eq!(y, [19.0, 32.0, 45.0]);
    let mut z = vec![1.0f64; 2];
    blas::row_product_bf16(&[], &[], &mut z, 0, 2).unwrap();
    assert_eq!(z, [1.0; 2]);
    let err = |e: usize, f: usize| Err(MathError::DimensionMismatch { expected: e, found: f });
    let mut out = vec![0.0f32; 3];
    assert_eq!(blas::row_product_bf16(&[0.0; 3], &w, &mut out, 2, 3), err(2, 3));
    assert_eq!(blas::row_product_bf16(&[0.0; 2], &w[..5], &mut out, 2, 3), err(6, 5));
    assert_eq!(blas::row_product_bf16(&[0.0; 2], &w, &mut out[..2], 2, 3), err(3, 2));
}
