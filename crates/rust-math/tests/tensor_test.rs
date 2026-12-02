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

fn arange(shape: &[usize]) -> Tensor<f32> {
    let n = shape.iter().product::<usize>();
    Tensor::new(shape, (0..n).map(|x| x as f32).collect()).unwrap()
}

#[test]
fn elementwise_broadcasting() -> Result<(), MathError> {
    let x = arange(&[2, 3]);
    let b = Tensor::new([3], vec![10.0, 20.0, 30.0])?;
    assert_eq!((&x + &b)?.as_slice(), &[10.0, 21.0, 32.0, 13.0, 24.0, 35.0]);
    assert_eq!((&x + &b)?.shape(), &Shape::Matrix(2, 3));
    assert_eq!((&x - &x)?, Tensor::zeros([2, 3])?);
    let two: Tensor<f32> = Scalar::new(2.0).into();
    assert_eq!((&x * &two)?, x.scale(2.0));
    assert_eq!((&b / &Tensor::new([1], vec![10.0])?)?.as_slice(), &[1.0, 2.0, 3.0]);
    assert_eq!(x.add(&b)?, b.add(&x)?);
    assert_eq!(x.sub(&x)?.mul(&x)?.div(&b)?, Tensor::zeros([2, 3])?);
    assert_eq!(-&b, b.map(|v| -v));

    // rank grows: [4,1,3] ∘ [2,1] → [4,2,3]
    let p = Tensor::<f32>::ones([4, 1, 3])?;
    let q = Tensor::<f32>::ones([2, 1])?;
    assert_eq!(p.add(&q)?.shape(), &Shape::Tensor(vec![4, 2, 3]));
    Ok(())
}

#[test]
fn elementwise_mismatch() {
    assert_eq!(
        arange(&[2, 3]).add(&arange(&[2])),
        Err(MathError::ShapeMismatch { expected: Shape::Matrix(2, 3), found: Shape::Vector(2) })
    );
}

#[test]
fn broadcast_to() -> Result<(), MathError> {
    let b = Tensor::new([3], vec![1.0f32, 2.0, 3.0])?;
    let e = b.broadcast_to([2, 3])?;
    assert_eq!(e.as_slice(), &[1.0, 2.0, 3.0, 1.0, 2.0, 3.0]);
    let col = Tensor::new([2, 1], vec![1.0f32, 2.0])?;
    assert_eq!(col.broadcast_to([2, 2])?.as_slice(), &[1.0, 1.0, 2.0, 2.0]);
    assert_eq!(b.broadcast_to([3])?, b);
    // incompatible, or target smaller than source
    let err = |to: Shape| MathError::ShapeMismatch { expected: to, found: Shape::Vector(3) };
    assert_eq!(b.broadcast_to([2, 4]), Err(err(Shape::Matrix(2, 4))));
    assert_eq!(b.broadcast_to([1]), Err(err(Shape::Vector(1))));
    Ok(())
}

#[test]
fn permute_and_transpose() -> Result<(), MathError> {
    let x = arange(&[2, 3]);
    let xt = x.transpose(0, 1)?;
    assert_eq!(xt.as_slice(), &[0.0, 3.0, 1.0, 4.0, 2.0, 5.0]);
    assert_eq!(Matrix::try_from(xt)?, Matrix::try_from(x.clone())?.transpose());

    let y = arange(&[2, 3, 4]);
    let p = y.permute(&[2, 0, 1])?;
    assert_eq!(p.shape(), &Shape::Tensor(vec![4, 2, 3]));
    for i in 0..2 {
        for j in 0..3 {
            for k in 0..4 {
                assert_eq!(p.get(&[k, i, j])?, y.get(&[i, j, k])?);
            }
        }
    }
    assert_eq!(y.permute(&[0, 1, 2])?, y);
    assert_eq!(y.transpose(1, 1)?, y);
    Ok(())
}

#[test]
fn permute_errors() {
    let y = arange(&[2, 3, 4]);
    assert_eq!(y.permute(&[0, 1]), Err(MathError::DimensionMismatch { expected: 3, found: 2 }));
    assert!(matches!(y.permute(&[0, 0, 1]), Err(MathError::InvalidShape { .. })));
    assert!(matches!(y.permute(&[0, 1, 3]), Err(MathError::InvalidShape { .. })));
    assert_eq!(
        y.transpose(0, 3),
        Err(MathError::OutOfBounds { index: vec![3], shape: Shape::Tensor(vec![2, 3, 4]) })
    );
}

#[test]
fn matmul_2d_matches_matrix() -> Result<(), MathError> {
    let a = arange(&[3, 4]);
    let b = arange(&[4, 2]);
    let expected = Matrix::try_from(a.clone())?.matmul(&Matrix::try_from(b.clone())?)?;
    assert_eq!(Matrix::try_from(a.matmul(&b)?)?, expected);
    Ok(())
}

#[test]
fn matmul_batched_attention_shape() -> Result<(), MathError> {
    // (B=2, H=3, T=4, D=5) · (B, H, D, T) → (B, H, T, T)
    let q = arange(&[2, 3, 4, 5]).scale(0.01);
    let k = arange(&[2, 3, 4, 5]).scale(0.02);
    let scores = q.matmul(&k.transpose(2, 3)?)?;
    assert_eq!(scores.shape(), &Shape::Tensor(vec![2, 3, 4, 4]));
    // every (b, h) block equals the plain 2-D product
    for b in 0..2 {
        for h in 0..3 {
            let block = |t: &Tensor<f32>| -> Matrix<f32> {
                let s = (b * 3 + h) * 20;
                Matrix::new(4, 5, t.as_slice()[s..s + 20].to_vec()).unwrap()
            };
            let expected = block(&q).matmul(&block(&k).transpose())?;
            let s = (b * 3 + h) * 16;
            assert_eq!(&scores.as_slice()[s..s + 16], expected.as_slice());
        }
    }
    Ok(())
}

#[test]
fn matmul_broadcasts_shared_weight() -> Result<(), MathError> {
    // (B=2, T=3, D=4) · (D=4, E=2) → (2, 3, 2)
    let x = arange(&[2, 3, 4]);
    let w = arange(&[4, 2]);
    let y = x.matmul(&w)?;
    assert_eq!(y.shape(), &Shape::Tensor(vec![2, 3, 2]));
    let x1 = Matrix::new(3, 4, x.as_slice()[12..].to_vec())?;
    let expected = x1.matmul(&Matrix::try_from(w.clone())?)?;
    assert_eq!(&y.as_slice()[6..], expected.as_slice());
    // and the other way round: (4, 2)·… with batch on the right
    let z = Tensor::<f32>::ones([3, 2])?.matmul(&Tensor::ones([5, 2, 4])?)?;
    assert_eq!(z.shape(), &Shape::Tensor(vec![5, 3, 4]));
    assert!(z.iter().all(|&v| v == 2.0));
    Ok(())
}

#[test]
fn matmul_errors() {
    let v = Tensor::<f32>::ones([3]).unwrap();
    let m = Tensor::<f32>::ones([3, 2]).unwrap();
    assert_eq!(v.matmul(&m), Err(MathError::DimensionMismatch { expected: 2, found: 1 }));
    assert_eq!(m.matmul(&v), Err(MathError::DimensionMismatch { expected: 2, found: 1 }));
    assert_eq!(m.matmul(&m), Err(MathError::DimensionMismatch { expected: 2, found: 3 }));
    let a = Tensor::<f32>::ones([2, 2, 2]).unwrap();
    let b = Tensor::<f32>::ones([3, 2, 2]).unwrap();
    assert_eq!(
        a.matmul(&b),
        Err(MathError::ShapeMismatch { expected: Shape::Vector(2), found: Shape::Vector(3) })
    );
}

#[test]
fn transposed_matmuls_equal_explicit_transposes() -> Result<(), MathError> {
    let mut rng = rust_math::Rng::new(9);
    let mut randn = |s: &[usize]| Tensor::<f32>::randn(s, 0.0, 1.0, &mut rng).unwrap();
    // attention scores Q·Kᵀ: (B, H, T, d) · (B, H, T, d)ᵀ
    let (q, k) = (randn(&[2, 3, 20, 8]), randn(&[2, 3, 20, 8]));
    assert_eq!(q.matmul_nt(&k)?, q.matmul(&k.transpose(2, 3)?)?);
    // weight gradient Xᵀ·G with a batch to broadcast: (B, T, D)ᵀ · (B, T, E)
    let (x, g) = (randn(&[2, 37, 19]), randn(&[2, 37, 33]));
    assert_eq!(x.matmul_tn(&g)?, x.transpose(1, 2)?.matmul(&g)?);
    // a shared operand broadcast over the batch, both orders
    let w = randn(&[33, 19]);
    assert_eq!(g.matmul_nt(&randn(&[5, 33]))?.shape(), &Shape::Tensor(vec![2, 37, 5]));
    assert_eq!(g.matmul(&w)?, g.matmul_nt(&w.transpose(0, 1)?)?);
    let big = randn(&[300, 40]);
    assert_eq!(big.matmul_tn(&big)?, big.transpose(0, 1)?.matmul(&big)?);
    // errors
    assert_eq!(q.matmul_nt(&randn(&[2, 3, 20, 9])), Err(MathError::DimensionMismatch { expected: 8, found: 9 }));
    assert_eq!(x.matmul_tn(&randn(&[2, 36, 4])), Err(MathError::DimensionMismatch { expected: 37, found: 36 }));
    assert!(matches!(randn(&[3]).matmul_nt(&w), Err(MathError::DimensionMismatch { expected: 2, found: 1 })));
    Ok(())
}

#[test]
fn matmul_tn_sum_is_the_batch_sum_of_matmul_tn() {
    let mut rng = rust_math::Rng::new(21);
    for (k, n) in [(5, 7), (12, 40), (20, 33)] {
        let a = Tensor::<f64>::randn([2, 3, 6, k], 0.0, 1.0, &mut rng).unwrap();
        let g = Tensor::<f64>::randn([2, 3, 6, n], 0.0, 1.0, &mut rng).unwrap();
        let want = a.matmul_tn(&g).unwrap().sum_axis(0, false).unwrap().sum_axis(0, false).unwrap();
        let got = a.matmul_tn_sum(&g).unwrap();
        assert_eq!(got.shape(), want.shape());
        assert!(got.iter().zip(want.iter()).all(|(x, y)| (x - y).abs() < 1e-12));
    }
    // rank 2: exactly matmul_tn
    let a = Tensor::<f32>::randn([9, 5], 0.0, 1.0, &mut rng).unwrap();
    assert_eq!(a.matmul_tn_sum(&a).unwrap(), a.matmul_tn(&a).unwrap());

    let t = |d: &[usize]| Tensor::<f32>::zeros(d.to_vec()).unwrap();
    let dim = |e, f| Err(MathError::DimensionMismatch { expected: e, found: f });
    assert_eq!(t(&[4]).matmul_tn_sum(&t(&[4, 2])), dim(2, 1));
    assert_eq!(t(&[4, 2]).matmul_tn_sum(&t(&[4])), dim(2, 1));
    assert_eq!(t(&[4, 2]).matmul_tn_sum(&t(&[3, 2])), dim(4, 3));
    assert_eq!(
        t(&[2, 4, 2]).matmul_tn_sum(&t(&[3, 4, 2])),
        Err(MathError::ShapeMismatch { expected: Shape::Vector(2), found: Shape::Vector(3) })
    );
}

#[test]
fn shared_matrix_product_equals_one_product_per_batch() {
    let mut rng = rust_math::Rng::new(22);
    let a = Tensor::<f64>::randn([2, 3, 5, 7], 0.0, 1.0, &mut rng).unwrap();
    let b = Tensor::<f64>::randn([7, 18], 0.0, 1.0, &mut rng).unwrap();
    let per_batch = a.matmul(&b.broadcast_to([2, 3, 7, 18]).unwrap()).unwrap();
    assert_eq!(a.matmul(&b).unwrap(), per_batch); // f64: the portable kernel, exact
}
