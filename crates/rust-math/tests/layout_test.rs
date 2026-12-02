use rust_math::{MathError, Shape, Tensor};

fn arange(shape: &[usize]) -> Tensor<f32> {
    let n = shape.iter().product::<usize>();
    Tensor::new(shape, (0..n).map(|x| x as f32).collect()).unwrap()
}

fn t(shape: &[usize], data: &[f32]) -> Tensor<f32> {
    Tensor::new(shape, data.to_vec()).unwrap()
}

#[test]
fn concat_axes() -> Result<(), MathError> {
    let a = t(&[2, 2], &[1.0, 2.0, 3.0, 4.0]);
    let b = t(&[2, 1], &[5.0, 6.0]);
    let c = t(&[1, 2], &[7.0, 8.0]);
    assert_eq!(Tensor::concat(&[&a, &b], 1)?, t(&[2, 3], &[1.0, 2.0, 5.0, 3.0, 4.0, 6.0]));
    assert_eq!(Tensor::concat(&[&a, &c], 0)?, t(&[3, 2], &[1.0, 2.0, 3.0, 4.0, 7.0, 8.0]));
    assert_eq!(Tensor::concat(&[&a], 0)?, a);
    // middle axis of a rank-3 tensor
    let x = arange(&[2, 1, 2]);
    let y = arange(&[2, 2, 2]).scale(10.0);
    let z = Tensor::concat(&[&x, &y], 1)?;
    assert_eq!(z.shape(), &Shape::Tensor(vec![2, 3, 2]));
    assert_eq!(z.as_slice(), &[0.0, 1.0, 0.0, 10.0, 20.0, 30.0, 2.0, 3.0, 40.0, 50.0, 60.0, 70.0]);
    Ok(())
}

#[test]
fn concat_errors() {
    let a = arange(&[2, 2]);
    assert_eq!(Tensor::<f32>::concat(&[], 0), Err(MathError::EmptyTensor));
    assert_eq!(
        Tensor::concat(&[&a, &a], 2),
        Err(MathError::OutOfBounds { index: vec![2], shape: Shape::Matrix(2, 2) })
    );
    assert_eq!(
        Tensor::concat(&[&a, &arange(&[4])], 0),
        Err(MathError::DimensionMismatch { expected: 2, found: 1 })
    );
    assert_eq!(
        Tensor::concat(&[&a, &arange(&[2, 3])], 0),
        Err(MathError::ShapeMismatch { expected: Shape::Matrix(2, 2), found: Shape::Matrix(2, 3) })
    );
}

#[test]
fn stack_new_axis() -> Result<(), MathError> {
    let a = t(&[3], &[1.0, 2.0, 3.0]);
    let b = t(&[3], &[4.0, 5.0, 6.0]);
    let s0 = Tensor::stack(&[&a, &b], 0)?;
    assert_eq!(s0, t(&[2, 3], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]));
    let s1 = Tensor::stack(&[&a, &b], 1)?;
    assert_eq!(s1, t(&[3, 2], &[1.0, 4.0, 2.0, 5.0, 3.0, 6.0]));
    assert_eq!(Tensor::stack(&[&s0, &s0, &s0], 0)?.shape(), &Shape::Tensor(vec![3, 2, 3]));
    Ok(())
}

#[test]
fn stack_errors() {
    let a = arange(&[3]);
    assert_eq!(Tensor::<f32>::stack(&[], 0), Err(MathError::EmptyTensor));
    assert_eq!(
        Tensor::stack(&[&a], 2),
        Err(MathError::OutOfBounds { index: vec![2], shape: Shape::Vector(3) })
    );
    assert_eq!(
        Tensor::stack(&[&a, &arange(&[4])], 0),
        Err(MathError::ShapeMismatch { expected: Shape::Vector(3), found: Shape::Vector(4) })
    );
}

#[test]
fn narrow_slices() -> Result<(), MathError> {
    let x = arange(&[3, 4]);
    assert_eq!(x.narrow(0, 1, 2)?, t(&[2, 4], &[4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0]));
    assert_eq!(x.narrow(1, 1, 2)?, t(&[3, 2], &[1.0, 2.0, 5.0, 6.0, 9.0, 10.0]));
    assert_eq!(x.narrow(1, 0, 4)?, x);
    let y = arange(&[2, 3, 2]);
    assert_eq!(y.narrow(1, 2, 1)?.as_slice(), &[4.0, 5.0, 10.0, 11.0]);
    Ok(())
}

#[test]
fn narrow_errors() {
    let x = arange(&[3, 4]);
    let oob = |i: Vec<usize>| Err(MathError::OutOfBounds { index: i, shape: Shape::Matrix(3, 4) });
    assert_eq!(x.narrow(2, 0, 1), oob(vec![2]));
    assert_eq!(x.narrow(1, 3, 2), oob(vec![1, 5]));
    assert_eq!(x.narrow(1, usize::MAX, 2), oob(vec![1, usize::MAX]));
    assert_eq!(x.narrow(1, 2, 0), Err(MathError::EmptyTensor));
}

#[test]
fn split_and_chunk_roundtrip() -> Result<(), MathError> {
    let x = arange(&[2, 6]);
    let parts = x.split(1, &[1, 2, 3])?;
    assert_eq!(parts.iter().map(|p| p.shape().clone()).collect::<Vec<_>>(),
        vec![Shape::Matrix(2, 1), Shape::Matrix(2, 2), Shape::Matrix(2, 3)]);
    assert_eq!(Tensor::concat(&parts.iter().collect::<Vec<_>>(), 1)?, x);

    // fused QKV projection [T, 3d] → Q, K, V
    let qkv = arange(&[4, 9]);
    let [q, k, v]: [Tensor<f32>; 3] = qkv.chunk(1, 3)?.try_into().unwrap();
    assert_eq!(q.shape(), &Shape::Matrix(4, 3));
    assert_eq!(k.get(&[0, 0])?, 3.0);
    assert_eq!(v.get(&[3, 2])?, 35.0);
    assert_eq!(Tensor::concat(&[&q, &k, &v], 1)?, qkv);
    Ok(())
}

#[test]
fn split_and_chunk_errors() {
    let x = arange(&[2, 6]);
    assert!(matches!(x.split(2, &[6]), Err(MathError::OutOfBounds { .. })));
    assert_eq!(x.split(1, &[]), Err(MathError::EmptyTensor));
    assert_eq!(x.split(1, &[6, 0]), Err(MathError::EmptyTensor));
    assert_eq!(x.split(1, &[2, 2]), Err(MathError::DimensionMismatch { expected: 6, found: 4 }));
    assert_eq!(
        x.split(1, &[usize::MAX, 2]),
        Err(MathError::DimensionMismatch { expected: 6, found: usize::MAX })
    );
    assert!(matches!(x.chunk(2, 2), Err(MathError::OutOfBounds { .. })));
    assert!(matches!(x.chunk(1, 4), Err(MathError::InvalidArgument { .. })));
    assert!(matches!(x.chunk(1, 0), Err(MathError::InvalidArgument { .. })));
}

#[test]
fn multi_head_split_and_merge() -> Result<(), MathError> {
    // [T=3, D=8] → heads [H=2, T, d=4] → back to [T, D]
    let x = arange(&[3, 8]);
    let heads = x.reshape([3, 2, 4])?.transpose(0, 1)?;
    assert_eq!(heads.shape(), &Shape::Tensor(vec![2, 3, 4]));
    let per_head = heads.chunk(0, 2)?;
    let merged = Tensor::concat(
        &per_head.iter().map(|h| h.reshape([3, 4])).collect::<Result<Vec<_>, _>>()?.iter().collect::<Vec<_>>(),
        1,
    )?;
    assert_eq!(merged, x);
    Ok(())
}
