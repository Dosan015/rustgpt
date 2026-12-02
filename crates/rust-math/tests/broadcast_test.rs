use rust_math::{broadcast_shapes, MathError, Shape};

fn bs(a: &[usize], b: &[usize]) -> Result<Vec<usize>, MathError> {
    broadcast_shapes(&Shape::from(a), &Shape::from(b)).map(|s| s.dims())
}

#[test]
fn compatible_shapes() {
    assert_eq!(bs(&[2, 3], &[2, 3]), Ok(vec![2, 3]));
    assert_eq!(bs(&[2, 3], &[3]), Ok(vec![2, 3]));
    assert_eq!(bs(&[3], &[2, 3]), Ok(vec![2, 3]));
    assert_eq!(bs(&[2, 1], &[1, 3]), Ok(vec![2, 3]));
    assert_eq!(bs(&[4, 1, 3], &[2, 1]), Ok(vec![4, 2, 3]));
    assert_eq!(bs(&[], &[2, 2]), Ok(vec![2, 2]));
    assert_eq!(bs(&[512, 768], &[768]), Ok(vec![512, 768]));
}

#[test]
fn result_is_canonical() {
    let s = broadcast_shapes(&Shape::Tensor(vec![2, 1]), &Shape::Vector(3)).unwrap();
    assert!(matches!(s, Shape::Matrix(2, 3)));
}

#[test]
fn incompatible_shapes() {
    assert_eq!(
        bs(&[2, 3], &[2]),
        Err(MathError::ShapeMismatch { expected: Shape::Matrix(2, 3), found: Shape::Vector(2) })
    );
    assert!(bs(&[3, 2], &[2, 2]).is_err());
}

#[test]
fn every_inner_stride_combination() -> Result<(), MathError> {
    use rust_math::Tensor;
    let full = Tensor::new([2, 3], vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0])?;
    let row = Tensor::new([1, 3], vec![10.0f32, 20.0, 30.0])?; // last-axis stride 1
    let col = Tensor::new([2, 1], vec![100.0f32, 200.0])?; // last-axis stride 0
    // (1, 1): both contiguous along the last axis, broadcast on the first
    assert_eq!(full.add(&row)?.as_slice(), &[11.0, 22.0, 33.0, 14.0, 25.0, 36.0]);
    // (1, 0)
    assert_eq!(full.add(&col)?.as_slice(), &[101.0, 102.0, 103.0, 204.0, 205.0, 206.0]);
    // (0, 1)
    assert_eq!(col.sub(&full)?.as_slice(), &[99.0, 98.0, 97.0, 196.0, 195.0, 194.0]);
    // (0, 0): both constant along the last axis
    let c1 = Tensor::new([2, 1, 1], vec![1.0f32, 2.0])?;
    let c2 = Tensor::new([3, 1], vec![10.0f32, 20.0, 30.0])?;
    let r = c1.mul(&c2)?;
    assert_eq!(r.shape(), &Shape::Tensor(vec![2, 3, 1]));
    assert_eq!(r.as_slice(), &[10.0, 20.0, 30.0, 20.0, 40.0, 60.0]);
    let wide = Tensor::new([2, 1], vec![1.0f32, 2.0])?.broadcast_to([2, 4])?;
    assert_eq!(wide.as_slice(), &[1.0, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 2.0]);
    Ok(())
}
