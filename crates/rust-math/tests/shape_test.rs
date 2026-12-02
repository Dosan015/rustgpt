use std::collections::HashSet;

use rust_math::{MathError, Shape};

#[test]
fn rank_and_elements() {
    let cases = [
        (Shape::Scalar, 0, 1),
        (Shape::Vector(768), 1, 768),
        (Shape::Matrix(512, 768), 2, 512 * 768),
        (Shape::Tensor(vec![2, 8, 512, 768]), 4, 2 * 8 * 512 * 768),
    ];
    for (shape, rank, n) in cases {
        assert_eq!(shape.rank(), rank, "{shape}");
        assert_eq!(shape.num_elements(), n, "{shape}");
    }
}

#[test]
fn predicates() {
    assert!(Shape::Scalar.is_scalar() && !Shape::Scalar.is_vector());
    assert!(Shape::Vector(3).is_vector() && !Shape::Vector(3).is_matrix());
    assert!(Shape::Matrix(2, 3).is_matrix() && !Shape::Matrix(2, 3).is_scalar());
    // Predicates look at rank, not the variant
    assert!(Shape::Tensor(vec![3]).is_vector());
    assert!(Shape::Tensor(vec![]).is_scalar());
    assert!(!Shape::Tensor(vec![1, 2, 3]).is_matrix());
}

#[test]
fn dims_and_dim() {
    assert_eq!(Shape::Scalar.dims(), Vec::<usize>::new());
    assert_eq!(Shape::Vector(4).dims(), vec![4]);
    assert_eq!(Shape::Matrix(2, 3).dims(), vec![2, 3]);
    assert_eq!(Shape::Tensor(vec![1, 2, 3]).dims(), vec![1, 2, 3]);
    assert_eq!(Shape::Matrix(2, 3).dim(1), Ok(3));
    assert_eq!(
        Shape::Matrix(2, 3).dim(2),
        Err(MathError::OutOfBounds { index: vec![2], shape: Shape::Matrix(2, 3) })
    );
}

#[test]
fn equality_is_structural() {
    assert_eq!(Shape::Tensor(vec![]), Shape::Scalar);
    assert_eq!(Shape::Tensor(vec![5]), Shape::Vector(5));
    assert_eq!(Shape::Tensor(vec![2, 3]), Shape::Matrix(2, 3));
    assert_ne!(Shape::Matrix(2, 3), Shape::Matrix(3, 2));
    let set: HashSet<Shape> = [Shape::Matrix(2, 3), Shape::Tensor(vec![2, 3])].into_iter().collect();
    assert_eq!(set.len(), 1);
}

#[test]
fn canonical_and_conversions() {
    assert!(matches!(Shape::Tensor(vec![]).canonical(), Shape::Scalar));
    assert!(matches!(Shape::Tensor(vec![4]).canonical(), Shape::Vector(4)));
    assert!(matches!(Shape::Tensor(vec![2, 3]).canonical(), Shape::Matrix(2, 3)));
    assert!(matches!(Shape::Tensor(vec![1, 2, 3]).canonical(), Shape::Tensor(_)));
    assert!(matches!(Shape::from(7), Shape::Vector(7)));
    assert!(matches!(Shape::from((2, 3)), Shape::Matrix(2, 3)));
    assert!(matches!(Shape::from([2, 3]), Shape::Matrix(2, 3)));
    assert!(matches!(Shape::from(vec![2, 3, 4]), Shape::Tensor(_)));
    assert!(matches!(Shape::from(&[][..]), Shape::Scalar));
}

#[test]
fn new_and_validate() {
    assert_eq!(Shape::new(&[2, 3]), Ok(Shape::Matrix(2, 3)));
    assert_eq!(Shape::new(&[]), Ok(Shape::Scalar));
    assert_eq!(Shape::new(&[2, 0]), Err(MathError::EmptyTensor));
    assert_eq!(Shape::Vector(0).validate(), Err(MathError::EmptyTensor));
    assert!(Shape::Scalar.validate().is_ok());
    match Shape::new(&[usize::MAX, 2]) {
        Err(MathError::InvalidShape { reason }) => assert!(reason.contains("overflows")),
        other => panic!("expected InvalidShape, got {other:?}"),
    }
}

#[test]
fn display() {
    assert_eq!(Shape::Scalar.to_string(), "[]");
    assert_eq!(Shape::Tensor(vec![2, 8, 512, 768]).to_string(), "[2, 8, 512, 768]");
}
