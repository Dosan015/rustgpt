use std::error::Error;

use rust_math::{MathError, Shape};

#[test]
fn display_messages() {
    let cases = [
        (
            MathError::DimensionMismatch { expected: 4, found: 3 },
            "dimension mismatch: expected 4, found 3",
        ),
        (
            MathError::ShapeMismatch { expected: Shape::Matrix(2, 3), found: Shape::Vector(5) },
            "shape mismatch: expected [2, 3], found [5]",
        ),
        (
            MathError::OutOfBounds { index: vec![2, 0], shape: Shape::Matrix(2, 3) },
            "index [2, 0] is out of bounds for shape [2, 3]",
        ),
        (MathError::InvalidShape { reason: "ragged".into() }, "invalid shape: ragged"),
        (MathError::EmptyTensor, "tensor has no elements"),
        (MathError::InvalidArgument { reason: "n must be > 0".into() }, "invalid argument: n must be > 0"),
    ];
    for (err, msg) in cases {
        assert_eq!(err.to_string(), msg);
    }
}

#[test]
fn is_std_error() {
    let e: Box<dyn Error> = Box::new(MathError::EmptyTensor);
    assert!(e.source().is_none());
}

#[test]
fn question_mark_propagation() {
    fn build() -> rust_math::Result<usize> {
        let v = rust_math::Vector::<f32>::zeros(0)?;
        Ok(v.len())
    }
    assert_eq!(build(), Err(MathError::EmptyTensor));
}
