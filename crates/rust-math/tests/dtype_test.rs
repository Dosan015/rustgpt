use rust_math::{DType, Numeric};

#[test]
fn sizes_and_names() {
    let expected = [
        (DType::F32, 4, "f32"),
        (DType::F64, 8, "f64"),
        (DType::I32, 4, "i32"),
        (DType::I64, 8, "i64"),
        (DType::U8, 1, "u8"),
        (DType::Bool, 1, "bool"),
    ];
    assert_eq!(DType::ALL.len(), expected.len());
    for (dtype, size, name) in expected {
        assert_eq!(dtype.size_in_bytes(), size);
        assert_eq!(dtype.name(), name);
        assert_eq!(dtype.to_string(), name);
    }
}

#[test]
fn categories() {
    for d in DType::ALL {
        let float = matches!(d, DType::F32 | DType::F64);
        let int = matches!(d, DType::I32 | DType::I64 | DType::U8);
        assert_eq!(d.is_float(), float, "{d}");
        assert_eq!(d.is_integer(), int, "{d}");
        assert_eq!(d.is_signed(), !matches!(d, DType::U8 | DType::Bool), "{d}");
    }
}

#[test]
fn numeric_impls() {
    assert_eq!(<f32 as Numeric>::DTYPE, DType::F32);
    assert_eq!(<f64 as Numeric>::DTYPE, DType::F64);
    assert_eq!(f32::ZERO + f32::ONE, 1.0);
    assert_eq!(f64::ZERO + f64::ONE, 1.0);
    assert_eq!(DType::F32.size_in_bytes(), std::mem::size_of::<f32>());
    assert_eq!(DType::F64.size_in_bytes(), std::mem::size_of::<f64>());
}
