use rust_grad::nn::{causal_mask, functional, Activation, Dropout, Embedding, LayerNorm, Linear, Module, RmsNorm, Rope};
use rust_grad::{gradcheck, Var};
use rust_math::{MathError, Rng, Shape, Tensor};

fn randn(shape: &[usize], seed: u64) -> Tensor<f64> {
    Tensor::randn(shape, 0.0, 1.0, &mut Rng::new(seed)).unwrap()
}

#[test]
fn linear_layer() -> Result<(), MathError> {
    let mut rng = Rng::new(1);
    let layer = Linear::<f64>::new(4, 3, true, &mut rng)?;
    assert_eq!(layer.weight().shape(), Shape::Matrix(4, 3));
    assert_eq!(layer.bias().unwrap().shape(), Shape::Vector(3));
    assert_eq!(layer.num_parameters(), 4 * 3 + 3);
    assert_eq!(layer.parameters().len(), 2);
    let x = Var::constant(randn(&[2, 5, 4], 2)); // batch of sequences
    let y = layer.forward(&x)?;
    assert_eq!(y.shape(), Shape::Tensor(vec![2, 5, 3]));
    let manual = x.value().matmul(&layer.weight().value())?;
    assert_eq!(*y.value(), manual, "bias starts at zero");

    let no_bias = Linear::<f64>::new(4, 3, false, &mut rng)?;
    assert!(no_bias.bias().is_none());
    assert_eq!(no_bias.parameters().len(), 1);
    assert!(no_bias.forward(&x).is_ok());
    assert_eq!(Linear::<f64>::new(0, 3, true, &mut rng).unwrap_err(), MathError::EmptyTensor);
    Ok(())
}

#[test]
fn linear_and_layer_norm_gradients() {
    let err = gradcheck(
        |v| functional::linear(&v[0], &v[1], Some(&v[2])),
        &[randn(&[2, 3, 4], 3), randn(&[4, 2], 4), randn(&[2], 5)],
        1e-6,
    )
    .unwrap();
    assert!(err < 1e-6, "{err}");
    let err = gradcheck(
        |v| functional::layer_norm(&v[0], &v[1], &v[2], 1e-5)?.mul(&v[3]),
        &[randn(&[3, 5], 6), randn(&[5], 7), randn(&[5], 8), randn(&[3, 5], 9)],
        1e-6,
    )
    .unwrap();
    assert!(err < 1e-5, "{err}");
}

#[test]
fn layer_norm_normalises_rows() -> Result<(), MathError> {
    let ln = LayerNorm::<f64>::new(6)?;
    assert_eq!(ln.num_parameters(), 12);
    assert_eq!(ln.gamma().value().as_slice(), &[1.0; 6]);
    assert_eq!(ln.beta().value().as_slice(), &[0.0; 6]);
    // scaled and shifted so the input is far from already-normalised
    let x = Var::constant(randn(&[2, 4, 6], 10).scale(5.0).map(|v| v + 3.0));
    let y = ln.forward(&x)?;
    let v = y.value();
    let means = v.mean_axis(2, false)?;
    let vars = v.variance_axis(2, false)?;
    assert!(means.iter().all(|m| m.abs() < 1e-12));
    assert!(vars.iter().all(|s| (s - 1.0).abs() < 1e-4));
    drop(v);
    assert_eq!(
        ln.forward(&Var::constant(randn(&[2, 5], 11))).unwrap_err(),
        MathError::DimensionMismatch { expected: 6, found: 5 }
    );
    assert_eq!(
        ln.forward(&Var::constant(Tensor::new(Shape::Scalar, vec![1.0]).unwrap())).unwrap_err(),
        MathError::DimensionMismatch { expected: 6, found: 0 }
    );
    let scalar = Var::param(Tensor::new(Shape::Scalar, vec![1.0f64])?);
    assert_eq!(
        functional::layer_norm(&scalar, &scalar, &scalar, 1e-5).unwrap_err(),
        MathError::DimensionMismatch { expected: 1, found: 0 }
    );
    assert_eq!(LayerNorm::<f32>::new(0).unwrap_err(), MathError::EmptyTensor);
    Ok(())
}

#[test]
fn embedding_lookup() -> Result<(), MathError> {
    let mut rng = Rng::new(12);
    let emb = Embedding::<f64>::new(10, 4, &mut rng)?;
    assert_eq!(emb.num_parameters(), 40);
    let w = emb.weight().value().clone();
    assert!(w.variance().sqrt() < 0.05, "small GPT-2 style init");
    let out = emb.forward(&[3, 7, 3])?;
    assert_eq!(out.shape(), Shape::Matrix(3, 4));
    assert_eq!(&out.value().as_slice()[..4], &w.as_slice()[12..16]);
    out.sum()?.backward()?;
    let g = emb.weight().grad().unwrap();
    assert_eq!(&g.as_slice()[12..16], &[2.0; 4]); // id 3 used twice
    assert_eq!(&g.as_slice()[0..4], &[0.0; 4]);
    emb.zero_grad();
    assert!(emb.weight().grad().is_none());
    assert!(matches!(emb.forward(&[10]), Err(MathError::OutOfBounds { .. })));
    Ok(())
}

#[test]
fn dropout_layer() -> Result<(), MathError> {
    let d = Dropout::<f64>::new(0.25, 7)?;
    assert!(d.is_training());
    assert!(d.parameters().is_empty());
    let x = Var::param(Tensor::ones([100_000])?);
    let y = d.forward(&x)?;
    let v = y.value();
    let dropped = v.iter().filter(|&&e| e == 0.0).count() as f64 / 100_000.0;
    assert!((dropped - 0.25).abs() < 0.01, "dropped fraction {dropped}");
    assert!(v.iter().all(|&e| e == 0.0 || (e - 1.0 / 0.75).abs() < 1e-12));
    assert!((v.mean() - 1.0).abs() < 0.01, "expectation preserved");
    drop(v);
    // gradient flows only through kept elements, scaled the same way
    y.sum()?.backward()?;
    assert_eq!(x.grad().unwrap(), *y.value());

    d.set_training(false);
    let e = d.forward(&x)?;
    assert_eq!(*e.value(), *x.value());

    // same seed → same mask
    let a = Dropout::<f64>::new(0.5, 3)?.forward(&x)?.value().clone();
    let b = Dropout::<f64>::new(0.5, 3)?.forward(&x)?.value().clone();
    assert_eq!(a, b);
    // p = 0 is the identity
    assert_eq!(*Dropout::<f64>::new(0.0, 0)?.forward(&x)?.value(), *x.value());
    Ok(())
}

#[test]
fn dropout_rejects_bad_probability() {
    for p in [-0.1, 1.0, f64::NAN] {
        assert!(matches!(Dropout::<f64>::new(p, 0), Err(MathError::InvalidArgument { .. })), "p = {p}");
        let x = Var::param(Tensor::ones([2]).unwrap());
        assert!(matches!(functional::dropout(&x, p, &mut Rng::new(0)), Err(MathError::InvalidArgument { .. })));
    }
}

#[test]
fn activations() -> Result<(), MathError> {
    let x = Var::param(Tensor::new([3], vec![-1.0f64, 0.5, 2.0])?);
    assert_eq!(*Activation::Relu.apply(&x).value(), *x.relu().value());
    assert_eq!(*Activation::Gelu.apply(&x).value(), *x.gelu().value());
    assert_eq!(*Activation::Tanh.apply(&x).value(), *x.tanh().value());
    assert_eq!(*Activation::Silu.apply(&x).value(), *x.silu().value());
    assert_eq!(*Activation::Identity.apply(&x).value(), *x.value());
    Ok(())
}

#[test]
fn causal_mask_shape() {
    assert_eq!(causal_mask::<f32>(1).unwrap().as_slice(), &[0.0]);
    assert_eq!(causal_mask::<f32>(0).unwrap_err(), MathError::EmptyTensor);
}

#[test]
fn rms_norm_layer() -> Result<(), MathError> {
    let norm = RmsNorm::<f64>::new(4)?;
    assert_eq!(norm.weight().shape(), Shape::Vector(4));
    assert_eq!(norm.eps(), 1e-5);
    assert_eq!(norm.parameters().len(), 1);
    let x = Var::constant(randn(&[2, 3, 4], 31).scale(3.0));
    let y = norm.forward(&x)?;
    // unit weight: every row has mean square ≈ 1
    for row in y.value().as_slice().chunks_exact(4) {
        let ms = row.iter().map(|v| v * v).sum::<f64>() / 4.0;
        assert!((ms - 1.0).abs() < 1e-4, "{ms}");
    }
    assert_eq!(
        norm.forward(&Var::constant(randn(&[2, 5], 32))).unwrap_err(),
        MathError::DimensionMismatch { expected: 4, found: 5 }
    );
    assert_eq!(RmsNorm::<f32>::new(0).unwrap_err(), MathError::EmptyTensor);
    Ok(())
}

#[test]
fn rope_layer() -> Result<(), MathError> {
    let rope = Rope::<f64>::new(4, 3, 10_000.0)?;
    assert_eq!((rope.head_dim(), rope.max_positions()), (4, 3));
    assert_eq!(*rope.cos().shape(), Shape::Matrix(3, 2));
    // position 0 is the identity
    assert_eq!(rope.cos().as_slice()[..2], [1.0, 1.0]);
    assert_eq!(rope.sin().as_slice()[..2], [0.0, 0.0]);
    // positions 1 and 2 (offset 1); reference values from Python's math module
    let x = Var::constant(Tensor::new([2, 4], (1..=8).map(f64::from).collect())?);
    let y = rope.forward(&x, 1)?;
    let want = [
        -1.9841106485555495, 1.959900667496664, 2.4623779024123156, 4.019799668334994,
        -8.445816170515483, 5.838810706452802, 1.633459278298412, 8.11839205349262,
    ];
    for (a, b) in y.value().iter().zip(want) {
        assert!((a - b).abs() < 1e-14, "{a} vs {b}");
    }
    // a rotation keeps the norm of every pair (elements i and i + 2)
    let x = Var::constant(randn(&[2, 3, 3, 4], 33));
    let z = rope.forward(&x, 0)?;
    assert_eq!(z.shape(), Shape::Tensor(vec![2, 3, 3, 4]));
    for (a, b) in x.value().as_slice().chunks_exact(4).zip(z.value().as_slice().chunks_exact(4)) {
        for i in 0..2 {
            assert!((a[i].hypot(a[i + 2]) - b[i].hypot(b[i + 2])).abs() < 1e-12);
        }
    }
    let x = Var::constant(Tensor::new([2, 4], (1..=8).map(f64::from).collect())?);
    // errors
    assert!(matches!(rope.forward(&x, 2), Err(MathError::OutOfBounds { .. })));
    let wide = Var::constant(randn(&[2, 6], 34));
    assert_eq!(rope.forward(&wide, 0).unwrap_err(), MathError::DimensionMismatch { expected: 4, found: 6 });
    let flat = Var::constant(randn(&[4], 35));
    assert_eq!(rope.forward(&flat, 0).unwrap_err(), MathError::DimensionMismatch { expected: 2, found: 1 });
    for (hd, theta) in [(0, 1e4), (3, 1e4), (4, 1.0), (4, f64::NAN), (4, f64::INFINITY)] {
        assert!(matches!(Rope::<f64>::new(hd, 3, theta), Err(MathError::InvalidArgument { .. })), "{hd} {theta}");
    }
    assert_eq!(Rope::<f64>::new(4, 0, 1e4).unwrap_err(), MathError::EmptyTensor);
    Ok(())
}
