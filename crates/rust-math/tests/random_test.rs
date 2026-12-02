use rust_math::random::{kaiming_std, xavier_bound};
use rust_math::{MathError, Matrix, Rng, Shape, Tensor, Vector};

fn mean_std(xs: &[f64]) -> (f64, f64) {
    let n = xs.len() as f64;
    let mean = xs.iter().sum::<f64>() / n;
    let var = xs.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / n;
    (mean, var.sqrt())
}

#[test]
fn stream_is_pinned() {
    // Cross-checked against an independent xoshiro256** + SplitMix64 implementation.
    // Changing these numbers changes every seeded experiment: treat as a breaking change.
    let mut r = Rng::new(42);
    let got: Vec<u64> = (0..4).map(|_| r.next_u64()).collect();
    assert_eq!(got, [1546998764402558742, 6990951692964543102, 12544586762248559009, 17057574109182124193]);
    assert_eq!(Rng::new(0).next_u64(), 11091344671253066420);
    assert_eq!(Rng::default().next_u64(), Rng::new(42).next_u64());
}

#[test]
fn same_seed_same_stream_and_clone_forks() {
    let mut a = Rng::new(7);
    let mut b = a.clone();
    assert_eq!(a.normal(0.0f64, 1.0), b.normal(0.0f64, 1.0));
    assert_eq!(a.next_u64(), b.next_u64());
    assert_ne!(Rng::new(7).next_u64(), Rng::new(8).next_u64());
}

#[test]
fn next_f64_unit_interval() {
    let mut r = Rng::new(1);
    let xs: Vec<f64> = (0..100_000).map(|_| r.next_f64()).collect();
    assert!(xs.iter().all(|x| (0.0..1.0).contains(x)));
    assert!((mean_std(&xs).0 - 0.5).abs() < 0.01);
}

#[test]
fn uniform_samples() {
    let mut r = Rng::new(2);
    let xs: Vec<f64> = (0..100_000).map(|_| r.uniform(-3.0f32, 5.0).unwrap() as f64).collect();
    assert!(xs.iter().all(|&x| (-3.0..5.0).contains(&x)));
    let (mean, std) = mean_std(&xs);
    assert!((mean - 1.0).abs() < 0.05, "mean {mean}");
    assert!((std - 8.0 / 12f64.sqrt()).abs() < 0.05, "std {std}");
    assert_eq!(r.uniform(2.0f64, 2.0), Ok(2.0));
}

#[test]
fn uniform_f32_never_returns_high() {
    // A tiny interval where rounding to f32 often lands on `high`.
    let mut r = Rng::new(3);
    let (low, high) = (1.0f32, 1.0f32 + f32::EPSILON);
    for _ in 0..10_000 {
        assert_eq!(r.uniform(low, high), Ok(low));
    }
}

#[test]
fn uniform_errors() {
    let mut r = Rng::new(0);
    for (lo, hi) in [(1.0f32, 0.0), (f32::NAN, 1.0), (0.0, f32::INFINITY)] {
        assert!(matches!(r.uniform(lo, hi), Err(MathError::InvalidArgument { .. })), "[{lo}, {hi})");
    }
}

#[test]
fn normal_samples() {
    let mut r = Rng::new(4);
    let xs: Vec<f64> = (0..200_000).map(|_| r.normal(2.0f64, 3.0).unwrap()).collect();
    let (mean, std) = mean_std(&xs);
    assert!((mean - 2.0).abs() < 0.05, "mean {mean}");
    assert!((std - 3.0).abs() < 0.05, "std {std}");
    assert_eq!(r.normal(1.5f32, 0.0), Ok(1.5));
}

#[test]
fn normal_errors() {
    let mut r = Rng::new(0);
    for (m, s) in [(0.0f64, -1.0), (f64::NAN, 1.0), (0.0, f64::INFINITY)] {
        assert!(matches!(r.normal(m, s), Err(MathError::InvalidArgument { .. })), "N({m}, {s})");
    }
}

#[test]
fn gen_range_and_shuffle() {
    let mut r = Rng::new(5);
    let mut counts = [0usize; 5];
    for _ in 0..50_000 {
        counts[r.gen_range(5).unwrap()] += 1;
    }
    assert!(counts.iter().all(|&c| (9_000..11_000).contains(&c)), "{counts:?}");
    assert_eq!(r.gen_range(1), Ok(0));
    assert!(matches!(r.gen_range(0), Err(MathError::InvalidArgument { .. })));

    let mut v: Vec<u32> = (0..100).collect();
    r.shuffle(&mut v);
    assert_ne!(v, (0..100).collect::<Vec<_>>());
    v.sort_unstable();
    assert_eq!(v, (0..100).collect::<Vec<_>>());
    r.shuffle::<u8>(&mut []);
    r.shuffle(&mut [1]);
}

#[test]
fn init_formulas() {
    assert_eq!(xavier_bound::<f64>(3, 3), Ok(1.0));
    assert_eq!(kaiming_std::<f64>(8), Ok(0.5));
    assert!(matches!(xavier_bound::<f32>(0, 0), Err(MathError::InvalidArgument { .. })));
    assert!(matches!(kaiming_std::<f32>(0), Err(MathError::InvalidArgument { .. })));
}

#[test]
fn container_constructors() {
    let mut rng = Rng::new(6);
    let v = Vector::rand_uniform(1000, 0.0f32, 1.0, &mut rng).unwrap();
    assert!(v.iter().all(|x| (0.0..1.0).contains(x)));
    let n = Vector::randn(10_000, 0.0f64, 1.0, &mut rng).unwrap();
    assert!(n.mean().abs() < 0.05 && (n.variance().sqrt() - 1.0).abs() < 0.05);

    let m = Matrix::rand_uniform(10, 20, -1.0f32, 1.0, &mut rng).unwrap();
    assert_eq!(m.shape(), Shape::Matrix(10, 20));
    let g = Matrix::randn(100, 100, 5.0f64, 0.1, &mut rng).unwrap();
    assert!((g.mean() - 5.0).abs() < 0.01);

    let t = Tensor::rand_uniform([2, 3, 4], 0.0f32, 1.0, &mut rng).unwrap();
    assert_eq!(t.len(), 24);
    let tn = Tensor::randn([64, 64], 0.0f32, 2.0, &mut rng).unwrap();
    assert!((tn.variance().sqrt() - 2.0).abs() < 0.1);
}

#[test]
fn weight_initialisers() {
    let mut rng = Rng::new(7);
    let x = Matrix::<f32>::xavier_uniform(128, 64, &mut rng).unwrap();
    let b = xavier_bound::<f32>(128, 64).unwrap();
    assert!(x.max() < b && x.min() >= -b);
    assert!((x.variance() - b * b / 3.0).abs() < 0.01 * b * b);

    let k = Matrix::<f64>::kaiming_normal(256, 128, &mut rng).unwrap();
    assert!(k.mean().abs() < 0.005);
    assert!((k.variance().sqrt() - kaiming_std::<f64>(256).unwrap()).abs() < 0.005);

    let tx = Tensor::<f32>::xavier_uniform([4, 8, 8], 8, 8, &mut rng).unwrap();
    assert!(tx.max() < xavier_bound::<f32>(8, 8).unwrap());
    let tk = Tensor::<f64>::kaiming_normal([128, 128], 128, &mut rng).unwrap();
    assert!((tk.variance().sqrt() - kaiming_std::<f64>(128).unwrap()).abs() < 0.01);
}

#[test]
fn constructor_errors() {
    let mut rng = Rng::new(8);
    assert_eq!(Vector::rand_uniform(0, 0.0f32, 1.0, &mut rng), Err(MathError::EmptyTensor));
    assert_eq!(Vector::randn(0, 0.0f32, 1.0, &mut rng), Err(MathError::EmptyTensor));
    assert!(matches!(Vector::rand_uniform(3, 1.0f32, 0.0, &mut rng), Err(MathError::InvalidArgument { .. })));
    assert!(matches!(Vector::randn(3, 0.0f32, -1.0, &mut rng), Err(MathError::InvalidArgument { .. })));
    assert_eq!(Matrix::rand_uniform(0, 1, 0.0f32, 1.0, &mut rng), Err(MathError::EmptyTensor));
    assert_eq!(Matrix::randn(1, 0, 0.0f32, 1.0, &mut rng), Err(MathError::EmptyTensor));
    assert!(matches!(Matrix::randn(1, 1, 0.0f32, -1.0, &mut rng), Err(MathError::InvalidArgument { .. })));
    assert!(matches!(Matrix::rand_uniform(1, 1, 1.0f32, 0.0, &mut rng), Err(MathError::InvalidArgument { .. })));
    assert_eq!(Matrix::<f32>::xavier_uniform(0, 3, &mut rng), Err(MathError::EmptyTensor));
    assert_eq!(Matrix::<f32>::kaiming_normal(3, 0, &mut rng), Err(MathError::EmptyTensor));
    assert_eq!(Tensor::rand_uniform([2, 0], 0.0f32, 1.0, &mut rng), Err(MathError::EmptyTensor));
    assert_eq!(Tensor::randn([0], 0.0f32, 1.0, &mut rng), Err(MathError::EmptyTensor));
    assert!(matches!(Tensor::randn([1], 0.0f32, -1.0, &mut rng), Err(MathError::InvalidArgument { .. })));
    assert!(matches!(Tensor::rand_uniform([1], 1.0f32, 0.0, &mut rng), Err(MathError::InvalidArgument { .. })));
    assert!(matches!(Tensor::<f32>::xavier_uniform([2], 0, 0, &mut rng), Err(MathError::InvalidArgument { .. })));
    assert!(matches!(Tensor::<f32>::kaiming_normal([2], 0, &mut rng), Err(MathError::InvalidArgument { .. })));
}

#[test]
fn seeded_init_is_reproducible() {
    let a = Matrix::<f32>::xavier_uniform(16, 16, &mut Rng::new(99)).unwrap();
    let b = Matrix::<f32>::xavier_uniform(16, 16, &mut Rng::new(99)).unwrap();
    assert_eq!(a, b);
}

#[test]
fn state_roundtrip_continues_the_stream() {
    use rust_math::RngState;
    let mut a = Rng::new(7);
    let _ = a.normal(0.0f64, 1.0).unwrap(); // leaves a spare sample pending
    assert!(a.state().spare_normal.is_some());
    let mut b = Rng::from_state(a.state()).unwrap();
    for _ in 0..3 {
        assert_eq!(a.normal(0.0f64, 1.0), b.normal(0.0f64, 1.0));
        assert_eq!(a.next_u64(), b.next_u64());
    }
    for bad in [
        RngState { words: [0; 4], spare_normal: None },
        RngState { words: [1; 4], spare_normal: Some(f64::NAN) },
    ] {
        assert!(matches!(Rng::from_state(bad), Err(MathError::InvalidArgument { .. })));
    }
}
