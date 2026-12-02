use rust_math::parallel::{set_num_threads, DEFAULT_THREADS};
use rust_math::{simd, Matrix, Rng, Tensor};

/// `simd::set_enabled` is process-wide and tests run concurrently: serialise them.
static SETTING: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn lock() -> std::sync::MutexGuard<'static, ()> {
    SETTING.lock().unwrap_or_else(|e| e.into_inner())
}

fn with_simd<R>(on: bool, f: impl FnOnce() -> R) -> R {
    simd::set_enabled(on);
    let r = f();
    simd::set_enabled(true);
    r
}

#[test]
fn backend_and_switch() {
    let _g = lock();
    let backend = simd::backend();
    assert!(["neon", "avx2", "portable"].contains(&backend));
    #[cfg(target_arch = "x86_64")]
    {
        let detected = std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma");
        assert_eq!(backend, if detected { "avx2" } else { "portable" });
    }
    simd::set_enabled(false);
    assert!(!simd::enabled());
    simd::set_enabled(true);
    assert_eq!(simd::enabled(), backend != "portable");
}

#[test]
fn simd_agrees_with_portable() {
    let _g = lock();
    let mut rng = Rng::new(5);
    let a = Matrix::<f32>::randn(70, 300, 0.0, 1.0, &mut rng).unwrap();
    let b = Matrix::<f32>::randn(300, 45, 0.0, 1.0, &mut rng).unwrap();
    let fast = with_simd(true, || a.matmul(&b).unwrap());
    let slow = with_simd(false, || a.matmul(&b).unwrap());
    for (x, y) in fast.iter().zip(slow.iter()) {
        assert!((x - y).abs() < 1e-4 * y.abs().max(1.0), "{x} vs {y}");
    }
    // transposed variants and batched tensors
    let q = Tensor::<f32>::randn([2, 3, 40, 24], 0.0, 1.0, &mut rng).unwrap();
    let k = Tensor::<f32>::randn([2, 3, 40, 24], 0.0, 1.0, &mut rng).unwrap();
    let on = with_simd(true, || (q.matmul_nt(&k).unwrap(), q.matmul_tn(&k).unwrap()));
    let off = with_simd(false, || (q.matmul_nt(&k).unwrap(), q.matmul_tn(&k).unwrap()));
    for (x, y) in on.0.iter().chain(on.1.iter()).zip(off.0.iter().chain(off.1.iter())) {
        assert!((x - y).abs() < 1e-4 * y.abs().max(1.0));
    }
}

#[test]
fn f64_is_unaffected() {
    let _g = lock();
    let mut rng = Rng::new(6);
    let a = Matrix::<f64>::randn(33, 40, 0.0, 1.0, &mut rng).unwrap();
    let b = Matrix::<f64>::randn(40, 50, 0.0, 1.0, &mut rng).unwrap();
    assert_eq!(with_simd(true, || a.matmul(&b).unwrap()), with_simd(false, || a.matmul(&b).unwrap()));
}

#[test]
fn simd_results_do_not_depend_on_thread_count() {
    let _g = lock();
    let mut rng = Rng::new(7);
    // 97 rows: bands must stay aligned to the 4-row tiles or rows would switch between
    // the FMA tile and the non-FMA edge path
    let a = Matrix::<f32>::randn(97, 131, 0.0, 1.0, &mut rng).unwrap();
    let b = Matrix::<f32>::randn(131, 83, 0.0, 1.0, &mut rng).unwrap();
    set_num_threads(1);
    let serial = a.matmul(&b).unwrap();
    let ta = Tensor::<f32>::randn([3, 50, 97], 0.0, 1.0, &mut rng).unwrap();
    let tg = Tensor::<f32>::randn([3, 50, 83], 0.0, 1.0, &mut rng).unwrap();
    let serial_tn = ta.matmul_tn_sum(&tg).unwrap();
    for threads in [2, 3, 5, 7] {
        set_num_threads(threads);
        assert_eq!(a.matmul(&b).unwrap(), serial, "threads = {threads}");
        assert_eq!(ta.matmul_tn_sum(&tg).unwrap(), serial_tn, "threads = {threads}");
    }
    set_num_threads(DEFAULT_THREADS);
}

#[test]
fn small_integer_products_are_exact() {
    let _g = lock();
    // exact in both kernels: no rounding happens at all
    let a = Matrix::<f32>::from_fn_ints(8, 20);
    let b = Matrix::<f32>::from_fn_ints(20, 32);
    assert_eq!(with_simd(true, || a.matmul(&b).unwrap()), with_simd(false, || a.matmul(&b).unwrap()));
}

trait FromFnInts {
    fn from_fn_ints(r: usize, c: usize) -> Self;
}

impl FromFnInts for Matrix<f32> {
    fn from_fn_ints(r: usize, c: usize) -> Self {
        Matrix::new(r, c, (0..r * c).map(|i| (i % 7) as f32 - 3.0).collect()).unwrap()
    }
}

/// A transposed `B` with one stored column (`k = 1`, an outer product) has row stride 1;
/// the SIMD tiles used to reject it. Covers the one-row, tile and packed paths.
#[test]
fn outer_products_through_matmul_nt() {
    let _g = lock();
    for m in [1, 3, 4, 7, 8, 9] {
        let a = Tensor::<f32>::new([m, 1], (0..m).map(|i| i as f32 + 1.0).collect()).unwrap();
        for n in [15, 16, 33] {
            let b = Tensor::<f32>::new([n, 1], (0..n).map(|j| j as f32 - 2.0).collect()).unwrap();
            for on in [true, false] {
                let got = with_simd(on, || a.matmul_nt(&b).unwrap());
                let want: Vec<f32> = (0..m * n).map(|e| ((e / n) as f32 + 1.0) * ((e % n) as f32 - 2.0)).collect();
                assert_eq!(got.as_slice(), want, "{m}×1×{n}, simd = {on}");
            }
        }
    }
}
