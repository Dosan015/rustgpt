use rust_math::parallel::{num_threads, set_num_threads, DEFAULT_THREADS};
use rust_math::{Matrix, Rng, Tensor};

/// The thread setting is process-wide and tests run concurrently: serialise them.
static SETTING: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn lock() -> std::sync::MutexGuard<'static, ()> {
    SETTING.lock().unwrap_or_else(|e| e.into_inner())
}

/// Runs `f` with 1 thread and with `n` threads and checks bitwise equality.
fn same_for_threads<R: PartialEq + std::fmt::Debug>(n: usize, f: impl Fn() -> R) {
    set_num_threads(1);
    let serial = f();
    set_num_threads(n);
    let parallel = f();
    set_num_threads(DEFAULT_THREADS);
    assert_eq!(serial, parallel);
}

#[test]
fn thread_count_setting() {
    let _guard = lock();
    use rust_math::parallel::{effective_threads, threading_helps};
    assert_eq!(DEFAULT_THREADS, 2);
    set_num_threads(3);
    assert_eq!((num_threads(), effective_threads()), (3, 3), "explicit setting is honoured");
    set_num_threads(1);
    assert_eq!(effective_threads(), 1);
    set_num_threads(0);
    assert!(num_threads() >= 1);
    // automatic mode follows the one-off measurement
    let auto = effective_threads();
    assert_eq!(auto == 1, !threading_helps() || num_threads() == 1, "auto = {auto}");
    set_num_threads(DEFAULT_THREADS);
}

#[test]
fn matrix_matmul_is_bit_identical() {
    let _guard = lock();
    let mut rng = Rng::new(1);
    // large enough to be split by rows; odd sizes leave a ragged last chunk
    let a = Matrix::<f32>::randn(97, 131, 0.0, 1.0, &mut rng).unwrap();
    let b = Matrix::<f32>::randn(131, 83, 0.0, 1.0, &mut rng).unwrap();
    for threads in [2, 3, 7, 200] {
        same_for_threads(threads, || a.matmul(&b).unwrap());
    }
}

#[test]
fn batched_matmul_is_bit_identical() {
    let _guard = lock();
    let mut rng = Rng::new(2);
    // many blocks (split by block) …
    let q = Tensor::<f64>::randn([2, 8, 64, 16], 0.0, 1.0, &mut rng).unwrap();
    let k = Tensor::<f64>::randn([2, 8, 16, 64], 0.0, 1.0, &mut rng).unwrap();
    for threads in [2, 5, 16, 64] {
        same_for_threads(threads, || q.matmul(&k).unwrap());
    }
    // … few large blocks with a broadcast weight (split by rows)
    let x = Tensor::<f32>::randn([2, 128, 96], 0.0, 1.0, &mut rng).unwrap();
    let w = Tensor::<f32>::randn([96, 80], 0.0, 1.0, &mut rng).unwrap();
    for threads in [3, 4] {
        same_for_threads(threads, || x.matmul(&w).unwrap());
        // transposed operands take the packing path, also when split across threads
        same_for_threads(threads, || x.matmul_nt(&w.transpose(0, 1).unwrap()).unwrap());
        same_for_threads(threads, || x.matmul_tn(&x).unwrap());
    }
}

#[test]
fn weight_gradients_are_bit_identical() {
    let _guard = lock();
    let mut rng = Rng::new(3);
    // Xᵀ·dY with few output rows and many columns: bands are limited to a minimum height
    // (fewer bands than 8 per thread), with ragged last bands (130, 70) and m < 64 (50).
    for (m, k, n) in [(130, 300, 200), (70, 256, 96), (50, 200, 120), (256, 128, 260)] {
        let x = Tensor::<f32>::randn([k, m], 0.0, 1.0, &mut rng).unwrap();
        let dy = Tensor::<f32>::randn([k, n], 0.0, 1.0, &mut rng).unwrap();
        for threads in [2, 3, 4, 9] {
            same_for_threads(threads, || x.matmul_tn(&dy).unwrap());
        }
    }
}

#[test]
fn small_products_stay_correct() {
    let _guard = lock();
    // below the parallel threshold, and a single-row case
    set_num_threads(8);
    let a = Matrix::<f32>::ones(1, 3).unwrap();
    let b = Matrix::<f32>::ones(3, 2).unwrap();
    assert_eq!(a.matmul(&b).unwrap().as_slice(), &[3.0, 3.0]);
    let big_row = Matrix::<f32>::ones(1, 1024).unwrap().matmul(&Matrix::ones(1024, 256).unwrap()).unwrap();
    assert!(big_row.iter().all(|&v| v == 1024.0));
    set_num_threads(DEFAULT_THREADS);
}

#[test]
fn many_dispatches_match_serial() {
    let _guard = lock();
    let mut rng = Rng::new(3);
    // 64·64·64 multiply-adds: just above the parallel threshold, so the pool's
    // hand-over (not the arithmetic) dominates and races would show up
    let a = Matrix::<f32>::randn(64, 64, 0.0, 1.0, &mut rng).unwrap();
    let b = Matrix::<f32>::randn(64, 64, 0.0, 1.0, &mut rng).unwrap();
    set_num_threads(1);
    let serial = a.matmul(&b).unwrap();
    set_num_threads(4);
    for _ in 0..2000 {
        assert_eq!(a.matmul(&b).unwrap(), serial);
    }
    set_num_threads(DEFAULT_THREADS);
}

#[test]
fn workers_resume_after_sleeping() {
    let _guard = lock();
    let mut rng = Rng::new(4);
    let a = Matrix::<f32>::randn(96, 80, 0.0, 1.0, &mut rng).unwrap();
    let b = Matrix::<f32>::randn(80, 72, 0.0, 1.0, &mut rng).unwrap();
    set_num_threads(1);
    let serial = a.matmul(&b).unwrap();
    set_num_threads(3);
    for _ in 0..3 {
        assert_eq!(a.matmul(&b).unwrap(), serial);
        // idle for longer than the workers spin, so they go to sleep
        std::thread::sleep(std::time::Duration::from_millis(40));
    }
    assert_eq!(a.matmul(&b).unwrap(), serial);
    set_num_threads(DEFAULT_THREADS);
}

#[test]
fn concurrent_callers_get_correct_results() {
    let _guard = lock();
    let mut rng = Rng::new(5);
    let inputs: Vec<_> = (0..4)
        .map(|_| {
            let a = Tensor::<f32>::randn([2, 64, 48], 0.0, 1.0, &mut rng).unwrap();
            let b = Tensor::<f32>::randn([48, 56], 0.0, 1.0, &mut rng).unwrap();
            (a, b)
        })
        .collect();
    set_num_threads(1);
    let serial: Vec<_> = inputs.iter().map(|(a, b)| a.matmul(b).unwrap()).collect();
    // several threads share the pool: one at a time runs on it, the others alone
    set_num_threads(4);
    std::thread::scope(|s| {
        for ((a, b), expected) in inputs.iter().zip(&serial) {
            s.spawn(move || {
                for _ in 0..100 {
                    assert_eq!(&a.matmul(b).unwrap(), expected);
                }
            });
        }
    });
    set_num_threads(DEFAULT_THREADS);
}

#[test]
fn for_each_chunk_is_independent_of_threads() {
    use rust_math::parallel::for_each_chunk;
    let _guard = lock();
    let fill = |threads: usize, len: usize, chunk: usize| {
        set_num_threads(threads);
        let mut v = vec![0u64; len];
        for_each_chunk(&mut v, chunk, |i, c| {
            for (j, x) in c.iter_mut().enumerate() {
                *x = (i * chunk.max(1) + j) as u64 * 7 + i as u64;
            }
        });
        v
    };
    for (len, chunk) in [(0, 4), (1, 4), (10, 3), (1000, 7), (64, 64), (65, 64), (5, 0)] {
        let serial = fill(1, len, chunk);
        for threads in [2, 3, 4, 9] {
            assert_eq!(fill(threads, len, chunk), serial, "len {len}, chunk {chunk}, threads {threads}");
        }
    }
    set_num_threads(DEFAULT_THREADS);
}

#[test]
fn for_each_chunk_propagates_panics() {
    use rust_math::parallel::for_each_chunk;
    let _guard = lock();
    set_num_threads(4);
    let result = std::panic::catch_unwind(|| {
        let mut v = vec![0u8; 100];
        for_each_chunk(&mut v, 1, |i, _| assert!(i != 57, "chunk 57 fails"));
    });
    assert!(result.is_err());
    // the pool still works afterwards
    let mut v = vec![0u8; 100];
    for_each_chunk(&mut v, 10, |i, c| c.fill(i as u8));
    assert_eq!(v[99], 9);
    set_num_threads(DEFAULT_THREADS);
}

/// One-row products are split into column blocks; ragged widths, small and large ones, and
/// the `Matrix` path (a 1-row `matmul`) must all keep the bits of the serial `gemm_acc`.
#[test]
fn row_products_are_bit_identical() {
    let _guard = lock();
    let mut rng = Rng::new(21);
    // (k, n): below and above the split threshold, n % 16 ≠ 0, n smaller than two blocks
    for (k, n) in [(3, 17), (256, 31), (256, 256), (128, 4096 + 5), (300, 1000), (1, 40_000), (513, 777)] {
        let a = Matrix::<f32>::randn(1, k, 0.0, 1.0, &mut rng).unwrap();
        let b = Matrix::<f32>::randn(k, n, 0.0, 1.0, &mut rng).unwrap();
        let init = Matrix::<f32>::randn(1, n, 0.0, 1.0, &mut rng).unwrap();
        let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        set_num_threads(1);
        let mut want = init.as_slice().to_vec();
        rust_math::blas::gemm_acc(a.as_slice(), b.as_slice(), &mut want, 1, k, n).unwrap();
        let matmul = bits(a.matmul(&b).unwrap().as_slice());
        for threads in [1, 2, 3, 4, 7] {
            set_num_threads(threads);
            let mut got = init.as_slice().to_vec();
            rust_math::blas::row_product(a.as_slice(), b.as_slice(), &mut got, k, n).unwrap();
            assert_eq!(bits(&got), bits(&want), "{k}×{n}, {threads} threads");
            assert_eq!(bits(a.matmul(&b).unwrap().as_slice()), matmul, "matmul {k}×{n}, {threads} threads");
        }
    }
    // f64 runs the portable kernel in every block
    let a: Vec<f64> = (0..200).map(|i| (i as f64 * 0.37).sin()).collect();
    let b: Vec<f64> = (0..200 * 3001).map(|i| (i as f64 * 0.11).cos()).collect();
    same_for_threads(4, || {
        let mut out = vec![0.5f64; 3001];
        rust_math::blas::row_product(&a, &b, &mut out, 200, 3001).unwrap();
        out.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
    });
    set_num_threads(DEFAULT_THREADS);
}

/// A `bf16` matrix gives the bits of the `f32` product on its widened values, for any thread
/// count, ragged widths and depths that cross the widened tiles (128 rows, 64 columns).
#[test]
fn bf16_row_products_equal_f32_on_widened_weights() {
    let _guard = lock();
    let mut rng = Rng::new(22);
    for (k, n) in [(1, 1), (3, 17), (129, 65), (256, 4096 + 5), (300, 1000), (513, 64), (2, 40_000)] {
        let a = Matrix::<f32>::randn(1, k, 0.0, 1.0, &mut rng).unwrap();
        let w = Matrix::<f32>::randn(k, n, 0.0, 1.0, &mut rng).unwrap();
        let bits16 = rust_math::bf16::from_f32_slice(w.as_slice());
        let widened: Vec<f32> = bits16.iter().map(|&b| rust_math::bf16::to_f32(b)).collect();
        let init = Matrix::<f32>::randn(1, n, 0.0, 1.0, &mut rng).unwrap();
        let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        set_num_threads(1);
        let mut want = init.as_slice().to_vec();
        rust_math::blas::row_product(a.as_slice(), &widened, &mut want, k, n).unwrap();
        for threads in [1, 2, 4, 7] {
            set_num_threads(threads);
            let mut got = init.as_slice().to_vec();
            rust_math::blas::row_product_bf16(a.as_slice(), &bits16, &mut got, k, n).unwrap();
            assert_eq!(bits(&got), bits(&want), "{k}×{n}, {threads} threads");
        }
        // f64 activations: the portable kernel on the same (exact) weights
        let a64: Vec<f64> = a.as_slice().iter().map(|&x| f64::from(x)).collect();
        let w64: Vec<f64> = widened.iter().map(|&x| f64::from(x)).collect();
        let mut want64 = vec![0.25f64; n];
        rust_math::blas::row_product(&a64, &w64, &mut want64, k, n).unwrap();
        let mut got64 = vec![0.25f64; n];
        rust_math::blas::row_product_bf16(&a64, &bits16, &mut got64, k, n).unwrap();
        assert_eq!(got64, want64, "f64 {k}×{n}");
    }
    set_num_threads(DEFAULT_THREADS);
}
