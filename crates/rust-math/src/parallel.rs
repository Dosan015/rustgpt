//! Multi-threaded matrix multiplication (std threads only).
//!
//! Large products are split into row bands that the calling thread and a persistent
//! pool of worker threads pull from a shared queue. The workers spin while products keep
//! arriving and sleep when idle, because thread cost varies by orders of magnitude
//! between systems: under `proot` on Android spawning three scoped threads takes ≈ 5 ms
//! and waking a sleeping one ≈ 1 ms, more than most products of a small model take.
//!
//! Two threads are the default ([`DEFAULT_THREADS`]). In automatic mode the crate **measures** a real
//! serial and a real parallel multiplication once, and uses threads only if they gave a
//! clear speed-up (see [`threading_helps`]); even then only for products large enough to
//! amortise the measured dispatch cost.
//!
//! Every output element is computed by exactly one thread in the same order as the
//! single-threaded kernel, so results are **bit-identical** for any thread count.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

use crate::kernels::{gemm_acc, gemm_view, View};
use crate::numeric::Numeric;

/// `1`: single-threaded. `0`: automatic. `n > 1`: exactly `n` threads (default 2).
static NUM_THREADS: AtomicUsize = AtomicUsize::new(DEFAULT_THREADS);

/// Below this many multiply-adds threads are never considered (skips calibration).
const MIN_PARALLEL_WORK: usize = 1 << 17;

/// Use threads only if the serial estimate exceeds this many times the dispatch cost.
const OVERHEAD_FACTOR: f64 = 4.0;

/// Measured cost of handing one (empty) job to the worker pool and waiting for it, in
/// nanoseconds. The first dispatch spawns the workers and is not counted.
fn dispatch_cost_ns() -> f64 {
    static COST: OnceLock<f64> = OnceLock::new();
    *COST.get_or_init(|| {
        let helpers = num_threads().saturating_sub(1);
        pool::run(helpers, &|| {});
        (0..5)
            .map(|_| {
                let start = Instant::now();
                pool::run(helpers, &|| {});
                start.elapsed().as_nanos() as f64
            })
            .fold(f64::INFINITY, f64::min)
    })
}

/// Required speed-up of the calibration product before threads are used at all.
const MIN_SPEEDUP: f64 = 2.0;

/// Returns `true` if multi-threading measurably speeds up `matmul` on this machine.
/// Measured once per process on a small two-layer workload (best of three serial vs.
/// best of three parallel runs, requiring a 2× speed-up) and cached. The first call
/// takes 20–150 ms.
pub fn threading_helps() -> bool {
    calibration().is_some()
}

/// The single-thread multiply-adds per nanosecond of the calibration workload, if
/// [`threading_helps`]. Measured, because it differs 25× between machines (phone NEON ≈ 2–4,
/// x86 AVX2 ≈ 50): a fixed estimate would split products too small to amortise the
/// dispatch on fast cores. The small workload underestimates large products, which only
/// makes the choice more conservative.
fn calibration() -> Option<f64> {
    static CALIBRATION: OnceLock<Option<f64>> = OnceLock::new();
    *CALIBRATION.get_or_init(|| {
        let threads = num_threads();
        if threads <= 1 {
            return None;
        }
        // A small "layer stack": x·W₁ → (consume on this thread) → ·W₂ → consume.
        // Consuming each product on the calling thread matters: on big.LITTLE CPUs the
        // data produced by other cores has to migrate back, which an isolated product
        // would not show.
        let (rows, d, h) = (256, 128, 256);
        let x = vec![1.0f32; rows * d];
        let w1 = vec![0.01f32; d * h];
        let w2 = vec![0.01f32; h * d];
        let mut hidden = vec![0.0f32; rows * h];
        let mut out = vec![0.0f32; rows * d];
        let mut run = |par: bool| {
            hidden.iter_mut().for_each(|v| *v = 0.0);
            out.iter_mut().for_each(|v| *v = 0.0);
            if par {
                let ops = Operands { a: &x, b: &w1, ta: Op::N, tb: Op::N, m: rows, k: d, n: h };
                dynamic(ops, &mut hidden, &[(0, 0)], threads);
            } else {
                gemm_acc(&x, &w1, &mut hidden, rows, d, h);
            }
            hidden.iter_mut().for_each(|v| *v = v.max(0.0));
            if par {
                let ops = Operands { a: &hidden, b: &w2, ta: Op::N, tb: Op::N, m: rows, k: h, n: d };
                dynamic(ops, &mut out, &[(0, 0)], threads);
            } else {
                gemm_acc(&hidden, &w2, &mut out, rows, h, d);
            }
            std::hint::black_box(out.iter().sum::<f32>());
        };
        let mut best = |par: bool| {
            (0..3)
                .map(|_| {
                    let start = Instant::now();
                    run(par);
                    start.elapsed().as_secs_f64()
                })
                .fold(f64::INFINITY, f64::min)
        };
        let serial = best(false);
        let parallel = best(true);
        let macs = (2 * rows * d * h) as f64;
        (serial / parallel >= MIN_SPEEDUP).then(|| macs / (serial * 1e9))
    })
}

fn explicit() -> bool {
    NUM_THREADS.load(Ordering::Relaxed) != 0
}

/// The default setting: two threads. Measured on real training runs (2026-12-05/06), two
/// threads were faster than one for every model size on both machines: a 2-core x86 laptop
/// (1.1–1.4×; its 4 hyper-threads are slower) and an 8-core phone (1.1–1.6×; 4 threads
/// there: 1.6–2.7×). Products below `MIN_PARALLEL_WORK` stay single-threaded anyway.
pub const DEFAULT_THREADS: usize = 2;

/// Threads `matmul` will actually use for large products: the explicit setting, or in
/// automatic mode [`num_threads`] if [`threading_helps`] and otherwise 1.
pub fn effective_threads() -> usize {
    if explicit() || threading_helps() { num_threads() } else { 1 }
}

/// Whether `work` multiply-adds justify `threads` threads.
fn worth_parallel(work: usize, threads: usize) -> bool {
    if threads <= 1 || work < MIN_PARALLEL_WORK {
        return false;
    }
    if explicit() {
        return true;
    }
    calibration().is_some_and(|macs_per_ns| work as f64 / macs_per_ns > OVERHEAD_FACTOR * dispatch_cost_ns())
}

/// Sets the number of threads `matmul` uses. Affects the whole process.
///
/// * `1`: single-threaded; no worker threads exist at all.
/// * `0`: automatic — all available cores, if [`threading_helps`] on this machine.
/// * `n > 1`: every large product is split as for `n` threads, without calibration
///   (**default** 2, [`DEFAULT_THREADS`]).
///   At most one thread per core runs the parts (the caller and up to `cores - 1`
///   pool workers); results do not depend on `n` or on the core count.
pub fn set_num_threads(n: usize) {
    NUM_THREADS.store(n, Ordering::Relaxed);
}

/// Configured thread count: the explicit setting, or in automatic mode the number of
/// available cores.
pub fn num_threads() -> usize {
    match NUM_THREADS.load(Ordering::Relaxed) {
        // Cached: the query is a system call (and very slow under proot).
        0 => {
            static CORES: OnceLock<usize> = OnceLock::new();
            *CORES.get_or_init(|| std::thread::available_parallelism().map_or(1, |n| n.get()))
        }
        n => n,
    }
}

/// Runs `f(index, chunk)` for every `chunk_len`-element chunk of `data` (the last one may
/// be shorter; a `chunk_len` of 0 is treated as 1), on [`effective_threads`] threads: the
/// caller and the pool's workers pull chunks from a shared queue.
///
/// Every chunk is handled by exactly one call, so as long as `f` depends only on its
/// arguments the results are **identical for any thread count**. Single-threaded settings
/// run the chunks in order on the calling thread, without touching the pool.
///
/// ```
/// let mut squares = vec![0u64; 10];
/// rust_math::parallel::for_each_chunk(&mut squares, 3, |i, chunk| {
///     for (j, v) in chunk.iter_mut().enumerate() {
///         let n = (i * 3 + j) as u64;
///         *v = n * n;
///     }
/// });
/// assert_eq!(squares[9], 81);
/// ```
///
/// # Panics
/// If `f` panics (on any thread), after every chunk in progress has finished.
pub fn for_each_chunk<T: Send>(data: &mut [T], chunk_len: usize, f: impl Fn(usize, &mut [T]) + Sync) {
    let chunk_len = chunk_len.max(1);
    let chunks = data.len().div_ceil(chunk_len);
    let threads = effective_threads().min(chunks);
    if threads <= 1 {
        for (i, chunk) in data.chunks_mut(chunk_len).enumerate() {
            f(i, chunk);
        }
        return;
    }
    // Each task is taken once, by the thread that drew its index: its mutex is never
    // contended, so no futex system call (which `proot` would trap).
    let tasks: Vec<Mutex<Option<&mut [T]>>> = data.chunks_mut(chunk_len).map(|c| Mutex::new(Some(c))).collect();
    let next = AtomicUsize::new(0);
    pool::run(threads - 1, &|| {
        loop {
            let i = next.fetch_add(1, Ordering::Relaxed);
            let Some(slot) = tasks.get(i) else { break };
            let chunk = slot.lock().unwrap_or_else(|e| e.into_inner()).take();
            if let Some(chunk) = chunk {
                f(i, chunk);
            }
        }
    });
}

/// Whether an operand block is stored as is (`N`) or is to be read transposed (`T`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Op {
    /// Use the stored block.
    N,
    /// Use the transpose of the stored block.
    T,
}

/// Operand blocks of a batched product: `A` blocks are `m×k` (stored `k×m` if `ta = T`),
/// `B` blocks are `k×n` (stored `n×k` if `tb = T`).
#[derive(Debug, Clone, Copy)]
pub(crate) struct Operands<'a, T> {
    pub(crate) a: &'a [T],
    pub(crate) b: &'a [T],
    pub(crate) ta: Op,
    pub(crate) tb: Op,
    pub(crate) m: usize,
    pub(crate) k: usize,
    pub(crate) n: usize,
}

impl<'a, T: Copy> Operands<'a, T> {
    fn views(&self, (ia, ib): (usize, usize)) -> (View<'a, T>, View<'a, T>) {
        let (m, k, n) = (self.m, self.k, self.n);
        let a = match self.ta {
            Op::N => View::row_major(self.a, ia * m * k, k),
            Op::T => View::transposed(self.a, ia * m * k, m),
        };
        let b = match self.tb {
            Op::N => View::row_major(self.b, ib * k * n, n),
            Op::T => View::transposed(self.b, ib * k * n, k),
        };
        (a, b)
    }
}

/// Computes `out[i] = op(A[pairs[i].0]) · op(B[pairs[i].1])` for a list of block pairs,
/// where `out` is zero-initialised and holds `pairs.len()` blocks of `m×n` (the products are
/// added to what it holds).
pub(crate) fn batched_gemm<T: Numeric>(ops: Operands<'_, T>, out: &mut [T], pairs: &[(usize, usize)]) {
    let (m, k, n) = (ops.m, ops.k, ops.n);
    debug_assert_eq!(out.len(), pairs.len() * m * n);
    if out.is_empty() {
        return;
    }
    let threads = num_threads();
    if m == 1 && pairs.len() == 1 {
        let (a, b) = ops.views(pairs[0]);
        row_product(a, b, out, k, n);
    } else if worth_parallel(pairs.len() * m * k * n, threads) {
        dynamic(ops, out, pairs, threads);
    } else {
        for (o, &p) in out.chunks_exact_mut(m * n).zip(pairs) {
            let (a, b) = ops.views(p);
            gemm_view(a, b, o, m, k, n);
        }
    }
}

/// Smallest one-row product (`k·n` multiply-adds) that is split across threads. One-row
/// products read every weight once, so they are bound by memory bandwidth, which one core
/// of the phone does not saturate (≈ 3.5 GB/s; 4 threads ≈ 7). Phone, Nano decoder
/// (6 layers, D 256, V 4096), 4 threads: 4.9 ms per token with this limit, 8.3–10 ms with
/// `1 << 18` (which leaves the 256×256 and 256×704 block products serial).
const MIN_ROW_PARALLEL_WORK: usize = 1 << 15;

/// Column blocks per thread of a split one-row product (so the queue can balance cores).
const ROW_BLOCKS_PER_THREAD: usize = 4;

/// `out += a · B` for one row (`a` is `1×k`, `B` is `k×n`, `out` holds `n` values), split
/// into column blocks across threads when it is large enough.
///
/// Blocks start at multiples of the SIMD tile width (16), and only the last block holds the
/// ragged columns, so every column runs the same kernel in the same order as in the serial
/// product: results are bit-identical for any thread count.
pub(crate) fn row_product<T: Numeric>(a: View<'_, T>, b: View<'_, T>, out: &mut [T], k: usize, n: usize) {
    debug_assert_eq!(out.len(), n);
    let threads = effective_threads();
    if threads <= 1 || k * n < MIN_ROW_PARALLEL_WORK || n < 32 {
        return gemm_view(a, b, out, 1, k, n);
    }
    let block = n.div_ceil(threads * ROW_BLOCKS_PER_THREAD).next_multiple_of(16);
    for_each_chunk(out, block, |i, cols| gemm_view(a, b.skip_cols(i * block), cols, 1, k, cols.len()));
}

/// [`row_product`] with a `bf16` matrix `b` (row-major `k×n` bits), split the same way.
pub(crate) fn row_product_bf16<T: crate::numeric::Float>(a: &[T], b: &[u16], out: &mut [T], k: usize, n: usize) {
    debug_assert_eq!(out.len(), n);
    let threads = effective_threads();
    if threads <= 1 || k * n < MIN_ROW_PARALLEL_WORK || n < 32 {
        return crate::kernels::row_product_bf16(a, b, out, 0, k, n);
    }
    let block = n.div_ceil(threads * ROW_BLOCKS_PER_THREAD).next_multiple_of(16);
    for_each_chunk(out, block, |i, cols| crate::kernels::row_product_bf16(a, b, cols, i * block, k, n));
}

/// Smallest row band worth its own task. Every band packs all of `B`'s panels again, so
/// thin bands multiply `B`'s memory traffic: a weight gradient `Xᵀ·dY` (`m` = model width)
/// split into 8-row bands read `B` 32 times. Phone, 4 threads, 2048×256 → 256×4096 `Xᵀ·dY`:
/// 6.9 GFLOP/s with 8-row bands, 24.0 with 64-row ones (128 rows unbalanced `m` = 704).
const MIN_BAND_ROWS: usize = 64;

/// Splits every block into row bands of a few rows and lets the calling thread and
/// `threads - 1` pool workers pull bands from a shared queue. Dynamic scheduling matters
/// on big.LITTLE CPUs: with a static split the fast cores would idle while the slowest
/// core finishes its share.
fn dynamic<T: Numeric>(ops: Operands<'_, T>, out: &mut [T], pairs: &[(usize, usize)], threads: usize) {
    let (m, k, n) = (ops.m, ops.k, ops.n);
    // ~8 bands per thread overall, so the queue can balance uneven cores, but bands of at
    // least MIN_BAND_ROWS rows while there are enough rows for every thread.
    let max_bands = (m / MIN_BAND_ROWS).max(threads).min(m);
    let bands_per_block = (8 * threads).div_ceil(pairs.len()).clamp(1, max_bands);
    // Bands start at multiples of the kernel's tile height, so every row lands in the
    // same tile-or-edge position as in the serial kernel: identical results for any
    // thread count, even though SIMD tiles and edges round differently.
    let rows = m.div_ceil(bands_per_block).next_multiple_of(crate::kernels::MR);
    let mut tasks = Vec::with_capacity(pairs.len() * bands_per_block);
    for (o, &p) in out.chunks_exact_mut(m * n).zip(pairs) {
        let (a, b) = ops.views(p);
        for (band, o_rows) in o.chunks_mut(rows * n).enumerate() {
            tasks.push(Mutex::new(Some((o_rows, a.skip_rows(band * rows), b))));
        }
    }
    // Each task is taken exactly once (by the thread that drew its index), so its
    // mutex is never contended: no futex system call, which `proot` would trap.
    let next = AtomicUsize::new(0);
    pool::run(threads - 1, &|| {
        while let Some(slot) = tasks.get(next.fetch_add(1, Ordering::Relaxed)) {
            let task = slot.lock().unwrap_or_else(|e| e.into_inner()).take();
            if let Some((o_rows, a, b)) = task {
                gemm_view(a, b, o_rows, o_rows.len() / n, k, n);
            }
        }
    });
}

/// A persistent pool of worker threads that help the calling thread run one job.
///
/// Spawning threads per product is far too slow under `proot` on Android (≈ 5 ms for
/// three scoped threads, while a typical product of a small model takes 1–3 ms), and
/// waking a sleeping thread through a condition variable still costs ≈ 0.5–1.5 ms
/// there. So workers **spin** while products keep arriving and only sleep after
/// [`SPIN`](pool::SPIN) without work; the caller never waits for a sleeping worker
/// to wake up, it just starts with whoever is awake.
///
/// There are at most `cores - 1` workers: the caller is the last one, and with more
/// spinning threads than cores they would only take turns. A job asks for `helpers`
/// workers; workers `0..helpers` take part, and the others sleep until a job wants them.
///
/// A job borrows the caller's stack, so the pool erases its lifetime. This is sound
/// because [`run`](pool::run) does not return — even when the job panics — until every
/// worker that entered the job has left it, and no worker can enter it afterwards.
mod pool {
    use std::panic::{catch_unwind, AssertUnwindSafe};
    use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicU64, AtomicUsize, Ordering::*};
    use std::sync::{Condvar, Mutex, OnceLock, TryLockError};
    use std::time::{Duration, Instant};

    /// How long an idle worker spins before it sleeps.
    pub(super) const SPIN: Duration = Duration::from_millis(10);

    /// `state` layout: `epoch << EPOCH_SHIFT | CLOSED | count of workers inside the job`.
    const EPOCH_SHIFT: u32 = 17;
    const CLOSED: u64 = 1 << 16;
    const COUNT: u64 = CLOSED - 1;

    /// What workers see of a job: the borrowed closure, behind a thin pointer.
    struct Job<'a> {
        f: &'a (dyn Fn() + Sync),
    }

    /// Where worker `i` sleeps; the caller wakes it only if the job wants it.
    #[derive(Default)]
    struct Slot {
        asleep: AtomicBool,
        lock: Mutex<()>,
        wake: Condvar,
    }

    static STATE: AtomicU64 = AtomicU64::new(0);
    static JOB: AtomicPtr<Job<'static>> = AtomicPtr::new(std::ptr::null_mut());
    /// Workers `0..LIMIT` take part in the current job.
    static LIMIT: AtomicUsize = AtomicUsize::new(0);
    static PANICKED: AtomicBool = AtomicBool::new(false);
    /// Number of spawned workers.
    static WORKERS: Mutex<usize> = Mutex::new(0);
    /// One job at a time; a second concurrent caller runs its job alone.
    static RUNNING: Mutex<()> = Mutex::new(());

    /// One slot per possible worker: `cores - 1` (at least one).
    fn slots() -> &'static [Slot] {
        static SLOTS: OnceLock<Vec<Slot>> = OnceLock::new();
        SLOTS.get_or_init(|| {
            let cores = std::thread::available_parallelism().map_or(2, |n| n.get());
            (0..cores.saturating_sub(1).clamp(1, COUNT as usize)).map(|_| Slot::default()).collect()
        })
    }

    /// Runs `f` on the calling thread and on up to `helpers` workers at once (fewer if
    /// the machine has fewer cores), and returns when all of them have finished. `f`
    /// must split its work itself: each call pulls tasks until none are left.
    ///
    /// # Panics
    /// If a worker's call panicked (the caller's own panic propagates as usual).
    pub(super) fn run(helpers: usize, f: &(dyn Fn() + Sync)) {
        let _running = match RUNNING.try_lock() {
            Ok(guard) => guard,
            Err(TryLockError::Poisoned(e)) => e.into_inner(),
            Err(TryLockError::WouldBlock) => return f(),
        };
        let helpers = spawn_workers(helpers);
        let job = Job { f };
        JOB.store((&raw const job).cast_mut().cast(), Relaxed);
        LIMIT.store(helpers, SeqCst);
        // The previous job left the state closed with no worker inside it.
        let epoch = (STATE.load(Relaxed) >> EPOCH_SHIFT) + 1;
        STATE.store(epoch << EPOCH_SHIFT, SeqCst);
        for slot in &slots()[..helpers] {
            if slot.asleep.load(SeqCst) {
                let _lock = slot.lock.lock().unwrap_or_else(|e| e.into_inner());
                slot.wake.notify_one();
            }
        }
        /// Closes the job and waits for the workers inside it, also while unwinding.
        struct Close;
        impl Drop for Close {
            fn drop(&mut self) {
                STATE.fetch_or(CLOSED, SeqCst);
                while STATE.load(Acquire) & COUNT != 0 {
                    std::hint::spin_loop();
                }
            }
        }
        let close = Close;
        f();
        drop(close);
        if PANICKED.swap(false, Relaxed) {
            panic!("a matmul worker thread panicked");
        }
    }

    /// Spawns workers up to `wanted` (capped by the slots) and returns how many there are.
    fn spawn_workers(wanted: usize) -> usize {
        let wanted = wanted.min(slots().len());
        let mut workers = WORKERS.lock().unwrap_or_else(|e| e.into_inner());
        while *workers < wanted {
            let index = *workers;
            let spawned = std::thread::Builder::new().name("rust-math-worker".into()).spawn(move || worker(index));
            if spawned.is_err() {
                break; // Run with the workers there are.
            }
            *workers += 1;
        }
        wanted.min(*workers)
    }

    fn worker(index: usize) {
        let mut seen = STATE.load(Acquire) >> EPOCH_SHIFT;
        loop {
            let state = wait_for_job(index, seen);
            seen = state >> EPOCH_SHIFT;
            let mut cur = state;
            // Enter the job, unless it is closed or already replaced.
            while cur >> EPOCH_SHIFT == seen && cur & CLOSED == 0 {
                match STATE.compare_exchange_weak(cur, cur + 1, AcqRel, Acquire) {
                    Ok(_) => {
                        let job = JOB.load(Relaxed);
                        // SAFETY: we entered epoch `seen` while it was open, and `JOB`
                        // was stored before that epoch was published (the successful
                        // acquire CAS synchronises with it). `run` keeps the `Job` and
                        // everything `f` borrows alive until the count we hold drops
                        // back to zero, which happens only after this call.
                        let f = unsafe { (*job).f };
                        if catch_unwind(AssertUnwindSafe(f)).is_err() {
                            PANICKED.store(true, Relaxed);
                        }
                        STATE.fetch_sub(1, Release);
                        break;
                    }
                    Err(now) => cur = now,
                }
            }
        }
    }

    /// Waits for a job after epoch `seen` that wants worker `index`: spins for [`SPIN`],
    /// then sleeps. Returns the job's state.
    fn wait_for_job(index: usize, seen: u64) -> u64 {
        let wanted = |state: u64| state >> EPOCH_SHIFT != seen && index < LIMIT.load(SeqCst);
        let start = Instant::now();
        let mut spins = 0u32;
        loop {
            let state = STATE.load(SeqCst);
            if wanted(state) {
                return state;
            }
            spins = spins.wrapping_add(1);
            // A job that does not want this worker means fewer threads are in use now:
            // sleep at once instead of competing with the busy ones for a core.
            let unwanted = state >> EPOCH_SHIFT != seen;
            if unwanted || (spins.is_multiple_of(1024) && start.elapsed() > SPIN) {
                // Wait for a job newer than the last one seen (the unwanted one, if any).
                let seen = state >> EPOCH_SHIFT;
                let slot = &slots()[index];
                let mut lock = slot.lock.lock().unwrap_or_else(|e| e.into_inner());
                slot.asleep.store(true, SeqCst);
                let mut state = STATE.load(SeqCst);
                while !(state >> EPOCH_SHIFT != seen && index < LIMIT.load(SeqCst)) {
                    lock = slot.wake.wait(lock).unwrap_or_else(|e| e.into_inner());
                    state = STATE.load(SeqCst);
                }
                slot.asleep.store(false, SeqCst);
                return state;
            }
            std::hint::spin_loop();
        }
    }
}
