//! Multi-threaded matrix multiplication (std threads only).
//!
//! `matmul` splits its work across threads only when that actually helps. Thread
//! cost varies by orders of magnitude between systems: on a normal Linux box spawning
//! takes ≈ 20 µs and threads run in parallel, while under `proot` on Android spawning
//! takes ≈ 2 ms and a background app may be confined to a few slow cores, so threads
//! make every product *slower*. So at the first large product the crate **measures**
//! a real serial and a real parallel multiplication once, and threading is used only if
//! it gave a clear speed-up (see [`threading_helps`]); even then only for products large
//! enough to amortise the measured spawn cost.
//!
//! Every output element is computed by exactly one thread in the same order as the
//! single-threaded kernel, so results are **bit-identical** for any thread count.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::OnceLock;
use std::time::Instant;

use crate::kernels::{gemm_acc, gemm_view, View};
use crate::numeric::Numeric;

/// `1` (default): single-threaded. `0`: automatic. `n > 1`: exactly `n` threads.
static NUM_THREADS: AtomicUsize = AtomicUsize::new(1);

/// Below this many multiply-adds threads are never considered (skips calibration).
const MIN_PARALLEL_WORK: usize = 1 << 17;

/// Conservative single-thread throughput estimate: multiply-adds per nanosecond.
const MACS_PER_NS: f64 = 2.0;

/// Use threads only if the serial estimate exceeds this many times the spawn cost.
const OVERHEAD_FACTOR: f64 = 4.0;

/// Measured cost of spawning and joining one scoped thread, in nanoseconds.
fn spawn_cost_per_thread_ns() -> f64 {
    static COST: OnceLock<f64> = OnceLock::new();
    *COST.get_or_init(|| {
        let threads = 4;
        (0..3)
            .map(|_| {
                let start = Instant::now();
                std::thread::scope(|s| {
                    for _ in 0..threads {
                        s.spawn(|| {});
                    }
                });
                start.elapsed().as_nanos() as f64 / threads as f64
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
    static HELPS: OnceLock<bool> = OnceLock::new();
    *HELPS.get_or_init(|| {
        let threads = num_threads();
        if threads <= 1 {
            return false;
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
        serial / parallel >= MIN_SPEEDUP
    })
}

fn explicit() -> bool {
    NUM_THREADS.load(Ordering::Relaxed) != 0
}

/// The default setting (single-threaded).
pub const DEFAULT_THREADS: usize = 1;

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
    threading_helps()
        && work as f64 / MACS_PER_NS > OVERHEAD_FACTOR * spawn_cost_per_thread_ns() * threads as f64
}

/// Sets the number of threads `matmul` uses. Affects the whole process.
///
/// * `1` (**default**): single-threaded — never slower, and the safe choice where
///   threads do not pay off (e.g. Android under `proot`, where even a calibration
///   that shows a 2× speed-up on a synthetic workload did not speed up a real model).
/// * `0`: automatic — all available cores, if [`threading_helps`] on this machine.
/// * `n > 1`: exactly `n` threads for every large product, without calibration.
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
/// where `out` is zero-initialised and holds `pairs.len()` blocks of `m×n`.
pub(crate) fn batched_gemm<T: Numeric>(ops: Operands<'_, T>, out: &mut [T], pairs: &[(usize, usize)]) {
    let (m, k, n) = (ops.m, ops.k, ops.n);
    debug_assert_eq!(out.len(), pairs.len() * m * n);
    if out.is_empty() {
        return;
    }
    let threads = num_threads();
    if worth_parallel(pairs.len() * m * k * n, threads) {
        dynamic(ops, out, pairs, threads);
    } else {
        for (o, &p) in out.chunks_exact_mut(m * n).zip(pairs) {
            let (a, b) = ops.views(p);
            gemm_view(a, b, o, m, k, n);
        }
    }
}

/// Splits every block into row bands of a few rows and lets `threads` workers pull
/// bands from a shared queue. Dynamic scheduling matters on big.LITTLE CPUs: with a
/// static split the fast cores would idle while the slowest core finishes its share.
fn dynamic<T: Numeric>(ops: Operands<'_, T>, out: &mut [T], pairs: &[(usize, usize)], threads: usize) {
    let (m, k, n) = (ops.m, ops.k, ops.n);
    // ~8 bands per thread overall, so the queue can balance uneven cores.
    let bands_per_block = (8 * threads).div_ceil(pairs.len()).clamp(1, m);
    // Bands start at multiples of the kernel's tile height, so every row lands in the
    // same tile-or-edge position as in the serial kernel: identical results for any
    // thread count, even though SIMD tiles and edges round differently.
    let rows = m.div_ceil(bands_per_block).next_multiple_of(crate::kernels::MR);
    let mut tasks = Vec::with_capacity(pairs.len() * bands_per_block);
    for (o, &p) in out.chunks_exact_mut(m * n).zip(pairs) {
        let (a, b) = ops.views(p);
        for (band, o_rows) in o.chunks_mut(rows * n).enumerate() {
            tasks.push((o_rows, a.skip_rows(band * rows), b));
        }
    }
    let queue = std::sync::Mutex::new(tasks);
    std::thread::scope(|s| {
        for _ in 0..threads {
            s.spawn(|| {
                loop {
                    let task = queue.lock().unwrap_or_else(|e| e.into_inner()).pop();
                    let Some((o_rows, a, b)) = task else { break };
                    gemm_view(a, b, o_rows, o_rows.len() / n, k, n);
                }
            });
        }
    });
}

