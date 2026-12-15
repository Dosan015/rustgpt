//! f32 matrix products written in Rust and compiled to PTX by NVIDIA cuda-oxide.
//!
//! `C = A · B`, row-major, A `m × k`, B `k × n`, C `m × n`.
//!
//! * `naive`: one thread per element of C, reading A and B from global memory.
//! * `tiled`: 16 × 16 thread blocks; each step loads a 16 × 16 tile of A and of B into
//!   shared memory and the block reuses it 16 times.
//! * `blocked`: register blocking, 128 × 128 tiles of C per 256-thread block, 8 × 8
//!   outputs per thread, 8-deep shared-memory steps.
//! * `blocked2`: `blocked` plus double buffering and 128-bit shared-memory reads, the
//!   algorithm of rustgpt's CUDA C `gemm.cu`; `blocked2-lb` is the same kernel with
//!   `#[launch_bounds(256, 2)]` (≤ 128 registers, two blocks per SM).
//! * `blocked2-sk`, `blocked2-lb-sk`: the same with split-K, chosen like rust-cuda's
//!   `Ops::gemm_splits`: K splits write partial products to a scratch buffer and
//!   `split_reduce` adds them in order (the bits of `gemm.cu`'s `gemm_reduce`).
//! * `pipe`: `blocked2-lb-sk` with a 4-stage `cp.async` pipeline from global to shared
//!   memory (A kept as `[row][k]`); needs k and n multiples of 4, else it runs `blocked2-lb-sk`.
//! * `pipe64`: the same pipeline on 64 × 64 tiles (4 × 4 outputs per thread) for small
//!   products; `pipe-auto` takes 64 × 64 while 128 × 128 tiles would be fewer than a quarter
//!   of the SMs (measured threshold, see `Gpu::auto_kind`).
//!
//! ```sh
//! cargo oxide run -- check                 # compare with a CPU f64 product
//! cargo oxide run -- bench [N ...]          # timings (release build)
//! cargo oxide test -- --release            # the same check as a #[test] (the debug build
//!                                          # hits a cuda-oxide codegen error on get_unchecked_mut)
//! ```

use cuda_core::{CudaContext, DeviceBuffer, LaunchConfig, Stream};
use cuda_device::async_copy::{cp_async_cg_zfill_16, cp_async_commit_group, cp_async_wait_all, cp_async_wait_group};
use cuda_device::{DisjointSlice, SharedArray, kernel, launch_bounds, thread, vector, vector::F32x4};
use cuda_host::cuda_module;
use std::sync::Arc;
use std::time::Instant;

/// Side of the square tile (and of the thread block) of the tiled kernel.
const TILE: usize = 16;
/// Rows of C per block of the register-blocked kernel.
const BM: usize = 128;
/// Columns of C per block of the register-blocked kernel.
const BN: usize = 128;
/// Depth of one shared-memory step of the register-blocked kernel.
const BK: usize = 8;
/// Tile side (rows and columns of C per block) of the small-product kernel `matmul_pipe64`.
const SMALL: usize = 64;
/// Resident `matmul_pipe64` blocks per SM assumed by its split-K choice: ptxas gives 64
/// registers, so 65536 / (64 · 256) = 4 blocks (shared memory and threads would allow 6).
const PIPE64_PER_SM: usize = 4;
/// Shared-memory stages of the cp.async pipeline (4 measured 2–5% faster than 3 on the L40S,
/// and without the 12-byte spill that 3 had under launch_bounds(256, 2)).
const STAGES: usize = 4;

#[cuda_module]
mod kernels {
    use super::*;

    /// One thread per element of C: `c[row, col] = Σ_i a[row, i] · b[i, col]`.
    /// Launch with a 2-D grid covering `n` columns (x) and `m` rows (y).
    #[kernel]
    pub fn matmul_naive(m: u32, n: u32, k: u32, a: &[f32], b: &[f32], mut c: DisjointSlice<f32, thread::Runtime2DIndex>) {
        let row = thread::index_2d_row();
        let col = thread::index_2d_col();
        // `Some` only for col < n (the row width bound to `c` on the host).
        if let Some(c_idx) = thread::index_2d_runtime(&c)
            && row < m as usize
        {
            let (n, k) = (n as usize, k as usize);
            let mut sum = 0.0f32;
            let mut i = 0usize;
            while i < k {
                sum += a[row * k + i] * b[i * n + col];
                i += 1;
            }
            if let Some(out) = c.get_mut(c_idx) {
                *out = sum;
            }
        }
    }

    /// Shared-memory tiling. Launch with `TILE × TILE` threads per block and a grid of
    /// `ceil(n / TILE) × ceil(m / TILE)` blocks. Out-of-range tile entries are zero, so any
    /// `m`, `n`, `k` work.
    #[kernel]
    pub fn matmul_tiled(m: u32, n: u32, k: u32, a: &[f32], b: &[f32], mut c: DisjointSlice<f32, thread::Runtime2DIndex>) {
        static mut TILE_A: SharedArray<f32, { TILE * TILE }> = SharedArray::UNINIT;
        static mut TILE_B: SharedArray<f32, { TILE * TILE }> = SharedArray::UNINIT;

        let tx = thread::threadIdx_x() as usize;
        let ty = thread::threadIdx_y() as usize;
        let row = thread::blockIdx_y() as usize * TILE + ty;
        let col = thread::blockIdx_x() as usize * TILE + tx;
        let (m, n, k) = (m as usize, n as usize, k as usize);
        let own = ty * TILE + tx;

        let mut sum = 0.0f32;
        let mut start = 0usize;
        while start < k {
            let a_col = start + tx;
            let b_row = start + ty;
            let a_val = if row < m && a_col < k { a[row * k + a_col] } else { 0.0 };
            let b_val = if b_row < k && col < n { b[b_row * n + col] } else { 0.0 };
            // SAFETY: TILE_A/TILE_B are block-shared arrays of TILE² elements and the block
            // has exactly TILE × TILE threads, so `own` < TILE² and every thread writes only
            // its own slot. No thread reads the tiles before the barrier below, and the
            // barrier at the end of the previous step ensured all reads of the old values
            // finished, so these writes race with nothing.
            unsafe {
                TILE_A[own] = a_val;
                TILE_B[own] = b_val;
            }
            thread::sync_threads();
            // SAFETY: after the barrier all TILE² entries are written and no thread writes
            // the tiles until the next barrier, so these are plain shared reads; the indices
            // are < TILE² because ty, tx, i < TILE.
            unsafe {
                let mut i = 0usize;
                while i < TILE {
                    sum += TILE_A[ty * TILE + i] * TILE_B[i * TILE + tx];
                    i += 1;
                }
            }
            thread::sync_threads();
            start += TILE;
        }

        if let Some(c_idx) = thread::index_2d_runtime(&c)
            && row < m
            && let Some(out) = c.get_mut(c_idx)
        {
            *out = sum;
        }
    }
    /// Register blocking: a 256-thread block computes a `BM × BN` (128 × 128) tile of C,
    /// each thread an 8 × 8 sub-tile held in registers. Per step of `BK` (8) the block stages
    /// A's `128 × 8` slice (transposed, `AS[kk·BM + r]`) and B's `8 × 128` slice in shared
    /// memory; every value a thread loads from shared memory feeds 8 FMAs. A thread owns rows
    /// `tr + 16·i` and columns `tc + 16·j` (i, j < 8) of the tile: in a warp the 16 `tc` read
    /// 16 consecutive words (no bank conflicts) and write 16 consecutive floats of C.
    /// Launch with 256 × 1 × 1 threads and a grid of `ceil(n / 128) × ceil(m / 128)` blocks.
    #[kernel]
    pub fn matmul_blocked(m: u32, n: u32, k: u32, a: &[f32], b: &[f32], mut c: DisjointSlice<f32>) {
        static mut AS: SharedArray<f32, { BK * BM }> = SharedArray::UNINIT;
        static mut BS: SharedArray<f32, { BK * BN }> = SharedArray::UNINIT;

        let (m, n, k) = (m as usize, n as usize, k as usize);
        let tid = thread::threadIdx_x() as usize;
        let (tr, tc) = (tid / 16, tid % 16);
        let row0 = thread::blockIdx_y() as usize * BM;
        let col0 = thread::blockIdx_x() as usize * BN;
        // SAFETY: AS and BS are this kernel's block-shared arrays, obtained with `&raw mut`
        // as `as_raw_mut_ptr` requires; the accesses below stay disjoint between barriers.
        let (sa, sb) = unsafe { (SharedArray::as_raw_mut_ptr(&raw mut AS), SharedArray::as_raw_mut_ptr(&raw mut BS)) };
        let (pa, pb) = (a.as_ptr(), b.as_ptr());

        let mut acc = [0.0f32; 64];
        let mut k0 = 0usize;
        while k0 < k {
            // stage A[row0.., k0..k0+8] and B[k0..k0+8, col0..]: 1024 floats each, 4 per thread
            let mut l = 0usize;
            #[unroll]
            while l < 4 {
                let idx = tid + 256 * l;
                let (r, ka) = (idx / BK, idx % BK);
                let (kb, cb) = (idx / BN, idx % BN);
                let (ga, gk) = (row0 + r, k0 + ka);
                let (gb, gc) = (k0 + kb, col0 + cb);
                // SAFETY: the host checks a.len() ≥ m·k and b.len() ≥ k·n, so the guarded
                // reads are in bounds (ga < m, gk < k ⇒ ga·k + gk < m·k; likewise for B).
                // `idx` < 1024 = BK·BM = BK·BN (block of 256 threads, l < 4), so
                // ka·BM + r and kb·BN + cb are < 1024: each of the 256 threads writes its own
                // 4 slots of AS and of BS (idx is unique per (tid, l)). The barrier at the end
                // of the previous step finished every read of the old tiles.
                unsafe {
                    let va = if ga < m && gk < k { *pa.add(ga * k + gk) } else { 0.0 };
                    let vb = if gb < k && gc < n { *pb.add(gb * n + gc) } else { 0.0 };
                    *sa.add(ka * BM + r) = va;
                    *sb.add(kb * BN + cb) = vb;
                }
                l += 1;
            }
            thread::sync_threads();
            let mut kk = 0usize;
            #[unroll]
            while kk < BK {
                let mut ra = [0.0f32; 8];
                let mut rb = [0.0f32; 8];
                let mut i = 0usize;
                #[unroll]
                while i < 8 {
                    // SAFETY: kk < 8, tr, tc < 16, i < 8 ⇒ index < 8·128 = 1024 (the array
                    // size). All writes happened before the barrier above and the next ones
                    // come after the barrier below, so these reads race with nothing.
                    unsafe {
                        ra[i] = *sa.add(kk * BM + tr + 16 * i);
                        rb[i] = *sb.add(kk * BN + tc + 16 * i);
                    }
                    i += 1;
                }
                let mut i = 0usize;
                #[unroll]
                while i < 8 {
                    let mut j = 0usize;
                    #[unroll]
                    while j < 8 {
                        acc[i * 8 + j] += ra[i] * rb[j];
                        j += 1;
                    }
                    i += 1;
                }
                kk += 1;
            }
            thread::sync_threads();
            k0 += BK;
        }

        let mut i = 0usize;
        #[unroll]
        while i < 8 {
            let row = row0 + tr + 16 * i;
            let mut j = 0usize;
            #[unroll]
            while j < 8 {
                let col = col0 + tc + 16 * j;
                if row < m && col < n {
                    // SAFETY: row < m and col < n, and the host checks c.len() == m·n, so the
                    // index is in bounds. Blocks own disjoint 128 × 128 tiles and inside a
                    // block (tr, tc) = (tid / 16, tid % 16) is unique per thread, so
                    // (row, col) = (row0 + tr + 16i, col0 + tc + 16j) is written by exactly
                    // one thread.
                    unsafe { *c.get_unchecked_mut(row * n + col) = acc[i * 8 + j] };
                }
                j += 1;
            }
            i += 1;
        }
    }
    /// The register-blocked kernel with the two remaining features of rustgpt's CUDA C
    /// `gemm.cu`: double buffering (the next K-step's tiles are loaded from global memory
    /// into registers while the current step multiplies; one barrier per step) and 128-bit
    /// shared-memory reads (the tiles are arrays of 16-byte aligned `F32x4`). A thread owns
    /// rows `tr·4 + i` and `64 + tr·4 + i` and columns `tc·4 + j` and `64 + tc·4 + j`
    /// (i, j < 4) of the block's 128 × 128 tile, as in `gemm.cu`. Same launch as
    /// `matmul_blocked`: 256 × 1 × 1 threads, `ceil(n / 128) × ceil(m / 128)` blocks.
    #[kernel]
    pub fn matmul_blocked2(m: u32, n: u32, k: u32, kchunk: u32, a: &[f32], b: &[f32], mut c: DisjointSlice<f32>) {
        // [buffer][kk][row or column], as F32x4 quads: 2 · 8 · 128 / 4 = 512 quads (8 KiB) each
        static mut AS: SharedArray<F32x4, { 2 * BK * BM / 4 }> = SharedArray::UNINIT;
        static mut BS: SharedArray<F32x4, { 2 * BK * BN / 4 }> = SharedArray::UNINIT;

        let (m, n, k) = (m as usize, n as usize, k as usize);
        let tid = thread::threadIdx_x() as usize;
        let (tr, tc) = (tid / 16, tid % 16);
        let row0 = thread::blockIdx_y() as usize * BM;
        let col0 = thread::blockIdx_x() as usize * BN;
        // SAFETY: AS and BS are this kernel's block-shared arrays, obtained with `&raw mut`
        // as `as_raw_mut_ptr` requires; the accesses below stay disjoint between barriers.
        let (qa, qb) = unsafe { (SharedArray::as_raw_mut_ptr(&raw mut AS), SharedArray::as_raw_mut_ptr(&raw mut BS)) };
        // float views of the same storage for the scalar stores
        let (fa, fb) = (qa as *mut f32, qb as *mut f32);
        let (pa, pb) = (a.as_ptr(), b.as_ptr());
        // split-K: block z sums k in [z·kchunk, min(k, (z+1)·kchunk)) into slice z of `c`
        // (`c` holds gridDim.z m × n slices; one slice and kchunk = k without a split)
        let z = thread::blockIdx_z() as usize;
        let kbegin = z * kchunk as usize;
        let kend = if kbegin + (kchunk as usize) < k { kbegin + kchunk as usize } else { k };
        let out0 = z * m * n;

        let mut ra = [0.0f32; 4];
        let mut rb = [0.0f32; 4];
        let mut acc = [0.0f32; 64];
        let mut buf = 0usize;

        // prologue: tiles of step 0 into buffer 0
        if kbegin < kend {
            load_tiles((m, n, k), kend, row0, col0, kbegin, tid, pa, pb, &mut ra, &mut rb);
            store_tiles(fa, fb, 0, tid, &ra, &rb);
        }
        thread::sync_threads();
        let mut k0 = kbegin;
        while k0 < kend {
            let more = k0 + BK < kend;
            if more {
                // global loads of the next step, in flight during the products below
                load_tiles((m, n, k), kend, row0, col0, k0 + BK, tid, pa, pb, &mut ra, &mut rb);
            }
            let base = buf * BK * BM / 4;
            let mut kk = 0usize;
            #[unroll]
            while kk < BK {
                let q = base + kk * BM / 4;
                // SAFETY: buf < 2, kk < 8, tr, tc < 16 ⇒ quad index < 2·8·32 = 512 (the array
                // size). Buffer `buf` was written before the latest barrier and is written
                // again only after the next one, so these reads race with nothing.
                let (a0, a1, b0, b1) = unsafe { (*qa.add(q + tr), *qa.add(q + 16 + tr), *qb.add(q + tc), *qb.add(q + 16 + tc)) };
                let av = [a0.0[0], a0.0[1], a0.0[2], a0.0[3], a1.0[0], a1.0[1], a1.0[2], a1.0[3]];
                let bv = [b0.0[0], b0.0[1], b0.0[2], b0.0[3], b1.0[0], b1.0[1], b1.0[2], b1.0[3]];
                let mut i = 0usize;
                #[unroll]
                while i < 8 {
                    let mut j = 0usize;
                    #[unroll]
                    while j < 8 {
                        acc[i * 8 + j] += av[i] * bv[j];
                        j += 1;
                    }
                    i += 1;
                }
                kk += 1;
            }
            if more {
                // Buffer buf ^ 1 was last read in the previous step, which every thread
                // finished before the barrier that ended it.
                store_tiles(fa, fb, buf ^ 1, tid, &ra, &rb);
                thread::sync_threads();
                buf ^= 1;
            }
            k0 += BK;
        }

        let mut i = 0usize;
        #[unroll]
        while i < 8 {
            let row = row0 + if i < 4 { tr * 4 + i } else { 64 + tr * 4 + i - 4 };
            let mut j = 0usize;
            #[unroll]
            while j < 8 {
                let col = col0 + if j < 4 { tc * 4 + j } else { 64 + tc * 4 + j - 4 };
                if row < m && col < n {
                    // SAFETY: row < m, col < n, z < gridDim.z and the host checks
                    // c.len() ≥ gridDim.z · m · n, so out0 + row·n + col is in bounds. Slices z
                    // are disjoint; within one, blocks own disjoint 128 × 128 tiles; inside a block the row
                    // sets {tr·4 + i, 64 + tr·4 + i} and column sets {tc·4 + j, 64 + tc·4 + j}
                    // are disjoint for different tr (tc), and (tr, tc) is unique per thread,
                    // so each (row, col) is written by exactly one thread.
                    unsafe { *c.get_unchecked_mut(out0 + row * n + col) = acc[i * 8 + j] };
                }
                j += 1;
            }
            i += 1;
        }
    }

    /// `matmul_blocked2` with `#[launch_bounds(256, 2)]`: ptxas must fit two 256-thread blocks
    /// per SM, i.e. ≤ 128 registers (without it the kernel uses 163, so one block per SM).
    /// The body is a verbatim copy, because `#[unroll]` works only inside a `#[kernel]`.
    #[kernel]
    #[launch_bounds(256, 2)]
    pub fn matmul_blocked2_lb(m: u32, n: u32, k: u32, kchunk: u32, a: &[f32], b: &[f32], mut c: DisjointSlice<f32>) {
        // [buffer][kk][row or column], as F32x4 quads: 2 · 8 · 128 / 4 = 512 quads (8 KiB) each
        static mut AS: SharedArray<F32x4, { 2 * BK * BM / 4 }> = SharedArray::UNINIT;
        static mut BS: SharedArray<F32x4, { 2 * BK * BN / 4 }> = SharedArray::UNINIT;

        let (m, n, k) = (m as usize, n as usize, k as usize);
        let tid = thread::threadIdx_x() as usize;
        let (tr, tc) = (tid / 16, tid % 16);
        let row0 = thread::blockIdx_y() as usize * BM;
        let col0 = thread::blockIdx_x() as usize * BN;
        // SAFETY: AS and BS are this kernel's block-shared arrays, obtained with `&raw mut`
        // as `as_raw_mut_ptr` requires; the accesses below stay disjoint between barriers.
        let (qa, qb) = unsafe { (SharedArray::as_raw_mut_ptr(&raw mut AS), SharedArray::as_raw_mut_ptr(&raw mut BS)) };
        // float views of the same storage for the scalar stores
        let (fa, fb) = (qa as *mut f32, qb as *mut f32);
        let (pa, pb) = (a.as_ptr(), b.as_ptr());
        // split-K: block z sums k in [z·kchunk, min(k, (z+1)·kchunk)) into slice z of `c`
        // (`c` holds gridDim.z m × n slices; one slice and kchunk = k without a split)
        let z = thread::blockIdx_z() as usize;
        let kbegin = z * kchunk as usize;
        let kend = if kbegin + (kchunk as usize) < k { kbegin + kchunk as usize } else { k };
        let out0 = z * m * n;

        let mut ra = [0.0f32; 4];
        let mut rb = [0.0f32; 4];
        let mut acc = [0.0f32; 64];
        let mut buf = 0usize;

        // prologue: tiles of step 0 into buffer 0
        if kbegin < kend {
            load_tiles((m, n, k), kend, row0, col0, kbegin, tid, pa, pb, &mut ra, &mut rb);
            store_tiles(fa, fb, 0, tid, &ra, &rb);
        }
        thread::sync_threads();
        let mut k0 = kbegin;
        while k0 < kend {
            let more = k0 + BK < kend;
            if more {
                // global loads of the next step, in flight during the products below
                load_tiles((m, n, k), kend, row0, col0, k0 + BK, tid, pa, pb, &mut ra, &mut rb);
            }
            let base = buf * BK * BM / 4;
            let mut kk = 0usize;
            #[unroll]
            while kk < BK {
                let q = base + kk * BM / 4;
                // SAFETY: buf < 2, kk < 8, tr, tc < 16 ⇒ quad index < 2·8·32 = 512 (the array
                // size). Buffer `buf` was written before the latest barrier and is written
                // again only after the next one, so these reads race with nothing.
                let (a0, a1, b0, b1) = unsafe { (*qa.add(q + tr), *qa.add(q + 16 + tr), *qb.add(q + tc), *qb.add(q + 16 + tc)) };
                let av = [a0.0[0], a0.0[1], a0.0[2], a0.0[3], a1.0[0], a1.0[1], a1.0[2], a1.0[3]];
                let bv = [b0.0[0], b0.0[1], b0.0[2], b0.0[3], b1.0[0], b1.0[1], b1.0[2], b1.0[3]];
                let mut i = 0usize;
                #[unroll]
                while i < 8 {
                    let mut j = 0usize;
                    #[unroll]
                    while j < 8 {
                        acc[i * 8 + j] += av[i] * bv[j];
                        j += 1;
                    }
                    i += 1;
                }
                kk += 1;
            }
            if more {
                // Buffer buf ^ 1 was last read in the previous step, which every thread
                // finished before the barrier that ended it.
                store_tiles(fa, fb, buf ^ 1, tid, &ra, &rb);
                thread::sync_threads();
                buf ^= 1;
            }
            k0 += BK;
        }

        let mut i = 0usize;
        #[unroll]
        while i < 8 {
            let row = row0 + if i < 4 { tr * 4 + i } else { 64 + tr * 4 + i - 4 };
            let mut j = 0usize;
            #[unroll]
            while j < 8 {
                let col = col0 + if j < 4 { tc * 4 + j } else { 64 + tc * 4 + j - 4 };
                if row < m && col < n {
                    // SAFETY: row < m, col < n, z < gridDim.z and the host checks
                    // c.len() ≥ gridDim.z · m · n, so out0 + row·n + col is in bounds. Slices z
                    // are disjoint; within one, blocks own disjoint 128 × 128 tiles; inside a block the row
                    // sets {tr·4 + i, 64 + tr·4 + i} and column sets {tc·4 + j, 64 + tc·4 + j}
                    // are disjoint for different tr (tc), and (tr, tc) is unique per thread,
                    // so each (row, col) is written by exactly one thread.
                    unsafe { *c.get_unchecked_mut(out0 + row * n + col) = acc[i * 8 + j] };
                }
                j += 1;
            }
            i += 1;
        }
    }

    /// Loads this thread's 4 elements of A's `128 × 8` and B's `8 × 128` slices at step `k0`
    /// (zero outside the matrices and at k ≥ `kend`, the end of this split) into registers,
    /// as `gemm.cu`'s `load`.
    #[inline(always)]
    fn load_tiles((m, n, k): (usize, usize, usize), kend: usize, row0: usize, col0: usize, k0: usize, tid: usize, pa: *const f32, pb: *const f32, ra: &mut [f32; 4], rb: &mut [f32; 4]) {
        let mut l = 0usize;
        // (#[unroll] works only inside #[kernel]; LLVM unrolls these 4 trips itself)
        while l < 4 {
            let idx = tid + 256 * l;
            let (ga, gk) = (row0 + idx / BK, k0 + idx % BK);
            let (gb, gc) = (k0 + idx / BN, col0 + idx % BN);
            // SAFETY: the host checks a.len() ≥ m·k and b.len() ≥ k·n and kend ≤ k, so the
            // guarded reads are in bounds (ga < m, gk < k ⇒ ga·k + gk < m·k; likewise for B).
            unsafe {
                ra[l] = if ga < m && gk < kend { *pa.add(ga * k + gk) } else { 0.0 };
                rb[l] = if gb < kend && gc < n { *pb.add(gb * n + gc) } else { 0.0 };
            }
            l += 1;
        }
    }

    /// Writes this thread's registers into shared buffer `buf` (A transposed: `[kk][row]`).
    #[inline(always)]
    fn store_tiles(fa: *mut f32, fb: *mut f32, buf: usize, tid: usize, ra: &[f32; 4], rb: &[f32; 4]) {
        let base = buf * BK * BM;
        let mut l = 0usize;
        // (#[unroll] works only inside #[kernel]; LLVM unrolls these 4 trips itself)
        while l < 4 {
            let idx = tid + 256 * l;
            // SAFETY: fa/fb view the 2·8·128-float shared arrays; buf < 2 and idx < 1024 (256
            // threads, l < 4), so (idx % 8)·128 + idx / 8 and (idx / 128)·128 + idx % 128 are
            // < 1024 and base + that < 2048. idx is unique per (tid, l), so each slot has one
            // writer, and no thread reads buffer `buf` until the barrier after this store.
            unsafe {
                *fa.add(base + (idx % BK) * BM + idx / BK) = ra[l];
                *fb.add(base + (idx / BN) * BN + idx % BN) = rb[l];
            }
            l += 1;
        }
    }
    /// `cp.async` pipeline: `STAGES` (4) shared-memory stages, filled with 16-byte
    /// `cp.async.cg` copies straight from global memory (no register staging), so the
    /// next tiles stream in while the block multiplies; one barrier per K-step. Since a copy
    /// cannot transpose, A's tile is kept as `[row][k]` (two quads per row) and read as
    /// quads along k; each step is done in two halves of 4 k so that every output still sums
    /// its products in ascending k with one FMA each (the bits of `matmul_blocked2`). Output
    /// layout, split-K (`kchunk`, `blockIdx.z`) and launch as `matmul_blocked2`.
    /// Needs `k % 4 == 0` and `n % 4 == 0` (16-byte aligned rows; the host checks it).
    #[kernel]
    #[launch_bounds(256, 2)]
    pub fn matmul_pipe(m: u32, n: u32, k: u32, kchunk: u32, a: &[f32], b: &[f32], mut c: DisjointSlice<f32>) {
        // per stage: A 128 rows × 2 quads, B 8 rows × 32 quads (256 quads = 4 KiB each)
        static mut AS: SharedArray<F32x4, { STAGES * 256 }> = SharedArray::UNINIT;
        static mut BS: SharedArray<F32x4, { STAGES * 256 }> = SharedArray::UNINIT;

        let (m, n, k) = (m as usize, n as usize, k as usize);
        let tid = thread::threadIdx_x() as usize;
        let (tr, tc) = (tid / 16, tid % 16);
        let row0 = thread::blockIdx_y() as usize * BM;
        let col0 = thread::blockIdx_x() as usize * BN;
        let z = thread::blockIdx_z() as usize;
        let kbegin = z * kchunk as usize;
        let kend = if kbegin + (kchunk as usize) < k { kbegin + kchunk as usize } else { k };
        let out0 = z * m * n;
        let steps = (kend - kbegin).div_ceil(BK);
        // SAFETY: AS and BS are this kernel's block-shared arrays, obtained with `&raw mut`.
        let (qa, qb) = unsafe { (SharedArray::as_raw_mut_ptr(&raw mut AS), SharedArray::as_raw_mut_ptr(&raw mut BS)) };
        let (pa, pb) = (a.as_ptr(), b.as_ptr());
        // this thread's copy each step: A quad (row tid / 2, k half tid % 2), B quad (k row
        // tid / 32, column quad tid % 32)
        let (a_row, a_half) = (tid / 2, tid % 2);
        let (b_row, b_quad) = (tid / 32, tid % 32);

        let mut acc = [0.0f32; 64];
        // prologue: steps 0 .. STAGES − 1 (a group per stage, empty past the end)
        let mut s = 0usize;
        while s < STAGES - 1 {
            if s < steps {
                issue_copies((m, n, k), kend, row0, col0, kbegin + s * BK, s, (a_row, a_half, b_row, b_quad), pa, pb, qa, qb);
            }
            // SAFETY: commits only this thread's own copies.
            unsafe { cp_async_commit_group() };
            s += 1;
        }
        let mut t = 0usize;
        while t < steps {
            // SAFETY: waits for this thread's copies; with STAGES − 1 groups issued ahead, at
            // most STAGES − 2 may stay pending once step t's group is complete. The barrier
            // then makes every thread's copies of step t visible to the block, and tells
            // everyone that step t − 1's stage, refilled below, is no longer being read.
            unsafe { cp_async_wait_group((STAGES - 2) as u32) };
            thread::sync_threads();
            let next = t + STAGES - 1;
            if next < steps {
                issue_copies((m, n, k), kend, row0, col0, kbegin + next * BK, next % STAGES, (a_row, a_half, b_row, b_quad), pa, pb, qa, qb);
            }
            // SAFETY: commits only this thread's own copies (possibly none: an empty group
            // keeps the count that the wait above relies on).
            unsafe { cp_async_commit_group() };

            let base = (t % STAGES) * 256;
            let mut h = 0usize;
            #[unroll]
            while h < 2 {
                // A: quads (row, half h) of this thread's 8 rows
                let mut av = [F32x4([0.0; 4]); 8];
                let mut i = 0usize;
                #[unroll]
                while i < 8 {
                    let r = if i < 4 { tr * 4 + i } else { 64 + tr * 4 + i - 4 };
                    // SAFETY: base < STAGES·256, r < 128, h < 2 ⇒ index < STAGES·256 (the array
                    // size); stage t % STAGES was completed by the wait + barrier above and is
                    // refilled only after the next barrier.
                    av[i] = unsafe { *qa.add(base + r * 2 + h) };
                    i += 1;
                }
                let mut kk = 0usize;
                #[unroll]
                while kk < 4 {
                    let q = base + (h * 4 + kk) * 32;
                    // SAFETY: q + 16 + tc < base + 8·32 ≤ STAGES·256; same stage as above.
                    let (b0, b1) = unsafe { (*qb.add(q + tc), *qb.add(q + 16 + tc)) };
                    let bv = [b0.0[0], b0.0[1], b0.0[2], b0.0[3], b1.0[0], b1.0[1], b1.0[2], b1.0[3]];
                    let mut i = 0usize;
                    #[unroll]
                    while i < 8 {
                        let x = av[i].0[kk];
                        let mut j = 0usize;
                        #[unroll]
                        while j < 8 {
                            acc[i * 8 + j] += x * bv[j];
                            j += 1;
                        }
                        i += 1;
                    }
                    kk += 1;
                }
                h += 1;
            }
            t += 1;
        }
        // SAFETY: drains this thread's remaining (empty) groups before the kernel ends.
        unsafe { cp_async_wait_all() };

        let mut i = 0usize;
        #[unroll]
        while i < 8 {
            let row = row0 + if i < 4 { tr * 4 + i } else { 64 + tr * 4 + i - 4 };
            let mut j = 0usize;
            #[unroll]
            while j < 8 {
                let col = col0 + if j < 4 { tc * 4 + j } else { 64 + tc * 4 + j - 4 };
                if row < m && col < n {
                    // SAFETY: as in matmul_blocked2: row < m, col < n, z < gridDim.z and the
                    // host checks c.len() ≥ gridDim.z · m · n; each (z, row, col) has one writer.
                    unsafe { *c.get_unchecked_mut(out0 + row * n + col) = acc[i * 8 + j] };
                }
                j += 1;
            }
            i += 1;
        }
    }

    /// Starts this thread's two 16-byte copies of step `k0` into stage `stage`: A quad
    /// (row0 + a_row, k0 + 4·a_half) and B quad (k0 + b_row, col0 + 4·b_quad). Quads outside
    /// the matrices or past `kend` are zero-filled (source size 0).
    #[inline(always)]
    fn issue_copies((m, n, k): (usize, usize, usize), kend: usize, row0: usize, col0: usize, k0: usize, stage: usize, (a_row, a_half, b_row, b_quad): (usize, usize, usize, usize), pa: *const f32, pb: *const f32, qa: *mut F32x4, qb: *mut F32x4) {
        let (ga, gk) = (row0 + a_row, k0 + 4 * a_half);
        let (gb, gc) = (k0 + b_row, col0 + 4 * b_quad);
        let a_ok = ga < m && gk < kend;
        let b_ok = gb < kend && gc < n;
        // SAFETY: destinations: stage < STAGES, a_row·2 + a_half < 256 and b_row·32 + b_quad
        // < 256, so both quads lie in this stage of AS/BS, 16-byte aligned (F32x4 arrays),
        // and only this thread writes them; no thread reads the stage until the wait +
        // barrier of its step. Sources: with k % 4 == 0 and n % 4 == 0 (host check), and
        // kend and gk, gc multiples of 4, a quad is either wholly inside its row (a_ok/b_ok,
        // ga·k + gk + 3 < m·k ≤ a.len(), gb·n + gc + 3 < k·n ≤ b.len()) and 16-byte aligned
        // (device allocations are 256-byte aligned), or copied with source size 0 from the
        // matrix's first, aligned element, which reads nothing.
        unsafe {
            let src_a = if a_ok { pa.add(ga * k + gk) } else { pa };
            let src_b = if b_ok { pb.add(gb * n + gc) } else { pb };
            cp_async_cg_zfill_16(qa.add(stage * 256 + a_row * 2 + a_half) as *mut u32, src_a as *const u8, if a_ok { 16 } else { 0 });
            cp_async_cg_zfill_16(qb.add(stage * 256 + b_row * 32 + b_quad) as *mut u32, src_b as *const u8, if b_ok { 16 } else { 0 });
        }
    }

    /// The `matmul_pipe` pipeline on 64 × 64 tiles of C, for small products where 128 × 128
    /// tiles leave most SMs idle (N = 256: 4 blocks on 142 SMs; 64 × 64 gives 16). 256 threads,
    /// each a 4 × 4 sub-tile: rows `tr·4 + i`, columns `tc·4 + j` (tr = tid / 16, tc = tid % 16).
    /// Per stage threads 0–127 copy A's `64 × 8` slice (`[row][k]`, two quads per row) and
    /// threads 128–255 B's `8 × 64` slice (16 quads per row). Products are summed in
    /// ascending k as in `matmul_pipe` (same bits). Split-K, `k % 4 == n % 4 == 0` and the
    /// output layout as `matmul_pipe`; grid `ceil(n / 64) × ceil(m / 64) × splits`.
    #[kernel]
    #[launch_bounds(256)]
    pub fn matmul_pipe64(m: u32, n: u32, k: u32, kchunk: u32, a: &[f32], b: &[f32], mut c: DisjointSlice<f32>) {
        // per stage: A 64 rows × 2 quads, B 8 rows × 16 quads (128 quads = 2 KiB each)
        static mut AS: SharedArray<F32x4, { STAGES * 128 }> = SharedArray::UNINIT;
        static mut BS: SharedArray<F32x4, { STAGES * 128 }> = SharedArray::UNINIT;

        let (m, n, k) = (m as usize, n as usize, k as usize);
        let tid = thread::threadIdx_x() as usize;
        let (tr, tc) = (tid / 16, tid % 16);
        let row0 = thread::blockIdx_y() as usize * SMALL;
        let col0 = thread::blockIdx_x() as usize * SMALL;
        let z = thread::blockIdx_z() as usize;
        let kbegin = z * kchunk as usize;
        let kend = if kbegin + (kchunk as usize) < k { kbegin + kchunk as usize } else { k };
        let out0 = z * m * n;
        let steps = (kend - kbegin).div_ceil(BK);
        // SAFETY: AS and BS are this kernel's block-shared arrays, obtained with `&raw mut`.
        let (qa, qb) = unsafe { (SharedArray::as_raw_mut_ptr(&raw mut AS), SharedArray::as_raw_mut_ptr(&raw mut BS)) };
        let (pa, pb) = (a.as_ptr(), b.as_ptr());

        let mut acc = [0.0f32; 16];
        let mut s = 0usize;
        while s < STAGES - 1 {
            if s < steps {
                issue_copies64((m, n, k), kend, row0, col0, kbegin + s * BK, s, tid, pa, pb, qa, qb);
            }
            // SAFETY: commits only this thread's own copies.
            unsafe { cp_async_commit_group() };
            s += 1;
        }
        let mut t = 0usize;
        while t < steps {
            // SAFETY: as in matmul_pipe: after the wait step t's group is complete for this
            // thread, the barrier publishes every thread's copies and retires step t − 1's stage.
            unsafe { cp_async_wait_group((STAGES - 2) as u32) };
            thread::sync_threads();
            let next = t + STAGES - 1;
            if next < steps {
                issue_copies64((m, n, k), kend, row0, col0, kbegin + next * BK, next % STAGES, tid, pa, pb, qa, qb);
            }
            // SAFETY: commits only this thread's own copies (an empty group keeps the count).
            unsafe { cp_async_commit_group() };

            let base = (t % STAGES) * 128;
            let mut h = 0usize;
            #[unroll]
            while h < 2 {
                let mut av = [F32x4([0.0; 4]); 4];
                let mut i = 0usize;
                #[unroll]
                while i < 4 {
                    // SAFETY: base < STAGES·128, (tr·4 + i)·2 + h < 128 ⇒ in bounds; the stage is
                    // complete (wait + barrier above) and refilled only after the next barrier.
                    av[i] = unsafe { *qa.add(base + (tr * 4 + i) * 2 + h) };
                    i += 1;
                }
                let mut kk = 0usize;
                #[unroll]
                while kk < 4 {
                    // SAFETY: base + (h·4 + kk)·16 + tc < base + 128; same stage as above.
                    let bq = unsafe { *qb.add(base + (h * 4 + kk) * 16 + tc) };
                    let mut i = 0usize;
                    #[unroll]
                    while i < 4 {
                        let x = av[i].0[kk];
                        let mut j = 0usize;
                        #[unroll]
                        while j < 4 {
                            acc[i * 4 + j] += x * bq.0[j];
                            j += 1;
                        }
                        i += 1;
                    }
                    kk += 1;
                }
                h += 1;
            }
            t += 1;
        }
        // SAFETY: drains this thread's remaining (empty) groups before the kernel ends.
        unsafe { cp_async_wait_all() };

        let mut i = 0usize;
        #[unroll]
        while i < 4 {
            let row = row0 + tr * 4 + i;
            let mut j = 0usize;
            #[unroll]
            while j < 4 {
                let col = col0 + tc * 4 + j;
                if row < m && col < n {
                    // SAFETY: row < m, col < n, z < gridDim.z and the host checks
                    // c.len() ≥ gridDim.z · m · n. Blocks own disjoint 64 × 64 tiles of slice z
                    // and (tr, tc) is unique per thread, so each (z, row, col) has one writer.
                    unsafe { *c.get_unchecked_mut(out0 + row * n + col) = acc[i * 4 + j] };
                }
                j += 1;
            }
            i += 1;
        }
    }

    /// One 16-byte copy of step `k0` into stage `stage` for `matmul_pipe64`: threads 0–127 copy
    /// A quad (row0 + q / 2, k0 + 4·(q % 2)), threads 128–255 B quad (k0 + q / 16,
    /// col0 + 4·(q % 16)), q = tid mod 128; quads outside the matrices or past `kend` are
    /// zero-filled.
    #[inline(always)]
    fn issue_copies64((m, n, k): (usize, usize, usize), kend: usize, row0: usize, col0: usize, k0: usize, stage: usize, tid: usize, pa: *const f32, pb: *const f32, qa: *mut F32x4, qb: *mut F32x4) {
        let q = tid % 128;
        // SAFETY: destination quads stage·128 + q with q < 128 lie in this stage of AS or BS,
        // 16-byte aligned, one writer each (q is unique within each half of the block); nobody
        // reads the stage before the wait + barrier of its step. Sources as in issue_copies: a
        // quad lies wholly inside its row (k % 4 == n % 4 == 0, host check; kend, k0 + 4·(q % 2)
        // and col0 + 4·(q % 16) are multiples of 4) and is in bounds when `ok`, otherwise it is
        // copied with source size 0 from the matrix's first, aligned element.
        unsafe {
            if tid < 128 {
                let (ga, gk) = (row0 + q / 2, k0 + 4 * (q % 2));
                let ok = ga < m && gk < kend;
                let src = if ok { pa.add(ga * k + gk) } else { pa };
                cp_async_cg_zfill_16(qa.add(stage * 128 + q) as *mut u32, src as *const u8, if ok { 16 } else { 0 });
            } else {
                let (gb, gc) = (k0 + q / 16, col0 + 4 * (q % 16));
                let ok = gb < kend && gc < n;
                let src = if ok { pb.add(gb * n + gc) } else { pb };
                cp_async_cg_zfill_16(qb.add(stage * 128 + q) as *mut u32, src as *const u8, if ok { 16 } else { 0 });
            }
        }
    }

    /// Split-K reduction: `c[e] = Σ_{s < splits} parts[s·mn + e]`, added in ascending `s`
    /// from 0.0 like `gemm.cu`'s `gemm_reduce`, so the bits equal the CUDA C path. One
    /// thread per 4 consecutive elements (128-bit loads and stores when `mn % 4 == 0`).
    /// Launch with a 1-D grid of at least `ceil(mn / 4)` threads.
    #[kernel]
    pub fn split_reduce(mn: u32, splits: u32, parts: &[f32], mut c: DisjointSlice<f32>) {
        let mn = mn as usize;
        let q = thread::blockIdx_x() as usize * thread::blockDim_x() as usize + thread::threadIdx_x() as usize;
        let e0 = 4 * q;
        if e0 >= mn {
            return;
        }
        let quads = if mn % 4 == 0 { vector::as_vectors::<F32x4>(parts) } else { None };
        let out = c.as_mut_ptr();
        if let Some(quads) = quads {
            let mut acc = F32x4([0.0; 4]);
            let mut s = 0usize;
            while s < splits as usize {
                let v = quads[s * (mn / 4) + q];
                acc.0[0] += v.0[0];
                acc.0[1] += v.0[1];
                acc.0[2] += v.0[2];
                acc.0[3] += v.0[3];
                s += 1;
            }
            // SAFETY: the host checks c.len() == mn and parts.len() ≥ splits·mn; e0 + 3 < mn
            // because mn % 4 == 0 and e0 < mn, and quad q is written by thread q only. `out`
            // comes from a device allocation (≥ 256-byte aligned) and e0 is a multiple of 4,
            // so the F32x4 store is 16-byte aligned.
            unsafe { *(out.add(e0) as *mut F32x4) = acc };
        } else {
            let mut e = e0;
            while e < e0 + 4 && e < mn {
                let mut acc = 0.0f32;
                let mut s = 0usize;
                while s < splits as usize {
                    acc += parts[s * mn + e];
                    s += 1;
                }
                // SAFETY: e < mn = c.len() (host check); elements e0..e0+4 belong to thread q only.
                unsafe { *out.add(e) = acc };
                e += 1;
            }
        }
    }
}

/// The kernels of this crate.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Kind {
    Naive,
    Tiled,
    Blocked,
    Blocked2,
    Blocked2Lb,
    Blocked2Sk,
    Blocked2LbSk,
    Pipe,
    Pipe64,
    PipeAuto,
}

const KINDS: [Kind; 10] = [Kind::Naive, Kind::Tiled, Kind::Blocked, Kind::Blocked2, Kind::Blocked2Lb, Kind::Blocked2Sk, Kind::Blocked2LbSk, Kind::Pipe, Kind::Pipe64, Kind::PipeAuto];

impl Kind {
    fn name(self) -> &'static str {
        match self {
            Kind::Naive => "oxide-naive",
            Kind::Tiled => "oxide-tiled",
            Kind::Blocked => "oxide-blocked",
            Kind::Blocked2 => "oxide-blocked2",
            Kind::Blocked2Lb => "oxide-blocked2-lb",
            Kind::Blocked2Sk => "oxide-blocked2-sk",
            Kind::Blocked2LbSk => "oxide-blocked2-lb-sk",
            Kind::Pipe => "oxide-pipe",
            Kind::Pipe64 => "oxide-pipe64",
            Kind::PipeAuto => "oxide-pipe-auto",
        }
    }
}

/// The device, its stream, this binary's kernels and the split-K scratch buffer (kept and
/// grown like rust-cuda's `Ops::scratch`, so timed runs do not allocate).
struct Gpu {
    stream: Arc<Stream>,
    module: kernels::LoadedModule,
    multiprocessors: usize,
    scratch: Option<DeviceBuffer<f32>>,
    _ctx: Arc<CudaContext>,
}

impl Gpu {
    fn new() -> Result<Self, Box<dyn std::error::Error>> {
        let ctx = CudaContext::new(0)?;
        let stream = ctx.default_stream();
        // At this cuda-oxide commit `load` is safe: it reads the bundle that cuda-oxide
        // embedded for the `kernels` module of this very binary.
        let module = kernels::load(&ctx)?;
        let multiprocessors = ctx.multiprocessor_count()? as usize;
        Ok(Self { stream, module, multiprocessors, scratch: None, _ctx: ctx })
    }

    /// Number of K splits, chosen exactly as rust-cuda's `Ops::gemm_splits` for an f32
    /// product (128 × 128 tiles, BK 8, two resident blocks per SM, its f32 cost constants),
    /// so both sides split the same products the same way.
    fn splits(&self, m: usize, n: usize, k: usize) -> usize {
        self.splits_for(m, n, k, BM, 2)
    }

    /// [`Gpu::splits`] for square `tile × tile` blocks of which `per_sm` fit on one SM.
    fn splits_for(&self, m: usize, n: usize, k: usize, tile: usize, per_sm: usize) -> usize {
        let (launch, floats_per_unit) = (6, 136_000);
        let tiles = m.div_ceil(tile) * n.div_ceil(tile);
        let resident = per_sm * self.multiprocessors;
        if k < 512 || tiles >= resident {
            return 1;
        }
        let floats = m * n;
        let mut best = (usize::MAX, 1);
        for wanted in 1..=k / 256 {
            let chunk = k.div_ceil(wanted).next_multiple_of(BK);
            let splits = k.div_ceil(chunk);
            let waves = (tiles * splits).div_ceil(resident);
            let reduce = if splits > 1 { launch + (splits + 1) * floats / floats_per_unit } else { 0 };
            let cost = waves * chunk + reduce;
            if cost < best.0 {
                best = (cost, splits);
            }
        }
        best.1
    }

    fn synchronize(&self) -> Result<(), Box<dyn std::error::Error>> {
        Ok(self.stream.synchronize()?)
    }

    /// Which kernel `oxide-pipe-auto` runs: 64 × 64 tiles while 128 × 128 tiles would give
    /// fewer than a quarter as many blocks as there are SMs, else 128 × 128. The threshold is
    /// empirical (L40S, square products): 64 × 64 was 2.0× faster at N = 256 (4 big tiles)
    /// and 1.6× at 512 (16), but 1.16× slower at 1024 (64), where `pipe` splits K in 4.
    fn auto_kind(&self, m: usize, n: usize) -> Kind {
        if 4 * m.div_ceil(BM) * n.div_ceil(BN) < self.multiprocessors { Kind::Pipe64 } else { Kind::Pipe }
    }

    /// K splits of `matmul_pipe64`: the same cost model on 64 × 64 tiles, `PIPE64_PER_SM`
    /// resident blocks per SM.
    fn splits64(&self, m: usize, n: usize, k: usize) -> usize {
        self.splits_for(m, n, k, SMALL, PIPE64_PER_SM)
    }

    /// Launches `kind` for `C = A · B` (no synchronisation).
    fn launch(&mut self, kind: Kind, (m, n, k): (usize, usize, usize), a: &DeviceBuffer<f32>, b: &DeviceBuffer<f32>, c: &mut DeviceBuffer<f32>) -> Result<(), Box<dyn std::error::Error>> {
        assert!(a.len() >= m * k && b.len() >= k * n && c.len() == m * n, "buffers do not match {m}×{k}·{k}×{n}");
        assert!(m < 1 << 24 && n < 1 << 24 && k < 1 << 24, "dimension too large for u32 indices");
        let (module, stream) = (&self.module, self.stream.as_ref());
        let t = TILE as u32;
        let cfg = LaunchConfig { grid_dim: ((n as u32).div_ceil(t), (m as u32).div_ceil(t), 1), block_dim: (t, t, 1), shared_mem_bytes: 0 };
        let blocked = |z: usize| LaunchConfig { grid_dim: ((n as u32).div_ceil(BN as u32), (m as u32).div_ceil(BM as u32), z as u32), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        let (m32, n32, k32) = (m as u32, n as u32, k as u32);
        match kind {
            // SAFETY: a 2-D launch whose x extent covers n columns and y extent covers m rows,
            // as both kernels expect; `c` is bound with row width n and holds m·n elements, A and
            // B hold m·k and k·n elements (asserted above), so every access stays in bounds
            // (the kernels also bounds-check their slices). The tiled kernel's static shared
            // memory (2 KiB) needs no dynamic bytes, and its block is exactly TILE × TILE.
            Kind::Naive => unsafe { module.matmul_naive(stream, cfg, m32, n32, k32, a, b, cuda_host::RowWidth::new(c, n32)) }?,
            // SAFETY: as above.
            Kind::Tiled => unsafe { module.matmul_tiled(stream, cfg, m32, n32, k32, a, b, cuda_host::RowWidth::new(c, n32)) }?,
            // SAFETY: 256 × 1 × 1 threads (the kernel's tid / 16, tid % 16 mapping needs exactly
            // that) and a grid covering n columns and m rows in 128 × 128 tiles; A, B and C
            // hold m·k, k·n and m·n elements (asserted above), which the kernel's unchecked
            // reads and writes rely on. Static shared memory only (8 KiB).
            Kind::Blocked => unsafe { module.matmul_blocked(stream, blocked(1), m32, n32, k32, a, b, c) }?,
            // SAFETY: as for Blocked, with gridDim.z = 1 and kchunk = k (one slice: C itself);
            // static shared memory only (16 KiB); 256 threads respect launch_bounds(256).
            Kind::Blocked2 => unsafe { module.matmul_blocked2(stream, blocked(1), m32, n32, k32, k32, a, b, c) }?,
            // SAFETY: as for Blocked2.
            Kind::Blocked2Lb => unsafe { module.matmul_blocked2_lb(stream, blocked(1), m32, n32, k32, k32, a, b, c) }?,
            Kind::PipeAuto => {
                let kind = self.auto_kind(m, n);
                return self.launch(kind, (m, n, k), a, b, c);
            }
            Kind::Blocked2Sk | Kind::Blocked2LbSk | Kind::Pipe | Kind::Pipe64 => {
                // the pipelines copy 16-byte quads: rows of A and B must be multiples of 4
                // floats; otherwise they fall back to blocked2-lb-sk
                let quads = k.is_multiple_of(4) && n.is_multiple_of(4);
                let kind = if matches!(kind, Kind::Pipe | Kind::Pipe64) && !quads { Kind::Blocked2LbSk } else { kind };
                let lb = kind == Kind::Blocked2LbSk;
                let pipe = kind == Kind::Pipe;
                let small = kind == Kind::Pipe64;
                let splits = if small { self.splits64(m, n, k) } else { self.splits(m, n, k) };
                let grid64 = |z: usize| LaunchConfig { grid_dim: ((n as u32).div_ceil(SMALL as u32), (m as u32).div_ceil(SMALL as u32), z as u32), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
                if splits == 1 {
                    // SAFETY: as for Blocked2 (the pipe kernel has the same launch, buffer and
                    // launch_bounds contract, plus k % 4 == n % 4 == 0, checked above).
                    return Ok(if small {
                        // SAFETY: as for Pipe, on 64 × 64 tiles: 256 threads, a grid covering n
                        // columns and m rows in 64-wide tiles, k % 4 == n % 4 == 0 (checked).
                        unsafe { module.matmul_pipe64(stream, grid64(1), m32, n32, k32, k32, a, b, c) }?
                    } else if pipe {
                        unsafe { module.matmul_pipe(stream, blocked(1), m32, n32, k32, k32, a, b, c) }?
                    } else if lb {
                        unsafe { module.matmul_blocked2_lb(stream, blocked(1), m32, n32, k32, k32, a, b, c) }?
                    } else {
                        unsafe { module.matmul_blocked2(stream, blocked(1), m32, n32, k32, k32, a, b, c) }?
                    });
                }
                let chunk = k.div_ceil(splits).next_multiple_of(BK);
                let mn = m * n;
                if self.scratch.as_ref().is_none_or(|s| s.len() < splits * mn) {
                    self.scratch = None; // free the old one first
                    self.scratch = Some(DeviceBuffer::<f32>::zeroed(&self.stream, splits * mn)?);
                }
                let parts = self.scratch.as_mut().expect("allocated");
                let (module, stream) = (&self.module, self.stream.as_ref());
                // SAFETY: as for Blocked2, with gridDim.z = splits and kchunk = chunk: every
                // z < splits has kbegin = z·chunk < k (chunk = ceil(k / splits) rounded up to
                // BK, so (splits − 1)·chunk < k), and `parts` holds ≥ splits · m · n elements,
                // the kernel's out0 + row·n + col bound.
                unsafe {
                    if small {
                        module.matmul_pipe64(stream, grid64(splits), m32, n32, k32, chunk as u32, a, b, &mut *parts)?
                    } else if pipe {
                        module.matmul_pipe(stream, blocked(splits), m32, n32, k32, chunk as u32, a, b, &mut *parts)?
                    } else if lb {
                        module.matmul_blocked2_lb(stream, blocked(splits), m32, n32, k32, chunk as u32, a, b, &mut *parts)?
                    } else {
                        module.matmul_blocked2(stream, blocked(splits), m32, n32, k32, chunk as u32, a, b, &mut *parts)?
                    }
                }
                let threads = mn.div_ceil(4);
                let cfg = LaunchConfig { grid_dim: (threads.div_ceil(256) as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
                // SAFETY: a 1-D launch of ≥ ceil(mn / 4) threads as the kernel expects; `parts`
                // holds ≥ splits·mn elements and `c` exactly mn (asserted above).
                unsafe { module.split_reduce(stream, cfg, mn as u32, splits as u32, &*parts, c) }?;
            }
        }
        Ok(())
    }
}

/// Uniform values in [-1, 1) from a fixed LCG (same generator as rust-cuda's gemm_bench).
fn random(len: usize, seed: &mut u64) -> Vec<f32> {
    (0..len)
        .map(|_| {
            *seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
            (*seed >> 40) as f32 / (1u64 << 23) as f32 - 1.0
        })
        .collect()
}

/// The CPU product in f64.
fn cpu_product(m: usize, n: usize, k: usize, a: &[f32], b: &[f32]) -> Vec<f64> {
    let mut c = vec![0.0f64; m * n];
    for r in 0..m {
        let row = &mut c[r * n..(r + 1) * n];
        for i in 0..k {
            let x = a[r * k + i] as f64;
            for (out, &y) in row.iter_mut().zip(&b[i * n..(i + 1) * n]) {
                *out += x * y as f64;
            }
        }
    }
    c
}

/// Relative errors of `got` against `want`: (‖got − want‖_F / ‖want‖_F,
/// max |got − want| / max |want|).
fn relative_errors(got: &[f32], want: &[f64]) -> (f64, f64) {
    let (mut diff2, mut norm2, mut max_diff, mut max_abs) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
    for (&g, &w) in got.iter().zip(want) {
        let d = (g as f64 - w).abs();
        diff2 += d * d;
        norm2 += w * w;
        max_diff = max_diff.max(if d.is_nan() { f64::INFINITY } else { d });
        max_abs = max_abs.max(w.abs());
    }
    ((diff2 / norm2).sqrt(), max_diff / max_abs)
}

/// The shapes of the correctness check (m, n, k): square 64, 256, 512, 128×256 · 256×64, and
/// 100×37 · 37×130, where no dimension is a multiple of a tile (16, 128) or of the step (8).
const CHECK_SHAPES: [(usize, usize, usize); 5] = [(64, 64, 64), (256, 256, 256), (512, 512, 512), (128, 64, 256), (100, 130, 37)];

/// Tolerance of the check (both relative errors).
const CHECK_TOLERANCE: f64 = 1e-4;

/// Runs all kernels on [`CHECK_SHAPES`] and returns whether all errors are below
/// [`CHECK_TOLERANCE`].
fn check() -> Result<bool, Box<dyn std::error::Error>> {
    let mut gpu = Gpu::new()?;
    let stream = gpu.stream.clone();
    let mut seed = 7u64;
    let mut ok = true;
    println!("kernel\tm×k · k×n\tfrobenius_rel\tmax_rel\tresult");
    for (m, n, k) in CHECK_SHAPES {
        let a = random(m * k, &mut seed);
        let b = random(k * n, &mut seed);
        let want = cpu_product(m, n, k, &a, &b);
        let a_dev = DeviceBuffer::from_host(&stream, &a)?;
        let b_dev = DeviceBuffer::from_host(&stream, &b)?;
        for kind in KINDS {
            // NaN-filled output: a kernel that skips an element cannot pass by accident.
            let mut c_dev = DeviceBuffer::from_host(&stream, &vec![f32::NAN; m * n])?;
            gpu.launch(kind, (m, n, k), &a_dev, &b_dev, &mut c_dev)?;
            let got = c_dev.to_host_vec(&stream)?;
            let (fro, max) = relative_errors(&got, &want);
            let pass = fro < CHECK_TOLERANCE && max < CHECK_TOLERANCE;
            ok &= pass;
            println!("{}\t{m}×{k} · {k}×{n}\t{fro:.3e}\t{max:.3e}\t{}", kind.name(), if pass { "ok" } else { "FAIL" });
        }
    }
    Ok(ok)
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(|x, y| x.total_cmp(y));
    let h = v.len() / 2;
    if v.len() % 2 == 1 { v[h] } else { (v[h - 1] + v[h]) / 2.0 }
}

/// Repetitions per measurement, unless one run is slow (see [`reps_for`]).
const REPS: usize = 20;

/// 20 repetitions, fewer (at least 3) when 20 runs of `ms` would take over 60 s.
fn reps_for(ms: f64) -> usize {
    if ms * REPS as f64 <= 60_000.0 { REPS } else { ((60_000.0 / ms) as usize).max(3) }
}

/// Times all kernels on square `N × N` products. Prints one tab-separated row per kernel:
/// kernel time (launch → synchronise, host clock), host → device copy of A and B,
/// device → host copy of C (pageable memory), all medians in ms.
fn bench(sizes: &[usize]) -> Result<(), Box<dyn std::error::Error>> {
    let mut gpu = Gpu::new()?;
    let stream = gpu.stream.clone();
    println!("impl\tN\treps\tkernel_ms\th2d_ms\td2h_ms\tgflops\tsplit_k");
    for &n in sizes {
        let mut seed = n as u64;
        let a = random(n * n, &mut seed);
        let b = random(n * n, &mut seed);
        let mut a_dev = DeviceBuffer::<f32>::zeroed(&stream, n * n)?;
        let mut b_dev = DeviceBuffer::<f32>::zeroed(&stream, n * n)?;
        let mut c_dev = DeviceBuffer::<f32>::zeroed(&stream, n * n)?;
        let mut c_host = vec![0.0f32; n * n];
        // copies: one warm-up, then REPS timed (copy_from_host/copy_to_host are synchronous)
        let time_copy = |f: &mut dyn FnMut() -> Result<(), Box<dyn std::error::Error>>| -> Result<f64, Box<dyn std::error::Error>> {
            f()?;
            let mut t = Vec::with_capacity(REPS);
            for _ in 0..REPS {
                let s = Instant::now();
                f()?;
                stream.synchronize()?;
                t.push(s.elapsed().as_secs_f64() * 1e3);
            }
            Ok(median(t))
        };
        let h2d = time_copy(&mut || {
            a_dev.copy_from_host(&stream, &a)?;
            b_dev.copy_from_host(&stream, &b)?;
            Ok(())
        })?;
        let d2h = time_copy(&mut || Ok(c_dev.copy_to_host(&stream, &mut c_host)?))?;
        for kind in KINDS {
            let mut once = || -> Result<f64, Box<dyn std::error::Error>> {
                let s = Instant::now();
                gpu.launch(kind, (n, n, n), &a_dev, &b_dev, &mut c_dev)?;
                gpu.synchronize()?;
                Ok(s.elapsed().as_secs_f64() * 1e3)
            };
            let warm = once()?;
            once()?;
            let reps = reps_for(warm);
            let t = (0..reps).map(|_| once()).collect::<Result<Vec<_>, _>>()?;
            let ms = median(t);
            let gflops = 2.0 * (n as f64).powi(3) / (ms * 1e-3) / 1e9;
            let splits = match kind {
                Kind::Blocked2Sk | Kind::Blocked2LbSk | Kind::Pipe => gpu.splits(n, n, n),
                Kind::Pipe64 => gpu.splits64(n, n, n),
                Kind::PipeAuto if gpu.auto_kind(n, n) == Kind::Pipe64 => gpu.splits64(n, n, n),
                Kind::PipeAuto => gpu.splits(n, n, n),
                _ => 1,
            };
            println!("{}\t{n}\t{reps}\t{ms:.4}\t{h2d:.4}\t{d2h:.4}\t{gflops:.1}\t{splits}", kind.name());
        }
    }
    Ok(())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("check") | None => {
            if !check()? {
                eprintln!("FAILED: an error is ≥ {CHECK_TOLERANCE:e}");
                std::process::exit(1);
            }
            println!("PASSED");
        }
        Some("bench") => {
            let sizes: Vec<usize> = if args.len() > 1 { args[1..].iter().map(|s| s.parse()).collect::<Result<_, _>>()? } else { vec![256, 512, 1024, 2048, 4096, 8192] };
            bench(&sizes)?;
        }
        Some("dump") if args.len() == 4 => {
            // dump N KIND FILE: C = A·B for the bench's N × N inputs, raw little-endian f32
            let n: usize = args[1].parse()?;
            let kind = KINDS.into_iter().find(|k| k.name() == args[2]).ok_or("unknown kernel name")?;
            let mut gpu = Gpu::new()?;
            let stream = gpu.stream.clone();
            let mut seed = n as u64;
            let (a, b) = (random(n * n, &mut seed), random(n * n, &mut seed));
            let (a_dev, b_dev) = (DeviceBuffer::from_host(&stream, &a)?, DeviceBuffer::from_host(&stream, &b)?);
            let mut c_dev = DeviceBuffer::<f32>::zeroed(&stream, n * n)?;
            gpu.launch(kind, (n, n, n), &a_dev, &b_dev, &mut c_dev)?;
            let c = c_dev.to_host_vec(&stream)?;
            std::fs::write(&args[3], c.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>())?;
        }
        Some(other) => return Err(format!("unknown command {other:?} (check | bench [N ...] | dump N KERNEL FILE)").into()),
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    #[test]
    fn kernels_match_the_cpu_product() {
        assert!(super::check().expect("GPU run failed"), "relative error ≥ 1e-4");
    }
}
