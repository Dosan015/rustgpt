// Tensor-core GEMM whose operands are already bf16 in global memory (compiled after
// gemm_bf16.cu, whose helpers it uses): C[b] = alpha · op(A[b]) · op(B[b]) + beta · C[b],
// row-major, split-K through blockIdx.z, f32 sums. The tiles are copied to shared memory
// with cp.async (no registers, no conversion) in a 3-stage pipeline, so the loads of the
// next two K steps are in flight while the tensor cores work on the current one.
//
// Tiles of 128×128 outputs per block of 256 threads (8 warps of 64×32), K in steps of 32,
// the same warp layout and mma.sync m16n8k16 fragments as gemm_bf16.cu: an output's K
// products are added in a fixed order, so results do not depend on the grid.
//
// Operands are copied in 16-byte chunks (8 bf16), so the contiguous dimension of A and B as
// stored, their leading dimensions and batch strides must be multiples of 8 (ops.rs checks
// it); a chunk is either inside the matrix or zero-filled. Shared tiles have no padding:
// 16-byte chunks are XOR-swizzled so that the 8 rows read by one ldmatrix phase and the
// chunks written by 8 threads fall in different banks.
//   k-major tile  [128 rows][32 k]  (A, Bᵀ):  chunk c of row r at c ^ ((r >> 1) & 3)
//   mn-major tile [32 k][128 cols] (Aᵀ, B):   chunk c of row r at c ^ (r & 7)
//
// Grouped products for a mixture of experts (GROUPED, with the table `groups`; one split):
//   1, rows: block y computes the tile of rows groups[3y + 1] .. groups[3y + 2] (exclusive) of A
//      and C with expert groups[3y]'s matrix B + groups[3y] · sb; rows are global (A, C and the
//      epilogue matrices are not offset), so a tile never crosses into another expert's rows.
//   2, K: batch z sums over the rows groups[z] .. groups[z + 1] of A and B (K-major as stored,
//      sa = sb = 0) into C + z · sc, or into cptrs[z] when cptrs is not null (each expert's own
//      gradient buffer; sc = 0): every expert's weight gradient in one launch.
// Each tile adds its K products in the order of the ungrouped kernel on the same rows.
//
// C (and the epilogue's e2) may be bf16: flags bit 0 (C) and bit 1 (e2), then the pointers
// are u16*; bit 2: the SwiGLU inputs e0/e1 are bf16. Epilogue kinds as in common.cu; a bf16
// C needs beta 0 and one split.

#define CP_STAGES 3
#define CP_TILE 4096  // halves per operand tile (128 × 32)

__device__ __forceinline__ void cp_async16(u32 dst, const void* src, bool valid) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(dst), "l"(src), "r"(valid ? 16 : 0));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;"); }
template <int N>
__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;" ::"n"(N)); }

__device__ __forceinline__ u16 to_bf16(float x) {
    u16 r;
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(r) : "f"(x));
    return r;
}
__device__ __forceinline__ float from_bf16(u16 x) { return __uint_as_float((u32)x << 16); }

// half offset of logical (row, chunk) in a k-major / mn-major tile
__device__ __forceinline__ int kmaj(int row, int chunk) { return row * 32 + ((chunk ^ ((row >> 1) & 3)) << 3); }
__device__ __forceinline__ int mnmaj(int row, int chunk) { return row * 128 + ((chunk ^ (row & 7)) << 3); }

// Stores four outputs (i a multiple of 4 when vec) as f32 or bf16.
__device__ __forceinline__ void store4(void* C, bool bf, long long i, float4 v) {
    if (bf) {
        u32 lo = pack_bf16(v.x, v.y), hi = pack_bf16(v.z, v.w);
        *reinterpret_cast<uint2*>(reinterpret_cast<u16*>(C) + i) = make_uint2(lo, hi);
    } else {
        *reinterpret_cast<float4*>(reinterpret_cast<float*>(C) + i) = v;
    }
}
__device__ __forceinline__ void store1(void* C, bool bf, long long i, float v) {
    if (bf) reinterpret_cast<u16*>(C)[i] = to_bf16(v);
    else reinterpret_cast<float*>(C)[i] = v;
}

// Four (one) elements of an epilogue input, f32 or bf16.
__device__ __forceinline__ float4 in4(const float* p, bool bf, long long i) {
    if (!bf) return *reinterpret_cast<const float4*>(p + i);
    uint2 v = *reinterpret_cast<const uint2*>(reinterpret_cast<const u16*>(p) + i);
    return make_float4(__uint_as_float(v.x << 16), __uint_as_float(v.x & 0xffff0000u), __uint_as_float(v.y << 16),
                       __uint_as_float(v.y & 0xffff0000u));
}
__device__ __forceinline__ float in1(const float* p, bool bf, long long i) { return bf ? from_bf16(reinterpret_cast<const u16*>(p)[i]) : p[i]; }

// The epilogue of common.cu for four elements, with bf16 outputs and SwiGLU inputs allowed.
__device__ __forceinline__ void epilogue_cp4(void* C, bool cbf, void* E2, bool ebf, bool ibf, long long i, float4 v, float beta, int ep,
                                             const float* __restrict__ e0, const float* __restrict__ e1, float p, float keep_scale,
                                             u64 seed) {
    switch (ep) {
        case 1: {
            float4 x = *reinterpret_cast<const float4*>(e0 + i);
            if (p > 0.0f) {
                v.x = dropped(seed, p, (u64)i) ? 0.0f : v.x * keep_scale;
                v.y = dropped(seed, p, (u64)i + 1) ? 0.0f : v.y * keep_scale;
                v.z = dropped(seed, p, (u64)i + 2) ? 0.0f : v.z * keep_scale;
                v.w = dropped(seed, p, (u64)i + 3) ? 0.0f : v.w * keep_scale;
            }
            store4(C, cbf, i, make_float4(__fadd_rn(x.x, v.x), __fadd_rn(x.y, v.y), __fadd_rn(x.z, v.z), __fadd_rn(x.w, v.w)));
            break;
        }
        case 2: {
            float4 g = in4(e0, ibf, i);
            store4(C, cbf, i, v);
            store4(E2, ebf, i, make_float4(swiglu(g.x, v.x), swiglu(g.y, v.y), swiglu(g.z, v.z), swiglu(g.w, v.w)));
            break;
        }
        case 3: {
            float4 g = in4(e0, ibf, i), u = in4(e1, ibf, i);
            float4 dg, du;
            swiglu_backward(g.x, u.x, v.x, dg.x, du.x);
            swiglu_backward(g.y, u.y, v.y, dg.y, du.y);
            swiglu_backward(g.z, u.z, v.z, dg.z, du.z);
            swiglu_backward(g.w, u.w, v.w, dg.w, du.w);
            store4(C, cbf, i, dg);
            store4(E2, ebf, i, du);
            break;
        }
        default:
            if (beta != 0.0f) {  // f32 C only (ops.rs)
                float4 c = *reinterpret_cast<const float4*>(reinterpret_cast<float*>(C) + i);
                v = make_float4(v.x + beta * c.x, v.y + beta * c.y, v.z + beta * c.z, v.w + beta * c.w);
            }
            store4(C, cbf, i, v);
    }
}

__device__ __forceinline__ void epilogue_cp1(void* C, bool cbf, void* E2, bool ebf, bool ibf, long long i, float v, float beta, int ep,
                                             const float* __restrict__ e0, const float* __restrict__ e1, float p, float keep_scale,
                                             u64 seed) {
    switch (ep) {
        case 1: {
            float y = p > 0.0f ? (dropped(seed, p, (u64)i) ? 0.0f : v * keep_scale) : v;
            store1(C, cbf, i, __fadd_rn(e0[i], y));
            break;
        }
        case 2:
            store1(C, cbf, i, v);
            store1(E2, ebf, i, swiglu(in1(e0, ibf, i), v));
            break;
        case 3: {
            float dg, du;
            swiglu_backward(in1(e0, ibf, i), in1(e1, ibf, i), v, dg, du);
            store1(C, cbf, i, dg);
            store1(E2, ebf, i, du);
            break;
        }
        default:
            store1(C, cbf, i, beta == 0.0f ? v : v + beta * reinterpret_cast<float*>(C)[i]);
    }
}

// The staged epilogue of the cp.async kernels (this one and gemm_fp8.cu): the warp tiles' sums
// `acc` times `scale` go through shared memory in two halves of 64 rows, then every thread
// writes four columns with the fused epilogue `ep` (RoPE needs the element half a head away,
// which the staged row has).
__device__ __forceinline__ void cp_epilogue(const float (&acc)[4][4][4], float scale, u16* smem, int m0, int n0, int M, int N, void* C,
                                            int ldc, long long cbase, bool cbf, bool ebf, bool ibf, float beta, int ep,
                                            const float* __restrict__ e0, const float* __restrict__ e1, void* e2, float p,
                                            float keep_scale, u64 seed, int rope_t, int rope_half, int rope_cols) {
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int wm = warp >> 2, wn = warp & 3;
    float* out = reinterpret_cast<float*>(smem);
    const int g = lane >> 2, t = lane & 3;
    const int esize = cbf ? 2 : 4;
    const bool vec = (ldc & 3) == 0 && (((unsigned long long)C + cbase * esize) & (4 * esize - 1)) == 0 && aligned16(e0) &&
                     aligned16(e1) && ((unsigned long long)e2 & 15) == 0;
#pragma unroll
    for (int half = 0; half < 2; half++) {
        __syncthreads();
        if (wm == half) {
#pragma unroll
            for (int mi = 0; mi < 4; mi++)
#pragma unroll
                for (int h = 0; h < 2; h++)
#pragma unroll
                    for (int ni = 0; ni < 4; ni++) {
                        int row = mi * 16 + g + h * 8, col = wn * 32 + ni * 8 + 2 * t;
                        *reinterpret_cast<float2*>(&out[row * OUT_ROW + col]) =
                            make_float2(scale * acc[mi][ni][2 * h], scale * acc[mi][ni][2 * h + 1]);
                    }
        }
        __syncthreads();
#pragma unroll
        for (int it = 0; it < 8; it++) {
            int idx = tid + it * 256, row = idx >> 5, col = (idx & 31) * 4;
            int gm = m0 + half * 64 + row, gn = n0 + col;
            if (gm >= M || gn >= N) continue;
            float4 v = *reinterpret_cast<const float4*>(&out[row * OUT_ROW + col]);
            long long at = cbase + (long long)gm * ldc + gn;
            int kind = ep == 4 ? 0 : ep;
            if (ep == 4 && gn < rope_cols) {  // RoPE: heads lie inside the tile (128 % head size = 0, ops.rs)
                int j = gn % (2 * rope_half), pos = gm % rope_t;
                bool first = j < rope_half;
                float4 pv = *reinterpret_cast<const float4*>(&out[row * OUT_ROW + col + (first ? rope_half : -rope_half)]);
                const float* cs = e0 + (long long)pos * rope_half + (first ? j : j - rope_half);
                const float* sn = e1 + (long long)pos * rope_half + (first ? j : j - rope_half);
                v = make_float4(rope_one(v.x, pv.x, cs[0], sn[0], first), rope_one(v.y, pv.y, cs[1], sn[1], first),
                                rope_one(v.z, pv.z, cs[2], sn[2], first), rope_one(v.w, pv.w, cs[3], sn[3], first));
            }
            if (vec && gn + 3 < N) {
                epilogue_cp4(C, cbf, e2, ebf, ibf, at, v, beta, kind, e0, e1, p, keep_scale, seed);
            } else {
                float w[4] = {v.x, v.y, v.z, v.w};
                for (int e = 0; e < 4 && gn + e < N; e++) epilogue_cp1(C, cbf, e2, ebf, ibf, at + e, w[e], beta, kind, e0, e1, p, keep_scale, seed);
            }
        }
    }
}

template <bool TA, bool TB, int GROUPED>
__device__ __forceinline__ void gemm_cp_tile(int M, int N, int K, const u16* __restrict__ A, int lda, const u16* __restrict__ B,
                                             int ldb, void* C, int ldc, long long sa, long long sb, long long sc, float alpha,
                                             float beta, int splits, int kchunk, int flags, int ep, const float* __restrict__ e0,
                                             const float* __restrict__ e1, void* e2, float p, float keep_scale, u64 seed, int rope_t,
                                             int rope_half, int rope_cols, const int* __restrict__ groups) {
    __shared__ __align__(128) u16 smem[CP_STAGES * 2 * CP_TILE];  // 48 KiB

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int wm = warp >> 2, wn = warp & 3;
    const int z = blockIdx.z;
    const int batch = z / splits, split = z % splits;
    int m0 = blockIdx.y * TBM;
    const int n0 = blockIdx.x * TBN;
    int kbegin = split * kchunk;
    int kend = min(K, kbegin + kchunk);
    const bool cbf = flags & 1, ebf = flags & 2, ibf = flags & 4;
    if (GROUPED == 1) {
        const int* tile = groups + 3 * blockIdx.y;
        if (tile[2] <= tile[1]) return;  // an unused tile (the grid has room for the most tiles)
        B += tile[0] * sb;
        m0 = tile[1];
        M = tile[2];
    } else if (GROUPED == 2) {
        kbegin = groups[z];
        kend = groups[z + 1];
    }
    A += batch * sa;
    if (GROUPED != 1) B += batch * sb;
    const long long cbase = GROUPED == 1 ? 0 : (long long)z * sc;

    float acc[4][4][4];
#pragma unroll
    for (int i = 0; i < 4; i++)
#pragma unroll
        for (int j = 0; j < 4; j++)
#pragma unroll
            for (int e = 0; e < 4; e++) acc[i][j][e] = 0.0f;

    const u32 sbase = smem_addr(smem);
    // 512 chunks per operand tile: 2 per thread
    auto load = [&](int stage, int k0) {
        const u32 as = sbase + 2 * (stage * 2 * CP_TILE), bs = as + 2 * CP_TILE;
#pragma unroll
        for (int i = 0; i < 2; i++) {
            int e = tid + i * 256;
            if (TA) {  // stored [K][M]: rows k, chunks along m
                int row = e >> 4, c = e & 15, gk = k0 + row, gm = m0 + c * 8;
                bool ok = gk < kend && gm < M;
                cp_async16(as + 2 * mnmaj(row, c), ok ? A + (long long)gk * lda + gm : A, ok);
            } else {  // stored [M][K]
                int row = e >> 2, c = e & 3, gm = m0 + row, gk = k0 + c * 8;
                bool ok = gm < M && gk < kend;
                cp_async16(as + 2 * kmaj(row, c), ok ? A + (long long)gm * lda + gk : A, ok);
            }
            if (TB) {  // stored [N][K]
                int row = e >> 2, c = e & 3, gn = n0 + row, gk = k0 + c * 8;
                bool ok = gn < N && gk < kend;
                cp_async16(bs + 2 * kmaj(row, c), ok ? B + (long long)gn * ldb + gk : B, ok);
            } else {  // stored [K][N]
                int row = e >> 4, c = e & 15, gk = k0 + row, gn = n0 + c * 8;
                bool ok = gk < kend && gn < N;
                cp_async16(bs + 2 * mnmaj(row, c), ok ? B + (long long)gk * ldb + gn : B, ok);
            }
        }
    };

    const int q = lane >> 3, r = lane & 7;
    const int ktiles = kbegin < kend ? (kend - kbegin + TBK - 1) / TBK : 0;
#pragma unroll
    for (int s = 0; s < CP_STAGES - 1; s++) {
        if (s < ktiles) load(s, kbegin + s * TBK);
        cp_commit();
    }
    for (int kt = 0; kt < ktiles; kt++) {
        cp_wait<CP_STAGES - 2>();
        __syncthreads();  // tile kt is visible; every warp is done with tile kt - 1
        if (kt + CP_STAGES - 1 < ktiles) load((kt + CP_STAGES - 1) % CP_STAGES, kbegin + (kt + CP_STAGES - 1) * TBK);
        cp_commit();
        const int stage = kt % CP_STAGES;
        const u32 abase = sbase + 2 * (stage * 2 * CP_TILE), bbase = abase + 2 * CP_TILE;
#pragma unroll
        for (int ks = 0; ks < TBK; ks += 16) {
            u32 af[4][4], bf[4][2];
#pragma unroll
            for (int mi = 0; mi < 4; mi++) {
                // matrices: 0 rows 0-7 k 0-7, 1 rows 8-15 k 0-7, 2 rows 0-7 k 8-15, 3 rows 8-15 k 8-15
                int m = wm * 64 + mi * 16 + (q & 1) * 8;
                int k = ks + (q >> 1) * 8;
                if (TA) ldsm_x4_t(abase + 2 * mnmaj(k + r, m >> 3), af[mi][0], af[mi][1], af[mi][2], af[mi][3]);
                else ldsm_x4(abase + 2 * kmaj(m + r, k >> 3), af[mi][0], af[mi][1], af[mi][2], af[mi][3]);
            }
#pragma unroll
            for (int nj = 0; nj < 2; nj++) {
                // matrices: 0 n 0-7 k 0-7, 1 n 0-7 k 8-15, 2 n 8-15 k 0-7, 3 n 8-15 k 8-15
                int n = wn * 32 + nj * 16 + (q >> 1) * 8;
                int k = ks + (q & 1) * 8;
                if (TB) ldsm_x4(bbase + 2 * kmaj(n + r, k >> 3), bf[2 * nj][0], bf[2 * nj][1], bf[2 * nj + 1][0], bf[2 * nj + 1][1]);
                else ldsm_x4_t(bbase + 2 * mnmaj(k + r, n >> 3), bf[2 * nj][0], bf[2 * nj][1], bf[2 * nj + 1][0], bf[2 * nj + 1][1]);
            }
#pragma unroll
            for (int mi = 0; mi < 4; mi++)
#pragma unroll
                for (int ni = 0; ni < 4; ni++) mma_bf16(acc[mi][ni], af[mi], bf[ni][0], bf[ni][1]);
        }
    }
    cp_wait<0>();

    // Epilogue as gemm_bf16.cu: two halves of 64 rows staged through shared memory.
    cp_epilogue(acc, alpha, smem, m0, n0, M, N, C, ldc, cbase, cbf, ebf, ibf, beta, ep, e0, e1, e2, p, keep_scale, seed, rope_t, rope_half, rope_cols);
}

#define GEMM_CP_ENTRY(name, ta, tb)                                                                                             \
    extern "C" __global__ void __launch_bounds__(256, 2)                                                                         \
        name(int M, int N, int K, const u16* A, int lda, const u16* B, int ldb, void* C, int ldc, long long sa, long long sb,     \
             long long sc, float alpha, float beta, int splits, int kchunk, int flags, int ep, const float* e0, const float* e1, \
             void* e2, float p, float keep_scale, u64 seed, int rope_t, int rope_half, int rope_cols) {                          \
        gemm_cp_tile<ta, tb, 0>(M, N, K, A, lda, B, ldb, C, ldc, sa, sb, sc, alpha, beta, splits, kchunk, flags, ep, e0, e1, e2, p, \
                                keep_scale, seed, rope_t, rope_half, rope_cols, nullptr);                                         \
    }

// The grouped products: the arguments of GEMM_CP_ENTRY, then the group table.
#define GEMM_CP_GROUPED(name, ta, tb, grouped)                                                                                  \
    extern "C" __global__ void __launch_bounds__(256, 2)                                                                         \
        name(int M, int N, int K, const u16* A, int lda, const u16* B, int ldb, void* C, int ldc, long long sa, long long sb,     \
             long long sc, float alpha, float beta, int splits, int kchunk, int flags, int ep, const float* e0, const float* e1, \
             void* e2, float p, float keep_scale, u64 seed, int rope_t, int rope_half, int rope_cols, const int* groups,         \
             void* const* cptrs) {                                                                                               \
        if (cptrs) C = cptrs[blockIdx.z];                                                                                        \
        gemm_cp_tile<ta, tb, grouped>(M, N, K, A, lda, B, ldb, C, ldc, sa, sb, sc, alpha, beta, splits, kchunk, flags, ep, e0, e1, \
                                      e2, p, keep_scale, seed, rope_t, rope_half, rope_cols, groups);                             \
    }

#ifndef HELPERS_ONLY
GEMM_CP_ENTRY(gemm_bf16_cp_nn, false, false)
GEMM_CP_ENTRY(gemm_bf16_cp_nt, false, true)
GEMM_CP_ENTRY(gemm_bf16_cp_tn, true, false)
GEMM_CP_ENTRY(gemm_bf16_cp_tt, true, true)
GEMM_CP_GROUPED(gemm_bf16_rows_nn, false, false, 1)
GEMM_CP_GROUPED(gemm_bf16_rows_nt, false, true, 1)
GEMM_CP_GROUPED(gemm_bf16_kgroup_tn, true, false, 2)

// table[start + i] = p_i for i < count (≤ 8): device pointers written in stream order, without
// a host copy (which would wait for the device).
extern "C" __global__ void set_pointers(u64* table, int start, int count, u64 p0, u64 p1, u64 p2, u64 p3, u64 p4, u64 p5, u64 p6, u64 p7) {
    const u64 p[8] = {p0, p1, p2, p3, p4, p5, p6, p7};
    int i = threadIdx.x;
    if (i < count) table[start + i] = p[i];
}

// y = bf16(x), n elements (round to nearest even, as the staged kernels).
extern "C" __global__ void to_bf16_kernel(const float* __restrict__ x, u16* __restrict__ y, long long n) {
    for (long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x; i < n; i += (long long)gridDim.x * blockDim.x) y[i] = to_bf16(x[i]);
}

// y[r · ld + c] = bf16(x[r · cols + c]): a matrix into a column block of a wider one.
extern "C" __global__ void to_bf16_block(const float* __restrict__ x, u16* __restrict__ y, long long n, long long cols, long long ld) {
    for (long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x; i < n; i += (long long)gridDim.x * blockDim.x)
        y[(i / cols) * ld + i % cols] = to_bf16(x[i]);
}
#endif
