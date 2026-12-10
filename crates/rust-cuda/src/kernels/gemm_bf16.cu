// Tensor-core GEMM with bf16 inputs and f32 accumulation (sm_80+): the same contract and
// arguments as gemm.cu (C[b] = alpha · op(A[b]) · op(B[b]) + beta · C[b], row-major,
// split-K through blockIdx.z), but every A and B element is rounded to bf16 (round to
// nearest even) when it is staged in shared memory. Memory stays f32.
//
// Tiles of 128×128 outputs per block of 256 threads (8 warps of 64×32), K in steps of 32.
// Each warp issues mma.sync m16n8k16 (4 × 4 tiles per 16 k); fragments are read with
// ldmatrix (.trans for the operands whose shared layout is k-major). Every output adds
// its K products in a fixed order, so results do not depend on the grid: deterministic.
//
// Shared layouts keep each operand's contiguous global dimension contiguous, so that a
// thread converts one float4 into four bf16 (8 bytes) in one store:
//   A (not transposed) As[m][k], row 40;  A transposed As[k][m], row 136;
//   B transposed       Bs[n][k], row 40;  B (not transposed) Bs[k][n], row 136.
// Row padding puts the 8 rows read by one ldmatrix phase in different banks.
// Outputs go through gemm.cu's `epilogue` (common.cu), as there.

#define TBM 128
#define TBN 128
#define TBK 32
#define ROW_K 40    // TBK + 8
#define ROW_MN 136  // TBM + 8
#define TILE_HALVES 5120  // max(128 · 40, 32 · 136)
#define OUT_ROW 132       // floats per row of the staged output half (64 × 132 ≤ 4 tiles)

typedef unsigned int u32;
typedef unsigned short u16;

__device__ __forceinline__ u32 pack_bf16(float lo, float hi) {
    u32 r;
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
    return r;
}

__device__ __forceinline__ u32 smem_addr(const void* p) {
    u32 r;
    asm("{ .reg .u64 a; cvta.to.shared.u64 a, %1; cvt.u32.u64 %0, a; }" : "=r"(r) : "l"(p));
    return r;
}

__device__ __forceinline__ void ldsm_x4(u32 addr, u32& r0, u32& r1, u32& r2, u32& r3) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

__device__ __forceinline__ void ldsm_x4_t(u32 addr, u32& r0, u32& r1, u32& r2, u32& r3) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

__device__ __forceinline__ void mma_bf16(float* c, const u32* a, u32 b0, u32 b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// Four consecutive elements (row, col..col+3) of a row-major matrix with `ld`, zero outside
// rows × cols. One float4 load when the four are inside and 16-byte aligned.
__device__ __forceinline__ float4 load4(const float* __restrict__ p, int ld, int row, int col, int rows, int cols) {
    float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (row >= rows) return v;
    const float* q = p + (long long)row * ld + col;
    if (col + 3 < cols && ((unsigned long long)q & 15) == 0) return *reinterpret_cast<const float4*>(q);
    if (col < cols) v.x = q[0];
    if (col + 1 < cols) v.y = q[1];
    if (col + 2 < cols) v.z = q[2];
    if (col + 3 < cols) v.w = q[3];
    return v;
}

template <bool TA, bool TB>
__device__ __forceinline__ void gemm_bf16_tile(int M, int N, int K, const float* __restrict__ A, int lda,
                                               const float* __restrict__ B, int ldb, float* __restrict__ C, int ldc,
                                               long long sa, long long sb, long long sc, float alpha, float beta,
                                               int splits, int kchunk, EPI_PARAMS) {
    // operand tiles, reused for the output tile by the epilogue
    __shared__ __align__(16) u16 smem[4 * TILE_HALVES];
    u16 (*As)[TILE_HALVES] = reinterpret_cast<u16 (*)[TILE_HALVES]>(smem);
    u16 (*Bs)[TILE_HALVES] = reinterpret_cast<u16 (*)[TILE_HALVES]>(smem + 2 * TILE_HALVES);

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int wm = warp >> 2, wn = warp & 3;  // warp tile: rows wm·64, columns wn·32
    const int z = blockIdx.z;
    const int batch = z / splits, split = z % splits;
    const int m0 = blockIdx.y * TBM, n0 = blockIdx.x * TBN;
    const int kbegin = split * kchunk;
    const int kend = min(K, kbegin + kchunk);
    A += batch * sa;
    B += batch * sb;
    C += (long long)z * sc;

    float acc[4][4][4];
#pragma unroll
    for (int i = 0; i < 4; i++)
#pragma unroll
        for (int j = 0; j < 4; j++)
#pragma unroll
            for (int e = 0; e < 4; e++) acc[i][j][e] = 0.0f;

    // 1024 float4 per operand tile: 4 per thread
    float4 ra[4], rb[4];
    auto load = [&](int k0) {
#pragma unroll
        for (int i = 0; i < 4; i++) {
            int e = tid + i * 256;
            if (TA) ra[i] = load4(A, lda, k0 + e / 32, m0 + (e % 32) * 4, kend, M);
            else ra[i] = load4(A, lda, m0 + e / 8, k0 + (e % 8) * 4, M, kend);
            if (TB) rb[i] = load4(B, ldb, n0 + e / 8, k0 + (e % 8) * 4, N, kend);
            else rb[i] = load4(B, ldb, k0 + e / 32, n0 + (e % 32) * 4, kend, N);
        }
    };
    auto store = [&](int buf) {
#pragma unroll
        for (int i = 0; i < 4; i++) {
            int e = tid + i * 256;
            int ia = TA ? (e / 32) * ROW_MN + (e % 32) * 4 : (e / 8) * ROW_K + (e % 8) * 4;
            int ib = TB ? (e / 8) * ROW_K + (e % 8) * 4 : (e / 32) * ROW_MN + (e % 32) * 4;
            *reinterpret_cast<uint2*>(&As[buf][ia]) = make_uint2(pack_bf16(ra[i].x, ra[i].y), pack_bf16(ra[i].z, ra[i].w));
            *reinterpret_cast<uint2*>(&Bs[buf][ib]) = make_uint2(pack_bf16(rb[i].x, rb[i].y), pack_bf16(rb[i].z, rb[i].w));
        }
    };

    // ldmatrix: lane supplies a row address of matrix q = lane / 8, row r = lane % 8
    const int q = lane >> 3, r = lane & 7;

    int buf = 0;
    if (kbegin < kend) {
        load(kbegin);
        store(0);
    }
    __syncthreads();
    for (int k0 = kbegin; k0 < kend; k0 += TBK) {
        const bool more = k0 + TBK < kend;
        if (more) load(k0 + TBK);
        const u32 abase = smem_addr(As[buf]), bbase = smem_addr(Bs[buf]);
#pragma unroll
        for (int ks = 0; ks < TBK; ks += 16) {
            u32 af[4][4], bf[4][2];
#pragma unroll
            for (int mi = 0; mi < 4; mi++) {
                // matrices: 0 rows 0-7 k 0-7, 1 rows 8-15 k 0-7, 2 rows 0-7 k 8-15, 3 rows 8-15 k 8-15
                int m = wm * 64 + mi * 16 + (q & 1) * 8;
                int k = ks + (q >> 1) * 8;
                if (TA) ldsm_x4_t(abase + 2 * ((k + r) * ROW_MN + m), af[mi][0], af[mi][1], af[mi][2], af[mi][3]);
                else ldsm_x4(abase + 2 * ((m + r) * ROW_K + k), af[mi][0], af[mi][1], af[mi][2], af[mi][3]);
            }
#pragma unroll
            for (int nj = 0; nj < 2; nj++) {
                // matrices: 0 n 0-7 k 0-7, 1 n 0-7 k 8-15, 2 n 8-15 k 0-7, 3 n 8-15 k 8-15
                int n = wn * 32 + nj * 16 + (q >> 1) * 8;
                int k = ks + (q & 1) * 8;
                if (TB) ldsm_x4(bbase + 2 * ((n + r) * ROW_K + k), bf[2 * nj][0], bf[2 * nj][1], bf[2 * nj + 1][0], bf[2 * nj + 1][1]);
                else ldsm_x4_t(bbase + 2 * ((k + r) * ROW_MN + n), bf[2 * nj][0], bf[2 * nj][1], bf[2 * nj + 1][0], bf[2 * nj + 1][1]);
            }
#pragma unroll
            for (int mi = 0; mi < 4; mi++)
#pragma unroll
                for (int ni = 0; ni < 4; ni++) mma_bf16(acc[mi][ni], af[mi], bf[ni][0], bf[ni][1]);
        }
        if (more) {
            store(buf ^ 1);
            __syncthreads();
            buf ^= 1;
        }
    }

    // Epilogue in two halves of 64 rows: the warps of that half put alpha · acc into shared
    // memory, then every thread handles 8 float4 of whole rows (coalesced, loads in flight
    // together) through epilogue4.
    float* out = reinterpret_cast<float*>(smem);
    const int g = lane >> 2, t = lane & 3;
    const bool vec = (ldc & 3) == 0 && aligned16(C) && aligned16(e0) && aligned16(e1) && aligned16(e2);
#pragma unroll
    for (int half = 0; half < 2; half++) {
        __syncthreads();  // the operand tiles (or the first half) are no longer read
        if (wm == half) {
#pragma unroll
            for (int mi = 0; mi < 4; mi++)
#pragma unroll
                for (int h = 0; h < 2; h++)
#pragma unroll
                    for (int ni = 0; ni < 4; ni++) {
                        int row = mi * 16 + g + h * 8, col = wn * 32 + ni * 8 + 2 * t;
                        *reinterpret_cast<float2*>(&out[row * OUT_ROW + col]) = make_float2(alpha * acc[mi][ni][2 * h], alpha * acc[mi][ni][2 * h + 1]);
                    }
        }
        __syncthreads();
#pragma unroll
        for (int it = 0; it < 8; it++) {
            int idx = tid + it * 256, row = idx >> 5, col = (idx & 31) * 4;
            int gm = m0 + half * 64 + row, gn = n0 + col;
            if (gm >= M || gn >= N) continue;
            float4 v = *reinterpret_cast<const float4*>(&out[row * OUT_ROW + col]);
            long long at = (long long)gm * ldc + gn;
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
                epilogue4(C, at, v, beta, kind, e0, e1, e2, p, keep_scale, seed, rope_t, rope_half, rope_cols);
            } else {
                float w[4] = {v.x, v.y, v.z, v.w};
                for (int e = 0; e < 4 && gn + e < N; e++) epilogue(C, at + e, w[e], beta, kind, e0, e1, e2, p, keep_scale, seed, rope_t, rope_half, rope_cols);
            }
        }
    }
}

#define GEMM_BF16_ENTRY(name, ta, tb)                                                                              \
    extern "C" __global__ void __launch_bounds__(256, 2)                                                            \
        name(int M, int N, int K, const float* A, int lda, const float* B, int ldb, float* C, int ldc, long long sa,  \
             long long sb, long long sc, float alpha, float beta, int splits, int kchunk, EPI_PARAMS) {              \
        gemm_bf16_tile<ta, tb>(M, N, K, A, lda, B, ldb, C, ldc, sa, sb, sc, alpha, beta, splits, kchunk, EPI_ARGS);\
    }

// (HELPERS_ONLY: only the device functions above, for gemm_fp8.cu's own module)
#ifndef HELPERS_ONLY
GEMM_BF16_ENTRY(gemm_bf16_nn, false, false)
GEMM_BF16_ENTRY(gemm_bf16_nt, false, true)
GEMM_BF16_ENTRY(gemm_bf16_tn, true, false)
GEMM_BF16_ENTRY(gemm_bf16_tt, true, true)
#endif
