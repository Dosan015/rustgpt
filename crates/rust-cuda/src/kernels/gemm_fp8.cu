// FP8 tensor-core GEMM and FP8 conversion (compute capability 8.9+; compiled after
// gemm_bf16.cu and gemm_bf16_cp.cu, whose helpers it uses). Stage A2, SPEC §5e.
//
//   C[b] = alpha · sa · sb · A[b] · B[b]ᵀ + beta · C[b]
//
// A is stored [M][K] and B [N][K] (both K-major: the 8-bit mma reads its operands K-major and
// ldmatrix cannot transpose bytes, so a transposed operand needs a transposed FP8 copy,
// `fp8_cast` with `transpose`). sa and sb are read from device memory (the dequantisation
// factors written by `fp8_scale`), so a scale never needs a host round trip.
//
// The tile machinery is gemm_bf16_cp.cu's A·Bᵀ path, on bytes: a 128 × 64-byte operand tile
// is the bf16 kernel's 128 × 32-half tile, with the same XOR swizzle, the same cp.async
// 3-stage pipeline and the same ldmatrix reads. For 8-bit types the fragments of
// mma.sync m16n8k32 hold four consecutive k per register exactly where m16n8k16 holds two
// bf16, so one K step of 64 elements is two mma k-steps of 32. Sums are f32 in a fixed order
// (deterministic).
//
// Precision (measured on an L40S, sm_89, 2026-12-10): one FP8 mma aligns all its terms, the
// accumulator input C included, to the largest one's exponent and keeps 13 fraction bits
// (truncated: 1 + 2⁻¹³ survives, 1 + 2⁻¹⁴ gives 1). Chaining the accumulator through the mma
// would therefore drop every product below 2⁻¹³ of the running sum, a bias that grows with K.
// So each K tile of 64 runs as two chained mma that start from zero, and their result is added
// to the f32 accumulator with an ordinary add ("promotion", as DeepSeek-V3 does on Hopper; one
// add per mma cost 30% of the speed, one per tile ≈ 3%). The error of a tile is then below
// 2⁻¹³ · (32·M₁ + 33·max(S₁, M₂)), with M₁, M₂ the largest |product| of its two halves and S₁
// the first half's Σ|product|, plus f32 rounding.
//
// K, lda, ldb, offsets and batch strides of A and B must be multiples of 16
// (16-byte chunks; ops.rs checks it).
//
// Formats per operand: 0 = e4m3, 1 = e5m2. Conversion is cvt.rn.satfinite (round to nearest
// even, saturate to the largest finite value, NaN → NaN), as `Fp8Format::encode`.

typedef unsigned char u8;

#define FP8_TBK 64  // elements (bytes) per K step

template <int FA, int FB>
__device__ __forceinline__ void mma_fp8(float* c, const u32* a, u32 b0, u32 b1);

// c += a·b (chained) and d = a·b (from zero)
template <int FA, int FB>
__device__ __forceinline__ void mma_fp8_zero(float* d, const u32* a, u32 b0, u32 b1);
#define MMA_FP8(fa, fb, ta, tb)                                                                                                \
    template <>                                                                                                                \
    __device__ __forceinline__ void mma_fp8<fa, fb>(float* c, const u32* a, u32 b0, u32 b1) {                                  \
        asm("mma.sync.aligned.m16n8k32.row.col.f32." ta "." tb ".f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"            \
            : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])                                                                   \
            : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));                                                    \
    }                                                                                                                          \
    template <>                                                                                                                \
    __device__ __forceinline__ void mma_fp8_zero<fa, fb>(float* d, const u32* a, u32 b0, u32 b1) {                             \
        asm("mma.sync.aligned.m16n8k32.row.col.f32." ta "." tb ".f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};"        \
            : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])                                                                   \
            : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "f"(0.0f));                                        \
    }
MMA_FP8(0, 0, "e4m3", "e4m3")
MMA_FP8(0, 1, "e4m3", "e5m2")
MMA_FP8(1, 0, "e5m2", "e4m3")
MMA_FP8(1, 1, "e5m2", "e5m2")

template <int FA, int FB, bool EPI, bool GS>
__device__ __forceinline__ void gemm_fp8_tile(int M, int N, int K, const u8* __restrict__ A, int lda, const u8* __restrict__ B, int ldb,
                                              void* C, int ldc, long long sa, long long sb, long long sc, float alpha,
                                              const float* __restrict__ dqa, const float* __restrict__ dqb, float beta, int splits,
                                              int kchunk, int flags, int ep, const float* __restrict__ e0,
                                              const float* __restrict__ e1, void* e2, float p, float keep_scale, u64 seed, int rope_t,
                                              int rope_half, int rope_cols, const u8* __restrict__ gsa, int blocks) {
    __shared__ __align__(128) u16 smem[CP_STAGES * 2 * CP_TILE];  // 48 KiB, as gemm_bf16_cp

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int wm = warp >> 2, wn = warp & 3;
    const int z = blockIdx.z;
    const int batch = z / splits, split = z % splits;
    const int m0 = blockIdx.y * TBM, n0 = blockIdx.x * TBN;
    const int kbegin = split * kchunk;
    const int kend = min(K, kbegin + kchunk);
    const bool cbf = flags & 1, ebf = flags & 2, ibf = flags & 4;
    A += batch * sa;
    B += batch * sb;
    const long long cbase = (long long)z * sc;

    float acc[4][4][4];
#pragma unroll
    for (int i = 0; i < 4; i++)
#pragma unroll
        for (int j = 0; j < 4; j++)
#pragma unroll
            for (int e = 0; e < 4; e++) acc[i][j][e] = 0.0f;

    const u32 sbase = smem_addr(smem);
    // 512 chunks of 16 bytes per operand tile (128 rows × 4): 2 per thread
    auto load = [&](int stage, int k0) {
        const u32 as = sbase + 2 * (stage * 2 * CP_TILE), bs = as + 2 * CP_TILE;
#pragma unroll
        for (int i = 0; i < 2; i++) {
            int e = tid + i * 256;
            int row = e >> 2, c = e & 3, gk = k0 + c * 16;
            int gm = m0 + row, gn = n0 + row;
            bool oka = gm < M && gk < kend, okb = gn < N && gk < kend;
            cp_async16(as + 2 * kmaj(row, c), oka ? A + (long long)gm * lda + gk : A, oka);
            cp_async16(bs + 2 * kmaj(row, c), okb ? B + (long long)gn * ldb + gk : B, okb);
        }
    };

    const int q = lane >> 3, r = lane & 7;
    const int ktiles = kbegin < kend ? (kend - kbegin + FP8_TBK - 1) / FP8_TBK : 0;
#pragma unroll
    for (int s = 0; s < CP_STAGES - 1; s++) {
        if (s < ktiles) load(s, kbegin + s * FP8_TBK);
        cp_commit();
    }
    for (int kt = 0; kt < ktiles; kt++) {
        cp_wait<CP_STAGES - 2>();
        __syncthreads();  // tile kt is visible; every warp is done with tile kt - 1
        if (kt + CP_STAGES - 1 < ktiles) load((kt + CP_STAGES - 1) % CP_STAGES, kbegin + (kt + CP_STAGES - 1) * FP8_TBK);
        cp_commit();
        const int stage = kt % CP_STAGES;
        const u32 abase = sbase + 2 * (stage * 2 * CP_TILE), bbase = abase + 2 * CP_TILE;
        // A's group factors of this thread's eight rows in this tile: one byte each (a biased
        // exponent), in one 8-byte load (layout of `GroupScales`; rows past M read padding or
        // other rows: their sums are never written). Kept in one uint2 for the whole tile:
        // per-row-block loads were slower.
        uint2 gs = make_uint2(0, 0);
        if (GS) gs = __ldg(reinterpret_cast<const uint2*>(gsa) + ((long long)((kbegin >> 6) + kt) * blocks + min((m0 >> 6) + wm, blocks - 1)) * 8 + (lane >> 2));
        u32 bf[2][4][2];  // B fragments of both k-steps of 32 of the tile
#pragma unroll
        for (int kk = 0; kk < 2; kk++) {
#pragma unroll
            for (int nj = 0; nj < 2; nj++) {
                // matrices: 0 n 0-7 k 0-15, 1 n 0-7 k 16-31, 2 n 8-15 k 0-15, 3 n 8-15 k 16-31
                int n = wn * 32 + nj * 16 + (q >> 1) * 8;
                int k = 32 * kk + (q & 1) * 16;
                ldsm_x4(bbase + 2 * kmaj(n + r, k >> 4), bf[kk][2 * nj][0], bf[kk][2 * nj][1], bf[kk][2 * nj + 1][0], bf[kk][2 * nj + 1][1]);
            }
        }
#pragma unroll
        for (int mi = 0; mi < 4; mi++) {
            // A fragments of this row block only (fewer live registers than all four)
            u32 af[2][4];
#pragma unroll
            for (int kk = 0; kk < 2; kk++) {
                // matrices: 0 rows 0-7 k 0-15, 1 rows 8-15 k 0-15, 2 rows 0-7 k 16-31, 3 rows 8-15 k 16-31
                int m = wm * 64 + mi * 16 + (q & 1) * 8;
                int k = 32 * kk + (q >> 1) * 16;
                ldsm_x4(abase + 2 * kmaj(m + r, k >> 4), af[kk][0], af[kk][1], af[kk][2], af[kk][3]);
            }
            // the tile's 64 products of each output in two chained mma from zero, then promoted
            // (times A's 1 × 64 group factors of the tile's two rows, when A has them)
            const u32 gw = mi < 2 ? gs.x : gs.y;
            const float s0 = GS ? __uint_as_float(((gw >> (16 * (mi & 1))) & 0xffu) << 23) : 1.0f;
            const float s1 = GS ? __uint_as_float(((gw >> (16 * (mi & 1) + 8)) & 0xffu) << 23) : 1.0f;
            float d[4][4];
#pragma unroll
            for (int ni = 0; ni < 4; ni++) mma_fp8_zero<FA, FB>(d[ni], af[0], bf[0][ni][0], bf[0][ni][1]);
#pragma unroll
            for (int ni = 0; ni < 4; ni++) mma_fp8<FA, FB>(d[ni], af[1], bf[1][ni][0], bf[1][ni][1]);
#pragma unroll
            for (int ni = 0; ni < 4; ni++)
#pragma unroll
                for (int e = 0; e < 4; e++) acc[mi][ni][e] = GS ? __fmaf_rn(d[ni][e], e < 2 ? s0 : s1, acc[mi][ni][e]) : __fadd_rn(acc[mi][ni][e], d[ni][e]);
        }
    }
    cp_wait<0>();

    // The epilogues of gemm_bf16_cp.cu, on the dequantised sums
    const float scale = alpha * (dqa ? dqa[0] : 1.0f) * (dqb ? dqb[0] : 1.0f);
    // (without EPI the plain epilogue is compiled alone: the general one costs 8-15% here)
    if (EPI)
        cp_epilogue(acc, scale, smem, m0, n0, M, N, C, ldc, cbase, cbf, ebf, ibf, beta, ep, e0, e1, e2, p, keep_scale, seed, rope_t,
                    rope_half, rope_cols);
    else
        cp_epilogue(acc, scale, smem, m0, n0, M, N, C, ldc, cbase, cbf, false, false, beta, 0, nullptr, nullptr, nullptr, 0.0f, 1.0f, 0,
                    0, 0, 0);
}

// Entries per format pair: plain (`ep` must be 0) or with the fused epilogues (`_epi`), each
// without or with A's group scales (`_g`; a runtime test cost up to 15% on the plain product).
#define GEMM_FP8_ENTRY(name, fa, fb, epi, gs)                                                                                   \
    extern "C" __global__ void __launch_bounds__(256, 2)                                                                      \
        name(int M, int N, int K, const u8* A, int lda, const u8* B, int ldb, void* C, int ldc, long long sa, long long sb,    \
             long long sc, float alpha, const float* dqa, const float* dqb, float beta, int splits, int kchunk, int flags,       \
             int ep, const float* e0, const float* e1, void* e2, float p, float keep_scale, u64 seed, int rope_t, int rope_half,   \
             int rope_cols, const u8* gsa, int blocks) {                                                                    \
        gemm_fp8_tile<fa, fb, epi, gs>(M, N, K, A, lda, B, ldb, C, ldc, sa, sb, sc, alpha, dqa, dqb, beta, splits, kchunk, flags, ep, \
                                   e0, e1, e2, p, keep_scale, seed, rope_t, rope_half, rope_cols, gsa, blocks);                \
    }

GEMM_FP8_ENTRY(gemm_fp8_e4e4, 0, 0, false, false)
GEMM_FP8_ENTRY(gemm_fp8_e4e5, 0, 1, false, false)
GEMM_FP8_ENTRY(gemm_fp8_e5e4, 1, 0, false, false)
GEMM_FP8_ENTRY(gemm_fp8_e5e5, 1, 1, false, false)
GEMM_FP8_ENTRY(gemm_fp8_e4e4_epi, 0, 0, true, false)
GEMM_FP8_ENTRY(gemm_fp8_e4e5_epi, 0, 1, true, false)
GEMM_FP8_ENTRY(gemm_fp8_e5e4_epi, 1, 0, true, false)
GEMM_FP8_ENTRY(gemm_fp8_e5e5_epi, 1, 1, true, false)
GEMM_FP8_ENTRY(gemm_fp8_e4e4_g, 0, 0, false, true)
GEMM_FP8_ENTRY(gemm_fp8_e4e5_g, 0, 1, false, true)
GEMM_FP8_ENTRY(gemm_fp8_e5e4_g, 1, 0, false, true)
GEMM_FP8_ENTRY(gemm_fp8_e5e5_g, 1, 1, false, true)
GEMM_FP8_ENTRY(gemm_fp8_e4e4_epi_g, 0, 0, true, true)
GEMM_FP8_ENTRY(gemm_fp8_e4e5_epi_g, 0, 1, true, true)
GEMM_FP8_ENTRY(gemm_fp8_e5e4_epi_g, 1, 0, true, true)
GEMM_FP8_ENTRY(gemm_fp8_e5e5_epi_g, 1, 1, true, true)

// ---------------------------------------------------------------- conversion

#define FP8_AMAX_BLOCKS 256

__device__ __forceinline__ float fp8_load(const void* x, bool bf, long long i) {
    return bf ? bf16_f(reinterpret_cast<const u16*>(x)[i]) : reinterpret_cast<const float*>(x)[i];
}

// partial[blockIdx.x] = max |x[i]| over a grid-stride share of n elements (f32 or bf16);
// max is exact, so the result does not depend on the order. NaN is ignored (fmaxf).
extern "C" __global__ void fp8_amax(const void* x, int bf, long long n, float* partial) {
    __shared__ float red[256];
    float m = 0.0f;
    for (long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x; i < n; i += (long long)gridDim.x * blockDim.x)
        m = fmaxf(m, fabsf(fp8_load(x, bf, i)));
    red[threadIdx.x] = m;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (threadIdx.x < s) red[threadIdx.x] = fmaxf(red[threadIdx.x], red[threadIdx.x + s]);
        __syncthreads();
    }
    if (threadIdx.x == 0) partial[blockIdx.x] = red[0];
}

// `Fp8Format::scale_for`: the exponent bits of fmax / amax, clamped to [2⁻¹²⁶, 2¹²⁷]; 1 for amax
// 0 or not finite.
__device__ __forceinline__ float fp8_q(float amax, float fmax) {
    float q = 1.0f;
    if (amax > 0.0f && amax <= 3.40282347e38f) {
        float ratio = fminf(fmaxf(__fdiv_rn(fmax, amax), 1.17549435e-38f), 3.40282347e38f);
        q = __uint_as_float(__float_as_uint(ratio) & 0x7f800000u);
    }
    return q;
}

// One block of 256 threads: amax = max(partial), then scale[0] = q (`Fp8Format::scale_for`:
// the exponent bits of fmax / amax, clamped to [2⁻¹²⁶, 2¹²⁷]; 1 for amax 0 or not finite),
// scale[1] = 1 / q (exact), scale[2] = amax.
extern "C" __global__ void fp8_scale(const float* partial, int blocks, float fmax, float* scale) {
    __shared__ float red[256];
    float m = 0.0f;
    for (int i = threadIdx.x; i < blocks; i += blockDim.x) m = fmaxf(m, partial[i]);
    red[threadIdx.x] = m;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (threadIdx.x < s) red[threadIdx.x] = fmaxf(red[threadIdx.x], red[threadIdx.x + s]);
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        float amax = red[0], q = fp8_q(amax, fmax);
        scale[0] = q;
        scale[1] = __fdiv_rn(1.0f, q);
        scale[2] = amax;
    }
}

__device__ __forceinline__ u8 to_fp8(float x, int format) {
    unsigned short r;
    if (format == 0) asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(r) : "f"(0.0f), "f"(x));
    else asm("cvt.rn.satfinite.e5m2x2.f32 %0, %1, %2;" : "=h"(r) : "f"(0.0f), "f"(x));
    return (u8)(r & 0xff);  // the second source is the low byte
}

// y = fp8(x · scale[0]) for a rows × cols matrix x (f32 or bf16): y[r][c], or y[c][r] when
// `transpose`. Blocks of 32 × 8 threads move 32 × 32 tiles through shared memory, so both
// the reads and the (transposed) writes are coalesced.
extern "C" __global__ void fp8_cast(const void* x, int bf, int rows, int cols, const float* scale, u8* y, int format, int transpose) {
    __shared__ u8 tile[32][33];
    const float q = scale[0];
    const int c0 = blockIdx.x * 32, r0 = blockIdx.y * 32;
    const int tx = threadIdx.x, ty = threadIdx.y;
#pragma unroll
    for (int j = 0; j < 32; j += 8) {
        int r = r0 + ty + j, c = c0 + tx;
        if (r < rows && c < cols) {
            u8 v = to_fp8(fp8_load(x, bf, (long long)r * cols + c) * q, format);
            if (transpose) tile[ty + j][tx] = v;
            else y[(long long)r * cols + c] = v;
        }
    }
    if (!transpose) return;
    __syncthreads();
#pragma unroll
    for (int j = 0; j < 32; j += 8) {
        int c = c0 + ty + j, r = r0 + tx;  // output row c, column r
        if (r < rows && c < cols) y[(long long)c * rows + r] = tile[tx][ty + j];
    }
}

// ---------------------------------------------------------------- 1 × 64 groups (A2.2)
//
// A matrix stored as FP8 with one dequantisation factor per row and group of 64 columns
// (FP8_GROUP, one K tile of gemm_fp8): codes y = fp8(x · q) with q = scale_for(the group's
// amax), and dq[row · groups + group] = 1 / q (both exact, q a power of two).

#define FP8_GROUP 64

// The 16 lanes of a half warp hold the 64 values of one group, four consecutive ones each
// (missing columns as 0). Returns the lane's four codes (first column in the low byte) and
// the group's 1 / q as its biased exponent. Every lane of the warp must call it.
__device__ __forceinline__ u32 fp8_group4(float4 v, int format, float fmax, u8* dq) {
    float m = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
#pragma unroll
    for (int o = 8; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    const float q = fminf(fp8_q(m, fmax), __uint_as_float(253u << 23));  // Fp8Format::group_scale_for
    *dq = (u8)(__float_as_uint(__fdiv_rn(1.0f, q)) >> 23);
    return (u32)to_fp8(v.x * q, format) | ((u32)to_fp8(v.y * q, format) << 8) | ((u32)to_fp8(v.z * q, format) << 16) |
           ((u32)to_fp8(v.w * q, format) << 24);
}

// Quantises a rows × cols matrix x (f32 or bf16) in 1 × 64 groups (factors as laid out by
// `GroupScales`): one warp per row segment of
// 128 columns (two groups), lane l holding columns 4l..4l+3.
extern "C" __global__ void fp8_quantize_groups(const void* x, int bf, int rows, int cols, int format, float fmax, u8* y, u8* dq) {
    const int lane = threadIdx.x & 31;
    const int segs = (cols + 127) / 128, groups = (cols + FP8_GROUP - 1) / FP8_GROUP;
    const long long warps = (long long)gridDim.x * (blockDim.x >> 5);
    for (long long w = blockIdx.x * (long long)(blockDim.x >> 5) + (threadIdx.x >> 5); w < (long long)rows * segs; w += warps) {
        const int row = (int)(w / segs), seg = (int)(w % segs);
        const int c = seg * 128 + 4 * lane;
        const long long at = (long long)row * cols + c;
        float e[4];
#pragma unroll
        for (int j = 0; j < 4; j++) e[j] = c + j < cols ? fp8_load(x, bf, at + j) : 0.0f;
        u8 s;
        u32 codes = fp8_group4(make_float4(e[0], e[1], e[2], e[3]), format, fmax, &s);
        if ((cols & 3) == 0 && c < cols) {
            *reinterpret_cast<u32*>(y + at) = codes;
        } else {
            for (int j = 0; j < 4 && c + j < cols; j++) y[at + j] = (u8)(codes >> (8 * j));
        }
        const int group = seg * 2 + (lane >> 4);
        if ((lane & 15) == 0 && group < groups) {
            // GroupScales::index
            const int i = row & 63;
            dq[(((long long)group * ((rows + 63) >> 6) + (row >> 6)) * 8 + (i & 7)) * 8 + (i >> 3)] = s;
        }
    }
}
