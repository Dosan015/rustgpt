// Single-precision GEMM: C[b] = alpha · op(A[b]) · op(B[b]) + beta · C[b], row-major.
//
// op(A) is M×K (A is M×K with leading dimension lda, or K×M when transposed), op(B) is
// K×N. Batch b starts at A + b·sa, B + b·sb, C + b·sc (a stride of 0 shares the matrix).
//
// Tiles of 128×128 outputs per block of 256 threads; each thread owns 8×8 outputs in two
// 4-wide groups 64 apart, so that its shared-memory reads are float4 and conflict-free.
// Every output sums its K products in ascending k order, one fused multiply-add at a time:
// the result does not depend on the grid, so it is deterministic.
//
// Split-K: blockIdx.z = batch · splits + split. A split covers k in [split·kchunk,
// min(K, (split+1)·kchunk)) and writes alpha = 1, beta = 0 partial sums to its own slice
// (C + (b·splits + split)·sc); `gemm_reduce` adds the slices in order.
//
// The output goes through `epilogue` (common.cu): plain C = v + beta · C, or one of the
// fused residual / SwiGLU forms (then the reduce kernel applies it after a split).

#define BM 128
#define BN 128
#define BK 8

template <bool TA, bool TB>
__device__ __forceinline__ void gemm_tile(int M, int N, int K, const float* __restrict__ A, int lda,
                                          const float* __restrict__ B, int ldb, float* __restrict__ C, int ldc,
                                          long long sa, long long sb, long long sc, float alpha, float beta,
                                          int splits, int kchunk, EPI_PARAMS) {
    __shared__ __align__(16) float As[2][BK][BM];
    __shared__ __align__(16) float Bs[2][BK][BN];

    const int tid = threadIdx.x;
    const int tr = tid / 16, tc = tid % 16;
    const int z = blockIdx.z;
    const int batch = z / splits, split = z % splits;
    const int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;
    const int kbegin = split * kchunk;
    const int kend = min(K, kbegin + kchunk);
    A += batch * sa;
    B += batch * sb;
    C += (long long)z * sc;  // with splits == 1, z == batch

    float acc[8][8];
#pragma unroll
    for (int i = 0; i < 8; i++)
#pragma unroll
        for (int j = 0; j < 8; j++) acc[i][j] = 0.0f;

    float ra[4], rb[4];
    auto load = [&](int k0) {
#pragma unroll
        for (int i = 0; i < 4; i++) {
            int e = tid + i * 256;
            int m, k;
            if (TA) { k = e / BM; m = e % BM; } else { m = e / BK; k = e % BK; }
            int gm = m0 + m, gk = k0 + k;
            float v = 0.0f;
            if (gm < M && gk < kend) v = TA ? A[(long long)gk * lda + gm] : A[(long long)gm * lda + gk];
            ra[i] = v;
            int n;
            if (TB) { n = e / BK; k = e % BK; } else { k = e / BN; n = e % BN; }
            int gn = n0 + n;
            gk = k0 + k;
            v = 0.0f;
            if (gn < N && gk < kend) v = TB ? B[(long long)gn * ldb + gk] : B[(long long)gk * ldb + gn];
            rb[i] = v;
        }
    };
    auto store = [&](int buf) {
#pragma unroll
        for (int i = 0; i < 4; i++) {
            int e = tid + i * 256;
            int m, k;
            if (TA) { k = e / BM; m = e % BM; } else { m = e / BK; k = e % BK; }
            As[buf][k][m] = ra[i];
            int n;
            if (TB) { n = e / BK; k = e % BK; } else { k = e / BN; n = e % BN; }
            Bs[buf][k][n] = rb[i];
        }
    };

    int buf = 0;
    if (kbegin < kend) {
        load(kbegin);
        store(0);
    }
    __syncthreads();
    for (int k0 = kbegin; k0 < kend; k0 += BK) {
        const bool more = k0 + BK < kend;
        if (more) load(k0 + BK);  // global loads overlap the products below
#pragma unroll
        for (int k = 0; k < BK; k++) {
            float a[8], b[8];
            float4 a0 = *reinterpret_cast<const float4*>(&As[buf][k][tr * 4]);
            float4 a1 = *reinterpret_cast<const float4*>(&As[buf][k][64 + tr * 4]);
            float4 b0 = *reinterpret_cast<const float4*>(&Bs[buf][k][tc * 4]);
            float4 b1 = *reinterpret_cast<const float4*>(&Bs[buf][k][64 + tc * 4]);
            a[0] = a0.x; a[1] = a0.y; a[2] = a0.z; a[3] = a0.w;
            a[4] = a1.x; a[5] = a1.y; a[6] = a1.z; a[7] = a1.w;
            b[0] = b0.x; b[1] = b0.y; b[2] = b0.z; b[3] = b0.w;
            b[4] = b1.x; b[5] = b1.y; b[6] = b1.z; b[7] = b1.w;
#pragma unroll
            for (int i = 0; i < 8; i++)
#pragma unroll
                for (int j = 0; j < 8; j++) acc[i][j] = fmaf(a[i], b[j], acc[i][j]);
        }
        if (more) {
            store(buf ^ 1);
            __syncthreads();
            buf ^= 1;
        }
    }

#pragma unroll
    for (int i = 0; i < 8; i++) {
        int gm = m0 + (i < 4 ? tr * 4 + i : 64 + tr * 4 + i - 4);
        if (gm >= M) continue;
#pragma unroll
        for (int j = 0; j < 8; j++) {
            int gn = n0 + (j < 4 ? tc * 4 + j : 64 + tc * 4 + j - 4);
            if (gn >= N) continue;
            epilogue(C, (long long)gm * ldc + gn, alpha * acc[i][j], beta, EPI_ARGS);
        }
    }
}

#define GEMM_ENTRY(name, ta, tb)                                                                                  \
    extern "C" __global__ void __launch_bounds__(256)                                                              \
        name(int M, int N, int K, const float* A, int lda, const float* B, int ldb, float* C, int ldc, long long sa, \
             long long sb, long long sc, float alpha, float beta, int splits, int kchunk, EPI_PARAMS) {             \
        gemm_tile<ta, tb>(M, N, K, A, lda, B, ldb, C, ldc, sa, sb, sc, alpha, beta, splits, kchunk, EPI_ARGS);    \
    }

GEMM_ENTRY(gemm_nn, false, false)
GEMM_ENTRY(gemm_nt, false, true)
GEMM_ENTRY(gemm_tn, true, false)
GEMM_ENTRY(gemm_tt, true, true)

// C[b] (M×N, ldc) = alpha · Σ_s P[b·splits + s] + beta · C[b], summing s in order.
// P holds batch·splits contiguous M×N slices.
extern "C" __global__ void gemm_reduce(int M, int N, const float* __restrict__ P, int splits, float* __restrict__ C, int ldc,
                                       long long sc, float alpha, float beta, EPI_PARAMS) {
    long long mn = (long long)M * N;
    int batch = blockIdx.y;
    for (long long e = blockIdx.x * (long long)blockDim.x + threadIdx.x; e < mn; e += (long long)gridDim.x * blockDim.x) {
        const float* part = P + (long long)batch * splits * mn + e;
        float s = 0.0f;
        for (int i = 0; i < splits; i++) s += part[i * mn];
        int m = (int)(e / N), n = (int)(e % N);
        epilogue(C, batch * sc + (long long)m * ldc + n, alpha * s, beta, EPI_ARGS);
    }
}

// `gemm_reduce` four elements at a time (N, ldc and sc multiples of 4, C 16-byte aligned):
// float4 loads of the slices, the same sums in the same order, and 32-bit index arithmetic
// (M·N < 2³¹, checked by ops.rs).
extern "C" __global__ void gemm_reduce4(int M, int N, const float* __restrict__ P, int splits, float* __restrict__ C, int ldc,
                                        long long sc, float alpha, float beta, EPI_PARAMS) {
    unsigned mn = (unsigned)M * (unsigned)N, quads = mn / 4;
    int batch = blockIdx.y;
    const float4* slices = reinterpret_cast<const float4*>(P + (long long)batch * splits * mn);
    for (unsigned q = blockIdx.x * blockDim.x + threadIdx.x; q < quads; q += gridDim.x * blockDim.x) {
        const float4* part = slices + q;
        float4 s = part[0];
        s = make_float4(0.0f + s.x, 0.0f + s.y, 0.0f + s.z, 0.0f + s.w);  // as gemm_reduce: −0 becomes +0
        int i = 1;
        // loads four slices ahead; the adds stay in slice order
        for (; i + 4 <= splits; i += 4) {
            float4 a = part[(u64)i * quads], b = part[(u64)(i + 1) * quads], c = part[(u64)(i + 2) * quads], d = part[(u64)(i + 3) * quads];
            s.x = (((s.x + a.x) + b.x) + c.x) + d.x;
            s.y = (((s.y + a.y) + b.y) + c.y) + d.y;
            s.z = (((s.z + a.z) + b.z) + c.z) + d.z;
            s.w = (((s.w + a.w) + b.w) + c.w) + d.w;
        }
        for (; i < splits; i++) {
            float4 a = part[(u64)i * quads];
            s.x += a.x;
            s.y += a.y;
            s.z += a.z;
            s.w += a.w;
        }
        unsigned e = q * 4, m = e / (unsigned)N, n = e % (unsigned)N;
        float4 v = make_float4(alpha * s.x, alpha * s.y, alpha * s.z, alpha * s.w);
        epilogue4(C, batch * sc + (long long)m * ldc + n, v, beta, EPI_ARGS);
    }
}
