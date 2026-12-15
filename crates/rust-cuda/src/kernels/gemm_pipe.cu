// Single-precision GEMM with a cp.async pipeline (compute capability 8.0+): the product of
// gemm.cu (same arguments, batch strides, split-K and epilogues) with its shared tiles filled
// by 16-byte `cp.async.cg` copies straight from global memory, STAGES deep, one barrier per
// K step. Every output still sums its products in ascending k with one fmaf each, so for
// the same split the bits equal gemm.cu's.
//
// A copy cannot transpose, so each operand keeps the layout of its quads in memory:
//   A (M×K, !TA): [row][2 quads along k]     read as quads along k, half a step at a time;
//   A (K×M,  TA): [k][TM/4 quads along m]    read as quads along m (gemm.cu's layout);
//   B (K×N, !TB): [k][TM/4 quads along n]    read as quads along n (gemm.cu's layout);
//   B (N×K,  TB): [2 halves][TM columns]     read as quads along k; this thread's columns are
//                                            tc + 16·j, so a warp reads consecutive quads.
// (Two other TB layouts were measured on an L40S, 2026-12-15, and dropped: B transposed into
// a [k][n] tile, through registers one step ahead or from the cp.async stage, read like !TB.
// Both were 15% slower at 1024³ with split-K, whose stores lose the coalescing of tc + 16·j,
// and no faster elsewhere.)
// The rows of a thread are (i / 4)·64 + tr·4 + i % 4; its columns (j / 4)·64 + tc·4 + j % 4
// (or tc + 16·j with TB). Without TB the plain epilogue writes the four columns tc·4 … +3 as
// one float4 where C allows it (1024³ split in 4: 0.088 → 0.074 ms). Tiles are TM × TM (128 or 64) per 256 threads, R × R = TM/16 ×
// TM/16 outputs each.
//
// Needs lda, ldb, the batch strides and the offsets of A and B to be multiples of 4 (16-byte
// aligned quads; ops.rs checks it). Partial quads at the ends of rows, at K and at a split's
// end are copied with a smaller source size and the rest zero-filled.

#define PIPE_STAGES 4
#define PBK 8

__device__ __forceinline__ void pipe_copy(float4* dst, const float* src, int floats) {
    unsigned d = (unsigned)__cvta_generic_to_shared(dst);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(d), "l"(src), "r"(floats * 4));
}

template <int TM, bool TA, bool TB>
__device__ __forceinline__ void gemm_pipe_tile(int M, int N, int K, const float* __restrict__ A, int lda,
                                               const float* __restrict__ B, int ldb, float* __restrict__ C, int ldc,
                                               long long sa, long long sb, long long sc, float alpha, float beta,
                                               int splits, int kchunk, EPI_PARAMS) {
    constexpr int R = TM / 16;           // outputs per thread along each axis
    constexpr int Q = TM * PBK / 4;      // quads per operand and stage
    constexpr int TQ = TM / 4;           // quads per row of a [k][…] tile
    constexpr int JG = TB ? 2 : R;  // TB: two B quads live at a time (measured: faster than 4, as fast as 1)
    __shared__ float4 As[PIPE_STAGES][Q];
    __shared__ float4 Bs[PIPE_STAGES][Q];

    const int tid = threadIdx.x;
    const int tr = tid / 16, tc = tid % 16;
    const int z = blockIdx.z;
    const int batch = z / splits, split = z % splits;
    const int m0 = blockIdx.y * TM, n0 = blockIdx.x * TM;
    const int kbegin = split * kchunk;
    const int kend = min(K, kbegin + kchunk);
    const int steps = kend > kbegin ? (kend - kbegin + PBK - 1) / PBK : 0;
    A += batch * sa;
    B += batch * sb;
    C += (long long)z * sc;

    // each thread copies one quad of A and one of B per step (128 × 128), or one of either
    // (64 × 64: threads 0–127 A, 128–255 B)
    auto copy_a = [&](int s, int k0, int q) {
        if (!TA) {
            int gm = m0 + q / 2, gk = k0 + 4 * (q % 2);
            int f = gm < M ? max(0, min(4, kend - gk)) : 0;
            pipe_copy(&As[s][q], f ? A + (long long)gm * lda + gk : A, f);
        } else {
            int gk = k0 + q / TQ, gm = m0 + 4 * (q % TQ);
            int f = gk < kend ? max(0, min(4, M - gm)) : 0;
            pipe_copy(&As[s][q], f ? A + (long long)gk * lda + gm : A, f);
        }
    };
    auto copy_b = [&](int s, int k0, int q) {
        if (!TB) {
            int gk = k0 + q / TQ, gn = n0 + 4 * (q % TQ);
            int f = gk < kend ? max(0, min(4, N - gn)) : 0;
            pipe_copy(&Bs[s][q], f ? B + (long long)gk * ldb + gn : B, f);
        } else {
            int n = q / 2, h = q % 2;
            int gn = n0 + n, gk = k0 + 4 * h;
            int f = gn < N ? max(0, min(4, kend - gk)) : 0;
            pipe_copy(&Bs[s][h * TM + n], f ? B + (long long)gn * ldb + gk : B, f);
        }
    };
    auto issue = [&](int step) {
        const int k0 = kbegin + step * PBK, s = step % PIPE_STAGES;
        if (Q == 256) {
            copy_a(s, k0, tid);
            copy_b(s, k0, tid);
        } else if (tid < Q) {
            copy_a(s, k0, tid);
        } else {
            copy_b(s, k0, tid - Q);
        }
    };

    float acc[R][R];
#pragma unroll
    for (int i = 0; i < R; i++)
#pragma unroll
        for (int j = 0; j < R; j++) acc[i][j] = 0.0f;

#pragma unroll
    for (int s = 0; s < PIPE_STAGES - 1; s++) {
        if (s < steps) issue(s);
        asm volatile("cp.async.commit_group;");
    }
    for (int t = 0; t < steps; t++) {
        // step t's copies are done once at most STAGES − 2 younger groups are pending; the
        // barrier publishes everyone's and retires stage (t − 1) % STAGES, refilled below
        asm volatile("cp.async.wait_group %0;" ::"n"(PIPE_STAGES - 2));
        __syncthreads();
        if (t + PIPE_STAGES - 1 < steps) issue(t + PIPE_STAGES - 1);
        asm volatile("cp.async.commit_group;");

        const float4* as = As[t % PIPE_STAGES];
        const float4* bs = Bs[t % PIPE_STAGES];
#pragma unroll
        for (int h = 0; h < 2; h++) {
            float4 aq[R];
            if (!TA) {
#pragma unroll
                for (int i = 0; i < R; i++) aq[i] = as[((i / 4) * 64 + tr * 4 + i % 4) * 2 + h];
            }
#pragma unroll
            for (int jg = 0; jg < R; jg += JG) {
                float4 bq[JG];
                if (TB) {
#pragma unroll
                    for (int j = 0; j < JG; j++) bq[j] = bs[h * TM + tc + 16 * (jg + j)];
                }
#pragma unroll
                for (int kk = 0; kk < 4; kk++) {
                    const int k = h * 4 + kk;
                    float a[R], b[JG];
                    if (!TA) {
#pragma unroll
                        for (int i = 0; i < R; i++) a[i] = kk == 0 ? aq[i].x : kk == 1 ? aq[i].y : kk == 2 ? aq[i].z : aq[i].w;
                    } else {
#pragma unroll
                        for (int g = 0; g < R / 4; g++) {
                            float4 v = as[k * TQ + g * 16 + tr];
                            a[g * 4] = v.x; a[g * 4 + 1] = v.y; a[g * 4 + 2] = v.z; a[g * 4 + 3] = v.w;
                        }
                    }
                    if (TB) {
#pragma unroll
                        for (int j = 0; j < JG; j++) b[j] = kk == 0 ? bq[j].x : kk == 1 ? bq[j].y : kk == 2 ? bq[j].z : bq[j].w;
                    } else {
#pragma unroll
                        for (int g = 0; g < JG / 4; g++) {
                            float4 v = bs[k * TQ + g * 16 + tc];
                            b[g * 4] = v.x; b[g * 4 + 1] = v.y; b[g * 4 + 2] = v.z; b[g * 4 + 3] = v.w;
                        }
                    }
#pragma unroll
                    for (int i = 0; i < R; i++)
#pragma unroll
                        for (int j = 0; j < JG; j++) acc[i][jg + j] = fmaf(a[i], b[j], acc[i][jg + j]);
                }
            }
        }
    }
    asm volatile("cp.async.wait_all;");

    // the plain epilogue (every split product, most others) with `ep` a constant 0, so the
    // fused cases are not inlined 64 times (measured: 256³ 0.0189 → 0.0169 ms). alpha · acc
    // is rounded on its own (`__fmul_rn`) as in gemm.cu's kernel: contracting it into
    // `v + beta · C` gave other bits with beta ≠ 0
    if (ep == 0) {
#pragma unroll
        for (int i = 0; i < R; i++) {
            int gm = m0 + (i / 4) * 64 + tr * 4 + i % 4;
            if (gm >= M) continue;
#pragma unroll
            if (!TB) {
#pragma unroll
                for (int g = 0; g < R / 4; g++) {
                    int gn = n0 + g * 64 + tc * 4;
                    long long e = (long long)gm * ldc + gn;
                    if (gn + 3 < N && aligned16(C + e)) {
                        float4 v = make_float4(__fmul_rn(alpha, acc[i][4 * g]), __fmul_rn(alpha, acc[i][4 * g + 1]), __fmul_rn(alpha, acc[i][4 * g + 2]), __fmul_rn(alpha, acc[i][4 * g + 3]));
                        epilogue4(C, e, v, beta, 0, e0, e1, e2, p, keep_scale, seed, rope_t, rope_half, rope_cols);
                    } else {
#pragma unroll
                        for (int j = 0; j < 4; j++)
                            if (gn + j < N) epilogue(C, e + j, __fmul_rn(alpha, acc[i][4 * g + j]), beta, 0, e0, e1, e2, p, keep_scale, seed, rope_t, rope_half, rope_cols);
                    }
                }
                continue;
            }
#pragma unroll
            for (int j = 0; j < R; j++) {
                int gn = n0 + (TB ? tc + 16 * j : (j / 4) * 64 + tc * 4 + j % 4);
                if (gn >= N) continue;
                epilogue(C, (long long)gm * ldc + gn, __fmul_rn(alpha, acc[i][j]), beta, 0, e0, e1, e2, p, keep_scale, seed, rope_t, rope_half, rope_cols);
            }
        }
        return;
    }
#pragma unroll
    for (int i = 0; i < R; i++) {
        int gm = m0 + (i / 4) * 64 + tr * 4 + i % 4;
        if (gm >= M) continue;
#pragma unroll
        for (int j = 0; j < R; j++) {
            int gn = n0 + (TB ? tc + 16 * j : (j / 4) * 64 + tc * 4 + j % 4);
            if (gn >= N) continue;
            epilogue(C, (long long)gm * ldc + gn, __fmul_rn(alpha, acc[i][j]), beta, EPI_ARGS);
        }
    }
}

// 128 × 128 tiles: two blocks per SM (≤ 128 registers, 32 KiB shared each); 64 × 64 tiles:
// four (≤ 64 registers, 16 KiB).
#define GEMM_PIPE_ENTRY(name, tm, minb, ta, tb)                                                                    \
    extern "C" __global__ void __launch_bounds__(256, minb)                                                        \
        name(int M, int N, int K, const float* A, int lda, const float* B, int ldb, float* C, int ldc, long long sa, \
             long long sb, long long sc, float alpha, float beta, int splits, int kchunk, EPI_PARAMS) {             \
        gemm_pipe_tile<tm, ta, tb>(M, N, K, A, lda, B, ldb, C, ldc, sa, sb, sc, alpha, beta, splits, kchunk, EPI_ARGS); \
    }

GEMM_PIPE_ENTRY(gemm_pipe_nn, 128, 2, false, false)
GEMM_PIPE_ENTRY(gemm_pipe_nt, 128, 2, false, true)
GEMM_PIPE_ENTRY(gemm_pipe_tn, 128, 2, true, false)
GEMM_PIPE_ENTRY(gemm_pipe_tt, 128, 2, true, true)
GEMM_PIPE_ENTRY(gemm_pipe64_nn, 64, 4, false, false)
GEMM_PIPE_ENTRY(gemm_pipe64_nt, 64, 4, false, true)
GEMM_PIPE_ENTRY(gemm_pipe64_tn, 64, 4, true, false)
GEMM_PIPE_ENTRY(gemm_pipe64_tt, 64, 4, true, true)
