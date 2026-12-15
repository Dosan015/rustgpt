// Single-precision GEMM with a cp.async pipeline (compute capability 8.0+): the product of
// gemm.cu (same arguments, batch strides, split-K and epilogues) with its shared tiles filled
// by 16-byte `cp.async.cg` copies straight from global memory, 3 stages of 16 k (PBK), one
// barrier per step; the copies ask L2 to fetch whole 128-byte lines (`L2::128B`), since each
// row of A (and of B with TB) gives only 64 bytes per step. Every output still sums its
// products in ascending k with one fmaf each, so for the same split the bits equal gemm.cu's
// (zero-filled k beyond a split's end only add exact zeros).
// Measured on an L40S (2026-12-15) against 4 stages of 8 k: the L2 hint 4–7% faster (NN and
// NT), 16-k steps 2–8% more (NN 1024³ 0.0748 → 0.0720 ms, NT 4096³ −2%); 2 stages of 16 k
// were slower than 3. 48 KiB of shared memory for 128 × 128 tiles (two blocks per SM).
//
// A copy cannot transpose, so each operand keeps the layout of its quads in memory:
//   A (M×K, !TA): [row][PBK/4 quads along k] read as quads along k, a quarter step at a time;
//   A (K×M,  TA): [k][TM/4 quads along m]    read as quads along m (gemm.cu's layout);
//   B (K×N, !TB): [k][TM/4 quads along n]    read as quads along n (gemm.cu's layout);
//   B (N×K,  TB): [PBK/4][n % 4][n / 4]      read as quads along k: column n = 4a + b sits at
//                                            b·TM/4 + a, so the threads tc of a warp, which want
//                                            the columns 4·tc + b, read consecutive quads.
// (Two other TB layouts were measured on an L40S, 2026-12-15, and dropped: B transposed into
// a [k][n] tile, through registers one step ahead or from the cp.async stage, read like !TB.
// Both were 15% slower at 1024³ with split-K, whose stores lose the coalescing of tc + 16·j,
// and no faster elsewhere.)
// (Before that, TB columns were tc + 16·j, read from [half][n]: same speed in the main loop,
// but no float4 stores. An XOR swizzle of the TB quads, meant against bank conflicts of the
// copies, was 2–3% slower.)
// The rows of a thread are (i / 4)·64 + tr·4 + i % 4; its columns (j / 4)·64 + tc·4 + j % 4.
// The plain epilogue writes the four columns tc·4 … +3 as one float4 where C allows it
// (NN 1024³ split in 4: 0.088 → 0.074 ms). Tiles are TM × TN (128 × 128, 64 × 64 or 256 × 128)
// per 256 threads, TM/16 × TN/16 outputs each.
// 256 × 128 (one block per SM, 72 KiB of dynamic shared memory, 250 registers, measured on an
// L40S, 2026-12-15): alone 8192³ NN 33.6 → 29.4 ms, NT 38.9 → 31.0 ms; next to other kernels
// it is faster only within one wave (ops.rs uses it there). Warp tiles (lanes 2 × 16, 4 × 8,
// 8 × 4 instead of 16 rows of threads) were measured the same day and gave nothing (±2%).
// 128 × 256 was slower than 256 × 128 everywhere.
//
// Needs lda, ldb, the batch strides and the offsets of A and B to be multiples of 4 (16-byte
// aligned quads; ops.rs checks it). Partial quads at the ends of rows, at K and at a split's
// end are copied with a smaller source size and the rest zero-filled.

#define PIPE_STAGES 3
#define PBK 16

__device__ __forceinline__ void pipe_copy(float4* dst, const float* src, int floats) {
    unsigned d = (unsigned)__cvta_generic_to_shared(dst);
    asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16, %2;" ::"r"(d), "l"(src), "r"(floats * 4));
}

template <int TM, int TN, bool TA, bool TB>
__device__ __forceinline__ void gemm_pipe_tile(int M, int N, int K, const float* __restrict__ A, int lda,
                                               const float* __restrict__ B, int ldb, float* __restrict__ C, int ldc,
                                               long long sa, long long sb, long long sc, float alpha, float beta,
                                               int splits, int kchunk, float4* smem, EPI_PARAMS) {
    constexpr int R = TM / 16, RN = TN / 16;    // outputs per thread along m and n
    constexpr int Q = TM * PBK / 4, QB = TN * PBK / 4;  // quads of A and of B per stage
    constexpr int TQ = TM / 4, TQB = TN / 4;    // quads per row of a [k][…] tile of A, of B
    constexpr int H = PBK / 4;                  // quads per row of a [row][…] tile (along k)
    constexpr int PER = (Q + QB) / 256;         // quads each thread copies per step
    // TB, 128 × 128: two B quads live at a time (measured: faster than 4, as fast as 1); 64 × 64:
    // all four (fewest spills)
    constexpr int JG = TB && RN >= 8 ? 2 : RN;
    float4 (*As)[Q] = reinterpret_cast<float4 (*)[Q]>(smem);
    float4 (*Bs)[QB] = reinterpret_cast<float4 (*)[QB]>(smem + PIPE_STAGES * Q);

    const int tid = threadIdx.x;
    const int tr = tid / 16, tc = tid % 16;
    const int z = blockIdx.z;
    const int batch = z / splits, split = z % splits;
    const int m0 = blockIdx.y * TM, n0 = blockIdx.x * TN;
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
            int gm = m0 + q / H, gk = k0 + 4 * (q % H);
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
            int gk = k0 + q / TQB, gn = n0 + 4 * (q % TQB);
            int f = gk < kend ? max(0, min(4, N - gn)) : 0;
            pipe_copy(&Bs[s][q], f ? B + (long long)gk * ldb + gn : B, f);
        } else {
            int n = q / H, h = q % H;
            int gn = n0 + n, gk = k0 + 4 * h;
            int f = gn < N ? max(0, min(4, kend - gk)) : 0;
            pipe_copy(&Bs[s][h * TN + (n % 4) * TQB + n / 4], f ? B + (long long)gn * ldb + gk : B, f);
        }
    };
    auto issue = [&](int step) {
        const int k0 = kbegin + step * PBK, s = step % PIPE_STAGES;
        if (PER == 1) {
            if (tid < Q) copy_a(s, k0, tid);
            else copy_b(s, k0, tid - Q);
        } else {
#pragma unroll
            for (int r = 0; r < PER; r++) {
                if (256 * r < Q) copy_a(s, k0, tid + 256 * r);
                else copy_b(s, k0, tid + 256 * r - Q);
            }
        }
    };

    float acc[R][RN];
#pragma unroll
    for (int i = 0; i < R; i++)
#pragma unroll
        for (int j = 0; j < RN; j++) acc[i][j] = 0.0f;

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
        for (int h = 0; h < H; h++) {
            float4 aq[R];
            if (!TA) {
#pragma unroll
                for (int i = 0; i < R; i++) aq[i] = as[((i / 4) * 64 + tr * 4 + i % 4) * H + h];
            }
#pragma unroll
            for (int jg = 0; jg < RN; jg += JG) {
                float4 bq[JG];
                if (TB) {
#pragma unroll
                    for (int j = 0; j < JG; j++) bq[j] = bs[h * TN + ((jg + j) % 4) * TQB + ((jg + j) / 4) * 16 + tc];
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
                            float4 v = bs[k * TQB + g * 16 + tc];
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
            for (int g = 0; g < RN / 4; g++) {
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
        }
        return;
    }
#pragma unroll
    for (int i = 0; i < R; i++) {
        int gm = m0 + (i / 4) * 64 + tr * 4 + i % 4;
        if (gm >= M) continue;
#pragma unroll
        for (int j = 0; j < RN; j++) {
            int gn = n0 + (j / 4) * 64 + tc * 4 + j % 4;
            if (gn >= N) continue;
            epilogue(C, (long long)gm * ldc + gn, __fmul_rn(alpha, acc[i][j]), beta, EPI_ARGS);
        }
    }
}

// 128 × 128 tiles: two blocks per SM (≤ 128 registers, 48 KiB static shared memory each);
// 64 × 64 tiles: four (≤ 64 registers, 24 KiB); 256 × 128 tiles: one (≤ 255 registers, 72 KiB
// of dynamic shared memory, which ops.rs allows and passes at launch).
#define GEMM_PIPE_ENTRY(name, tm, tn, minb, ta, tb)                                                                \
    extern "C" __global__ void __launch_bounds__(256, minb)                                                        \
        name(int M, int N, int K, const float* A, int lda, const float* B, int ldb, float* C, int ldc, long long sa, \
             long long sb, long long sc, float alpha, float beta, int splits, int kchunk, EPI_PARAMS) {             \
        __shared__ float4 smem[PIPE_STAGES * (tm + tn) * PBK / 4];                                                 \
        gemm_pipe_tile<tm, tn, ta, tb>(M, N, K, A, lda, B, ldb, C, ldc, sa, sb, sc, alpha, beta, splits, kchunk, smem, EPI_ARGS); \
    }
#define GEMM_PIPE_ENTRY_DYN(name, tm, tn, minb, ta, tb)                                                            \
    extern "C" __global__ void __launch_bounds__(256, minb)                                                        \
        name(int M, int N, int K, const float* A, int lda, const float* B, int ldb, float* C, int ldc, long long sa, \
             long long sb, long long sc, float alpha, float beta, int splits, int kchunk, EPI_PARAMS) {             \
        extern __shared__ float4 smem_dyn[];                                                                       \
        gemm_pipe_tile<tm, tn, ta, tb>(M, N, K, A, lda, B, ldb, C, ldc, sa, sb, sc, alpha, beta, splits, kchunk, smem_dyn, EPI_ARGS); \
    }

GEMM_PIPE_ENTRY(gemm_pipe_nn, 128, 128, 2, false, false)
GEMM_PIPE_ENTRY(gemm_pipe_nt, 128, 128, 2, false, true)
GEMM_PIPE_ENTRY(gemm_pipe_tn, 128, 128, 2, true, false)
GEMM_PIPE_ENTRY(gemm_pipe_tt, 128, 128, 2, true, true)
GEMM_PIPE_ENTRY(gemm_pipe64_nn, 64, 64, 4, false, false)
GEMM_PIPE_ENTRY(gemm_pipe64_nt, 64, 64, 4, false, true)
GEMM_PIPE_ENTRY(gemm_pipe64_tn, 64, 64, 4, true, false)
GEMM_PIPE_ENTRY(gemm_pipe64_tt, 64, 64, 4, true, true)
GEMM_PIPE_ENTRY_DYN(gemm_pipe256_nn, 256, 128, 1, false, false)
GEMM_PIPE_ENTRY_DYN(gemm_pipe256_nt, 256, 128, 1, false, true)
GEMM_PIPE_ENTRY_DYN(gemm_pipe256_tn, 256, 128, 1, true, false)
GEMM_PIPE_ENTRY_DYN(gemm_pipe256_tt, 256, 128, 1, true, true)
