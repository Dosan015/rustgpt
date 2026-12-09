// Fused causal attention for head size 64 on the bf16 tensor cores (sm_80+), forward and
// backward, with attention dropout. Q, K, V, O and their gradients are [B, T, H, 64], all f32
// (`flash_*`) or all bf16 (`flash_*_bf16`, the same arithmetic on operands already rounded)
// (the projections' own layout: row i of head bh = b·H + h starts at
// ((b·T + i)·H + h)·64), and lse/delta are [B·H, T]; operands are rounded to bf16 when staged in shared memory, products
// and softmax statistics are f32. The [T, T] probabilities are never stored: the forward
// pass keeps a running max and sum per row (online softmax) and saves only the row's
// log-sum-exp, from which the backward pass recomputes them.
//
// Dropout is the `dropout` kernel's mask on the [BH, T, T] probabilities: element
// (bh, i, j) has index (bh·T + i)·T + j and is kept, scaled by keep_scale, unless
// uniform(seed, index) < p. So the fused and the unfused paths drop the same entries.
//
// Deterministic without atomics: the backward pass runs two kernels, one per key tile
// (dK, dV: a loop over query tiles) and one per query tile (dQ: a loop over key tiles).
//
// Blocks of 128 threads: 4 warps × 16 rows = 64 rows (queries, or keys for dK/dV).
// Every loop visits tiles in a fixed order, so the sums do not depend on the grid.

#define HD 64
#define TQ 64
#define ROW 72  // HD + 8 halves: ldmatrix rows of one phase fall in different banks

typedef unsigned int u32;
typedef unsigned short u16;
#define NEG_INF __int_as_float(0xff800000)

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

__device__ __forceinline__ void mma(float* c, const u32* a, u32 b0, u32 b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// The dropout factor of probability (bh, i, j): 0 or keep_scale (1 without dropout).
__device__ __forceinline__ float keep(u64 seed, float p, float keep_scale, u64 bh, unsigned T, unsigned i, unsigned j) {
    if (p == 0.0f) return 1.0f;
    u64 idx = ((u64)bh * T + i) * T + j;
    return dropped(seed, p, idx) ? 0.0f : keep_scale;
}

// Start of head bh's row 0 in [B, T, ·] with rows rs elements apart (head h at column h·64).
__device__ __forceinline__ u64 head_offset(int bh, unsigned T, unsigned H, unsigned rs) {
    return (u64)(bh / H) * T * rs + (u64)(bh % H) * HD;
}

// Rows row0.. row0+63 of a head (rows rs apart) into shared bf16 [64][ROW]; zeros past T.
// 128 threads, 8 groups of 4 elements each.
__device__ __forceinline__ uint2 pack4(const float* q) {
    float4 v = *reinterpret_cast<const float4*>(q);
    return make_uint2(pack_bf16(v.x, v.y), pack_bf16(v.z, v.w));
}
__device__ __forceinline__ uint2 pack4(const u16* q) { return *reinterpret_cast<const uint2*>(q); }

template <typename E>
__device__ __forceinline__ void stage(u16* dst, const E* __restrict__ src, int row0, int T, unsigned rs) {
#pragma unroll
    for (int it = 0; it < 8; it++) {
        int e = threadIdx.x + it * 128;
        int r = e / 16, c = (e % 16) * 4;
        uint2 v = make_uint2(0, 0);
        if (row0 + r < T) v = pack4(src + (u64)(row0 + r) * rs + c);
        *reinterpret_cast<uint2*>(dst + r * ROW + c) = v;
    }
}

__device__ __forceinline__ float elem(const float* p, u64 i) { return p[i]; }
__device__ __forceinline__ float elem(const u16* p, u64 i) { return __uint_as_float((u32)p[i] << 16); }

// out[0], out[1] = a, b (two consecutive elements, the first at an even index)
__device__ __forceinline__ void put2(float* out, float a, float b) { *reinterpret_cast<float2*>(out) = make_float2(a, b); }
__device__ __forceinline__ void put2(u16* out, float a, float b) { *reinterpret_cast<u32*>(out) = pack_bf16(a, b); }

// A fragments (16 rows from r0, all 64 columns as four k16 chunks) of a row-major tile.
__device__ __forceinline__ void load_a(u32 (&f)[4][4], const u16* tile, int r0) {
    int lane = threadIdx.x & 31, q = lane >> 3, r = lane & 7;
    u32 base = smem_addr(tile);
#pragma unroll
    for (int kc = 0; kc < 4; kc++)
        ldsm_x4(base + 2 * ((r0 + (q & 1) * 8 + r) * ROW + kc * 16 + (q >> 1) * 8), f[kc][0], f[kc][1], f[kc][2], f[kc][3]);
}

// acc[8][4] (16 rows × 64 columns n) = A (16 × 64, fragments) · Bᵀ where B is a row-major
// tile [n][64] in shared memory: "A · tileᵀ", e.g. Q·Kᵀ.
__device__ __forceinline__ void mul_nt(float (&acc)[8][4], const u32 (&a)[4][4], const u16* tile) {
    int lane = threadIdx.x & 31, q = lane >> 3, r = lane & 7;
    u32 base = smem_addr(tile);
#pragma unroll
    for (int i = 0; i < 8; i++)
#pragma unroll
        for (int e = 0; e < 4; e++) acc[i][e] = 0.0f;
#pragma unroll
    for (int kc = 0; kc < 4; kc++) {
#pragma unroll
        for (int nj = 0; nj < 4; nj++) {
            u32 b0, b1, b2, b3;
            ldsm_x4(base + 2 * ((nj * 16 + (q >> 1) * 8 + r) * ROW + kc * 16 + (q & 1) * 8), b0, b1, b2, b3);
            mma(acc[2 * nj], a[kc], b0, b1);
            mma(acc[2 * nj + 1], a[kc], b2, b3);
        }
    }
}

// acc[8][4] (16 × 64) += P (16 × 64 in accumulator layout, converted to bf16) · tile, where
// tile is row-major [64 (k)][64 (n)]: "P · V".
__device__ __forceinline__ void mul_nn(float (&acc)[8][4], const float (&p)[8][4], const u16* tile) {
    int lane = threadIdx.x & 31, q = lane >> 3, r = lane & 7;
    u32 base = smem_addr(tile);
#pragma unroll
    for (int kc = 0; kc < 4; kc++) {
        // the accumulator fragments of columns kc·16.. form the A fragment of chunk kc
        u32 a[4] = {pack_bf16(p[2 * kc][0], p[2 * kc][1]), pack_bf16(p[2 * kc][2], p[2 * kc][3]),
                    pack_bf16(p[2 * kc + 1][0], p[2 * kc + 1][1]), pack_bf16(p[2 * kc + 1][2], p[2 * kc + 1][3])};
#pragma unroll
        for (int nj = 0; nj < 4; nj++) {
            u32 b0, b1, b2, b3;
            ldsm_x4_t(base + 2 * ((kc * 16 + (q & 1) * 8 + r) * ROW + nj * 16 + (q >> 1) * 8), b0, b1, b2, b3);
            mma(acc[2 * nj], a, b0, b1);
            mma(acc[2 * nj + 1], a, b2, b3);
        }
    }
}

// O = dropout(softmax(scale · Q·Kᵀ, causal)) · V and lse = log Σ exp per row.
// Grid: (query tiles, BH).
template <typename E>
__device__ __forceinline__ void flash_forward_t(const E* __restrict__ Q, const E* __restrict__ K, const E* __restrict__ V, E* __restrict__ O,
                                                float* __restrict__ lse, unsigned T, unsigned H, unsigned rs, unsigned rso, float scale, float p,
                                                float keep_scale, u64 seed) {
    // One K/V tile pair at a time. (Double-buffering them with cp.async was measured: no
    // faster, since the loop is bound by the products and exp, and the larger shared memory
    // fits fewer blocks per SM.)
    __shared__ __align__(16) u16 Qs[TQ * ROW], Ks[TQ * ROW], Vs[TQ * ROW];
    const int qt = blockIdx.x, bh = blockIdx.y, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = lane >> 2, t = lane & 3;
    const u64 off = head_offset(bh, T, H, rs), offo = head_offset(bh, T, H, rso);
    stage(Qs, Q + off, qt * TQ, T, rs);
    __syncthreads();
    u32 qf[4][4];
    load_a(qf, Qs, warp * 16);
    const int row[2] = {qt * TQ + warp * 16 + g, qt * TQ + warp * 16 + g + 8};
    float m[2] = {NEG_INF, NEG_INF}, l[2] = {0.0f, 0.0f};
    float o[8][4];
#pragma unroll
    for (int i = 0; i < 8; i++)
#pragma unroll
        for (int e = 0; e < 4; e++) o[i][e] = 0.0f;

    for (int kt = 0; kt <= qt; kt++) {
        __syncthreads();  // the previous tiles are no longer read
        stage(Ks, K + off, kt * TQ, T, rs);
        stage(Vs, V + off, kt * TQ, T, rs);
        __syncthreads();
        float s[8][4];
        mul_nt(s, qf, Ks);
        float mx[2] = {NEG_INF, NEG_INF};
#pragma unroll
        for (int nt = 0; nt < 8; nt++)
#pragma unroll
            for (int e = 0; e < 4; e++) {
                int j = kt * TQ + nt * 8 + 2 * t + (e & 1);
                float v = (j > row[e >> 1] || j >= (int)T) ? NEG_INF : s[nt][e] * scale;
                s[nt][e] = v;
                mx[e >> 1] = fmaxf(mx[e >> 1], v);
            }
#pragma unroll
        for (int h = 0; h < 2; h++) {
            mx[h] = fmaxf(mx[h], __shfl_xor_sync(0xffffffff, mx[h], 1));
            mx[h] = fmaxf(mx[h], __shfl_xor_sync(0xffffffff, mx[h], 2));
        }
        float corr[2], sum[2] = {0.0f, 0.0f};
#pragma unroll
        for (int h = 0; h < 2; h++) {
            float mn = fmaxf(m[h], mx[h]);
            corr[h] = m[h] == NEG_INF ? 0.0f : expf(m[h] - mn);
            m[h] = mn;
        }
#pragma unroll
        for (int nt = 0; nt < 8; nt++)
#pragma unroll
            for (int e = 0; e < 4; e++) {
                int h = e >> 1;
                float pr = s[nt][e] == NEG_INF ? 0.0f : expf(s[nt][e] - m[h]);
                sum[h] += pr;
                int j = kt * TQ + nt * 8 + 2 * t + (e & 1);
                s[nt][e] = pr * keep(seed, p, keep_scale, bh, T, row[h], j);
            }
#pragma unroll
        for (int h = 0; h < 2; h++) {
            sum[h] += __shfl_xor_sync(0xffffffff, sum[h], 1);
            sum[h] += __shfl_xor_sync(0xffffffff, sum[h], 2);
            l[h] = l[h] * corr[h] + sum[h];
        }
#pragma unroll
        for (int nt = 0; nt < 8; nt++)
#pragma unroll
            for (int e = 0; e < 4; e++) o[nt][e] *= corr[e >> 1];
        mul_nn(o, s, Vs);
    }
#pragma unroll
    for (int h = 0; h < 2; h++) {
        if (row[h] >= (int)T) continue;
        float inv = 1.0f / l[h];
        E* out = O + offo + (u64)row[h] * rso;
#pragma unroll
        for (int nt = 0; nt < 8; nt++) put2(out + nt * 8 + 2 * t, o[nt][2 * h] * inv, o[nt][2 * h + 1] * inv);
        if (t == 0) lse[(u64)bh * T + row[h]] = m[h] + logf(l[h]);
    }
}

// delta[bh, i] = Σ_d dO · O of row i of head bh (= Σ_j P̃·dP̃ of the row), one warp per row.
template <typename E>
__device__ __forceinline__ void flash_delta_t(const E* __restrict__ dO, const E* __restrict__ O, float* __restrict__ delta, u64 rows,
                                              unsigned T, unsigned H, unsigned rso) {
    u64 r = (u64)blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    int lane = threadIdx.x & 31;
    if (r >= rows) return;
    u64 at = head_offset((int)(r / T), T, H, rso) + (r % T) * rso;
    float s = elem(dO, at + lane) * elem(O, at + lane) + elem(dO, at + lane + 32) * elem(O, at + lane + 32);
    for (int o = 16; o > 0; o /= 2) s += __shfl_xor_sync(0xffffffff, s, o);
    if (lane == 0) delta[r] = s;
}

// Writes this thread's part of row `pos` of a gradient accumulator (columns nt·8 + 2t + e,
// fragment rows h), times `scale`; with RoPE tables ([T, 32]), rotated back by the inverse
// rotation (the partner column c ± 32 is fragment nt ± 4 of the same thread), as the
// `rope` kernel's inverse would do afterwards.
template <typename E>
__device__ __forceinline__ void store_row(E* out, const float (&acc)[8][4], int h, int t, float scale, int pos, const float* rope_cos,
                                          const float* rope_sin) {
    float v[8][2];
#pragma unroll
    for (int nt = 0; nt < 8; nt++) v[nt][0] = acc[nt][2 * h] * scale, v[nt][1] = acc[nt][2 * h + 1] * scale;
    if (rope_cos) {
        float r[8][2];
#pragma unroll
        for (int nt = 0; nt < 8; nt++)
#pragma unroll
            for (int e = 0; e < 2; e++) {
                int i = (nt & 3) * 8 + 2 * t + e;
                float c = rope_cos[pos * (HD / 2) + i], s = -rope_sin[pos * (HD / 2) + i];
                r[nt][e] = rope_one(v[nt][e], v[nt ^ 4][e], c, s, nt < 4);
            }
#pragma unroll
        for (int nt = 0; nt < 8; nt++) v[nt][0] = r[nt][0], v[nt][1] = r[nt][1];
    }
#pragma unroll
    for (int nt = 0; nt < 8; nt++) put2(out + nt * 8 + 2 * t, v[nt][0], v[nt][1]);
}

// dQ = scale · dS · K, dS = P ∘ (Z ∘ (dO·Vᵀ) − delta). Grid: (query tiles, BH).
template <typename E>
__device__ __forceinline__ void flash_backward_dq_t(const E* __restrict__ Q, const E* __restrict__ K, const E* __restrict__ V, const E* __restrict__ dO,
                                                    const float* __restrict__ lse, const float* __restrict__ delta, E* __restrict__ dQ, unsigned T,
                                                    unsigned H, unsigned rs, unsigned rso, float scale, float p, float keep_scale, u64 seed,
                                                    const float* __restrict__ rope_cos, const float* __restrict__ rope_sin) {
    __shared__ __align__(16) u16 Qs[TQ * ROW], Ks[TQ * ROW], Vs[TQ * ROW];
    const int qt = blockIdx.x, bh = blockIdx.y, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = lane >> 2, t = lane & 3;
    const u64 off = head_offset(bh, T, H, rs), offo = head_offset(bh, T, H, rso);
    u32 qf[4][4], df[4][4];
    stage(Qs, Q + off, qt * TQ, T, rs);
    stage(Ks, dO + offo, qt * TQ, T, rso);  // dO staged in Ks for its fragments
    __syncthreads();
    load_a(qf, Qs, warp * 16);
    load_a(df, Ks, warp * 16);
    const int row[2] = {qt * TQ + warp * 16 + g, qt * TQ + warp * 16 + g + 8};
    float ls[2], dl[2];
#pragma unroll
    for (int h = 0; h < 2; h++) {
        bool in = row[h] < (int)T;
        ls[h] = in ? lse[(u64)bh * T + row[h]] : 0.0f;
        dl[h] = in ? delta[(u64)bh * T + row[h]] : 0.0f;
    }
    float dq[8][4];
#pragma unroll
    for (int i = 0; i < 8; i++)
#pragma unroll
        for (int e = 0; e < 4; e++) dq[i][e] = 0.0f;
    for (int kt = 0; kt <= qt; kt++) {
        __syncthreads();
        stage(Ks, K + off, kt * TQ, T, rs);
        stage(Vs, V + off, kt * TQ, T, rs);
        __syncthreads();
        float s[8][4], dp[8][4];
        mul_nt(s, qf, Ks);
        mul_nt(dp, df, Vs);
#pragma unroll
        for (int nt = 0; nt < 8; nt++)
#pragma unroll
            for (int e = 0; e < 4; e++) {
                int h = e >> 1, j = kt * TQ + nt * 8 + 2 * t + (e & 1);
                bool masked = j > row[h] || j >= (int)T || row[h] >= (int)T;
                float pr = masked ? 0.0f : expf(s[nt][e] * scale - ls[h]);
                float z = masked ? 0.0f : keep(seed, p, keep_scale, bh, T, row[h], j);
                s[nt][e] = pr * (z * dp[nt][e] - dl[h]);
            }
        mul_nn(dq, s, Ks);
    }
#pragma unroll
    for (int h = 0; h < 2; h++) {
        if (row[h] >= (int)T) continue;
        E* out = dQ + off + (u64)row[h] * rs;
        store_row(out, dq, h, t, scale, row[h], rope_cos, rope_sin);
    }
}

// dV = (Z ∘ P)ᵀ · dO and dK = scale · dSᵀ · Q, computed transposed (rows are keys).
// Grid: (key tiles, BH).
template <typename E>
__device__ __forceinline__ void flash_backward_dkv_t(const E* __restrict__ Q, const E* __restrict__ K, const E* __restrict__ V,
                                                     const E* __restrict__ dO, const float* __restrict__ lse, const float* __restrict__ delta,
                                                     E* __restrict__ dK, E* __restrict__ dV, unsigned T, unsigned H, unsigned rs,
                                                     unsigned rso, float scale, float p, float keep_scale, u64 seed,
                                                     const float* __restrict__ rope_cos, const float* __restrict__ rope_sin) {
    __shared__ __align__(16) u16 Qs[TQ * ROW], Ds[TQ * ROW];
    __shared__ float ls[TQ], dl[TQ];
    const int kt = blockIdx.x, bh = blockIdx.y, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = lane >> 2, t = lane & 3;
    const u64 off = head_offset(bh, T, H, rs), offo = head_offset(bh, T, H, rso);
    const int nq = (T + TQ - 1) / TQ;
    u32 kf[4][4], vf[4][4];
    stage(Qs, K + off, kt * TQ, T, rs);
    stage(Ds, V + off, kt * TQ, T, rs);
    __syncthreads();
    load_a(kf, Qs, warp * 16);
    load_a(vf, Ds, warp * 16);
    const int key[2] = {kt * TQ + warp * 16 + g, kt * TQ + warp * 16 + g + 8};
    float dk[8][4], dv[8][4];
#pragma unroll
    for (int i = 0; i < 8; i++)
#pragma unroll
        for (int e = 0; e < 4; e++) dk[i][e] = dv[i][e] = 0.0f;
    for (int qt = kt; qt < nq; qt++) {
        __syncthreads();
        stage(Qs, Q + off, qt * TQ, T, rs);
        stage(Ds, dO + offo, qt * TQ, T, rso);
        if (threadIdx.x < TQ) {
            int i = qt * TQ + threadIdx.x;
            ls[threadIdx.x] = i < (int)T ? lse[(u64)bh * T + i] : 0.0f;
            dl[threadIdx.x] = i < (int)T ? delta[(u64)bh * T + i] : 0.0f;
        }
        __syncthreads();
        float s[8][4], dp[8][4];
        mul_nt(s, kf, Qs);   // Sᵀ: rows keys, columns queries
        mul_nt(dp, vf, Ds);  // dP̃ᵀ = V · dOᵀ
#pragma unroll
        for (int nt = 0; nt < 8; nt++)
#pragma unroll
            for (int e = 0; e < 4; e++) {
                int h = e >> 1, c = nt * 8 + 2 * t + (e & 1), i = qt * TQ + c;
                bool masked = i < key[h] || i >= (int)T || key[h] >= (int)T;
                float pr = masked ? 0.0f : expf(s[nt][e] * scale - ls[c]);
                float z = masked ? 0.0f : keep(seed, p, keep_scale, bh, T, i, key[h]);
                s[nt][e] = pr * z;                        // P̃ᵀ
                dp[nt][e] = pr * (z * dp[nt][e] - dl[c]);  // dSᵀ
            }
        mul_nn(dv, s, Ds);
        mul_nn(dk, dp, Qs);
    }
#pragma unroll
    for (int h = 0; h < 2; h++) {
        if (key[h] >= (int)T) continue;
        E* ok = dK + off + (u64)key[h] * rs;
        E* ov = dV + off + (u64)key[h] * rs;
        store_row(ok, dk, h, t, scale, key[h], rope_cos, rope_sin);
#pragma unroll
        for (int nt = 0; nt < 8; nt++) put2(ov + nt * 8 + 2 * t, dv[nt][2 * h], dv[nt][2 * h + 1]);
    }
}

// Entry points: f32 tensors (flash_*) and bf16 tensors (flash_*_bf16).
#define FLASH_ENTRIES(E, sfx)                                                                                                         \
    extern "C" __global__ void __launch_bounds__(128)                                                                                 \
        flash_forward##sfx(const E* Q, const E* K, const E* V, E* O, float* lse, unsigned T, unsigned H, unsigned rs, unsigned rso, \
                           float scale, float p, float keep_scale, u64 seed) {                                                        \
        flash_forward_t<E>(Q, K, V, O, lse, T, H, rs, rso, scale, p, keep_scale, seed);                                               \
    }                                                                                                                                 \
    extern "C" __global__ void flash_delta##sfx(const E* dO, const E* O, float* delta, u64 rows, unsigned T, unsigned H, unsigned rso) { \
        flash_delta_t<E>(dO, O, delta, rows, T, H, rso);                                                                              \
    }                                                                                                                                 \
    extern "C" __global__ void __launch_bounds__(128)                                                                                 \
        flash_backward_dq##sfx(const E* Q, const E* K, const E* V, const E* dO, const float* lse, const float* delta, E* dQ,         \
                               unsigned T, unsigned H, unsigned rs, unsigned rso, float scale, float p, float keep_scale, u64 seed,  \
                               const float* rope_cos, const float* rope_sin) {                                                        \
        flash_backward_dq_t<E>(Q, K, V, dO, lse, delta, dQ, T, H, rs, rso, scale, p, keep_scale, seed, rope_cos, rope_sin);          \
    }                                                                                                                                 \
    extern "C" __global__ void __launch_bounds__(128)                                                                                 \
        flash_backward_dkv##sfx(const E* Q, const E* K, const E* V, const E* dO, const float* lse, const float* delta, E* dK, E* dV, \
                                unsigned T, unsigned H, unsigned rs, unsigned rso, float scale, float p, float keep_scale, u64 seed, \
                                const float* rope_cos, const float* rope_sin) {                                                       \
        flash_backward_dkv_t<E>(Q, K, V, dO, lse, delta, dK, dV, T, H, rs, rso, scale, p, keep_scale, seed, rope_cos, rope_sin);     \
    }

FLASH_ENTRIES(float, )
FLASH_ENTRIES(u16, _bf16)
