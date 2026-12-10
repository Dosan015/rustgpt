// Mixture of experts (stage A3.2, SPEC §5e): routing, dispatch and combination for
// `GpuModel`, as `rust_gpt::transformer::MixtureOfExperts` computes them (compiled after
// ops.cu). Every kernel writes each output once in a fixed order: no atomics, so a run repeats
// bit for bit. The expert products themselves are ordinary GEMMs on contiguous row blocks.
//
// Layouts: n tokens, E experts, k experts per token; a token's slots are s = r·k + j in the
// order of its top-k (largest probability first). The slots sorted by (expert, token) give
// each expert a contiguous block of rows: sorted[p] is the slot at sorted position p, and
// pos[s] the position of slot s.

typedef unsigned int u32;

#define MOE_THREADS 256

// probs (the router logits [n, E]) become their softmax in place; then each token's k largest
// scores p_e + bias_e (bias may be null: p; ties: the lower expert) give chosen[r·k + j] and the
// weights w[r·k + j] = p / Σ_chosen p. One thread per token.
extern "C" __global__ void moe_route(float* probs, int n, int E, int k, u32* chosen, float* w, const float* bias) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= n) return;
    float* p = probs + (long long)r * E;
    float m = __int_as_float(0xff800000);
    for (int e = 0; e < E; e++) m = fmaxf(m, p[e]);
    float s = 0.0f;
    for (int e = 0; e < E; e++) {
        float v = expf(p[e] - m);
        p[e] = v;
        s += v;
    }
    float inv = 1.0f / s;
    for (int e = 0; e < E; e++) p[e] *= inv;
    float denom = 0.0f;
    u32* c = chosen + (long long)r * k;
    for (int j = 0; j < k; j++) {
        int best = -1;
        float bv = 0.0f;
        for (int e = 0; e < E; e++) {
            bool taken = false;
            for (int i = 0; i < j; i++) taken |= c[i] == (u32)e;
            if (taken) continue;
            const float score = bias ? __fadd_rn(p[e], bias[e]) : p[e];
            if (best < 0 || score > bv) {  // strict: ties keep the lower expert; NaN never wins
                best = e;
                bv = score;
            }
        }
        c[j] = (u32)best;
        denom += p[best];
    }
    for (int j = 0; j < k; j++) w[(long long)r * k + j] = p[c[j]] / denom;
}

// counts[e] = number of slots routed to expert e. One block per expert.
extern "C" __global__ void moe_count(const u32* chosen, int nk, int* counts) {
    __shared__ int red[MOE_THREADS];
    const u32 e = blockIdx.x;
    int c = 0;
    for (int i = threadIdx.x; i < nk; i += MOE_THREADS) c += chosen[i] == e;
    red[threadIdx.x] = c;
    __syncthreads();
    for (int s = MOE_THREADS / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) red[threadIdx.x] += red[threadIdx.x + s];
        __syncthreads();
    }
    if (threadIdx.x == 0) counts[e] = red[0];
}

// load[e] += counts[e]: a training step's routing slots per expert.
extern "C" __global__ void moe_add_load(const int* counts, int E, int* load) {
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e < E) load[e] += counts[e];
}

// The tables of the grouped products from the counts (one thread; experts and tiles are few):
// table[0..E] = offsets, table[E] = nk, then cap row tiles (expert, first row, end row) of at
// most `tile` rows inside one expert's block; unused tiles are empty (0, 0, 0).
extern "C" __global__ void moe_plan(const int* counts, int E, int tile, int cap, int* table) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    int at = 0;
    for (int e = 0; e < E; e++) {
        table[e] = at;
        at += counts[e];
    }
    table[E] = at;
    int* tiles = table + E + 1;
    int t = 0;
    for (int e = 0; e < E; e++) {
        const int c = counts[e], first = table[e];
        for (int r = 0; r < c && t < cap; r += tile, t++) {
            tiles[3 * t] = e;
            tiles[3 * t + 1] = first + r;
            tiles[3 * t + 2] = first + min(c, r + tile);
        }
    }
    for (; t < cap; t++) tiles[3 * t] = tiles[3 * t + 1] = tiles[3 * t + 2] = 0;
}

// aux[e] = (float)(coef · counts[e] / slots) in double (as the host computed it).
extern "C" __global__ void moe_aux(const int* counts, int E, double coef, double slots, float* aux) {
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e < E) aux[e] = (float)(coef * (double)counts[e] / slots);
}

// The slots of expert e (one block each) in ascending slot order, written from offsets[e] on:
// sorted[offsets[e] + rank] = s and pos[s] = offsets[e] + rank (a stable compaction).
extern "C" __global__ void moe_order(const u32* chosen, int nk, const int* offsets, u32* sorted, u32* pos) {
    __shared__ int warp_sum[MOE_THREADS / 32];
    const u32 e = blockIdx.x;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int running = offsets[e];
    for (int start = 0; start < nk; start += MOE_THREADS) {
        int i = start + threadIdx.x;
        bool mine = i < nk && chosen[i] == e;
        unsigned ballot = __ballot_sync(0xffffffffu, mine);
        int before = __popc(ballot & ((1u << lane) - 1));
        if (lane == 0) warp_sum[warp] = __popc(ballot);
        __syncthreads();
        int base = running;
        for (int w = 0; w < warp; w++) base += warp_sum[w];
        if (mine) {
            sorted[base + before] = (u32)i;
            pos[i] = (u32)(base + before);
        }
        int total = 0;
        for (int w = 0; w < MOE_THREADS / 32; w++) total += warp_sum[w];
        running += total;
        __syncthreads();  // warp_sum is rewritten by the next chunk
    }
}

// xg[p] = x[token of sorted[p]]: the experts' input rows, [nk, d] (f32, or bf16 if bf).
extern "C" __global__ void moe_gather(const void* __restrict__ x, const u32* __restrict__ sorted, u64 nk, int k, int d, void* __restrict__ xg, int bf) {
    GRID_LOOP(i, nk * d) {
        u64 p = i / d, c = i % d;
        u64 from = (u64)(sorted[p] / k) * d + c;
        if (bf) reinterpret_cast<u16*>(xg)[i] = reinterpret_cast<const u16*>(x)[from];
        else reinterpret_cast<float*>(xg)[i] = reinterpret_cast<const float*>(x)[from];
    }
}

// The slot of token r with the t-th smallest expert (a token's experts are distinct).
__device__ __forceinline__ int moe_slot_by_expert(const u32* chosen, u64 r, int k, int t) {
    int slot = -1;
    u32 last = 0;
    for (int step = 0; step <= t; step++) {
        int best = -1;
        for (int j = 0; j < k; j++) {
            u32 e = chosen[r * k + j];
            if ((step == 0 || e > last) && (best < 0 || e < chosen[r * k + best])) best = j;
        }
        last = chosen[r * k + best];
        slot = best;
    }
    return (int)(r * k) + slot;
}

// out[r] = Σ_j w[s]·yg[pos[s]] over token r's slots in ascending expert order (the CPU adds
// the experts' outputs in that order), [n, d].
extern "C" __global__ void moe_combine(const float* __restrict__ yg, const u32* __restrict__ chosen, const float* __restrict__ w,
                                       const u32* __restrict__ pos, u64 n, int k, int d, float* __restrict__ out) {
    GRID_LOOP(i, n * d) {
        u64 r = i / d, c = i % d;
        float acc = 0.0f;
        for (int t = 0; t < k; t++) {
            int s = moe_slot_by_expert(chosen, r, k, t);
            float v = yg[(u64)pos[s] * d + c] * w[s];
            acc = t == 0 ? v : acc + v;
        }
        out[i] = acc;
    }
}

// For each sorted position p (one block of MOE_THREADS): with s = sorted[p] and its token r,
// dyg[p] = w[s]·dout[r] and dw[s] = dout[r]·yg[p] (a fixed-order tree sum). dout is bf16 if
// flags & 1, dyg is written in bf16 (rounded once) if flags & 2.
extern "C" __global__ void moe_combine_backward(const void* __restrict__ dout_v, const float* __restrict__ yg, const float* __restrict__ w,
                                                const u32* __restrict__ sorted, int k, int d, void* __restrict__ dyg_v, float* __restrict__ dw,
                                                int flags) {
    __shared__ float red[MOE_THREADS];
    const u64 p = blockIdx.x;
    const u32 s = sorted[p];
    const u64 r = s / k;
    const float ws = w[s];
    float dot = 0.0f;
    for (int c = threadIdx.x; c < d; c += MOE_THREADS) {
        float g = flags & 1 ? bf16_f(reinterpret_cast<const u16*>(dout_v)[r * d + c]) : reinterpret_cast<const float*>(dout_v)[r * d + c];
        if (flags & 2) reinterpret_cast<u16*>(dyg_v)[p * d + c] = bf16_rn(ws * g);
        else reinterpret_cast<float*>(dyg_v)[p * d + c] = ws * g;
        dot += g * yg[p * d + c];
    }
    red[threadIdx.x] = dot;
    __syncthreads();
    for (int h = MOE_THREADS / 2; h > 0; h >>= 1) {
        if (threadIdx.x < h) red[threadIdx.x] += red[threadIdx.x + h];
        __syncthreads();
    }
    if (threadIdx.x == 0) dw[s] = red[0];
}

// The gradient of the router logits, one thread per token: through the weights
// w_j = p_j / S (S = Σ_chosen p): dp_i = (dw_i − Σ_j dw_j·w_j) / S for chosen i; plus aux[e]
// for every expert (the load-balancing loss); then the softmax: dl = p·(dp − Σ p·dp).
extern "C" __global__ void moe_router_backward(const float* __restrict__ probs, const u32* __restrict__ chosen, const float* __restrict__ w,
                                               const float* __restrict__ dw, const float* __restrict__ aux, int n, int E, int k,
                                               float* __restrict__ dlogits) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= n) return;
    const float* p = probs + (long long)r * E;
    const u32* c = chosen + (long long)r * k;
    float S = 0.0f, dot = 0.0f;
    for (int j = 0; j < k; j++) {
        S += p[c[j]];
        dot += dw[(long long)r * k + j] * w[(long long)r * k + j];
    }
    float* dl = dlogits + (long long)r * E;
    float t = 0.0f;
    for (int e = 0; e < E; e++) {
        float dp = aux[e];
        for (int j = 0; j < k; j++)
            if (c[j] == (u32)e) dp += (dw[(long long)r * k + j] - dot) / S;
        dl[e] = dp;
        t += p[e] * dp;
    }
    for (int e = 0; e < E; e++) dl[e] = p[e] * (dl[e] - t);
}

// dx[r] (+)= Σ_j dxg[pos[s]] over token r's slots in ascending expert order, [n, d].
extern "C" __global__ void moe_scatter(const float* __restrict__ dxg, const u32* __restrict__ chosen, const u32* __restrict__ pos, u64 n, int k,
                                       int d, float* __restrict__ dx, int accumulate) {
    GRID_LOOP(i, n * d) {
        u64 r = i / d, c = i % d;
        float acc = 0.0f;
        for (int t = 0; t < k; t++) {
            int s = moe_slot_by_expert(chosen, r, k, t);
            float v = dxg[(u64)pos[s] * d + c];
            acc = t == 0 ? v : acc + v;
        }
        dx[i] = accumulate ? dx[i] + acc : acc;
    }
}

// ---- the router's products (bf16 path): logits = x·R, R's gradient, and its input gradient
// fused with moe_scatter. R is [d, E]; experts in groups of ROUTER_E kept in registers. Every
// sum runs in a fixed order (no atomics).
#define ROUTER_E 16

// logits[r, e] = Σ_c x[r, c]·R[c, e], one warp per token: lane l sums the columns c ≡ l (mod
// 32) in ascending order, then a fixed butterfly adds the lanes (lane 0 writes).
extern "C" __global__ void moe_router_logits(const float* __restrict__ x, const float* __restrict__ R, int n, int d, int E, float* __restrict__ logits) {
    const int r = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
    if (r >= n) return;  // whole warps
    const float* xr = x + (long long)r * d;
    for (int e0 = 0; e0 < E; e0 += ROUTER_E) {
        float acc[ROUTER_E];
#pragma unroll
        for (int i = 0; i < ROUTER_E; i++) acc[i] = 0.0f;
        for (int c = lane; c < d; c += 32) {
            const float v = xr[c];
            const float* rc = R + (long long)c * E + e0;
#pragma unroll
            for (int i = 0; i < ROUTER_E; i++)
                if (e0 + i < E) acc[i] = fmaf(v, rc[i], acc[i]);
        }
#pragma unroll
        for (int i = 0; i < ROUTER_E; i++) {
            float s = acc[i];
            for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
            if (lane == 0 && e0 + i < E) logits[(long long)r * E + e0 + i] = s;
        }
    }
}

// partial[chunk][c·E + e] = Σ_r x[r, c]·dl[r, e] over the rows chunk·rows .. +rows (ascending),
// one thread per column c.
extern "C" __global__ void moe_router_weight_partial(const float* __restrict__ x, const float* __restrict__ dl, int n, int d, int E, int rows,
                                                     float* __restrict__ partial) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x, chunk = blockIdx.y;
    if (c >= d) return;
    const int r0 = chunk * rows, r1 = min(n, r0 + rows);
    for (int e0 = 0; e0 < E; e0 += ROUTER_E) {
        float acc[ROUTER_E];
#pragma unroll
        for (int i = 0; i < ROUTER_E; i++) acc[i] = 0.0f;
        for (int r = r0; r < r1; r++) {
            const float v = x[(long long)r * d + c];
            const float* g = dl + (long long)r * E + e0;
#pragma unroll
            for (int i = 0; i < ROUTER_E; i++)
                if (e0 + i < E) acc[i] = fmaf(v, g[i], acc[i]);
        }
#pragma unroll
        for (int i = 0; i < ROUTER_E; i++)
            if (e0 + i < E) partial[((long long)chunk * d + c) * E + e0 + i] = acc[i];
    }
}

// grad[i] += Σ_chunk partial[chunk][i] (chunks in ascending order), i < d·E.
extern "C" __global__ void moe_router_weight_sum(const float* __restrict__ partial, int chunks, int dE, float* __restrict__ grad) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < dE; i += gridDim.x * blockDim.x) {
        float s = partial[i];
        for (int ch = 1; ch < chunks; ch++) s += partial[(long long)ch * dE + i];
        grad[i] += s;
    }
}

// moe_scatter with the router's input gradient: dx[r, c] = Σ_e dl[r, e]·R[c, e] (ascending e)
// + Σ_j dxg[pos[s]] over token r's slots in ascending expert order.
extern "C" __global__ void moe_scatter_router(const float* __restrict__ dxg, const u32* __restrict__ chosen, const u32* __restrict__ pos, u64 n,
                                              int k, int d, const float* __restrict__ dl, const float* __restrict__ R, int E,
                                              float* __restrict__ dx) {
    GRID_LOOP(i, n * d) {
        u64 r = i / d, c = i % d;
        float g = 0.0f;
        for (int e = 0; e < E; e++) g = fmaf(dl[r * E + e], R[c * E + e], g);
        float acc = 0.0f;
        for (int t = 0; t < k; t++) {
            int s = moe_slot_by_expert(chosen, r, k, t);
            float v = dxg[(u64)pos[s] * d + c];
            acc = t == 0 ? v : acc + v;
        }
        dx[i] = g + acc;
    }
}
