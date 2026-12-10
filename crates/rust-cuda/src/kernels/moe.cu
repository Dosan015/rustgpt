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
// probabilities (ties: the lower expert) give chosen[r·k + j] and the weights
// w[r·k + j] = p / Σ_chosen p. One thread per token.
extern "C" __global__ void moe_route(float* probs, int n, int E, int k, u32* chosen, float* w) {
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
            if (best < 0 || p[e] > bv) {  // strict: ties keep the lower expert; NaN never wins
                best = e;
                bv = p[e];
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

// xg[p] = x[token of sorted[p]]: the experts' input rows, [nk, d].
extern "C" __global__ void moe_gather(const float* __restrict__ x, const u32* __restrict__ sorted, u64 nk, int k, int d, float* __restrict__ xg) {
    GRID_LOOP(i, nk * d) {
        u64 p = i / d, c = i % d;
        xg[i] = x[(u64)(sorted[p] / k) * d + c];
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
// dyg[p] = w[s]·dout[r] and dw[s] = dout[r]·yg[p] (a fixed-order tree sum).
extern "C" __global__ void moe_combine_backward(const float* __restrict__ dout, const float* __restrict__ yg, const float* __restrict__ w,
                                                const u32* __restrict__ sorted, int k, int d, float* __restrict__ dyg, float* __restrict__ dw) {
    __shared__ float red[MOE_THREADS];
    const u64 p = blockIdx.x;
    const u32 s = sorted[p];
    const u64 r = s / k;
    const float ws = w[s];
    float dot = 0.0f;
    for (int c = threadIdx.x; c < d; c += MOE_THREADS) {
        float g = dout[r * d + c];
        dyg[p * d + c] = ws * g;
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
