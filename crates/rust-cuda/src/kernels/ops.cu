// Element-wise, normalisation, attention, loss and optimiser kernels for training.
//
// Conventions: activations are row-major [rows, d]. Reductions use a fixed tree (no atomics),
// so results are deterministic. Row sums (RMSNorm, softmax, cross-entropy) are float: the
// GPU's f64 units run at 1/64 of the f32 rate, and double made these kernels 4–10× slower.
// Only the global gradient norm and the column sums of weight gradients stay in double.

#define NEG_INF __int_as_float(0xff800000)

// ---------------------------------------------------------------- block reductions

// Sum over a block of `blockDim.x` (a multiple of 32, at most 1024) threads, in a fixed
// order; every thread gets the result.
__device__ double block_sum(double v) {
    __shared__ double warp_sums[32];
    __shared__ double total;
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    for (int o = 16; o > 0; o /= 2) v += __shfl_down_sync(0xffffffff, v, o);
    if (lane == 0) warp_sums[warp] = v;
    __syncthreads();
    if (warp == 0) {
        int warps = blockDim.x / 32;
        v = lane < warps ? warp_sums[lane] : 0.0;
        for (int o = 16; o > 0; o /= 2) v += __shfl_down_sync(0xffffffff, v, o);
        if (lane == 0) total = v;
    }
    __syncthreads();
    double r = total;
    __syncthreads();  // `total` and `warp_sums` may be reused by the next call
    return r;
}

// The same fixed reduction tree in float (deterministic, without the slow f64 units).
__device__ float block_sum_f(float v) {
    __shared__ float warp_sums_f[32];
    __shared__ float total_f;
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    for (int o = 16; o > 0; o /= 2) v += __shfl_down_sync(0xffffffff, v, o);
    if (lane == 0) warp_sums_f[warp] = v;
    __syncthreads();
    if (warp == 0) {
        int warps = blockDim.x / 32;
        v = lane < warps ? warp_sums_f[lane] : 0.0f;
        for (int o = 16; o > 0; o /= 2) v += __shfl_down_sync(0xffffffff, v, o);
        if (lane == 0) total_f = v;
    }
    __syncthreads();
    float r = total_f;
    __syncthreads();
    return r;
}

__device__ float block_max(float v) {
    __shared__ float warp_max[32];
    __shared__ float total;
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    for (int o = 16; o > 0; o /= 2) v = fmaxf(v, __shfl_down_sync(0xffffffff, v, o));
    if (lane == 0) warp_max[warp] = v;
    __syncthreads();
    if (warp == 0) {
        int warps = blockDim.x / 32;
        v = lane < warps ? warp_max[lane] : NEG_INF;
        for (int o = 16; o > 0; o /= 2) v = fmaxf(v, __shfl_down_sync(0xffffffff, v, o));
        if (lane == 0) total = v;
    }
    __syncthreads();
    float r = total;
    __syncthreads();
    return r;
}

#define GRID_LOOP(i, n) for (u64 i = blockIdx.x * (u64)blockDim.x + threadIdx.x; i < (n); i += (u64)gridDim.x * blockDim.x)

// ---------------------------------------------------------------- element-wise

// y = a + b (y may be a or b).
extern "C" __global__ void add(const float* a, const float* b, float* y, u64 n) {
    GRID_LOOP(i, n) y[i] = a[i] + b[i];
}

// Gradients exchanged in bf16 (DataParallel): x is rounded in place and its bits go to y,
// so the own term of every sum is the value the other replicas receive.
extern "C" __global__ void grad_round_bf16(float* x, u16* y, u64 n) {
    GRID_LOOP(i, n) {
        u16 v = bf16_rn(x[i]);
        y[i] = v;
        x[i] = bf16_f(v);
    }
}

// y = a + x with a bf16 x (a may be y)
extern "C" __global__ void add_bf16(const float* a, const u16* x, float* y, u64 n) {
    GRID_LOOP(i, n) y[i] = a[i] + bf16_f(x[i]);
}

// y = x widened to f32
extern "C" __global__ void widen_bf16(const u16* x, float* y, u64 n) {
    GRID_LOOP(i, n) y[i] = bf16_f(x[i]);
}

// y += alpha · x
extern "C" __global__ void axpy(float* y, const float* __restrict__ x, float alpha, u64 n) {
    GRID_LOOP(i, n) y[i] = fmaf(alpha, x[i], y[i]);
}

// y *= alpha
extern "C" __global__ void scale(float* y, float alpha, u64 n) {
    GRID_LOOP(i, n) y[i] *= alpha;
}

// SwiGLU: h = silu(g) · u
extern "C" __global__ void silu_mul(const float* __restrict__ g, const float* __restrict__ u, float* __restrict__ h, u64 n) {
    GRID_LOOP(i, n) h[i] = swiglu(g[i], u[i]);
}

// dg = dh · u · silu'(g), du = dh · silu(g); silu'(x) = σ(x)·(1 + x·(1 − σ(x)))
extern "C" __global__ void silu_mul_backward(const float* __restrict__ g, const float* __restrict__ u, const float* __restrict__ dh,
                                             float* __restrict__ dg, float* __restrict__ du, u64 n) {
    GRID_LOOP(i, n) swiglu_backward(g[i], u[i], dh[i], dg[i], du[i]);
}

// ---------------------------------------------------------------- dropout

// Inverted dropout with a counter-based generator: element i is dropped when
// uniform(seed, i) < p, else scaled by 1 / (1 − p). The same (seed, i) gives the same
// mask, so the backward pass recomputes it.
extern "C" __global__ void dropout(const float* x, float* y, u64 n, float p, float keep_scale, u64 seed) {
    GRID_LOOP(i, n) {
        y[i] = dropped(seed, p, i) ? 0.0f : x[i] * keep_scale;
    }
}

// dropout's values rounded to bf16 (p = 0, keep_scale = 1: only the rounding).
extern "C" __global__ void dropout_bf16(const float* __restrict__ x, u16* __restrict__ y, u64 n, float p, float keep_scale, u64 seed) {
    GRID_LOOP(i, n) {
        y[i] = bf16_rn(dropped(seed, p, i) ? 0.0f : x[i] * keep_scale);
    }
}

// ---------------------------------------------------------------- embedding

// out[r, :] = table[ids[r], :]
extern "C" __global__ void embedding(const float* __restrict__ table, const unsigned* __restrict__ ids, float* __restrict__ out,
                                     unsigned rows, unsigned d) {
    GRID_LOOP(e, (u64)rows * d) {
        u64 r = e / d, j = e % d;
        out[e] = table[(u64)ids[r] * d + j];
    }
}

// dtable[id, :] += Σ dout[pos, :] over the positions of each id, in ascending position
// order (a CSR list built on the host): block u handles unique id unique[u].
extern "C" __global__ void embedding_backward(const float* __restrict__ dout, const unsigned* __restrict__ unique,
                                              const unsigned* __restrict__ offsets, const unsigned* __restrict__ positions,
                                              float* __restrict__ dtable, unsigned d) {
    unsigned u = blockIdx.x;
    unsigned id = unique[u], begin = offsets[u], end = offsets[u + 1];
    for (unsigned j = threadIdx.x; j < d; j += blockDim.x) {
        float s = 0.0f;
        for (unsigned p = begin; p < end; p++) s += dout[(u64)positions[p] * d + j];
        dtable[(u64)id * d + j] += s;
    }
}

// ---------------------------------------------------------------- RMSNorm

// y = x · rstd · w per row, rstd = 1 / sqrt(mean(x²) + eps). Float sums in a fixed
// order (the CPU sums in f64; the difference is rounding).
__device__ __forceinline__ void put(float* y, u64 i, float v) { y[i] = v; }
__device__ __forceinline__ void put(u16* y, u64 i, float v) { y[i] = bf16_rn(v); }

template <typename E>
__device__ __forceinline__ void rms_norm_t(const float* __restrict__ x, const float* __restrict__ w, E* __restrict__ y,
                                           float* __restrict__ rstd_out, unsigned d, float eps) {
    const float* row = x + (u64)blockIdx.x * d;
    E* out = y + (u64)blockIdx.x * d;
    float ss = 0.0f;
    for (unsigned j = threadIdx.x; j < d; j += blockDim.x) ss = fmaf(row[j], row[j], ss);
    ss = block_sum_f(ss);
    float rstd = rsqrtf(ss / d + eps);
    for (unsigned j = threadIdx.x; j < d; j += blockDim.x) put(out, j, row[j] * rstd * w[j]);
    if (threadIdx.x == 0) rstd_out[blockIdx.x] = rstd;
}

extern "C" __global__ void rms_norm(const float* x, const float* w, float* y, float* rstd_out, unsigned d, float eps) {
    rms_norm_t(x, w, y, rstd_out, d, eps);
}

// rms_norm with the output rounded to bf16 (the f32 kernel's values, rounded).
extern "C" __global__ void rms_norm_bf16(const float* x, const float* w, u16* y, float* rstd_out, unsigned d, float eps) {
    rms_norm_t(x, w, y, rstd_out, d, eps);
}

// dx = rstd · (dy·w − x̂ · mean(dy·w·x̂)), x̂ = x · rstd (accumulate: dx += that, as the
// residual connection's `add` would). Weight gradients go through
// `rms_norm_weight_partial` + `column_sum`.
extern "C" __global__ void rms_norm_backward(const float* __restrict__ x, const float* __restrict__ w, const float* __restrict__ rstd_in,
                                             const float* __restrict__ dy, float* __restrict__ dx, unsigned d, int accumulate) {
    u64 base = (u64)blockIdx.x * d;
    float rstd = rstd_in[blockIdx.x];
    float along = 0.0f;
    for (unsigned j = threadIdx.x; j < d; j += blockDim.x) along = fmaf(dy[base + j] * w[j], x[base + j] * rstd, along);
    along = block_sum_f(along) / d;
    for (unsigned j = threadIdx.x; j < d; j += blockDim.x) {
        float xhat = x[base + j] * rstd;
        float v = rstd * (dy[base + j] * w[j] - xhat * along);
        dx[base + j] = accumulate ? __fadd_rn(dx[base + j], v) : v;  // no FMA: the bits of `add`
    }
}

// partial[c, j] = Σ_{r in chunk c} dy[r, j] · x[r, j] · rstd[r] (rows in order, float
// within a chunk; the chunks are added in double by `column_sum`).
extern "C" __global__ void rms_norm_weight_partial(const float* __restrict__ x, const float* __restrict__ rstd, const float* __restrict__ dy,
                                                   double* __restrict__ partial, unsigned rows, unsigned d, unsigned chunk) {
    unsigned j = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned c = blockIdx.y;
    if (j >= d) return;
    unsigned r0 = c * chunk, r1 = min(rows, r0 + chunk);
    float s = 0.0f;
    for (unsigned r = r0; r < r1; r++) s = fmaf(dy[(u64)r * d + j], x[(u64)r * d + j] * rstd[r], s);
    partial[(u64)c * d + j] = s;
}

// out[j] += Σ_c partial[c, j] (chunks in order)
extern "C" __global__ void column_sum(const double* __restrict__ partial, float* __restrict__ out, unsigned chunks, unsigned d) {
    unsigned j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= d) return;
    double s = 0.0;
    for (unsigned c = 0; c < chunks; c++) s += partial[(u64)c * d + j];
    out[j] = (float)((double)out[j] + s);
}

// ---------------------------------------------------------------- RoPE and head layout

// In place on x: [B, T, H, hd] (rows of B·T positions, position = row % T + offset).
// Half-split pairs (i, i + hd/2): a' = a·cos − b·sin, b' = b·cos + a·sin; `inverse` rotates
// by −angle (the backward pass). Tables are [positions, hd/2].
extern "C" __global__ void rope(float* x, const float* __restrict__ cos_t, const float* __restrict__ sin_t, unsigned rows,
                                unsigned T, unsigned H, unsigned hd, unsigned offset, int inverse) {
    unsigned half = hd / 2;
    GRID_LOOP(e, (u64)rows * H * half) {
        unsigned i = e % half;
        u64 rh = e / half;  // row · H + head
        unsigned row = (unsigned)(rh / H);
        unsigned pos = row % T + offset;
        float c = cos_t[(u64)pos * half + i], s = sin_t[(u64)pos * half + i];
        if (inverse) s = -s;
        float* v = x + rh * hd;
        float a = v[i], b = v[i + half];
        v[i] = rope_one(a, b, c, s, true);
        v[i + half] = rope_one(b, a, c, s, false);
    }
}

// [B, T, H, hd] → [B, H, T, hd] (`to_heads`), or back.
extern "C" __global__ void permute_heads(const float* __restrict__ x, float* __restrict__ y, unsigned B, unsigned T, unsigned H,
                                         unsigned hd, int to_heads) {
    GRID_LOOP(e, (u64)B * T * H * hd) {
        unsigned k = e % hd;
        u64 r = e / hd;
        unsigned h = r % H;
        r /= H;
        unsigned t = r % T;
        unsigned b = (unsigned)(r / T);
        u64 heads = (((u64)b * H + h) * T + t) * hd + k;  // index in [B, H, T, hd]
        if (to_heads) y[heads] = x[e];
        else y[e] = x[heads];
    }
}

// ---------------------------------------------------------------- attention softmax

// In place on scores [BH, T, T]: row i of each matrix becomes softmax(scale · s[i, 0..=i]),
// zeros after i (causal). One block per row.
extern "C" __global__ void causal_softmax(float* s, unsigned T, float scale) {
    u64 row = blockIdx.x;
    unsigned i = row % T;
    float* r = s + row * T;
    float m = NEG_INF;
    for (unsigned j = threadIdx.x; j <= i; j += blockDim.x) m = fmaxf(m, scale * r[j]);
    m = block_max(m);
    float sum = 0.0f;
    for (unsigned j = threadIdx.x; j <= i; j += blockDim.x) {
        float e = expf(scale * r[j] - m);
        r[j] = e;
        sum += e;
    }
    sum = block_sum_f(sum);
    float inv = 1.0f / sum;
    for (unsigned j = threadIdx.x; j < T; j += blockDim.x) r[j] = j <= i ? r[j] * inv : 0.0f;
}

// d(raw scores) in place of dp: ds = scale · p · (dp − Σ_j p_j·dp_j), rows of length T.
extern "C" __global__ void softmax_backward(const float* __restrict__ p, float* dp, unsigned T, float scale) {
    u64 base = (u64)blockIdx.x * T;
    float dot = 0.0f;
    for (unsigned j = threadIdx.x; j < T; j += blockDim.x) dot = fmaf(p[base + j], dp[base + j], dot);
    float d = block_sum_f(dot);
    for (unsigned j = threadIdx.x; j < T; j += blockDim.x) dp[base + j] = scale * p[base + j] * (dp[base + j] - d);
}

// ---------------------------------------------------------------- cross-entropy

// Per row of logits [N, V]: loss[r] = logsumexp(x) − x[target]; then the logits are
// replaced by their gradient (softmax − onehot) · grad_scale.
__device__ __forceinline__ float get(const float* x, u64 i) { return x[i]; }
__device__ __forceinline__ float get(const u16* x, u64 i) { return bf16_f(x[i]); }

template <typename E>
__device__ __forceinline__ void cross_entropy_t(E* logits, const unsigned* __restrict__ targets, float* __restrict__ loss, unsigned V,
                                                float grad_scale) {
    u64 base = (u64)blockIdx.x * V;
    E* x = logits + base;
    float m = NEG_INF;
    for (unsigned j = threadIdx.x; j < V; j += blockDim.x) m = fmaxf(m, get(x, j));
    m = block_max(m);
    float sum = 0.0f;
    for (unsigned j = threadIdx.x; j < V; j += blockDim.x) sum += expf(get(x, j) - m);
    sum = block_sum_f(sum);
    unsigned t = targets[blockIdx.x];
    float lse = m + logf(sum);
    if (threadIdx.x == 0) loss[blockIdx.x] = lse - get(x, t);
    __syncthreads();  // x[t] is read above before it is overwritten below
    for (unsigned j = threadIdx.x; j < V; j += blockDim.x) {
        float p = expf(get(x, j) - lse);
        put(x, j, (j == t ? p - 1.0f : p) * grad_scale);
    }
}

extern "C" __global__ void cross_entropy(float* logits, const unsigned* targets, float* loss, unsigned V, float grad_scale) {
    cross_entropy_t(logits, targets, loss, V, grad_scale);
}

// cross_entropy on bf16 logits (f32 arithmetic), the gradient rounded to bf16 in place.
extern "C" __global__ void cross_entropy_bf16(u16* logits, const unsigned* targets, float* loss, unsigned V, float grad_scale) {
    cross_entropy_t(logits, targets, loss, V, grad_scale);
}

// ---------------------------------------------------------------- optimiser

// AdamW, rounded step by step exactly as `rust_grad::optim::AdamW` does in f32 (the
// intrinsics forbid contraction into FMAs):
//   m = b1·m + (1−b1)·g;  v = b2·v + (1−b2)·g·g
//   p = p·(1 − lr·wd) − lr · (m/c1) / (sqrt(v/c2) + eps)
extern "C" __global__ void adamw(float* __restrict__ p, const float* __restrict__ g, float* __restrict__ m, float* __restrict__ v,
                                 u64 n, float lr, float decay, float b1, float one_minus_b1, float b2, float one_minus_b2,
                                 float c1, float c2, float eps) {
    GRID_LOOP(i, n) {
        float gi = g[i];
        float mi = __fadd_rn(__fmul_rn(b1, m[i]), __fmul_rn(one_minus_b1, gi));
        float vi = __fadd_rn(__fmul_rn(b2, v[i]), __fmul_rn(__fmul_rn(one_minus_b2, gi), gi));
        float step = __fdiv_rn(__fdiv_rn(mi, c1), __fadd_rn(__fsqrt_rn(__fdiv_rn(vi, c2)), eps));
        p[i] = __fsub_rn(__fmul_rn(p[i], decay), __fmul_rn(step, lr));
        m[i] = mi;
        v[i] = vi;
    }
}

// partial[blockIdx.x] = Σ x² over a fixed grid-stride share, in double.
extern "C" __global__ void sum_squares(const float* __restrict__ x, u64 n, double* __restrict__ partial) {
    double s = 0.0;
    GRID_LOOP(i, n) s += (double)x[i] * x[i];
    s = block_sum(s);
    if (threadIdx.x == 0) partial[blockIdx.x] = s;
}
