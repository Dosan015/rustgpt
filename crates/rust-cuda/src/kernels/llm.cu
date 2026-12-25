// One-token decoding of rust-llm's Qwen3/Llama models (src/llm.rs), as rust_llm::qwen3's
// forward pass for one token: every operation follows the CPU's arithmetic in the same order
// (__fmul_rn/__fadd_rn: never contracted to FMA), so that the products give the CPU's bits and
// the rest agrees to rounding. Exceptions, compared with a tolerance in tests/llm_test.rs:
// RMSNorm sums its squares in double in a tree (the CPU in order), and expf is not libm's exp.

#define FULL_MASK 0xffffffffu

// out = x / sqrt(mean(x^2) + eps) * w for `rows` rows of `n` values, one block per row
// (blockDim 256). The mean is in double, as on the CPU. out may be x.
extern "C" __global__ void llm_rms_norm(const float* x, const float* w, float* out, unsigned n, float eps) {
    __shared__ double part[256];
    const float* row = x + (size_t)blockIdx.x * n;
    float* dst = out + (size_t)blockIdx.x * n;
    double s = 0.0;
    for (unsigned i = threadIdx.x; i < n; i += blockDim.x) {
        double v = (double)row[i];
        s += v * v;
    }
    part[threadIdx.x] = s;
    __syncthreads();
    for (unsigned stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (threadIdx.x < stride) part[threadIdx.x] += part[threadIdx.x + stride];
        __syncthreads();
    }
    float scale = (float)(1.0 / sqrt(part[0] / (double)n + (double)eps));
    for (unsigned i = threadIdx.x; i < n; i += blockDim.x) {
        dst[i] = __fmul_rn(__fmul_rn(row[i], scale), w[i]);
    }
}

// rust_math::quant::quantize_q8 of a vector: one thread per block of 32 values.
extern "C" __global__ void llm_quantize(const float* v, signed char* q, float* s, unsigned blocks) {
    for (unsigned b = blockIdx.x * blockDim.x + threadIdx.x; b < blocks; b += gridDim.x * blockDim.x) {
        const float* x = v + 32u * b;
        float m = 0.0f;
        for (int j = 0; j < 32; j++) m = fmaxf(m, fabsf(x[j]));
        float scale = __fdiv_rn(m, 127.0f);
        float inv = scale == 0.0f ? 0.0f : __fdiv_rn(1.0f, scale);
        for (int j = 0; j < 32; j++) {
            float r = roundf(__fmul_rn(x[j], inv)); // half away from zero, as f32::round
            r = fminf(fmaxf(r, -127.0f), 127.0f);
            q[32u * b + j] = (signed char)(int)r;
        }
        s[b] = scale;
    }
}

// The ordered lane chains of rust_math::quant's row dot product, one warp per row: lane k of
// a 32-block chunk computes block k's term sum * (s_w * s_x); lane class l = lane % 4 adds the
// terms of blocks l, l + 4, l + 8, … in increasing order (each class's lanes hold the same
// chain), and the row is (l0 + l1) + (l2 + l3).
__device__ __forceinline__ float chain_terms(float acc, float term, unsigned base, unsigned blocks, unsigned lane) {
    for (unsigned i = 0; i < 8; i++) {
        unsigned src = (lane & 3u) + 4u * i;
        float t = __shfl_sync(FULL_MASK, term, src);
        if (base + src < blocks) acc = __fadd_rn(acc, t);
    }
    return acc;
}

__device__ __forceinline__ void finish_row(float acc, unsigned lane, float* out) {
    float l0 = __shfl_sync(FULL_MASK, acc, 0), l1 = __shfl_sync(FULL_MASK, acc, 1);
    float l2 = __shfl_sync(FULL_MASK, acc, 2), l3 = __shfl_sync(FULL_MASK, acc, 3);
    if (lane == 0) *out = __fadd_rn(__fadd_rn(l0, l1), __fadd_rn(l2, l3));
}

// out[row] = Q8_0 row · Q8_0 x, rows `row0 + …`; blockDim 128 (four rows per block).
// wq: rows × blocks × 32 quants, ws: rows × blocks scales; xq/xs: the quantised vector.
extern "C" __global__ void llm_q8_matvec(const signed char* wq, const float* ws, const signed char* xq, const float* xs, float* out, unsigned rows, unsigned blocks) {
    unsigned lane = threadIdx.x & 31u;
    unsigned row = blockIdx.x * (blockDim.x / 32u) + threadIdx.x / 32u;
    if (row >= rows) return; // the whole warp
    const int4* w = (const int4*)(wq + (size_t)row * blocks * 32u);
    const int4* x = (const int4*)xq;
    const float* s = ws + (size_t)row * blocks;
    float acc = 0.0f;
    for (unsigned base = 0; base < blocks; base += 32u) {
        unsigned k = base + lane;
        float term = 0.0f;
        if (k < blocks) {
            int4 a0 = w[2 * k], a1 = w[2 * k + 1], b0 = x[2 * k], b1 = x[2 * k + 1];
            int sum = __dp4a(a0.x, b0.x, 0);
            sum = __dp4a(a0.y, b0.y, sum);
            sum = __dp4a(a0.z, b0.z, sum);
            sum = __dp4a(a0.w, b0.w, sum);
            sum = __dp4a(a1.x, b1.x, sum);
            sum = __dp4a(a1.y, b1.y, sum);
            sum = __dp4a(a1.z, b1.z, sum);
            sum = __dp4a(a1.w, b1.w, sum);
            term = __fmul_rn((float)sum, __fmul_rn(s[k], xs[k]));
        }
        acc = chain_terms(acc, term, base, blocks, lane);
    }
    finish_row(acc, lane, out + row);
}

// The same for Q4_0 rows: 16 bytes per block, byte i holding value i (low nibble) and value
// i + 16 (high nibble), each stored + 8. sum = Σ n_i x_i − 8 Σ x_i (exact integers).
extern "C" __global__ void llm_q4_matvec(const unsigned char* wp, const float* ws, const signed char* xq, const float* xs, float* out, unsigned rows, unsigned blocks) {
    unsigned lane = threadIdx.x & 31u;
    unsigned row = blockIdx.x * (blockDim.x / 32u) + threadIdx.x / 32u;
    if (row >= rows) return;
    const int4* w = (const int4*)(wp + (size_t)row * blocks * 16u);
    const int4* x = (const int4*)xq;
    const float* s = ws + (size_t)row * blocks;
    const int ones = 0x01010101, low = 0x0f0f0f0f;
    float acc = 0.0f;
    for (unsigned base = 0; base < blocks; base += 32u) {
        unsigned k = base + lane;
        float term = 0.0f;
        if (k < blocks) {
            int4 p = w[k], b0 = x[2 * k], b1 = x[2 * k + 1];
            int sum = __dp4a(p.x & low, b0.x, 0);
            sum = __dp4a(p.y & low, b0.y, sum);
            sum = __dp4a(p.z & low, b0.z, sum);
            sum = __dp4a(p.w & low, b0.w, sum);
            sum = __dp4a((int)(((unsigned)p.x >> 4) & low), b1.x, sum);
            sum = __dp4a((int)(((unsigned)p.y >> 4) & low), b1.y, sum);
            sum = __dp4a((int)(((unsigned)p.z >> 4) & low), b1.z, sum);
            sum = __dp4a((int)(((unsigned)p.w >> 4) & low), b1.w, sum);
            int xsum = __dp4a(ones, b0.x, 0);
            xsum = __dp4a(ones, b0.y, xsum);
            xsum = __dp4a(ones, b0.z, xsum);
            xsum = __dp4a(ones, b0.w, xsum);
            xsum = __dp4a(ones, b1.x, xsum);
            xsum = __dp4a(ones, b1.y, xsum);
            xsum = __dp4a(ones, b1.z, xsum);
            xsum = __dp4a(ones, b1.w, xsum);
            term = __fmul_rn((float)(sum - 8 * xsum), __fmul_rn(s[k], xs[k]));
        }
        acc = chain_terms(acc, term, base, blocks, lane);
    }
    finish_row(acc, lane, out + row);
}

// Rotate-half RoPE on the first `rot` values of each of `heads` heads of `hd` values at one
// position: pairs (i, i + rot/2), cos/sin rows of the position's table (rot/2 values per row:
// the CPU's f64 angles rounded to f32). rot = hd rotates whole heads.
extern "C" __global__ void llm_rope(float* x, const float* cos_t, const float* sin_t, unsigned heads, unsigned hd, unsigned rot, unsigned pos) {
    unsigned half = rot / 2u;
    for (unsigned t = blockIdx.x * blockDim.x + threadIdx.x; t < heads * half; t += gridDim.x * blockDim.x) {
        unsigned h = t / half, i = t % half;
        float c = cos_t[(size_t)pos * half + i], s = sin_t[(size_t)pos * half + i];
        float* head = x + (size_t)h * hd;
        float a = head[i], b = head[i + half];
        head[i] = __fsub_rn(__fmul_rn(a, c), __fmul_rn(b, s));
        head[i + half] = __fadd_rn(__fmul_rn(b, c), __fmul_rn(a, s));
    }
}

// keys[offset + i] = k[i], values[offset + i] = v[i].
extern "C" __global__ void llm_kv_store(const float* k, const float* v, float* keys, float* values, unsigned n, unsigned long long offset) {
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        keys[offset + i] = k[i];
        values[offset + i] = v[i];
    }
}

// scores[h · ctx + p] = (q_h · k_p) · scale for positions p < len, with rust_llm::qwen3::dot's
// eight partial sums.
extern "C" __global__ void llm_attn_scores(const float* q, const float* keys, float* scores, unsigned heads, unsigned group, unsigned hd, unsigned width, unsigned len, unsigned ctx, float scale) {
    for (unsigned t = blockIdx.x * blockDim.x + threadIdx.x; t < heads * len; t += gridDim.x * blockDim.x) {
        unsigned h = t / len, p = t % len;
        const float* qh = q + (size_t)h * hd;
        const float* kp = keys + (size_t)p * width + (size_t)(h / group) * hd;
        float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        unsigned full = hd / 8u * 8u;
        for (unsigned j = 0; j < full; j += 8u)
            for (unsigned l = 0; l < 8u; l++) acc[l] = __fadd_rn(acc[l], __fmul_rn(qh[j + l], kp[j + l]));
        float tail = 0.0f;
        for (unsigned j = full; j < hd; j++) tail = __fadd_rn(tail, __fmul_rn(qh[j], kp[j]));
        float r = __fadd_rn(__fadd_rn(__fadd_rn(__fadd_rn(acc[0], acc[4]), __fadd_rn(acc[1], acc[5])), __fadd_rn(__fadd_rn(acc[2], acc[6]), __fadd_rn(acc[3], acc[7]))), tail);
        scores[(size_t)h * ctx + p] = __fmul_rn(r, scale);
    }
}

// Per head (one block of 256 threads): scores ← exp(s − max), inv[h] = 1 / Σ with the sum in
// increasing position order, as the CPU.
extern "C" __global__ void llm_attn_softmax(float* scores, float* inv, unsigned len, unsigned ctx) {
    __shared__ float part[256];
    float* s = scores + (size_t)blockIdx.x * ctx;
    float m = __int_as_float(0xff800000);
    for (unsigned j = threadIdx.x; j < len; j += blockDim.x) m = fmaxf(m, s[j]);
    part[threadIdx.x] = m;
    __syncthreads();
    for (unsigned stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (threadIdx.x < stride) part[threadIdx.x] = fmaxf(part[threadIdx.x], part[threadIdx.x + stride]);
        __syncthreads();
    }
    m = part[0];
    for (unsigned j = threadIdx.x; j < len; j += blockDim.x) s[j] = expf(__fsub_rn(s[j], m));
    __syncthreads();
    if (threadIdx.x == 0) {
        float sum = 0.0f;
        for (unsigned j = 0; j < len; j++) sum = __fadd_rn(sum, s[j]);
        inv[blockIdx.x] = __fdiv_rn(1.0f, sum);
    }
}

// out[h · hd + c] = (Σ_p w[h][p] · values[p][kv head of h][c]) · inv[h], p in increasing order.
extern "C" __global__ void llm_attn_values(const float* scores, const float* values, const float* inv, float* out, unsigned heads, unsigned group, unsigned hd, unsigned width, unsigned len, unsigned ctx) {
    for (unsigned t = blockIdx.x * blockDim.x + threadIdx.x; t < heads * hd; t += gridDim.x * blockDim.x) {
        unsigned h = t / hd, c = t % hd;
        const float* w = scores + (size_t)h * ctx;
        const float* v = values + (size_t)(h / group) * hd + c;
        float acc = 0.0f;
        for (unsigned p = 0; p < len; p++) acc = __fadd_rn(acc, __fmul_rn(w[p], v[(size_t)p * width]));
        out[t] = __fmul_rn(acc, inv[h]);
    }
}

// out = silu(gate) · up, silu(g) = g / (1 + exp(−g)).
extern "C" __global__ void llm_silu_mul(const float* gate, const float* up, float* out, unsigned n) {
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        float g = gate[i];
        out[i] = __fmul_rn(__fdiv_rn(g, __fadd_rn(1.0f, expf(-g))), up[i]);
    }
}

// out = a + b.
extern "C" __global__ void llm_add_out(const float* a, const float* b, float* out, unsigned n) {
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) out[i] = __fadd_rn(a[i], b[i]);
}

// x += y.
extern "C" __global__ void llm_add(float* x, const float* y, unsigned n) {
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) x[i] = __fadd_rn(x[i], y[i]);
}

// ---- Qwen3.5 (SPEC §5i E3) ------------------------------------------------------------------

// out[r · chunk + i] = x[r · 2·chunk + part · chunk + i]: one part of every (query, gate) pair.
extern "C" __global__ void llm_deinterleave(const float* x, float* out, unsigned chunk, unsigned part, unsigned n) {
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        unsigned r = i / chunk, c = i % chunk;
        out[i] = x[2u * chunk * r + part * chunk + c];
    }
}

// out = x · sigmoid(gate), sigmoid(g) = 1 / (1 + exp(−g)).
extern "C" __global__ void llm_sigmoid_mul(const float* x, const float* gate, float* out, unsigned n) {
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        out[i] = __fmul_rn(x[i], __fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-gate[i]))));
    }
}

// Per group (one block of 256): RMSNorm (double mean) with w, then · silu(gate).
extern "C" __global__ void llm_gated_rms_norm(const float* x, const float* gate, const float* w, float* out, unsigned n, float eps) {
    __shared__ double part[256];
    const float* row = x + (size_t)blockIdx.x * n;
    const float* g = gate + (size_t)blockIdx.x * n;
    float* dst = out + (size_t)blockIdx.x * n;
    double s = 0.0;
    for (unsigned i = threadIdx.x; i < n; i += blockDim.x) {
        double v = (double)row[i];
        s += v * v;
    }
    part[threadIdx.x] = s;
    __syncthreads();
    for (unsigned stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (threadIdx.x < stride) part[threadIdx.x] += part[threadIdx.x + stride];
        __syncthreads();
    }
    float scale = (float)(1.0 / sqrt(part[0] / (double)n + (double)eps));
    for (unsigned i = threadIdx.x; i < n; i += blockDim.x) {
        float gi = g[i];
        float silu = __fdiv_rn(gi, __fadd_rn(1.0f, expf(-gi)));
        dst[i] = __fmul_rn(__fmul_rn(__fmul_rn(row[i], scale), w[i]), silu);
    }
}

// One token through the causal depthwise convolution of `ch` channels with `kern` taps, then
// SiLU: state holds the last kern − 1 inputs (oldest first, × ch) and shifts by one row.
extern "C" __global__ void llm_conv_silu(const float* x, const float* taps, float* state, float* out, unsigned ch, unsigned kern) {
    for (unsigned c = blockIdx.x * blockDim.x + threadIdx.x; c < ch; c += gridDim.x * blockDim.x) {
        const float* w = taps + (size_t)c * kern;
        float sum = 0.0f;
        for (unsigned j = 0; j + 1 < kern; j++) sum = __fadd_rn(sum, __fmul_rn(w[j], state[(size_t)j * ch + c]));
        sum = __fadd_rn(sum, __fmul_rn(w[kern - 1], x[c]));
        out[c] = __fdiv_rn(sum, __fadd_rn(1.0f, expf(-sum)));
        for (unsigned j = 0; j + 2 < kern; j++) state[(size_t)j * ch + c] = state[(size_t)(j + 1) * ch + c];
        if (kern > 1) state[(size_t)(kern - 2) * ch + c] = x[c];
    }
}

// The delta rule's inputs for one token: q and k of every key head L2-normalised (double sum),
// q scaled by 1/√dk; beta = sigmoid(b), decay = exp(−exp(A_log) · softplus(a + dt_bias)) in
// double (softplus(x) = x above 20). One block of 256 per key head (blocks nk…nk+nv−1: the scalars).
extern "C" __global__ void llm_delta_prep(const float* qkv, float* qk, const float* b, const float* a, const float* a_log, const float* dt_bias, float* beta, float* decay, unsigned nk, unsigned nv, unsigned dk, float q_scale) {
    __shared__ double part[256];
    unsigned h = blockIdx.x;
    if (h >= nk) {
        unsigned v = h - nk;
        if (threadIdx.x == 0 && v < nv) {
            beta[v] = __fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-b[v])));
            double x = (double)__fadd_rn(a[v], dt_bias[v]);
            double softplus = x > 20.0 ? x : log1p(exp(x));
            decay[v] = (float)exp(-exp((double)a_log[v]) * softplus);
        }
        return;
    }
    for (unsigned which = 0; which < 2; which++) {
        const float* src = qkv + (size_t)which * nk * dk + (size_t)h * dk;
        float* dst = qk + (size_t)which * nk * dk + (size_t)h * dk;
        double s = 0.0;
        for (unsigned i = threadIdx.x; i < dk; i += blockDim.x) {
            double v = (double)src[i];
            s += v * v;
        }
        part[threadIdx.x] = s;
        __syncthreads();
        for (unsigned stride = blockDim.x / 2; stride > 0; stride /= 2) {
            if (threadIdx.x < stride) part[threadIdx.x] += part[threadIdx.x + stride];
            __syncthreads();
        }
        float scale = (float)(1.0 / sqrt(part[0] + 1e-6));
        __syncthreads();
        for (unsigned i = threadIdx.x; i < dk; i += blockDim.x) {
            float v = __fmul_rn(src[i], scale);
            dst[i] = which == 0 ? __fmul_rn(v, q_scale) : v;
        }
    }
}

// One token of the gated delta rule: block = value head, thread j = column j of the head's
// dk × dv state S (row-major). S ← decay·S; kv = Sᵀk; δ = (v − kv)·β; S ← S + k ⊗ δ; o = Sᵀq,
// each column summed over rows in increasing order, as the CPU.
extern "C" __global__ void llm_delta_step(const float* qk, const float* qkv, const float* beta, const float* decay, float* state, float* out, unsigned nk, unsigned nv, unsigned dk, unsigned dv) {
    unsigned h = blockIdx.x, j = threadIdx.x;
    if (h >= nv || j >= dv) return;
    unsigned kh = h / (nv / nk);
    const float* q = qk + (size_t)kh * dk;
    const float* k = qk + (size_t)nk * dk + (size_t)kh * dk;
    const float* v = qkv + (size_t)2 * nk * dk + (size_t)h * dv;
    float* S = state + (size_t)h * dk * dv;
    float dec = decay[h], bt = beta[h], kv = 0.0f;
    for (unsigned i = 0; i < dk; i++) {
        float s = __fmul_rn(S[(size_t)i * dv + j], dec);
        S[(size_t)i * dv + j] = s;
        kv = __fadd_rn(kv, __fmul_rn(s, k[i]));
    }
    float delta = __fmul_rn(__fsub_rn(v[j], kv), bt);
    float o = 0.0f;
    for (unsigned i = 0; i < dk; i++) {
        float s = __fadd_rn(S[(size_t)i * dv + j], __fmul_rn(k[i], delta));
        S[(size_t)i * dv + j] = s;
        o = __fadd_rn(o, __fmul_rn(s, q[i]));
    }
    out[(size_t)h * dv + j] = o;
}

// out[row] = W[row] · x for an f32 (BF16 = 0) or bf16 (BF16 = 1, widened exactly) matrix, with
// rust_llm::qwen3::dot's order: eight partial sums over chunks of 8 in increasing order, the
// tail, then ((a0 + a4) + (a1 + a5)) + ((a2 + a6) + (a3 + a7)) + tail. Eight lanes per row
// (lane k keeps partial sum k), 32 rows per block of 256.
template <int BF16>
__device__ __forceinline__ void float_matvec(const void* wv, const float* x, float* out, unsigned rows, unsigned cols) {
    unsigned lane = threadIdx.x & 7u, group = threadIdx.x >> 3;
    unsigned row = blockIdx.x * (blockDim.x >> 3) + group;
    bool active = row < rows;
    float acc = 0.0f, tail = 0.0f;
    unsigned full = cols / 8u * 8u;
    if (active) {
        for (unsigned c = lane; c < full; c += 8u) {
            float w = BF16 ? __uint_as_float(((unsigned)((const unsigned short*)wv)[(size_t)row * cols + c]) << 16) : ((const float*)wv)[(size_t)row * cols + c];
            acc = __fadd_rn(acc, __fmul_rn(w, x[c]));
        }
        if (lane == 0) {
            for (unsigned c = full; c < cols; c++) {
                float w = BF16 ? __uint_as_float(((unsigned)((const unsigned short*)wv)[(size_t)row * cols + c]) << 16) : ((const float*)wv)[(size_t)row * cols + c];
                tail = __fadd_rn(tail, __fmul_rn(w, x[c]));
            }
        }
    }
    unsigned base = threadIdx.x & ~7u & 31u;
    float a[8];
    for (int k = 0; k < 8; k++) a[k] = __shfl_sync(FULL_MASK, acc, base + k);
    if (active && lane == 0) {
        out[row] = __fadd_rn(__fadd_rn(__fadd_rn(__fadd_rn(a[0], a[4]), __fadd_rn(a[1], a[5])), __fadd_rn(__fadd_rn(a[2], a[6]), __fadd_rn(a[3], a[7]))), tail);
    }
}

extern "C" __global__ void llm_f32_matvec(const float* w, const float* x, float* out, unsigned rows, unsigned cols) {
    float_matvec<0>(w, x, out, rows, cols);
}

extern "C" __global__ void llm_bf16_matvec(const unsigned short* w, const float* x, float* out, unsigned rows, unsigned cols) {
    float_matvec<1>(w, x, out, rows, cols);
}
