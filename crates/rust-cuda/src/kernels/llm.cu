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

// Rotate-half RoPE of `heads` heads of `hd` values at one position: pairs (i, i + hd/2),
// cos/sin rows of the position's table (the CPU's f64 angles rounded to f32).
extern "C" __global__ void llm_rope(float* x, const float* cos_t, const float* sin_t, unsigned heads, unsigned hd, unsigned pos) {
    unsigned half = hd / 2u;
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

// x += y.
extern "C" __global__ void llm_add(float* x, const float* y, unsigned n) {
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) x[i] = __fadd_rn(x[i], y[i]);
}
