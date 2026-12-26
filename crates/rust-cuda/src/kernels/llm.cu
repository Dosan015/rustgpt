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

// scores[h · ctx + p] = (q_h · k_{first+p}) · scale for p < len (positions first..first+len), with rust_llm::qwen3::dot's
// eight partial sums.
extern "C" __global__ void llm_attn_scores(const float* q, const float* keys, float* scores, unsigned heads, unsigned group, unsigned hd, unsigned width, unsigned len, unsigned ctx, float scale, unsigned first) {
    for (unsigned t = blockIdx.x * blockDim.x + threadIdx.x; t < heads * len; t += gridDim.x * blockDim.x) {
        unsigned h = t / len, p = t % len;
        const float* qh = q + (size_t)h * hd;
        const float* kp = keys + (size_t)(first + p) * width + (size_t)(h / group) * hd;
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
extern "C" __global__ void llm_attn_values(const float* scores, const float* values, const float* inv, float* out, unsigned heads, unsigned group, unsigned hd, unsigned width, unsigned len, unsigned ctx, unsigned first) {
    for (unsigned t = blockIdx.x * blockDim.x + threadIdx.x; t < heads * hd; t += gridDim.x * blockDim.x) {
        unsigned h = t / hd, c = t % hd;
        const float* w = scores + (size_t)h * ctx;
        const float* v = values + (size_t)first * width + (size_t)(h / group) * hd + c;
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

// Mixture of experts: dst row j = src row idx[offset + j] (rows of `width`, j < count).
extern "C" __global__ void llm_gather_rows(const float* src, float* dst, const unsigned* idx, unsigned offset, unsigned count, unsigned width) {
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < count * width; i += gridDim.x * blockDim.x) {
        unsigned j = i / width, c = i % width;
        dst[i] = src[(size_t)idx[offset + j] * width + c];
    }
}

// Mixture of experts: out row idx[offset + j] += w[offset + j] · y row j (one expert's rows are
// distinct, so no two threads add to one value; experts run one after another, in ascending
// order, as the CPU adds them).
extern "C" __global__ void llm_scatter_add_rows(const float* y, float* out, const unsigned* idx, const float* w, unsigned offset, unsigned count, unsigned width) {
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < count * width; i += gridDim.x * blockDim.x) {
        unsigned j = i / width, c = i % width;
        size_t o = (size_t)idx[offset + j] * width + c;
        out[o] = __fadd_rn(out[o], __fmul_rn(w[offset + j], y[i]));
    }
}

// x += y.
extern "C" __global__ void llm_add(float* x, const float* y, unsigned n) {
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) x[i] = __fadd_rn(x[i], y[i]);
}

// ---- Gemma 3 (SPEC §5i E4) ------------------------------------------------------------------

// out = x · f.
extern "C" __global__ void llm_scale(const float* x, float* out, float f, unsigned n) {
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) out[i] = __fmul_rn(x[i], f);
}

// out = gelu_tanh(gate) · up, in rust_llm::graph::gelu_tanh's order:
// (0.5 · g) · (1 + tanh(0.7978846 · (g + ((0.044715 · g) · g) · g))).
extern "C" __global__ void llm_gelu_mul(const float* gate, const float* up, float* out, unsigned n) {
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        float g = gate[i];
        float cube = __fmul_rn(__fmul_rn(__fmul_rn(0.044715f, g), g), g);
        float inner = __fmul_rn(0.7978846f, __fadd_rn(g, cube));
        float gelu = __fmul_rn(__fmul_rn(0.5f, g), __fadd_rn(1.0f, tanhf(inner)));
        out[i] = __fmul_rn(gelu, up[i]);
    }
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

// One token (row `row` of x and out) through the causal depthwise convolution of `ch` channels with `kern` taps, then
// SiLU: state holds the last kern − 1 inputs (oldest first, × ch) and shifts by one row.
extern "C" __global__ void llm_conv_silu(const float* x, const float* taps, float* state, float* out, unsigned ch, unsigned kern, unsigned row) {
    x += (size_t)row * ch;
    out += (size_t)row * ch;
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
// double (softplus(x) = x above 20); token `row` of qkv (rows of qkv_width), b and a. One block of 256 per key head (blocks nk…nk+nv−1: the scalars).
extern "C" __global__ void llm_delta_prep(const float* qkv, float* qk, const float* b, const float* a, const float* a_log, const float* dt_bias, float* beta, float* decay, unsigned nk, unsigned nv, unsigned dk, float q_scale, unsigned qkv_width, unsigned row) {
    __shared__ double part[256];
    qkv += (size_t)row * qkv_width;
    b += (size_t)row * nv;
    a += (size_t)row * nv;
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
// each column summed over rows in increasing order, as the CPU. Token `row` of qkv and out.
extern "C" __global__ void llm_delta_step(const float* qk, const float* qkv, const float* beta, const float* decay, float* state, float* out, unsigned nk, unsigned nv, unsigned dk, unsigned dv, unsigned qkv_width, unsigned row) {
    unsigned h = blockIdx.x, j = threadIdx.x;
    if (h >= nv || j >= dv) return;
    qkv += (size_t)row * qkv_width;
    out += (size_t)row * nv * dv;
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
// (lane k keeps partial sum k), 32 rows per block of 256. blockIdx.y picks the input row (out row
// blockIdx.y of `rows` values), so one launch multiplies several tokens.
template <int BF16>
__device__ __forceinline__ void float_matvec(const void* wv, const float* x, float* out, unsigned rows, unsigned cols) {
    x += (size_t)blockIdx.y * cols;
    out += (size_t)blockIdx.y * rows;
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

// ---- Several tokens at once (SPEC §5i E5) ---------------------------------------------------
// Every kernel below gives each token the arithmetic of the one-token kernels above, so a prompt
// run in one call has the bits of the same tokens run one by one.

#ifndef MM_TOK
#define MM_TOK 16   // tokens per block of the quantised products
#endif
#ifndef MM_RPL
#define MM_RPL 2    // weight rows per lane (a warp holds 8 · MM_RPL rows)
#endif
#define MM_WARPS 4  // warps per block
#define MM_KC 16    // blocks of 32 values staged per step

// The exact integer sum of one Q8_0 block pair: four independent dp4a chains, then their total.
__device__ __forceinline__ int block_dot(int4 a0, int4 a1, int4 b0, int4 b1) {
    int s0 = __dp4a(a0.x, b0.x, 0), s1 = __dp4a(a0.y, b0.y, 0), s2 = __dp4a(a0.z, b0.z, 0), s3 = __dp4a(a0.w, b0.w, 0);
    s0 = __dp4a(a1.x, b1.x, s0);
    s1 = __dp4a(a1.y, b1.y, s1);
    s2 = __dp4a(a1.z, b1.z, s2);
    s3 = __dp4a(a1.w, b1.w, s3);
    return (s0 + s1) + (s2 + s3);
}

// One weight block of a row: Q8_0 quants, or Q4_0 nibbles n (stored + 8) as the signed bytes
// n − 8, so its sum is Σ (n − 8) x: the CPU's sum − 8 · xsum, exactly.
template <int Q4>
__device__ __forceinline__ void weight_block(const unsigned char* wr, unsigned k, int4& a0, int4& a1) {
    if (Q4) {
        int4 p = __ldg((const int4*)wr + k);
        const int low = 0x0f0f0f0f, eight = 0x08080808;
        a0 = make_int4(__vsub4(p.x & low, eight), __vsub4(p.y & low, eight), __vsub4(p.z & low, eight), __vsub4(p.w & low, eight));
        a1 = make_int4(__vsub4((int)(((unsigned)p.x >> 4) & low), eight), __vsub4((int)(((unsigned)p.y >> 4) & low), eight), __vsub4((int)(((unsigned)p.z >> 4) & low), eight), __vsub4((int)(((unsigned)p.w >> 4) & low), eight));
    } else {
        a0 = __ldg((const int4*)wr + 2 * k);
        a1 = __ldg((const int4*)wr + 2 * k + 1);
    }
}

// out[z · rows + row] = W[row] · x_z for the tokens z < ntok of the quantised rows (xq, xs) (rows
// of `blocks` blocks), with llm_q8_matvec's per-token bits. Lane (r = L / 4, c = L % 4) of a warp
// owns weight rows r, r + 8, … (MM_RPL of the warp's 8 · MM_RPL) and class c: it adds the terms of
// blocks c, c + 4, … in increasing order, which is chain_terms' class-c chain, so a row is
// (l0 + l1) + (l2 + l3) of its four lanes, as finish_row. Each lane loads its weight blocks once
// and uses them for the block's MM_TOK tokens, whose activation blocks are staged in shared memory
// (the lanes of a class read the same one, a broadcast, used for all the lane's rows). Grid: x =
// tiles of MM_TOK tokens (adjacent blocks share their weight rows in L2), y = groups of
// 8 · MM_RPL · MM_WARPS rows.
template <int Q4>
__device__ __forceinline__ void quant_matmul(const unsigned char* wbytes, const float* ws, const signed char* xq, const float* xs, float* out, unsigned rows, unsigned blocks, unsigned ntok) {
    __shared__ int4 tile_q[MM_TOK][MM_KC * 2];
    __shared__ float tile_s[MM_TOK][MM_KC];
    unsigned lane = threadIdx.x & 31u, warp = threadIdx.x >> 5, c = lane & 3u;
    unsigned row0 = (blockIdx.y * MM_WARPS + warp) * 8u * MM_RPL + (lane >> 2);
    unsigned z0 = blockIdx.x * MM_TOK;
    unsigned nt = ntok - z0 < MM_TOK ? ntok - z0 : MM_TOK;
    const unsigned char* wr[MM_RPL];
    const float* sr[MM_RPL];
    float acc[MM_RPL][MM_TOK];
#pragma unroll
    for (int r = 0; r < MM_RPL; r++) {
        unsigned row = row0 + 8u * r;
        size_t rc = row < rows ? row : rows - 1u; // rows past the end read the last one, unwritten
        wr[r] = wbytes + rc * blocks * (Q4 ? 16u : 32u);
        sr[r] = ws + rc * blocks;
#pragma unroll
        for (int t = 0; t < MM_TOK; t++) acc[r][t] = 0.0f;
    }
    const int4* x = (const int4*)xq;
    for (unsigned base = 0; base < blocks; base += MM_KC) {
        __syncthreads();
        for (unsigned i = threadIdx.x; i < MM_TOK * MM_KC * 2u; i += blockDim.x) {
            unsigned t = i / (MM_KC * 2u), j = i % (MM_KC * 2u), k = base + j / 2u;
            tile_q[t][j] = t < nt && k < blocks ? __ldg(x + ((size_t)(z0 + t) * blocks + k) * 2u + (j & 1u)) : make_int4(0, 0, 0, 0);
        }
        for (unsigned i = threadIdx.x; i < MM_TOK * MM_KC; i += blockDim.x) {
            unsigned t = i / MM_KC, k = base + i % MM_KC;
            tile_s[t][i % MM_KC] = t < nt && k < blocks ? __ldg(xs + (size_t)(z0 + t) * blocks + k) : 0.0f;
        }
        __syncthreads();
        // blocks past the end (a ragged last step) are read as block 0 and not added
        unsigned live = blocks - base;
#pragma unroll
        for (unsigned kk = 0; kk < MM_KC; kk += 4u) {
            unsigned j = kk + c;
            bool in = j < live;
            unsigned k = in ? base + j : 0u;
            int4 a0[MM_RPL], a1[MM_RPL];
            float sw[MM_RPL];
#pragma unroll
            for (int r = 0; r < MM_RPL; r++) {
                weight_block<Q4>(wr[r], k, a0[r], a1[r]);
                sw[r] = __ldg(sr[r] + k);
            }
#pragma unroll
            for (int t = 0; t < MM_TOK; t++) {
                int4 x0 = tile_q[t][2 * j], x1 = tile_q[t][2 * j + 1];
                float sx = tile_s[t][j];
#pragma unroll
                for (int r = 0; r < MM_RPL; r++) {
                    float term = __fmul_rn((float)block_dot(a0[r], a1[r], x0, x1), __fmul_rn(sw[r], sx));
                    if (in) acc[r][t] = __fadd_rn(acc[r][t], term);
                }
            }
        }
    }
    unsigned g = lane & ~3u;
#pragma unroll
    for (int r = 0; r < MM_RPL; r++) {
        unsigned row = row0 + 8u * r;
#pragma unroll
        for (int t = 0; t < MM_TOK; t++) {
            float l0 = __shfl_sync(FULL_MASK, acc[r][t], g), l1 = __shfl_sync(FULL_MASK, acc[r][t], g + 1u);
            float l2 = __shfl_sync(FULL_MASK, acc[r][t], g + 2u), l3 = __shfl_sync(FULL_MASK, acc[r][t], g + 3u);
            if (c == 0u && (unsigned)t < nt && row < rows) out[(size_t)(z0 + t) * rows + row] = __fadd_rn(__fadd_rn(l0, l1), __fadd_rn(l2, l3));
        }
    }
}

extern "C" __global__ void __launch_bounds__(128) llm_q8_matmul(const signed char* wq, const float* ws, const signed char* xq, const float* xs, float* out, unsigned rows, unsigned blocks, unsigned ntok) {
    quant_matmul<0>((const unsigned char*)wq, ws, xq, xs, out, rows, blocks, ntok);
}

extern "C" __global__ void __launch_bounds__(128) llm_q4_matmul(const unsigned char* wp, const float* ws, const signed char* xq, const float* xs, float* out, unsigned rows, unsigned blocks, unsigned ntok) {
    quant_matmul<1>(wp, ws, xq, xs, out, rows, blocks, ntok);
}

// llm_rope on `ntok` rows of `stride` values: row z at table row row0 + z.
extern "C" __global__ void llm_rope_rows(float* x, const float* cos_t, const float* sin_t, unsigned heads, unsigned hd, unsigned rot, unsigned row0, unsigned ntok, unsigned stride) {
    unsigned half = rot / 2u, per = heads * half;
    for (unsigned t = blockIdx.x * blockDim.x + threadIdx.x; t < ntok * per; t += gridDim.x * blockDim.x) {
        unsigned z = t / per, h = t % per / half, i = t % half;
        size_t at = (size_t)(row0 + z) * half + i;
        float c = cos_t[at], s = sin_t[at];
        float* head = x + (size_t)z * stride + (size_t)h * hd;
        float a = head[i], b = head[i + half];
        head[i] = __fsub_rn(__fmul_rn(a, c), __fmul_rn(b, s));
        head[i + half] = __fadd_rn(__fmul_rn(b, c), __fmul_rn(a, s));
    }
}

// The first position query z (at position pos0 + z) sees: window 0 = no window.
__device__ __forceinline__ unsigned first_seen(unsigned pos, unsigned window) {
    return window != 0u && pos + 1u > window ? pos + 1u - window : 0u;
}

#define SC_TOK 4    // queries per thread of the multi-token scores
#define AV_TOK 16   // queries per block of the multi-token weighted values

// llm_attn_scores for the queries of tile blockIdx.y (SC_TOK rows of q, rows of heads · hd; query z
// at position pos0 + z): scores[(z · heads + h) · ctx + p] for the positions it sees, p counted
// from its first. A thread takes one (head, position) of the tile's span and reads that key row
// once for the tile's queries; each score keeps the one-token kernel's eight partial sums.
extern "C" __global__ void llm_attn_scores_rows(const float* q, const float* keys, float* scores, unsigned heads, unsigned group, unsigned hd, unsigned width, unsigned ctx, float scale, unsigned pos0, unsigned window, unsigned ntok) {
    unsigned z0 = blockIdx.y * SC_TOK, nt = ntok - z0 < SC_TOK ? ntok - z0 : SC_TOK;
    unsigned lo = first_seen(pos0 + z0, window), hi = pos0 + z0 + nt - 1u, span = hi + 1u - lo;
    unsigned full = hd / 8u * 8u;
    for (unsigned t = blockIdx.x * blockDim.x + threadIdx.x; t < heads * span; t += gridDim.x * blockDim.x) {
        unsigned h = t / span, at = lo + t % span;
        const float* kp = keys + (size_t)at * width + (size_t)(h / group) * hd;
        float acc[SC_TOK][8];
        bool seen[SC_TOK];
#pragma unroll
        for (int u = 0; u < SC_TOK; u++) {
            unsigned pos = pos0 + z0 + u;
            seen[u] = (unsigned)u < nt && at <= pos && at >= first_seen(pos, window);
            for (int l = 0; l < 8; l++) acc[u][l] = 0.0f;
        }
        for (unsigned j = 0; j < full; j += 8u) {
            float kv[8];
            for (int l = 0; l < 8; l++) kv[l] = kp[j + l];
#pragma unroll
            for (int u = 0; u < SC_TOK; u++) {
                if (!seen[u]) continue;
                const float* qh = q + ((size_t)(z0 + u) * heads + h) * hd + j;
                for (int l = 0; l < 8; l++) acc[u][l] = __fadd_rn(acc[u][l], __fmul_rn(qh[l], kv[l]));
            }
        }
#pragma unroll
        for (int u = 0; u < SC_TOK; u++) {
            if (!seen[u]) continue;
            const float* qh = q + ((size_t)(z0 + u) * heads + h) * hd;
            float tail = 0.0f;
            for (unsigned j = full; j < hd; j++) tail = __fadd_rn(tail, __fmul_rn(qh[j], kp[j]));
            float r = __fadd_rn(__fadd_rn(__fadd_rn(__fadd_rn(acc[u][0], acc[u][4]), __fadd_rn(acc[u][1], acc[u][5])), __fadd_rn(__fadd_rn(acc[u][2], acc[u][6]), __fadd_rn(acc[u][3], acc[u][7]))), tail);
            unsigned pos = pos0 + z0 + u;
            scores[((size_t)(z0 + u) * heads + h) * ctx + (at - first_seen(pos, window))] = __fmul_rn(r, scale);
        }
    }
}

// llm_attn_softmax for head blockIdx.x of query row blockIdx.y: inv[z · heads + h].
extern "C" __global__ void llm_attn_softmax_rows(float* scores, float* inv, unsigned ctx, unsigned pos0, unsigned window) {
    __shared__ float part[256];
    unsigned pos = pos0 + blockIdx.y, len = pos + 1u - first_seen(pos, window);
    size_t r = (size_t)blockIdx.y * gridDim.x + blockIdx.x;
    float* s = scores + r * ctx;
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
        inv[r] = __fdiv_rn(1.0f, sum);
    }
}

// llm_attn_values for the queries of tile blockIdx.y (AV_TOK rows) and head blockIdx.x: thread c
// (blockDim = hd) reads value column c of each position once for the tile's queries and adds
// w · v for each query that sees it, in increasing position order; out row z of heads · hd values.
extern "C" __global__ void __launch_bounds__(1024) llm_attn_values_rows(const float* scores, const float* values, const float* inv, float* out, unsigned heads, unsigned group, unsigned hd, unsigned width, unsigned ctx, unsigned pos0, unsigned window, unsigned ntok) {
    unsigned h = blockIdx.x, c = threadIdx.x;
    unsigned z0 = blockIdx.y * AV_TOK, nt = ntok - z0 < AV_TOK ? ntok - z0 : AV_TOK;
    if (c >= hd) return;
    unsigned lo = first_seen(pos0 + z0, window), hi = pos0 + z0 + nt - 1u;
    const float* v = values + (size_t)(h / group) * hd + c;
    const float* w = scores + ((size_t)z0 * heads + h) * ctx; // query z0 + u at w + u · heads · ctx
    size_t stride = (size_t)heads * ctx;
    float acc[AV_TOK];
#pragma unroll
    for (int u = 0; u < AV_TOK; u++) acc[u] = 0.0f;
    for (unsigned at = lo; at <= hi; at++) {
        float vv = v[(size_t)at * width];
#pragma unroll
        for (int u = 0; u < AV_TOK; u++) {
            unsigned pos = pos0 + z0 + u, f = first_seen(pos, window);
            if ((unsigned)u < nt && at >= f && at <= pos) acc[u] = __fadd_rn(acc[u], __fmul_rn(w[u * stride + (at - f)], vv));
        }
    }
#pragma unroll
    for (int u = 0; u < AV_TOK; u++) {
        if ((unsigned)u < nt) out[((size_t)(z0 + u) * heads + h) * hd + c] = __fmul_rn(acc[u], inv[(size_t)(z0 + u) * heads + h]);
    }
}
