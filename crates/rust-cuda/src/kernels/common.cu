// Shared by every kernel source: ops.rs puts this file in front of gemm.cu, gemm_bf16.cu,
// attention.cu and ops.cu, so the dropout mask and SwiGLU have one definition.

typedef unsigned long long u64;
typedef unsigned short u16;

// bf16 rounding in portable C (any architecture): to nearest, ties to even, as
// `cvt.rn.bf16.f32` and `Bf16::from_f32`; NaN stays NaN.
__device__ __forceinline__ u16 bf16_rn(float x) {
    unsigned u = __float_as_uint(x);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (u16)((u >> 16) | 0x40);
    return (u16)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
__device__ __forceinline__ float bf16_f(u16 h) { return __uint_as_float((unsigned)h << 16); }

__device__ __forceinline__ u64 splitmix64(u64 z) {
    z += 0x9e3779b97f4a7c15ull;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}

// Whether dropout (probability p, mask seed) drops element i: uniform(seed, i) < p.
__device__ __forceinline__ bool dropped(u64 seed, float p, u64 i) {
    float u = (float)(splitmix64(seed ^ splitmix64(i)) >> 40) * (1.0f / 16777216.0f);
    return u < p;
}

__device__ __forceinline__ float sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }

// SwiGLU: silu(g) · u
__device__ __forceinline__ float swiglu(float g, float u) { return g * sigmoid(g) * u; }

// The gradients of swiglu(g, u) for an output gradient d: du = d · silu(g),
// dg = d · u · silu'(g) with silu'(x) = σ(x)·(1 + x·(1 − σ(x))).
__device__ __forceinline__ void swiglu_backward(float g, float u, float d, float& dg, float& du) {
    float s = sigmoid(g);
    du = d * (g * s);
    dg = d * u * (s * (1.0f + g * (1.0f - s)));
}

// One output of a RoPE rotation by (c, s) = (cos, sin) of the angle: the first half of a
// head gives x·c − partner·s, the second half x·c + partner·s, where partner is the element
// half a head away. The inverse rotation passes −s. Rounded op by op (no FMA), as the CPU.
__device__ __forceinline__ float rope_one(float x, float partner, float c, float s, bool first) {
    float xc = __fmul_rn(x, c), ps = __fmul_rn(partner, s);
    return first ? __fsub_rn(xc, ps) : __fadd_rn(xc, ps);
}

// ---------------------------------------------------------------- GEMM epilogues
//
// What a GEMM does with an output v = alpha · (A·B)[i] at element i = row · ldc + column
// (one product, no split slice: ops.rs checks it). The extra matrices share C's layout.
//   0 plain:            C = v + beta · C
//   1 residual:         C = e0 + dropout(v)        (mask of element i; p = 0: no dropout)
//   2 SwiGLU:           C = v, e2 = swiglu(e0, v)   (C is the up projection, e0 the gate)
//   3 SwiGLU backward:  v is d(h); C = d(gate), e2 = d(up), from e0 = gate, e1 = up
//   4 RoPE:             C = rope(v), e0/e1 the cos/sin tables [positions, rope_half],
//                       position = row % rope_t, for columns below rope_cols (the others
//                       plain; only the staged bf16 epilogues: they need the element half a
//                       head away; `epilogue` itself never sees 4)
#define EPI_PARAMS int ep, const float* __restrict__ e0, const float* __restrict__ e1, float* __restrict__ e2, float p, float keep_scale, u64 seed, \
                   int rope_t, int rope_half, int rope_cols
#define EPI_ARGS ep, e0, e1, e2, p, keep_scale, seed, rope_t, rope_half, rope_cols

__device__ __forceinline__ void epilogue(float* C, long long i, float v, float beta, EPI_PARAMS) {
    switch (ep) {
        case 1: {
            float y = p > 0.0f ? (dropped(seed, p, (u64)i) ? 0.0f : v * keep_scale) : v;
            C[i] = __fadd_rn(e0[i], y);  // no FMA: the bits of a separate `add`
            break;
        }
        case 2:
            C[i] = v;
            e2[i] = swiglu(e0[i], v);
            break;
        case 3: {
            float dg, du;
            swiglu_backward(e0[i], e1[i], v, dg, du);
            C[i] = dg;
            e2[i] = du;
            break;
        }
        default:
            C[i] = beta == 0.0f ? v : v + beta * C[i];
    }
}

__device__ __forceinline__ bool aligned16(const void* p) { return ((unsigned long long)p & 15) == 0; }

// `epilogue` for the four elements i … i + 3 (i a multiple of 4, every pointer 16-byte
// aligned): float4 loads and stores, the same arithmetic per element.
__device__ __forceinline__ void epilogue4(float* C, long long i, float4 v, float beta, EPI_PARAMS) {
    switch (ep) {
        case 1: {
            float4 x = *reinterpret_cast<const float4*>(e0 + i);
            if (p > 0.0f) {
                v.x = dropped(seed, p, (u64)i) ? 0.0f : v.x * keep_scale;
                v.y = dropped(seed, p, (u64)i + 1) ? 0.0f : v.y * keep_scale;
                v.z = dropped(seed, p, (u64)i + 2) ? 0.0f : v.z * keep_scale;
                v.w = dropped(seed, p, (u64)i + 3) ? 0.0f : v.w * keep_scale;
            }
            *reinterpret_cast<float4*>(C + i) = make_float4(__fadd_rn(x.x, v.x), __fadd_rn(x.y, v.y), __fadd_rn(x.z, v.z), __fadd_rn(x.w, v.w));
            break;
        }
        case 2: {
            float4 g = *reinterpret_cast<const float4*>(e0 + i);
            *reinterpret_cast<float4*>(C + i) = v;
            *reinterpret_cast<float4*>(e2 + i) = make_float4(swiglu(g.x, v.x), swiglu(g.y, v.y), swiglu(g.z, v.z), swiglu(g.w, v.w));
            break;
        }
        case 3: {
            float4 g = *reinterpret_cast<const float4*>(e0 + i), u = *reinterpret_cast<const float4*>(e1 + i);
            float4 dg, du;
            swiglu_backward(g.x, u.x, v.x, dg.x, du.x);
            swiglu_backward(g.y, u.y, v.y, dg.y, du.y);
            swiglu_backward(g.z, u.z, v.z, dg.z, du.z);
            swiglu_backward(g.w, u.w, v.w, dg.w, du.w);
            *reinterpret_cast<float4*>(C + i) = dg;
            *reinterpret_cast<float4*>(e2 + i) = du;
            break;
        }
        default:
            if (beta != 0.0f) {
                float4 c = *reinterpret_cast<const float4*>(C + i);
                v = make_float4(v.x + beta * c.x, v.y + beta * c.y, v.z + beta * c.z, v.w + beta * c.w);
            }
            *reinterpret_cast<float4*>(C + i) = v;
    }
}
