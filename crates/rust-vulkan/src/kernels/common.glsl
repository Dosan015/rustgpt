// Put after `#version 450` in front of every kernel of ops.rs (as rust-cuda's common.cu).
//
// Exactness: Vulkan rounds +, −, × and fma correctly, but division and sqrt only to a few
// ulp, and a compiler may fuse a·b + c into one fma. Expressions that must give the CPU's
// bits are `precise` (no fusion) and avoid division and sqrt.

// rust-math's `vmath::exp_f32`, operation for operation, so the bits equal the CPU's
// (except that results below 2^-126 may be flushed to zero by the GPU).
float exp_cpu(float xin) {
    const float MAGIC = 12582912.0;
    precise float x = xin;
    bool underflow = x < -104.0;
    x = x > 89.0 ? 89.0 : x;
    x = underflow ? 0.0 : x;
    precise float shifted = x * 1.44269504088896340736 + MAGIC;
    precise float n = shifted - MAGIC;
    precise float r = (x - n * 0.693359375) - n * -2.12194440e-4;
    precise float p = 1.9875691e-4;
    p = p * r + 1.3981999e-3;
    p = p * r + 8.333452e-3;
    p = p * r + 4.1665796e-2;
    p = p * r + 1.6666665e-1;
    p = p * r + 5e-1;
    p = p * (r * r) + r + 1.0;
    int ni = int(floatBitsToUint(shifted) - floatBitsToUint(MAGIC));
    int h = ni >> 1;
    precise float y = p * uintBitsToFloat(uint(h + 127) << 23) * uintBitsToFloat(uint(ni - h + 127) << 23);
    return underflow ? 0.0 : y;
}

// rust-grad's sigmoid: 1 / (1 + e^-x) (the division is the GPU's).
float sigmoid_cpu(float x) {
    precise float d = 1.0 + exp_cpu(-x);
    return 1.0 / d;
}

// Invocations per workgroup (a power of two; the host sets it per kernel).
#ifndef WG
#define WG 256u
#endif

// 64-bit integers as uvec2(low, high) words (shaderInt64 is optional).
uvec2 add64(uvec2 a, uvec2 b) {
    uint carry;
    uint lo = uaddCarry(a.x, b.x, carry);
    return uvec2(lo, a.y + b.y + carry);
}
uvec2 xor_shr64(uvec2 a, uint s) { // a ^ (a >> s), 0 < s < 32
    return a ^ uvec2((a.x >> s) | (a.y << (32u - s)), a.y >> s);
}
uvec2 mul64(uvec2 a, uvec2 b) { // the low 64 bits of a · b
    uint hi, lo;
    umulExtended(a.x, b.x, hi, lo);
    return uvec2(lo, hi + a.x * b.y + a.y * b.x);
}
uvec2 splitmix64(uvec2 z) {
    z = add64(z, uvec2(0x7f4a7c15u, 0x9e3779b9u));
    z = mul64(xor_shr64(z, 30u), uvec2(0x1ce4e5b9u, 0xbf58476du));
    z = mul64(xor_shr64(z, 27u), uvec2(0x133111ebu, 0x94d049bbu));
    return xor_shr64(z, 31u);
}
// Whether dropout (probability p, mask seed) drops element i: uniform(seed, i) < p, with
// uniform = the top 24 bits of splitmix64(seed ^ splitmix64(i)) / 2^24 (rust-cuda's mask).
bool dropped(uvec2 seed, float p, uint i) {
    uvec2 h = splitmix64(seed ^ splitmix64(uvec2(i, 0u)));
    return float(h.y >> 8) * (1.0 / 16777216.0) < p;
}

// Every invocation of the dispatch visits i = its index, + the dispatch's size, … below n.
#define GRID_STRIDE(i, n) for (uint i = gl_GlobalInvocationID.x; i < (n); i += gl_NumWorkGroups.x * gl_WorkGroupSize.x)

#ifdef ROW_REDUCE
// Reductions over a workgroup of WG invocations (one row per workgroup), in a fixed tree,
// so results do not change between runs. Every invocation gets the result.
shared float red[WG];

float row_sum(float v) {
    uint t = gl_LocalInvocationID.x;
    red[t] = v;
    barrier();
    for (uint s = WG / 2u; s > 0u; s >>= 1) {
        if (t < s) red[t] = red[t] + red[t + s];
        barrier();
    }
    float r = red[0];
    barrier();
    return r;
}

// The largest value, ignoring NaN like rust-grad's row_max (`v > m ? v : m`).
float row_max(float v) {
    uint t = gl_LocalInvocationID.x;
    red[t] = v;
    barrier();
    for (uint s = WG / 2u; s > 0u; s >>= 1) {
        if (t < s && red[t + s] > red[t]) red[t] = red[t + s];
        barrier();
    }
    float r = red[0];
    barrier();
    return r;
}
#endif
