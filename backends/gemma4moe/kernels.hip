// Gemma 4 26B A4B MoE kernels for RDNA4 (gfx1200 / gfx1201, wave32).
#include "kernels.hpp"

#include "../gemma4/ggml_quants.hpp"

#include <hip/hip_runtime.h>
#include <cstdint>

namespace g4moe::gpu {
namespace {
using g4::block_q4_0;
using g4::block_q8_0;

constexpr int kWave = 32;

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor(v, o, kWave);
    return v;
}
__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor(v, o, kWave));
    return v;
}
// 256-thread block sum (all threads get the result). smem: >= 8 floats.
__device__ __forceinline__ float block_sum256(float v, float* smem) {
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    v = warp_sum(v);
    __syncthreads();
    if (lane == 0) smem[wid] = v;
    __syncthreads();
    float t = lane < 8 ? smem[lane] : 0.0f;
    return warp_sum(t);
}
__device__ __forceinline__ float block_max256(float v, float* smem) {
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    v = warp_max(v);
    __syncthreads();
    if (lane == 0) smem[wid] = v;
    __syncthreads();
    float t = lane < 8 ? smem[lane] : 0.0f;
    return warp_max(t);
}
template <bool HI>
__device__ __forceinline__ uint32_t cvt_pk_fp8(float a, float b, uint32_t old) {
#if defined(__HIP_DEVICE_COMPILE__)
    return (uint32_t)__builtin_amdgcn_cvt_pk_fp8_f32(a, b, (int)old, HI);
#else
    (void)a; (void)b; return old;
#endif
}
__device__ __forceinline__ uint8_t f32_to_fp8(float v) {
    return (uint8_t)(cvt_pk_fp8<false>(v, 0.0f, 0u) & 0xFFu);
}

__device__ __forceinline__ float gelu_tanh(float x) {
    constexpr float kSqrt2OverPi = 0.79788456080286535587989211986876f, kCoef = 0.044715f;
    return 0.5f * x * (1.0f + tanhf(kSqrt2OverPi * x * (1.0f + kCoef * x * x)));
}

// Same quantizer as backends/gemma4 (wave32_store_q8_1): d = amax / 127, round to nearest even.
// Dense: rounded as in the kernels built with -ffast-math.
template <bool Dense = false>
__device__ __forceinline__ void store_q8_1(float val, block_q8_1& out) {
    const int lane = threadIdx.x & 31;
    const float amax = warp_max(fabsf(val));
    const float d = Dense ? amax * (1.0f / 127.0f) : amax / 127.0f;
    const float id = d != 0.0f ? 1.0f / d : 0.0f;
    int q = __float2int_rn(Dense ? d != 0.0f ? val * 127.0f * __builtin_amdgcn_rcpf(amax) : 0.0f : val * id);
    q = max(-127, min(127, q));
    out.qs[lane] = (int8_t)q;
    const float sum_q = warp_sum((float)q);
    if (lane == 0) {
        out.d = d;
        out.s = d * sum_q;
    }
}

__device__ __forceinline__ uint4 load_u128(const void* p) {
    uint4 v;
    __builtin_memcpy(&v, p, sizeof(v));
    return v;
}
__device__ __forceinline__ int sdot4(int a, int b, int c) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_sudot4(true, a, true, b, c, false);
#else
    (void)a;
    (void)b;
    return c;
#endif
}

struct XBlock {
    float d, s;
    int32_t q[8];
};
__device__ __forceinline__ XBlock load_x(const block_q8_1& x) {
    XBlock r;
    r.d = x.d;
    r.s = x.s;
    const uint4 a = load_u128(x.qs), b = load_u128(x.qs + 16);
    r.q[0] = (int32_t)a.x; r.q[1] = (int32_t)a.y; r.q[2] = (int32_t)a.z; r.q[3] = (int32_t)a.w;
    r.q[4] = (int32_t)b.x; r.q[5] = (int32_t)b.y; r.q[6] = (int32_t)b.z; r.q[7] = (int32_t)b.w;
    return r;
}
struct Q4Block {
    float d;
    uint4 q;
};

__device__ __forceinline__ Q4Block load_w(const block_q4_0& w) {
    return {g4::fp16_to_fp32(w.d), load_u128(w.qs)};
}

struct Q8Block {
    float d;
    int32_t q[8];
};

__device__ __forceinline__ Q8Block load_w8(const block_q8_0& w) {
    Q8Block r;
    r.d = g4::fp16_to_fp32(w.d);
    const uint4 a = load_u128(w.qs), b = load_u128(w.qs + 16);
    r.q[0] = (int32_t)a.x; r.q[1] = (int32_t)a.y; r.q[2] = (int32_t)a.z; r.q[3] = (int32_t)a.w;
    r.q[4] = (int32_t)b.x; r.q[5] = (int32_t)b.y; r.q[6] = (int32_t)b.z; r.q[7] = (int32_t)b.w;
    return r;
}

__device__ __forceinline__ float q8_0_fma(const Q8Block& w, const XBlock& x, float acc) {
#pragma clang fp reassociate(off) contract(off)
    int dot = 0;
#pragma unroll
    for (int k = 0; k < 8; ++k) dot = sdot4(w.q[k], x.q[k], dot);
    return __builtin_fmaf(w.d * x.d, (float)dot, acc);
}

__device__ __forceinline__ float q4_0_scaled_dot(const Q4Block& w, const XBlock& x) {
#pragma clang fp reassociate(off) contract(off)
    const uint4 v = w.q;
    const uint32_t w4[4] = {v.x, v.y, v.z, v.w};
    int dot = 0;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        dot = sdot4((int)(w4[k] & 0x0F0F0F0Fu), x.q[k], dot);
        dot = sdot4((int)((w4[k] >> 4) & 0x0F0F0F0Fu), x.q[k + 4], dot);
    }
    return __builtin_fmaf(x.d, (float)dot, -8.0f * x.s);
}

// Routed experts round this product before accumulating. The dense GEMV uses an explicit outer FMA.
__device__ __forceinline__ float q4_0_dot(const Q4Block& w, const XBlock& x) {
#pragma clang fp reassociate(off) contract(off)
    return w.d * q4_0_scaled_dot(w, x);
}

template <int M>
__global__ __launch_bounds__(256) void k_qkv(Q4Projection q, Q4Projection k, Q4Projection v,
                                           const block_q8_1* __restrict__ x, int E) {
#pragma clang fp reassociate(off) contract(off)
    int n = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31, nb = E / kQK;
    Q4Projection p = q;
    if (n >= q.rows) {
        n -= q.rows;
        p = k;
        if (n >= k.rows) {
            n -= k.rows;
            p = v;
        }
    }
    const auto* w = static_cast<const block_q4_0*>(p.weights) + (size_t)n * nb;
    float acc[M] = {};
    for (int ib = lane; ib < nb; ib += kWave) {
        const Q4Block wb = load_w(w[ib]);
#pragma unroll
        for (int m = 0; m < M; ++m)
            acc[m] = __builtin_fmaf(wb.d, q4_0_scaled_dot(wb, load_x(x[(size_t)m * nb + ib])), acc[m]);
    }
#pragma unroll
    for (int m = 0; m < M; ++m) {
        // The dense Gemma GEMV uses the ascending shuffle tree.
#pragma unroll
        for (int o = 1; o < kWave; o <<= 1) acc[m] += __shfl_xor(acc[m], o, kWave);
        if (lane == 0) p.output[(size_t)m * p.rows + n] = acc[m];
    }
}

// ---------------------------------------------------------------------------------------------------------------
template <int NPT>
__global__ __launch_bounds__(256) void k_moe_prep(float* __restrict__ x, const float* __restrict__ proj,
                                                  const float* __restrict__ post_attn, const float* __restrict__ ffn_w,
                                                  const float* __restrict__ pre2_w, const float* __restrict__ rsc,
                                                  block_q8_1* __restrict__ q8f, block_q8_1* __restrict__ q8p,
                                                  float* __restrict__ rin, float* __restrict__ pre2, int E, float eps) {
    __shared__ float red[8];
    const int m = blockIdx.x, t = threadIdx.x, wid = t >> 5;
    const size_t row = (size_t)m * E;
    const int nb = E / 32;
    float pv[NPT], xv[NPT];
    float ss = 0.0f;
#pragma unroll
    for (int j = 0; j < NPT; ++j) {
        pv[j] = proj[row + j * 256 + t];
        ss += pv[j] * pv[j];
    }
    const float inv = rsqrtf(block_sum256(ss, red) / (float)E + eps);
    float ss2 = 0.0f;
#pragma unroll
    for (int j = 0; j < NPT; ++j) {
        const int i = j * 256 + t;
        xv[j] = x[row + i] + pv[j] * inv * post_attn[i];
        x[row + i] = xv[j];
        ss2 += xv[j] * xv[j];
    }
    const float inv2 = rsqrtf(block_sum256(ss2, red) / (float)E + eps);
#pragma unroll
    for (int j = 0; j < NPT; ++j) {
        const int i = j * 256 + t, b = j * 8 + wid;
        const float n = xv[j] * inv2;
        store_q8_1(n * ffn_w[i], q8f[(size_t)m * nb + b]);
        const float p2 = n * pre2_w[i];
        store_q8_1(p2, q8p[(size_t)m * nb + b]);
        if (pre2) pre2[row + i] = p2;
        rin[row + i] = n * rsc[i];
    }
}

template <int NPT>
__global__ __launch_bounds__(256) void k_moe_prep_fp8(
    float* __restrict__ x, const float* __restrict__ proj, const float* __restrict__ post_attn,
    const float* __restrict__ ffn_w, const float* __restrict__ pre2_w, const float* __restrict__ rsc,
    uint8_t* __restrict__ fp8f, float* __restrict__ fp8f_sc, block_q8_1* __restrict__ q8f,
    uint8_t* __restrict__ fp8p, float* __restrict__ fp8p_sc, block_q8_1* __restrict__ q8p,
    float* __restrict__ rin, float* __restrict__ pre2, int E, float eps) {
    __shared__ float red[2][8];
    const int m = blockIdx.x, t = threadIdx.x, wid = t >> 5, lane = t & 31;
    const size_t row = (size_t)m * E;
    const int nb = E / 32;
    float pv[NPT], xv[NPT];
    float ss = 0.0f;
#pragma unroll
    for (int j = 0; j < NPT; ++j) {
        pv[j] = proj[row + j * 256 + t];
        ss += pv[j] * pv[j];
    }
    const float inv = rsqrtf(block_sum256(ss, red[0]) / (float)E + eps);
    float ss2 = 0.0f;
#pragma unroll
    for (int j = 0; j < NPT; ++j) {
        const int i = j * 256 + t;
        xv[j] = x[row + i] + pv[j] * inv * post_attn[i];
        x[row + i] = xv[j];
        ss2 += xv[j] * xv[j];
    }
    const float inv2 = rsqrtf(block_sum256(ss2, red[0]) / (float)E + eps);
    float fv[NPT], p2v[NPT];
    float amax_f = 0.0f, amax_p = 0.0f;
#pragma unroll
    for (int j = 0; j < NPT; ++j) {
        const int i = j * 256 + t;
        const float n = xv[j] * inv2;
        fv[j] = n * ffn_w[i];
        p2v[j] = n * pre2_w[i];
        amax_f = fmaxf(amax_f, fabsf(fv[j]));
        amax_p = fmaxf(amax_p, fabsf(p2v[j]));
        if (pre2) pre2[row + i] = p2v[j];
        rin[row + i] = n * rsc[i];
    }
    amax_f = warp_max(amax_f);
    amax_p = warp_max(amax_p);
    __syncthreads();
    if (lane == 0) {
        red[0][wid] = amax_f;
        red[1][wid] = amax_p;
    }
    __syncthreads();
    const float sc_f = fmaxf(warp_max(lane < 8 ? red[0][lane] : 0.0f) * (1.0f / 240.0f), 1e-12f);
    const float sc_p = fmaxf(warp_max(lane < 8 ? red[1][lane] : 0.0f) * (1.0f / 240.0f), 1e-12f);
    const float isc_f = 1.0f / sc_f, isc_p = 1.0f / sc_p;
    if (t == 0) {
        if (fp8f_sc) fp8f_sc[m] = sc_f;
        if (fp8p_sc) fp8p_sc[m] = sc_p;
    }
#pragma unroll
    for (int j = 0; j < NPT; ++j) {
        const int i = j * 256 + t;
        if (fp8f) fp8f[row + i] = f32_to_fp8(fv[j] * isc_f);
        if (q8f)  store_q8_1(fv[j], q8f[(size_t)m * nb + j * 8 + wid]);
        if (fp8p) fp8p[row + i] = f32_to_fp8(p2v[j] * isc_p);
        if (q8p)  store_q8_1(p2v[j], q8p[(size_t)m * nb + j * 8 + wid]);
    }
}

// One warp: softmax over n_expert (<= 128) logits, top-k (k <= 8) by probability (lower index wins ties),
// weights p_k / sum(p_top) * down_scale[e].
__device__ void warp_topk(const float* logits, const float* down_scale, int n_expert, int top_k, int* ids, float* wts) {
    const int lane = threadIdx.x & 31;
    float v[4];
    float mx = -INFINITY;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int e = lane + 32 * j;
        v[j] = e < n_expert ? __builtin_nontemporal_load(logits + e) : -INFINITY;
        mx = fmaxf(mx, v[j]);
    }
    mx = warp_max(mx);
    float sum = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        v[j] = (lane + 32 * j) < n_expert ? expf(v[j] - mx) : -1.0f;
        sum += v[j] > 0.0f ? v[j] : 0.0f;
    }
    sum = warp_sum(sum);
    int sel_id[8];
    float sel_p[8];
    for (int k = 0; k < top_k; ++k) {
        float bv = -2.0f;
        int bi = 1 << 30;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int e = lane + 32 * j;
            if (v[j] > bv || (v[j] == bv && e < bi)) { bv = v[j]; bi = e; }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor(bv, o, kWave);
            const int oi = __shfl_xor(bi, o, kWave);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        sel_id[k] = bi;
        sel_p[k] = bv / sum;
#pragma unroll
        for (int j = 0; j < 4; ++j)
            if (lane + 32 * j == bi) v[j] = -2.0f;
    }
    float wsum = 0.0f;
    for (int k = 0; k < top_k; ++k) wsum += sel_p[k];
    wsum = fmaxf(wsum, 6.103515625e-5f);
    for (int k = 0; k < top_k; ++k) {
        if (lane == k) {
            ids[k] = sel_id[k];
            wts[k] = (sel_p[k] / wsum) * down_scale[sel_id[k]];
        }
    }
}

template <int M>
__global__ __launch_bounds__(128) void k_router_decode(const float* __restrict__ rin, const float* __restrict__ Wr,
                                                       const float* __restrict__ down_scale, float* logits, int* ids,
                                                        float* wts, unsigned* counter, const int* table,
                                                        DecodeGroups* groups, int E, int n_expert, int top_k) {
    __shared__ bool last;
    const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int e = blockIdx.x * (blockDim.x >> 5) + wid;
    if (e < n_expert) {
        const float* w = Wr + (size_t)e * E;
        float acc[M];
#pragma unroll
        for (int m = 0; m < M; ++m) acc[m] = 0.0f;
        for (int i = lane * 4; i < E; i += 128) {
            const float4 wv = *(const float4*)(w + i);
#pragma unroll
            for (int m = 0; m < M; ++m) {
                const float4 xv = *(const float4*)(rin + (size_t)m * E + i);
                acc[m] += wv.x * xv.x + wv.y * xv.y + wv.z * xv.z + wv.w * xv.w;
            }
        }
#pragma unroll
        for (int m = 0; m < M; ++m) {
            const float r = warp_sum(acc[m]);
            if (lane == 0) logits[m * n_expert + e] = r;
        }
    }
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) last = atomicAdd(counter, 1u) == gridDim.x - 1;
    __syncthreads();
    if (!last) return;
    __threadfence();
    if (wid < M) warp_topk(logits + wid * n_expert, down_scale, n_expert, top_k, ids + wid * top_k, wts + wid * top_k);
    if constexpr (M > 1) {
        __shared__ int slots[M * kDecodeTopK];
        __syncthreads();
        if (wid == 0) {
            constexpr int total = M * kDecodeTopK;
            if (lane < total) slots[lane] = table[ids[lane]];
        }
        __syncthreads();
        if (wid == 0) {
            ExpertGroup group{};
            if (lane < M * kDecodeTopK) group = expert_group(slots, lane, M * kDecodeTopK);
            const unsigned leaders = static_cast<unsigned>(__ballot(group.count != 0));
            if (group.count) groups->experts[__popc(leaders & ((1u << lane) - 1u))] = group;
            if (lane == 0) groups->count = __popc(leaders);
        }
    }
    if (threadIdx.x == 0) *counter = 0u;
}

// Tiled router GEMV for prefill: 16 tokens x 128 experts per block.
__global__ __launch_bounds__(256) void k_router_tiled(const float* __restrict__ rin, const float* __restrict__ Wr,
                                                      float* __restrict__ logits, int M, int E, int n_expert) {
    __shared__ float xs[16][33];
    __shared__ float ws[128][33];
    const int t = threadIdx.x, m0 = blockIdx.x * 16;
    const int tm = t >> 4, te = t & 15;
    float acc[8] = {};
    for (int k0 = 0; k0 < E; k0 += 32) {
        for (int i = t; i < 16 * 32; i += 256) {
            const int r = i >> 5, c = i & 31;
            xs[r][c] = (m0 + r < M) ? rin[(size_t)(m0 + r) * E + k0 + c] : 0.0f;
        }
        for (int i = t; i < 128 * 32; i += 256) {
            const int r = i >> 5, c = i & 31;
            ws[r][c] = r < n_expert ? Wr[(size_t)r * E + k0 + c] : 0.0f;
        }
        __syncthreads();
#pragma unroll 4
        for (int c = 0; c < 32; ++c) {
            const float xv = xs[tm][c];
#pragma unroll
            for (int j = 0; j < 8; ++j) acc[j] += xv * ws[te + 16 * j][c];
        }
        __syncthreads();
    }
    if (m0 + tm < M)
#pragma unroll
        for (int j = 0; j < 8; ++j)
            if (te + 16 * j < n_expert) logits[(size_t)(m0 + tm) * n_expert + te + 16 * j] = acc[j];
}

__global__ __launch_bounds__(256) void k_topk(const float* logits, const float* down_scale, int* ids, float* wts,
                                              int M, int n_expert, int top_k) {
    const int m = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (m >= M) return;
    warp_topk(logits + (size_t)m * n_expert, down_scale, n_expert, top_k, ids + (size_t)m * top_k,
              wts + (size_t)m * top_k);
}

// ---------------------------------------------------------------------------------------------------------------
// Decode experts. Grid (EF/32, top_k, M); 8 warps x 4 rows of 32 gate and up rows -> one Q8_1 block.
__global__ __launch_bounds__(256) void k_expert_gate_up(const block_q4_0* __restrict__ gate_up,
                                                        const int* __restrict__ table, const int* __restrict__ ids,
                                                        const block_q8_1* __restrict__ x_q8,
                                                        block_q8_1* __restrict__ act, int E, int EF, int top_k,
                                                        size_t slot_blocks) {
    __shared__ float s_act[32];
    const int m = blockIdx.z, k = blockIdx.y, wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int e = ids[m * top_k + k];
    const int slot = table[e];
    if (slot < 0) return;
    const int nb = E / 32, nb_ef = EF / 32;
    const block_q4_0* Wg = gate_up + (size_t)slot * slot_blocks;
    const block_q4_0* Wu = Wg + (size_t)EF * nb;
    const block_q8_1* X = x_q8 + (size_t)m * nb;
    const int row0 = blockIdx.x * 32 + wid * 4;
    float ag[4] = {}, au[4] = {};
    for (int ib = lane; ib < nb; ib += 32) {
        const XBlock xb = load_x(X[ib]);
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            ag[r] += q4_0_dot(load_w(Wg[(size_t)(row0 + r) * nb + ib]), xb);
            au[r] += q4_0_dot(load_w(Wu[(size_t)(row0 + r) * nb + ib]), xb);
        }
    }
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const float g = warp_sum(ag[r]), u = warp_sum(au[r]);
        if (lane == 0) s_act[wid * 4 + r] = gelu_tanh(g) * u;
    }
    __syncthreads();
    if (wid == 0) store_q8_1(s_act[lane], act[((size_t)m * top_k + k) * nb_ef + blockIdx.x]);
}

// Grid (E/8, M): one warp per output row, summing all resident routed experts of the token in one pass.
__global__ __launch_bounds__(256) void k_expert_down_sum(const block_q4_0* __restrict__ down,
                                                         const int* __restrict__ table, const int* __restrict__ ids,
                                                         const float* __restrict__ wts,
                                                         const block_q8_1* __restrict__ act, float* __restrict__ out,
                                                         int E, int EF, int top_k, size_t slot_blocks) {
    __shared__ int s_slot[8];
    __shared__ float s_w[8];
    const int m = blockIdx.y, wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (int(threadIdx.x) < top_k) {
        s_slot[threadIdx.x] = table[ids[m * top_k + threadIdx.x]];
        s_w[threadIdx.x] = wts[m * top_k + threadIdx.x];
    }
    __syncthreads();
    const int n = blockIdx.x * 8 + wid;
    if (n >= E) return;
    const int nb = EF / 32, total = top_k * nb;
    float acc = 0.0f;
    for (int j = lane; j < total; j += 32) {
        const int k = j / nb, ib = j - k * nb;
        const int slot = s_slot[k];
        if (slot < 0) continue;
        const block_q4_0& w = down[(size_t)slot * slot_blocks + (size_t)n * nb + ib];
        acc += s_w[k] * q4_0_dot(load_w(w), load_x(act[((size_t)m * top_k + k) * nb + ib]));
    }
    acc = warp_sum(acc);
    if (lane == 0) out[(size_t)m * E + n] = acc;
}

// Each CTA emits one quantized activation block per routed token of the group.
template <int R>
__device__ __forceinline__ void grouped_gate_up(const block_q4_0* gate_up, const ExpertGroup& group,
                                               const block_q8_1* x_q8, block_q8_1* act, int E, size_t slot_blocks,
                                               float (*values)[32]) {
    constexpr int nb_ef = kExpertFf / kQK;
    constexpr int rows_per_pass = R <= 2 ? 4 : 2;
    const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31, nb = E / kQK;
    // Four routes times four gate/up rows exceed the register budget. Two passes keep the lane order and fit.
#pragma clang loop unroll(disable)
    for (int first = 0; first < 4; first += rows_per_pass) {
        const int row0 = blockIdx.x * kQK + wid * 4 + first;
        const block_q4_0* Wg = gate_up + (size_t)group.slot * slot_blocks + (size_t)row0 * nb;
        const block_q4_0* Wu = Wg + (size_t)kExpertFf * nb;
        float ag[rows_per_pass][R] = {}, au[rows_per_pass][R] = {};
        for (int ib = lane; ib < nb; ib += kWave) {
            XBlock x[R];
#pragma unroll
            for (int m = 0; m < R; ++m) x[m] = load_x(x_q8[(size_t)(group.routes[m] / kDecodeTopK) * nb + ib]);
#pragma unroll
            for (int r = 0; r < rows_per_pass; ++r) {
                const Q4Block g = load_w(Wg[(size_t)r * nb + ib]), u = load_w(Wu[(size_t)r * nb + ib]);
#pragma unroll
                for (int m = 0; m < R; ++m) {
                    ag[r][m] += q4_0_dot(g, x[m]);
                    au[r][m] += q4_0_dot(u, x[m]);
                }
            }
        }
#pragma unroll
        for (int r = 0; r < rows_per_pass; ++r) {
#pragma unroll
            for (int m = 0; m < R; ++m) {
                const float g = warp_sum(ag[r][m]), u = warp_sum(au[r][m]);
                if (lane == 0) values[m][wid * 4 + first + r] = gelu_tanh(g) * u;
            }
        }
    }
    __syncthreads();
    if (wid < R) store_q8_1(values[wid][lane], act[group.routes[wid] * nb_ef + blockIdx.x]);
}

__global__ __launch_bounds__(256) void k_grouped_gate_up(const block_q4_0* __restrict__ gate_up,
                                                        const DecodeGroups* __restrict__ groups,
                                                        const block_q8_1* __restrict__ x_q8,
                                                        block_q8_1* __restrict__ act, int E, size_t slot_blocks) {
    __shared__ float values[kMaxDecodeRows][32];
    const int g = blockIdx.y;
    if (g >= groups->count) return;
    const ExpertGroup& group = groups->experts[g];
    switch (group.count) {
        case 1: grouped_gate_up<1>(gate_up, group, x_q8, act, E, slot_blocks, values); break;
        case 2: grouped_gate_up<2>(gate_up, group, x_q8, act, E, slot_blocks, values); break;
        case 3: grouped_gate_up<3>(gate_up, group, x_q8, act, E, slot_blocks, values); break;
        case 4: grouped_gate_up<4>(gate_up, group, x_q8, act, E, slot_blocks, values); break;
    }
}

constexpr int kDownWaves = 4;
template <int M>
__global__ __launch_bounds__(kDownWaves * kWave) void k_grouped_down_sum(
    const block_q4_0* __restrict__ down, const int* __restrict__ table, const int* __restrict__ ids,
    const float* __restrict__ wts, const DecodeGroups* __restrict__ groups,
    const block_q8_1* __restrict__ act, float* __restrict__ out, int E, size_t slot_blocks) {
    constexpr int nb = kExpertFf / kQK, routes = M * kDecodeTopK;
    __shared__ float dots[kDownWaves][routes][nb];
    __shared__ bool hot[routes];
    __shared__ float weight[routes];
    const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int n = blockIdx.x * kDownWaves + wid; // hidden dimension is a multiple of kDownWaves
    if (threadIdx.x < routes) {
        hot[threadIdx.x] = table[ids[threadIdx.x]] >= 0;
        weight[threadIdx.x] = wts[threadIdx.x];
    }
    // Compute the raw block dots in expert order, with one weight load feeding all routes of that expert.
    const int count = groups->count;
    if (lane < nb) {
        for (int g = 0; g < count; ++g) {
            const ExpertGroup& group = groups->experts[g];
            const Q4Block w = load_w(down[(size_t)group.slot * slot_blocks + (size_t)n * nb + lane]);
#pragma unroll
            for (int r = 0; r < M; ++r) {
                if (r >= group.count) break;
                const int route = group.routes[r];
                dots[wid][route][lane] = q4_0_dot(w, load_x(act[route * nb + lane]));
            }
        }
    }
    __syncthreads();
    // Replay the M=1 lane assignment, multiply/add order and shuffle tree, including holes for CPU experts.
#pragma unroll
    for (int m = 0; m < M; ++m) {
        float acc = 0.0f;
#pragma unroll
        for (int j = lane; j < kDecodeTopK * nb; j += kWave) {
            const int route = m * kDecodeTopK + j / nb;
            if (hot[route]) acc += weight[route] * dots[wid][route][j % nb];
        }
        acc = warp_sum(acc);
        if (lane == 0) out[(size_t)m * E + n] = acc;
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Prefill routing: deterministic per-expert slot lists (slot order) and TILE_M-row tiles. One block of 1024 threads.
template <int TILE_M>
__global__ __launch_bounds__(1024) void k_route_build(const int* __restrict__ ids, const int* __restrict__ table,
                                                      int M, int n_expert, int top_k, int* __restrict__ perm,
                                                      int* __restrict__ inv_perm, int* __restrict__ tiles,
                                                      int* __restrict__ n_tiles, int max_tiles,
                                                      unsigned* __restrict__ use) {
    __shared__ int cnt[256], off[257];
    const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31, nw = blockDim.x >> 5;
    const int total = M * top_k;
    const unsigned long long lt = (1ull << lane) - 1ull;
    for (int e = wid; e < n_expert; e += nw) {
        int c = 0;
        if (table[e] >= 0) {
            for (int base = 0; base < total; base += 32) {
                const int s = base + lane;
                const bool hit = s < total && ids[s] == e;
                c += __popcll(__ballot(hit));
            }
        }
        if (lane == 0) cnt[e] = c;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        int acc = 0, nt = 0;
        for (int e = 0; e < n_expert; ++e) {
            off[e] = acc;
            for (int r = 0; r < cnt[e]; r += TILE_M) {
                if (nt < max_tiles) {
                    tiles[nt * 4 + 0] = e;
                    tiles[nt * 4 + 1] = acc + r;
                    tiles[nt * 4 + 2] = min(TILE_M, cnt[e] - r);
                    tiles[nt * 4 + 3] = 0;
                }
                ++nt;
            }
            acc += cnt[e];
        }
        off[n_expert] = acc;
        n_tiles[0] = min(nt, max_tiles);
        n_tiles[1] = acc;
    }
    if (use && threadIdx.x < n_expert) {
        n_tiles[kTileCounts + threadIdx.x] = cnt[threadIdx.x];
        use[threadIdx.x] += cnt[threadIdx.x];
    }
    __syncthreads();
    for (int e = wid; e < n_expert; e += nw) {
        if (table[e] < 0) continue;
        int pos = off[e];
        for (int base = 0; base < total; base += 32) {
            const int s = base + lane;
            const bool hit = s < total && ids[s] == e;
            const unsigned long long mask = __ballot(hit);
            if (hit) {
                const int p = pos + __popcll(mask & lt);
                perm[p] = s;
                if (inv_perm) inv_perm[s] = p;
            }
            pos += __popcll(mask);
        }
    }
}

// Grouped Q4_0 x Q8_1 WMMA GEMM (64 x 64 tiles, 4 waves), adapted from backends/gemma4 k_gemm_wmma_q32 with a row
// gather (perm -> slot -> X row) and scatter (Y row = slot), so each output element has the same arithmetic.
using i32x2 = __attribute__((__vector_size__(2 * sizeof(int)))) int;
using i32x8 = __attribute__((__vector_size__(8 * sizeof(int)))) int;
using floatx8 = __attribute__((__vector_size__(8 * sizeof(float)))) float;

__device__ __forceinline__ i32x8 wmma_iu8(i32x2 a, i32x2 b, i32x8 c) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a, true, b, c, false);
#else
    (void)a; (void)b;
    return c;
#endif
}
__device__ __forceinline__ floatx8 wmma_fp8(i32x2 a, i32x2 b, floatx8 c) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a, b, c);
#else
    (void)a; (void)b;
    return c;
#endif
}
__device__ __forceinline__ uint32_t q4_0_4_to_fp8(uint32_t w, int shift, float d, float bias) {
    const uint32_t m = w >> shift;
    const float f0 = __fmaf_rn((float)( m        & 0xFu), d, bias);
    const float f1 = __fmaf_rn((float)((m >>  8) & 0xFu), d, bias);
    const float f2 = __fmaf_rn((float)((m >> 16) & 0xFu), d, bias);
    const float f3 = __fmaf_rn((float)((m >> 24) & 0xFu), d, bias);
    uint32_t u = 0;
    u = cvt_pk_fp8<false>(f0, f1, u);
    u = cvt_pk_fp8<true>(f2, f3, u);
    return u;
}
__device__ __forceinline__ i32x2 load_i8x8(const void* p) {
    i32x2 v;
    __builtin_memcpy(&v, p, 8);
    return v;
}

template <bool Cached>
__global__ __launch_bounds__(128) void k_moe_gemm(const block_q4_0* __restrict__ W, const int* __restrict__ table,
                                                  const int* __restrict__ tiles, const int* __restrict__ n_tiles,
                                                  const int* __restrict__ perm, const block_q8_1* __restrict__ X,
                                                  int x_div, float* __restrict__ Y, const float* __restrict__ row_scale,
                                                  int N, int K, size_t slot_blocks, const std::uint64_t* __restrict__ where,
                                                  size_t part) {
    __shared__ alignas(16) int8_t x_sh[64][72];
    __shared__ alignas(16) int8_t w_sh[64][72];
    __shared__ alignas(16) float x_d[2][64];
    __shared__ alignas(16) float w_d[2][64];
    __shared__ int s_slot[64];

    const int tile = blockIdx.y;
    if (tile >= *n_tiles) return;
    const int e = tiles[tile * 4 + 0], r0 = tiles[tile * 4 + 1], rows = tiles[tile * 4 + 2];
    if (Cached && !where[e]) return;
    const int n_blk = K >> 5;
    const block_q4_0* We = Cached ? reinterpret_cast<const block_q4_0*>(where[e] + part) : W + (size_t)table[e] * slot_blocks;

    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const int lane_i = lane & 15, lane_h = lane >> 4, wm = wid >> 1, wn = wid & 1;
    const int n0 = blockIdx.x * 64;
    if (n0 >= N) return;
    if (tid < 64) s_slot[tid] = tid < rows ? perm[r0 + tid] : -1;
    __syncthreads();

    float acc[2][2][8];
#pragma unroll
    for (int mi = 0; mi < 2; ++mi)
#pragma unroll
        for (int ni = 0; ni < 2; ++ni)
#pragma unroll
            for (int l = 0; l < 8; ++l) acc[mi][ni][l] = 0.0f;

    const int r_load = tid >> 1, s_load = tid & 1;
    const int slot_load = s_slot[r_load];
    const block_q8_1* x_row = slot_load >= 0 ? X + (size_t)(slot_load / x_div) * n_blk : nullptr;

    for (int ib = 0; ib < n_blk; ib += 2) {
        const bool has_s = ib + s_load < n_blk;
        if (x_row && has_s) {
            const block_q8_1& xb = x_row[ib + s_load];
            const uint4 x0 = load_u128(xb.qs), x1 = load_u128(xb.qs + 16);
            __builtin_memcpy(&x_sh[r_load][s_load * 32 + 0], &x0, 16);
            __builtin_memcpy(&x_sh[r_load][s_load * 32 + 16], &x1, 16);
            x_d[s_load][r_load] = xb.d;
        } else {
            const uint4 z = make_uint4(0, 0, 0, 0);
            __builtin_memcpy(&x_sh[r_load][s_load * 32 + 0], &z, 16);
            __builtin_memcpy(&x_sh[r_load][s_load * 32 + 16], &z, 16);
            x_d[s_load][r_load] = 0.0f;
        }
        const int gn = n0 + r_load;
        if (gn < N && has_s) {
            const block_q4_0& wb = We[(size_t)gn * n_blk + ib + s_load];
            const uint4 q = load_u128(wb.qs);
            const uint32_t qw[4] = {q.x, q.y, q.z, q.w};
            uint32_t lo[4], hi[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                // nibble - 8 per byte without borrows: (n | 0x80) - 8 keeps each byte in [0x78, 0x87] -> xor 0x80
                lo[j] = (((qw[j] & 0x0F0F0F0Fu) | 0x80808080u) - 0x08080808u) ^ 0x80808080u;
                hi[j] = ((((qw[j] >> 4) & 0x0F0F0F0Fu) | 0x80808080u) - 0x08080808u) ^ 0x80808080u;
            }
            __builtin_memcpy(&w_sh[r_load][s_load * 32 + 0], lo, 16);
            __builtin_memcpy(&w_sh[r_load][s_load * 32 + 16], hi, 16);
            w_d[s_load][r_load] = g4::fp16_to_fp32(wb.d);
        } else {
            const uint4 z = make_uint4(0, 0, 0, 0);
            __builtin_memcpy(&w_sh[r_load][s_load * 32 + 0], &z, 16);
            __builtin_memcpy(&w_sh[r_load][s_load * 32 + 16], &z, 16);
            w_d[s_load][r_load] = 0.0f;
        }
        __syncthreads();
#pragma unroll
        for (int sb = 0; sb < 2; ++sb) {
            const int k0 = sb * 32 + lane_h * 8, k1 = k0 + 16;
            i32x2 a0[2], a1[2], b0[2], b1[2];
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const int rm = wm * 32 + mi * 16 + lane_i;
                a0[mi] = load_i8x8(&x_sh[rm][k0]);
                a1[mi] = load_i8x8(&x_sh[rm][k1]);
            }
#pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                const int rn = wn * 32 + ni * 16 + lane_i;
                b0[ni] = load_i8x8(&w_sh[rn][k0]);
                b1[ni] = load_i8x8(&w_sh[rn][k1]);
            }
#pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                const float wd = w_d[sb][wn * 32 + ni * 16 + lane_i];
#pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    i32x8 idot = {0, 0, 0, 0, 0, 0, 0, 0};
                    idot = wmma_iu8(a0[mi], b0[ni], idot);
                    idot = wmma_iu8(a1[mi], b1[ni], idot);
                    const int mb = wm * 32 + mi * 16 + lane_h * 8;
                    const float4 xd0 = *(const float4*)&x_d[sb][mb + 0];
                    const float4 xd1 = *(const float4*)&x_d[sb][mb + 4];
                    acc[mi][ni][0] += (float)idot[0] * (wd * xd0.x);
                    acc[mi][ni][1] += (float)idot[1] * (wd * xd0.y);
                    acc[mi][ni][2] += (float)idot[2] * (wd * xd0.z);
                    acc[mi][ni][3] += (float)idot[3] * (wd * xd0.w);
                    acc[mi][ni][4] += (float)idot[4] * (wd * xd1.x);
                    acc[mi][ni][5] += (float)idot[5] * (wd * xd1.y);
                    acc[mi][ni][6] += (float)idot[6] * (wd * xd1.z);
                    acc[mi][ni][7] += (float)idot[7] * (wd * xd1.w);
                }
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int ni = 0; ni < 2; ++ni) {
        const int col = n0 + wn * 32 + ni * 16 + lane_i;
        if (col >= N) continue;
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            const int mb = wm * 32 + mi * 16 + lane_h * 8;
#pragma unroll
            for (int l = 0; l < 8; ++l) {
                const int slot = s_slot[mb + l];
                if (slot >= 0) Y[(size_t)slot * N + col] = acc[mi][ni][l] * (row_scale ? row_scale[slot] : 1.0f);
            }
        }
    }
}

// Grouped Q4_0 x FP8 E4M3 WMMA GEMM (128x128x64 double-buffered, 72B padded 0-conflict stride).
// Writes perm-contiguous FP16 outputs (Y_f16[(r0 + r) * N + col]) to halve DRAM traffic and eliminate scatter/gather.
template <bool Cached, bool X_CONTIG>
__global__ __launch_bounds__(256) void k_moe_gemm_fp8(
    const block_q4_0* __restrict__ W, const int* __restrict__ table, const int* __restrict__ tiles,
    const int* __restrict__ n_tiles, const int* __restrict__ perm, const uint8_t* __restrict__ X_fp8,
    const float* __restrict__ X_sc, int x_div, _Float16* __restrict__ Y_f16, const float* __restrict__ row_scale,
    const float* __restrict__ expert_ps, int N, int K, size_t slot_blocks, const std::uint64_t* __restrict__ where,
    size_t part) {
    __shared__ alignas(16) uint8_t x_sh[2][128][72];
    __shared__ alignas(16) uint8_t w_sh[2][128][72];
    __shared__ int s_slot[128];

    const int tile = blockIdx.y;
    if (tile >= *n_tiles) return;
    const int e = tiles[tile * 4 + 0], r0 = tiles[tile * 4 + 1], rows = tiles[tile * 4 + 2];
    if (Cached && !where[e]) return;
    const int n0 = blockIdx.x * 128;
    if (n0 >= N) return;

    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const int lane_i = lane & 15, lane_h = lane >> 4, wm = wid >> 2, wn = wid & 3;
    if (tid < 128) s_slot[tid] = tid < rows ? perm[r0 + tid] : -1;
    __syncthreads();

    floatx8 acc[4][2];
#pragma unroll
    for (int mi = 0; mi < 4; ++mi)
#pragma unroll
        for (int ni = 0; ni < 2; ++ni)
            acc[mi][ni] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    const int n_blk = K >> 5;
    const block_q4_0* We = Cached ? reinterpret_cast<const block_q4_0*>(where[e] + part)
                                  : W + (size_t)table[e] * slot_blocks;
    const float w_ps = expert_ps ? expert_ps[e] : 256.0f;
    const int r_ld = tid >> 1, s_ld = tid & 1;
    const int gn = n0 + r_ld;
    const block_q4_0* w_row = (gn < N) ? (We + (size_t)gn * n_blk) : nullptr;
    const uint8_t* x_row = nullptr;
    if constexpr (X_CONTIG) {
        if (r_ld < rows) x_row = X_fp8 + (size_t)(r0 + r_ld) * K + s_ld * 32;
    } else {
        const int sl = s_slot[r_ld];
        if (sl >= 0) x_row = X_fp8 + (size_t)(sl / x_div) * K + s_ld * 32;
    }

    struct XL { uint4 a, b; };
    struct WL { uint4 q; uint16_t d; };
    auto load_g = [&](int ib, XL& xl, WL& wl) __attribute__((always_inline)) {
        const bool ok = (ib + s_ld < n_blk);
        if (x_row && ok) {
            const uint8_t* xp = x_row + (size_t)ib * 32;
            xl.a = *(const uint4*)(xp + 0);
            xl.b = *(const uint4*)(xp + 16);
        } else {
            xl.a = make_uint4(0, 0, 0, 0);
            xl.b = make_uint4(0, 0, 0, 0);
        }
        if (w_row && ok) {
            const block_q4_0& wb = w_row[ib + s_ld];
            wl.q = load_u128(wb.qs);
            wl.d = wb.d;
        } else {
            wl.q = make_uint4(0, 0, 0, 0);
            wl.d = 0;
        }
    };
    auto store_s = [&](int buf, const XL& xl, const WL& wl) __attribute__((always_inline)) {
        __builtin_memcpy(&x_sh[buf][r_ld][s_ld * 32 +  0], &xl.a, 16);
        __builtin_memcpy(&x_sh[buf][r_ld][s_ld * 32 + 16], &xl.b, 16);
        const float d = g4::fp16_to_fp32(wl.d) * w_ps;
        const float bias = -8.0f * d;
        uint4 w0, w1;
        w0.x = q4_0_4_to_fp8(wl.q.x, 0, d, bias); w0.y = q4_0_4_to_fp8(wl.q.y, 0, d, bias);
        w0.z = q4_0_4_to_fp8(wl.q.z, 0, d, bias); w0.w = q4_0_4_to_fp8(wl.q.w, 0, d, bias);
        w1.x = q4_0_4_to_fp8(wl.q.x, 4, d, bias); w1.y = q4_0_4_to_fp8(wl.q.y, 4, d, bias);
        w1.z = q4_0_4_to_fp8(wl.q.z, 4, d, bias); w1.w = q4_0_4_to_fp8(wl.q.w, 4, d, bias);
        __builtin_memcpy(&w_sh[buf][r_ld][s_ld * 32 +  0], &w0, 16);
        __builtin_memcpy(&w_sh[buf][r_ld][s_ld * 32 + 16], &w1, 16);
    };
    auto comp = [&](int buf) __attribute__((always_inline)) {
        if (wm * 64 >= rows) return;
#pragma unroll
        for (int kh = 0; kh < 4; ++kh) {
            const int k_off = kh * 16 + lane_h * 8;
            i32x2 a_f[4], b_f[2];
#pragma unroll
            for (int mi = 0; mi < 4; ++mi) a_f[mi] = load_i8x8(&x_sh[buf][wm * 64 + mi * 16 + lane_i][k_off]);
#pragma unroll
            for (int ni = 0; ni < 2; ++ni) b_f[ni] = load_i8x8(&w_sh[buf][wn * 32 + ni * 16 + lane_i][k_off]);
#pragma unroll
            for (int mi = 0; mi < 4; ++mi)
#pragma unroll
                for (int ni = 0; ni < 2; ++ni)
                    acc[mi][ni] = wmma_fp8(a_f[mi], b_f[ni], acc[mi][ni]);
        }
    };

    XL xl; WL wl;
    load_g(0, xl, wl);
    store_s(0, xl, wl);
    __syncthreads();
    for (int ib = 0; ib < n_blk; ib += 4) {
        {
            XL nxl; WL nwl;
            if (ib + 2 < n_blk) load_g(ib + 2, nxl, nwl);
            comp(0);
            if (ib + 2 < n_blk) {
                store_s(1, nxl, nwl);
                __syncthreads();
            }
        }
        if (ib + 2 < n_blk) {
            XL nxl; WL nwl;
            if (ib + 4 < n_blk) load_g(ib + 4, nxl, nwl);
            comp(1);
            if (ib + 4 < n_blk) {
                store_s(0, nxl, nwl);
                __syncthreads();
            }
        }
    }
    if (wm * 64 >= rows) return;
    const float inv_w = 1.0f / w_ps;
#pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
        if (wm * 64 + mi * 16 >= rows) break;
        const int mb = wm * 64 + mi * 16 + lane_h * 8;
        float rsc[8];
#pragma unroll
        for (int l = 0; l < 8; ++l) {
            const int r = mb + l;
            if (r < rows) {
                const int s = s_slot[r];
                const float xs = X_CONTIG ? X_sc[r0 + r] : X_sc[s / x_div];
                rsc[l] = xs * inv_w * (row_scale ? row_scale[s] : 1.0f);
            } else {
                rsc[l] = 0.0f;
            }
        }
#pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            const int col = n0 + wn * 32 + ni * 16 + lane_i;
            if (col >= N) continue;
#pragma unroll
            for (int l = 0; l < 8; ++l) {
                const int r = mb + l;
                if (r < rows) Y_f16[(size_t)(r0 + r) * N + col] = (_Float16)(acc[mi][ni][l] * rsc[l]);
            }
        }
    }
}

__global__ __launch_bounds__(256) void k_moe_geglu_fp8(
    const _Float16* __restrict__ H_f16, const int* __restrict__ perm, const int* __restrict__ n_tiles,
    const int* __restrict__ ids, const int* __restrict__ table, uint8_t* __restrict__ act_fp8,
    float* __restrict__ act_sc, int EF, const std::uint64_t* __restrict__ where) {
    __shared__ float smem[8];
    const int pos = blockIdx.x;
    if (pos >= n_tiles[1]) return;
    const int slot = perm[pos];
    const int e = ids[slot];
    if (where ? !where[e] : table[e] < 0) return;

    const int tid = threadIdx.x;
    const _Float16* h = H_f16 + (size_t)pos * 2 * EF;
    uint8_t* yo = act_fp8 + (size_t)pos * EF;

    // EF = 704 (<= 2048): keep up to 2 float4 values per thread in registers for single-pass quantization.
    float4 o[2] = {};
    float amax = 0.0f;
#pragma unroll
    for (int k = 0; k < 2; ++k) {
        const int i = (k * 256 + tid) * 4;
        if (i < EF) {
            _Float16 gh[4], uh[4];
            __builtin_memcpy(gh, h + i, 8);
            __builtin_memcpy(uh, h + EF + i, 8);
            o[k].x = gelu_tanh((float)gh[0]) * (float)uh[0];
            o[k].y = gelu_tanh((float)gh[1]) * (float)uh[1];
            o[k].z = gelu_tanh((float)gh[2]) * (float)uh[2];
            o[k].w = gelu_tanh((float)gh[3]) * (float)uh[3];
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(o[k].x), fabsf(o[k].y)), fmaxf(fabsf(o[k].z), fabsf(o[k].w))));
        }
    }
    const float sc = fmaxf(block_max256(amax, smem) * (1.0f / 240.0f), 1e-12f);
    const float isc = 1.0f / sc;
    if (tid == 0) act_sc[pos] = sc;
#pragma unroll
    for (int k = 0; k < 2; ++k) {
        const int i = (k * 256 + tid) * 4;
        if (i < EF) {
            uint32_t u = 0;
            u = cvt_pk_fp8<false>(o[k].x * isc, o[k].y * isc, u);
            u = cvt_pk_fp8<true>(o[k].z * isc, o[k].w * isc, u);
            *(uint32_t*)(yo + i) = u;
        }
    }
}

__global__ __launch_bounds__(256) void k_moe_geglu(const float* __restrict__ H, const int* __restrict__ ids,
                                                   const int* __restrict__ table, block_q8_1* __restrict__ act, int EF,
                                                   const std::uint64_t* __restrict__ where) {
    const int slot = blockIdx.y, b = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    const int nb = EF / 32;
    if (b >= nb || (where ? !where[ids[slot]] : table[ids[slot]] < 0)) return;
    const float* h = H + (size_t)slot * 2 * EF;
    const int i = b * 32 + lane;
    store_q8_1(gelu_tanh(h[i]) * h[EF + i], act[(size_t)slot * nb + b]);
}

// Copies the experts of a list that the batch uses, 32 KiB a workgroup.
constexpr int kFetchBytes = 32768;
__global__ __launch_bounds__(256) void k_fetch(const ExpertFetch* __restrict__ list, const int* __restrict__ counts, int bytes) {
    const ExpertFetch f = list[blockIdx.y];
    if (!counts[f.expert]) return;
    const std::size_t from = std::size_t(blockIdx.x) * kFetchBytes;
    const int n = int(min(std::size_t(kFetchBytes), bytes - from) / 16);
    const auto* source = reinterpret_cast<const uint4*>(f.from + from);
    auto* to = reinterpret_cast<uint4*>(f.to + from);
    for (int i = threadIdx.x; i < n; i += 256) to[i] = source[i];
}

// ---------------------------------------------------------------------------------------------------------------
template <int NPT>
__global__ __launch_bounds__(256) void k_combine(float* __restrict__ x, const float* __restrict__ mlp,
                                                 const float* __restrict__ moe_rows, int rows_per_token,
                                                 const int* __restrict__ ids, const int* __restrict__ table,
                                                 const float* __restrict__ extra, const float* __restrict__ post1,
                                                 const float* __restrict__ post2, const float* __restrict__ post,
                                                 const float* __restrict__ out_scale, const float* __restrict__ next_w,
                                                 block_q8_1* __restrict__ q8_out, float* __restrict__ f32_out, int E,
                                                 float eps) {
    __shared__ float red[2][8];
    __shared__ bool hot[8];
    const int m = blockIdx.x, t = threadIdx.x, wid = t >> 5;
    const size_t row = (size_t)m * E;
    if (rows_per_token > 1) {
        if (t < 8) hot[t] = t < rows_per_token && table[ids[m * rows_per_token + t]] >= 0;
        __syncthreads();
    }
    float a[NPT], b[NPT];
    float ss_a = 0.0f, ss_b = 0.0f;
#pragma unroll
    for (int j = 0; j < NPT; ++j) {
        const int i = j * 256 + t;
        a[j] = mlp[row + i];
        ss_a += a[j] * a[j];
        float v = 0.0f;
        if (rows_per_token == 1) {
            v = moe_rows[row + i];
        } else {
            for (int k = 0; k < rows_per_token; ++k)
                if (hot[k]) v += moe_rows[((size_t)m * rows_per_token + k) * E + i];
        }
        if (extra) v += extra[row + i];
        b[j] = v;
        ss_b += v * v;
    }
    // The two independent norms use the same reduction trees and share a CTA barrier.
    const int lane = t & 31;
    ss_a = warp_sum(ss_a);
    ss_b = warp_sum(ss_b);
    if (lane == 0) {
        red[0][wid] = ss_a;
        red[1][wid] = ss_b;
    }
    __syncthreads();
    const float inv_a = rsqrtf(warp_sum(lane < 8 ? red[0][lane] : 0.0f) / (float)E + eps);
    const float inv_b = rsqrtf(warp_sum(lane < 8 ? red[1][lane] : 0.0f) / (float)E + eps);
    float ss_f = 0.0f;
#pragma unroll
    for (int j = 0; j < NPT; ++j) {
        const int i = j * 256 + t;
        a[j] = a[j] * inv_a * post1[i] + b[j] * inv_b * post2[i];
        ss_f += a[j] * a[j];
    }
    const float inv_f = rsqrtf(block_sum256(ss_f, red[0]) / (float)E + eps);
    const float sc = out_scale ? out_scale[0] : 1.0f;
    float ss_x = 0.0f;
#pragma unroll
    for (int j = 0; j < NPT; ++j) {
        const int i = j * 256 + t;
        const float v = (x[row + i] + a[j] * inv_f * post[i]) * sc;
        x[row + i] = v;
        a[j] = v;
        ss_x += v * v;
    }
    if (!next_w) return;
    const float inv_x = rsqrtf(block_sum256(ss_x, red[0]) / (float)E + eps);
    const int nb = E / 32;
#pragma unroll
    for (int j = 0; j < NPT; ++j) {
        const int i = j * 256 + t;
        const float y = a[j] * inv_x * next_w[i];
        if (f32_out) f32_out[row + i] = y;
        if (q8_out) store_q8_1(y, q8_out[(size_t)m * nb + j * 8 + wid]);
    }
}

template <int NPT>
__global__ __launch_bounds__(256) void k_combine_fp8(
    float* __restrict__ x, const float* __restrict__ mlp, const float* __restrict__ moe_rows,
    const _Float16* __restrict__ moe_f16, const int* __restrict__ inv_perm, int rows_per_token,
    const int* __restrict__ ids, const int* __restrict__ table, const float* __restrict__ extra,
    const float* __restrict__ post1, const float* __restrict__ post2, const float* __restrict__ post,
    const float* __restrict__ out_scale, const float* __restrict__ next_w, uint8_t* __restrict__ next_fp8,
    float* __restrict__ next_fp8_sc, block_q8_1* __restrict__ q8_out, float* __restrict__ f32_out, int E, float eps) {
    __shared__ float red[2][8];
    __shared__ int pos_k[8];
    const int m = blockIdx.x, t = threadIdx.x, wid = t >> 5;
    const size_t row = (size_t)m * E;
    if (t < 8) {
        const bool h = t < rows_per_token && (moe_f16 != nullptr || moe_rows != nullptr) &&
                       table[ids[m * rows_per_token + t]] >= 0;
        pos_k[t] = h ? (moe_f16 ? inv_perm[m * rows_per_token + t] : (m * rows_per_token + t)) : -1;
    }
    __syncthreads();
    float a[NPT], b[NPT];
    float ss_a = 0.0f, ss_b = 0.0f;
#pragma unroll
    for (int j = 0; j < NPT; ++j) {
        const int i = j * 256 + t;
        a[j] = mlp[row + i];
        ss_a += a[j] * a[j];
        float v = 0.0f;
        if (moe_f16) {
            for (int k = 0; k < rows_per_token; ++k) {
                const int pk = pos_k[k];
                if (pk >= 0) v += (float)moe_f16[(size_t)pk * E + i];
            }
        } else if (moe_rows) {
            for (int k = 0; k < rows_per_token; ++k) {
                const int pk = pos_k[k];
                if (pk >= 0) v += moe_rows[(size_t)pk * E + i];
            }
        }
        if (extra) v += extra[row + i];
        b[j] = v;
        ss_b += v * v;
    }
    const int lane = t & 31;
    ss_a = warp_sum(ss_a);
    ss_b = warp_sum(ss_b);
    if (lane == 0) {
        red[0][wid] = ss_a;
        red[1][wid] = ss_b;
    }
    __syncthreads();
    const float inv_a = rsqrtf(warp_sum(lane < 8 ? red[0][lane] : 0.0f) / (float)E + eps);
    const float inv_b = rsqrtf(warp_sum(lane < 8 ? red[1][lane] : 0.0f) / (float)E + eps);
    float ss_f = 0.0f;
#pragma unroll
    for (int j = 0; j < NPT; ++j) {
        const int i = j * 256 + t;
        a[j] = a[j] * inv_a * post1[i] + b[j] * inv_b * post2[i];
        ss_f += a[j] * a[j];
    }
    const float inv_f = rsqrtf(block_sum256(ss_f, red[0]) / (float)E + eps);
    const float sc = out_scale ? out_scale[0] : 1.0f;
    float ss_x = 0.0f;
#pragma unroll
    for (int j = 0; j < NPT; ++j) {
        const int i = j * 256 + t;
        const float v = (x[row + i] + a[j] * inv_f * post[i]) * sc;
        x[row + i] = v;
        a[j] = v;
        ss_x += v * v;
    }
    if (!next_w) return;
    const float inv_x = rsqrtf(block_sum256(ss_x, red[0]) / (float)E + eps);
    const int nb = E / 32;
    float yv[NPT];
    float amax = 0.0f;
#pragma unroll
    for (int j = 0; j < NPT; ++j) {
        const int i = j * 256 + t;
        yv[j] = a[j] * inv_x * next_w[i];
        if (f32_out) f32_out[row + i] = yv[j];
        if (q8_out) store_q8_1(yv[j], q8_out[(size_t)m * nb + j * 8 + wid]);
        if (next_fp8) amax = fmaxf(amax, fabsf(yv[j]));
    }
    if (next_fp8) {
        const float fsc = fmaxf(block_max256(amax, red[0]) * (1.0f / 240.0f), 1e-12f);
        const float isc = 1.0f / fsc;
        if (t == 0 && next_fp8_sc) next_fp8_sc[m] = fsc;
#pragma unroll
        for (int j = 0; j < NPT; ++j) next_fp8[row + j * 256 + t] = f32_to_fp8(yv[j] * isc);
    }
}

// GPU prescale calculators (240 / amax, clamped to [1e-3, 4096]) for FP8 prefill.
__global__ __launch_bounds__(256) void k_dense_prescale(g4::GGMLType type, const void* __restrict__ W,
                                                        float* __restrict__ out_ps, int rows, int cols) {
    __shared__ float smem[8];
    const int r = blockIdx.x, t = threadIdx.x;
    if (r >= rows) return;
    float amax = 0.0f;
    if (type == g4::GGMLType::Q4_0) {
        const int nb = cols >> 5;
        const auto* row = static_cast<const block_q4_0*>(W) + (size_t)r * nb;
        for (int ib = t; ib < nb; ib += 256) amax = fmaxf(amax, fabsf(g4::fp16_to_fp32(row[ib].d)) * 8.0f);
    } else if (type == g4::GGMLType::Q8_0) {
        const int nb = cols >> 5;
        const auto* row = static_cast<const block_q8_0*>(W) + (size_t)r * nb;
        for (int ib = t; ib < nb; ib += 256) amax = fmaxf(amax, fabsf(g4::fp16_to_fp32(row[ib].d)) * 127.0f);
    } else if (type == g4::GGMLType::Q4_K) {
        const int nsb = cols >> 8;
        const auto* row = static_cast<const g4::block_q4_K*>(W) + (size_t)r * nsb;
        for (int ib = t; ib < nsb; ib += 256) {
            const float dw = g4::fp16_to_fp32(row[ib].d), dm = g4::fp16_to_fp32(row[ib].dmin);
            for (int j = 0; j < 8; ++j) {
                uint8_t sc = 0, mm = 0;
                g4::get_scale_min_k4(j, row[ib].scales, sc, mm);
                const float lo = -dm * (float)mm;
                const float hi = dw * (float)sc * 15.0f + lo;
                amax = fmaxf(amax, fmaxf(fabsf(lo), fabsf(hi)));
            }
        }
    } else if (type == g4::GGMLType::Q6_K) {
        const int nsb = cols >> 8;
        const auto* row = static_cast<const g4::block_q6_K*>(W) + (size_t)r * nsb;
        for (int ib = t; ib < nsb; ib += 256) {
            const float d = fabsf(g4::fp16_to_fp32(row[ib].d));
            for (int s = 0; s < 16; ++s) amax = fmaxf(amax, d * fabsf((float)row[ib].scales[s]) * 32.0f);
        }
    }
    const float mx = block_max256(amax, smem);
    if (t == 0) out_ps[r] = (mx > 1e-12f) ? fminf(4096.0f, fmaxf(1e-3f, 240.0f / mx)) : 1.0f;
}

__global__ __launch_bounds__(256) void k_expert_prescale(const block_q4_0* __restrict__ W, const int* __restrict__ table,
                                                         float* __restrict__ out_ps, int n_expert, size_t n_blocks,
                                                         size_t slot_blocks) {
    __shared__ float smem[8];
    const int e = blockIdx.x, t = threadIdx.x;
    if (e >= n_expert) return;
    const int sl = table[e];
    if (sl < 0) {
        if (t == 0) out_ps[e] = 256.0f;
        return;
    }
    const block_q4_0* base = W + (size_t)sl * slot_blocks;
    float amax = 0.0f;
    for (size_t ib = t; ib < n_blocks; ib += 256) amax = fmaxf(amax, fabsf(g4::fp16_to_fp32(base[ib].d)) * 8.0f);
    const float mx = block_max256(amax, smem);
    if (t == 0) out_ps[e] = (mx > 1e-12f) ? fminf(4096.0f, fmaxf(1e-3f, 240.0f / mx)) : 256.0f;
}

// ---------------------------------------------------------------------------------------------------------------
// All of a layer behind the attention in one launch, when every expert is in VRAM. Its parts are short, so between separate
// launches the memory idles for as long as some of them take. Here a part reads its weights while the ones before still run.
// Workgroups wait for others in here. That cannot lock up: they start in the order of their numbers and wait for lower ones only.
struct MoeParts {
    unsigned read, prep, router, routed, ffn, experts, out, ends; // Finished workgroups, zero between launches.
    int slot[kMaxDecodeRoutes];
    DecodeGroups groups;
    const std::uint8_t *record[kMaxDecodeRoutes], *from[kMaxDecodeRoutes]; // With a cache. from: copy it to the record first.
    unsigned fetches; // The routes with a from, one bit each.
};
__device__ __forceinline__ void done(unsigned* parts) {
    __syncthreads();
    __threadfence();
    __syncthreads();
    if (!threadIdx.x) atomicAdd(parts, 1u);
}
__device__ __forceinline__ bool last(unsigned* parts, unsigned all, bool* shared) {
    __syncthreads();
    __threadfence();
    __syncthreads();
    if (!threadIdx.x) *shared = atomicInc(parts, all - 1) == all - 1;
    __syncthreads();
    if (!*shared) return false;
    __threadfence();
    return true;
}
__device__ __forceinline__ void wait_for(unsigned* parts, unsigned all) {
    if (!threadIdx.x)
        while (__hip_atomic_load(parts, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) < all) __builtin_amdgcn_s_sleep(1);
    __syncthreads();
    __threadfence();
}
// gelu(gate) * up, rounded as the dense kernels do it. Those are built with -ffast-math.
__device__ __forceinline__ float dense_geglu(float g, float u) {
#pragma clang fp reassociate(off) contract(off)
    const float x = g * 0.79788456080286535587989211986876f, product = g * 0.5f * u;
    return __builtin_fmaf(tanhf(__builtin_fmaf(g * g * 0.044715f, x, x)), product, product);
}
// The dense GEMV adds up in this order, the experts from the far lanes on.
__device__ __forceinline__ float dense_sum(float v) {
#pragma clang fp reassociate(off) contract(off)
#pragma unroll
    for (int o = 1; o < kWave; o <<= 1) v += __shfl_xor(v, o, kWave);
    return v;
}

using rdna4::runtime::fetch, rdna4::runtime::find_expert;
template <class Step> constexpr bool kCached = false;
template <> constexpr bool kCached<CachedMoeStep> = true;
// launch_moe_prep for one token. Reads all it needs at first, before the others keep the memory busy.
__device__ __forceinline__ void prep_step(const MoeStep& s, int m, float* red, unsigned* read, float eps) {
    constexpr int E = 2816, N = E / 256;
    const int t = threadIdx.x, wid = t >> 5, row = m * E;
    float p[N], x[N], w[4][N];
#pragma unroll
    for (int j = 0; j < N; ++j) {
        const int i = j * 256 + t;
        p[j] = s.proj[row + i], x[j] = s.x[row + i];
        w[0][j] = s.post_attn[i], w[1][j] = s.ffn_norm[i], w[2][j] = s.pre2[i], w[3][j] = s.router_scale[i];
    }
    done(read);
    float sum = 0;
#pragma unroll
    for (int j = 0; j < N; ++j) sum += p[j] * p[j];
    const float inv = rsqrtf(block_sum256(sum, red) / (float)E + eps);
    sum = 0;
#pragma unroll
    for (int j = 0; j < N; ++j) {
        x[j] = x[j] + p[j] * inv * w[0][j];
        s.x[row + j * 256 + t] = x[j];
        sum += x[j] * x[j];
    }
    const float inv2 = rsqrtf(block_sum256(sum, red) / (float)E + eps);
#pragma unroll
    for (int j = 0; j < N; ++j) {
        const float n = x[j] * inv2;
        s.rin[row + j * 256 + t] = n * w[3][j];
        store_q8_1(n * w[1][j], s.q8f[row / kQK + j * 8 + wid]);
        store_q8_1(n * w[2][j], s.q8p[row / kQK + j * 8 + wid]);
    }
}

// launch_combine for one token, once `outs` workgroups have written its inputs.
__device__ __forceinline__ void combine_step(const MoeStep& s, int m, int M, float (*red)[8], MoeParts* at, unsigned outs, float eps) {
    constexpr int E = 2816, N = E / 256;
    const int t = threadIdx.x, wid = t >> 5, lane = t & 31, row = m * E;
    float x[N], w[4][N];
    wait_for(&at->prep, M); // It writes x.
#pragma unroll
    for (int j = 0; j < N; ++j) {
        const int i = j * 256 + t;
        x[j] = s.x[row + i], w[0][j] = s.post1[i], w[1][j] = s.post2[i], w[2][j] = s.post[i], w[3][j] = s.next[i];
    }
    const float scale = s.out_scale ? s.out_scale[0] : 1.0f;
    wait_for(&at->out, outs);
    if (!t && atomicInc(&at->ends, M - 1) == M - 1u) // Nobody waits any more.
        at->read = at->prep = at->routed = at->ffn = at->experts = at->out = 0;
    float a[N], b[N], sum = 0, sum_b = 0;
#pragma unroll
    for (int j = 0; j < N; ++j) a[j] = s.mlp[row + j * 256 + t], b[j] = s.moe[row + j * 256 + t];
#pragma unroll
    for (int j = 0; j < N; ++j) sum += a[j] * a[j], sum_b += b[j] * b[j];
    sum = warp_sum(sum), sum_b = warp_sum(sum_b);
    if (!lane) red[0][wid] = sum, red[1][wid] = sum_b;
    __syncthreads();
    const float inv_a = rsqrtf(warp_sum(lane < 8 ? red[0][lane] : 0.0f) / (float)E + eps);
    const float inv_b = rsqrtf(warp_sum(lane < 8 ? red[1][lane] : 0.0f) / (float)E + eps);
    sum = 0;
#pragma unroll
    for (int j = 0; j < N; ++j) {
        a[j] = a[j] * inv_a * w[0][j] + b[j] * inv_b * w[1][j];
        sum += a[j] * a[j];
    }
    const float inv = rsqrtf(block_sum256(sum, red[0]) / (float)E + eps);
    sum = 0;
#pragma unroll
    for (int j = 0; j < N; ++j) {
        x[j] = (x[j] + a[j] * inv * w[2][j]) * scale;
        s.x[row + j * 256 + t] = x[j];
        sum += x[j] * x[j];
    }
    const float inv_x = rsqrtf(block_sum256(sum, red[0]) / (float)E + eps);
#pragma unroll
    for (int j = 0; j < N; ++j) {
        const float y = x[j] * inv_x * w[3][j];
        if (s.f32_out) s.f32_out[row + j * 256 + t] = y;
        if (s.q8_out) store_q8_1(y, s.q8_out[row / kQK + j * 8 + wid]);
    }
}

// warp_topk that leaves the k-th best with lane k: its share of the token and its number.
__device__ __forceinline__ float top_of_wave(const float* logits, const float* down_scale, int* id) {
    constexpr int Top = kDecodeTopK;
    const int lane = threadIdx.x & 31;
    float v[4], most = -INFINITY, sum = 0, mine = 0, all = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] = __builtin_nontemporal_load(logits + lane + 32 * j);
#pragma unroll
    for (int j = 0; j < 4; ++j) most = fmaxf(most, v[j]);
    most = warp_max(most);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        v[j] = expf(v[j] - most);
        sum += v[j] > 0.0f ? v[j] : 0.0f;
    }
    sum = warp_sum(sum);
#pragma clang loop unroll(disable)
    for (int k = 0; k < Top; ++k) {
        float best = v[0];
        int which = lane;
#pragma unroll
        for (int j = 1; j < 4; ++j)
            if (v[j] > best) best = v[j], which = lane + 32 * j;
        const float top = warp_max(best);
        int first = best == top ? which : 1 << 30; // Of equals the lowest number.
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) first = min(first, __shfl_xor(first, o, kWave));
#pragma unroll
        for (int j = 0; j < 4; ++j)
            if (lane + 32 * j == first) v[j] = -2.0f;
        const float share = top / sum;
        all += share;
        if (lane == k) mine = share, *id = first & 127; // Broken logits must not lead out of the tables.
    }
    return lane < Top ? mine / fmaxf(all, 6.103515625e-5f) * down_scale[*id] : 0.0f;
}

// Router logits of four experts a workgroup, two waves for each. The products of a wave are added up in the order of k_router_decode.
template <int M>
__device__ __forceinline__ void route_logits(const MoeStep& s, MoeParts* at, int group, float (*parts)[22][32]) {
#pragma clang fp contract(fast)
    constexpr int E = 2816, Half = E / 256;
    const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31, e = group * 4 + (wid >> 1), from = (wid & 1) * Half;
    wait_for(&at->read, M);
    float4 w[Half];
#pragma unroll
    for (int t = 0; t < Half; ++t) w[t] = reinterpret_cast<const float4*>(s.router + size_t(e) * E)[(from + t) * 32 + lane];
    wait_for(&at->prep, M);
#pragma clang loop unroll(disable)
    for (int m = 0; m < M; ++m) {
#pragma unroll
        for (int t = 0; t < Half; ++t) {
            const float4 v = reinterpret_cast<const float4*>(s.rin + m * E)[(from + t) * 32 + lane];
            parts[wid >> 1][from + t][lane] = w[t].x * v.x + w[t].y * v.y + w[t].z * v.z + w[t].w * v.w;
        }
        __syncthreads();
        if (!(wid & 1)) {
            float acc = 0;
#pragma unroll
            for (int t = 0; t < 2 * Half; ++t) acc += parts[wid >> 1][t][lane];
            acc = warp_sum(acc);
            if (!lane) s.logits[m * 128 + e] = acc;
        }
        __syncthreads();
    }
}

constexpr int kUpRow = 2816 / kQK * int(sizeof(block_q4_0)), kDownRow = kExpertFf / kQK * int(sizeof(block_q4_0)); // Bytes.
constexpr std::size_t kUpAt = std::size_t(kExpertFf) * kUpRow, kDownAt = 2 * kUpAt;                              // In a record.

// Register limits: more would let fewer workgroups run at a time, less would spill.
template <class Step, bool SharedQ8 = false>
__global__ __launch_bounds__(256) __attribute__((amdgpu_num_vgpr(120))) void k_moe_step(Step s, MoeParts* at, int F, float eps) {
#pragma clang fp reassociate(off) contract(off)
    constexpr bool Cached = kCached<Step>;
    constexpr int E = 2816, NB = E / kQK, EF = kExpertFf, NBE = EF / kQK, Top = kDecodeTopK, Turns = (NB + 31) / 32;
    constexpr int kRouters = 32, kGate = EF / 32, kPair = 2;
    __shared__ union {
        float red[2][8];
        float act[32];
        float parts[4][E / 128][32];
    } lds;
    __shared__ bool flag[8];
    const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31, nbf = F / kQK;
    int g = blockIdx.x;
    if (g == 0) {
        prep_step(s, 0, lds.red[0], &at->read, eps);
        if constexpr (Cached) if (!s.layer && !threadIdx.x) *s.cache.taken = 0;
        return done(&at->prep);
    }
    g -= 1;
    if (g < kRouters) {
        route_logits<1>(s, at, g, lds.parts);
        if (!last(&at->router, kRouters, flag)) return;
        if (!wid) {
            int id;
            const float share = top_of_wave(s.logits, s.down_scale, &id);
            if (lane < Top) {
                s.ids[lane] = id, s.wts[lane] = share;
                if constexpr (!Cached) at->slot[lane] = s.table[id];
            }
            if constexpr (Cached) {
                const std::uint8_t *record = nullptr, *from = nullptr;
                if (lane < Top) {
                    find_expert(s.cache, s.layer, id, record, from);
                    at->record[lane] = record, at->from[lane] = from;
                    s.log[s.layer * kMaxDecodeRoutes + lane] = id;
                }
                const auto fetches = unsigned(__ballot(from != nullptr));
                if (!lane) at->fetches = fetches;
            }
        }
        return done(&at->routed);
    }
    g -= kRouters;
    constexpr int kOut = E / 8;
    const int ffns = F / 32;
    if (g < ffns + Top * kGate) { // Gate and up of the shared FFN, then of the experts.
        const bool shared = g < ffns;
        if constexpr (SharedQ8) {
            if (shared && (s.gate_q8 || s.up_q8)) {
                const int row = g * 32 + wid * 4;
                wait_for(&at->prep, 1);
                const auto* gate4 = static_cast<const block_q4_0*>(s.gate) + size_t(row) * NB;
                const auto* up4 = static_cast<const block_q4_0*>(s.up) + size_t(row) * NB;
                const auto* gate8 = static_cast<const block_q8_0*>(s.gate) + size_t(row) * NB;
                const auto* up8 = static_cast<const block_q8_0*>(s.up) + size_t(row) * NB;
                float ag[4] = {}, au[4] = {};
#pragma unroll
                for (int t = 0; t < Turns; ++t) {
                    const int i = t * kWave + lane;
                    if (i >= NB) break;
                    const XBlock x = load_x(s.q8f[i]);
#pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        if (s.gate_q8) ag[r] = q8_0_fma(load_w8(gate8[r * NB + i]), x, ag[r]);
                        else {
                            const Q4Block wb = load_w(gate4[r * NB + i]);
                            ag[r] = __builtin_fmaf(wb.d, q4_0_scaled_dot(wb, x), ag[r]);
                        }
                        if (s.up_q8) au[r] = q8_0_fma(load_w8(up8[r * NB + i]), x, au[r]);
                        else {
                            const Q4Block wb = load_w(up4[r * NB + i]);
                            au[r] = __builtin_fmaf(wb.d, q4_0_scaled_dot(wb, x), au[r]);
                        }
                    }
                }
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const float a = dense_sum(ag[r]), b = dense_sum(au[r]);
                    if (!lane) lds.act[wid * 4 + r] = dense_geglu(a, b);
                }
                __syncthreads();
                if (!wid) store_q8_1<true>(lds.act[lane], s.q8m[g]);
                return done(&at->ffn);
            }
        }
        const block_q4_0 *gate, *up;
        int row = g * 32 + wid * 4;
        block_q8_1* to = s.q8m + g;
        if (shared) {
            gate = static_cast<const block_q4_0*>(s.gate) + size_t(row) * NB;
            up = static_cast<const block_q4_0*>(s.up) + size_t(row) * NB;
            wait_for(&at->read, 1);
        } else {
            wait_for(&at->routed, 1);
            g -= ffns;
            row = g % kGate * 32 + wid * 4;
            to = s.act + g;
            if constexpr (Cached) {
                const auto *record = at->record[g / kGate], *source = at->from[g / kGate];
                fetch(record, source, size_t(g % kGate) * 32 * kUpRow, 32 * kUpRow);
                fetch(record, source, size_t(g % kGate) * 32 * kUpRow + kUpAt, 32 * kUpRow);
                if (source) __syncthreads();
                gate = reinterpret_cast<const block_q4_0*>(record) + size_t(row) * NB;
            } else {
                gate = static_cast<const block_q4_0*>(s.exp_gate_up) + size_t(at->slot[g / kGate]) * s.gate_up_blocks + size_t(row) * NB;
            }
            up = gate + size_t(EF) * NB;
        }
        Q4Block wg[4], wu[4];
        const auto read = [&](int i) {
#pragma unroll
            for (int r = 0; r < 4; ++r) wg[r] = load_w(gate[r * NB + i]), wu[r] = load_w(up[r * NB + i]);
        };
        read(lane);
        if (shared) wait_for(&at->prep, 1);
        const block_q8_1* from = shared ? s.q8f : s.q8p;
        float ag[4] = {}, au[4] = {};
#pragma unroll
        for (int t = 0; t < Turns; ++t) {
            const int i = t * kWave + lane;
            if (i >= NB) break;
            if (t) read(i);
            const XBlock x = load_x(from[i]);
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const float a = q4_0_scaled_dot(wg[r], x), b = q4_0_scaled_dot(wu[r], x);
                ag[r] = shared ? __builtin_fmaf(wg[r].d, a, ag[r]) : ag[r] + wg[r].d * a;
                au[r] = shared ? __builtin_fmaf(wu[r].d, b, au[r]) : au[r] + wu[r].d * b;
            }
        }
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const float a = shared ? dense_sum(ag[r]) : warp_sum(ag[r]), b = shared ? dense_sum(au[r]) : warp_sum(au[r]);
            if (!lane) lds.act[wid * 4 + r] = shared ? dense_geglu(a, b) : gelu_tanh(a) * b;
        }
        __syncthreads();
        if (!wid) {
            if (shared) store_q8_1<true>(lds.act[lane], *to);
            else store_q8_1(lds.act[lane], *to);
        }
        return done(shared ? &at->ffn : &at->experts);
    }
    g -= ffns + Top * kGate;
    if (g < kOut) { // The shared FFN again, while the last experts finish.
        const int row = g * 8 + wid;
        if constexpr (SharedQ8) {
            if (s.down_q8) {
                const auto* wrow = static_cast<const block_q8_0*>(s.down) + size_t(row) * nbf;
                const Q8Block w0 = load_w8(wrow[min(lane, nbf - 1)]);
                wait_for(&at->ffn, ffns);
                float acc = 0;
                if (lane < nbf) acc = q8_0_fma(w0, load_x(s.q8m[lane]), acc);
#pragma unroll
                for (int t = 1; t < 3; ++t) {
                    const int i = t * kWave + lane;
                    if (i < nbf) acc = q8_0_fma(load_w8(wrow[i]), load_x(s.q8m[i]), acc);
                }
                acc = dense_sum(acc);
                if (!lane) s.mlp[row] = acc;
                return done(&at->out);
            }
        }
        Q4Block w[3];
#pragma unroll
        for (int t = 0; t < 3; ++t) w[t] = load_w(static_cast<const block_q4_0*>(s.down)[size_t(row) * nbf + min(t * kWave + lane, nbf - 1)]);
        wait_for(&at->ffn, ffns);
        float acc = 0;
#pragma unroll
        for (int t = 0; t < 3; ++t) {
            const int i = t * kWave + lane;
            if (i < nbf) acc = __builtin_fmaf(w[t].d, q4_0_scaled_dot(w[t], load_x(s.q8m[i])), acc);
        }
        acc = dense_sum(acc);
        if (!lane) s.mlp[row] = acc;
        return done(&at->out);
    }
    g -= kOut;
    if (g < kOut / kPair) {
        const int row = (g * 8 + wid) * kPair;
        constexpr int kTurns = (Top * NBE + 31) / 32;
        wait_for(&at->routed, 1);
        if constexpr (Cached) {
            unsigned left = at->fetches;
            if (left) {
                for (; left; left &= left - 1) {
                    const int k = __ffs(left) - 1;
                    fetch(at->record[k], at->from[k], kDownAt + size_t(g) * 8 * kPair * kDownRow, 8 * kPair * kDownRow);
                }
                __syncthreads();
            }
        }
        Q4Block w[kTurns][kPair];
        float share[kTurns];
#pragma unroll
        for (int t = 0; t < kTurns; ++t) {
            const int j = min(t * kWave + lane, Top * NBE - 1), k = j / NBE;
            const auto* down = Cached ? reinterpret_cast<const block_q4_0*>(at->record[k] + kDownAt)
                                      : static_cast<const block_q4_0*>(s.exp_down) + size_t(at->slot[k]) * s.down_blocks;
            const auto* from = down + size_t(row) * NBE + j - k * NBE;
#pragma unroll
            for (int r = 0; r < kPair; ++r) w[t][r] = load_w(from[r * NBE]);
            share[t] = s.wts[k];
        }
        wait_for(&at->experts, Top * kGate);
        float acc[kPair] = {};
#pragma unroll
        for (int t = 0; t < kTurns; ++t) {
            const int j = t * kWave + lane;
            if (j >= Top * NBE) break;
            const XBlock x = load_x(s.act[j]);
#pragma unroll
            for (int r = 0; r < kPair; ++r) acc[r] = __builtin_fmaf(share[t], q4_0_dot(w[t][r], x), acc[r]);
        }
#pragma unroll
        for (int r = 0; r < kPair; ++r) {
            const float v = warp_sum(acc[r]);
            if (!lane) s.moe[row + r] = v;
        }
        return done(&at->out);
    }
    combine_step(s, 0, 1, lds.red, at, kOut + kOut / kPair, eps);
}

// The groups of launch_router_topk for M tokens, from their logits.
template <int M, class Step>
__device__ __forceinline__ void top_experts_rows(const Step& s, MoeParts* at) {
    constexpr bool Cached = kCached<Step>;
    constexpr int Top = kDecodeTopK, Routes = M * Top;
    __shared__ int slots[Routes];
    const int t = threadIdx.x, wid = t >> 5, lane = t & 31;
    if (wid < M) {
        int id;
        const float share = top_of_wave(s.logits + wid * 128, s.down_scale, &id);
        if (lane < Top) {
            s.ids[wid * Top + lane] = id;
            s.wts[wid * Top + lane] = share;
            if constexpr (Cached) slots[wid * Top + lane] = s.log[s.layer * kMaxDecodeRoutes + wid * Top + lane] = id;
            else at->slot[wid * Top + lane] = slots[wid * Top + lane] = s.table[id];
        }
    }
    __syncthreads();
    if (!wid) {
        const int mine = lane < Routes ? slots[lane] : -1;
        unsigned same = 0; // Routes with the same expert, one bit each.
#pragma unroll
        for (int r = 0; r < Routes; ++r) same |= unsigned(__shfl(mine, r, kWave) == mine) << r;
        const bool leads = mine >= 0 && !(same & ((1u << lane) - 1u));
        const unsigned leaders = static_cast<unsigned>(__ballot(leads));
        if constexpr (Cached) { // The group carries the number of its first route instead of a slot.
            const int first = mine >= 0 ? __ffs(same) - 1 : 0;
            const std::uint8_t *record = nullptr, *from = nullptr;
            if (leads) find_expert(s.cache, s.layer, mine, record, from);
            const auto address = reinterpret_cast<std::uint64_t>(record);
            const std::uint64_t low = unsigned(__shfl(int(unsigned(address)), first, kWave)), high = unsigned(__shfl(int(unsigned(address >> 32)), first, kWave));
            if (lane < Routes) at->record[lane] = reinterpret_cast<const std::uint8_t*>(high << 32 | low), at->from[lane] = from;
            const auto fetches = unsigned(__ballot(from != nullptr));
            if (!lane) at->fetches = fetches;
        }
        if (leads) {
            ExpertGroup group{Cached ? lane : mine, int(__popc(same)), {}};
#pragma unroll
            for (int i = 0; i < M; ++i, same &= same - 1) group.routes[i] = same ? __ffs(same) - 1 : 0;
            at->groups.experts[__popc(leaders & ((1u << lane) - 1u))] = group;
        }
        if (!lane) at->groups.count = __popc(leaders);
    }
}

// Gate and up of one matrix pair for R of the tokens: 4 rows of each a wave, two passes when the registers would not do.
template <int R, bool Dense>
__device__ __forceinline__ void gate_up_rows(const block_q4_0* gate, const block_q4_0* up, const block_q8_1* const (&from)[R],
                                             float (*act)[32]) {
#pragma clang fp reassociate(off) contract(off)
    constexpr int NB = 2816 / kQK, Rows = R <= 2 ? 4 : 2;
    const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
#pragma clang loop unroll(disable)
    for (int first = 0; first < 4; first += Rows) {
        float ag[Rows][R] = {}, au[Rows][R] = {};
#pragma clang loop unroll(disable)
        for (int i = lane; i < NB; i += kWave) {
            Q4Block wg[Rows], wu[Rows];
            XBlock x[R];
#pragma unroll
            for (int r = 0; r < Rows; ++r) wg[r] = load_w(gate[(first + r) * NB + i]), wu[r] = load_w(up[(first + r) * NB + i]);
#pragma unroll
            for (int m = 0; m < R; ++m) x[m] = load_x(from[m][i]);
#pragma unroll
            for (int r = 0; r < Rows; ++r)
#pragma unroll
                for (int m = 0; m < R; ++m) {
                    const float a = q4_0_scaled_dot(wg[r], x[m]), b = q4_0_scaled_dot(wu[r], x[m]);
                    ag[r][m] = Dense ? __builtin_fmaf(wg[r].d, a, ag[r][m]) : ag[r][m] + wg[r].d * a;
                    au[r][m] = Dense ? __builtin_fmaf(wu[r].d, b, au[r][m]) : au[r][m] + wu[r].d * b;
                }
        }
#pragma unroll
        for (int r = 0; r < Rows; ++r)
#pragma unroll
            for (int m = 0; m < R; ++m) {
                const float a = Dense ? dense_sum(ag[r][m]) : warp_sum(ag[r][m]), b = Dense ? dense_sum(au[r][m]) : warp_sum(au[r][m]);
                if (!lane) act[m][wid * 4 + first + r] = Dense ? dense_geglu(a, b) : gelu_tanh(a) * b;
            }
    }
    __syncthreads();
}
template <int R, class Step>
__device__ __forceinline__ void expert_rows(const Step& s, const MoeParts* at, const ExpertGroup& group, int part, float (*act)[32]) {
    constexpr int NB = 2816 / kQK;
    const block_q8_1* from[R];
#pragma unroll
    for (int m = 0; m < R; ++m) from[m] = s.q8p + group.routes[m] / kDecodeTopK * NB;
    const block_q4_0* gate;
    if constexpr (kCached<Step>) {
        const auto *record = at->record[group.slot], *source = at->from[group.slot];
        fetch(record, source, size_t(part) * 32 * kUpRow, 32 * kUpRow);
        fetch(record, source, size_t(part) * 32 * kUpRow + kUpAt, 32 * kUpRow);
        if (source) __syncthreads();
        gate = reinterpret_cast<const block_q4_0*>(record);
    } else {
        gate = static_cast<const block_q4_0*>(s.exp_gate_up) + size_t(group.slot) * s.gate_up_blocks;
    }
    gate += size_t(part * 32 + (threadIdx.x >> 5) * 4) * NB;
    gate_up_rows<R, false>(gate, gate + size_t(kExpertFf) * NB, from, act);
    const int wid = threadIdx.x >> 5;
    if (wid < R) store_q8_1(act[wid][threadIdx.x & 31], s.act[group.routes[wid] * (kExpertFf / kQK) + part]);
}

template <int R>
__device__ __forceinline__ void gate_up_rows_mixed(const void* gate, bool gate_q8, const void* up, bool up_q8,
                                                   size_t row0, const block_q8_1* const (&from)[R], float (*act)[32]) {
#pragma clang fp reassociate(off) contract(off)
    constexpr int NB = 2816 / kQK, Rows = R <= 2 ? 4 : 2;
    const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const auto* gate4 = static_cast<const block_q4_0*>(gate) + row0 * NB;
    const auto* up4 = static_cast<const block_q4_0*>(up) + row0 * NB;
    const auto* gate8 = static_cast<const block_q8_0*>(gate) + row0 * NB;
    const auto* up8 = static_cast<const block_q8_0*>(up) + row0 * NB;
#pragma clang loop unroll(disable)
    for (int first = 0; first < 4; first += Rows) {
        float ag[Rows][R] = {}, au[Rows][R] = {};
#pragma clang loop unroll(disable)
        for (int i = lane; i < NB; i += kWave) {
            XBlock x[R];
#pragma unroll
            for (int m = 0; m < R; ++m) x[m] = load_x(from[m][i]);
#pragma unroll
            for (int r = 0; r < Rows; ++r) {
                if (gate_q8) {
                    const Q8Block wb = load_w8(gate8[(first + r) * NB + i]);
#pragma unroll
                    for (int m = 0; m < R; ++m) ag[r][m] = q8_0_fma(wb, x[m], ag[r][m]);
                } else {
                    const Q4Block wb = load_w(gate4[(first + r) * NB + i]);
#pragma unroll
                    for (int m = 0; m < R; ++m) ag[r][m] = __builtin_fmaf(wb.d, q4_0_scaled_dot(wb, x[m]), ag[r][m]);
                }
                if (up_q8) {
                    const Q8Block wb = load_w8(up8[(first + r) * NB + i]);
#pragma unroll
                    for (int m = 0; m < R; ++m) au[r][m] = q8_0_fma(wb, x[m], au[r][m]);
                } else {
                    const Q4Block wb = load_w(up4[(first + r) * NB + i]);
#pragma unroll
                    for (int m = 0; m < R; ++m) au[r][m] = __builtin_fmaf(wb.d, q4_0_scaled_dot(wb, x[m]), au[r][m]);
                }
            }
        }
#pragma unroll
        for (int r = 0; r < Rows; ++r)
#pragma unroll
            for (int m = 0; m < R; ++m) {
                const float a = dense_sum(ag[r][m]), b = dense_sum(au[r][m]);
                if (!lane) act[m][wid * 4 + first + r] = dense_geglu(a, b);
            }
    }
    __syncthreads();
}

// k_moe_step for M tokens. An expert that several of them use is read once.
template <int M, class Step, bool SharedQ8 = false>
__global__ __launch_bounds__(256) __attribute__((amdgpu_num_vgpr(144))) void k_moe_rows(Step s, MoeParts* at, int F, float eps) {
#pragma clang fp reassociate(off) contract(off)
    constexpr bool Cached = kCached<Step>;
    constexpr int E = 2816, NB = E / kQK, NBE = kExpertFf / kQK, Top = kDecodeTopK, Routes = M * Top, kRouters = 32, kOut = E / 8;
    __shared__ union {
        float red[2][8];
        float act[M][32];
        float parts[4][E / 128][32];
    } lds;
    __shared__ bool flag[8];
    const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31, nbf = F / kQK, ffns = F / 32;
    int g = blockIdx.x;
    if (g < M) {
        prep_step(s, g, lds.red[0], &at->read, eps);
        if constexpr (Cached) if (!s.layer && !g && !threadIdx.x) *s.cache.taken = 0;
        return done(&at->prep);
    }
    g -= M;
    if (g < kRouters) {
        route_logits<M>(s, at, g, lds.parts);
        if (!last(&at->router, kRouters, flag)) return;
        top_experts_rows<M>(s, at);
        return done(&at->routed);
    }
    g -= kRouters;
    if (g < ffns) {
        const size_t row0 = size_t(g * 32 + wid * 4);
        const size_t row = row0 * NB;
        wait_for(&at->prep, M);
        const block_q8_1* from[M];
#pragma unroll
        for (int m = 0; m < M; ++m) from[m] = s.q8f + m * NB;
        if constexpr (SharedQ8) {
            if (s.gate_q8 || s.up_q8) gate_up_rows_mixed<M>(s.gate, s.gate_q8, s.up, s.up_q8, row0, from, lds.act);
            else gate_up_rows<M, true>(static_cast<const block_q4_0*>(s.gate) + row, static_cast<const block_q4_0*>(s.up) + row, from, lds.act);
        } else {
            gate_up_rows<M, true>(static_cast<const block_q4_0*>(s.gate) + row, static_cast<const block_q4_0*>(s.up) + row, from, lds.act);
        }
        if (wid < M) store_q8_1<true>(lds.act[wid][lane], s.q8m[wid * nbf + g]);
        return done(&at->ffn);
    }
    g -= ffns;
    if (g < Routes * NBE) {
        wait_for(&at->routed, 1);
        const int which = g / NBE, part = g % NBE;
        if (which < at->groups.count) {
            const ExpertGroup& group = at->groups.experts[which];
            switch (group.count) {
                case 1: expert_rows<1>(s, at, group, part, lds.act); break;
                case 2: expert_rows<2>(s, at, group, part, lds.act); break;
                case 3: if constexpr (M > 2) expert_rows<3>(s, at, group, part, lds.act); break;
                case 4: if constexpr (M > 3) expert_rows<4>(s, at, group, part, lds.act); break;
            }
        }
        return done(&at->experts);
    }
    g -= Routes * NBE;
    if (g < kOut) {
        const int row = g * 8 + wid;
        if constexpr (SharedQ8) {
            if (s.down_q8) {
                const auto* wrow = static_cast<const block_q8_0*>(s.down) + size_t(row) * nbf;
                const Q8Block w0 = load_w8(wrow[min(lane, nbf - 1)]);
                wait_for(&at->ffn, ffns);
                float acc[M] = {};
                if (lane < nbf) {
#pragma unroll
                    for (int m = 0; m < M; ++m) acc[m] = q8_0_fma(w0, load_x(s.q8m[m * nbf + lane]), acc[m]);
                }
#pragma unroll
                for (int t = 1; t < 3; ++t) {
                    const int i = t * kWave + lane;
                    if (i < nbf) {
                        const Q8Block wb = load_w8(wrow[i]);
#pragma unroll
                        for (int m = 0; m < M; ++m) acc[m] = q8_0_fma(wb, load_x(s.q8m[m * nbf + i]), acc[m]);
                    }
                }
#pragma unroll
                for (int m = 0; m < M; ++m) {
                    acc[m] = dense_sum(acc[m]);
                    if (!lane) s.mlp[m * E + row] = acc[m];
                }
                return done(&at->out);
            }
        }
        Q4Block w[3];
#pragma unroll
        for (int t = 0; t < 3; ++t) w[t] = load_w(static_cast<const block_q4_0*>(s.down)[size_t(row) * nbf + min(t * kWave + lane, nbf - 1)]);
        wait_for(&at->ffn, ffns);
#pragma unroll
        for (int m = 0; m < M; ++m) {
            float acc = 0;
#pragma unroll
            for (int t = 0; t < 3; ++t) {
                const int i = t * kWave + lane;
                if (i < nbf) acc = __builtin_fmaf(w[t].d, q4_0_scaled_dot(w[t], load_x(s.q8m[m * nbf + i])), acc);
            }
            acc = dense_sum(acc);
            if (!lane) s.mlp[m * E + row] = acc;
        }
        return done(&at->out);
    }
    g -= kOut;
    if (g < kOut) {
        const int row = g * 8 + wid;
        constexpr int kTurns = (Top * NBE + 31) / 32;
        wait_for(&at->routed, 1);
        if constexpr (Cached) {
            unsigned left = at->fetches;
            if (left) {
                for (; left; left &= left - 1) {
                    const int k = __ffs(left) - 1;
                    fetch(at->record[k], at->from[k], kDownAt + size_t(g) * 8 * kDownRow, 8 * kDownRow);
                }
                __syncthreads();
            }
        }
#pragma clang loop unroll(disable)
        for (int m = 0; m < M; ++m) { // What tokens share comes from the cache.
            Q4Block w[kTurns];
            float share[kTurns];
#pragma unroll
            for (int t = 0; t < kTurns; ++t) {
                const int j = min(t * kWave + lane, Top * NBE - 1), k = m * Top + j / NBE;
                const auto* down = Cached ? reinterpret_cast<const block_q4_0*>(at->record[k] + kDownAt)
                                          : static_cast<const block_q4_0*>(s.exp_down) + size_t(at->slot[k]) * s.down_blocks;
                w[t] = load_w(down[size_t(row) * NBE + j % NBE]);
                share[t] = s.wts[k];
            }
            if (!m) wait_for(&at->experts, Routes * NBE);
            float acc = 0;
#pragma unroll
            for (int t = 0; t < kTurns; ++t) {
                const int j = t * kWave + lane;
                if (j < Top * NBE) acc = __builtin_fmaf(share[t], q4_0_dot(w[t], load_x(s.act[m * Top * NBE + j])), acc);
            }
            acc = warp_sum(acc);
            if (!lane) s.moe[m * E + row] = acc;
        }
        return done(&at->out);
    }
    combine_step(s, g - kOut, M, lds.red, at, 2 * kOut, eps);
}


// ---------------------------------------------------------------------------------------------------------------
struct ArgmaxScratch {
    float v[256];
    int i[256];
    int bad[256];
    unsigned counter;
};

struct ArgmaxValue {
    float v;
    int i;
    int bad;
};
constexpr ArgmaxValue kEmptyArgmax{-INFINITY, 0x7FFFFFFF, 0};

__device__ __forceinline__ void merge_argmax(ArgmaxValue& a, ArgmaxValue b) {
    if (b.v > a.v || (b.v == a.v && b.i < a.i)) {
        a.v = b.v;
        a.i = b.i;
    }
    a.bad |= b.bad;
}

__device__ __forceinline__ ArgmaxValue warp_argmax(ArgmaxValue a) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1)
        merge_argmax(a, {__shfl_xor(a.v, o, kWave), __shfl_xor(a.i, o, kWave), __shfl_xor(a.bad, o, kWave)});
    return a;
}

// Only thread zero needs the result. One wave reduces the eight candidates from the CTA.
__device__ __forceinline__ ArgmaxValue block_argmax(ArgmaxValue a, ArgmaxValue* waves) {
    const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    a = warp_argmax(a);
    if (lane == 0) waves[wid] = a;
    __syncthreads();
    if (wid == 0) a = warp_argmax(lane < 8 ? waves[lane] : kEmptyArgmax);
    return a;
}

__global__ __launch_bounds__(256) void k_argmax(const float* __restrict__ x, int n, ArgmaxScratch* sc, int* out,
                                             CompactArgmax* compact) {
    __shared__ ArgmaxValue waves[8];
    __shared__ bool last;
    const int t = threadIdx.x;
    x += (size_t)blockIdx.y * n;
    sc += blockIdx.y;
    out += 2 * blockIdx.y;
    const int chunk = (n + gridDim.x - 1) / gridDim.x;
    const int lo = blockIdx.x * chunk, hi = min(n, lo + chunk);
    ArgmaxValue best = kEmptyArgmax;
    for (int k = lo + t; k < hi; k += 256) {
        const float v = x[k];
        merge_argmax(best, {v, k, !isfinite(v)});
    }
    best = block_argmax(best, waves);
    if (t == 0) {
        sc->v[blockIdx.x] = best.v;
        sc->i[blockIdx.x] = best.i;
        sc->bad[blockIdx.x] = best.bad;
        __threadfence();
        last = atomicAdd(&sc->counter, 1u) == gridDim.x - 1;
    }
    __syncthreads();
    if (!last) return;
    __threadfence();
    best = {__builtin_nontemporal_load(&sc->v[t]), __builtin_nontemporal_load(&sc->i[t]),
            __builtin_nontemporal_load(&sc->bad[t])}; // 256 blocks match the 256 threads.
    best = block_argmax(best, waves);
    if (t == 0) {
        out[0] = best.i;
        out[1] = best.bad;
        if (compact && blockIdx.y == 0) *compact = {best.v, 0, best.bad, 0, 0};
        sc->counter = 0u;
        __threadfence_system();
    }
}
} // namespace

// ---------------------------------------------------------------------------------------------------------------
void launch_qkv(hipStream_t s, Q4Projection q, Q4Projection k, Q4Projection v, const block_q8_1* x, int M, int E) {
    const dim3 grid((q.rows + k.rows + v.rows) / 8), block(256);
    switch (M) {
        case 1: k_qkv<1><<<grid, block, 0, s>>>(q, k, v, x, E); break;
        case 2: k_qkv<2><<<grid, block, 0, s>>>(q, k, v, x, E); break;
        case 3: k_qkv<3><<<grid, block, 0, s>>>(q, k, v, x, E); break;
        case 4: k_qkv<4><<<grid, block, 0, s>>>(q, k, v, x, E); break;
    }
}

void launch_moe_prep(hipStream_t s, float* x, const float* proj, const float* post_attn, const float* ffn_norm,
                     const float* pre2_w, const float* router_scale, block_q8_1* q8f, block_q8_1* q8p, float* rin,
                     float* pre2, int M, int E, float eps) {
    if (M <= 0) return;
    if (E != 11 * 256) return; // validated at load (hidden 2816)
    k_moe_prep<11><<<dim3(M), dim3(256), 0, s>>>(x, proj, post_attn, ffn_norm, pre2_w, router_scale, q8f, q8p, rin,
                                                 pre2, E, eps);
}

void launch_moe_prep_fp8(hipStream_t s, float* x, const float* proj, const float* post_attn, const float* ffn_norm,
                         const float* pre2_w, const float* router_scale, uint8_t* fp8f, float* fp8f_sc,
                         block_q8_1* q8f, uint8_t* fp8p, float* fp8p_sc, block_q8_1* q8p, float* rin, float* pre2,
                         int M, int E, float eps) {
    if (M <= 0 || E != 11 * 256) return;
    k_moe_prep_fp8<11><<<dim3(M), dim3(256), 0, s>>>(x, proj, post_attn, ffn_norm, pre2_w, router_scale, fp8f, fp8f_sc,
                                                     q8f, fp8p, fp8p_sc, q8p, rin, pre2, E, eps);
}

void launch_router_topk(hipStream_t s, const float* rin, const float* Wr, const float* down_scale, float* logits,
                        int* ids, float* wts, unsigned* counter, const int* table, DecodeGroups* groups,
                        int M, int E, int n_expert, int top_k) {
    if (M <= 0) return;
    // Four waves per CTA spread the small decode projection over twice as many CUs.
    const dim3 decode_grid((n_expert + 3) / 4), decode_block(128), block(256);
#define ROUTER_ROWS(rows) \
    k_router_decode<rows><<<decode_grid, decode_block, 0, s>>>(rin, Wr, down_scale, logits, ids, wts, counter, \
                                                             table, groups, E, n_expert, top_k)
    switch (M) {
        case 1: ROUTER_ROWS(1); return;
        case 2: ROUTER_ROWS(2); return;
        case 3: ROUTER_ROWS(3); return;
        case 4: ROUTER_ROWS(4); return;
        default: break;
    }
#undef ROUTER_ROWS
    k_router_tiled<<<dim3((M + 15) / 16), block, 0, s>>>(rin, Wr, logits, M, E, n_expert);
    k_topk<<<dim3((M + 7) / 8), block, 0, s>>>(logits, down_scale, ids, wts, M, n_expert, top_k);
}

void launch_expert_gate_up(hipStream_t s, const void* gate_up, const int* table, const int* ids,
                           const block_q8_1* x_q8, block_q8_1* act, int M, int E, int EF, int top_k,
                           std::size_t slot_blocks) {
    if (M <= 0) return;
    k_expert_gate_up<<<dim3(EF / 32, top_k, M), dim3(256), 0, s>>>((const block_q4_0*)gate_up, table, ids, x_q8, act,
                                                                    E, EF, top_k, slot_blocks);
}

void launch_expert_down_sum(hipStream_t s, const void* down, const int* table, const int* ids, const float* wts,
                            const block_q8_1* act, float* out, int M, int E, int EF, int top_k,
                            std::size_t slot_blocks) {
    if (M <= 0) return;
    k_expert_down_sum<<<dim3((E + 7) / 8, M), dim3(256), 0, s>>>((const block_q4_0*)down, table, ids, wts, act, out,
                                                                 E, EF, top_k, slot_blocks);
}

void launch_grouped_experts(hipStream_t s, const void* gate_up, const void* down, const int* table, const int* ids,
                            const float* wts, const DecodeGroups* groups, const block_q8_1* x_q8, block_q8_1* act,
                            float* out, int M, int E, std::size_t gate_up_slot_blocks, std::size_t down_slot_blocks) {
    k_grouped_gate_up<<<dim3(kExpertFf / kQK, M * kDecodeTopK), dim3(256), 0, s>>>(
        static_cast<const block_q4_0*>(gate_up), groups, x_q8, act, E, gate_up_slot_blocks);
    const dim3 grid(E / kDownWaves), block(kDownWaves * kWave);
    const auto* w = static_cast<const block_q4_0*>(down);
    switch (M) {
        case 2:
            k_grouped_down_sum<2><<<grid, block, 0, s>>>(w, table, ids, wts, groups, act, out, E, down_slot_blocks);
            break;
        case 3:
            k_grouped_down_sum<3><<<grid, block, 0, s>>>(w, table, ids, wts, groups, act, out, E, down_slot_blocks);
            break;
        case 4:
            k_grouped_down_sum<4><<<grid, block, 0, s>>>(w, table, ids, wts, groups, act, out, E, down_slot_blocks);
            break;
    }
}

void launch_route_build(hipStream_t s, const int* ids, const int* table, int M, int n_expert, int top_k,
                        int* perm, int* tiles, int* n_tiles, int max_tiles, unsigned* use, int* inv_perm,
                        int tile_rows) {
    if (tile_rows == 128)
        k_route_build<128><<<dim3(1), dim3(1024), 0, s>>>(ids, table, M, n_expert, top_k, perm, inv_perm, tiles, n_tiles,
                                                          max_tiles, use);
    else
        k_route_build<64><<<dim3(1), dim3(1024), 0, s>>>(ids, table, M, n_expert, top_k, perm, inv_perm, tiles, n_tiles,
                                                         max_tiles, use);
}

void launch_fetch(hipStream_t s, const ExpertFetch* list, int count, const int* n_tiles, std::size_t bytes) {
    if (count <= 0) return;
    k_fetch<<<dim3((bytes + kFetchBytes - 1) / kFetchBytes, count), dim3(256), 0, s>>>(list, n_tiles + kTileCounts, int(bytes));
}

void launch_moe_gemm(hipStream_t s, const void* W, const int* table, const int* tiles, const int* n_tiles,
                     int max_tiles, const int* perm, const block_q8_1* X, int x_div, float* Y,
                     const float* row_scale, int N, int K, std::size_t slot_blocks, const std::uint64_t* where, std::size_t part) {
    if (max_tiles <= 0) return;
    const dim3 grid((N + 63) / 64, max_tiles), block(128);
    const auto* w = static_cast<const block_q4_0*>(W);
    if (where) k_moe_gemm<true><<<grid, block, 0, s>>>(w, table, tiles, n_tiles, perm, X, x_div, Y, row_scale, N, K, slot_blocks, where, part);
    else k_moe_gemm<false><<<grid, block, 0, s>>>(w, table, tiles, n_tiles, perm, X, x_div, Y, row_scale, N, K, slot_blocks, where, part);
}

void launch_moe_geglu(hipStream_t s, const float* H, const int* ids, const int* table, block_q8_1* act,
                      int slots, int EF, const std::uint64_t* where) {
    if (slots <= 0) return;
    k_moe_geglu<<<dim3((EF / 32 + 7) / 8, slots), dim3(256), 0, s>>>(H, ids, table, act, EF, where);
}

void launch_moe_gemm_fp8(hipStream_t s, const void* W, const int* table, const int* tiles, const int* n_tiles,
                         int max_tiles, const int* perm, const uint8_t* X_fp8, const float* X_sc, int x_div,
                         bool x_contig, void* Y_f16, const float* row_scale, const float* expert_ps,
                         int N, int K, std::size_t slot_blocks, const std::uint64_t* where, std::size_t part) {
    if (max_tiles <= 0) return;
    const dim3 grid((N + 127) / 128, max_tiles), block(256);
    const auto* w = static_cast<const block_q4_0*>(W);
    auto* yf = static_cast<_Float16*>(Y_f16);
    if (where) {
        if (x_contig) k_moe_gemm_fp8<true,  true> <<<grid, block, 0, s>>>(w, table, tiles, n_tiles, perm, X_fp8, X_sc, x_div, yf, row_scale, expert_ps, N, K, slot_blocks, where, part);
        else          k_moe_gemm_fp8<true,  false><<<grid, block, 0, s>>>(w, table, tiles, n_tiles, perm, X_fp8, X_sc, x_div, yf, row_scale, expert_ps, N, K, slot_blocks, where, part);
    } else {
        if (x_contig) k_moe_gemm_fp8<false, true> <<<grid, block, 0, s>>>(w, table, tiles, n_tiles, perm, X_fp8, X_sc, x_div, yf, row_scale, expert_ps, N, K, slot_blocks, where, part);
        else          k_moe_gemm_fp8<false, false><<<grid, block, 0, s>>>(w, table, tiles, n_tiles, perm, X_fp8, X_sc, x_div, yf, row_scale, expert_ps, N, K, slot_blocks, where, part);
    }
}

void launch_moe_geglu_fp8(hipStream_t s, const void* H_f16, const int* perm, const int* n_tiles, const int* ids,
                          const int* table, uint8_t* act_fp8, float* act_sc, int max_slots, int EF,
                          const std::uint64_t* where) {
    if (max_slots <= 0) return;
    k_moe_geglu_fp8<<<dim3(max_slots), dim3(256), 0, s>>>(static_cast<const _Float16*>(H_f16), perm, n_tiles, ids, table,
                                                          act_fp8, act_sc, EF, where);
}

void launch_combine(hipStream_t s, float* x, const float* mlp, const float* moe_rows, int rows_per_token,
                    const int* ids, const int* table, const float* extra, const float* post1, const float* post2,
                    const float* post, const float* out_scale, const float* next_w, block_q8_1* q8_out,
                    float* f32_out, int M, int E, float eps) {
    if (M <= 0 || E != 11 * 256) return;
    k_combine<11><<<dim3(M), dim3(256), 0, s>>>(x, mlp, moe_rows, rows_per_token, ids, table, extra, post1, post2,
                                                post, out_scale, next_w, q8_out, f32_out, E, eps);
}

void launch_combine_fp8(hipStream_t s, float* x, const float* mlp, const float* moe_rows, const void* moe_f16,
                        const int* inv_perm, int rows_per_token, const int* ids, const int* table, const float* extra,
                        const float* post1, const float* post2, const float* post, const float* out_scale,
                        const float* next_w, uint8_t* next_fp8, float* next_fp8_sc, block_q8_1* q8_out, float* f32_out,
                        int M, int E, float eps) {
    if (M <= 0 || E != 11 * 256) return;
    k_combine_fp8<11><<<dim3(M), dim3(256), 0, s>>>(x, mlp, moe_rows, static_cast<const _Float16*>(moe_f16), inv_perm,
                                                    rows_per_token, ids, table, extra, post1, post2, post, out_scale,
                                                    next_w, next_fp8, next_fp8_sc, q8_out, f32_out, E, eps);
}

void launch_dense_prescale(hipStream_t s, g4::GGMLType type, const void* W, float* out_ps, int rows, int cols) {
    if (rows <= 0 || cols <= 0) return;
    k_dense_prescale<<<dim3(rows), dim3(256), 0, s>>>(type, W, out_ps, rows, cols);
}

void launch_expert_prescale(hipStream_t s, const void* W, const int* table, float* out_ps,
                            int n_expert, int rows, int cols, std::size_t slot_blocks) {
    if (n_expert <= 0 || rows <= 0 || cols <= 0) return;
    const size_t n_blocks = (size_t)rows * (size_t)(cols >> 5);
    k_expert_prescale<<<dim3(n_expert), dim3(256), 0, s>>>(static_cast<const block_q4_0*>(W), table, out_ps, n_expert,
                                                           n_blocks, slot_blocks);
}

std::size_t moe_step_bytes() { return sizeof(MoeParts); }
namespace {
template <class Step>
void launch_step(hipStream_t s, const Step& step, void* parts, int M, int F, float eps) {
    constexpr int kE = 2816, kGate = kExpertFf / kQK;
    auto* at = static_cast<MoeParts*>(parts);
    const dim3 block(256), rows(2 * M + 32 + F / 32 + kE / 8 + M * kDecodeTopK * kGate + kE / 8);
    const dim3 one(2 + 32 + F / 32 + kE / 8 + kDecodeTopK * kGate + kE / 16);
    const bool shared_q8 = step.gate_q8 || step.up_q8 || step.down_q8;
    if (shared_q8) {
        switch (M) {
            case 1: k_moe_step<Step, true><<<one, block, 0, s>>>(step, at, F, eps); break;
            case 2: k_moe_rows<2, Step, true><<<rows, block, 0, s>>>(step, at, F, eps); break;
            case 3: k_moe_rows<3, Step, true><<<rows, block, 0, s>>>(step, at, F, eps); break;
            case 4: k_moe_rows<4, Step, true><<<rows, block, 0, s>>>(step, at, F, eps); break;
        }
    } else {
        switch (M) {
            case 1: k_moe_step<Step, false><<<one, block, 0, s>>>(step, at, F, eps); break;
            case 2: k_moe_rows<2, Step, false><<<rows, block, 0, s>>>(step, at, F, eps); break;
            case 3: k_moe_rows<3, Step, false><<<rows, block, 0, s>>>(step, at, F, eps); break;
            case 4: k_moe_rows<4, Step, false><<<rows, block, 0, s>>>(step, at, F, eps); break;
        }
    }
}
} // namespace
void launch_moe_step(hipStream_t s, const MoeStep& step, void* parts, int M, int F, float eps) { launch_step(s, step, parts, M, F, eps); }
void launch_moe_step(hipStream_t s, const CachedMoeStep& step, void* parts, int M, int F, float eps) { launch_step(s, step, parts, M, F, eps); }

void launch_argmax(hipStream_t s, const float* x, int M, int n, void* scratch, int* out, CompactArgmax* compact) {
    k_argmax<<<dim3(256, M), dim3(256), 0, s>>>(x, n, static_cast<ArgmaxScratch*>(scratch), out, compact);
}

} // namespace g4moe::gpu
