// CUDA implementation of the sy_* device-resident forward API.
//
// The model's forward_sycl() pipeline (model.h) talks only to the portable
// sy_* functions declared in sycl_kernels.hpp — no SYCL types cross the
// boundary.  This file provides the same API on top of raw CUDA so the
// A100/CUDA builds get the device-resident pipeline (activations, KV cache
// and GDN states stay on the GPU; one H2D + one D2H + one sync per token)
// instead of the per-matmul host round-trip path.
//
// Compiled only with -DLLM_CUDA=ON (added to LLM_SOURCES in CMakeLists).

#ifdef LLM_USE_CUDA

#include "sycl_kernels.hpp"
#include "gguf.h"

// Q6_K blocks are 210 bytes on disk, which is not a multiple of 4, so a kernel
// reading them cannot use word loads. sy_weight_q6k_padded() re-pads each block to
// 216 bytes (8-aligned) at upload time. Defined here because both the repack and
// the kernel need it and the kernel appears first in this file.
#define SY_Q6K_SRC 210
#define SY_Q6K_PAD 216

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdio>
#include <cstring>
#include <unordered_map>
#include <vector>   // staging buffer for the Q6_K repack

#define CUDA_SY_CHECK(err) do { \
    cudaError_t err_ = (err); \
    if (err_ != cudaSuccess) { \
        fprintf(stderr, "CUDA(sy) error at %s:%d: %s\n", \
                __FILE__, __LINE__, cudaGetErrorString(err_)); \
    } \
} while(0)

namespace {

bool g_sy_inited = false;
std::unordered_map<const void*, void*> g_sy_weights;

inline float bf2f(uint16_t v) {
    uint32_t u = static_cast<uint32_t>(v) << 16;
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}
__device__ __forceinline__ float bf2f_d(unsigned short v) {
    unsigned int u = (unsigned int)v << 16;
    return __uint_as_float(u);
}
__device__ __forceinline__ float f16_d(unsigned short h) {
    return __half2float(__ushort_as_half(h));
}

// GEMV: one warp per output row, strided float reads, warp shuffle reduce.
template <int WT>  // 0=f32 1=f16 2=bf16
__global__ void gemv_kernel(float* __restrict__ out, const float* __restrict__ x,
                            const void* __restrict__ w, int N, int K) {
    const int row = blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= N) return;
    float acc = 0.0f;
    if (WT == 0) {
        const float* wr = static_cast<const float*>(w) + (size_t)row * K;
        for (int k = threadIdx.x; k < K; k += 32) acc += wr[k] * x[k];
    } else if (WT == 2) {
        const unsigned short* wr = static_cast<const unsigned short*>(w) + (size_t)row * K;
        for (int k = threadIdx.x; k < K; k += 32) acc += bf2f_d(wr[k]) * x[k];
    } else {
        const unsigned short* wr = static_cast<const unsigned short*>(w) + (size_t)row * K;
        for (int k = threadIdx.x; k < K; k += 32) acc += f16_d(wr[k]) * x[k];
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        acc += __shfl_down_sync(0xffffffffu, acc, off);
    if (threadIdx.x == 0) out[row] = acc;
}

__global__ void rmsnorm_kernel(float* __restrict__ out, const float* __restrict__ in,
                               const float* __restrict__ w, int n, float eps) {
    const int row = blockIdx.x;
    const float* rin = in + (size_t)row * n;
    float* rout = out + (size_t)row * n;
    __shared__ float sred[32];
    float ss = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) { float v = rin[i]; ss += v * v; }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        ss += __shfl_down_sync(0xffffffffu, ss, off);
    if ((threadIdx.x & 31) == 0) sred[threadIdx.x >> 5] = ss;
    __syncthreads();
    if (threadIdx.x < 32) {
        float v = (threadIdx.x < (blockDim.x >> 5)) ? sred[threadIdx.x] : 0.0f;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            v += __shfl_down_sync(0xffffffffu, v, off);
        if (threadIdx.x == 0) sred[0] = v;
    }
    __syncthreads();
    const float scale = rsqrtf(sred[0] / n + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) rout[i] = rin[i] * scale * w[i];
}

__global__ void l2norm_kernel(float* a, int n) {
    const int row = blockIdx.x;
    float* r = a + (size_t)row * n;
    __shared__ float sred[32];
    float ss = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) { float v = r[i]; ss += v * v; }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        ss += __shfl_down_sync(0xffffffffu, ss, off);
    if ((threadIdx.x & 31) == 0) sred[threadIdx.x >> 5] = ss;
    __syncthreads();
    if (threadIdx.x < 32) {
        float v = (threadIdx.x < (blockDim.x >> 5)) ? sred[threadIdx.x] : 0.0f;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            v += __shfl_down_sync(0xffffffffu, v, off);
        if (threadIdx.x == 0) sred[0] = v;
    }
    __syncthreads();
    const float scale = rsqrtf(sred[0] + 1e-6f);
    for (int i = threadIdx.x; i < n; i += blockDim.x) r[i] *= scale;
}

__global__ void ew_add(float* o, const float* a, const float* b, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < n) o[i] = a[i] + b[i];
}
__global__ void ew_bias_add(float* a, const float* bias, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < n) a[i] += bias[i];
}
__global__ void ew_mul_rows(float* a, const float* w, int cols, long n) {
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) a[i] *= w[i % cols];
}
__global__ void ew_gate_sig(float* y, const float* g, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] *= 1.0f / (1.0f + __expf(-g[i]));
}
__global__ void ew_gate_silu(float* y, const float* g, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) { float s = g[i]; y[i] *= s / (1.0f + __expf(-s)); }
}
__global__ void ew_silu_mul(float* a, const float* b, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) { float x = a[i]; a[i] = x / (1.0f + __expf(-x)) * b[i]; }
}
__global__ void ew_sigmoid(float* a, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) a[i] = 1.0f / (1.0f + __expf(-a[i]));
}
__global__ void ew_softplus(float* a, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) { float x = a[i]; a[i] = x > 20.0f ? x : log1pf(expf(x)); }
}
__global__ void ew_neg_exp_mul(float* g, const float* a_log, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) g[i] = -expf(a_log[i]) * g[i];
}

// neox partial rope over q rows then k rows (grid covers both)
__global__ void rope_kernel(float* q, float* k, int hq, int hk, int head_dim,
                            int half, const int* prm, const float* freqs) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int pos = prm[0];
    const int total = (hq + hk) * half;
    if (idx >= total) return;
    float* base; int head, i;
    if (idx < hq * half) { base = q; head = idx / half; i = idx % half; }
    else { base = k; int o = idx - hq * half; head = o / half; i = o % half; }
    float* r = base + (size_t)head * head_dim;
    float ang = (float)pos * freqs[i];
    float c, s; sincosf(ang, &s, &c);
    float x0 = r[i], x1 = r[i + half];
    r[i] = x0 * c - x1 * s;
    r[i + half] = x1 * c + x0 * s;
}

// Interleaved pairing: element i rotates with element i+1 and both read freqs[i/2].
// This is cpu_rope_apply's convention; rope_kernel above is cpu_rope_neox_apply's
// (element i with i+rot/2, freqs[i]). Getting the two mixed up yields plausible
// text that is subtly wrong, so the choice is made once per model, not per call.
__global__ void rope_kernel_ilv(float* q, float* k, int hq, int hk, int head_dim,
                                int half, const int* prm, const float* freqs) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = (hq + hk) * half;
    if (idx >= total) return;
    const int pos = prm[0];
    float* base; int head, i;
    if (idx < hq * half) { base = q; head = idx / half; i = idx % half; }
    else { base = k; int o = idx - hq * half; head = o / half; i = o % half; }
    float* r = base + (size_t)head * head_dim;
    float ang = (float)pos * freqs[i];
    float c, s; sincosf(ang, &s, &c);
    float x0 = r[2 * i], x1 = r[2 * i + 1];
    r[2 * i]     = x0 * c - x1 * s;
    r[2 * i + 1] = x0 * s + x1 * c;
}

__global__ void attn_scores_kernel(float* scores, const float* q, const float* kv_k,
                                   int nheads, int kv_mul, int head_dim, int kv_dim,
                                   const int* prm, float scale) {
    const int T = prm[1];
    int g = blockIdx.x * blockDim.y + threadIdx.y;   // g = h*T + t
    if (g >= nheads * T) return;
    const int t = g % T, h = g / T;
    const float* qh = q + (size_t)h * head_dim;
    const float* kt = kv_k + (size_t)t * kv_dim + (h / kv_mul) * head_dim;
    float acc = 0.0f;
    for (int d = threadIdx.x; d < head_dim; d += 32) acc += qh[d] * kt[d];
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        acc += __shfl_down_sync(0xffffffffu, acc, off);
    if (threadIdx.x == 0) scores[g] = acc * scale;
}

__global__ void attn_softmax_kernel(float* scores, const int* prm) {
    const int T = prm[1];
    const int h = blockIdx.x;
    float* row = scores + (size_t)h * T;
    __shared__ float sred[32];
    // block-reduce max
    float m = -1e30f;
    for (int t = threadIdx.x; t < T; t += blockDim.x) m = fmaxf(m, row[t]);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        m = fmaxf(m, __shfl_down_sync(0xffffffffu, m, off));
    if ((threadIdx.x & 31) == 0) sred[threadIdx.x >> 5] = m;
    __syncthreads();
    if (threadIdx.x < 32) {
        float v = (threadIdx.x < (blockDim.x >> 5)) ? sred[threadIdx.x] : -1e30f;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, off));
        if (threadIdx.x == 0) sred[0] = v;
    }
    __syncthreads();
    const float mx = sred[0];
    float ssum = 0.0f;
            // expf, not __expf: the fast intrinsic is accurate to only a few
            // ULP, and softmax feeds every attention layer. Over 16 of them
            // (Llama-3.2) the hidden state drifts ~2% from the CPU forward and
            // can flip a greedy argmax; Qwen3.5 has only 6 attention layers
            // (the other 18 are GatedDeltaNet, no softmax) and stays under it.
    for (int t = threadIdx.x; t < T; t += blockDim.x) { row[t] = expf(row[t] - mx); ssum += row[t]; }
    sred[0] = 0.0f;
    __syncthreads();
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        ssum += __shfl_down_sync(0xffffffffu, ssum, off);
    if ((threadIdx.x & 31) == 0) sred[threadIdx.x >> 5] = ssum;
    __syncthreads();
    if (threadIdx.x < 32) {
        float v = (threadIdx.x < (blockDim.x >> 5)) ? sred[threadIdx.x] : 0.0f;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            v += __shfl_down_sync(0xffffffffu, v, off);
        if (threadIdx.x == 0) sred[0] = v;
    }
    __syncthreads();
    const float inv = 1.0f / sred[0];
    for (int t = threadIdx.x; t < T; t += blockDim.x) row[t] *= inv;
}

__global__ void attn_av_kernel(float* out, const float* scores, const float* kv_v,
                               int nheads, int kv_mul, int head_dim, int kv_dim,
                               const int* prm) {
    const int T = prm[1];
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= nheads * head_dim) return;
    const int hd = j % head_dim, h = j / head_dim;
    const float* sc = scores + (size_t)h * T;
    const float* vb = kv_v + (size_t)(h / kv_mul) * head_dim + hd;
    float acc = 0.0f;
    for (int t = 0; t < T; t++) acc += sc[t] * vb[(size_t)t * kv_dim];
    out[j] = acc;
}

__global__ void conv_gdn_kernel(float* qkv, float* state, const float* wdev,
                                int channels, int width) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= channels) return;
    float* cs = state + (size_t)d * width;
    for (int w = 0; w < width - 1; w++) cs[w] = cs[w + 1];
    cs[width - 1] = qkv[d];
    const float* cw = wdev + (size_t)d * width;
    float acc = 0.0f;
    for (int w = 0; w < width; w++) acc += cw[w] * cs[w];
    qkv[d] = acc / (1.0f + __expf(-acc));
}

__global__ void gdn_pred_kernel(float* pred, const float* S, const float* k,
                                const float* g, int kd, int vd) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;   // h*vd + j
    if (j >= gridDim.y) {}
    const int jj = j % vd, h = j / vd;
    const float* Sh = S + (size_t)h * kd * vd;
    const float* kh = k + (size_t)h * kd;
    float acc = 0.0f;
    for (int i = 0; i < kd; i++) acc += Sh[(size_t)i * vd + jj] * kh[i];
    pred[j] = acc * __expf(g[h]);
}

__global__ void gdn_update_kernel(float* S, const float* k, const float* pred,
                                  const float* v, const float* beta, const float* g,
                                  int kd, int vd) {
    const int gi = blockIdx.x * blockDim.x + threadIdx.x;
    const int i = gi % kd, h = gi / kd;
    float* Sh = S + (size_t)h * kd * vd + (size_t)i * vd;
    const float d = __expf(g[h]);
    const float ki = k[(size_t)h * kd + i];
    const float b = beta[h];
    for (int j = 0; j < vd; j++) {
        const float u = (v[(size_t)h * vd + j] - pred[(size_t)h * vd + j]) * b;
        Sh[j] = Sh[j] * d + ki * u;
    }
}

__global__ void gdn_read_kernel(float* y, const float* S, const float* q,
                                int kd, int vd, float scale) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    const int jj = j % vd, h = j / vd;
    const float* Sh = S + (size_t)h * kd * vd;
    const float* qh = q + (size_t)h * kd;
    float acc = 0.0f;
    for (int i = 0; i < kd; i++) acc += Sh[(size_t)i * vd + jj] * qh[i];
    y[j] = acc * scale;
}

__global__ void gather_kernel(float* dst, const float* src, int cols, int ratio) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int j = i % cols, h = i / cols;
    dst[i] = src[(size_t)(h / ratio) * cols + j];
}

// top-k: warp-group block reduce for max/histogram
__global__ void block_max_kernel(float* gmax, const float* logits, int V, int ngroups) {
    const int g = blockIdx.x;
    const int base = g * 256;
    float v = -1e30f;
    for (int i = threadIdx.x; i < 256; i += 32) {
        int idx = base + i;
        if (idx < V) v = fmaxf(v, logits[idx]);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, off));
    if (threadIdx.x == 0) gmax[g] = v;
}
__global__ void global_max_kernel(float* out, const float* gmax, int ngroups) {
    __shared__ float s[256];
    float v = -1e30f;
    for (int i = threadIdx.x; i < ngroups; i += blockDim.x) v = fmaxf(v, gmax[i]);
    s[threadIdx.x] = v;
    __syncthreads();
    for (int sz = blockDim.x / 2; sz > 0; sz >>= 1) {
        if (threadIdx.x < sz) s[threadIdx.x] = fmaxf(s[threadIdx.x], s[threadIdx.x + sz]);
        __syncthreads();
    }
    if (threadIdx.x == 0) out[0] = s[0];
}
constexpr int SY_BINS = 4096;
constexpr float SY_SPAN = 160.0f;
__global__ void hist_kernel(int* bins, const float* logits, int V, const float* dmax) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= V) return;
    float x = logits[i];
    float hi = dmax[0];
    if (x >= hi - SY_SPAN) {
        int b = (int)((x - (hi - SY_SPAN)) / SY_SPAN * SY_BINS);
        if (b >= SY_BINS) b = SY_BINS - 1;
        if (b < 0) b = 0;
        atomicAdd(&bins[b], 1);
    }
}
__global__ void gather_topk_kernel(int* n, int* ids, float* vals, const float* logits,
                                   int V, float t, int cap) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= V) return;
    float x = logits[i];
    if (x >= t) {
        int pos = atomicAdd(n, 1);
        if (pos < cap) { ids[pos] = i; vals[pos] = x; }
    }
}

dim3 g2(int n, int warp_rows = 32) {
    // grid of (threads=32, rows per block = warp_rows)
    return dim3((n + warp_rows - 1) / warp_rows, warp_rows);
}

}  // namespace

// ---- Quantized GEMV kernels (device-resident; layouts verified against
// the CPU fused kernels in tensor.h) ----

__device__ __forceinline__ float fp16_d(unsigned short h) {
    return __half2float(__ushort_as_half(h));
}

// Q8_0: 32-elem blocks {half d; int8 qs[32]} = 34B.
__global__ void gemv_q8_0_kernel(float* __restrict__ out, const float* __restrict__ x,
                                 const uint8_t* __restrict__ w, int N, int K) {
    const int row = blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= N) return;
    const int nb = K / 32;
    const uint8_t* wrow = w + (size_t)row * nb * 34;
    float acc = 0.0f;
    // Each lane reads element threadIdx.x of every block.  Stepping the block
    // loop by 32 instead would read a single element per block and silently
    // drop the other 31 (caught by tests/test_vulkan.cpp on the Vulkan port).
    for (int s = 0; s < nb; s++) {
        const uint8_t* blk = wrow + (size_t)s * 34;
        const float d = fp16_d(*reinterpret_cast<const unsigned short*>(blk));
        acc += d * (float)(signed char)blk[2 + threadIdx.x] * x[(size_t)s * 32 + threadIdx.x];
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        acc += __shfl_down_sync(0xffffffffu, acc, off);
    if (threadIdx.x == 0) out[row] = acc;
}

// Q4_K: {d,dmin f16; scales[12]; qs[128]} = 144B / 256 elems.
//
// Canonical GGML packing (llama.cpp quantize_row_q4_K_ref) pairs element l with
// element l+32 inside one byte -- NOT l with l+1 as in Q4_0:
//     q[l] = L[j + l] | (L[j + l + 32] << 4)
// so element e lives at byte (e/64)*32 + (e%32), high nibble when (e%64) >= 32.
// The previous version read byte e/2 with the even/odd pairing, which silently
// permutes every nibble in the block.  Verified against tensor.h's
// dequantize_q4_k by tests/test_vulkan.cpp.
// Lane owns e = lane*8 .. +7, which stays inside one sub-block and one nibble-half.
__device__ __forceinline__ void q4k_sc_min(const uint8_t* sc, int is,
                                           float d, float dm, float& d1, float& m1) {
    if (is < 4) {
        d1 = d * (sc[is] & 63);
        m1 = dm * (sc[is + 4] & 63);
    } else {
        d1 = d * ((sc[is + 4] & 0x0F) | ((sc[is - 4] >> 6) << 4));
        m1 = dm * ((sc[is + 4] >> 4) | ((sc[is] >> 6) << 4));
    }
}
__global__ void gemv_q4_k_kernel(float* __restrict__ out, const float* __restrict__ x,
                                 const uint8_t* __restrict__ w, int N, int K) {
    const int row = blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= N) return;
    const int nb = K / 256;
    const uint8_t* wrow = w + (size_t)row * nb * 144;
    // Lane L owns the 4 qs bytes at 32j + r, j = L/8, r = 4*(L%8). By the
    // canonical packing those bytes hold element 64j+r+i in the low nibble and
    // element 64j+32+r+i in the high nibble, so the 32 lanes of a warp cover all
    // 128 qs bytes -- i.e. one whole 256-element block -- exactly once, and the
    // load is a single coalesced 128B transaction.
    //
    // Both nibble-halves of a lane fall in one 32-element sub-block each (r < 32),
    // so the scale/min pair is loop-invariant and is fetched once per block.
    const int L = threadIdx.x;
    const int j = L >> 3;
    const int r = (L & 7) << 2;
    const int e_lo = 64 * j + r;        // element index of this lane's low nibbles
    const int qs_off = 16 + 32 * j + r; // 4-aligned: 144 % 16 == 0 and r % 4 == 0
    const int sub_lo = 2 * j;
    const int sub_hi = sub_lo + 1;
    float acc = 0.0f;
    for (int p = 0; p < nb; p++) {
        const uint8_t* blk = wrow + (size_t)p * 144;
        const float d  = fp16_d(*reinterpret_cast<const unsigned short*>(blk));
        const float dm = fp16_d(*reinterpret_cast<const unsigned short*>(blk + 2));
        float d1, m1, d2, m2;
        q4k_sc_min(blk + 4, sub_lo, d, dm, d1, m1);
        q4k_sc_min(blk + 4, sub_hi, d, dm, d2, m2);
        const unsigned qb = *reinterpret_cast<const unsigned*>(blk + qs_off);
        const float4 xl = *reinterpret_cast<const float4*>(x + (size_t)p * 256 + e_lo);
        const float4 xh = *reinterpret_cast<const float4*>(x + (size_t)p * 256 + e_lo + 32);
        // Byte i of qb holds element 64j+r+i in its LOW nibble and element
        // 64j+32+r+i in its HIGH nibble (canonical Q4_K pairs l with l+32, not
        // l with l+1 as Q4_0 does), so the low nibbles sit at bit 8i and the
        // high ones at bit 8i+4 -- not 4i / 4i+4.
        acc += (d1 * (float)( qb        & 0xFu) - m1) * xl.x;
        acc += (d1 * (float)((qb >>  8) & 0xFu) - m1) * xl.y;
        acc += (d1 * (float)((qb >> 16) & 0xFu) - m1) * xl.z;
        acc += (d1 * (float)((qb >> 24) & 0xFu) - m1) * xl.w;
        acc += (d2 * (float)((qb >>  4) & 0xFu) - m2) * xh.x;
        acc += (d2 * (float)((qb >> 12) & 0xFu) - m2) * xh.y;
        acc += (d2 * (float)((qb >> 20) & 0xFu) - m2) * xh.z;
        acc += (d2 * (float)((qb >> 28) & 0xFu) - m2) * xh.w;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        acc += __shfl_down_sync(0xffffffffu, acc, off);
    if (threadIdx.x == 0) out[row] = acc;
}

// Q6_K: {ql[128]; qh[64]; int8 sc[16]; d f16} = 210B / 256 elems.
// Canonical layout, for element e: h=e/128, r=e%128, p=r/32, l=r%32
//   ql byte 64h + (p&1)*32 + l, low nibble for p<2, high for p>=2
//   qh byte 32h + l, 2 bits at shift 2p
//   sc index 8h + l/16 + 2p   (signed, shared by 16 consecutive elements)
// (The old m=e&127 / byte m%64 form used the Q4_0 adjacent-pair reading.)
__global__ void gemv_q6_k_kernel(float* __restrict__ out, const float* __restrict__ x,
                                 const uint8_t* __restrict__ w, int N, int K) {
    const int row = blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= N) return;
    const int nb = K / 256;
    // Blocks arrive padded to 216 bytes (see sy_weight_q6k_padded) so that the
    // ql/qh offsets below, which are multiples of 8 within a block, are also
    // 8-aligned in absolute terms and can be read with uint2.
    const uint8_t* wrow = w + (size_t)row * nb * SY_Q6K_PAD;
    const int e0 = threadIdx.x * 8;
    const int h = e0 / 128, r = e0 % 128, pp = r / 32, l0 = r % 32;
    const int qoff = h * 64 + (pp & 1) * 32 + l0;
    const int nsh = (pp >= 2) ? 4 : 0;
    const int hoff = h * 32 + l0;
    const int hsh = pp * 2;
    const int sidx = h * 8 + l0 / 16 + 2 * pp;
    float acc = 0.0f;
    for (int p = 0; p < nb; p++) {
        const uint8_t* blk = wrow + (size_t)p * SY_Q6K_PAD;
        const float d = fp16_d(*reinterpret_cast<const unsigned short*>(blk + 208));
        const float sc = (float)reinterpret_cast<const int8_t*>(blk + 192)[sidx];
        // d*sc is constant across this lane's 8 elements; hoisting it removes one
        // of the three multiplies per element, and fmaf collapses the rest.
        const float dsc = d * sc;
        const float4 xa = *reinterpret_cast<const float4*>(x + (size_t)p * 256 + e0);
        const float4 xb4 = *reinterpret_cast<const float4*>(x + (size_t)p * 256 + e0 + 4);
        const float xv[8] = {xa.x, xa.y, xa.z, xa.w, xb4.x, xb4.y, xb4.z, xb4.w};
        // One 8-byte load each for ql and qh, replacing 16 byte loads. qoff and
        // hoff are multiples of 8 by construction and the padded block base is
        // 8-aligned, so both are legal uint2 reads.
        const uint2 qlw = *reinterpret_cast<const uint2*>(blk + qoff);
        const uint2 qhw = *reinterpret_cast<const uint2*>(blk + 128 + hoff);
        const unsigned qlb[2] = {qlw.x, qlw.y};
        const unsigned qhb[2] = {qhw.x, qhw.y};
        #pragma unroll
        for (int i = 0; i < 8; i++) {
            const unsigned qb = (qlb[i >> 2] >> ((i & 3) * 8)) & 0xFFu;
            const unsigned hb = (qhb[i >> 2] >> ((i & 3) * 8)) & 0xFFu;
            int q = (int)((qb >> nsh) & 0xF);
            q |= ((int)((hb >> hsh) & 3) << 4);
            acc = fmaf(dsc * (float)(q - 32), xv[i], acc);
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        acc += __shfl_down_sync(0xffffffffu, acc, off);
    if (threadIdx.x == 0) out[row] = acc;
}


// Q5_K: 176B/256elems {d,dmin f16; scales[12]; qh[32]; ql nibbles[128]}.
// Element e: sub=e/32 (q4_K packed scales); nibble from ql[e/2] (low=e even).
// +16 bit: qh[l=e&31] & ((1|2<<(e/5&1)) << ((e/64)*2)).
// Lane owns e=lane*8..+7: sub/jj/hi constant across the 8.
__global__ void gemv_q5_k_kernel(float* __restrict__ out, const float* __restrict__ x,
                                 const uint8_t* __restrict__ w, int N, int K) {
    const int row = blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= N) return;
    const int nb = K / 256;
    const uint8_t* wrow = w + (size_t)row * nb * 176;
    // Same l / l+32 nibble pairing as Q4_K above; the 5th bit in qh was already
    // indexed correctly (byte e%32, bit 2*(e/64) + (e%64)/32).
    const int e0 = threadIdx.x * 8;
    const int sub = e0 / 32, jj = e0 / 64, hi = (e0 % 64) / 32;
    const unsigned mask = (hi ? 2u : 1u) << (jj * 2);
    const int l0 = e0 % 32;
    const int qoff = jj * 32 + l0;
    const int nsh = (e0 % 64) < 32 ? 0 : 4;
    float acc = 0.0f;
    for (int p = 0; p < nb; p++) {
        const uint8_t* blk = wrow + (size_t)p * 176;
        const float d = fp16_d(*reinterpret_cast<const unsigned short*>(blk));
        const float dm = fp16_d(*reinterpret_cast<const unsigned short*>(blk + 2));
        float d1, m1;
        q4k_sc_min(blk + 4, sub, d, dm, d1, m1);
        const uint8_t* qs = blk + 48 + qoff;   // 4 low bits
        const uint8_t* qh = blk + 16 + l0;     // 5th bit
        const float* xb = x + (size_t)p * 256 + e0;
        #pragma unroll
        for (int i = 0; i < 8; i++) {
            int q = (qs[i] >> nsh) & 0xF;
            if (qh[i] & mask) q += 16;
            acc += (d1 * (float)q - m1) * xb[i];
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        acc += __shfl_down_sync(0xffffffffu, acc, off);
    if (threadIdx.x == 0) out[row] = acc;
}

// ---------- public API ----------
static void sy_ensure_stream();   // defined with the graph state below

bool sycl_backend_init() {
    if (g_sy_inited) return true;
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) return false;
    CUDA_SY_CHECK(cudaSetDevice(0));
    sy_ensure_stream();
    g_sy_inited = true;
    return true;
}
bool sycl_ready() { return g_sy_inited; }
const char* sycl_device_name() {
    static char name[128] = "?";
    cudaDeviceProp p{};
    if (g_sy_inited && cudaGetDeviceProperties(&p, 0) == cudaSuccess)
        snprintf(name, sizeof(name), "%s", p.name);
    return name;
}
void sycl_print_gpu_info() {
    if (!g_sy_inited && !sycl_backend_init()) { fprintf(stderr, "GPU:  (none detected)\n"); return; }
    cudaDeviceProp p{};
    cudaGetDeviceProperties(&p, 0);
    fprintf(stderr, "GPU:  %s (CUDA %d.%d, %zu MB, %d SMs)\n", p.name,
            12, 6, p.totalGlobalMem >> 20, p.multiProcessorCount);
}
void sycl_backend_free() {}
bool sycl_matmul_supported(int, int, int) { return false; }  // ping-pong unused
bool sycl_matmul_gemv(float*, const float*, const void*, int, int, int) { return false; }

// ---- Stream, per-token parameters and CUDA-graph state ---------------------
// One non-blocking stream owns every launch and async copy, because the legacy
// default stream cannot be captured. Per-token scalars live in device memory so a
// captured graph stays valid as pos advances; the host writes the pinned mirror
// and the graph's own H2D node picks it up on replay.
static cudaStream_t g_stream = nullptr;
static int* g_d_params = nullptr;        // device: [0]=pos, [1]=T
static int* g_h_params = nullptr;        // pinned host mirror of the above
static float* g_h_emb = nullptr;         // pinned staging for the embedding row
static size_t g_h_emb_cap = 0;
static int g_tcap = 0;                   // grid bound for T-dependent kernels
// RoPE pairing style for the model currently loaded. Set once from
// init_sycl_forward; both pairings are implemented below so the style is no
// longer a reason to refuse the device pipeline.
static bool g_rope_neox = true;

void sy_set_rope_style(bool neox) { g_rope_neox = neox; }

static void sy_ensure_stream() {
    if (!g_stream) cudaStreamCreateWithFlags(&g_stream, cudaStreamNonBlocking);
    if (!g_d_params) {
        cudaMalloc(&g_d_params, 2 * sizeof(int));
        cudaHostAlloc(&g_h_params, 2 * sizeof(int), cudaHostAllocDefault);
    }
}

void sy_stage_params(int pos, int T) {
    sy_ensure_stream();
    if (!g_h_params) return;
    g_h_params[0] = pos;
    g_h_params[1] = T;
}

void sy_push_params() {
    if (!g_d_params || !g_h_params) return;
    cudaMemcpyAsync(g_d_params, g_h_params, 2 * sizeof(int),
                    cudaMemcpyHostToDevice, g_stream);
}

void sy_set_graph_tcap(int maxT) { g_tcap = maxT; }

// Write the pinned mirror only. Called on EVERY token including graph replays,
    // where the body (and so the H2D enqueue) does not run again.
void sy_stage_emb(const void* src, size_t bytes) {
    sy_ensure_stream();
    if (g_h_emb_cap < bytes) {
        if (g_h_emb) cudaFreeHost(g_h_emb);
        g_h_emb = nullptr;
        if (cudaHostAlloc(&g_h_emb, bytes, cudaHostAllocDefault) != cudaSuccess) {
            g_h_emb_cap = 0;
            return;
        }
        g_h_emb_cap = bytes;
    }
    if (g_h_emb) memcpy(g_h_emb, src, bytes);
}

// Enqueue the H2D from the pinned mirror. Lives in the token body so that it is
// recorded as a graph node; the replay then re-reads whatever was staged.
void sy_push_emb(void* dst, size_t bytes) {
    if (!g_h_emb || g_h_emb_cap < bytes) return;
    cudaMemcpyAsync(dst, g_h_emb, bytes, cudaMemcpyHostToDevice, g_stream);
}

bool sy_graph_begin() {
    if (!g_stream) return false;
    return cudaStreamBeginCapture(g_stream, cudaStreamCaptureModeThreadLocal)
           == cudaSuccess;
}

void* sy_graph_end() {
    cudaGraph_t graph = nullptr;
    if (cudaStreamEndCapture(g_stream, &graph) != cudaSuccess || !graph) return nullptr;
    cudaGraphExec_t exec = nullptr;
    cudaError_t e = cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0);
    cudaGraphDestroy(graph);
    if (e != cudaSuccess || !exec) return nullptr;
    return static_cast<void*>(exec);
}

void sy_graph_launch(void* exec) {
    if (exec) cudaGraphLaunch(static_cast<cudaGraphExec_t>(exec), g_stream);
}

void sy_graph_destroy(void* exec) {
    if (exec) cudaGraphExecDestroy(static_cast<cudaGraphExec_t>(exec));
}

// KV write whose destination offset comes from d_params, so the captured graph
// does not bake in a host-computed pointer for one specific position.
__global__ void kv_write_kernel(float* kv, const float* k, const float* v,
                                int slot, long MS, int kvd, const int* prm) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= kvd) return;
    const long pos = prm[0];
    float* kb = kv + ((size_t)slot * 2 * MS + pos) * kvd;
    kb[i] = k[i];
    kb[(size_t)MS * kvd + i] = v[i];
}

void sy_kv_write(void* kv, const float* k, const float* v, int slot, long MS, int kvd) {
    kv_write_kernel<<<(kvd + 255) / 256, 256, 0, g_stream>>>(
        (float*)kv, k, v, slot, MS, kvd, g_d_params);
}

void* sy_alloc(size_t bytes) {
    void* p = nullptr;
    CUDA_SY_CHECK(cudaMalloc(&p, bytes));
    return p;
}
void sy_free(void* p) { if (p) cudaFree(p); }
void sy_zero(void* p, size_t bytes) { CUDA_SY_CHECK(cudaMemsetAsync(p, 0, bytes, g_stream)); }
void sy_h2d(void* d, const void* s, size_t b) { CUDA_SY_CHECK(cudaMemcpyAsync(d, s, b, cudaMemcpyHostToDevice, g_stream)); }
void sy_d2h(void* d, const void* s, size_t b) { CUDA_SY_CHECK(cudaMemcpyAsync(d, s, b, cudaMemcpyDeviceToHost, g_stream)); }
// Device-to-device. grow_ctx needs this to migrate the KV cache; the host
// memcpy it used instead dereferenced device pointers and segfaulted on the
// first prompt longer than the initial context capacity.
void sy_d2d(void* d, const void* s, size_t b) { CUDA_SY_CHECK(cudaMemcpyAsync(d, s, b, cudaMemcpyDeviceToDevice, g_stream)); }
void sy_wait() { CUDA_SY_CHECK(cudaStreamSynchronize(g_stream)); }

void* sy_weight(const void* host, size_t bytes) {
    auto it = g_sy_weights.find(host);
    if (it != g_sy_weights.end()) return it->second;
    void* d = sy_alloc(bytes);
    // Must be queued on g_stream: a synchronous cudaMemcpy runs on the legacy
    // default stream, which a cudaStreamNonBlocking stream does not synchronize
    // with, so kernels already queued could read this buffer before the upload
    // landed. `host` is pageable, so the async copy is still host-synchronous and
    // the buffer stays valid.
    if (d) CUDA_SY_CHECK(cudaMemcpyAsync(d, host, bytes, cudaMemcpyHostToDevice, g_stream));
    g_sy_weights.emplace(host, d);
    return d;
}

// Padding to 216 makes every ql/qh offset 8-aligned (they are already multiples of
// 8 within the block) and lets the kernel use uint2 loads instead of 16 byte loads.
// Costs 2.9% more device memory and one pass over the tensor at load time; nothing
// per token.
static void* sy_weight_q6k_padded(const void* host, size_t bytes) {
    auto it = g_sy_weights.find(host);
    if (it != g_sy_weights.end()) return it->second;
    const size_t nblk = bytes / SY_Q6K_SRC;
    if (nblk * SY_Q6K_SRC != bytes) return sy_weight(host, bytes);  // unexpected; stay safe
    std::vector<uint8_t> tmp(nblk * SY_Q6K_PAD);
    const uint8_t* src = static_cast<const uint8_t*>(host);
    for (size_t b = 0; b < nblk; b++)
        memcpy(&tmp[b * SY_Q6K_PAD], src + b * SY_Q6K_SRC, SY_Q6K_SRC);
    void* d = sy_alloc(tmp.size());
    if (!d) return nullptr;
    // Same ordering reason as sy_weight above.
    CUDA_SY_CHECK(cudaMemcpyAsync(d, tmp.data(), tmp.size(),
                                 cudaMemcpyHostToDevice, g_stream));
    g_sy_weights.emplace(host, d);
    return d;
}

void* sy_weight_typed(const void* host, size_t bytes, int ggml_type) {
    if (ggml_type == GGML_TYPE_Q6_K) return sy_weight_q6k_padded(host, bytes);
    return sy_weight(host, bytes);
}

// Effective on-device type per uploaded buffer. Usually the file's own type;
// overridden to F32 for buffers sy_upload_f32() expanded because no native kernel
// exists for their format. Keyed by device pointer so callers keep passing the
// type from the file and nothing in forward_sycl has to change.
static std::unordered_map<const void*, int> g_dev_type;

void sy_register_dev_type(const void* dev_ptr, int type) {
    if (dev_ptr) g_dev_type[dev_ptr] = type;
}

// Upload an already-dequantized F32 buffer and record that it is F32.
void* sy_upload_f32(const float* host, size_t nelems) {
    const size_t bytes = nelems * sizeof(float);
    void* d = sy_alloc(bytes);
    if (!d) return nullptr;
    CUDA_SY_CHECK(cudaMemcpyAsync(d, host, bytes, cudaMemcpyHostToDevice, g_stream));
    g_dev_type[d] = GGML_TYPE_F32;
    return d;
}

void sy_gemv(void* out, const float* x, const void* w, int type, int N, int K) {
    auto dit = g_dev_type.find(w);
    if (dit != g_dev_type.end()) type = dit->second;
    dim3 blk(32, 8);
    dim3 grd((N + 7) / 8);
    if (type == GGML_TYPE_Q8_0) { gemv_q8_0_kernel<<<grd, blk, 0, g_stream>>>((float*)out, x, (const uint8_t*)w, N, K); return; }
    if (type == GGML_TYPE_Q4_K) { gemv_q4_k_kernel<<<grd, blk, 0, g_stream>>>((float*)out, x, (const uint8_t*)w, N, K); return; }
    if (type == GGML_TYPE_Q6_K) { gemv_q6_k_kernel<<<grd, blk, 0, g_stream>>>((float*)out, x, (const uint8_t*)w, N, K); return; }
    if (type == GGML_TYPE_Q5_K) { gemv_q5_k_kernel<<<grd, blk, 0, g_stream>>>((float*)out, x, (const uint8_t*)w, N, K); return; }
    if (type == GGML_TYPE_F32)
        gemv_kernel<0><<<grd, blk, 0, g_stream>>>((float*)out, x, w, N, K);
    else if (type == GGML_TYPE_BF16)
        gemv_kernel<2><<<grd, blk, 0, g_stream>>>((float*)out, x, w, N, K);
    else
        gemv_kernel<1><<<grd, blk, 0, g_stream>>>((float*)out, x, w, N, K);
}

void sy_rmsnorm(void* out, const float* in, const float* w, int rows, int n, float eps) {
    rmsnorm_kernel<<<rows, 128, 0, g_stream>>>((float*)out, in, w, n, eps);
}
void sy_l2norm(void* a, int rows, int n) {
    l2norm_kernel<<<rows, 128, 0, g_stream>>>((float*)a, n);
}
void sy_add(void* out, const float* a, const float* b, int n) {
    ew_add<<<(n + 255) / 256, 256, 0, g_stream>>>((float*)out, a, b, n);
}
void sy_bias_add(void* a, const float* bias, int n) {
    ew_bias_add<<<(n + 255) / 256, 256, 0, g_stream>>>((float*)a, bias, n);
}
void sy_mul_rows(void* a, const float* w, int rows, int cols) {
    long n = (long)rows * cols;
    ew_mul_rows<<<(int)((n + 255) / 256), 256, 0, g_stream>>>((float*)a, w, cols, n);
}
void sy_gate_sigmoid(void* y, const float* g, int n) {
    ew_gate_sig<<<(n + 255) / 256, 256, 0, g_stream>>>((float*)y, g, n);
}
void sy_gate_silu(void* y, const float* g, int n) {
    ew_gate_silu<<<(n + 255) / 256, 256, 0, g_stream>>>((float*)y, g, n);
}
void sy_silu_mul(void* a, const float* b, int n) {
    ew_silu_mul<<<(n + 255) / 256, 256, 0, g_stream>>>((float*)a, b, n);
}
void sy_softplus(void* a, int n) {
    ew_softplus<<<(n + 255) / 256, 256, 0, g_stream>>>((float*)a, n);
}
void sy_sigmoid(void* a, int n) {
    ew_sigmoid<<<(n + 255) / 256, 256, 0, g_stream>>>((float*)a, n);
}
void sy_neg_exp_mul(void* g, const float* a_log, int n) {
    ew_neg_exp_mul<<<(n + 255) / 256, 256, 0, g_stream>>>((float*)g, a_log, n);
}
void sy_rope(void* q, void* k, int nq, int nk, int head_dim, int rot,
             int pos, const float* freqs) {
    const int half = rot / 2;
    int total = (nq + nk) / head_dim * half;
    (void)pos;   // kept in the signature for the non-CUDA backends
    if (g_rope_neox)
        rope_kernel<<<(total + 255) / 256, 256, 0, g_stream>>>((float*)q, (float*)k,
            nq / head_dim, nk / head_dim, head_dim, half, g_d_params, freqs);
    else
        rope_kernel_ilv<<<(total + 255) / 256, 256, 0, g_stream>>>((float*)q, (float*)k,
            nq / head_dim, nk / head_dim, head_dim, half, g_d_params, freqs);
}
void sy_attn_scores(void* scores, const float* q, const float* kv_k, int nheads,
                    int kv_mul, int head_dim, int kv_dim, int T, float scale) {
    // Grid is sized for the capture-time cap, not this token's T, so a replayed
    // graph still covers longer sequences; the kernel early-exits the slack.
    const int gt = (g_tcap > T) ? g_tcap : T;
    int items = nheads * gt;
    attn_scores_kernel<<<(items + 7) / 8, dim3(32, 8), 0, g_stream>>>((float*)scores, q, kv_k,
        nheads, kv_mul, head_dim, kv_dim, g_d_params, scale);
}
void sy_attn_softmax(void* scores, int nheads, int T) {
    (void)T;
    attn_softmax_kernel<<<nheads, 256, 0, g_stream>>>((float*)scores, g_d_params);
}
void sy_attn_av(void* out, const float* scores, const float* kv_v, int nheads,
                int kv_mul, int head_dim, int kv_dim, int T) {
    int n = nheads * head_dim;
    (void)T;
    attn_av_kernel<<<(n + 255) / 256, 256, 0, g_stream>>>((float*)out, scores, kv_v,
        nheads, kv_mul, head_dim, kv_dim, g_d_params);
}
void sy_conv_gdn(void* qkv, float* state, const float* wdev, int channels, int width) {
    conv_gdn_kernel<<<(channels + 255) / 256, 256, 0, g_stream>>>((float*)qkv, state, wdev, channels, width);
}
void sy_gdn_pred(void* pred, const float* S, const float* k, const float* g,
                 int nh, int kd, int vd) {
    int n = nh * vd;
    gdn_pred_kernel<<<(n + 255) / 256, 256, 0, g_stream>>>((float*)pred, S, k, g, kd, vd);
}
void sy_gdn_update(void* S, const float* k, const float* pred, const float* v,
                   const float* beta, const float* g, int nh, int kd, int vd) {
    int n = nh * kd;
    gdn_update_kernel<<<(n + 255) / 256, 256, 0, g_stream>>>((float*)S, k, pred, v, beta, g, kd, vd);
}
void sy_gdn_read(void* y, const float* S, const float* q, int nh, int kd, int vd,
                 float scale) {
    int n = nh * vd;
    gdn_read_kernel<<<(n + 255) / 256, 256, 0, g_stream>>>((float*)y, S, q, kd, vd, scale);
}
void sy_gather(void* dst, const float* src, int rows, int cols, int groups) {
    int n = rows * cols;
    gather_kernel<<<(n + 255) / 256, 256, 0, g_stream>>>((float*)dst, src, cols, rows / groups);
}

int sy_topk(const float* logits, int V, int cap, int* ids_host, float* vals_host) {
    if (V <= 0 || cap <= 0) return 0;
    if (cap > 4096) cap = 4096;
    static float* d_scr = nullptr;      // bins+max
    static float* d_gmax = nullptr;
    static int* d_n = nullptr;
    static int* d_ids = nullptr;
    static float* d_vals = nullptr;
    static int d_cap = 0;
    static bool once = false;
    if (!once) {
        CUDA_SY_CHECK(cudaMalloc((void**)&d_scr, (SY_BINS + 1) * 4));
        CUDA_SY_CHECK(cudaMalloc((void**)&d_n, 4));
        once = true;
    }
    const int ngroups = (V + 255) / 256;
    if (d_cap < cap) {
        if (d_ids) { cudaFree(d_ids); cudaFree(d_vals); }
        CUDA_SY_CHECK(cudaMalloc((void**)&d_ids, (size_t)cap * 4));
        CUDA_SY_CHECK(cudaMalloc((void**)&d_vals, (size_t)cap * 4));
        d_cap = cap;
    }
    if (!d_gmax || true) {
        static float* d_gmax_buf = nullptr; static int d_ng = 0;
        if (d_ng < ngroups) {
            if (d_gmax_buf) cudaFree(d_gmax_buf);
            CUDA_SY_CHECK(cudaMalloc((void**)&d_gmax_buf, (size_t)ngroups * 4));
            d_ng = ngroups;
        }
        d_gmax = d_gmax_buf;
    }
    float* d_max = reinterpret_cast<float*>(d_scr) + SY_BINS;
    CUDA_SY_CHECK(cudaMemsetAsync(d_scr, 0, SY_BINS * 4, g_stream));   // bins
    CUDA_SY_CHECK(cudaMemsetAsync(d_n, 0, 4, g_stream));
    block_max_kernel<<<ngroups, 32, 0, g_stream>>>(d_gmax, logits, V, ngroups);
    global_max_kernel<<<1, 256, 0, g_stream>>>(d_max, d_gmax, ngroups);
    hist_kernel<<<(V + 255) / 256, 256, 0, g_stream>>>(reinterpret_cast<int*>(d_scr), logits, V, d_max);

    // The histogram kernels above are on g_stream; these readbacks were on the
    // legacy default stream, which does not order against a non-blocking stream.
    CUDA_SY_CHECK(cudaStreamSynchronize(g_stream));
    int host_sc[SY_BINS + 1];
    CUDA_SY_CHECK(cudaMemcpy(host_sc, d_scr, (SY_BINS + 1) * 4, cudaMemcpyDeviceToHost));
    float hi = *reinterpret_cast<float*>(&host_sc[SY_BINS]);
    const float lo_edge = hi - SY_SPAN;
    float t = lo_edge;
    {
        long acc = 0;
        for (int b = SY_BINS - 1; b >= 0; b--) {
            acc += host_sc[b];
            if (acc >= cap) { t = lo_edge + (float)b * (SY_SPAN / SY_BINS); break; }
        }
    }
    gather_topk_kernel<<<(V + 255) / 256, 256, 0, g_stream>>>(d_n, d_ids, d_vals, logits, V, t, cap);
    static int host_meta[1 + 2 * 4096];
    CUDA_SY_CHECK(cudaMemcpy(host_meta, d_n, 4, cudaMemcpyDeviceToHost));
    int n = host_meta[0];
    if (n > cap) n = cap;
    CUDA_SY_CHECK(cudaMemcpy(ids_host, d_ids, (size_t)n * 4, cudaMemcpyDeviceToHost));
    CUDA_SY_CHECK(cudaMemcpy(vals_host, d_vals, (size_t)n * 4, cudaMemcpyDeviceToHost));
    return n;
}

#endif  // LLM_USE_CUDA
