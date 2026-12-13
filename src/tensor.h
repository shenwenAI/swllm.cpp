#ifndef LLM_TENSOR_H
#define LLM_TENSOR_H

// Tensor operations for LLM inference.
// Supports CPU (with optional OpenMP) and GPU (CUDA) backends.

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <unordered_map>

#include "gguf.h"

#ifdef LLM_USE_OPENMP
#include <omp.h>
#endif

#ifdef LLM_USE_CUDA
// Forward declarations for CUDA kernels (defined in cuda_kernels.cu)
bool cuda_check_gpu();
void cuda_matmul(float* out, const float* a, const float* b, int M, int N, int K);
void cuda_matmul_transposed_weight(float* out, const float* x, const float* w, int N, int K);
void cuda_rmsnorm(float* out, const float* x, const float* w, int n, float eps);
void cuda_softmax(float* x, int n);
void cuda_silu_elementwise_mul(float* out, const float* gate, const float* up, int n);
void cuda_rope(float* q, float* k, int q_dim, int k_dim, int head_dim, int pos, float theta);
void cuda_add(float* out, const float* a, const float* b, int n);
#endif

// ---- Half-float conversion ----

inline float fp16_to_fp32(uint16_t h) {
    uint32_t sign = (static_cast<uint32_t>(h) & 0x8000u) << 16;
    uint32_t exponent = (h >> 10) & 0x1F;
    uint32_t mantissa = h & 0x3FF;
    uint32_t result;
    if (exponent == 0) {
        if (mantissa == 0) {
            result = sign;
        } else {
            exponent = 1;
            while (!(mantissa & 0x400)) {
                mantissa <<= 1;
                exponent--;
            }
            mantissa &= 0x3FF;
            result = sign | ((exponent + 127 - 15) << 23) | (mantissa << 13);
        }
    } else if (exponent == 31) {
        result = sign | 0x7F800000u | (mantissa << 13);
    } else {
        result = sign | ((exponent + 127 - 15) << 23) | (mantissa << 13);
    }
    float f;
    memcpy(&f, &result, sizeof(f));
    return f;
}

// ---- BFloat16 conversion ----
// BF16 is the upper 16 bits of IEEE 754 float32.
// 1 sign + 8 exponent + 7 mantissa bits.
inline float bf16_to_fp32(uint16_t bf) {
    uint32_t f32_bits = static_cast<uint32_t>(bf) << 16;
    float result;
    memcpy(&result, &f32_bits, sizeof(float));
    return result;
}

// ---- FP8 conversion ----

// Convert FP8 E4M3FN (1 sign + 4 exponent + 3 mantissa, bias=7, no Inf) to FP32.
// NaN is represented only by 0x7F (+NaN) and 0xFF (-NaN).
inline float fp8_e4m3_to_fp32(uint8_t h) {
    uint32_t s = static_cast<uint32_t>(h >> 7) << 31;
    uint32_t e = static_cast<uint32_t>((h >> 3) & 0x0F);
    uint32_t m = static_cast<uint32_t>(h & 0x07);

    if (e == 0x0F && m == 0x07) {
        // NaN (0x7F or 0xFF)
        uint32_t nan_val = s | 0x7FC00000u;
        float f; memcpy(&f, &nan_val, sizeof(f)); return f;
    }

    uint32_t result;
    if (e == 0) {
        if (m == 0) {
            result = s; // ±0
        } else {
            // Subnormal: value = (-1)^s * 2^(-6) * (0.m)_2 = m * 2^(-9)
            // Normalize: find position of leading 1 bit in m (0..2)
            int pos = 2;
            while (pos > 0 && !(m & (1u << pos))) pos--;
            int exp_val = pos - 9;
            uint32_t frac = m & ((1u << pos) - 1u);
            result = s | (static_cast<uint32_t>(exp_val + 127) << 23) | (frac << (23 - pos));
        }
    } else {
        // Normal: value = (-1)^s * 2^(e-7) * (1 + m/8)
        // FP32: biased_exp = e + 120, mantissa in bits [22:20]
        result = s | ((e + 120u) << 23) | (m << 20);
    }
    float f; memcpy(&f, &result, sizeof(f)); return f;
}

// Convert FP8 E5M2 (1 sign + 5 exponent + 2 mantissa, bias=15) to FP32.
// Supports Inf and NaN following the E5M2 specification.
inline float fp8_e5m2_to_fp32(uint8_t h) {
    uint32_t s = static_cast<uint32_t>(h >> 7) << 31;
    uint32_t e = static_cast<uint32_t>((h >> 2) & 0x1F);
    uint32_t m = static_cast<uint32_t>(h & 0x03);

    uint32_t result;
    if (e == 0x1F) {
        result = (m == 0) ? (s | 0x7F800000u)  // ±Inf
                          : (s | 0x7FC00000u);  // NaN
    } else if (e == 0) {
        if (m == 0) {
            result = s; // ±0
        } else {
            // Subnormal: value = (-1)^s * 2^(-14) * (0.m)_2 = m * 2^(-16)
            int pos = 1;
            while (pos > 0 && !(m & (1u << pos))) pos--;
            int exp_val = pos - 16;
            uint32_t frac = m & ((1u << pos) - 1u);
            result = s | (static_cast<uint32_t>(exp_val + 127) << 23) | (frac << (23 - pos));
        }
    } else {
        // Normal: value = (-1)^s * 2^(e-15) * (1 + m/4)
        // FP32: biased_exp = e + 112, mantissa in bits [22:21]
        result = s | ((e + 112u) << 23) | (m << 21);
    }
    float f; memcpy(&f, &result, sizeof(f)); return f;
}

// ---- Dequantization ----

// Dequantize Q4_0 block: 32 elements stored as 1 f16 scale + 16 bytes of nibbles
inline void dequantize_q4_0(const void* src, float* dst, int64_t n) {
    const uint8_t* data = static_cast<const uint8_t*>(src);
    int64_t num_blocks = n / 32;
    for (int64_t b = 0; b < num_blocks; b++) {
        uint16_t scale_h;
        memcpy(&scale_h, data, 2);
        float scale = fp16_to_fp32(scale_h);
        data += 2;
        for (int j = 0; j < 16; j++) {
            uint8_t byte = data[j];
            dst[b * 32 + j]      = ((int)(byte & 0x0F) - 8) * scale;
            dst[b * 32 + j + 16] = ((int)(byte >> 4) - 8) * scale;
        }
        data += 16;
    }
}

// Dequantize Q8_0 block: 32 elements stored as 1 f16 scale + 32 int8 values
inline void dequantize_q8_0(const void* src, float* dst, int64_t n) {
    const uint8_t* data = static_cast<const uint8_t*>(src);
    int64_t num_blocks = n / 32;
    for (int64_t b = 0; b < num_blocks; b++) {
        uint16_t scale_h;
        memcpy(&scale_h, data, 2);
        float scale = fp16_to_fp32(scale_h);
        data += 2;
        for (int j = 0; j < 32; j++) {
            dst[b * 32 + j] = static_cast<int8_t>(data[j]) * scale;
        }
        data += 32;
    }
}

// Dequantize Q5_0 block: 32 elements stored as 1 f16 scale + 4 bytes high bits + 16 bytes of nibbles
inline void dequantize_q5_0(const void* src, float* dst, int64_t n) {
    const uint8_t* data = static_cast<const uint8_t*>(src);
    const int bytes_per_block = 22; // 2 + 4 + 16
    int64_t num_blocks = n / 32;
    for (int64_t b = 0; b < num_blocks; b++) {
        const uint8_t* blk = data + b * bytes_per_block;
        uint16_t scale_h;
        memcpy(&scale_h, blk, 2);
        float scale = fp16_to_fp32(scale_h);
        uint32_t qh;
        memcpy(&qh, blk + 2, 4);
        const uint8_t* qs = blk + 6;
        for (int j = 0; j < 16; j++) {
            uint8_t byte = qs[j];
            int x0 = (byte & 0x0F) | (((qh >> j)        & 1) << 4);
            int x1 = (byte >> 4)    | (((qh >> (j + 16)) & 1) << 4);
            dst[b * 32 + j]      = (static_cast<float>(x0) - 16.0f) * scale;
            dst[b * 32 + j + 16] = (static_cast<float>(x1) - 16.0f) * scale;
        }
    }
}

// Dequantize Q4_1 block: 32 elements = f16 d (2) + f16 m (2) + 16 nibble bytes.
// Same adjacent nibble pairing as Q4_0 (low -> element j, high -> element j+16),
// but asymmetric: y = d * nibble + m, with no -8 offset.
inline void dequantize_q4_1(const void* src, float* dst, int64_t n) {
    const uint8_t* data = static_cast<const uint8_t*>(src);
    const int bytes_per_block = 20; // 2 + 2 + 16
    int64_t num_blocks = n / 32;
    for (int64_t b = 0; b < num_blocks; b++) {
        const uint8_t* blk = data + b * bytes_per_block;
        uint16_t d_h, m_h;
        memcpy(&d_h, blk, 2);
        memcpy(&m_h, blk + 2, 2);
        const float d = fp16_to_fp32(d_h);
        const float m = fp16_to_fp32(m_h);
        const uint8_t* qs = blk + 4;
        for (int j = 0; j < 16; j++) {
            uint8_t byte = qs[j];
            dst[b * 32 + j]      = static_cast<float>(byte & 0x0F) * d + m;
            dst[b * 32 + j + 16] = static_cast<float>(byte >> 4)   * d + m;
        }
    }
}

// Dequantize Q5_1 block: 32 elements = f16 d (2) + f16 m (2) + qh (4) + 16 nibble
// bytes. Fifth bit comes from qh exactly as in Q5_0; y = d * nibble5 + m.
inline void dequantize_q5_1(const void* src, float* dst, int64_t n) {
    const uint8_t* data = static_cast<const uint8_t*>(src);
    const int bytes_per_block = 24; // 2 + 2 + 4 + 16
    int64_t num_blocks = n / 32;
    for (int64_t b = 0; b < num_blocks; b++) {
        const uint8_t* blk = data + b * bytes_per_block;
        uint16_t d_h, m_h;
        memcpy(&d_h, blk, 2);
        memcpy(&m_h, blk + 2, 2);
        const float d = fp16_to_fp32(d_h);
        const float m = fp16_to_fp32(m_h);
        uint32_t qh;
        memcpy(&qh, blk + 4, 4);
        const uint8_t* qs = blk + 8;
        for (int j = 0; j < 16; j++) {
            uint8_t byte = qs[j];
            int x0 = (byte & 0x0F) | (((qh >> j)        & 1) << 4);
            int x1 = (byte >> 4)   | (((qh >> (j + 16)) & 1) << 4);
            dst[b * 32 + j]      = static_cast<float>(x0) * d + m;
            dst[b * 32 + j + 16] = static_cast<float>(x1) * d + m;
        }
    }
}

// Convert F16 array to F32
inline void dequantize_f16(const void* src, float* dst, int64_t n) {
    const uint16_t* data = static_cast<const uint16_t*>(src);
    for (int64_t i = 0; i < n; i++) {
        dst[i] = fp16_to_fp32(data[i]);
    }
}

// Convert BFloat16 array to F32
inline void dequantize_bf16(const void* src, float* dst, int64_t n) {
    const uint16_t* data = static_cast<const uint16_t*>(src);
    for (int64_t i = 0; i < n; i++) {
        dst[i] = bf16_to_fp32(data[i]);
    }
}

// ---- K-quant helper ----

// Extract a 6-bit scale and 6-bit min from the packed 12-byte scales field.
// Used by Q4_K and Q5_K: 8 (d,m) pairs packed as:
//   bytes 0-3:  lower 6 bits of d[0..3]  (bits 6-7 = upper bits of d[4..7])
//   bytes 4-7:  lower 6 bits of m[0..3]  (bits 6-7 = upper bits of m[4..7])
//   bytes 8-11: lower 4 bits of d[4..7] in bits 0-3, lower 4 bits of m[4..7] in bits 4-7
static inline void get_scale_min_k4(int j, const uint8_t* scales,
                                    uint8_t& sc, uint8_t& m) {
    if (j < 4) {
        sc = scales[j]   & 63;
        m  = scales[j+4] & 63;
    } else {
        sc = (scales[j+4] & 0x0F) | ((scales[j-4] >> 6) << 4);
        m  = (scales[j+4] >> 4)   | ((scales[j]   >> 6) << 4);
    }
}

// ---- CPU vectorization helpers -------------------------------------------
// AVX2 (8-wide) is the floor: it is what the ggml-cpu vec_dot kernels target on
// x86 without AVX-512, and on Skylake-X GCC prefers 256-bit anyway because
// 512-bit ops drop the core clock. Non-x86 and pre-AVX2 builds keep the scalar
// paths, which are unchanged.
#if defined(__AVX2__)
#include <immintrin.h>
#define SWLLM_AVX2 1
#endif

#ifdef SWLLM_AVX2
// 8 -> 1 lane. extractf128 + two shuffle-adds beats two hadd_ps here (hadd has
// a 3-uop implementation on Intel; these are single-uop shuffles).
static inline float sw_hsum256(__m256 v) {
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 0x55));
    return _mm_cvtss_f32(s);
}
#endif

// Sum of x over every aligned 32-element group, shared by all output rows.
// The K-quant formats carry a per-32-element minimum, so the dequantized dot
// factors into (scale * dot(q,x)) - (min * sum(x)); the second term is
// row-independent and this hoists it out of the O(N*K) loop entirely.
static inline void sw_xsum32(const float* x, float* dst, int ngroups) {
    for (int g = 0; g < ngroups; g++) {
        const float* xs = x + static_cast<size_t>(g) * 32;
#ifdef SWLLM_AVX2
        __m256 a0 = _mm256_loadu_ps(xs);
        __m256 a1 = _mm256_loadu_ps(xs + 8);
        __m256 a2 = _mm256_loadu_ps(xs + 16);
        __m256 a3 = _mm256_loadu_ps(xs + 24);
        dst[g] = sw_hsum256(_mm256_add_ps(_mm256_add_ps(a0, a1),
                                          _mm256_add_ps(a2, a3)));
#else
        float s0 = 0, s1 = 0, s2 = 0, s3 = 0;
        for (int l = 0; l < 32; l += 4) {
            s0 += xs[l]; s1 += xs[l + 1]; s2 += xs[l + 2]; s3 += xs[l + 3];
        }
        dst[g] = (s0 + s1) + (s2 + s3);
#endif
    }
}

// ---- K-quant dequantization (block size = 256 elements) ----

// Q2_K: 2-bit quants, block = scales(16)+qs(64)+d_f16(2)+dmin_f16(2) = 84 bytes
inline void dequantize_q2_k(const void* src, float* dst, int64_t n) {
    const size_t block_bytes = 84;
    const int    QK = 256;
    int64_t nb = n / QK;
    const uint8_t* data = static_cast<const uint8_t*>(src);

    for (int64_t b = 0; b < nb; b++) {
        const uint8_t* blk   = data + b * block_bytes;
        const uint8_t* sc    = blk;       // scales: 16 bytes at offset 0
        const uint8_t* qs    = blk + 16;  // quants: 64 bytes at offset 16
        uint16_t d_h, dmin_h;
        memcpy(&d_h,    blk + 80, 2);
        memcpy(&dmin_h, blk + 82, 2);
        float d    = fp16_to_fp32(d_h);
        float dmin = fp16_to_fp32(dmin_h);

        float* y = dst + static_cast<size_t>(b) * QK;
        const uint8_t* q = qs;
        int is = 0;
        for (int n_ = 0; n_ < QK; n_ += 128) {
            int shift = 0;
            for (int j = 0; j < 4; j++) {
                uint8_t sc0 = sc[is++];
                float dl = d * (sc0 & 0xF), ml = dmin * (sc0 >> 4);
                for (int l = 0; l < 16; l++) *y++ = dl * ((q[l]    >> shift) & 3) - ml;
                uint8_t sc1 = sc[is++];
                dl = d * (sc1 & 0xF); ml = dmin * (sc1 >> 4);
                for (int l = 0; l < 16; l++) *y++ = dl * ((q[l+16] >> shift) & 3) - ml;
                shift += 2;
                if (shift == 8) { shift = 0; q += 32; }
            }
        }
    }
}

// Q3_K: 3-bit quants, block = hmask(32)+qs(64)+scales(12)+d_f16(2) = 110 bytes
// Scales are 16 × 6-bit values packed into 12 bytes with a specific bit layout.
inline void dequantize_q3_k(const void* src, float* dst, int64_t n) {
    const size_t block_bytes = 110;
    const int    QK = 256;
    int64_t nb = n / QK;
    const uint8_t* data = static_cast<const uint8_t*>(src);

    for (int64_t b = 0; b < nb; b++) {
        const uint8_t* blk  = data + b * block_bytes;
        const uint8_t* hm   = blk;        // hmask:  32 bytes at offset 0
        const uint8_t* qs   = blk + 32;   // quants: 64 bytes at offset 32
        const uint8_t* sc   = blk + 96;   // scales: 12 bytes at offset 96
        uint16_t d_h;
        memcpy(&d_h, blk + 108, 2);
        float d = fp16_to_fp32(d_h);

        // Unpack 16 × 6-bit signed scales from 12 bytes.
        // Packing (from ggml-quants reference):
        //   sc[0..3]  → bits 0-1 of scales[0,4,8,12]  and  bits 2-3 of scales[0,4,8,12]
        // Use the standard ggml extraction pattern:
        const uint32_t kmask1 = 0x03030303u;
        uint32_t tmp[3];
        memcpy(tmp, sc, 12);
        int8_t scales_i8[16];
        {
            uint32_t a0 = ((tmp[0]     ) & kmask1) | (((tmp[2]     ) & kmask1) << 4);
            uint32_t a1 = (((tmp[0]>>2)) & kmask1) | (((tmp[2]>>2) ) & kmask1) << 4;
            uint32_t a2 = ((tmp[1]     ) & kmask1) | (((tmp[2]>>4) ) & kmask1) << 4;
            uint32_t a3 = (((tmp[1]>>2)) & kmask1) | (((tmp[2]>>6) ) & kmask1) << 4;
            // subtract 32 from each byte
            uint32_t sub = 0x20202020u;
            a0 -= sub; a1 -= sub; a2 -= sub; a3 -= sub;
            memcpy(scales_i8 +  0, &a0, 4);
            memcpy(scales_i8 +  4, &a1, 4);
            memcpy(scales_i8 +  8, &a2, 4);
            memcpy(scales_i8 + 12, &a3, 4);
        }

        float* y = dst + static_cast<size_t>(b) * QK;
        const uint8_t* q = qs;
        uint8_t m = 1;
        for (int n_ = 0; n_ < QK; n_ += 128) {
            int sc_off = (n_ == 0) ? 0 : 8;
            int shift = 0;
            for (int j = 0; j < 4; j++) {
                float dl0 = d * scales_i8[sc_off + j*2 + 0];
                float dl1 = d * scales_i8[sc_off + j*2 + 1];
                int base = n_ + j * 32;
                for (int l = 0; l < 16; l++)
                    y[base + l]      = dl0 * (static_cast<int>((q[l]    >> shift) & 3) - (hm[l]    & m ? 0 : 4));
                for (int l = 0; l < 16; l++)
                    y[base + 16 + l] = dl1 * (static_cast<int>((q[l+16] >> shift) & 3) - (hm[l+16] & m ? 0 : 4));
                shift += 2;
                if (shift == 8) { shift = 0; q += 32; }
                m <<= 1;
            }
        }
    }
}

// Q4_K: 4-bit quants, block = d_f16(2)+dmin_f16(2)+scales(12)+qs(128) = 144 bytes
inline void dequantize_q4_k(const void* src, float* dst, int64_t n) {
    const size_t block_bytes = 144;
    const int    QK = 256;
    int64_t nb = n / QK;
    const uint8_t* data = static_cast<const uint8_t*>(src);

    for (int64_t b = 0; b < nb; b++) {
        const uint8_t* blk = data + b * block_bytes;
        uint16_t d_h, dmin_h;
        memcpy(&d_h,    blk,     2);
        memcpy(&dmin_h, blk + 2, 2);
        float d    = fp16_to_fp32(d_h);
        float dmin = fp16_to_fp32(dmin_h);
        const uint8_t* scales = blk + 4;   // 12 bytes
        const uint8_t* qs     = blk + 16;  // 128 bytes

        float* y = dst + static_cast<size_t>(b) * QK;
        int is = 0;
        for (int j = 0; j < QK; j += 64) {
            uint8_t sc, m;
            get_scale_min_k4(is++, scales, sc, m);
            float d1 = d * sc, m1 = dmin * m;
            get_scale_min_k4(is++, scales, sc, m);
            float d2 = d * sc, m2 = dmin * m;
            const uint8_t* q = qs + (j >> 1);  // 32 bytes per 64-element group
            for (int l = 0; l < 32; l++) y[j + l]      = d1 * (q[l] & 0xF) - m1;
            for (int l = 0; l < 32; l++) y[j + l + 32] = d2 * (q[l] >>  4) - m2;
        }
    }
}

// Q5_K: 5-bit quants, block = d_f16(2)+dmin_f16(2)+scales(12)+qh(32)+qs(128) = 176 bytes
inline void dequantize_q5_k(const void* src, float* dst, int64_t n) {
    const size_t block_bytes = 176;
    const int    QK = 256;
    int64_t nb = n / QK;
    const uint8_t* data = static_cast<const uint8_t*>(src);

    for (int64_t b = 0; b < nb; b++) {
        const uint8_t* blk = data + b * block_bytes;
        uint16_t d_h, dmin_h;
        memcpy(&d_h,    blk,     2);
        memcpy(&dmin_h, blk + 2, 2);
        float d    = fp16_to_fp32(d_h);
        float dmin = fp16_to_fp32(dmin_h);
        const uint8_t* scales = blk + 4;   // 12 bytes
        const uint8_t* qh     = blk + 16;  // 32 bytes (1 high bit per element)
        const uint8_t* ql     = blk + 48;  // 128 bytes (4 low bits per element)

        float* y = dst + static_cast<size_t>(b) * QK;
        int is = 0;
        uint8_t u1 = 1, u2 = 2;
        for (int j = 0; j < QK; j += 64) {
            uint8_t sc, m;
            get_scale_min_k4(is++, scales, sc, m);
            float d1 = d * sc, m1 = dmin * m;
            get_scale_min_k4(is++, scales, sc, m);
            float d2 = d * sc, m2 = dmin * m;
            const uint8_t* q = ql + (j >> 1);
            for (int l = 0; l < 32; l++) {
                y[j + l]      = d1 * ((q[l] & 0xF) + (qh[l] & u1 ? 16 : 0)) - m1;
                y[j + l + 32] = d2 * ((q[l] >>  4) + (qh[l] & u2 ? 16 : 0)) - m2;
            }
            u1 <<= 2; u2 <<= 2;
        }
    }
}

// Q6_K: 6-bit quants, block = ql(128)+qh(64)+scales_i8(16)+d_f16(2) = 210 bytes
inline void dequantize_q6_k(const void* src, float* dst, int64_t n) {
    const size_t block_bytes = 210;
    const int    QK = 256;
    int64_t nb = n / QK;
    const uint8_t* data = static_cast<const uint8_t*>(src);

    for (int64_t b = 0; b < nb; b++) {
        const uint8_t* blk = data + b * block_bytes;
        const uint8_t* ql  = blk;        // 128 bytes: lower 4 bits
        const uint8_t* qh  = blk + 128;  //  64 bytes: upper 2 bits
        const int8_t*  sc  = reinterpret_cast<const int8_t*>(blk + 192); // 16 bytes
        uint16_t d_h;
        memcpy(&d_h, blk + 208, 2);
        float d = fp16_to_fp32(d_h);

        float* y = dst + static_cast<size_t>(b) * QK;
        for (int n_ = 0; n_ < QK; n_ += 128) {
            const uint8_t* ql_ = ql + (n_ >> 1);
            const uint8_t* qh_ = qh + (n_ >> 2);
            const int8_t*  sc_ = sc + (n_ >> 4);
            float*          y_ = y  + n_;
            for (int l = 0; l < 32; l++) {
                int is = l >> 4;
                int8_t q1 = static_cast<int8_t>((ql_[l]      & 0xF) | (((qh_[l] >> 0) & 3) << 4)) - 32;
                int8_t q2 = static_cast<int8_t>((ql_[l + 32] & 0xF) | (((qh_[l] >> 2) & 3) << 4)) - 32;
                int8_t q3 = static_cast<int8_t>((ql_[l]      >>  4) | (((qh_[l] >> 4) & 3) << 4)) - 32;
                int8_t q4 = static_cast<int8_t>((ql_[l + 32] >>  4) | (((qh_[l] >> 6) & 3) << 4)) - 32;
                y_[l +  0] = d * sc_[is + 0] * q1;
                y_[l + 32] = d * sc_[is + 2] * q2;
                y_[l + 64] = d * sc_[is + 4] * q3;
                y_[l + 96] = d * sc_[is + 6] * q4;
            }
        }
    }
}

// Convert FP8 E4M3FN array to F32
inline void dequantize_f8_e4m3(const void* src, float* dst, int64_t n) {
    const uint8_t* data = static_cast<const uint8_t*>(src);
    for (int64_t i = 0; i < n; i++) {
        dst[i] = fp8_e4m3_to_fp32(data[i]);
    }
}

// Convert FP8 E5M2 array to F32
inline void dequantize_f8_e5m2(const void* src, float* dst, int64_t n) {
    const uint8_t* data = static_cast<const uint8_t*>(src);
    for (int64_t i = 0; i < n; i++) {
        dst[i] = fp8_e5m2_to_fp32(data[i]);
    }
}

// Dequantize any supported type to F32
inline void dequantize(const void* src, float* dst, int64_t n, GGMLType type) {
    switch (type) {
        case GGML_TYPE_F32:
            memcpy(dst, src, n * sizeof(float));
            break;
        case GGML_TYPE_F16:
            dequantize_f16(src, dst, n);
            break;
        case GGML_TYPE_BF16:
            dequantize_bf16(src, dst, n);
            break;
        case GGML_TYPE_Q4_0:
            dequantize_q4_0(src, dst, n);
            break;
        case GGML_TYPE_Q4_1:
            dequantize_q4_1(src, dst, n);
            break;
        case GGML_TYPE_Q5_0:
            dequantize_q5_0(src, dst, n);
            break;
        case GGML_TYPE_Q5_1:
            dequantize_q5_1(src, dst, n);
            break;
        case GGML_TYPE_Q8_0:
            dequantize_q8_0(src, dst, n);
            break;
        case GGML_TYPE_Q2_K:
            dequantize_q2_k(src, dst, n);
            break;
        case GGML_TYPE_Q3_K:
            dequantize_q3_k(src, dst, n);
            break;
        case GGML_TYPE_Q4_K:
            dequantize_q4_k(src, dst, n);
            break;
        case GGML_TYPE_Q5_K:
            dequantize_q5_k(src, dst, n);
            break;
        case GGML_TYPE_Q6_K:
            dequantize_q6_k(src, dst, n);
            break;
        case GGML_TYPE_F8_E4M3:
            dequantize_f8_e4m3(src, dst, n);
            break;
        case GGML_TYPE_F8_E5M2:
            dequantize_f8_e5m2(src, dst, n);
            break;
        default:
            // Zero dst explicitly. Leaving it untouched meant callers that pass a
            // value-initialized buffer silently got a zero weight matrix, i.e. a
            // model that still produces plausible text with those tensors deleted.
            fprintf(stderr, "Error: unsupported quantization type %s for dequantization\n",
                    ggml_type_name(type));
            memset(dst, 0, static_cast<size_t>(n) * sizeof(float));
            break;
    }
}

// ---- Lightweight quantized weight handle ----

// Holds a raw (potentially quantized) weight tensor.  For Q4_0 and Q8_0 the
// data pointer points directly into the GGUF file's owned_data buffer, so no
// extra allocation or dequantization is needed at load time.  For F32 the
// pointer may also point into the file buffer.  F16 is converted to F32 at
// load time (stored in weight_storage) because no fused F16 matmul is
// provided.
struct QuantWeight {
    const void* data = nullptr;
    GGMLType type = GGML_TYPE_F32;
    bool valid() const { return data != nullptr; }
};

// ---- Backend selection ----

enum class Backend {
    CPU,
    CUDA,
    SYCL,
    VULKAN,
};

inline const char* backend_name(Backend b) {
    switch (b) {
        case Backend::CPU: return "CPU";
        case Backend::CUDA: return "CUDA";
        case Backend::SYCL: return "SYCL";
        case Backend::VULKAN: return "Vulkan";
    }
    return "unknown";
}

#if defined(LLM_USE_SYCL) || defined(LLM_USE_CUDA) || defined(LLM_USE_VULKAN)
#include "sycl_kernels.hpp"
#endif

// ---- CPU math operations ----

// Matrix multiply: out[M x N] = a[M x K] * b[K x N]
inline void cpu_matmul(float* out, const float* a, const float* b, int M, int N, int K) {
    #ifdef LLM_USE_OPENMP
    #pragma omp parallel for collapse(2)
    #endif
    for (int i = 0; i < M; i++) {
        for (int j = 0; j < N; j++) {
            float sum = 0.0f;
            for (int k = 0; k < K; k++) {
                sum += a[i * K + k] * b[k * N + j];
            }
            out[i * N + j] = sum;
        }
    }
}

// Optimized vector-matrix multiply: out[N] = x[K] * w[K x N]
// (single token inference path, w stored as [N x K] transposed)
inline void cpu_matmul_transposed(float* out, const float* x, const float* w, int N, int K) {
    #ifdef LLM_USE_OPENMP
    #pragma omp parallel for
    #endif
    for (int i = 0; i < N; i++) {
        const float* row = w + static_cast<size_t>(i) * K;
        float sum = 0.0f;
#ifdef SWLLM_AVX2
        __m256 a0 = _mm256_setzero_ps(), a1 = a0, a2 = a0, a3 = a0;
        int k = 0;
        for (; k + 32 <= K; k += 32) {
            a0 = _mm256_fmadd_ps(_mm256_loadu_ps(row + k),      _mm256_loadu_ps(x + k), a0);
            a1 = _mm256_fmadd_ps(_mm256_loadu_ps(row + k + 8),  _mm256_loadu_ps(x + k + 8), a1);
            a2 = _mm256_fmadd_ps(_mm256_loadu_ps(row + k + 16), _mm256_loadu_ps(x + k + 16), a2);
            a3 = _mm256_fmadd_ps(_mm256_loadu_ps(row + k + 24), _mm256_loadu_ps(x + k + 24), a3);
        }
        sum = sw_hsum256(_mm256_add_ps(_mm256_add_ps(a0, a1),
                                       _mm256_add_ps(a2, a3)));
        for (; k < K; k++) sum += row[k] * x[k];
#else
        float s0 = 0, s1 = 0, s2 = 0, s3 = 0;
        int k = 0;
        for (; k + 4 <= K; k += 4) {
            s0 += row[k] * x[k];         s1 += row[k + 1] * x[k + 1];
            s2 += row[k + 2] * x[k + 2]; s3 += row[k + 3] * x[k + 3];
        }
        for (; k < K; k++) s0 += row[k] * x[k];
        sum = (s0 + s1) + (s2 + s3);
#endif
        out[i] = sum;
    }
}


// Fused Q8_0 dequantize + transposed matmul: out[N] = x[K] · W[N×K]
// W is in Q8_0 format: for every 32-element block, 2 bytes f16 scale then 32
// int8 values (34 bytes total per block).  Weights are never expanded to F32
// in memory — each scale+value pair is consumed once, keeping weight traffic
// at ~1 byte/element instead of 4 bytes/element.
// The scale is hoisted out of the inner accumulation: the 32 products
// x[j]*vals[j] are summed as floats first, then multiplied by the block
// scale once, reducing multiply count from 2×32 to 32+1 per block.
inline void cpu_matmul_transposed_q8_0(float* out, const float* x,
                                       const void* w, int N, int K) {
    const int bytes_per_block = 34; // 2-byte f16 scale + 32 int8 values
    const int blocks_per_row = K / 32;
    const uint8_t* wptr = static_cast<const uint8_t*>(w);
    #ifdef LLM_USE_OPENMP
    #pragma omp parallel for
    #endif
    for (int i = 0; i < N; i++) {
        float sum = 0.0f;
        const uint8_t* row = wptr +
            static_cast<size_t>(i) * blocks_per_row * bytes_per_block;
        for (int b = 0; b < blocks_per_row; b++) {
            uint16_t scale_h;
            memcpy(&scale_h, row, 2);
            const float scale = fp16_to_fp32(scale_h);
            const int8_t* vals = reinterpret_cast<const int8_t*>(row + 2);
            const float* xb = x + static_cast<size_t>(b) * 32;
            // Unscaled block dot first, scale applied once: 33 multiplies per
            // block instead of 64.
            float block_sum;
#ifdef SWLLM_AVX2
            __m256 a0 = _mm256_setzero_ps(), a1 = a0, a2 = a0, a3 = a0;
            a0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(
                     _mm_loadl_epi64((const __m128i*)(vals)))),
                     _mm256_loadu_ps(xb), a0);
            a1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(
                     _mm_loadl_epi64((const __m128i*)(vals + 8)))),
                     _mm256_loadu_ps(xb + 8), a1);
            a2 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(
                     _mm_loadl_epi64((const __m128i*)(vals + 16)))),
                     _mm256_loadu_ps(xb + 16), a2);
            a3 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(
                     _mm_loadl_epi64((const __m128i*)(vals + 24)))),
                     _mm256_loadu_ps(xb + 24), a3);
            block_sum = sw_hsum256(_mm256_add_ps(_mm256_add_ps(a0, a1),
                                                 _mm256_add_ps(a2, a3)));
#else
            float s0 = 0, s1 = 0, s2 = 0, s3 = 0;
            for (int j = 0; j < 32; j += 4) {
                s0 += xb[j]     * static_cast<float>(vals[j]);
                s1 += xb[j + 1] * static_cast<float>(vals[j + 1]);
                s2 += xb[j + 2] * static_cast<float>(vals[j + 2]);
                s3 += xb[j + 3] * static_cast<float>(vals[j + 3]);
            }
            block_sum = (s0 + s1) + (s2 + s3);
#endif
            sum += block_sum * scale;
            row += bytes_per_block;
        }
        out[i] = sum;
    }
}


// Fused Q4_0 dequantize + transposed matmul: out[N] = x[K] · W[N×K]
// W is in Q4_0 format: for every 32-element block, 2 bytes f16 scale then 16
// nibble bytes (18 bytes total per block).
// The scale is hoisted out of the inner accumulation: the 32 unscaled
// products are summed first, then multiplied by the block scale once,
// reducing multiply count from 64 to 33 per block.
inline void cpu_matmul_transposed_q4_0(float* out, const float* x,
                                       const void* w, int N, int K) {
    const int bytes_per_block = 18; // 2-byte f16 scale + 16 nibble bytes
    const int blocks_per_row = K / 32;
    const uint8_t* wptr = static_cast<const uint8_t*>(w);
    #ifdef LLM_USE_OPENMP
    #pragma omp parallel for
    #endif
    for (int i = 0; i < N; i++) {
        float sum = 0.0f;
        const uint8_t* row = wptr +
            static_cast<size_t>(i) * blocks_per_row * bytes_per_block;
        for (int b = 0; b < blocks_per_row; b++) {
            uint16_t scale_h;
            memcpy(&scale_h, row, 2);
            float scale = fp16_to_fp32(scale_h);
            const uint8_t* nibbles = row + 2;
            const float* xb = x + b * 32;
            // Accumulate the unscaled block dot product first, then apply
            // the block scale once — reduces multiplications from 64 to 33.
            float block_sum = 0.0f;
            for (int j = 0; j < 16; j++) {
                uint8_t byte = nibbles[j];
                // Q4_0 stores 4-bit unsigned values in range [0,15], offset by
                // 8 so that the represented range is [-8, 7].
                block_sum += xb[j]      * static_cast<float>(static_cast<int>(byte & 0x0F) - 8);
                block_sum += xb[j + 16] * static_cast<float>(static_cast<int>(byte >> 4)  - 8);
            }
            sum += block_sum * scale;
            row += bytes_per_block;
        }
        out[i] = sum;
    }
}

// Fused Q5_0 dequantize + transposed matmul: out[N] = x[K] · W[N×K]
// W is in Q5_0 format: 32-element blocks, each block = d_f16(2)+qh(4)+qs(16) = 22 bytes.
// Each element is a 5-bit unsigned integer (4-bit nibble + 1 high bit) offset by 16.
// The fused kernel avoids materializing an N×K F32 temp buffer.
inline void cpu_matmul_transposed_q5_0(float* out, const float* x,
                                       const void* w, int N, int K) {
    const int bytes_per_block = 22; // 2-byte f16 scale + 4 high-bit bytes + 16 nibble bytes
    const int blocks_per_row = K / 32;
    const uint8_t* wptr = static_cast<const uint8_t*>(w);
    #ifdef LLM_USE_OPENMP
    #pragma omp parallel for
    #endif
    for (int i = 0; i < N; i++) {
        float sum = 0.0f;
        const uint8_t* row = wptr +
            static_cast<size_t>(i) * blocks_per_row * bytes_per_block;
        for (int b = 0; b < blocks_per_row; b++) {
            uint16_t scale_h;
            memcpy(&scale_h, row, 2);
            float scale = fp16_to_fp32(scale_h);
            uint32_t qh;
            memcpy(&qh, row + 2, 4);
            const uint8_t* qs = row + 6;
            const float* xb = x + b * 32;
            float block_sum = 0.0f;
            for (int j = 0; j < 16; j++) {
                uint8_t byte = qs[j];
                int x0 = (byte & 0x0F) | (((qh >> j)        & 1) << 4);
                int x1 = (byte >> 4)    | (((qh >> (j + 16)) & 1) << 4);
                block_sum += xb[j]      * static_cast<float>(x0 - 16);
                block_sum += xb[j + 16] * static_cast<float>(x1 - 16);
            }
            sum += block_sum * scale;
            row += bytes_per_block;
        }
        out[i] = sum;
    }
}

// Fused F16 dequantize + transposed matmul: out[N] = x[K] · W[N×K]
// W is stored as 2 bytes per element in F16 format (no block structure).
// Direct computation: each F16 value is converted to F32 inline during the dot
// product, keeping weight traffic at 2 bytes/element instead of 4 bytes/element
// and avoiding materialization of a full F32 weight buffer.
inline void cpu_matmul_transposed_f16(float* out, const float* x,
                                      const void* w, int N, int K) {
    const uint16_t* wptr = static_cast<const uint16_t*>(w);
    #ifdef LLM_USE_OPENMP
    #pragma omp parallel for
    #endif
    for (int i = 0; i < N; i++) {
        const uint16_t* row = wptr + static_cast<size_t>(i) * K;
        float sum = 0.0f;
#if defined(SWLLM_AVX2) && defined(__F16C__)
        __m256 a0 = _mm256_setzero_ps(), a1 = a0, a2 = a0, a3 = a0;
        int k = 0;
        for (; k + 32 <= K; k += 32) {
            a0 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(row + k))),
                                 _mm256_loadu_ps(x + k), a0);
            a1 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(row + k + 8))),
                                 _mm256_loadu_ps(x + k + 8), a1);
            a2 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(row + k + 16))),
                                 _mm256_loadu_ps(x + k + 16), a2);
            a3 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(row + k + 24))),
                                 _mm256_loadu_ps(x + k + 24), a3);
        }
        sum = sw_hsum256(_mm256_add_ps(_mm256_add_ps(a0, a1),
                                       _mm256_add_ps(a2, a3)));
        for (; k < K; k++) sum += fp16_to_fp32(row[k]) * x[k];
#else
        float s0 = 0, s1 = 0, s2 = 0, s3 = 0;
        int k = 0;
        for (; k + 4 <= K; k += 4) {
            s0 += fp16_to_fp32(row[k])     * x[k];
            s1 += fp16_to_fp32(row[k + 1]) * x[k + 1];
            s2 += fp16_to_fp32(row[k + 2]) * x[k + 2];
            s3 += fp16_to_fp32(row[k + 3]) * x[k + 3];
        }
        for (; k < K; k++) s0 += fp16_to_fp32(row[k]) * x[k];
        sum = (s0 + s1) + (s2 + s3);
#endif
        out[i] = sum;
    }
}


// Fused BF16 dequantize + transposed matmul: out[N] = x[K] · W[N×K]
// W is stored as 2 bytes per element in BFloat16 format (no block structure).
// Direct computation: each BF16 value is converted to F32 inline during the dot
// product, keeping weight traffic at 2 bytes/element instead of 4 bytes/element
// and avoiding materialization of a full F32 weight buffer.
inline void cpu_matmul_transposed_bf16(float* out, const float* x,
                                       const void* w, int N, int K) {
    const uint16_t* wptr = static_cast<const uint16_t*>(w);
    #ifdef LLM_USE_OPENMP
    #pragma omp parallel for
    #endif
    for (int i = 0; i < N; i++) {
        const uint16_t* row = wptr + static_cast<size_t>(i) * K;
        float sum = 0.0f;
#ifdef SWLLM_AVX2
        __m256 a0 = _mm256_setzero_ps(), a1 = a0, a2 = a0, a3 = a0;
        int k = 0;
        for (; k + 32 <= K; k += 32) {
            // bf16 -> f32 is a 16-bit left shift of the zero-extended half.
            a0 = _mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_slli_epi32(
                     _mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*)(row + k))), 16)),
                     _mm256_loadu_ps(x + k), a0);
            a1 = _mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_slli_epi32(
                     _mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*)(row + k + 8))), 16)),
                     _mm256_loadu_ps(x + k + 8), a1);
            a2 = _mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_slli_epi32(
                     _mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*)(row + k + 16))), 16)),
                     _mm256_loadu_ps(x + k + 16), a2);
            a3 = _mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_slli_epi32(
                     _mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*)(row + k + 24))), 16)),
                     _mm256_loadu_ps(x + k + 24), a3);
        }
        sum = sw_hsum256(_mm256_add_ps(_mm256_add_ps(a0, a1),
                                       _mm256_add_ps(a2, a3)));
        for (; k < K; k++)
            sum += bf16_to_fp32(row[k]) * x[k];
#else
        float s0 = 0, s1 = 0, s2 = 0, s3 = 0;
        int k = 0;
        for (; k + 4 <= K; k += 4) {
            s0 += bf16_to_fp32(row[k])     * x[k];
            s1 += bf16_to_fp32(row[k + 1]) * x[k + 1];
            s2 += bf16_to_fp32(row[k + 2]) * x[k + 2];
            s3 += bf16_to_fp32(row[k + 3]) * x[k + 3];
        }
        for (; k < K; k++) s0 += bf16_to_fp32(row[k]) * x[k];
        sum = (s0 + s1) + (s2 + s3);
#endif
        out[i] = sum;
    }
}


// Fused FP8 E4M3FN dequantize + transposed matmul: out[N] = x[K] · W[N×K]
// W is stored as 1 byte per element in FP8 E4M3FN format (no block structure).
// Direct computation: each FP8 value is converted to F32 inline during the dot
// product, keeping weight traffic at 1 byte/element instead of 4 bytes/element
// and avoiding materialization of a full F32 weight buffer.
inline void cpu_matmul_transposed_f8_e4m3(float* out, const float* x,
                                           const void* w, int N, int K) {
    const uint8_t* wptr = static_cast<const uint8_t*>(w);
    #ifdef LLM_USE_OPENMP
    #pragma omp parallel for
    #endif
    for (int i = 0; i < N; i++) {
        float sum = 0.0f;
        const uint8_t* row = wptr + static_cast<size_t>(i) * K;
        for (int k = 0; k < K; k++) {
            sum += x[k] * fp8_e4m3_to_fp32(row[k]);
        }
        out[i] = sum;
    }
}

// Fused FP8 E5M2 dequantize + transposed matmul: out[N] = x[K] · W[N×K]
// W is stored as 1 byte per element in FP8 E5M2 format (no block structure).
// Direct computation: each FP8 value is converted to F32 inline during the dot
// product, keeping weight traffic at 1 byte/element instead of 4 bytes/element.
inline void cpu_matmul_transposed_f8_e5m2(float* out, const float* x,
                                           const void* w, int N, int K) {
    const uint8_t* wptr = static_cast<const uint8_t*>(w);
    #ifdef LLM_USE_OPENMP
    #pragma omp parallel for
    #endif
    for (int i = 0; i < N; i++) {
        float sum = 0.0f;
        const uint8_t* row = wptr + static_cast<size_t>(i) * K;
        for (int k = 0; k < K; k++) {
            sum += x[k] * fp8_e5m2_to_fp32(row[k]);
        }
        out[i] = sum;
    }
}

// Fused Q6_K dequantize + transposed matmul: out[N] = x[K] · W[N×K]
// W is in Q6_K format: 256-element blocks, each block = ql(128)+qh(64)+scales_i8(16)+d_f16(2) = 210 bytes.
// Each element is a 6-bit signed integer (offset by 32) multiplied by a per-16-element
// signed scale and a global block scale d.
// The fused kernel avoids materializing an N×K F32 temp buffer.
inline void cpu_matmul_transposed_q6_k(float* out, const float* x,
                                        const void* w, int N, int K) {
    const size_t block_bytes = 210;
    const int QK = 256;
    const int blocks_per_row = K / QK;
    const uint8_t* wptr = static_cast<const uint8_t*>(w);
    // Q6_K stores a 6-bit magnitude biased by 32 and scaled per 16 elements:
    //   value = d * sc * (raw - 32)
    // The -32 is folded into the lane unpack below, so each 16-element sub-block
    // contributes d * sc * sum((raw-32) * x) with no separate row-independent term
    // (contrast Q4_K/Q5_K, whose minimum is a distinct per-32-element field).
    #ifdef LLM_USE_OPENMP
    #pragma omp parallel for
    #endif
    for (int i = 0; i < N; i++) {
        float sum = 0.0f;
        const uint8_t* row = wptr + static_cast<size_t>(i) * blocks_per_row * block_bytes;
        for (int b = 0; b < blocks_per_row; b++) {
            const uint8_t* blk = row + static_cast<size_t>(b) * block_bytes;
            const uint8_t* ql  = blk;
            const uint8_t* qh  = blk + 128;
            const int8_t*  sc  = reinterpret_cast<const int8_t*>(blk + 192);
            uint16_t d_h;
            memcpy(&d_h, blk + 208, 2);
            const float d = fp16_to_fp32(d_h);
            const float* xb = x + static_cast<size_t>(b) * QK;
            for (int n_ = 0; n_ < QK; n_ += 128) {
                const uint8_t* ql_ = ql + (n_ >> 1);
                const uint8_t* qh_ = qh + (n_ >> 2);
                const int8_t*  sc_ = sc + (n_ >> 4);
                const float*   xn  = xb + n_;
                // Four interleaved streams cover the 128 elements; stream s and
                // half is address sub-block k = 2*s + is (16 elements each), which
                // is exactly the granularity sc_ and xg are indexed at.
                for (int s = 0; s < 4; s++) {
                    const uint8_t* qlp = ql_ + ((s & 1) ? 32 : 0);
                    const int hshift = 2 * s;
                    const bool high = (s >= 2);
                    for (int is = 0; is < 2; is++) {
                        const int l0 = is * 16;
                        const int xo = s * 32 + l0;
                        float dot;
#ifdef SWLLM_AVX2
                        const __m256i m0F = _mm256_set1_epi32(0x0F);
                        const __m256i m3  = _mm256_set1_epi32(3);
                        const __m256i b32 = _mm256_set1_epi32(32);
                        const __m256i sh  = _mm256_set1_epi32(hshift);
                        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
                        for (int c = 0; c < 2; c++) {
                            const int l = l0 + c * 8;
                            __m256i qbv = _mm256_cvtepu8_epi32(
                                _mm_loadl_epi64((const __m128i*)(qlp + l)));
                            __m256i qhv = _mm256_cvtepu8_epi32(
                                _mm_loadl_epi64((const __m128i*)(qh_ + l)));
                            __m256i low4 = high ? _mm256_srli_epi32(qbv, 4)
                                                : _mm256_and_si256(qbv, m0F);
                            __m256i hi2 = _mm256_and_si256(
                                _mm256_srlv_epi32(qhv, sh), m3);
                            __m256i q6 = _mm256_sub_epi32(
                                _mm256_or_si256(low4, _mm256_slli_epi32(hi2, 4)), b32);
                            __m256 prod = _mm256_mul_ps(_mm256_cvtepi32_ps(q6),
                                                        _mm256_loadu_ps(xn + xo + c * 8));
                            if (c == 0) a0 = prod; else a1 = prod;
                        }
                        dot = sw_hsum256(_mm256_add_ps(a0, a1));
#else
                        float t0=0,t1=0,t2=0,t3=0;
                        for (int l = l0; l < l0 + 16; l += 4) {
                            const int xi = xo + (l - l0);
                            #define SW_Q6(L)                                                        \
                                ((static_cast<int>(high ? (qlp[L] >> 4) : (qlp[L] & 0xF))           \
                                  | ((static_cast<int>(qh_[L]) >> hshift) & 3) << 4) - 32)
                            t0 += SW_Q6(l+0) * xn[xi+0];
                            t1 += SW_Q6(l+1) * xn[xi+1];
                            t2 += SW_Q6(l+2) * xn[xi+2];
                            t3 += SW_Q6(l+3) * xn[xi+3];
                            #undef SW_Q6
                        }
                        dot = (t0 + t1) + (t2 + t3);
#endif
                        const int k = 2 * s + is;
                        sum += d * sc_[k] * dot;
                    }
                }
            }
        }
        out[i] = sum;
    }
}


// Fused Q4_K dequantize + transposed matmul: out[N] = x[K] · W[N×K]
// W is in Q4_K format: 256-element blocks, each block = d_f16(2)+dmin_f16(2)+scales(12)+qs(128) = 144 bytes.
// Each element is a 4-bit unsigned integer multiplied by a per-64-element scale and offset by
// a per-64-element minimum.
// The fused kernel avoids materializing an N×K F32 temp buffer.
inline void cpu_matmul_transposed_q4_k(float* out, const float* x,
                                        const void* w, int N, int K) {
    const size_t block_bytes = 144;
    const int QK = 256;
    const int blocks_per_row = K / QK;
    const uint8_t* wptr = static_cast<const uint8_t*>(w);
    // Per-32-element sums of x, computed once for all N rows (see sw_xsum32).
    const int ngroups = K / 32;
    std::vector<float> xsum(static_cast<size_t>(ngroups) > 0 ? ngroups : 1);
    if (ngroups > 0) sw_xsum32(x, xsum.data(), ngroups);
    #ifdef LLM_USE_OPENMP
    #pragma omp parallel for
    #endif
    for (int i = 0; i < N; i++) {
        float sum = 0.0f;
        const uint8_t* row = wptr + static_cast<size_t>(i) * blocks_per_row * block_bytes;
        for (int b = 0; b < blocks_per_row; b++) {
            const uint8_t* blk = row + static_cast<size_t>(b) * block_bytes;
            uint16_t d_h, dmin_h;
            memcpy(&d_h,    blk,     2);
            memcpy(&dmin_h, blk + 2, 2);
            const float d    = fp16_to_fp32(d_h);
            const float dmin = fp16_to_fp32(dmin_h);
            const uint8_t* scales = blk + 4;
            const uint8_t* qs     = blk + 16;
            const float* xb = x + static_cast<size_t>(b) * QK;
            const float* xg = xsum.data() + static_cast<size_t>(b) * 8;
            int is = 0;
            for (int j = 0; j < QK; j += 64) {
                uint8_t sc0, m0, sc1, m1;
                get_scale_min_k4(is++, scales, sc0, m0);
                get_scale_min_k4(is++, scales, sc1, m1);
                const uint8_t* q = qs + (j >> 1);   // 32 bytes per 64-element group
                const float* xl = xb + j;           // low nibbles
                const float* xh = xb + j + 32;      // high nibbles
                float dotl, doth;
#ifdef SWLLM_AVX2
                // 32 bytes -> 4 chunks of 8; each byte yields one low-nibble and
                // one high-nibble element, so both dots are built in one pass.
                const __m256i m0F = _mm256_set1_epi32(0x0F);
                __m256 l0 = _mm256_setzero_ps(), l1 = l0, l2 = l0, l3 = l0;
                __m256 h0 = _mm256_setzero_ps(), h1 = h0, h2 = h0, h3 = h0;
                __m256i v;
                v = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)(q)));
                l0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_and_si256(v, m0F)),
                                     _mm256_loadu_ps(xl), l0);
                h0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_srli_epi32(v, 4)),
                                     _mm256_loadu_ps(xh), h0);
                v = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)(q + 8)));
                l1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_and_si256(v, m0F)),
                                     _mm256_loadu_ps(xl + 8), l1);
                h1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_srli_epi32(v, 4)),
                                     _mm256_loadu_ps(xh + 8), h1);
                v = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)(q + 16)));
                l2 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_and_si256(v, m0F)),
                                     _mm256_loadu_ps(xl + 16), l2);
                h2 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_srli_epi32(v, 4)),
                                     _mm256_loadu_ps(xh + 16), h2);
                v = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)(q + 24)));
                l3 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_and_si256(v, m0F)),
                                     _mm256_loadu_ps(xl + 24), l3);
                h3 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_srli_epi32(v, 4)),
                                     _mm256_loadu_ps(xh + 24), h3);
                dotl = sw_hsum256(_mm256_add_ps(_mm256_add_ps(l0, l1),
                                                _mm256_add_ps(l2, l3)));
                doth = sw_hsum256(_mm256_add_ps(_mm256_add_ps(h0, h1),
                                                _mm256_add_ps(h2, h3)));
#else
                dotl = 0.0f; doth = 0.0f;
                float a0=0,a1=0,a2=0,a3=0, c0=0,c1=0,c2=0,c3=0;
                for (int l = 0; l < 32; l += 4) {
                    a0 += (q[l+0] & 0xF) * xl[l+0]; c0 += (q[l+0] >> 4) * xh[l+0];
                    a1 += (q[l+1] & 0xF) * xl[l+1]; c1 += (q[l+1] >> 4) * xh[l+1];
                    a2 += (q[l+2] & 0xF) * xl[l+2]; c2 += (q[l+2] >> 4) * xh[l+2];
                    a3 += (q[l+3] & 0xF) * xl[l+3]; c3 += (q[l+3] >> 4) * xh[l+3];
                }
                dotl = (a0 + a1) + (a2 + a3);
                doth = (c0 + c1) + (c2 + c3);
#endif
                const int g0 = j >> 5;
                sum += d * sc0 * dotl - dmin * m0 * xg[g0];
                sum += d * sc1 * doth - dmin * m1 * xg[g0 + 1];
            }
        }
        out[i] = sum;
    }
}


// Fused Q5_K dequantize + transposed matmul: out[N] = x[K] · W[N×K]
// W is in Q5_K format: 256-element blocks, each block = d_f16(2)+dmin_f16(2)+scales(12)+qh(32)+qs(128) = 176 bytes.
// Each element is a 5-bit unsigned integer (4-bit nibble + 1 high bit) multiplied by a per-64-element
// scale and offset by a per-64-element minimum.
// The fused kernel avoids materializing an N×K F32 temp buffer.
inline void cpu_matmul_transposed_q5_k(float* out, const float* x,
                                        const void* w, int N, int K) {
    const size_t block_bytes = 176;
    const int QK = 256;
    const int blocks_per_row = K / QK;
    const uint8_t* wptr = static_cast<const uint8_t*>(w);
    #ifdef LLM_USE_OPENMP
    #pragma omp parallel for
    #endif
    for (int i = 0; i < N; i++) {
        float sum = 0.0f;
        const uint8_t* row = wptr + static_cast<size_t>(i) * blocks_per_row * block_bytes;
        for (int b = 0; b < blocks_per_row; b++) {
            const uint8_t* blk = row + b * block_bytes;
            uint16_t d_h, dmin_h;
            memcpy(&d_h,    blk,     2);
            memcpy(&dmin_h, blk + 2, 2);
            float d    = fp16_to_fp32(d_h);
            float dmin = fp16_to_fp32(dmin_h);
            const uint8_t* scales = blk + 4;
            const uint8_t* qh     = blk + 16;
            const uint8_t* ql     = blk + 48;
            const float* xb = x + b * QK;
            int is = 0;
            uint8_t u1 = 1, u2 = 2;
            for (int j = 0; j < QK; j += 64) {
                uint8_t sc, m;
                get_scale_min_k4(is++, scales, sc, m);
                float d1 = d * sc, m1 = dmin * m;
                get_scale_min_k4(is++, scales, sc, m);
                float d2 = d * sc, m2 = dmin * m;
                const uint8_t* q = ql + (j >> 1);
                const float* xj = xb + j;
                for (int l = 0; l < 32; l++) {
                    sum += (d1 * ((q[l] & 0xF) + (qh[l] & u1 ? 16 : 0)) - m1) * xj[l];
                    sum += (d2 * ((q[l] >>  4) + (qh[l] & u2 ? 16 : 0)) - m2) * xj[l + 32];
                }
                u1 <<= 2; u2 <<= 2;
            }
        }
        out[i] = sum;
    }
}

// Fused Q2_K dequantize + transposed matmul: out[N] = x[K] · W[N×K]
// W is in Q2_K format: 256-element blocks, each block = scales(16)+qs(64)+d_f16(2)+dmin_f16(2) = 84 bytes.
// Each element is a 2-bit unsigned integer (0-3) multiplied by a per-16-element scale and offset by
// a global block minimum.
// The fused kernel avoids materializing an N×K F32 temp buffer.
inline void cpu_matmul_transposed_q2_k(float* out, const float* x,
                                        const void* w, int N, int K) {
    const size_t block_bytes = 84;
    const int QK = 256;
    const int blocks_per_row = K / QK;
    const uint8_t* wptr = static_cast<const uint8_t*>(w);
    #ifdef LLM_USE_OPENMP
    #pragma omp parallel for
    #endif
    for (int i = 0; i < N; i++) {
        float sum = 0.0f;
        const uint8_t* row = wptr + static_cast<size_t>(i) * blocks_per_row * block_bytes;
        for (int b = 0; b < blocks_per_row; b++) {
            const uint8_t* blk = row + b * block_bytes;
            const uint8_t* sc  = blk;
            const uint8_t* qs  = blk + 16;
            uint16_t d_h, dmin_h;
            memcpy(&d_h,    blk + 80, 2);
            memcpy(&dmin_h, blk + 82, 2);
            float d    = fp16_to_fp32(d_h);
            float dmin = fp16_to_fp32(dmin_h);
            const float* xb = x + b * QK;
            const uint8_t* q = qs;
            int is = 0;
            for (int n_ = 0; n_ < QK; n_ += 128) {
                int shift = 0;
                for (int j = 0; j < 4; j++) {
                    uint8_t sc0 = sc[is++];
                    float dl = d * (sc0 & 0xF), ml = dmin * (sc0 >> 4);
                    for (int l = 0; l < 16; l++) {
                        int v = (q[l] >> shift) & 3;
                        sum += (dl * v - ml) * xb[n_ + l];
                    }
                    uint8_t sc1 = sc[is++];
                    dl = d * (sc1 & 0xF); ml = dmin * (sc1 >> 4);
                    for (int l = 0; l < 16; l++) {
                        int v = (q[l+16] >> shift) & 3;
                        sum += (dl * v - ml) * xb[n_ + l + 16];
                    }
                    shift += 2;
                    if (shift == 8) { shift = 0; q += 32; }
                }
            }
        }
        out[i] = sum;
    }
}

// Fused Q3_K dequantize + transposed matmul: out[N] = x[K] · W[N×K]
// W is in Q3_K format: 256-element blocks, each block = hmask(32)+qs(64)+scales(12)+d_f16(2) = 110 bytes.
// Each element is a 3-bit signed integer (offset by 4) multiplied by a per-16-element scale.
// The fused kernel avoids materializing an N×K F32 temp buffer.
inline void cpu_matmul_transposed_q3_k(float* out, const float* x,
                                        const void* w, int N, int K) {
    const size_t block_bytes = 110;
    const int QK = 256;
    const int blocks_per_row = K / QK;
    const uint8_t* wptr = static_cast<const uint8_t*>(w);
    #ifdef LLM_USE_OPENMP
    #pragma omp parallel for
    #endif
    for (int i = 0; i < N; i++) {
        float sum = 0.0f;
        const uint8_t* row = wptr + static_cast<size_t>(i) * blocks_per_row * block_bytes;
        for (int b = 0; b < blocks_per_row; b++) {
            const uint8_t* blk  = row + b * block_bytes;
            const uint8_t* hm   = blk;
            const uint8_t* qs   = blk + 32;
            const uint8_t* sc   = blk + 96;
            uint16_t d_h;
            memcpy(&d_h, blk + 108, 2);
            float d = fp16_to_fp32(d_h);
            const float* xb = x + b * QK;
            // Unpack 16 × 6-bit signed scales from 12 bytes
            const uint32_t kmask1 = 0x03030303u;
            uint32_t tmp[3];
            memcpy(tmp, sc, 12);
            int8_t scales_i8[16];
            {
                uint32_t a0 = ((tmp[0]     ) & kmask1) | (((tmp[2]     ) & kmask1) << 4);
                uint32_t a1 = (((tmp[0]>>2)) & kmask1) | (((tmp[2]>>2) ) & kmask1) << 4;
                uint32_t a2 = ((tmp[1]     ) & kmask1) | (((tmp[2]>>4) ) & kmask1) << 4;
                uint32_t a3 = (((tmp[1]>>2)) & kmask1) | (((tmp[2]>>6) ) & kmask1) << 4;
                uint32_t sub = 0x20202020u;
                a0 -= sub; a1 -= sub; a2 -= sub; a3 -= sub;
                memcpy(scales_i8 +  0, &a0, 4);
                memcpy(scales_i8 +  4, &a1, 4);
                memcpy(scales_i8 +  8, &a2, 4);
                memcpy(scales_i8 + 12, &a3, 4);
            }
            const uint8_t* q = qs;
            uint8_t m = 1;
            for (int n_ = 0; n_ < QK; n_ += 128) {
                int sc_off = (n_ == 0) ? 0 : 8;
                int shift = 0;
                for (int j = 0; j < 4; j++) {
                    float dl0 = d * scales_i8[sc_off + j*2 + 0];
                    float dl1 = d * scales_i8[sc_off + j*2 + 1];
                    int base = n_ + j * 32;
                    for (int l = 0; l < 16; l++) {
                        int v0 = ((q[l]    >> shift) & 3) - (hm[l]    & m ? 0 : 4);
                        int v1 = ((q[l+16] >> shift) & 3) - (hm[l+16] & m ? 0 : 4);
                        sum += dl0 * v0 * xb[base + l];
                        sum += dl1 * v1 * xb[base + l + 16];
                    }
                    shift += 2;
                    if (shift == 8) { shift = 0; q += 32; }
                    m <<= 1;
                }
            }
        }
        out[i] = sum;
    }
}

// RMS normalization: out = x * w / rms(x)
inline void cpu_rmsnorm(float* out, const float* x, const float* w, int n, float eps) {
    float ss = 0.0f;
    for (int i = 0; i < n; i++) ss += x[i] * x[i];
    float scale = 1.0f / sqrtf(ss / n + eps);
    for (int i = 0; i < n; i++) out[i] = x[i] * scale * w[i];
}

// Softmax in-place
inline void cpu_softmax(float* x, int n) {
    float max_val = x[0];
    for (int i = 1; i < n; i++) {
        if (x[i] > max_val) max_val = x[i];
    }
    float sum = 0.0f;
    for (int i = 0; i < n; i++) {
        x[i] = expf(x[i] - max_val);
        sum += x[i];
    }
    for (int i = 0; i < n; i++) x[i] /= sum;
}

// SiLU(x) = x * sigmoid(x)
inline float silu(float x) {
    return x / (1.0f + expf(-x));
}

// SiLU element-wise multiply: out = silu(gate) * up
inline void cpu_silu_elementwise_mul(float* out, const float* gate, const float* up, int n) {
    #ifdef LLM_USE_OPENMP
    #pragma omp parallel for
    #endif
    for (int i = 0; i < n; i++) {
        out[i] = silu(gate[i]) * up[i];
    }
}

// Rotary positional embeddings (RoPE) - interleaved style (LLaMA)
// Pairs consecutive elements: (0,1), (2,3), ...
// q_dim and k_dim may differ when using GQA (grouped query attention).
// freqs[j] = 1 / theta^(2j / head_dim), length = head_dim/2
inline void cpu_rope_apply(float* q, float* k, int q_dim, int k_dim, int head_dim,
                           int pos, const float* freqs, int rotary_dim = 0) {
    int rot = (rotary_dim > 0 && rotary_dim < head_dim) ? rotary_dim : head_dim;
    int q_heads = q_dim / head_dim;
    int k_heads = k_dim / head_dim;

    // Apply to query
    #ifdef LLM_USE_OPENMP
    #pragma omp parallel for
    #endif
    for (int h = 0; h < q_heads; h++) {
        float* qh = q + h * head_dim;
        for (int i = 0; i < rot; i += 2) {
            float angle = pos * freqs[i / 2];
            float cos_val = cosf(angle);
            float sin_val = sinf(angle);

            float q0 = qh[i], q1 = qh[i + 1];
            qh[i]     = q0 * cos_val - q1 * sin_val;
            qh[i + 1] = q0 * sin_val + q1 * cos_val;
        }
    }

    // Apply to key
    #ifdef LLM_USE_OPENMP
    #pragma omp parallel for
    #endif
    for (int h = 0; h < k_heads; h++) {
        float* kh = k + h * head_dim;
        for (int i = 0; i < rot; i += 2) {
            float angle = pos * freqs[i / 2];
            float cos_val = cosf(angle);
            float sin_val = sinf(angle);

            float k0 = kh[i], k1 = kh[i + 1];
            kh[i]     = k0 * cos_val - k1 * sin_val;
            kh[i + 1] = k0 * sin_val + k1 * cos_val;
        }
    }
}

// Wrapper that computes the frequency table on the fly (for standalone use / tests).
inline void cpu_rope(float* q, float* k, int q_dim, int k_dim, int head_dim, int pos, float theta) {
    int half_dim = head_dim / 2;
    std::vector<float> freqs(half_dim);
    for (int i = 0; i < half_dim; i++) {
        freqs[i] = 1.0f / powf(theta, static_cast<float>(2 * i) / head_dim);
    }
    cpu_rope_apply(q, k, q_dim, k_dim, head_dim, pos, freqs.data());
}

// Rotary positional embeddings (RoPE) - neox/halved style (Qwen, GPT-NeoX)
// Pairs elements at distance head_dim/2: (0, head_dim/2), (1, head_dim/2+1), ...
// freqs[i] = 1 / theta^(2i / head_dim), length = head_dim/2
// rotary_dim < head_dim enables partial rotary (Qwen3.5: rotate only the
// first rotary_dim dims, pairing (i, i + rotary_dim/2) within that block;
// remaining dims pass through unrotated).  freqs must have rotary_dim/2
// entries computed with rope_dim = rotary_dim.
inline void cpu_rope_neox_apply(float* q, float* k, int q_dim, int k_dim, int head_dim,
                                int pos, const float* freqs, int rotary_dim = 0) {
    int rot = (rotary_dim > 0 && rotary_dim < head_dim) ? rotary_dim : head_dim;
    int half_dim = rot / 2;

    // Apply to query
    int q_heads = q_dim / head_dim;
    #ifdef LLM_USE_OPENMP
    #pragma omp parallel for
    #endif
    for (int h = 0; h < q_heads; h++) {
        float* qh = q + h * head_dim;
        for (int i = 0; i < half_dim; i++) {
            float angle = pos * freqs[i];
            float cos_val = cosf(angle);
            float sin_val = sinf(angle);

            float q0 = qh[i], q1 = qh[i + half_dim];
            qh[i]            = q0 * cos_val - q1 * sin_val;
            qh[i + half_dim] = q1 * cos_val + q0 * sin_val;
        }
    }

    // Apply to key
    int k_heads = k_dim / head_dim;
    #ifdef LLM_USE_OPENMP
    #pragma omp parallel for
    #endif
    for (int h = 0; h < k_heads; h++) {
        float* kh = k + h * head_dim;
        for (int i = 0; i < half_dim; i++) {
            float angle = pos * freqs[i];
            float cos_val = cosf(angle);
            float sin_val = sinf(angle);

            float k0 = kh[i], k1 = kh[i + half_dim];
            kh[i]            = k0 * cos_val - k1 * sin_val;
            kh[i + half_dim] = k1 * cos_val + k0 * sin_val;
        }
    }
}

// Wrapper that computes the frequency table on the fly (for standalone use / tests).
inline void cpu_rope_neox(float* q, float* k, int q_dim, int k_dim, int head_dim, int pos, float theta) {
    int half_dim = head_dim / 2;
    std::vector<float> freqs(half_dim);
    for (int i = 0; i < half_dim; i++) {
        freqs[i] = 1.0f / powf(theta, static_cast<float>(2 * i) / head_dim);
    }
    cpu_rope_neox_apply(q, k, q_dim, k_dim, head_dim, pos, freqs.data());
}

// Element-wise add: out = a + b
inline void cpu_add(float* out, const float* a, const float* b, int n) {
    #ifdef LLM_USE_OPENMP
    #pragma omp parallel for
    #endif
    for (int i = 0; i < n; i++) out[i] = a[i] + b[i];
}

// ---- Unified compute dispatcher ----

struct Compute {
    Backend backend;

    explicit Compute(Backend b) : backend(b) {}

    void matmul(float* out, const float* a, const float* b, int M, int N, int K) {
#ifdef LLM_USE_CUDA
        if (backend == Backend::CUDA) {
            cuda_matmul(out, a, b, M, N, K);
            return;
        }
#endif
        cpu_matmul(out, a, b, M, N, K);
    }

    void matmul_transposed(float* out, const float* x, const float* w, int N, int K) {
#ifdef LLM_USE_CUDA
        if (backend == Backend::CUDA) {
            cuda_matmul_transposed_weight(out, x, w, N, K);
            return;
        }
#endif
        cpu_matmul_transposed(out, x, w, N, K);
    }

    // Transposed matmul dispatching on the weight's quantization type.
    // For CPU, uses fused dequantize+accumulate kernels that keep weights in
    // their compact format throughout (no temporary F32 expansion).
    // For CUDA, falls back to an on-the-fly dequantize into a temporary buffer
    // since the CUDA kernels currently expect float* inputs.
    void matmul_transposed_q(float* out, const float* x,
                             const QuantWeight& w, int N, int K) {
#ifdef LLM_USE_SYCL
        // GPU GEMV with device-resident weights; falls through to the CPU
        // fused kernels when offload is unsupported, unprofitable, or failed.
        if (backend == Backend::SYCL &&
            sycl_matmul_gemv(out, x, w.data, static_cast<int>(w.type), N, K)) {
            return;
        }
#endif
#ifdef LLM_USE_CUDA
        if (backend == Backend::CUDA) {
            if (w.type == GGML_TYPE_F32) {
                cuda_matmul_transposed_weight(out, x,
                    static_cast<const float*>(w.data), N, K);
            } else {
                // Dequantize each distinct tensor ONCE (keyed by host pointer)
                // and keep it; per-call dequantize of e.g. the 254M-element
                // LM head would run on the CPU every token and make the GPU
                // path slower than CPU-only.  The stable pointer also lets
                // cuda_matmul_transposed_weight's upload cache hit.
                static std::unordered_map<const void*, std::vector<float>>
                    dequant_cache;
                auto dit = dequant_cache.find(w.data);
                if (dit == dequant_cache.end()) {
                    std::vector<float> tmp(static_cast<size_t>(N) * K);
                    dequantize(w.data, tmp.data(),
                               static_cast<int64_t>(N) * K, w.type);
                    dit = dequant_cache.emplace(w.data, std::move(tmp)).first;
                }
                cuda_matmul_transposed_weight(out, x, dit->second.data(), N, K);
            }
            return;
        }
#endif
        switch (w.type) {
            case GGML_TYPE_F32:
                cpu_matmul_transposed(out, x,
                    static_cast<const float*>(w.data), N, K);
                break;
            case GGML_TYPE_F16:
                cpu_matmul_transposed_f16(out, x, w.data, N, K);
                break;
            case GGML_TYPE_BF16:
                cpu_matmul_transposed_bf16(out, x, w.data, N, K);
                break;
            case GGML_TYPE_Q8_0:
                cpu_matmul_transposed_q8_0(out, x, w.data, N, K);
                break;
            case GGML_TYPE_Q4_0:
                cpu_matmul_transposed_q4_0(out, x, w.data, N, K);
                break;
            case GGML_TYPE_Q5_0:
                cpu_matmul_transposed_q5_0(out, x, w.data, N, K);
                break;
            case GGML_TYPE_F8_E4M3:
                cpu_matmul_transposed_f8_e4m3(out, x, w.data, N, K);
                break;
            case GGML_TYPE_F8_E5M2:
                cpu_matmul_transposed_f8_e5m2(out, x, w.data, N, K);
                break;
            case GGML_TYPE_Q6_K:
                cpu_matmul_transposed_q6_k(out, x, w.data, N, K);
                break;
            case GGML_TYPE_Q4_K:
                cpu_matmul_transposed_q4_k(out, x, w.data, N, K);
                break;
            case GGML_TYPE_Q5_K:
                cpu_matmul_transposed_q5_k(out, x, w.data, N, K);
                break;
            case GGML_TYPE_Q2_K:
                cpu_matmul_transposed_q2_k(out, x, w.data, N, K);
                break;
            case GGML_TYPE_Q3_K:
                cpu_matmul_transposed_q3_k(out, x, w.data, N, K);
                break;
            default: {
                // Generic fallback for other quantized types
                std::vector<float> tmp(static_cast<size_t>(N) * K);
                dequantize(w.data, tmp.data(),
                           static_cast<int64_t>(N) * K, w.type);
                cpu_matmul_transposed(out, x, tmp.data(), N, K);
                break;
            }
        }
    }

    void rmsnorm(float* out, const float* x, const float* w, int n, float eps) {
#ifdef LLM_USE_CUDA
        if (backend == Backend::CUDA) {
            cuda_rmsnorm(out, x, w, n, eps);
            return;
        }
#endif
        cpu_rmsnorm(out, x, w, n, eps);
    }

    void softmax(float* x, int n) {
#ifdef LLM_USE_CUDA
        if (backend == Backend::CUDA) {
            cuda_softmax(x, n);
            return;
        }
#endif
        cpu_softmax(x, n);
    }

    void silu_mul(float* out, const float* gate, const float* up, int n) {
#ifdef LLM_USE_CUDA
        if (backend == Backend::CUDA) {
            cuda_silu_elementwise_mul(out, gate, up, n);
            return;
        }
#endif
        cpu_silu_elementwise_mul(out, gate, up, n);
    }

    // When precomputed_freqs is non-null (CPU path), it is used directly to
    // avoid recomputing the frequency table on every token.  theta is still
    // required for the CUDA path which computes freqs on the device.
    // rope always runs on the CPU kernels: q/k are host buffers in this
    // engine (the attention loop lives on the CPU), so a GPU round-trip per
    // token only adds latency — and it keeps neox / partial-rotary (Qwen3.5)
    // semantics correct in one place.
    void rope(float* q, float* k, int q_dim, int k_dim, int head_dim, int pos,
              float theta, const float* precomputed_freqs = nullptr, bool neox = false,
              int rotary_dim = 0) {
        if (precomputed_freqs) {
            if (neox) {
                cpu_rope_neox_apply(q, k, q_dim, k_dim, head_dim, pos,
                                    precomputed_freqs, rotary_dim);
            } else {
                cpu_rope_apply(q, k, q_dim, k_dim, head_dim, pos,
                               precomputed_freqs, rotary_dim);
            }
        } else {
            if (neox) {
                cpu_rope_neox(q, k, q_dim, k_dim, head_dim, pos, theta);
            } else {
                cpu_rope(q, k, q_dim, k_dim, head_dim, pos, theta);
            }
        }
    }

    void add(float* out, const float* a, const float* b, int n) {
#ifdef LLM_USE_CUDA
        if (backend == Backend::CUDA) {
            cuda_add(out, a, b, n);
            return;
        }
#endif
        cpu_add(out, a, b, n);
    }
};

#endif // LLM_TENSOR_H
