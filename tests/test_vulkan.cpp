// Vulkan (sy_*) kernel tests.  Compiled only with -DGPU_BACKEND=Vulkan.
//
// Every test runs the same computation twice: once through the device-resident
// Vulkan kernels, once on the CPU with a straightforward reference (using
// tensor.h's dequantizers where a quantized layout is involved).  A mismatch
// means either a transcription bug from src/cuda_sy.cu or a block-layout
// disagreement with the CPU fused kernels -- the two ways a GPU port breaks.
//
// Layout note: the arena is host-coherent, so after sy_wait() the "device"
// buffers are readable as ordinary float* -- no D2H copy needed in tests.

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <vector>

#include "tensor.h"        // dequantize(), fp16_to_fp32(), GGML types
#include "sycl_kernels.hpp"

static int tests_passed = 0;
static int tests_failed = 0;
static bool gpu_available = false;

#define TEST(name) \
    do { fprintf(stderr, "  TEST: %s ... ", #name); } while(0)
#define PASS() \
    do { fprintf(stderr, "PASS\n"); tests_passed++; } while(0)
#define FAIL(msg) \
    do { fprintf(stderr, "FAIL: %s\n", msg); tests_failed++; return; } while(0)

#define ASSERT_TRUE(expr) \
    do { if (!(expr)) { FAIL(#expr); return; } } while(0)

// report the worst relative error so a borderline tolerance failure says by how much
#define ASSERT_NEAR_VEC(got, ref, n, eps) \
    do { \
        double worst = 0; int wi = -1; \
        for (int i_ = 0; i_ < (n); i_++) { \
            double d_ = fabs((double)(got)[i_] - (double)(ref)[i_]); \
            double s_ = fabs((double)(ref)[i_]); \
            double r_ = d_ / (s_ > 1.0 ? s_ : 1.0); \
            if (r_ > worst) { worst = r_; wi = i_; } \
        } \
        if (worst > (eps)) { \
            fprintf(stderr, "FAIL: max rel err %.3e at %d (got %.6f ref %.6f, eps=%.1e)\n", \
                    worst, wi, (double)(got)[wi], (double)(ref)[wi], (double)(eps)); \
            tests_failed++; return; \
        } \
    } while(0)

// same, but names the stage so a multi-stage test says which one broke
#define ASSERT_NEAR_STAGE(got, ref, n, eps, stage) \
    do { \
        double worst = 0; int wi = -1; \
        for (int i_ = 0; i_ < (n); i_++) { \
            double d_ = fabs((double)(got)[i_] - (double)(ref)[i_]); \
            double s_ = fabs((double)(ref)[i_]); \
            double r_ = d_ / (s_ > 1.0 ? s_ : 1.0); \
            if (r_ > worst) { worst = r_; wi = i_; } \
        } \
        if (worst > (eps)) { \
            fprintf(stderr, "FAIL[%s]: max rel err %.3e at %d (got %.6f ref %.6f, eps=%.1e)\n", \
                    stage, worst, wi, (double)(got)[wi], (double)(ref)[wi], (double)(eps)); \
            tests_failed++; return; \
        } \
    } while(0)

// ---- helpers ------------------------------------------------------------

static float frand(uint32_t& s) {          // deterministic [-1, 1)
    s = s * 1664525u + 1013904223u;
    return (float)((s >> 8) & 0xFFFFFF) / 8388608.0f - 1.0f;
}

static float* dalloc(size_t floats, const char* what) {
    void* p = sy_alloc(floats * 4);
    if (!p) { fprintf(stderr, "out of arena allocating %s\n", what); exit(1); }
    return (float*)p;
}

static uint16_t f32_to_f16(float f) {
    uint32_t x; memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000u;
    uint32_t e = (x >> 23) & 0xFFu, m = x & 0x7FFFFFu;
    if (e == 0xFFu) return (uint16_t)(sign | 0x7C00u | (m ? 0x200u : 0u));
    int32_t ex = (int32_t)e - 127 + 15;
    if (ex <= 0) return (uint16_t)sign;                    // flush to zero
    uint32_t mh = (m + 0x1000u) >> 13;
    if (mh > 0x3FFu) { mh = 0; ex++; }
    if (ex >= 31) return (uint16_t)(sign | 0x7C00u);
    return (uint16_t)(sign | ((uint32_t)ex << 10) | mh);
}

static uint16_t f32_to_bf16(float f) {
    uint32_t x; memcpy(&x, &f, 4);
    x += 0x7FFFu + ((x >> 16) & 1u);                       // round-to-nearest-even
    return (uint16_t)(x >> 16);
}

// out[N] = W[N,K] @ x[K], weights row-major [N,K] in fp32, accumulated in double
static void ref_gemv(const float* W, const float* x, float* out, int N, int K) {
    for (int n = 0; n < N; n++) {
        double acc = 0;
        for (int k = 0; k < K; k++) acc += (double)W[(size_t)n * K + k] * x[k];
        out[n] = (float)acc;
    }
}

// ---- float-ish GEMV ------------------------------------------------------

static void test_gemv_f32() {
    TEST(gemv_f32);
    const int N = 17, K = 64;               // N not a multiple of 8: tail rows
    std::vector<float> hW(N * K), hx(K), ref(N);
    std::vector<float> got(N);
    uint32_t s = 12345;
    for (auto& v : hW) v = frand(s);
    for (auto& v : hx) v = frand(s);
    ref_gemv(hW.data(), hx.data(), ref.data(), N, K);

    float* dw = dalloc(N * K, "gemv w"); memcpy(dw, hW.data(), N * K * 4);
    float* dx = dalloc(K, "gemv x"); memcpy(dx, hx.data(), K * 4);
    float* dout = dalloc(N, "gemv out"); memset(dout, 0x7f, N * 4);
    sy_gemv(dout, dx, dw, GGML_TYPE_F32, N, K);
    sy_wait();
    memcpy(got.data(), dout, N * 4);
    ASSERT_NEAR_VEC(got, ref, N, 1e-5);
    PASS();
}

static void test_gemv_bf16() {
    TEST(gemv_bf16);
    const int N = 40, K = 128;
    std::vector<float> fW(N * K), hx(K), ref(N), got(N);
    uint32_t s = 999;
    for (auto& v : fW) v = frand(s);
    for (auto& v : hx) v = frand(s);

    std::vector<uint16_t> hW(N * K);
    for (size_t i = 0; i < hW.size(); i++) hW[i] = f32_to_bf16(fW[i]);
    // reference reads the *dequantized* values, so the comparison is exact and
    // only the kernel's bf16 unpack + reduction is under test
    std::vector<float> dq(N * K);
    dequantize(hW.data(), dq.data(), (int64_t)N * K, GGML_TYPE_BF16);
    ref_gemv(dq.data(), hx.data(), ref.data(), N, K);

    float* dw = dalloc(N * K * 2, "bf16 w"); memcpy(dw, hW.data(), N * K * 2);
    float* dx = dalloc(K, "bf16 x"); memcpy(dx, hx.data(), K * 4);
    float* dout = dalloc(N, "bf16 out");
    sy_gemv(dout, dx, dw, GGML_TYPE_BF16, N, K);
    sy_wait();
    memcpy(got.data(), dout, N * 4);
    ASSERT_NEAR_VEC(got, ref, N, 1e-4);
    PASS();
}

static void test_gemv_f16() {
    TEST(gemv_f16);
    const int N = 33, K = 96;
    std::vector<float> fW(N * K), hx(K), ref(N), got(N);
    uint32_t s = 4242;
    for (auto& v : fW) v = frand(s);
    for (auto& v : hx) v = frand(s);
    std::vector<uint16_t> hW(N * K);
    for (size_t i = 0; i < hW.size(); i++) hW[i] = f32_to_f16(fW[i]);
    std::vector<float> dq(N * K);
    dequantize(hW.data(), dq.data(), (int64_t)N * K, GGML_TYPE_F16);
    ref_gemv(dq.data(), hx.data(), ref.data(), N, K);

    float* dw = dalloc(N * K * 2, "f16 w"); memcpy(dw, hW.data(), N * K * 2);
    float* dx = dalloc(K, "f16 x"); memcpy(dx, hx.data(), K * 4);
    float* dout = dalloc(N, "f16 out");
    sy_gemv(dout, dx, dw, GGML_TYPE_F16, N, K);
    sy_wait();
    memcpy(got.data(), dout, N * 4);
    ASSERT_NEAR_VEC(got, ref, N, 1e-4);
    PASS();
}

// ---- quantized GEMV ------------------------------------------------------
// Weights are written here in canonical GGML block layout, then read two ways:
// tensor.h's CPU dequantizer (the repo's reference) and the Vulkan kernel.  Any
// disagreement about where d/dmin/scales/nibbles live shows up immediately.

static void put16(uint8_t* p, uint16_t v) { memcpy(p, &v, 2); }

static void quant_q8_0(const float* src, uint8_t* dst, int N, int K) {
    for (int n = 0; n < N; n++) {
        for (int b = 0; b < K / 32; b++) {
            const float* row = src + (size_t)n * K + b * 32;
            uint8_t* blk = dst + ((size_t)n * (K / 32) + b) * 34;
            float amax = 1e-8f;
            for (int i = 0; i < 32; i++) amax = fmaxf(amax, fabsf(row[i]));
            float d = amax / 127.0f;
            put16(blk, f32_to_f16(d));
            float dinv = 1.0f / (d ? d : 1e-8f);
            for (int i = 0; i < 32; i++) {
                int q = (int)lrintf(row[i] * dinv);
                if (q > 127) q = 127;
                if (q < -127) q = -127;
                blk[2 + i] = (uint8_t)(int8_t)q;
            }
        }
    }
}

// Pack the eight 6-bit scale/min pairs into 12 bytes, the exact inverse of
// tensor.h get_scale_min_k4():
//   scales[0..3]  = low 6 bits of sc[0..3],   bits 6-7 = high 2 bits of sc[4..7]
//   scales[4..7]  = low 6 bits of m[0..3],    bits 6-7 = high 2 bits of m[4..7]
//   scales[8..11] = low 4 bits of sc[4..7] | (low 4 bits of m[4..7] << 4)
static void pack_q4k_scales(uint8_t* sc, const uint8_t* s6, const uint8_t* m6) {
    for (int j = 0; j < 4; j++) {
        sc[j]     = (uint8_t)((s6[j] & 0x3Fu) | (((s6[j + 4] >> 4) & 3u) << 6));
        sc[j + 4] = (uint8_t)((m6[j] & 0x3Fu) | (((m6[j + 4] >> 4) & 3u) << 6));
        sc[8 + j] = (uint8_t)((s6[j + 4] & 0x0Fu) | ((m6[j + 4] & 0x0Fu) << 4));
    }
}

// Pick d, dmin and the eight 6-bit scale/min pairs so the reader's
//   value = (d*sc)*q - (dmin*m),  q in [0, qmax]
// spans each 32-element sub-block's [vmin, vmax].  Anchoring on the sub-block
// *range* (not absmax) is what keeps q inside [0,qmax] without clipping.
static void pick_kq_scales(const float* row, int qmax, float& d, float& dmin,
                           uint8_t* s6, uint8_t* m6, float* dd, float* mm) {
    float step[8], off[8], max_step = 1e-8f, max_off = 1e-8f;
    for (int j = 0; j < 8; j++) {
        float vmin = 0, vmax = 0;
        for (int i = 0; i < 32; i++) {
            float v = row[j * 32 + i];
            if (v < vmin) vmin = v;
            if (v > vmax) vmax = v;
        }
        step[j] = (vmax - vmin) / (float)qmax;
        off[j] = -vmin;
        if (step[j] > max_step) max_step = step[j];
        if (off[j] > max_off) max_off = off[j];
    }
    d = max_step / 63.0f;
    dmin = max_off / 63.0f;
    if (d <= 0) d = 1e-8f;
    if (dmin <= 0) dmin = 1e-8f;
    for (int j = 0; j < 8; j++) {
        int sc = (int)lrintf(step[j] / d);
        int m = (int)lrintf(off[j] / dmin);
        sc = sc < 1 ? 1 : (sc > 63 ? 63 : sc);
        m = m < 0 ? 0 : (m > 63 ? 63 : m);
        s6[j] = (uint8_t)sc;
        m6[j] = (uint8_t)m;
        dd[j] = d * sc;
        mm[j] = dmin * m;
    }
}

static void quant_q4_k(const float* src, uint8_t* dst, int N, int K) {
    for (int n = 0; n < N; n++) {
        for (int b = 0; b < K / 256; b++) {
            const float* row = src + (size_t)n * K + b * 256;
            uint8_t* blk = dst + ((size_t)n * (K / 256) + b) * 144;
            float d, dmin, dd[8], mm[8];
            uint8_t s6[8], m6[8];
            pick_kq_scales(row, 15, d, dmin, s6, m6, dd, mm);
            put16(blk, f32_to_f16(d));
            put16(blk + 2, f32_to_f16(dmin));
            pack_q4k_scales(blk + 4, s6, m6);
            memset(blk + 16, 0, 128);
            for (int j = 0; j < 8; j++) {
                // canonical Q4_K: element j*32+i lives in byte (j/2)*32+i,
                // low nibble for even sub-blocks, high nibble for odd ones
                for (int i = 0; i < 32; i++) {
                    int q = (int)lrintf((row[j * 32 + i] + mm[j]) / dd[j]);
                    if (q < 0) q = 0;
                    if (q > 15) q = 15;
                    uint8_t* byte = blk + 16 + (j / 2) * 32 + i;
                    if (!(j & 1)) *byte = (uint8_t)((*byte & 0xF0) | q);
                    else          *byte = (uint8_t)((*byte & 0x0F) | (q << 4));
                }
            }
        }
    }
}

static void quant_q5_k(const float* src, uint8_t* dst, int N, int K) {
    for (int n = 0; n < N; n++) {
        for (int b = 0; b < K / 256; b++) {
            const float* row = src + (size_t)n * K + b * 256;
            uint8_t* blk = dst + ((size_t)n * (K / 256) + b) * 176;
            float d, dmin, dd[8], mm[8];
            uint8_t s6[8], m6[8];
            pick_kq_scales(row, 31, d, dmin, s6, m6, dd, mm);
            put16(blk, f32_to_f16(d));
            put16(blk + 2, f32_to_f16(dmin));
            pack_q4k_scales(blk + 4, s6, m6);
            memset(blk + 16, 0, 32);       // qh
            memset(blk + 48, 0, 128);      // ql
            for (int j = 0; j < 8; j++) {
                for (int i = 0; i < 32; i++) {
                    int q = (int)lrintf((row[j * 32 + i] + mm[j]) / dd[j]);
                    if (q < 0) q = 0;
                    if (q > 31) q = 31;
                    int g4 = j / 2;                    // which 64-element group
                    int half = j & 1;                  // 0 -> low nibble, 1 -> high
                    uint8_t* qbyte = blk + 48 + g4 * 32 + i;
                    if (!half) *qbyte = (uint8_t)((*qbyte & 0xF0) | (q & 0xF));
                    else       *qbyte = (uint8_t)((*qbyte & 0x0F) | ((q & 0xF) << 4));
                    // 5th bit: qh is indexed by element%32 only, so the group and
                    // the nibble-half pick one of the byte's 8 bits
                    if (q & 16) blk[16 + i] |= (uint8_t)(1u << (g4 * 2 + half));
                }
            }
        }
    }
}

static void quant_q6_k(const float* src, uint8_t* dst, int N, int K) {
    for (int n = 0; n < N; n++) {
        for (int b = 0; b < K / 256; b++) {
            const float* row = src + (size_t)n * K + b * 256;
            uint8_t* blk = dst + ((size_t)n * (K / 256) + b) * 210;
            memset(blk, 0, 210);
            // value = d*sc*(q-32) with sc a signed 8-bit per-16-element scale,
            // so d must be small enough that the largest group still fits:
            // d*127*31 >= amax.
            float amax_all = 1e-8f;
            for (int i = 0; i < 256; i++) amax_all = fmaxf(amax_all, fabsf(row[i]));
            float d = amax_all / (127.0f * 31.0f);
            uint8_t sc[16];
            for (int g = 0; g < 16; g++) {
                const float* sb = row + g * 16;
                float am = 1e-8f;
                for (int i = 0; i < 16; i++) am = fmaxf(am, fabsf(sb[i]));
                int v = (int)lrintf(am / (31.0f * d));
                if (v < 1) v = 1;
                if (v > 127) v = 127;
                sc[g] = (uint8_t)v;
            }
            // canonical Q6_K: element e -> half h, quarter p, index l within the
            // quarter; ql holds the low nibble (p<2) or high nibble (p>=2) of
            // byte 64h + (p&1)*32 + l, qh holds the top 2 bits at shift 2p
            for (int e = 0; e < 256; e++) {
                int h = e / 128, r = e % 128, p = r / 32, l = r % 32;
                float dd = d * (float)(int8_t)sc[e / 16];
                if (dd == 0) dd = 1e-6f;
                int q = (int)lrintf(row[e] / dd) + 32;
                if (q < 0) q = 0;
                if (q > 63) q = 63;
                int nsh = (p >= 2) ? 4 : 0;
                uint8_t* qlb = blk + 64 * h + (p & 1) * 32 + l;
                *qlb = (uint8_t)((*qlb & ~(0xF << nsh)) | ((q & 0xF) << nsh));
                blk[128 + 32 * h + l] |= (uint8_t)(((q >> 4) & 3) << (p * 2));
            }
            for (int g = 0; g < 16; g++) blk[192 + g] = sc[g];
            put16(blk + 208, f32_to_f16(d));
        }
    }
}

struct QuantCase { const char* label; int type; int N; int K; int block; };

static void run_quant_gemv(const char* label, int type, int N, int K,
                           void (*qfn)(const float*, uint8_t*, int, int)) {
    std::vector<float> fW((size_t)N * K), hx(K), ref(N), got(N);
    uint32_t s = 777;
    for (auto& v : fW) v = frand(s) * 0.5f;
    for (auto& v : hx) v = frand(s);

    size_t bytes = (size_t)N * (K / (type == GGML_TYPE_Q8_0 ? 32 : 256)) *
                   (type == GGML_TYPE_Q8_0 ? 34 : (type == GGML_TYPE_Q4_K ? 144 :
                    (type == GGML_TYPE_Q5_K ? 176 : 210)));
    std::vector<uint8_t> qb(bytes);
    qfn(fW.data(), qb.data(), N, K);

    // writer sanity: the CPU reader must recover values close to the original
    std::vector<float> dq((size_t)N * K);
    dequantize(qb.data(), dq.data(), (int64_t)N * K, (GGMLType)type);
    double err = 0, mag = 0;
    for (size_t i = 0; i < dq.size(); i++) { err += fabs(dq[i] - fW[i]); mag += fabs(fW[i]); }
    if (err / (mag + 1e-9) > 0.06) {
        fprintf(stderr, "FAIL: %s quantizer round-trip error %.3f%% (layout mismatch?)\n",
                label, 100.0 * err / (mag + 1e-9));
        tests_failed++; return;
    }
    // reference = CPU-dequantized dot product; the kernel must match it closely
    ref_gemv(dq.data(), hx.data(), ref.data(), N, K);

    float* dw = dalloc(bytes / 4 + 1, label); memcpy(dw, qb.data(), bytes);
    float* dx = dalloc(K, "q x"); memcpy(dx, hx.data(), K * 4);
    float* dout = dalloc(N, "q out");
    sy_gemv(dout, dx, dw, type, N, K);
    sy_wait();
    memcpy(got.data(), dout, N * 4);
    ASSERT_NEAR_VEC(got, ref, N, 5e-3);
    PASS();
}

static void test_gemv_q8_0() { run_quant_gemv("gemv_q8_0", GGML_TYPE_Q8_0, 9, 64, quant_q8_0); }
static void test_gemv_q8_0_wide() { run_quant_gemv("gemv_q8_0_wide", GGML_TYPE_Q8_0, 17, 5 * 32, quant_q8_0); }
static void test_gemv_q4_k() { run_quant_gemv("gemv_q4_k", GGML_TYPE_Q4_K, 9, 256, quant_q4_k); }
static void test_gemv_q4_k_wide() { run_quant_gemv("gemv_q4_k_wide", GGML_TYPE_Q4_K, 17, 3 * 256, quant_q4_k); }
static void test_gemv_q5_k() { run_quant_gemv("gemv_q5_k", GGML_TYPE_Q5_K, 9, 256, quant_q5_k); }
static void test_gemv_q6_k() { run_quant_gemv("gemv_q6_k", GGML_TYPE_Q6_K, 9, 256, quant_q6_k); }

// ---- norms / elementwise -------------------------------------------------

static void test_rmsnorm() {
    TEST(rmsnorm);
    const int rows = 3, n = 512;
    std::vector<float> h(rows * n), w(n), ref(rows * n), got(rows * n);
    uint32_t s = 55;
    for (auto& v : h) v = frand(s);
    for (auto& v : w) v = 0.5f + frand(s);
    float eps = 1e-6f;
    for (int r = 0; r < rows; r++) {
        double ss = 0;
        for (int i = 0; i < n; i++) ss += (double)h[r * n + i] * h[r * n + i];
        float sc = (float)(1.0 / sqrt(ss / n + eps));
        for (int i = 0; i < n; i++) ref[r * n + i] = h[r * n + i] * sc * w[i];
    }
    float* d = dalloc(rows * n, "rms in"); memcpy(d, h.data(), rows * n * 4);
    float* dw = dalloc(n, "rms w"); memcpy(dw, w.data(), n * 4);
    float* o = dalloc(rows * n, "rms out");
    sy_rmsnorm(o, d, dw, rows, n, eps);
    sy_wait();
    memcpy(got.data(), o, rows * n * 4);
    ASSERT_NEAR_VEC(got, ref, rows * n, 1e-4);
    PASS();
}

static void test_l2norm() {
    TEST(l2norm);
    const int rows = 4, n = 128;
    std::vector<float> h(rows * n), ref(rows * n), got(rows * n);
    uint32_t s = 71;
    for (auto& v : h) v = frand(s);
    for (int r = 0; r < rows; r++) {
        double ss = 0;
        for (int i = 0; i < n; i++) ss += (double)h[r * n + i] * h[r * n + i];
        float sc = (float)(1.0 / sqrt(ss + 1e-6));
        for (int i = 0; i < n; i++) ref[r * n + i] = h[r * n + i] * sc;
    }
    float* d = dalloc(rows * n, "l2"); memcpy(d, h.data(), rows * n * 4);
    sy_l2norm(d, rows, n);
    sy_wait();
    memcpy(got.data(), d, rows * n * 4);
    ASSERT_NEAR_VEC(got, ref, rows * n, 1e-4);
    PASS();
}

static void test_elementwise() {
    TEST(elementwise);
    const int n = 300, cols = 6;             // n % cols == 0 for mul_rows
    std::vector<float> a(n), b(n), bias(n), ref(n), got(n);
    uint32_t s = 1312;
    for (auto& v : a) v = frand(s);
    for (auto& v : b) v = frand(s);
    for (auto& v : bias) v = frand(s);

    float* da = dalloc(n, "ew da"); memcpy(da, a.data(), n * 4);
    float* db = dalloc(n, "ew db"); memcpy(db, b.data(), n * 4);
    float* dbias = dalloc(n, "ew bias"); memcpy(dbias, bias.data(), n * 4);
    float* dout = dalloc(n, "ew out");

    // add
    for (int i = 0; i < n; i++) ref[i] = a[i] + b[i];
    sy_add(dout, da, db, n); sy_wait(); memcpy(got.data(), dout, n * 4);
    ASSERT_NEAR_STAGE(got, ref, n, 1e-5, "add");

    // bias_add: model.h uses this for a single row, bias length == n
    for (int i = 0; i < n; i++) ref[i] = a[i] + bias[i];
    sy_bias_add(da, dbias, n); sy_wait(); memcpy(got.data(), da, n * 4);
    ASSERT_NEAR_STAGE(got, ref, n, 1e-5, "bias_add");
    memcpy(da, a.data(), n * 4);                        // restore

    // mul_rows: a[r][c] *= w[c]
    for (int i = 0; i < n; i++) ref[i] = a[i] * bias[i % cols];
    sy_mul_rows(da, dbias, n / cols, cols); sy_wait(); memcpy(got.data(), da, n * 4);
    ASSERT_NEAR_STAGE(got, ref, n, 1e-5, "mul_rows");
    memcpy(da, a.data(), n * 4);

    // gate_sigmoid / gate_silu
    for (int i = 0; i < n; i++) ref[i] = a[i] * (1.0f / (1.0f + expf(-b[i])));
    sy_gate_sigmoid(da, db, n); sy_wait(); memcpy(got.data(), da, n * 4);
    ASSERT_NEAR_STAGE(got, ref, n, 1e-5, "gate_sigmoid");
    memcpy(da, a.data(), n * 4);

    for (int i = 0; i < n; i++) ref[i] = a[i] * (b[i] / (1.0f + expf(-b[i])));
    sy_gate_silu(da, db, n); sy_wait(); memcpy(got.data(), da, n * 4);
    ASSERT_NEAR_STAGE(got, ref, n, 1e-5, "gate_silu");
    memcpy(da, a.data(), n * 4);

    // silu_mul
    for (int i = 0; i < n; i++) { float x = a[i]; ref[i] = x / (1.0f + expf(-x)) * b[i]; }
    sy_silu_mul(da, db, n); sy_wait(); memcpy(got.data(), da, n * 4);
    ASSERT_NEAR_STAGE(got, ref, n, 1e-5, "silu_mul");
    memcpy(da, a.data(), n * 4);

    // sigmoid
    for (int i = 0; i < n; i++) ref[i] = 1.0f / (1.0f + expf(-a[i]));
    sy_sigmoid(da, n); sy_wait(); memcpy(got.data(), da, n * 4);
    ASSERT_NEAR_STAGE(got, ref, n, 1e-5, "sigmoid");
    memcpy(da, a.data(), n * 4);

    // softplus
    for (int i = 0; i < n; i++) { float x = a[i] * 10.0f; ref[i] = x > 20.f ? x : log1pf(expf(x)); }
    for (int i = 0; i < n; i++) da[i] = a[i] * 10.0f;
    sy_softplus(da, n); sy_wait(); memcpy(got.data(), da, n * 4);
    ASSERT_NEAR_STAGE(got, ref, n, 1e-4, "softplus");

    // neg_exp_mul  g[i] = -exp(a_log[i]) * g[i]  (per-head in the model, so
    // a_log is the same length as g)
    std::vector<float> gvec(n), alog(n), gref(n), ggot(n);
    for (auto& v : gvec) v = frand(s);
    for (auto& v : alog) v = frand(s) * 2.0f;
    for (int i = 0; i < n; i++) gref[i] = -expf(alog[i]) * gvec[i];
    float* dg = dalloc(n, "ew g"); memcpy(dg, gvec.data(), n * 4);
    float* dal = dalloc(n, "ew alog"); memcpy(dal, alog.data(), n * 4);
    sy_neg_exp_mul(dg, dal, n); sy_wait(); memcpy(ggot.data(), dg, n * 4);
    ASSERT_NEAR_STAGE(ggot, gref, n, 1e-4, "neg_exp_mul");
    PASS();
}

// ---- rope / attention / GDN ---------------------------------------------

static void test_rope() {
    TEST(rope);
    const int hd = 64, rot = 32, half = rot / 2;
    const int hq = 8, hk = 2;                 // GQA-ish, exercises both halves
    const int nq = hq * hd, nk = hk * hd, pos = 13;
    std::vector<float> q(nq), k(nk), freqs(half), refq(nq), refk(nk);
    uint32_t s = 2024;
    for (auto& v : q) v = frand(s);
    for (auto& v : k) v = frand(s);
    for (auto& v : freqs) v = frand(s) * 0.3f;
    refq = q; refk = k;
    for (int h = 0; h < hq + hk; h++) {
        float* r = h < hq ? refq.data() + h * hd : refk.data() + (h - hq) * hd;
        for (int i = 0; i < half; i++) {
            float ang = (float)pos * freqs[i];
            float c = cosf(ang), sn = sinf(ang);
            float x0 = r[i], x1 = r[i + half];
            r[i] = x0 * c - x1 * sn;
            r[i + half] = x1 * c + x0 * sn;
        }
    }
    float* dq = dalloc(nq, "rope q"); memcpy(dq, q.data(), nq * 4);
    float* dk = dalloc(nk, "rope k"); memcpy(dk, k.data(), nk * 4);
    float* df = dalloc(half, "rope freqs"); memcpy(df, freqs.data(), half * 4);
    sy_rope(dq, dk, nq, nk, hd, rot, pos, df);
    sy_wait();
    std::vector<float> gotq(nq), gotk(nk);
    memcpy(gotq.data(), dq, nq * 4);
    memcpy(gotk.data(), dk, nk * 4);
    ASSERT_NEAR_VEC(gotq, refq, nq, 1e-4);
    ASSERT_NEAR_VEC(gotk, refk, nk, 1e-4);
    PASS();
}

static void test_attention() {
    TEST(attention);
    const int nh = 6, nkv = 2, mul = nh / nkv, hd = 64, kvd = nkv * hd, T = 37;
    std::vector<float> q(nh * hd), kvk(T * kvd), kvv(T * kvd), scores(nh * T), ref(nh * T), got(nh * T);
    uint32_t s = 606;
    for (auto& v : q) v = frand(s);
    for (auto& v : kvk) v = frand(s);
    for (auto& v : kvv) v = frand(s);
    float scale = 1.0f / sqrtf((float)hd);

    // scores
    for (int h = 0; h < nh; h++)
        for (int t = 0; t < T; t++) {
            double acc = 0;
            const float* qh = q.data() + h * hd;
            const float* kt = kvk.data() + (size_t)t * kvd + (h / mul) * hd;
            for (int d = 0; d < hd; d++) acc += (double)qh[d] * kt[d];
            scores[h * T + t] = (float)(acc * scale);
        }
    float* dq = dalloc(nh * hd, "attn q"); memcpy(dq, q.data(), nh * hd * 4);
    float* dkk = dalloc(T * kvd, "attn k"); memcpy(dkk, kvk.data(), T * kvd * 4);
    float* dvv = dalloc(T * kvd, "attn v"); memcpy(dvv, kvv.data(), T * kvd * 4);
    float* dsc = dalloc(nh * T, "attn scores");
    sy_attn_scores(dsc, dq, dkk, nh, mul, hd, kvd, T, scale);
    sy_wait();
    memcpy(got.data(), dsc, nh * T * 4);
    ASSERT_NEAR_VEC(got, scores, nh * T, 1e-4);

    // softmax over each row
    ref = scores;
    for (int h = 0; h < nh; h++) {
        float m = -1e30f;
        for (int t = 0; t < T; t++) m = fmaxf(m, ref[h * T + t]);
        double su = 0;
        for (int t = 0; t < T; t++) { ref[h * T + t] = expf(ref[h * T + t] - m); su += ref[h * T + t]; }
        for (int t = 0; t < T; t++) ref[h * T + t] /= (float)su;
    }
    sy_attn_softmax(dsc, nh, T);
    sy_wait();
    memcpy(got.data(), dsc, nh * T * 4);
    ASSERT_NEAR_VEC(got, ref, nh * T, 1e-4);

    // A*V
    std::vector<float> avref(nh * hd), avgot(nh * hd);
    for (int h = 0; h < nh; h++)
        for (int d = 0; d < hd; d++) {
            double acc = 0;
            for (int t = 0; t < T; t++)
                acc += (double)ref[h * T + t] * kvv[(size_t)t * kvd + (h / mul) * hd + d];
            avref[h * hd + d] = (float)acc;
        }
    float* dav = dalloc(nh * hd, "attn av");
    sy_attn_av(dav, dsc, dvv, nh, mul, hd, kvd, T);
    sy_wait();
    memcpy(avgot.data(), dav, nh * hd * 4);
    ASSERT_NEAR_VEC(avgot, avref, nh * hd, 1e-4);
    PASS();
}

static void test_conv_gdn() {
    TEST(conv_gdn);
    const int ch = 130, width = 4;
    std::vector<float> qkv(ch), state(ch * width, 0.0f), w(ch * width), ref(ch), got(ch);
    uint32_t s = 31;
    for (auto& v : qkv) v = frand(s);
    for (auto& v : state) v = frand(s);
    for (auto& v : w) v = frand(s);
    for (int d = 0; d < ch; d++) {
        float cs[8];
        for (int i = 0; i < width - 1; i++) cs[i] = state[(size_t)d * width + i + 1];
        cs[width - 1] = qkv[d];
        float acc = 0;
        for (int i = 0; i < width; i++)
            acc += w[(size_t)d * width + i] * cs[i];
        ref[d] = acc / (1.0f + expf(-acc));
    }
    float* dq = dalloc(ch, "conv qkv"); memcpy(dq, qkv.data(), ch * 4);
    float* ds = dalloc(ch * width, "conv state"); memcpy(ds, state.data(), ch * width * 4);
    float* dw = dalloc(ch * width, "conv w"); memcpy(dw, w.data(), ch * width * 4);
    sy_conv_gdn(dq, ds, dw, ch, width);
    sy_wait();
    memcpy(got.data(), dq, ch * 4);
    ASSERT_NEAR_VEC(got, ref, ch, 1e-4);
    // the rolled state must be updated in place too: last column == previous qkv
    std::vector<float> gs(ch * width);
    memcpy(gs.data(), ds, ch * width * 4);
    ASSERT_NEAR_VEC(gs.data() + (ch - 1) * width + width - 1, qkv.data() + ch - 1, 1, 1e-6);
    PASS();
}

static void test_gdn_recurrence() {
    TEST(gdn_recurrence);
    const int nh = 3, kd = 64, vd = 48;
    std::vector<float> S((size_t)nh * kd * vd), k(nh * kd), q(nh * kd), v(nh * vd),
                     beta(nh), g(nh), pred(nh * vd);
    uint32_t s = 8080;
    for (auto& x : S) x = frand(s) * 0.2f;
    for (auto& x : k) x = frand(s);
    for (auto& x : q) x = frand(s);
    for (auto& x : v) x = frand(s);
    for (auto& x : beta) x = frand(s);
    for (auto& x : g) x = frand(s) - 1.0f;

    // pred[j] = exp(g[h]) * sum_i S[i][j]*k[i]
    std::vector<float> refp(nh * vd), gotp(nh * vd);
    for (int h = 0; h < nh; h++)
        for (int j = 0; j < vd; j++) {
            double acc = 0;
            for (int i = 0; i < kd; i++)
                acc += (double)S[(size_t)h * kd * vd + (size_t)i * vd + j] * k[h * kd + i];
            refp[h * vd + j] = (float)(acc * exp((double)g[h]));
        }
    float* dS = dalloc(S.size(), "gdn S"); memcpy(dS, S.data(), S.size() * 4);
    float* dk = dalloc(k.size(), "gdn k"); memcpy(dk, k.data(), k.size() * 4);
    float* dq = dalloc(q.size(), "gdn q"); memcpy(dq, q.data(), q.size() * 4);
    float* dv = dalloc(v.size(), "gdn v"); memcpy(dv, v.data(), v.size() * 4);
    float* dbeta = dalloc(nh, "gdn beta"); memcpy(dbeta, beta.data(), nh * 4);
    float* dg = dalloc(nh, "gdn g"); memcpy(dg, g.data(), nh * 4);
    float* dpred = dalloc(nh * vd, "gdn pred");
    sy_gdn_pred(dpred, dS, dk, dg, nh, kd, vd);
    sy_wait();
    memcpy(gotp.data(), dpred, nh * vd * 4);
    ASSERT_NEAR_VEC(gotp, refp, nh * vd, 1e-4);

    // S[i][j] = S[i][j]*exp(g) + k[i]*(v[j]-pred[j])*beta
    std::vector<float> refS(S);
    for (int h = 0; h < nh; h++) {
        double d = exp((double)g[h]);
        for (int i = 0; i < kd; i++)
            for (int j = 0; j < vd; j++) {
                double u = ((double)v[h * vd + j] - refp[h * vd + j]) * beta[h];
                refS[(size_t)h * kd * vd + (size_t)i * vd + j] =
                    (float)(refS[(size_t)h * kd * vd + (size_t)i * vd + j] * d +
                            k[h * kd + i] * u);
            }
    }
    sy_gdn_update(dS, dk, dpred, dv, dbeta, dg, nh, kd, vd);
    sy_wait();
    std::vector<float> gotS(S.size());
    memcpy(gotS.data(), dS, S.size() * 4);
    ASSERT_NEAR_VEC(gotS, refS, (int)S.size(), 1e-3);

    // y[j] = scale * sum_i S[i][j]*q[i]
    float qs = 0.25f;
    std::vector<float> refy(nh * vd), goty(nh * vd);
    for (int h = 0; h < nh; h++)
        for (int j = 0; j < vd; j++) {
            double acc = 0;
            for (int i = 0; i < kd; i++)
                acc += (double)refS[(size_t)h * kd * vd + (size_t)i * vd + j] * q[h * kd + i];
            refy[h * vd + j] = (float)(acc * qs);
        }
    float* dy = dalloc(nh * vd, "gdn y");
    sy_gdn_read(dy, dS, dq, nh, kd, vd, qs);
    sy_wait();
    memcpy(goty.data(), dy, nh * vd * 4);
    ASSERT_NEAR_VEC(goty, refy, nh * vd, 1e-3);
    PASS();
}

static void test_gather() {
    TEST(gather);
    const int groups = 2, cols = 5, ratio = 3, rows = groups * ratio;
    std::vector<float> src(groups * cols), ref(rows * cols), got(rows * cols);
    uint32_t s = 17;
    for (auto& x : src) x = frand(s);
    for (int h = 0; h < rows; h++)
        for (int c = 0; c < cols; c++) ref[h * cols + c] = src[(h / ratio) * cols + c];
    float* dsrc = dalloc(src.size(), "gather src"); memcpy(dsrc, src.data(), src.size() * 4);
    float* ddst = dalloc(rows * cols, "gather dst");
    sy_gather(ddst, dsrc, rows, cols, groups);
    sy_wait();
    memcpy(got.data(), ddst, rows * cols * 4);
    ASSERT_NEAR_VEC(got, ref, rows * cols, 0.0);
    PASS();
}

static void test_topk() {
    TEST(topk);
    const int V = 5011, cap = 40;
    std::vector<float> logits(V);
    uint32_t s = 424242;
    for (auto& x : logits) x = frand(s) * 30.0f;
    std::vector<float> sorted = logits;
    std::sort(sorted.begin(), sorted.end(), std::greater<float>());
    float kth = sorted[cap - 1];

    float* dl = dalloc(V, "topk logits"); memcpy(dl, logits.data(), V * 4);
    std::vector<int> ids(cap);
    std::vector<float> vals(cap);
    int n = sy_topk(dl, V, cap, ids.data(), vals.data());
    if (n < cap) { fprintf(stderr, "FAIL: topk returned %d of %d\n", n, cap); tests_failed++; return; }
    // The threshold comes from a 4096-bin histogram over a 160-wide span, so it
    // lands within one bin (160/4096 = 0.039) of the true k-th value and the
    // candidate set can be slightly larger than cap.  Check the honest contract:
    // ids/vals agree, the count is sane, and nothing returned is far below the
    // true k-th largest.
    const float bin = 160.0f / 4096.0f;
    for (int i = 0; i < n; i++) {
        if (ids[i] < 0 || ids[i] >= V) {
            fprintf(stderr, "FAIL: topk id %d out of range\n", ids[i]);
            tests_failed++; return;
        }
        if (fabsf(vals[i] - logits[ids[i]]) > 1e-5f) {
            fprintf(stderr, "FAIL: topk id/value mismatch at %d\n", i);
            tests_failed++; return;
        }
        if (vals[i] < kth - 2.0f * bin) {
            fprintf(stderr, "FAIL: topk value %.5f well below kth %.5f\n", vals[i], kth);
            tests_failed++; return;
        }
    }
    if (n < cap) {
        fprintf(stderr, "FAIL: topk returned %d, wanted %d\n", n, cap);
        tests_failed++; return;
    }
    // the true top-1 must always survive
    int best = 0;
    for (int i = 1; i < V; i++) if (logits[i] > logits[best]) best = i;
    bool found_best = false;
    for (int i = 0; i < n; i++) if (ids[i] == best) found_best = true;
    ASSERT_TRUE(found_best);
    PASS();
}

// A short chain of dependent ops: this is what actually exercises the barrier
// logic, since a missing compute->compute barrier would let a later dispatch
// read stale data.
static void test_op_chain() {
    TEST(op_chain);
    const int n = 1000;
    float* a = dalloc(n, "chain a");
    float* b = dalloc(n, "chain b");
    float* o = dalloc(n, "chain o");
    uint32_t s = 3;
    std::vector<float> ha(n), hb(n);
    for (auto& v : ha) v = frand(s);
    for (auto& v : hb) v = frand(s);
    memcpy(a, ha.data(), n * 4);
    memcpy(b, hb.data(), n * 4);

    // 10 chained dependent updates, all device-side
    for (int i = 0; i < 10; i++) {
        sy_add(o, a, b, n);       // o = a + b
        sy_sigmoid(o, n);         // o = sigmoid(o)
        sy_add(a, o, b, n);       // a = o + b
    }
    sy_wait();
    std::vector<float> ra = ha, rb = hb, ro(n);
    for (int i = 0; i < 10; i++) {
        for (int j = 0; j < n; j++) ro[j] = ra[j] + rb[j];
        for (int j = 0; j < n; j++) ro[j] = 1.0f / (1.0f + expf(-ro[j]));
        for (int j = 0; j < n; j++) ra[j] = ro[j] + rb[j];
    }
    std::vector<float> got(n);
    memcpy(got.data(), a, n * 4);
    ASSERT_NEAR_VEC(got, ra, n, 1e-4);
    PASS();
}

// model.h does a device->device transfer inside the token (writing k/v into the
// KV mirror with sy_h2d(kv_slot, syf.k, ...)).  If that is implemented as a
// memcpy it reads bytes that dispatches still sitting in the command buffer have
// not produced yet -- the pipeline returns stale activations and the model emits
// noise while every individual kernel still passes.  This is the regression test
// for exactly that.
static void test_dev_to_dev_copy() {
    TEST(dev_to_dev_copy);
    const int n = 257;                      // not a multiple of 256 (copy tail)
    std::vector<float> ha(n);
    uint32_t s = 4711;
    for (auto& v : ha) v = frand(s) * 4.0f;

    float* a = dalloc(n, "d2d a"); memcpy(a, ha.data(), n * 4);
    float* b = dalloc(n, "d2d b"); memset(b, 0, n * 4);

    sy_sigmoid(a, n);         // recorded only
    sy_h2d(b, a, n * 4);      // must see the post-sigmoid values
    sy_wait();

    std::vector<float> ref(n), got(n);
    for (int i = 0; i < n; i++) ref[i] = 1.0f / (1.0f + expf(-ha[i]));
    memcpy(got.data(), b, n * 4);
    ASSERT_NEAR_STAGE(got, ref, n, 1e-5, "d2d copy");
    PASS();
}

// Strongest available check of the block-layout work: run the device GEMV and
// the production CPU fused kernel over *real* llama.cpp-quantized tensors from a
// GGUF file.  A synthetic quantizer can only prove writer/reader self-consistency;
// real bytes are what inference actually reads.  Pass the model path as argv[1].
static void test_real_gguf_gemv(const char* path) {
    TEST(real_gguf_gemv);
    GGUFFile g;
    if (!g.load(path)) { fprintf(stderr, "SKIP (cannot open %s)\n", path); return; }

    int checked = 0, bad = 0;
    for (auto& kv : g.tensors) {
        const GGUFTensorInfo& ti = kv.second;
        if (ti.n_dims != 2) continue;
        const int K = (int)ti.dims[0], N = (int)ti.dims[1];
        const int t = (int)ti.type;
        if (t != GGML_TYPE_Q8_0 && t != GGML_TYPE_Q4_K &&
            t != GGML_TYPE_Q5_K && t != GGML_TYPE_Q6_K) continue;
        int blk = (t == GGML_TYPE_Q8_0) ? 32 : 256;
        if (K <= 0 || K % blk) continue;
        int rows = N < 96 ? N : 96;              // a slice is enough; rows are contiguous
        const void* w = g.get_tensor_data(kv.first);
        if (!w) continue;

        std::vector<float> hx(K), ref(rows), got(rows);
        uint32_t s = 90210;
        for (auto& v : hx) v = frand(s);
        if (t == GGML_TYPE_Q8_0) cpu_matmul_transposed_q8_0(ref.data(), hx.data(), w, rows, K);
        else if (t == GGML_TYPE_Q4_K) cpu_matmul_transposed_q4_k(ref.data(), hx.data(), w, rows, K);
        else if (t == GGML_TYPE_Q5_K) cpu_matmul_transposed_q5_k(ref.data(), hx.data(), w, rows, K);
        else cpu_matmul_transposed_q6_k(ref.data(), hx.data(), w, rows, K);

        size_t bytes = (size_t)rows * (K / blk) * ggml_type_size((GGMLType)t);
        float* dw = dalloc(bytes / 4 + 1, kv.first.c_str()); memcpy(dw, w, bytes);
        float* dx = dalloc(K, "x"); memcpy(dx, hx.data(), K * 4);
        float* dout = dalloc(rows, "out");
        sy_gemv(dout, dx, dw, t, rows, K);
        sy_wait();
        memcpy(got.data(), dout, rows * 4);

        double worst = 0;
        for (int i = 0; i < rows; i++) {
            double den = fabs((double)ref[i]) > 1.0 ? fabs(ref[i]) : 1.0;
            worst = std::max(worst, fabs((double)got[i] - ref[i]) / den);
        }
        checked++;
        if (worst > 2e-3) {
            bad++;
            fprintf(stderr, "\n    %s type=%d N=%d K=%d -> max rel err %.3e\n",
                    kv.first.c_str(), t, rows, K, worst);
        }
        if (checked >= 12) break;
    }
    if (checked == 0) { fprintf(stderr, "SKIP (no quantized 2-D tensors)\n"); return; }
    if (bad) { fprintf(stderr, "FAIL: %d/%d real tensors disagree\n", bad, checked); tests_failed++; return; }
    fprintf(stderr, "PASS (%d real tensors) \n", checked);
    tests_passed++;
}

int main(int argc, char** argv) {
    fprintf(stderr, "Vulkan sy_* kernel tests\n");
    if (!sycl_backend_init()) {
        fprintf(stderr, "  SKIP: no Vulkan device available\n");
        return 77;                       // ctest treats 77 as "skipped"
    }
    gpu_available = true;
    fprintf(stderr, "  device: %s\n\n", sycl_device_name());

    test_gemv_f32();
    test_gemv_f16();
    test_gemv_bf16();
    test_gemv_q8_0();
    test_gemv_q8_0_wide();
    test_gemv_q4_k();
    test_gemv_q4_k_wide();
    test_gemv_q5_k();
    test_gemv_q6_k();
    test_rmsnorm();
    test_l2norm();
    test_elementwise();
    test_rope();
    test_attention();
    test_conv_gdn();
    test_gdn_recurrence();
    test_gather();
    test_topk();
    test_op_chain();
    test_dev_to_dev_copy();
    if (argc > 1) test_real_gguf_gemv(argv[1]);

    fprintf(stderr, "\n%d passed, %d failed\n", tests_passed, tests_failed);
    sycl_backend_free();
    return tests_failed ? 1 : 0;
}
