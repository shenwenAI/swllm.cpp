// Differential test for the device-resident quantized GEMV kernels (sy_gemv in
// cuda_sy.cu).
//
// test_gpu.cu covers cuda_kernels.cu's elementwise/matmul kernels but never links
// cuda_sy.cu, so the quantized GEMV that every decode token actually runs had no
// test at all -- its block layouts were only "verified against tensor.h" by the
// Vulkan test, which compiles a different implementation. This closes that gap.
//
// Reference path shares no code with the kernels beyond the format constants:
// dequantize_<type>() into an F32 scratch buffer, then a double-precision dot per
// row. Error is judged against the L1 norm of the summed terms rather than the
// (possibly near-zero) result, so a row whose terms cancel reports float rounding
// instead of a spurious failure.
//
// Weight blocks are pseudo-random bytes: both paths interpret the same bytes, so
// the comparison is exact whether or not the values a real quantizer would emit.
// fp16 scale fields are pinned to 1.0 so random bits cannot produce Inf/NaN.
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "tensor.h"
#include "sycl_kernels.hpp"

static const uint16_t FP16_ONE = 0x3C00;

static uint64_t rng_state = 0x243F6A8885A308D3ull;
static uint32_t rnd() {
    rng_state ^= rng_state << 13;
    rng_state ^= rng_state >> 7;
    rng_state ^= rng_state << 17;
    return static_cast<uint32_t>(rng_state >> 32);
}

struct Spec {
    const char* name;
    GGMLType type;
    int elems_per_block;
    size_t block_bytes;
    std::vector<size_t> fp16_offsets;
    bool pin_exponent;   // raw f16/bf16 elements: keep magnitude sane
};

static int run(const Spec& s, int N, int K) {
    const int bpr = K / s.elems_per_block;
    const size_t row_bytes = static_cast<size_t>(bpr) * s.block_bytes;
    // sy_gemv expects Q6_K in the padded device layout sy_weight_typed produces,
    // so build the host-side reference from the native layout and upload the
    // padded one -- exercising the repack rather than routing around it.
    const size_t dev_block = (s.type == GGML_TYPE_Q6_K) ? 216 : s.block_bytes;
    const size_t dev_row_bytes = static_cast<size_t>(bpr) * dev_block;
    std::vector<uint8_t> w(row_bytes * static_cast<size_t>(N));
    for (size_t i = 0; i < w.size(); i++) w[i] = static_cast<uint8_t>(rnd());
    // Uniformly random exponents reach Inf/NaN (f16/bf16) or overflow a 256-term
    // dot (f32), failing both paths identically for a reason unrelated to the
    // kernel. Keep the sign random but pin the exponent so magnitudes stay ~0.1.
    // Stepped by the element size, so this works for 2-byte and 4-byte alike.
    if (s.pin_exponent)
        for (size_t p = s.block_bytes - 1; p < w.size(); p += s.block_bytes)
            w[p] = static_cast<uint8_t>((w[p] & 0x80) | 0x3E);
    for (int i = 0; i < N; i++)
        for (int b = 0; b < bpr; b++)
            for (size_t off : s.fp16_offsets)
                memcpy(&w[static_cast<size_t>(i) * row_bytes +
                          static_cast<size_t>(b) * s.block_bytes + off],
                       &FP16_ONE, 2);

    std::vector<float> x(K);
    for (int i = 0; i < K; i++)
        x[i] = static_cast<float>(rnd() % 2000) / 1000.0f - 1.0f;

    // reference on the host
    std::vector<float> deq(static_cast<size_t>(N) * K);
    dequantize(w.data(), deq.data(), static_cast<int64_t>(N) * K, s.type);
    std::vector<double> want(N, 0.0), l1(N, 0.0);
    for (int i = 0; i < N; i++) {
        const float* row = &deq[static_cast<size_t>(i) * K];
        double acc = 0.0, norm = 0.0;
        for (int k = 0; k < K; k++) {
            double t = static_cast<double>(row[k]) * x[k];
            acc += t;
            norm += std::fabs(t);
        }
        want[i] = acc;
        l1[i] = norm;
    }

    // device
    void* dw = nullptr;
    std::vector<uint8_t> padded;
    if (s.type == GGML_TYPE_Q6_K) {
        padded.resize(dev_row_bytes * static_cast<size_t>(N));
        for (int i = 0; i < N; i++)
            for (int b = 0; b < bpr; b++)
                memcpy(&padded[(static_cast<size_t>(i) * bpr + b) * dev_block],
                       &w[(static_cast<size_t>(i) * bpr + b) * s.block_bytes],
                       s.block_bytes);
        dw = sy_alloc(padded.size());
        if (dw) sy_h2d(dw, padded.data(), padded.size());
    } else {
        dw = sy_alloc(w.size());
        if (dw) sy_h2d(dw, w.data(), w.size());
    }
    float* dx = static_cast<float*>(sy_alloc(static_cast<size_t>(K) * sizeof(float)));
    float* dout = static_cast<float*>(sy_alloc(static_cast<size_t>(N) * sizeof(float)));
    if (!dw || !dx || !dout) {
        printf("  %-6s N=%-5d K=%-5d  ALLOC FAIL\n", s.name, N, K);
        return 1;
    }
    sy_h2d(dx, x.data(), static_cast<size_t>(K) * sizeof(float));
    sy_wait();
    sy_gemv(dout, dx, dw, static_cast<int>(s.type), N, K);
    std::vector<float> got(N, 0.0f);
    sy_d2h(got.data(), dout, static_cast<size_t>(N) * sizeof(float));
    sy_wait();
    sy_free(dw); sy_free(dx); sy_free(dout);

    int bad = 0;
    double worst = 0.0;
    int worst_i = -1;
    for (int i = 0; i < N; i++) {
        double denom = l1[i] > 1e-12 ? l1[i] : 1e-12;
        double rel = std::fabs(static_cast<double>(got[i]) - want[i]) / denom;
        if (rel > worst) { worst = rel; worst_i = i; }
        if (rel > 2e-5) bad++;
    }
    printf("  %-6s N=%-5d K=%-5d  bad=%-4d worst_rel=%.3e (row %d: got %.6g want %.6g) %s\n",
           s.name, N, K, bad, worst, worst_i,
           worst_i >= 0 ? got[worst_i] : 0.0f, worst_i >= 0 ? want[worst_i] : 0.0,
           bad == 0 ? "PASS" : "FAIL");
    return bad;
}

int main() {
    if (!sycl_backend_init()) {
        printf("no CUDA device available; skipping\n");
        return 0;
    }
    printf("device GEMV vs dequantize+dot differential test (%s)\n",
           sycl_device_name());

    const Spec specs[] = {
        {"q4_k", GGML_TYPE_Q4_K, 256, 144, {0, 2}, false},
        {"q6_k", GGML_TYPE_Q6_K, 256, 210, {208}, false},
        {"q5_k", GGML_TYPE_Q5_K, 256, 176, {0, 2}, false},
        {"q8_0", GGML_TYPE_Q8_0, 32, 34, {0}, false},
        {"f32",  GGML_TYPE_F32,  1, 4, {}, true},
        {"f16",  GGML_TYPE_F16,   1, 2, {}, true},
        {"bf16", GGML_TYPE_BF16,  1, 2, {}, true},
    };

    int fails = 0;
    for (const Spec& s : specs) {
        for (int K : {256, 512, 1024}) {
            if (K % s.elems_per_block) continue;
            fails += run(s, 71, K);
        }
    }
    // a shape whose row count is not a multiple of the 8-rows-per-block tiling
    fails += run(specs[0], 5, 1024);
    fails += run(specs[1], 5, 1024);
    printf("%s: %d failing cells\n", fails ? "FAILED" : "ALL PASS", fails);
    return fails ? 1 : 0;
}
