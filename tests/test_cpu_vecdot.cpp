// Differential test for the CPU fused GEMV kernels.
//
// Compares each cpu_matmul_transposed_<type> against the independent path of
// dequantize_<type>() into a scratch F32 buffer followed by a plain scalar dot.
// The two implementations share no code beyond the format constants, so a
// mismatch localizes a bug to the fused/SIMD kernel.
//
// Blocks are filled with pseudo-random bytes rather than semantically valid
// quantized weights: both paths interpret the same bytes, so the comparison is
// exact regardless of whether the values would arise from a real quantizer. The
// fp16 scale fields are pinned to 1.0 (0x3C00) so random bits cannot produce
// Inf/NaN and mask a real error.
//
// build: g++ -O2 -march=native -fopenmp -I<srcdir> test_cpu_vecdot.cpp -o test_cpu_vecdot
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "tensor.h"

static uint64_t rng_state = 0x9E3779B97F4A7C15ull;
static uint32_t rnd() {
    rng_state ^= rng_state << 13;
    rng_state ^= rng_state >> 7;
    rng_state ^= rng_state << 17;
    return static_cast<uint32_t>(rng_state >> 32);
}

static const uint16_t FP16_ONE = 0x3C00;

struct Case {
    const char* name;
    GGMLType type;
    size_t block_bytes;   // bytes per 256-element block (K-quants) or per 32
    int elems_per_block;
    void (*fused)(float*, const float*, const void*, int, int);
    void (*deq)(const void*, float*, int64_t);
    // offsets of the fp16 scale fields that must be pinned to 1.0
    std::vector<size_t> fp16_offsets;
};

static int run_case(const Case& c, int N, int K, double tol) {
    const int blocks_per_row = K / c.elems_per_block;
    const size_t row_bytes = static_cast<size_t>(blocks_per_row) * c.block_bytes;
    std::vector<uint8_t> w(row_bytes * N);
    for (size_t i = 0; i < w.size(); i++) w[i] = static_cast<uint8_t>(rnd());
    // pin every fp16 scale inside each block so no Inf/NaN can appear
    for (int i = 0; i < N; i++)
        for (int b = 0; b < blocks_per_row; b++)
            for (size_t off : c.fp16_offsets) {
                size_t p = static_cast<size_t>(i) * row_bytes +
                           static_cast<size_t>(b) * c.block_bytes + off;
                memcpy(&w[p], &FP16_ONE, 2);
            }
    // bf16 weights are raw 16-bit patterns, and uniformly random exponents reach
    // ~1e38, so a 512-element dot overflows to inf in both paths and the cell
    // fails for a reason unrelated to the kernel. Keep the sign random but pin
    // the exponent so magnitudes stay ~0.1.
    if (c.type == GGML_TYPE_BF16) {
        for (size_t p = 1; p < w.size(); p += 2)
            w[p] = static_cast<uint8_t>((w[p] & 0x80) | 0x3E);
    }

    std::vector<float> x(K);
    for (int i = 0; i < K; i++) x[i] = static_cast<float>(rnd() % 2000) / 1000.0f - 1.0f;

    std::vector<float> got(N, 0.0f), want(N, 0.0f);
    c.fused(got.data(), x.data(), w.data(), N, K);

    // reference: dequantize the whole matrix, then scalar dot per row
    std::vector<float> deq(static_cast<size_t>(N) * K);
    c.deq(w.data(), deq.data(), static_cast<int64_t>(N) * K);
    for (int i = 0; i < N; i++) {
        double acc = 0.0;
        const float* row = &deq[static_cast<size_t>(i) * K];
        for (int k = 0; k < K; k++) acc += static_cast<double>(row[k]) * x[k];
        want[i] = static_cast<float>(acc);
    }

    // Judge error against the L1 norm of the summed terms, not against the
    // (possibly near-zero) result: a row whose terms cancel leaves a relative
    // error that is pure float32 rounding noise and says nothing about the
    // kernel. Both paths use the same terms, so this is a fair denominator.
    int bad = 0;
    double worst = 0.0;
    int worst_i = -1;
    for (int i = 0; i < N; i++) {
        double l1 = 0.0;
        const float* row = &deq[static_cast<size_t>(i) * K];
        for (int k = 0; k < K; k++) l1 += std::fabs(static_cast<double>(row[k]) * x[k]);
        double denom = l1 > 1e-12 ? l1 : 1e-12;
        double rel = std::fabs(got[i] - want[i]) / denom;
        if (rel > worst) { worst = rel; worst_i = i; }
        if (rel > tol) bad++;
    }
    printf("  %-10s N=%-5d K=%-5d  bad=%-4d worst_rel=%.3e (row %d: got %.6g want %.6g) %s\n",
           c.name, N, K, bad, worst, worst_i,
           worst_i >= 0 ? got[worst_i] : 0.0f, worst_i >= 0 ? want[worst_i] : 0.0f,
           bad == 0 ? "PASS" : "FAIL");
    return bad;
}

int main() {
    int fails = 0;
    printf("CPU fused-GEMV vs dequantize+dot differential test\n");

    const Case q4k{"q4_k", GGML_TYPE_Q4_K, 144, 256,
                   cpu_matmul_transposed_q4_k, dequantize_q4_k, {0, 2}};
    const Case q6k{"q6_k", GGML_TYPE_Q6_K, 210, 256,
                   cpu_matmul_transposed_q6_k, dequantize_q6_k, {208}};
    const Case q5k{"q5_k", GGML_TYPE_Q5_K, 176, 256,
                   cpu_matmul_transposed_q5_k, dequantize_q5_k, {0, 2}};
    const Case q8{"q8_0", GGML_TYPE_Q8_0, 34, 32,
                  cpu_matmul_transposed_q8_0, dequantize_q8_0, {0}};
    const Case q4{"q4_0", GGML_TYPE_Q4_0, 18, 32,
                  cpu_matmul_transposed_q4_0, dequantize_q4_0, {0}};
    const Case bf16{"bf16", GGML_TYPE_BF16, 2, 1,
                    cpu_matmul_transposed_bf16, dequantize_bf16, {}};

    for (const Case* c : {&q4k, &q6k, &q5k, &q8, &q4, &bf16}) {
        for (int K : {256, 512, 1024}) {
            if (K % c->elems_per_block) continue;
            fails += run_case(*c, 37, K, 1e-4);
        }
    }
    printf("%s: %d failing cells\n", fails ? "FAILED" : "ALL PASS", fails);
    return fails ? 1 : 0;
}
