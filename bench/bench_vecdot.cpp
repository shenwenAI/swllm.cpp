// Micro-benchmark for the CPU fused GEMV kernels in isolation.
//
// The end-to-end decode rate mixes kernel throughput with OpenMP fork/join,
// norm/elementwise work and attention, so a slow token rate does not by itself
// say which is responsible. This measures one kernel against a realistic shape
// and reports achieved element rate and weight bandwidth, which can be compared
// directly against what the machine is capable of.
//
// Shapes mirror Qwen3.5-0.8B Q4_K_M: the LM head is Q6_K 248320x1024 (the single
// largest tensor, ~49% of all element work in a decode token) and the FFN gate/up
// are Q4_K 3584x1024.
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "tensor.h"

#ifdef LLM_USE_OPENMP
#include <omp.h>
#endif

static double now_s() {
    return std::chrono::duration<double>(
               std::chrono::steady_clock::now().time_since_epoch()).count();
}

struct Kernel {
    const char* name;
    int elems_per_block;
    size_t block_bytes;
    void (*fn)(float*, const float*, const void*, int, int);
};

static void bench(const Kernel& k, int N, int K, double iters) {
    const int bpr = K / k.elems_per_block;
    const size_t row_bytes = static_cast<size_t>(bpr) * k.block_bytes;
    std::vector<uint8_t> w(row_bytes * static_cast<size_t>(N));
    // deterministic pseudo-random weights; fp16 scales pinned to 1.0 to avoid
    // Inf/NaN dominating the timing with denormal traps
    uint64_t s = 12345;
    for (size_t i = 0; i < w.size(); i++) {
        s = s * 6364136223846793005ull + 1442695040888963407ull;
        w[i] = static_cast<uint8_t>(s >> 33);
    }
    const uint16_t one = 0x3C00;
    for (size_t r = 0; r + row_bytes <= w.size(); r += row_bytes)
        for (int b = 0; b < bpr; b++)
            memcpy(&w[r + static_cast<size_t>(b) * k.block_bytes], &one, 2);

    std::vector<float> x(K), out(N);
    for (int i = 0; i < K; i++) x[i] = 0.01f * static_cast<float>(i % 100) - 0.5f;

    k.fn(out.data(), x.data(), w.data(), N, K);   // warm: page in, caches
    double t0 = now_s();
    for (int it = 0; it < static_cast<int>(iters); it++)
        k.fn(out.data(), x.data(), w.data(), N, K);
    double dt = (now_s() - t0) / iters;

    double elems = static_cast<double>(N) * K;
    double wbytes = static_cast<double>(row_bytes) * N;
    printf("  %-6s N=%-7d K=%-5d  %7.3f ms  %6.2f G elem/s  %6.2f GB/s(weights)\n",
           k.name, N, K, dt * 1e3, elems / dt / 1e9, wbytes / dt / 1e9);
}

int main(int argc, char** argv) {
#ifdef LLM_USE_OPENMP
    int t = argc > 1 ? atoi(argv[1]) : 9;
    omp_set_num_threads(t);
    printf("threads=%d\n", t);
#endif
    const Kernel q6k{"q6_k", 256, 210, cpu_matmul_transposed_q6_k};
    const Kernel q4k{"q4_k", 256, 144, cpu_matmul_transposed_q4_k};
    // LM head shape (dominant) then an FFN shape
    bench(q6k, 248320, 1024, 3);
    bench(q4k, 3584, 1024, 50);
    bench(q4k, 1024, 3584, 50);
    return 0;
}
