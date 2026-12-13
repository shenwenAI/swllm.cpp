// GEMV throughput probe for the Vulkan backend (and the CPU kernels for contrast).
//
// Performance *regression* tool, not a correctness test: it reports achieved
// GB/s and, more usefully, G elements/s per weight type. The element rate is the
// number that explains batch-1 decode behaviour -- decode time is roughly
// (parameters read) / (element rate), which is why quantization only helps when
// the machine is bandwidth-bound rather than element-bound.
//
// Build with -DGPU_BACKEND=Vulkan, then:
//     ./build-vk/bench_gemv            # report
//     ./build-vk/bench_gemv 8192       # one shape
//
// Baseline recorded on Intel UHD 630 (CFL GT2) + i3-9100T, Mesa ANV, N=8192 K=1024,
// batched launches (one sync per 200), 2026-12-13:
//     F32  21.7 GB/s  |  BF16 15.3 GB/s (7.6 G elem/s)
//     Q8_0  4.6 GB/s  |  Q4_K  4.8 GB/s (8.6 G elem/s)  Q5_K 5.4  Q6_K 5.6
// A Vulkan GEMV that drops well below these, or whose CPU counterpart suddenly
// matches it, means something in the kernel or the submission path changed.
//
// NOTE: deliberately NOT registered as a ctest test. Timings depend on clocks,
// thermals and whatever else is running, so as a gate it would be flaky; run it
// manually after touching kernels.

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <vector>

#include "tensor.h"
#include "sycl_kernels.hpp"

static double now() {
    timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + 1e-9 * t.tv_nsec;
}

struct Type {
    const char* name;
    int type;
    int block;      // elements per block
    int bsz;        // bytes per block
};

static Type types[] = {
    {"F32",  GGML_TYPE_F32,  1, 4},
    {"BF16", GGML_TYPE_BF16, 1, 2},
    {"Q8_0", GGML_TYPE_Q8_0, 32, 34},
    {"Q4_K", GGML_TYPE_Q4_K, 256, 144},
    {"Q5_K", GGML_TYPE_Q5_K, 256, 176},
    {"Q6_K", GGML_TYPE_Q6_K, 256, 210},
};

static void cpu_gemv(float* out, const float* x, const void* w, int type, int N, int K) {
    switch (type) {
        case GGML_TYPE_F32:  cpu_matmul_transposed(out, x, (const float*)w, N, K); break;
        case GGML_TYPE_BF16: cpu_matmul_transposed_bf16(out, x, w, N, K); break;
        case GGML_TYPE_Q8_0: cpu_matmul_transposed_q8_0(out, x, w, N, K); break;
        case GGML_TYPE_Q4_K: cpu_matmul_transposed_q4_k(out, x, w, N, K); break;
        case GGML_TYPE_Q5_K: cpu_matmul_transposed_q5_k(out, x, w, N, K); break;
        case GGML_TYPE_Q6_K: cpu_matmul_transposed_q6_k(out, x, w, N, K); break;
        default: break;
    }
}

int main(int argc, char** argv) {
    int N = argc > 1 ? atoi(argv[1]) : 8192;
    const int K = 1024, R = 200;

    if (!sycl_backend_init()) {
        fprintf(stderr, "no Vulkan device; cannot benchmark\n");
        return 1;
    }

    float* dx = (float*)sy_alloc((size_t)K * 4);
    std::vector<float> h(K, 0.01f);
    memcpy(dx, h.data(), K * 4);

    printf("GEMV probe  N=%d  K=%d  (batched launches, one sync per %d)\n", N, K, R);
#ifdef LLM_USE_OPENMP
    printf("CPU side built with OpenMP: %s\n\n", "yes");
#else
    printf("CPU side built WITHOUT OpenMP -> the CPU column is single-threaded\n\n");
#endif
    // The CPU column is a rough contrast only: one untangled GEMV in isolation
    // does not reproduce what a real token does (cross-layer cache reuse, thread
    // pinning, thermal state). Use swllm's own tok/s for CPU numbers.
    printf("  %-6s %10s %10s %10s %12s %12s\n",
           "type", "MB/token", "GPU ms", "GPU GB/s", "G elem/s", "CPU ms~");

    double q4k_gpu_rate = 0, q4k_cpu_rate = 0;      // elements/second, for the estimate
    for (auto& t : types) {
        size_t bytes = (size_t)N * (K / t.block) * t.bsz;
        void* w = sy_alloc(bytes + 4);
        if (!w) { printf("  %s: arena too small (raise SWLLM_VK_ARENA_MB)\n", t.name); continue; }
        memset(w, 0x11, bytes);                     // values are irrelevant; the loop is fixed
        float* dout = (float*)sy_alloc((size_t)N * 4);
        std::vector<float> hout((size_t)N);

        for (int i = 0; i < 20; i++) sy_gemv(dout, dx, w, t.type, N, K);
        sy_wait();
        double t0 = now();
        for (int i = 0; i < R; i++) sy_gemv(dout, dx, w, t.type, N, K);
        sy_wait();
        double gpu = (now() - t0) / R;

        // Time the CPU path on an ordinary heap buffer, NOT on `w`: w lives in the
        // arena, i.e. memory mapped from a Vulkan device allocation, whose caching
        // behaviour differs from malloc'd RAM, so reading it here measured the
        // mapping rather than the kernel (it under-reported by ~4x against the
        // engine's own CPU throughput).
        std::vector<uint8_t> hostw(bytes);
        memcpy(hostw.data(), w, bytes);
        cpu_gemv(hout.data(), h.data(), hostw.data(), t.type, N, K);   // warm
        t0 = now();
        for (int i = 0; i < 5; i++)
            cpu_gemv(hout.data(), h.data(), hostw.data(), t.type, N, K);
        double cpu = (now() - t0) / 5;

        double elems = (double)N * K;
        printf("  %-6s %10.1f %10.3f %10.1f %12.1f %12.3f\n",
               t.name, bytes / 1e6, gpu * 1e3, bytes / gpu / 1e9,
               elems / gpu / 1e9, cpu * 1e3);
        if (t.type == GGML_TYPE_Q4_K) {
            q4k_gpu_rate = elems / gpu;
            q4k_cpu_rate = elems / cpu;
        }
    }

    // Extrapolate a whole-token decode time from the measured rates rather than
    // any invented constant: one pass over the parameter count per token.
    if (q4k_gpu_rate > 0 && q4k_cpu_rate > 0) {
        printf("\n  898.7M-param model, one pass per token (i.e. a Q4_K_M run):\n");
        // ms/token = params/rate*1e3 ; tok/s = rate/params (no extra factor).
        // Only the GPU line is a decode estimate: a whole token is one submission
        // of ~600 kernels for this backend, so a lone GEMV rate extrapolates well.
        // For the CPU path it does not -- real inference pipelines and reuses
        // caches across layers -- so the CPU column is per-GEMV throughput only.
        printf("    GPU %.0f ms/token (~%.1f tok/s)   CPU: %.1f G elem/s per GEMV\n",
               898.7e6 / q4k_gpu_rate * 1e3, q4k_gpu_rate / 898.7e6,
               q4k_cpu_rate / 1e9);
    }
    printf("  (element rate, not bandwidth, governs batch-1 decode here; if the GPU and\n"
           "   CPU rates converge, the GPU has stopped being the bottleneck)\n");

    sycl_backend_free();
    return 0;
}
