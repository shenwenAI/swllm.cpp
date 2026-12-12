// SYCL (Intel GPU) backend implementation.  Compile with `icpx -fsycl`
// (CMake target: GPU_BACKEND=SYCL).  See sycl_kernels.hpp for the design.

#include "sycl_kernels.hpp"

#include <sycl/sycl.hpp>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <unordered_map>

#ifndef _WIN32
#include <fcntl.h>
#include <unistd.h>
#endif

#include "gguf.h"

namespace {

sycl::queue* g_queue = nullptr;
void* g_x_dev = nullptr;     // scratch: input activations (fp32)
void* g_out_dev = nullptr;   // scratch: output activations (fp32)
size_t g_x_cap = 0;          // in floats
size_t g_out_cap = 0;        // in floats
std::unordered_map<const void*, void*> g_weight_cache;
std::string g_dev_name;
std::string g_dev_driver;
unsigned g_dev_units = 0;
unsigned long long g_dev_mem_mb = 0;
bool g_dev_is_cpu = false;
std::mutex g_mutex;

inline float bf16_bits_to_f32(uint16_t v) {
    uint32_t u = static_cast<uint32_t>(v) << 16;
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

bool ensure_scratch(size_t x_floats, size_t out_floats) {
    if (x_floats > g_x_cap) {
        if (g_x_dev) sycl::free(g_x_dev, *g_queue);
        g_x_dev = sycl::malloc_device(x_floats * sizeof(float), *g_queue);
        if (!g_x_dev) { g_x_cap = 0; return false; }
        g_x_cap = x_floats;
    }
    if (out_floats > g_out_cap) {
        if (g_out_dev) sycl::free(g_out_dev, *g_queue);
        g_out_dev = sycl::malloc_device(out_floats * sizeof(float), *g_queue);
        if (!g_out_dev) { g_out_cap = 0; return false; }
        g_out_cap = out_floats;
    }
    return g_x_dev && g_out_dev;
}

// Lazily upload a weight tensor; keyed by its stable host pointer.
void* get_device_weight(const void* host, size_t bytes) {
    auto it = g_weight_cache.find(host);
    if (it != g_weight_cache.end()) return it->second;
    void* dev = sycl::malloc_device(bytes, *g_queue);
    if (!dev) return nullptr;
    g_queue->memcpy(dev, host, bytes).wait();
    g_weight_cache.emplace(host, dev);
    return dev;
}

// out[n] = dot(W_row_n, x).  One work-group (64 lanes) per output row:
// consecutive lanes touch consecutive k, so weight loads are coalesced
// (one naive work-item-per-row makes SIMD lanes stride by K elements and
// thrashes the cache).  group_reduce folds the k-split partial sums.
//
// x_copy (H2D) is issued before this by the caller on the in-order queue,
// so it is already complete; we only launch the kernel and enqueue the
// D2H copy of the result, deferring the wait to the caller.
template <typename WT, typename DEQ>
void launch_gemv(int N, int K, const WT* w, DEQ deq, const float* x_host,
                 float* out_host) {
    const float* x = static_cast<const float*>(g_x_dev);
    float* out = static_cast<float*>(g_out_dev);
    // One output row per work-group.  64 lanes span 4 Gen9 subgroups (16
    // lanes each); reduce_over_group lowers to shuffle + local-memory tree.
    constexpr int ROW_GROUP = 64;
    // Upload x, run kernel, download result — three commands, one wait.
    g_queue->memcpy(const_cast<float*>(x), x_host,
                    static_cast<size_t>(K) * sizeof(float));
    g_queue->parallel_for(
        sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(N) * ROW_GROUP),
                          sycl::range<1>(ROW_GROUP)),
        [=](sycl::nd_item<1> it) {
            const size_t n = it.get_group(0);
            const WT* row = w + n * (size_t)K;
            // Vectorize x by 4: each lane handles a float4-wide slice.
            float acc = 0.0f;
            const int tid = it.get_local_id(0);
            for (int k = tid * 4; k + 3 < K; k += ROW_GROUP * 4) {
                float xv0 = x[k],     xv1 = x[k + 1];
                float xv2 = x[k + 2], xv3 = x[k + 3];
                acc += deq(row[k])     * xv0;
                acc += deq(row[k + 1]) * xv1;
                acc += deq(row[k + 2]) * xv2;
                acc += deq(row[k + 3]) * xv3;
            }
            // Scalar tail for K not divisible by ROW_GROUP*4
            const int tail = (K / (ROW_GROUP * 4)) * (ROW_GROUP * 4);
            for (int k = tail + tid; k < K; k += ROW_GROUP) {
                acc += deq(row[k]) * x[k];
            }
            acc = sycl::reduce_over_group(it.get_group(), acc,
                                          sycl::plus<float>());
            if (it.get_local_id(0) == 0) {
                out[n] = acc;
            }
        });
    g_queue->memcpy(out_host, out, static_cast<size_t>(N) * sizeof(float));
    g_queue->wait_and_throw();
}

// RAII: some oneAPI installs ship extra Level Zero adapters (e.g. a stray
// XRT / Xilinx runtime) that print vendor build banners to stdout/stderr
// during device enumeration.  Silence stdio while adapters probe; restore
// in the destructor on every exit path, including exceptions.
struct SilentStdio {
    int saved_out = -1, saved_err = -1;
    SilentStdio() {
#ifndef _WIN32
        fflush(stdout);
        fflush(stderr);
        int devnull = open("/dev/null", O_WRONLY);
        if (devnull >= 0) {
            saved_out = dup(STDOUT_FILENO);
            saved_err = dup(STDERR_FILENO);
            dup2(devnull, STDOUT_FILENO);
            dup2(devnull, STDERR_FILENO);
            close(devnull);
        }
#endif
    }
    ~SilentStdio() {
#ifndef _WIN32
        if (saved_out >= 0) {
            dup2(saved_out, STDOUT_FILENO);
            dup2(saved_err, STDERR_FILENO);
            close(saved_out);
            close(saved_err);
        }
#endif
    }
    SilentStdio(const SilentStdio&) = delete;
    SilentStdio& operator=(const SilentStdio&) = delete;
};

}  // namespace

bool sycl_backend_init() {
    std::lock_guard<std::mutex> lock(g_mutex);
    if (g_queue) return true;
    std::string err;
    {
        SilentStdio silence;
        try {
            sycl::device dev(sycl::gpu_selector_v);
            // In-order queue: memcpy/parallel_for/memcpy run in submission order.
            g_queue = new sycl::queue(dev, sycl::property::queue::in_order());
            g_dev_name = dev.get_info<sycl::info::device::name>();
            g_dev_is_cpu = dev.is_cpu();
            try { g_dev_driver = dev.get_info<sycl::info::device::driver_version>(); }
            catch (...) { g_dev_driver = "?"; }
            try { g_dev_units = dev.get_info<sycl::info::device::max_compute_units>(); }
            catch (...) { g_dev_units = 0; }
            try {
                auto total = dev.get_info<sycl::info::device::global_mem_size>();
                g_dev_mem_mb = total / (1024ull * 1024ull);
            } catch (...) {
                g_dev_mem_mb = 0;   // deprecated/unsupported on some runtimes
            }
        } catch (const sycl::exception& e) {
            err = e.what();
            g_queue = nullptr;
        }
    }  // stdio restored here
    if (!g_queue) {
        fprintf(stderr, "SYCL: no usable GPU device (%s)\n", err.c_str());
        return false;
    }
    return true;
}

bool sycl_ready() { return g_queue != nullptr; }

const char* sycl_device_name() { return g_dev_name.c_str(); }

void sycl_print_gpu_info() {
    if (!g_queue && !sycl_backend_init()) {
        fprintf(stderr, "GPU:  (none detected)\n");
        return;
    }
    fprintf(stderr, "GPU:  %s (SYCL", g_dev_name.c_str());
    if (g_dev_is_cpu) fprintf(stderr, ", CPU device");
    if (g_dev_mem_mb) fprintf(stderr, ", %llu MB", g_dev_mem_mb);
    if (g_dev_units) fprintf(stderr, ", %u CUs", g_dev_units);
    if (!g_dev_driver.empty()) fprintf(stderr, ", driver %s", g_dev_driver.c_str());
    fprintf(stderr, ")\n");
}

bool sycl_matmul_supported(int ggml_type, int N, int K) {
    if (!g_queue) return false;
    // GEMV offload only pays off for substantial work; small projections
    // (e.g. n_heads=16 beta/alpha) stay on the CPU.
    if ((int64_t)N * K < 4 * 1024 * 1024) return false;
    switch (ggml_type) {
        case GGML_TYPE_F32:
        case GGML_TYPE_F16:
        case GGML_TYPE_BF16: return true;
        default: return false;   // block-quantized: CPU fused kernels for now
    }
}

bool sycl_matmul_gemv(float* out, const float* x, const void* w_host,
                      int ggml_type, int N, int K) {
    std::lock_guard<std::mutex> lock(g_mutex);
    if (!sycl_matmul_supported(ggml_type, N, K)) return false;

    const size_t esz = ggml_type_size(static_cast<GGMLType>(ggml_type));
    if (esz == 0) return false;
    void* dev_w = get_device_weight(w_host, (size_t)N * K * esz);
    if (!dev_w) return false;
    if (!ensure_scratch((size_t)K, (size_t)N)) return false;

    try {
        switch (ggml_type) {
            case GGML_TYPE_F32:
                launch_gemv(N, K, static_cast<const float*>(dev_w),
                            [](float v) { return v; }, x, out);
                break;
            case GGML_TYPE_F16:
                launch_gemv(N, K, reinterpret_cast<const uint16_t*>(dev_w),
                            [](uint16_t h) {
                                sycl::half hv;
                                memcpy(&hv, &h, sizeof(hv));
                                return static_cast<float>(hv);
                            }, x, out);
                break;
            case GGML_TYPE_BF16:
                launch_gemv(N, K, reinterpret_cast<const uint16_t*>(dev_w),
                            [](uint16_t v) { return bf16_bits_to_f32(v); },
                            x, out);
                break;
            default: return false;
        }
    } catch (const sycl::exception& e) {
        fprintf(stderr, "SYCL: gemv launch failed (%s)\n", e.what());
        return false;
    }
    return true;
}

void sycl_backend_free() {
    std::lock_guard<std::mutex> lock(g_mutex);
    if (!g_queue) return;
    for (auto& kv : g_weight_cache) sycl::free(kv.second, *g_queue);
    g_weight_cache.clear();
    if (g_x_dev) sycl::free(g_x_dev, *g_queue);
    if (g_out_dev) sycl::free(g_out_dev, *g_queue);
    g_x_dev = g_out_dev = nullptr;
    g_x_cap = g_out_cap = 0;
    delete g_queue;
    g_queue = nullptr;
}
