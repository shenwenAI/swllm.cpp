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

// ================= v2: device-resident forward pipeline =================
// All ops enqueue on the in-order queue WITHOUT waiting; Model submits one
// token's full forward and calls sy_wait() once at the end.

bool sy_ready() { return g_queue != nullptr; }

void* sy_alloc(size_t bytes) { return sycl::malloc_device(bytes, *g_queue); }
void  sy_free(void* p) { if (p) sycl::free(p, *g_queue); }
void  sy_zero(void* p, size_t bytes) { g_queue->memset(p, 0, bytes); }
void  sy_h2d(void* d, const void* s, size_t b) { g_queue->memcpy(d, s, b); }
void  sy_d2h(void* d, const void* s, size_t b) { g_queue->memcpy(d, s, b); }
void  sy_wait() { g_queue->wait_and_throw(); }

void* sy_weight(const void* host, size_t bytes) {
    std::lock_guard<std::mutex> lock(g_mutex);
    return get_device_weight(host, bytes);
}

template <typename WT, typename DEQ>
static void gemv_dev(float* out, const float* x, const WT* w, int N, int K, DEQ deq) {
    constexpr int RG = 64;
    g_queue->parallel_for(
        sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(N) * RG),
                          sycl::range<1>(RG)),
        [=](sycl::nd_item<1> it) {
            const size_t n = it.get_group(0);
            const WT* row = w + n * (size_t)K;
            float acc = 0.0f;
            const int tid = it.get_local_id(0);
            for (int k = tid * 4; k + 3 < K; k += RG * 4) {
                acc += deq(row[k]) * x[k] + deq(row[k + 1]) * x[k + 1] +
                       deq(row[k + 2]) * x[k + 2] + deq(row[k + 3]) * x[k + 3];
            }
            for (int k = (K / (RG * 4)) * (RG * 4) + tid; k < K; k += RG) {
                acc += deq(row[k]) * x[k];
            }
            acc = sycl::reduce_over_group(it.get_group(), acc, sycl::plus<float>());
            if (tid == 0) out[n] = acc;
        });
}

void sy_gemv(void* out, const float* x, const void* w, int ggml_type, int N, int K) {
    if (ggml_type == GGML_TYPE_F32)
        gemv_dev(static_cast<float*>(out), x, static_cast<const float*>(w), N, K,
                 [](float v) { return v; });
    else if (ggml_type == GGML_TYPE_BF16)
        gemv_dev(static_cast<float*>(out), x, reinterpret_cast<const uint16_t*>(w), N, K,
                 [](uint16_t v) { return bf16_bits_to_f32(v); });
    else if (ggml_type == GGML_TYPE_F16)
        gemv_dev(static_cast<float*>(out), x, reinterpret_cast<const uint16_t*>(w), N, K,
                 [](uint16_t h) { sycl::half hv; memcpy(&hv, &h, sizeof(hv)); return (float)hv; });
}

void sy_rmsnorm(void* out, const float* in, const float* w, int rows, int n, float eps) {
    float* o = static_cast<float*>(out);
    constexpr int RG = 64;
    g_queue->parallel_for(
        sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(rows) * RG),
                          sycl::range<1>(RG)),
        [=](sycl::nd_item<1> it) {
            const size_t r = it.get_group(0);
            const float* row = in + r * (size_t)n;
            float* orow = o + r * (size_t)n;
            const int tid = it.get_local_id(0);
            float ss = 0.0f;
            for (int i = tid; i < n; i += RG) { float v = row[i]; ss += v * v; }
            ss = sycl::reduce_over_group(it.get_group(), ss, sycl::plus<float>());
            const float scale = sycl::rsqrt(ss / n + eps);
            for (int i = tid; i < n; i += RG) orow[i] = row[i] * scale * w[i];
        });
}

void sy_l2norm(void* a_, int rows, int n) {
    float* a = static_cast<float*>(a_);
    constexpr int RG = 64;
    g_queue->parallel_for(
        sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(rows) * RG),
                          sycl::range<1>(RG)),
        [=](sycl::nd_item<1> it) {
            const size_t r = it.get_group(0);
            float* row = a + r * (size_t)n;
            const int tid = it.get_local_id(0);
            float ss = 0.0f;
            for (int i = tid; i < n; i += RG) { float v = row[i]; ss += v * v; }
            ss = sycl::reduce_over_group(it.get_group(), ss, sycl::plus<float>());
            const float scale = sycl::rsqrt(ss + 1e-6f);
            for (int i = tid; i < n; i += RG) row[i] *= scale;
        });
}

void sy_add(void* out, const float* a, const float* b, int n) {
    float* o = static_cast<float*>(out);
    g_queue->parallel_for(static_cast<size_t>(n), [=](sycl::id<1> i) {
        o[i[0]] = a[i[0]] + b[i[0]];
    });
}

void sy_bias_add(void* a, const float* bias, int n) {
    float* x = static_cast<float*>(a);
    g_queue->parallel_for(static_cast<size_t>(n), [=](sycl::id<1> i) {
        x[i[0]] += bias[i[0]];
    });
}

void sy_mul_rows(void* a, const float* w, int rows, int cols) {
    float* x = static_cast<float*>(a);
    g_queue->parallel_for(static_cast<size_t>(rows) * cols, [=](sycl::id<1> i) {
        x[i[0]] *= w[i[0] % cols];
    });
}

void sy_gate_sigmoid(void* y, const float* g, int n) {
    float* v = static_cast<float*>(y);
    g_queue->parallel_for(static_cast<size_t>(n), [=](sycl::id<1> i) {
        float s = g[i[0]];
        v[i[0]] *= 1.0f / (1.0f + sycl::exp(-s));
    });
}

void sy_gate_silu(void* y, const float* g, int n) {
    float* v = static_cast<float*>(y);
    g_queue->parallel_for(static_cast<size_t>(n), [=](sycl::id<1> i) {
        float s = g[i[0]];
        v[i[0]] *= s / (1.0f + sycl::exp(-s));
    });
}

void sy_silu_mul(void* a, const float* b, int n) {
    float* v = static_cast<float*>(a);
    g_queue->parallel_for(static_cast<size_t>(n), [=](sycl::id<1> i) {
        float x = v[i[0]];
        v[i[0]] = x / (1.0f + sycl::exp(-x)) * b[i[0]];
    });
}

void sy_softplus(void* a, int n) {
    float* v = static_cast<float*>(a);
    g_queue->parallel_for(static_cast<size_t>(n), [=](sycl::id<1> i) {
        float x = v[i[0]];
        v[i[0]] = x > 20.0f ? x : sycl::log1p(sycl::exp(x));
    });
}

void sy_sigmoid(void* a, int n) {
    float* v = static_cast<float*>(a);
    g_queue->parallel_for(static_cast<size_t>(n), [=](sycl::id<1> i) {
        v[i[0]] = 1.0f / (1.0f + sycl::exp(-v[i[0]]));
    });
}

void sy_neg_exp_mul(void* g, const float* a_log, int n) {
    float* v = static_cast<float*>(g);
    g_queue->parallel_for(static_cast<size_t>(n), [=](sycl::id<1> i) {
        v[i[0]] = -sycl::exp(a_log[i[0]]) * v[i[0]];
    });
}

void sy_rope(void* q_, void* k_, int nq, int nk, int head_dim, int rot,
             int pos, const float* freqs) {
    float* q = static_cast<float*>(q_);
    float* k = static_cast<float*>(k_);
    const int half = rot / 2;
    const int hq = nq / head_dim, hk = nk / head_dim;
    g_queue->parallel_for(static_cast<size_t>(hq + hk) * half, [=](sycl::id<1> idx) {
        float* base; int head, i;
        const int j = idx[0];
        if (j < hq * half) { base = q; head = j / half; i = j % half; }
        else { base = k; int o = j - hq * half; head = o / half; i = o % half; }
        float* r = base + (size_t)head * head_dim;
        float ang = (float)pos * freqs[i];
        float c = sycl::cos(ang), s = sycl::sin(ang);
        float x0 = r[i], x1 = r[i + half];
        r[i] = x0 * c - x1 * s;
        r[i + half] = x1 * c + x0 * s;
    });
}

void sy_attn_scores(void* scores_, const float* q, const float* kv_k,
                    int nheads, int kv_mul, int head_dim, int kv_dim, int T,
                    float scale) {
    float* scores = static_cast<float*>(scores_);
    constexpr int RG = 64;
    g_queue->parallel_for(
        sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(nheads) * T * RG),
                          sycl::range<1>(RG)),
        [=](sycl::nd_item<1> it) {
            const size_t g = it.get_group(0);
            const int t = static_cast<int>(g % T), h = static_cast<int>(g / T);
            const float* qh = q + (size_t)h * head_dim;
            const float* kt = kv_k + (size_t)t * kv_dim + (h / kv_mul) * head_dim;
            float acc = 0.0f;
            const int tid = it.get_local_id(0);
            for (int d = tid; d < head_dim; d += RG) acc += qh[d] * kt[d];
            acc = sycl::reduce_over_group(it.get_group(), acc, sycl::plus<float>());
            if (tid == 0) scores[(size_t)h * T + t] = acc * scale;
        });
}

void sy_attn_softmax(void* scores_, int nheads, int T) {
    float* scores = static_cast<float*>(scores_);
    g_queue->parallel_for(static_cast<size_t>(nheads), [=](sycl::id<1> idx) {
        float* row = scores + (size_t)idx[0] * T;
        float m = row[0];
        for (int t = 1; t < T; t++) m = sycl::fmax(m, row[t]);
        float s = 0.0f;
        for (int t = 0; t < T; t++) { row[t] = sycl::exp(row[t] - m); s += row[t]; }
        const float inv = 1.0f / s;
        for (int t = 0; t < T; t++) row[t] *= inv;
    });
}

void sy_attn_av(void* out_, const float* scores, const float* kv_v,
                int nheads, int kv_mul, int head_dim, int kv_dim, int T) {
    float* out = static_cast<float*>(out_);
    g_queue->parallel_for(static_cast<size_t>(nheads) * head_dim, [=](sycl::id<1> idx) {
        const int j = idx[0];
        const int hd = j % head_dim, h = j / head_dim;
        const float* sc = scores + (size_t)h * T;
        const float* vb = kv_v + (size_t)(h / kv_mul) * head_dim + hd;
        float acc = 0.0f;
        for (int t = 0; t < T; t++) acc += sc[t] * vb[(size_t)t * kv_dim];
        out[j] = acc;
    });
}

void sy_conv_gdn(void* qkv_, float* state, const float* wdev, int channels, int width) {
    float* qkv = static_cast<float*>(qkv_);
    g_queue->parallel_for(static_cast<size_t>(channels), [=](sycl::id<1> idx) {
        const int d = idx[0];
        float* cs = state + (size_t)d * width;
        for (int w = 0; w < width - 1; w++) cs[w] = cs[w + 1];
        cs[width - 1] = qkv[d];
        const float* cw = wdev + (size_t)d * width;
        float acc = 0.0f;
        for (int w = 0; w < width; w++) acc += cw[w] * cs[w];
        qkv[d] = acc / (1.0f + sycl::exp(-acc));   // + SiLU
    });
}

void sy_gdn_pred(void* pred_, const float* S, const float* k, const float* g,
                 int nh, int kd, int vd) {
    float* pred = static_cast<float*>(pred_);
    g_queue->parallel_for(static_cast<size_t>(nh) * vd, [=](sycl::id<1> idx) {
        const int j = idx[0] % vd, h = idx[0] / vd;
        const float* Sh = S + (size_t)h * kd * vd;
        const float* kh = k + (size_t)h * kd;
        float acc = 0.0f;
        for (int i = 0; i < kd; i++) acc += Sh[(size_t)i * vd + j] * kh[i];
        pred[idx[0]] = acc * sycl::exp(g[h]);
    });
}

void sy_gdn_update(void* S_, const float* k, const float* pred, const float* v,
                   const float* beta, const float* g, int nh, int kd, int vd) {
    float* S = static_cast<float*>(S_);
    g_queue->parallel_for(static_cast<size_t>(nh) * kd, [=](sycl::id<1> idx) {
        const int i = idx[0] % kd, h = idx[0] / kd;
        float* Sh = S + (size_t)h * kd * vd + (size_t)i * vd;
        const float d = sycl::exp(g[h]);
        const float ki = k[(size_t)h * kd + i];
        const float b = beta[h];
        for (int j = 0; j < vd; j++) {
            const float u = (v[(size_t)h * vd + j] - pred[(size_t)h * vd + j]) * b;
            Sh[j] = Sh[j] * d + ki * u;
        }
    });
}

void sy_gdn_read(void* y_, const float* S, const float* q, int nh, int kd, int vd,
                 float scale) {
    float* y = static_cast<float*>(y_);
    g_queue->parallel_for(static_cast<size_t>(nh) * vd, [=](sycl::id<1> idx) {
        const int j = idx[0] % vd, h = idx[0] / vd;
        const float* Sh = S + (size_t)h * kd * vd;
        const float* qh = q + (size_t)h * kd;
        float acc = 0.0f;
        for (int i = 0; i < kd; i++) acc += Sh[(size_t)i * vd + j] * qh[i];
        y[idx[0]] = acc * scale;
    });
}

// ---- GPU top-k logits (histogram-threshold + gather) ----
// Returns the `cap` largest (value,id) pairs of a device fp32 logits array,
// compacted to host buffers. Three tiny D2H reads, no full-vocab copy/sort
// on the host. Exact up to the superset guarantee the sampler needs
// (penalties only demote, so a generous cap is a safe superset of the
// post-penalty top-k).
// Top-k logits on device via histogram threshold + gather, using only TWO
// host round-trips (DPC++ queue.wait() busy-spins CPU, so minimizing syncs is
// what actually lowers decode CPU).  Buffers are laid out so related values
// are contiguous:
//   d_sc : [bins:TOPK_BINS][max bits][gmax...]            (read1 = bins+max)
//   d_out: [n][ids:cap][vals:cap]                         (read2 = all three)
static void* d_topk_scratch = nullptr;   // ints: bins+max, then floats: gmax
static int   d_topk_scr_n = 0;           // gmax capacity (floats)
constexpr int TOPK_BINS = 4096;
constexpr float TOPK_SPAN = 160.0f;

int sy_topk(const float* logits, int V, int cap, int* ids_host, float* vals_host) {
    if (V <= 0 || cap <= 0) return 0;
    if (cap > 4096) cap = 4096;
    const int ngroups = (V + 255) / 256;
    if (d_topk_scr_n < ngroups || !d_topk_scratch) {
        if (d_topk_scratch) sycl::free(d_topk_scratch, *g_queue);
        size_t bytes = (size_t)(TOPK_BINS + 1) * 4 + (size_t)ngroups * 4;
        d_topk_scratch = sycl::malloc_device(bytes, *g_queue);
        d_topk_scr_n = ngroups;
    }
    int*   d_bins = static_cast<int*>(d_topk_scratch);
    float* d_max  = reinterpret_cast<float*>(d_bins + TOPK_BINS);
    float* d_gmax = d_max + 1;

    static void* d_out = nullptr; static int d_out_cap = 0;
    if (d_out_cap < cap) {
        if (d_out) sycl::free(d_out, *g_queue);
        // [n:1][ids:cap][vals:cap]
        d_out = sycl::malloc_device((size_t)(1 + 2 * cap) * 4, *g_queue);
        d_out_cap = cap;
    }
    int*   d_n    = static_cast<int*>(d_out);
    int*   d_ids  = d_n + 1;
    float* d_vals = reinterpret_cast<float*>(d_ids + cap);

    g_queue->memset(d_bins, 0, (size_t)TOPK_BINS * 4);
    g_queue->memset(d_n, 0, 4);

    // 1. per-group max, then global max (no host sync)
    g_queue->parallel_for(
        sycl::nd_range<1>(sycl::range<1>((size_t)ngroups * 256), sycl::range<1>(256)),
        [=](sycl::nd_item<1> it) {
            const int g = it.get_group(0), tid = it.get_local_id(0);
            int i = g * 256 + tid;
            float v = (i < V) ? logits[i] : -1e30f;
            v = sycl::reduce_over_group(it.get_group(), v, sycl::maximum<float>());
            if (tid == 0) d_gmax[g] = v;
        });
    g_queue->parallel_for(
        sycl::nd_range<1>(sycl::range<1>(256), sycl::range<1>(256)),
        [=](sycl::nd_item<1> it) {
            const int tid = it.get_local_id(0);
            float v = -1e30f;
            for (int i = tid; i < ngroups; i += 256) v = sycl::fmax(v, d_gmax[i]);
            v = sycl::reduce_over_group(it.get_group(), v, sycl::maximum<float>());
            if (tid == 0) d_max[0] = v;
        });

    // 2. histogram over [max-SPAN, max] (device reads max, no host needed yet)
    g_queue->parallel_for(
        sycl::nd_range<1>(sycl::range<1>((size_t)ngroups * 256), sycl::range<1>(256)),
        [=](sycl::nd_item<1> it) {
            const int i = it.get_global_id(0);
            if (i >= V) return;
            float x = logits[i];
            float hi = d_max[0];
            if (x >= hi - TOPK_SPAN) {
                int b = static_cast<int>((x - (hi - TOPK_SPAN)) / TOPK_SPAN * TOPK_BINS);
                if (b >= TOPK_BINS) b = TOPK_BINS - 1;
                if (b < 0) b = 0;
                using AR = sycl::atomic_ref<int, sycl::memory_order::relaxed,
                                            sycl::memory_scope::device,
                                            sycl::access::address_space::global_space>;
                AR(d_bins[b]).fetch_add(1);
            }
        });

    // READ #1: bins + max in one shot (contiguous)
    int host_sc[TOPK_BINS + 1];
    g_queue->memcpy(host_sc, d_bins, (size_t)(TOPK_BINS + 1) * 4).wait();
    float hi;
    { int bits = host_sc[TOPK_BINS]; memcpy(&hi, &bits, 4); }
    const float lo_edge = hi - TOPK_SPAN;
    float t = lo_edge;
    {
        long acc = 0;
        for (int b = TOPK_BINS - 1; b >= 0; b--) {
            acc += host_sc[b];
            if (acc >= cap) { t = lo_edge + (float)b * (TOPK_SPAN / TOPK_BINS); break; }
        }
    }

    // 3. gather all logits >= t (clamped to cap slots)
    g_queue->parallel_for(
        sycl::nd_range<1>(sycl::range<1>((size_t)ngroups * 256), sycl::range<1>(256)),
        [=](sycl::nd_item<1> it) {
            const int i = it.get_global_id(0);
            if (i >= V) return;
            float x = logits[i];
            if (x >= t) {
                using AR2 = sycl::atomic_ref<int, sycl::memory_order::relaxed,
                                             sycl::memory_scope::device,
                                             sycl::access::address_space::global_space>;
                int pos = AR2(*d_n).fetch_add(1);
                if (pos < cap) { d_ids[pos] = i; d_vals[pos] = x; }
            }
        });

    // READ #2: n + ids + vals in one contiguous copy
    static int host_out[1 + 2 * 4096];
    g_queue->memcpy(host_out, d_n, (size_t)(1 + 2 * cap) * 4).wait();
    int n = host_out[0];
    if (n > cap) n = cap;   // overshot ties; any subset is valid
    const int* g_ids = host_out + 1;
    const float* g_vals = reinterpret_cast<const float*>(host_out + 1 + cap);
    for (int i = 0; i < n; i++) { ids_host[i] = g_ids[i]; vals_host[i] = g_vals[i]; }
    return n;
}

void sy_gather(void* dst, const float* src, int rows, int cols, int groups) {
    float* d = static_cast<float*>(dst);
    const int ratio = rows / groups;
    g_queue->parallel_for(static_cast<size_t>(rows) * cols, [=](sycl::id<1> idx) {
        const int j = idx[0] % cols, h = idx[0] / cols;
        d[idx[0]] = src[(static_cast<size_t>(h / ratio) * cols) + j];
    });
}
