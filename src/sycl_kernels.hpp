// Host-callable API for the SYCL (Intel GPU) backend.
//
// The implementation lives in sycl_kernels.cpp and is compiled with
// `icpx -fsycl`.  This header intentionally contains NO SYCL types so it can
// be included from ordinary translation units (main.cpp, tensor.h) that are
// compiled without -fsycl.
//
// Design (v1): transformer weights are uploaded to the device once (lazily,
// on first use of each tensor) and every large matvec (out[N] = W[N,K] @ x[K])
// runs as a GPU GEMV kernel; the activations themselves stay in host memory.
// Small ops (RMSNorm, RoPE, softmax, attention, GDN recurrence, elementwise)
// stay on the CPU.  sycl_matmul_gemv() returns false when offloading is not
// profitable/possible, so the caller can fall back to the CPU kernel.

#pragma once
#include <cstddef>
#include <cstdint>

// Initialize the GPU queue.  Returns true on success (idempotent).
bool sycl_backend_init();

// True after a successful sycl_backend_init().
bool sycl_ready();

// Human-readable device name (static buffer, "" when not ready).
const char* sycl_device_name();

// Print GPU model + memory + compute units + driver to stderr, matching the
// CUDA backend's cuda_print_gpu_info() format.
void sycl_print_gpu_info();

// True when a GEMV of this GGML weight type and shape is a good candidate
// for GPU offload (supported type, device ready, work large enough).
bool sycl_matmul_supported(int ggml_type, int N, int K);

// out[N] = W[N,K] @ x[K], with W lazily uploaded to the device.
// ggml_type is the integer GGMLType value of W.  Returns false (no side
// effects) when offload is unsupported or the launch failed; callers should
// then run their CPU path.
bool sycl_matmul_gemv(float* out, const float* x, const void* w_host,
                      int ggml_type, int N, int K);

// Free all device allocations (weights cache + scratch).
void sycl_backend_free();
