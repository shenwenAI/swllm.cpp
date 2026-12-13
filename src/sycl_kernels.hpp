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

// ---- v2: fully device-resident forward ----
// All pointers are USM device pointers owned by the caller (Model).  Ops are
// enqueued on the in-order queue and DO NOT synchronize: a whole token is
// submitted as one stream of work and synced once via sy_wait(), so the CPU
// stays idle while the GPU drains the pipeline.  Host<->device transfers are
// explicit (sy_h2d / sy_d2h) once per token.
bool  sy_ready();                                   // device-resident path usable
void* sy_alloc(size_t bytes);                       // nullptr on failure
void  sy_free(void* p);
void  sy_zero(void* p, size_t bytes);               // async memset
void  sy_h2d(void* dst, const void* src, size_t bytes);   // async
void  sy_d2h(void* dst, const void* src, size_t bytes);   // async
void  sy_d2d(void* dst, const void* src, size_t bytes);   // async, device-device
void  sy_wait();                                    // drain queue; throws on error
void* sy_weight(const void* host, size_t bytes);
// As sy_weight, but allowed to change the on-device layout for a type that
// benefits from it (Q6_K is padded to an 8-aligned stride). Callers must use
// this rather than sy_weight for weight tensors handed to sy_gemv.
void* sy_weight_typed(const void* host, size_t bytes, int ggml_type);
// Upload an already-dequantized F32 buffer and record its effective device type,
// so sy_gemv dispatches it to the F32 kernel regardless of the file's own type.
void* sy_upload_f32(const float* host, size_t nelems);
void  sy_register_dev_type(const void* dev_ptr, int type);    // lazily upload, cached by ptr

// out[N] = W[N,K] @ x[K]; x,out device fp32; w device in ggml_type.
void sy_gemv(void* out, const float* x, const void* w, int ggml_type, int N, int K);

// ---- CUDA-graph support --------------------------------------------------
// Defined in cuda_sy.cu and only referenced from LLM_USE_CUDA builds, so the
// SYCL and Vulkan backends do not need to provide them. Nothing here changes an
// existing sy_* signature: forward_sycl is shared by all three backends and two
// of them cannot be compiled on this machine, so the graph path is additive.
void  sy_stage_params(int pos, int T);   // write the pinned mirror only
void  sy_push_params();                  // enqueue its H2D (capturable)
void  sy_set_graph_tcap(int maxT);       // grid bound for T-dependent kernels
void  sy_set_rope_style(bool neox);      // half-split vs interleaved pairing
void  sy_stage_emb(const void* src, size_t bytes);
void  sy_push_emb(void* dst, size_t bytes);
void  sy_kv_write(void* kv, const float* k, const float* v, int slot, long MS, int kvd);
bool  sy_graph_begin();
void* sy_graph_end();                    // nullptr if capture/instantiate failed
void  sy_graph_launch(void* exec);
void  sy_graph_destroy(void* exec);
// out row r = rmsnorm(in row r) * w[n]; w device fp32 [n], shared across rows.
void sy_rmsnorm(void* out, const float* in, const float* w, int rows, int n, float eps);
// in-place l2 normalize rows (FLA eps=1e-6).
void sy_l2norm(void* a, int rows, int n);
void sy_add(void* out, const float* a, const float* b, int n);       // out=a+b
void sy_bias_add(void* a, const float* bias, int n);                 // a += bias[n] (broadcast)
void sy_mul_rows(void* a, const float* w, int rows, int cols);       // a[r][c] *= w[c]
void sy_gate_sigmoid(void* y, const float* g, int n);                // y *= sigmoid(g)
void sy_gate_silu(void* y, const float* g, int n);                   // y *= silu(g)
void sy_silu_mul(void* a, const float* b, int n);                    // a = silu(a)*b
void sy_softplus(void* a, int n);                                    // a = log1p(exp(a))
void sy_sigmoid(void* a, int n);                                     // a = sigmoid(a)
void sy_neg_exp_mul(void* g, const float* a_log, int n);             // g[h] = -exp(A_log[h]) * g[h]
// neox-style partial rope on fp32 device buffers; freqs device [rot/2].
void sy_rope(void* q, void* k, int nq, int nk, int head_dim, int rot,
             int pos, const float* freqs);
// attention over device kv cache (layout [T][kv_dim] per layer, fp32):
//   scores[h][t] = dot(q[h], kv_k[t][kvh])*scale  (t=0..T-1)
void sy_attn_scores(void* scores, const float* q, const float* kv_k,
                    int nheads, int kv_mul, int head_dim, int kv_dim, int T, float scale);
void sy_attn_softmax(void* scores, int nheads, int T);
void sy_attn_av(void* out, const float* scores, const float* kv_v,
                int nheads, int kv_mul, int head_dim, int kv_dim, int T);
// depthwise causal conv1d over full mixed_qkv + SiLU, in place;
// state [channels][width] device, weights device fp32 [channels][width].
void sy_conv_gdn(void* qkv, float* state, const float* wdev, int channels, int width);
// GDN delta-rule per head (S slab [kd*vd], g = log-decay per head):
//   pred[j]   = exp(g[h]) * sum_i S[i][j]*k[i]
//   S[i][j]   = S[i][j]*exp(g[h]) + k[i]*(v[j]-pred[j])*beta[h]
//   y[j]      = scale * sum_i S[i][j]*q[i]
void sy_gdn_pred(void* pred, const float* S, const float* k, const float* g,
                 int nh, int kd, int vd);
void sy_gdn_update(void* S, const float* k, const float* pred, const float* v,
                   const float* beta, const float* g, int nh, int kd, int vd);
void sy_gdn_read(void* y, const float* S, const float* q, int nh, int kd, int vd,
                 float scale);

int sy_topk(const float* logits, int V, int cap, int* ids_host, float* vals_host);
// dst[h*cols+i] = src[(h/(rows/groups))*cols+i]: expand `groups` rows to
// `rows` rows by repeat-interleave (GQA key/query head -> v-head layout).
void sy_gather(void* dst, const float* src, int rows, int cols, int groups);
