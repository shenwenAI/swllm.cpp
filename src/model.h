#ifndef LLM_MODEL_H
#define LLM_MODEL_H

// LLaMA-style transformer model for inference.
// Loads weights from GGUF files or HuggingFace SafeTensors and runs forward
// pass on CPU or GPU.  Supports standard transformer and hybrid architectures
// (Qwen3.5 GatedDeltaNet + attention).

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "gguf.h"
#include "tensor.h"
#include "hf_loader.h"
#include "tokenizer.h"
#include "sampler.h"

// ---- GatedDeltaNet helpers ----

inline float sigmoid_f(float x) { return 1.0f / (1.0f + expf(-x)); }
inline float silu_f(float x) { return x / (1.0f + expf(-x)); }
inline float softplus_f(float x) { return x > 20.0f ? x : log1pf(expf(x)); }

// ---- Model configuration ----

struct ModelConfig {
    std::string architecture;
    int vocab_size = 0;
    int hidden_size = 0;        // embedding dimension
    int intermediate_size = 0;  // feed-forward hidden size
    int num_layers = 0;
    int num_heads = 0;
    int num_kv_heads = 0;       // for GQA (grouped query attention)
    int max_seq_len = 2048;
    float rms_norm_eps = 1e-5f;
    float rope_theta = 10000.0f;
    int head_dim = 0;           // derived: hidden_size / num_heads
    int kv_dim = 0;             // derived: head_dim * num_kv_heads
    bool qkv_bias = false;      // Qwen3-style QKV bias
    bool rope_neox = false;     // neox-style (halved) RoPE for Qwen models
    float partial_rotary_factor = 1.0f;  // Qwen3.5: 0.25
    int rope_dim = 0;           // derived: head_dim * partial_rotary_factor

    // Qwen3.5 hybrid architecture
    bool is_hybrid = false;     // true for Qwen3.5 (mix of attention + GatedDeltaNet)
    std::vector<std::string> layer_types;  // "full_attention" or "linear_attention"
    int linear_key_head_dim = 0;
    int linear_value_head_dim = 0;
    int linear_num_key_heads = 0;
    int linear_num_value_heads = 0;
    int linear_conv_kernel_dim = 0;

    // MoE (Mixture of Experts) parameters
    bool is_moe = false;
    int num_experts = 0;
    int num_experts_per_tok = 0;
    int moe_intermediate_size = 0;
    int shared_expert_intermediate_size = 0;
};

// ---- Transformer weights ----

struct LayerWeights {
    float* attn_norm = nullptr;     // [hidden_size]
    QuantWeight wq;                 // [num_heads * head_dim, hidden_size]
    QuantWeight wq_gate;            // [num_heads * head_dim, hidden_size]
                                    // (Qwen3.5: attn_q fuses query+gate, split at load)
    QuantWeight wk;                 // [num_kv_heads * head_dim, hidden_size]
    QuantWeight wv;                 // [num_kv_heads * head_dim, hidden_size]
    QuantWeight wo;                 // [hidden_size, num_heads * head_dim]
    float* bq = nullptr;            // [num_heads * head_dim] (optional, Qwen3)
    float* bk = nullptr;            // [num_kv_heads * head_dim] (optional, Qwen3)
    float* bv = nullptr;            // [num_kv_heads * head_dim] (optional, Qwen3)
    float* attn_q_norm = nullptr;   // [head_dim] (optional, Qwen3 QK-norm)
    float* attn_k_norm = nullptr;   // [head_dim] (optional, Qwen3 QK-norm)
    float* ffn_norm = nullptr;      // [hidden_size]
    QuantWeight w_gate;             // [intermediate_size, hidden_size]
    QuantWeight w_up;               // [intermediate_size, hidden_size]
    QuantWeight w_down;             // [hidden_size, intermediate_size]

    // Qwen3.5 GatedDeltaNet (linear attention) layer weights
    std::string layer_type;         // "full_attention" or "linear_attention"
    QuantWeight w_qkv;              // [key_dim*2 + value_dim, hidden_size] (fused QKV)
    QuantWeight w_attn_gate;        // [value_dim, hidden_size] (gate z projection)
    QuantWeight w_ssm_beta;         // [num_v_heads, hidden_size]
    QuantWeight w_ssm_alpha;        // [num_v_heads, hidden_size]
    float* ssm_a = nullptr;         // [num_v_heads] (decay parameter)
    QuantWeight w_ssm_conv1d;       // [value_dim, 1, conv_width]
    float* ssm_conv1d_data = nullptr; // [value_dim * conv_width] dequantized
    QuantWeight w_ssm_dt;           // [num_v_heads, hidden_size]
    float* ssm_dt_bias = nullptr;   // [num_v_heads] (Qwen3.5: ssm_dt.bias)
    QuantWeight w_ssm_out;          // [hidden_size, value_dim]
    float* ssm_norm = nullptr;      // [value_dim]
};

struct ModelWeights {
    // Embedding table, left in the file's own type.  Only one row (hidden_size
    // floats) is ever needed at a time, so it is dequantized on demand via
    // Model::embedding_row() instead of being materialized as F32 -- for
    // Qwen3.5-0.8B that table was 1017 MB resident and read ~4 KB per token.
    QuantWeight token_embd_q;
    float* token_embd = nullptr;    // [vocab_size, hidden_size] F32, HF load path only
    float* output_norm = nullptr;   // [hidden_size]
    QuantWeight output;             // [vocab_size, hidden_size]
    std::vector<LayerWeights> layers;
};

// ---- KV Cache ----

struct KVCache {
    std::vector<float> key_cache;   // [num_layers, max_seq_len, kv_dim]
    std::vector<float> value_cache; // [num_layers, max_seq_len, kv_dim]
    int max_seq_len = 0;
    int kv_dim = 0;
    int num_layers = 0;

    void init(int layers, int seq_len, int dim) {
        num_layers = layers;
        max_seq_len = seq_len;
        kv_dim = dim;
        key_cache.resize(static_cast<size_t>(layers) * seq_len * dim, 0.0f);
        value_cache.resize(static_cast<size_t>(layers) * seq_len * dim, 0.0f);
    }

    // Grow capacity while preserving stored rows.  The layout is
    // [layer][pos][kv_dim], so each layer's row block moves to a new stride and
    // has to be copied block-wise (one memcpy per layer, not per row).
    void grow(int new_seq_len) {
        if (new_seq_len <= max_seq_len || kv_dim <= 0) return;
        size_t rows = static_cast<size_t>(new_seq_len) * kv_dim;
        std::vector<float> nk(rows * num_layers, 0.0f);
        std::vector<float> nv(rows * num_layers, 0.0f);
        size_t old_bytes = static_cast<size_t>(max_seq_len) * kv_dim * sizeof(float);
        for (int l = 0; l < num_layers; l++) {
            memcpy(nk.data() + static_cast<size_t>(l) * rows,
                   key_cache.data() + static_cast<size_t>(l) * max_seq_len * kv_dim,
                   old_bytes);
            memcpy(nv.data() + static_cast<size_t>(l) * rows,
                   value_cache.data() + static_cast<size_t>(l) * max_seq_len * kv_dim,
                   old_bytes);
        }
        key_cache.swap(nk);
        value_cache.swap(nv);
        max_seq_len = new_seq_len;
    }

    float* key(int layer, int pos) {
        return key_cache.data() + (static_cast<size_t>(layer) * max_seq_len + pos) * kv_dim;
    }

    float* value(int layer, int pos) {
        return value_cache.data() + (static_cast<size_t>(layer) * max_seq_len + pos) * kv_dim;
    }

    void clear() {
        std::fill(key_cache.begin(), key_cache.end(), 0.0f);
        std::fill(value_cache.begin(), value_cache.end(), 0.0f);
    }
};

// ---- GatedDeltaNet recurrent state (per linear attention layer) ----

struct LinearAttentionState {
    std::vector<float> recurrent;     // [num_v_heads, key_head_dim, value_head_dim]
    std::vector<float> conv_state;    // [value_dim, conv_width]
    int num_v_heads = 0;
    int key_head_dim = 0;
    int value_head_dim = 0;
    int conv_width = 0;
    int value_dim = 0;

    // qkv_ch: number of conv channels (2*key_dim + value_dim for Qwen3.5,
    // where the conv1d covers the full mixed_qkv projection; 0 = value only)
    void init(int nv, int kd, int vd, int cw, int qkv_ch = 0) {
        num_v_heads = nv;
        key_head_dim = kd;
        value_head_dim = vd;
        conv_width = cw;
        value_dim = nv * vd;
        recurrent.assign(static_cast<size_t>(nv) * kd * vd, 0.0f);
        int chans = qkv_ch > 0 ? qkv_ch : value_dim;
        conv_state.assign(static_cast<size_t>(chans) * cw, 0.0f);
    }

    void clear() {
        std::fill(recurrent.begin(), recurrent.end(), 0.0f);
        std::fill(conv_state.begin(), conv_state.end(), 0.0f);
    }

    // Pointer to recurrent state for head h: [key_head_dim, value_head_dim]
    float* head_state(int h) {
        return recurrent.data() +
               static_cast<size_t>(h) * key_head_dim * value_head_dim;
    }

    // Pointer to conv history for channel d: [conv_width]
    float* channel_conv(int d) {
        return conv_state.data() + static_cast<size_t>(d) * conv_width;
    }
};

// ---- Transformer model ----

class Model {
public:
    ModelConfig config;
    ModelWeights weights;
    KVCache kv_cache;
    Tokenizer tokenizer;
    Compute compute;
    GGUFFile gguf;

    // HuggingFace format support
    SafeTensorsFile safetensors;
    HFModelConfig hf_config;
    bool is_hf_model = false;

    // Dequantized weight storage
    std::vector<std::vector<float>> weight_storage;
    // Raw byte storage for native-format weight splits (e.g. Qwen3.5 fused Q+gate)
    std::vector<std::vector<uint8_t>> byte_storage;

    // Scratch buffers for inference
    std::vector<float> x;       // [hidden_size] current hidden state
    std::vector<float> xb;      // [hidden_size] buffer
    std::vector<float> xb2;     // [hidden_size] buffer
    std::vector<float> q;       // [num_heads * head_dim]
    std::vector<float> qgate;   // [num_heads * head_dim] Qwen3.5 attn output gate
    std::vector<float> k;       // [num_kv_heads * head_dim]
    std::vector<float> v;       // [num_kv_heads * head_dim]
    std::vector<float> att;     // [num_heads, ctx_cap]

    // Allocated sequence capacity, separate from config.max_seq_len which is the
    // model's *logical* context ceiling (16384 by default).  Sizing everything to
    // the ceiling cost ~1.6 GB of fp32 KV plus the device mirror up front, for a
    // chat that uses 60 positions.  Capacity starts small and grows when a run
    // declares how long it will be (reserve_ctx) or when forward() is about to
    // write past the end (which also makes an over-long session stop cleanly
    // instead of writing out of bounds -- pos was never bounded before).
    //
    // INVARIANT: every structure that uses a position as a stride must read
    // ctx_cap, never config.max_seq_len: KVCache (host), att, and on the device
    // side syf.kv and syf.scores.
    int ctx_cap = 0;
    static const int CTX_INIT_CAP = 512;      // grown on demand; also the floor

    // Set when a forward could not be run because the sequence reached the
    // model's context limit. Callers check this to end a run cleanly. It is a
    // flag rather than a nullptr return because forward() also returns null for a
    // deliberate "compute the state, skip the LM head" prefill call -- conflating
    // those two made the prefill loop stop after the first token.
    bool context_full = false;
    std::vector<float> hb;      // [intermediate_size]
    std::vector<float> hb2;     // [intermediate_size]
    std::vector<float> logits;  // [vocab_size]
    std::vector<float> emb_scratch;   // one dequantized embedding row (see embedding_row)
    std::vector<float> rope_freqs; // [head_dim/2] precomputed RoPE frequencies

    // GatedDeltaNet recurrent states and scratch buffers (hybrid models only)
    std::vector<LinearAttentionState> linear_states;  // per-layer state
    std::vector<float> gdn_qkv;      // [key_dim * 2 + value_dim]
    std::vector<float> gdn_z;        // [value_dim] gate
    std::vector<float> gdn_beta;     // [num_v_heads]
    std::vector<float> gdn_alpha;    // [num_v_heads]
    std::vector<float> gdn_dt;       // [num_v_heads]
    std::vector<float> gdn_y;        // [value_dim] output
    std::vector<float> gdn_conv_out; // [value_dim] conv output
    std::vector<float> gdn_pred;     // [value_head_dim] prediction buffer

    explicit Model(Backend backend) : compute(backend) {}

    // Thread count for OpenMP regions whose loop bodies call compute.*
    // (rmsnorm/softmax on the CUDA/SYCL backends take a global device
    // mutex; 96 spinning worker threads fighting that mutex made CUDA
    // decode 27x SLOWER than single-threaded on A100). Pure-CPU loops
    // (attention dot products, GDN recurrence) keep full parallelism.
    // One row of the embedding table as fp32, dequantized on demand.  Returns
    // `dim` floats either straight out of the table (F32) or from emb_scratch.
    // Lives outside the GPU backend guard because the CPU forward needs it too.
    const float* embedding_row(int token, int dim) {
        const QuantWeight& e = weights.token_embd_q;
        if (!e.data || token < 0) return nullptr;
        if (e.type == GGML_TYPE_F32)
            return static_cast<const float*>(e.data) + static_cast<size_t>(token) * dim;
        size_t blk = ggml_block_size(e.type), bsz = ggml_type_size(e.type);
        if (!blk || !bsz || static_cast<size_t>(dim) % blk) return nullptr;
        const uint8_t* raw = static_cast<const uint8_t*>(e.data) +
                             static_cast<size_t>(token) * (dim / blk) * bsz;
        emb_scratch.resize(dim);
        dequantize(raw, emb_scratch.data(), dim, e.type);
        return emb_scratch.data();
    }

    // ctx_cap = allocated capacity; see the member comment.
    void init_ctx_cap() {
        ctx_cap = config.max_seq_len < CTX_INIT_CAP ? config.max_seq_len : CTX_INIT_CAP;
        if (ctx_cap < 1) ctx_cap = 1;
    }

    // Make room for `seq_len` positions by moving the position-strided buffers.
    // Must be called between tokens -- it reallocates exactly what a position
    // indexes into.  New buffers are allocated before any old one is freed, so
    // running out of memory leaves the previous (smaller but self-consistent)
    // stride in place instead of mixing two layouts.
    bool grow_ctx(int seq_len) {
        if (seq_len <= ctx_cap) return true;
        if (seq_len > config.max_seq_len) return false;    // past the model itself
#ifdef LLM_USE_CUDA
        // The graph baked in the old kv/scores addresses; drop it so the next
        // decode token re-captures against the new buffers.
        if (syf.graph_exec) { sy_graph_destroy(syf.graph_exec); syf.graph_exec = nullptr; }
        syf.graph_warm = false;
#endif
        // Grow geometrically.  Growing to exactly seq_len reallocated and copied
        // the whole cache on *every* token once the limit was hit (O(n^2) and a log
        // line per token -- caught by the 700-token regression run).
        int n = ctx_cap * 2;
        if (n < seq_len) n = seq_len;
        if (n > config.max_seq_len) n = config.max_seq_len;

#if defined(LLM_USE_SYCL) || defined(LLM_USE_CUDA) || defined(LLM_USE_VULKAN)
        if (syf.active) {
            const int kvd = config.kv_dim;
            sy_wait();                          // nothing may be in flight
            float* nk = nullptr;
            float* nsc = nullptr;
            if (syf.nfull > 0)
                nk = static_cast<float*>(sy_alloc(
                    static_cast<size_t>(syf.nfull) * 2 * n * kvd * 4));
            nsc = static_cast<float*>(sy_alloc(
                static_cast<size_t>(config.num_heads) * n * 4));
            if ((syf.nfull > 0 && !nk) || !nsc) {
                if (nk) sy_free(nk);
                if (nsc) sy_free(nsc);
                fprintf(stderr, "  Context growth skipped: no device memory left\n");
                return false;
            }
            // old device layout [slot][2][ctx_cap][kvd] -> [slot][2][n][kvd]
            //
            // Both sides are device memory, so this must be a device copy. It
            // used to be a host memcpy, which dereferenced device pointers and
            // segfaulted on the first prompt longer than ctx_cap.
            for (int s = 0; s < syf.nfull; s++) {
                for (int h = 0; h < 2; h++) {
                    const float* src = syf.kv +
                        ((static_cast<size_t>(s) * 2 + h) * ctx_cap) * kvd;
                    float* dst = nk + ((static_cast<size_t>(s) * 2 + h) * n) * kvd;
#ifdef LLM_USE_CUDA
                    sy_d2d(dst, src, static_cast<size_t>(ctx_cap) * kvd * sizeof(float));
#else
                    // SYCL/Vulkan: sy_h2d is their queue copy primitive. Not
                    // buildable here, so this keeps their previous call shape
                    // rather than swapping in an untested API.
                    sy_h2d(dst, src, static_cast<size_t>(ctx_cap) * kvd * sizeof(float));
#endif
                }
            }
#ifdef LLM_USE_CUDA
            sy_d2d(nsc, syf.scores,
                   static_cast<size_t>(config.num_heads) * ctx_cap * sizeof(float));
#else
            sy_h2d(nsc, syf.scores,
                   static_cast<size_t>(config.num_heads) * ctx_cap * sizeof(float));
#endif
            sy_wait();   // copies must land before the old buffers are freed
            sy_free(syf.kv);
            sy_free(syf.scores);
            syf.kv = nk;
            syf.scores = nsc;
        }
#endif
        kv_cache.grow(n);
        att.resize(static_cast<size_t>(config.num_heads) * n);
        const int old = ctx_cap;
        ctx_cap = n;
        fprintf(stderr, "  Context capacity: %d -> %d positions\n", old, n);
        return true;
    }

    // Size the caches for a known workload (prompt + generation length) so a
    // short run never allocates the model's whole context window.
    bool reserve_ctx(int seq_len) { return grow_ctx(seq_len); }

    // Debug aid (SWLLM_DEBUG_VEC=1): fingerprint a vector so the CPU and device
    // forwards of the same token can be diffed without dumping megabytes.
    void dbg_vec(const char* tag, const float* p, size_t n) const {
        static const bool on = getenv("SWLLM_DEBUG_VEC") != nullptr;
        if (!on || !p) return;
        double s = 0, q = 0; int am = 0;
        for (size_t i = 0; i < n; i++) {
            s += p[i]; q += (double)p[i] * p[i];
            if (p[i] > p[am]) am = (int)i;
        }
        fprintf(stderr, "[vecdbg] %-8s n=%zu sum=%.5f rms=%.5f argmax=%d val=%.5f\n",
                tag, n, s, sqrt(q / (double)n), am, p[am]);
    }

#if defined(LLM_USE_SYCL) || defined(LLM_USE_CUDA) || defined(LLM_USE_VULKAN)
    // Same fingerprint, but for a vector that lives in device memory. dbg_vec
    // walks its pointer on the host, so passing it a device address segfaults --
    // which is what SWLLM_DEBUG_VEC=1 did on every device-path run.
    void dbg_vec_dev(const char* tag, const float* dptr, size_t n) const {
        static const bool on = getenv("SWLLM_DEBUG_VEC") != nullptr;
        if (!on || !dptr) return;
        std::vector<float> h(n);
        sy_d2h(h.data(), dptr, n * sizeof(float));
        sy_wait();
        dbg_vec(tag, h.data(), n);
    }
#endif

    inline int region_threads() const {
#ifdef LLM_USE_OPENMP
        // Device-resident forward: device calls serialize on a mutex, and
        // spinning teams on small per-head loops cost more than they save.
        // CPU backend: GEMV/norm loops are bandwidth-bound; beyond ~16
        // threads OpenMP team overhead dominates on big (96-core) hosts.
        //
        // Keyed on syf.active rather than the backend enum: with --gpu but a
        // weight type the device pipeline does not implement (Q3_K, Q4_0, the
        // IQ series, mixed-type UD-* files), init_sycl_forward bails and the
        // scalar CPU forward runs instead. Testing the enum left that path
        // single-threaded -- the worst of both worlds, and it made those cells
        // look like a slow GPU rather than an unthreaded CPU fallback.
#if defined(LLM_USE_SYCL) || defined(LLM_USE_CUDA) || defined(LLM_USE_VULKAN)
        // syf only exists in GPU-enabled builds, and in a CPU-only build
        // compute.backend can never be non-CPU, so guarding this out is
        // behaviour-preserving there.
        if (compute.backend != Backend::CPU && syf.active) return 1;
#endif
        int t = omp_get_max_threads();
        return t > 16 ? 16 : (t > 1 ? t : 1);
#else
        return 1;
#endif
    }

#if defined(LLM_USE_SYCL) || defined(LLM_USE_CUDA) || defined(LLM_USE_VULKAN)
    // ---- Device-resident forward state (v2 GPU pipeline) ----
    // Activations, KV cache mirror (full-attention layers only) and GDN
    // recurrent states live on the GPU.  One token = one async submission
    // with a single sync at the end (embedding H2D in, logits D2H out).
    struct SyFwd {
        bool active = false;
        float *x = nullptr, *xb = nullptr, *xb2 = nullptr;
        float *q = nullptr, *k = nullptr, *v = nullptr, *qgate = nullptr;
        float *hb = nullptr, *hb2 = nullptr;
        float *scores = nullptr, *logits = nullptr, *freqs = nullptr;
        float *ones = nullptr;                      // fallback norm weight
        float *kv = nullptr;                    // [nfull][max_seq][kv_dim] k|v
        float *gS = nullptr, *gconv = nullptr;  // per-linear-layer states
        float *gqkv = nullptr, *gz = nullptr, *gbeta = nullptr;
        float *galpha = nullptr, *gy = nullptr, *gpred = nullptr;
        float *gq2 = nullptr, *gk2 = nullptr;   // GQA head-expansion buffers
        bool gqa = false;
        int nfull = 0, nlin = 0;
        std::vector<int> full_slot, lin_slot;   // layer -> device buffer slot
#ifdef LLM_USE_CUDA
        void* graph_exec = nullptr;   // instantiated whole-token graph
        bool  graph_warm = false;     // one eager decode token has run
        int   graph_tcap = 0;         // positions the captured grid covers
#endif
    };
    SyFwd syf;

    static size_t sy_wq_bytes(const QuantWeight& w, int N, int K) {
        size_t blk = ggml_block_size(w.type), bsz = ggml_type_size(w.type);
        if (blk == 0 || bsz == 0 || (size_t)K % blk) return 0;
        return static_cast<size_t>(N) * (static_cast<size_t>(K) / blk) * bsz;
    }

    bool init_sycl_forward() {
        if (compute.backend != Backend::SYCL && compute.backend != Backend::CUDA &&
            compute.backend != Backend::VULKAN)
            return false;
        if (!sycl_backend_init()) return false;
        const int dim = config.hidden_size, hd = config.head_dim;
        const int nh = config.num_heads;
        (void)0;  // nkv is only used by forward_sycl, not by this eligibility check
        // Gate the device pipeline only on what it genuinely cannot do. Both RoPE
        // pairings are implemented on the device now, so rope style is no longer a
        // reason to refuse -- previously this turned `rope_neox` into an implicit
        // architecture whitelist and every llama/gemma/mistral GGUF ran the CPU
        // forward under --gpu. MoE stays excluded: no backend has an MoE forward.
#ifdef LLM_USE_CUDA
        // CUDA implements both pairings, so only the genuinely unsupported cases
        // are refused here.
        if (config.is_moe || hd <= 0) return false;
        sy_set_rope_style(config.rope_neox);
#else
        // SYCL and Vulkan still implement only the half-split pairing and cannot
        // be compiled on this machine, so they keep the previous conservative
        // gate rather than admitting models their rope kernel would corrupt.
        if (!config.rope_neox || config.is_moe || hd <= 0) return false;
#endif
        auto ok_t = [](GGMLType t) {
            // F32/F16/BF16 everywhere; K-quant GEMV kernels exist on CUDA/Vulkan.
            if (t == GGML_TYPE_F32 || t == GGML_TYPE_F16 || t == GGML_TYPE_BF16)
                return true;
#if defined(LLM_USE_CUDA)
            // CUDA additionally accepts anything tensor.h can dequantize: dqw()
            // expands those to F32 once at upload time, so a file containing e.g.
            // Q4_0 or Q5_0 tensors still gets the device pipeline instead of
            // silently running the CPU forward under --gpu.
            return t == GGML_TYPE_Q8_0 || t == GGML_TYPE_Q4_K || t == GGML_TYPE_Q6_K ||
                   t == GGML_TYPE_Q5_K || t == GGML_TYPE_Q4_0 || t == GGML_TYPE_Q5_0 ||
                   t == GGML_TYPE_Q4_1 || t == GGML_TYPE_Q5_1 ||
                   t == GGML_TYPE_Q2_K || t == GGML_TYPE_Q3_K ||
                   t == GGML_TYPE_F8_E4M3 || t == GGML_TYPE_F8_E5M2;
#elif defined(LLM_USE_VULKAN)
            return t == GGML_TYPE_Q8_0 || t == GGML_TYPE_Q4_K || t == GGML_TYPE_Q6_K || t == GGML_TYPE_Q5_K;
#else
            return false;
#endif
        };
        if (!ok_t(weights.output.type)) {
            fprintf(stderr, "  Device-resident forward: unsupported output "
                            "weight type %d, falling back\n", (int)weights.output.type);
            return false;
        }
        for (size_t li = 0; li < weights.layers.size(); li++) {
            LayerWeights& lw = weights.layers[li];
            const QuantWeight* ws[] = {&lw.wq, &lw.wq_gate, &lw.wk, &lw.wv, &lw.wo,
                                       &lw.w_gate, &lw.w_up, &lw.w_down, &lw.w_qkv,
                                       &lw.w_attn_gate, &lw.w_ssm_beta, &lw.w_ssm_alpha,
                                       &lw.w_ssm_out};
            for (int k = 0; k < 13; k++) {
                if (ws[k]->valid() && !ok_t(ws[k]->type)) {
                    fprintf(stderr, "  Device-resident forward: unsupported "
                                    "weight type %d (layer %zu), falling back\n",
                            (int)ws[k]->type, li);
                    return false;
                }
            }
        }
        const size_t nqb = static_cast<size_t>(nh) * hd;          // query rows
        const size_t kvd = static_cast<size_t>(config.kv_dim);
        const size_t MS = static_cast<size_t>(ctx_cap);   // allocated stride, not the model ceiling
        // slot maps
        syf.full_slot.assign(config.num_layers, -1);
        syf.lin_slot.assign(config.num_layers, -1);
        int fs = 0, ls = 0;
        size_t gdim_s = 0, gconv_s = 0;   // per linear layer element counts
        int n_vh = 0, kd_h = 0, vd_h = 0, qkv_rows = 0, cw = 0;
        for (int l = 0; l < config.num_layers; l++) {
            bool linear = config.layer_types.size() > (size_t)l &&
                          config.layer_types[l] == "linear_attention" &&
                          !weights.layers[l].wq.valid();
            if (linear) syf.lin_slot[l] = ls++;
            else syf.full_slot[l] = fs++;
        }
        syf.nfull = fs; syf.nlin = ls;
        if (ls > 0) {
            n_vh = config.linear_num_value_heads > 0 ? config.linear_num_value_heads : 0;
            kd_h = config.linear_key_head_dim; vd_h = config.linear_value_head_dim;
            cw = config.linear_conv_kernel_dim;
            int n_kh = config.linear_num_key_heads > 0 ? config.linear_num_key_heads : n_vh;
            if (n_vh <= 0 || n_kh <= 0 || n_vh % n_kh) {
                fprintf(stderr, "  Device-resident forward: unsupported GDN "
                                "v/k head ratio %d/%d, falling back\n", n_vh, n_kh);
                return false;
            }
            syf.gqa = (n_vh != n_kh);
            qkv_rows = 2 * n_kh * kd_h + n_vh * vd_h;
            if (n_vh <= 0 || kd_h <= 0 || vd_h <= 0 || cw <= 0) return false;
            gdim_s = static_cast<size_t>(n_vh) * kd_h * vd_h;
            gconv_s = static_cast<size_t>(qkv_rows) * cw;
        }
        auto A = [&](void** p, size_t bytes) {
            *p = sy_alloc(bytes); return *p != nullptr;
        };
        bool ok = true;
        ok = ok && A((void**)&syf.x, dim * 4) && A((void**)&syf.xb, dim * 4)
            && A((void**)&syf.xb2, nqb * 4)
            && A((void**)&syf.q, nqb * 4) && A((void**)&syf.qgate, nqb * 4)
            && A((void**)&syf.k, kvd * 4) && A((void**)&syf.v, kvd * 4)
            && A((void**)&syf.hb, config.intermediate_size * 4)
            && A((void**)&syf.hb2, config.intermediate_size * 4)
            && A((void**)&syf.scores, static_cast<size_t>(nh) * MS * 4)
            && A((void**)&syf.logits, config.vocab_size * 4);
        if (ok && fs > 0)
            ok = A((void**)&syf.kv, static_cast<size_t>(fs) * MS * kvd * 2 * 4);
        if (ok && ls > 0) {
            ok = ok && A((void**)&syf.gS, static_cast<size_t>(ls) * gdim_s * 4)
                      && A((void**)&syf.gconv, static_cast<size_t>(ls) * gconv_s * 4)
                      && A((void**)&syf.gqkv, qkv_rows * 4)
                      && A((void**)&syf.gz, static_cast<size_t>(n_vh) * vd_h * 4)
                      && A((void**)&syf.gbeta, n_vh * 4)
                      && A((void**)&syf.galpha, n_vh * 4)
                      && A((void**)&syf.gy, static_cast<size_t>(n_vh) * vd_h * 4)
                      && A((void**)&syf.gpred, static_cast<size_t>(n_vh) * vd_h * 4)
                      && (!syf.gqa ||
                          (A((void**)&syf.gq2, static_cast<size_t>(n_vh) * kd_h * 4) &&
                           A((void**)&syf.gk2, static_cast<size_t>(n_vh) * kd_h * 4)));
        }
        std::vector<float> ones_host;
        if (ok) {
            ok = A((void**)&syf.freqs, rope_freqs.size() * 4)
               && A((void**)&syf.ones, dim * 4);
            if (ok) {
                sy_h2d(syf.freqs, rope_freqs.data(), rope_freqs.size() * 4);
                ones_host.assign(dim, 1.0f);
                sy_h2d(syf.ones, ones_host.data(), dim * 4);
            }
        }
        if (!ok) {
            // release whatever got allocated
            sy_free(syf.ones);
            sy_free(syf.gq2); sy_free(syf.gk2);
            sy_free(syf.gpred); sy_free(syf.gy); sy_free(syf.galpha);
            sy_free(syf.gbeta); sy_free(syf.gz); sy_free(syf.gqkv);
            sy_free(syf.gconv); sy_free(syf.gS); sy_free(syf.kv);
            sy_free(syf.freqs); sy_free(syf.logits); sy_free(syf.scores);
            sy_free(syf.hb2); sy_free(syf.hb); sy_free(syf.v); sy_free(syf.k);
            sy_free(syf.qgate); sy_free(syf.q); sy_free(syf.xb2);
            sy_free(syf.xb); sy_free(syf.x);
            fprintf(stderr, "  Device-resident forward: out of device memory, "
                            "falling back\n");
            return false;
        }
        if (syf.gS) sy_zero(syf.gS, static_cast<size_t>(ls) * gdim_s * 4);
        if (syf.gconv) sy_zero(syf.gconv, static_cast<size_t>(ls) * gconv_s * 4);
        sy_wait();
        syf.active = true;
#ifdef LLM_USE_CUDA
        // The attn_scores grid is baked in at capture time, so cap how far a
        // replayed graph may run; past that the eager path takes over (still
        // correct, just not graphed). grow_ctx drops the graph because it moves
        // kv/scores out from under it.
        syf.graph_tcap = static_cast<int>(MS < 2048 ? MS : 2048);
        sy_set_graph_tcap(syf.graph_tcap);
        syf.graph_exec = nullptr;
        syf.graph_warm = false;
#endif
        fprintf(stderr, "  Device-resident forward: active (%.0f MB on GPU)\n",
                (static_cast<double>(sy_wq_bytes(weights.output, config.vocab_size, dim))
                 + (double)(syf.nfull ? MS * kvd * 2 * 4ull * syf.nfull : 0)
                 + (double)(syf.nlin ? (gdim_s + 0) * 4ull * syf.nlin : 0)
                 + (double)config.vocab_size * 4) / (1024.0 * 1024.0));
        return true;
    }

#ifdef LLM_USE_CUDA
    // Types the device GEMV kernels read natively. Anything else is expanded to
    // F32 once and cached here, keyed by the host pointer (stable for the life of
    // the model), so the expansion never repeats per token.
    static bool sy_native_type(GGMLType t) {
        return t == GGML_TYPE_F32 || t == GGML_TYPE_F16 || t == GGML_TYPE_BF16 ||
               t == GGML_TYPE_Q8_0 || t == GGML_TYPE_Q4_K || t == GGML_TYPE_Q5_K ||
               t == GGML_TYPE_Q6_K;
    }
    std::unordered_map<const void*, void*> f32_weight_cache;

    void* dqw_f32_expand(const QuantWeight& w, int N, int K) {
        auto it = f32_weight_cache.find(w.data);
        if (it != f32_weight_cache.end()) return it->second;
        const size_t nelems = static_cast<size_t>(N) * static_cast<size_t>(K);
        if (nelems == 0) return nullptr;
        std::vector<float> tmp(nelems);
        dequantize(w.data, tmp.data(), static_cast<int64_t>(nelems), w.type);
        void* d = sy_upload_f32(tmp.data(), nelems);
        if (d) f32_weight_cache.emplace(w.data, d);
        return d;
    }
#endif

    void* dqw(const QuantWeight& w, int N, int K) {
#ifdef LLM_USE_CUDA
        // typed: lets the CUDA backend pad Q6_K to an 8-aligned block stride so
        // its kernel can use word loads instead of 16 byte loads per lane.
        if (sy_native_type(w.type))
            return sy_weight_typed(w.data, sy_wq_bytes(w, N, K), (int)w.type);
        // No native kernel for this format: expand to F32 so the model still runs
        // on the GPU. sy_upload_f32 registers the buffer's effective type, so the
        // sy_gemv call sites keep passing w.type and get the F32 kernel anyway.
        void* d = dqw_f32_expand(w, N, K);
        if (d) return d;
        return sy_weight_typed(w.data, sy_wq_bytes(w, N, K), (int)w.type);
#else
        return sy_weight(w.data, sy_wq_bytes(w, N, K));
#endif
    }
    float* dnorm(float* p, int n) { return static_cast<float*>(sy_weight(p, (size_t)n * 4)); }

    // Runs one token on the device pipeline. `capturing` means the calls are
    // being recorded into a CUDA graph rather than executed, so anything that
    // would synchronize or read back results has to be skipped.
    float* forward_sycl_body(int token, int pos, bool need_logits, bool capturing) {
        const int dim = config.hidden_size, hd = config.head_dim;
        const int nh = config.num_heads, nkv = config.num_kv_heads;
        const int kv_mul = nh / nkv;
        const int nq = nh * hd, kvd = config.kv_dim;
        const int MS = ctx_cap, V = config.vocab_size;
        const float eps = config.rms_norm_eps;
        const float attn_scale = 1.0f / sqrtf(static_cast<float>(hd));
        // int dims for GDN (fixed per model)
        const int n_kh_g = config.linear_num_key_heads > 0
                               ? config.linear_num_key_heads
                               : config.linear_num_value_heads;
        const int kd_h = config.linear_key_head_dim, vd_h = config.linear_value_head_dim;
        const int qkv_rows = 2 * n_kh_g * kd_h
                             + config.linear_num_value_heads * vd_h;
        const int cw = config.linear_conv_kernel_dim;
        const float* emb = embedding_row(token, dim);
        if (!emb) return logits.data();      // validated at load; cannot happen
#ifdef LLM_USE_CUDA
        sy_push_params();     // H2D of pos/T; recorded as a graph node
        // The row itself was staged into pinned memory by forward_sycl, so this
        // only enqueues the copy -- which is what makes it a graph node.
        sy_push_emb(syf.x, static_cast<size_t>(dim) * 4);
#else
        sy_h2d(syf.x, emb, static_cast<size_t>(dim) * 4);
#endif
        for (int l = 0; l < config.num_layers; l++) {
            const LayerWeights& lw = weights.layers[l];
            sy_rmsnorm(syf.xb, syf.x, dnorm(lw.attn_norm, dim), 1, dim, eps);
            const bool full = (lw.layer_type != "linear_attention") || lw.wq.valid();
            if (full) {
                sy_gemv(syf.q, syf.xb, dqw(lw.wq, nq, dim), lw.wq.type, nq, dim);
                const bool gated = lw.wq_gate.valid();
                if (gated)
                    sy_gemv(syf.qgate, syf.xb, dqw(lw.wq_gate, nq, dim),
                            lw.wq_gate.type, nq, dim);
                sy_gemv(syf.k, syf.xb, dqw(lw.wk, kvd, dim), lw.wk.type, kvd, dim);
                sy_gemv(syf.v, syf.xb, dqw(lw.wv, kvd, dim), lw.wv.type, kvd, dim);
                if (lw.bq) sy_bias_add(syf.q, dnorm(lw.bq, nq), nq);
                if (lw.bk) sy_bias_add(syf.k, dnorm(lw.bk, kvd), kvd);
                if (lw.bv) sy_bias_add(syf.v, dnorm(lw.bv, kvd), kvd);
                if (lw.attn_q_norm)
                    sy_rmsnorm(syf.q, syf.q, dnorm(lw.attn_q_norm, hd), nh, hd, eps);
                if (lw.attn_k_norm)
                    sy_rmsnorm(syf.k, syf.k, dnorm(lw.attn_k_norm, hd), nkv, hd, eps);
                sy_rope(syf.q, syf.k, nq, kvd, hd, config.rope_dim, pos, syf.freqs);
#ifdef LLM_USE_CUDA
                // Offset taken from d_params on the device: a host-computed
                // pointer here would freeze one position into the graph.
                sy_kv_write(syf.kv, syf.k, syf.v, syf.full_slot[l],
                            static_cast<long>(MS), kvd);
#else
                float* kb = syf.kv + ((size_t)syf.full_slot[l] * 2 * MS + pos) * kvd;
                float* vb = kb + (size_t)MS * kvd;
                sy_h2d(kb, syf.k, kvd * 4);            // device->device write
                sy_h2d(vb, syf.v, kvd * 4);
#endif
                const int T = pos + 1;
                sy_attn_scores(syf.scores, syf.q,
                               syf.kv + (size_t)syf.full_slot[l] * 2 * MS * kvd,
                               nh, kv_mul, hd, kvd, T, attn_scale);
                sy_attn_softmax(syf.scores, nh, T);
                sy_attn_av(syf.xb2, syf.scores,
                           syf.kv + ((size_t)syf.full_slot[l] * 2 + 1) * MS * kvd,
                           nh, kv_mul, hd, kvd, T);
                if (gated) sy_gate_sigmoid(syf.xb2, syf.qgate, nq);
                sy_gemv(syf.xb, syf.xb2, dqw(lw.wo, dim, nq), lw.wo.type, dim, nq);
                sy_add(syf.x, syf.x, syf.xb, dim);
            } else if (lw.w_qkv.valid() && config.linear_num_value_heads > 0) {
                const int gi = syf.lin_slot[l];
                const int nvh = config.linear_num_value_heads;
                float* S = syf.gS + (size_t)gi * nvh * kd_h * vd_h;
                float* cst = syf.gconv + (size_t)gi * qkv_rows * cw;
                sy_gemv(syf.gqkv, syf.xb, dqw(lw.w_qkv, qkv_rows, dim),
                        lw.w_qkv.type, qkv_rows, dim);
                sy_gemv(syf.gz, syf.xb, dqw(lw.w_attn_gate, nvh * vd_h, dim),
                        lw.w_attn_gate.type, nvh * vd_h, dim);
                sy_gemv(syf.gbeta, syf.xb, dqw(lw.w_ssm_beta, nvh, dim),
                        lw.w_ssm_beta.type, nvh, dim);
                sy_gemv(syf.galpha, syf.xb, dqw(lw.w_ssm_alpha, nvh, dim),
                        lw.w_ssm_alpha.type, nvh, dim);
                sy_conv_gdn(syf.gqkv, cst, dnorm(lw.ssm_conv1d_data, qkv_rows * cw),
                            qkv_rows, cw);
                sy_sigmoid(syf.gbeta, nvh);
                if (lw.ssm_dt_bias)
                    sy_add(syf.galpha, syf.galpha, dnorm(lw.ssm_dt_bias, nvh), nvh);
                sy_softplus(syf.galpha, nvh);
                sy_neg_exp_mul(syf.galpha, dnorm(lw.ssm_a, nvh), nvh);
                float* gq = syf.gqkv;
                float* gk = syf.gqkv + (size_t)n_kh_g * kd_h;
                float* gv = syf.gqkv + (size_t)2 * n_kh_g * kd_h;
                sy_l2norm(gq, n_kh_g, kd_h);
                sy_l2norm(gk, n_kh_g, kd_h);
                // GQA (e.g. 9B: 32 v-heads share 16 k-heads): expand q/k to the
                // v-head layout with a gather; 1:1 models read the buffers direct.
                float* qsrc = gq;
                float* ksrc = gk;
                if (syf.gqa) {
                    sy_gather(syf.gq2, gq, nvh, kd_h, n_kh_g);
                    sy_gather(syf.gk2, gk, nvh, kd_h, n_kh_g);
                    qsrc = syf.gq2;
                    ksrc = syf.gk2;
                }
                sy_gdn_pred(syf.gpred, S, ksrc, syf.galpha, nvh, kd_h, vd_h);
                sy_gdn_update(S, ksrc, syf.gpred, gv, syf.gbeta, syf.galpha,
                              nvh, kd_h, vd_h);
                const float qs = 1.0f / sqrtf(static_cast<float>(kd_h));
                sy_gdn_read(syf.gy, S, qsrc, nvh, kd_h, vd_h, qs);
                // gated RMSNorm: rmsnorm(y)*ssm_norm, then *= silu(z)
                sy_rmsnorm(syf.gy, syf.gy,
                           lw.ssm_norm ? dnorm(lw.ssm_norm, vd_h) : syf.ones,
                           nvh, vd_h, eps);
                sy_gate_silu(syf.gy, syf.gz, nvh * vd_h);
                sy_gemv(syf.xb, syf.gy, dqw(lw.w_ssm_out, dim, nvh * vd_h),
                        lw.w_ssm_out.type, dim, nvh * vd_h);
                sy_add(syf.x, syf.x, syf.xb, dim);
            }
            // FFN
            sy_rmsnorm(syf.xb, syf.x, dnorm(lw.ffn_norm, dim), 1, dim, eps);
            sy_gemv(syf.hb, syf.xb, dqw(lw.w_gate, config.intermediate_size, dim),
                    lw.w_gate.type, config.intermediate_size, dim);
            sy_gemv(syf.hb2, syf.xb, dqw(lw.w_up, config.intermediate_size, dim),
                    lw.w_up.type, config.intermediate_size, dim);
            sy_silu_mul(syf.hb, syf.hb2, config.intermediate_size);
            sy_gemv(syf.xb, syf.hb, dqw(lw.w_down, dim, config.intermediate_size),
                    lw.w_down.type, dim, config.intermediate_size);
            sy_add(syf.x, syf.x, syf.xb, dim);
        }
        // The LM head is the single largest matmul in the model (for a tied
        // Qwen3.5-0.8B it is 508 MB of BF16 / 209 MB of Q6_K per call), and during
        // prefill only the LAST position's logits are ever read. Skipping it for
        // the other positions removes most of the prompt-processing traffic.
        if (!need_logits) {
            if (!capturing) sy_wait();
            return nullptr;
        }
        sy_rmsnorm(syf.x, syf.x, dnorm(weights.output_norm, dim), 1, dim, eps);
        sy_gemv(syf.logits, syf.x, dqw(weights.output, V, dim),
                weights.output.type, V, dim);
        sy_d2h(logits.data(), syf.logits, static_cast<size_t>(V) * 4);
        if (!capturing) {
            // Synchronizing inside a capture is illegal, and dbg_vec reads host
            // memory the D2H has not landed in yet.
            sy_wait();
            dbg_vec_dev("h_dev", syf.x, dim);          // device memory
            dbg_vec("logits_dev", logits.data(), V);    // already host side
        }
        return logits.data();
    }

#ifdef LLM_USE_CUDA
    // Whole-token CUDA graph: replay when one is live, capture on the second
    // decode token (the first runs eager so every lazily-uploaded weight -- the
    // LM head among them, which prefill skips -- is already resident, since
    // cudaMalloc during capture is illegal), and fall back to eager for prompts,
    // for positions past the capture bound, and if capture or instantiate fails.
    float* forward_sycl(int token, int pos, bool need_logits) {
        if (!syf.active) return forward_sycl_body(token, pos, need_logits, false);
        sy_stage_params(pos, pos + 1);
        const size_t emb_bytes = static_cast<size_t>(config.hidden_size) * 4;
        {   // stage the embedding row for this token whether or not we replay
            const float* emb = embedding_row(token, config.hidden_size);
            if (emb) sy_stage_emb(emb, emb_bytes);
        }
        static const bool gdbg = getenv("SWLLM_GRAPH_DEBUG") != nullptr;
        // Opt-in via SWLLM_GRAPH=1 so graph and eager can be A/B'd on one binary.
        // It defaults OFF because on this workload it measured neutral -- within
        // run-to-run noise on both 0.8B and 9B -- so the well-exercised eager path
        // stays the default. Decode here is bound by GPU-side per-kernel cost
        // across ~600 very small launches, not by host-side submission rate; a
        // graph removes the latter and not the former. Fusing the small
        // elementwise/GDN kernels is what would actually move this number.
        static const bool guse = [] {
            const char* e = getenv("SWLLM_GRAPH");
            return e && e[0] == '1';     // opt-in; measured neutral, see below
        }();
        const bool capturable = guse && need_logits && syf.graph_tcap > 0 &&
                                (pos + 1) <= syf.graph_tcap;
        if (capturable && syf.graph_exec) {
            if (gdbg) {
                static long replays = 0;
                if (++replays == 1) fprintf(stderr, "  [graph] replaying\n");
            }
            sy_graph_launch(syf.graph_exec);
            sy_wait();
            return logits.data();
        }
        if (capturable && syf.graph_warm) {
            if (sy_graph_begin()) {
                float* r = forward_sycl_body(token, pos, need_logits, true);
                syf.graph_exec = sy_graph_end();
                if (syf.graph_exec) {
                    if (getenv("SWLLM_GRAPH_DEBUG"))
                        fprintf(stderr, "  [graph] captured at pos=%d (tcap=%d)\n",
                                pos, syf.graph_tcap);
                    // Recording does not execute, so run the graph for this token.
                    sy_graph_launch(syf.graph_exec);
                    sy_wait();
                    return r;
                }
                if (getenv("SWLLM_GRAPH_DEBUG"))
                    fprintf(stderr, "  [graph] capture FAILED at pos=%d\n", pos);
                return forward_sycl_body(token, pos, need_logits, false);
            }
            return forward_sycl_body(token, pos, need_logits, false);
        }
        if (capturable) syf.graph_warm = true;
        return forward_sycl_body(token, pos, need_logits, false);
    }
#else
    float* forward_sycl(int token, int pos, bool need_logits) {
        return forward_sycl_body(token, pos, need_logits, false);
    }
#endif

    // Sample the next token with the top-k selection running on the GPU:
    // returns <0 when the device-resident path is not active (callers then
    // fall back to Sampler::sample over the host logits).
    int gpu_sample(Sampler& sampler, const std::vector<int>& recent_tokens,
                   const std::vector<int>& all_generated) {
        if (!syf.active) return -1;
        // A/B toggle for measurement: LLM_GPU_SAMPLE=0 forces host sampling.
        static const bool disable = []() {
            const char* e = getenv("LLM_GPU_SAMPLE");
            return e && e[0] == '0';
        }();
        if (disable) return -1;
        static constexpr int TOPK_CAP = 2048;
        if (static_cast<int>(sy_ids_.size()) < TOPK_CAP) {
            sy_ids_.resize(TOPK_CAP);
            sy_vals_.resize(TOPK_CAP);
        }
        const int n = sy_topk(syf.logits, config.vocab_size, TOPK_CAP,
                              sy_ids_.data(), sy_vals_.data());
        if (n <= 0) return -1;
        sy_ids_.resize(n);
        sy_vals_.resize(n);
        const int tok = sampler.sample_candidates(sy_ids_, sy_vals_,
                                                  recent_tokens, all_generated);
        sy_ids_.resize(TOPK_CAP);
        sy_vals_.resize(TOPK_CAP);
        return tok;
    }
    std::vector<int> sy_ids_;
    std::vector<float> sy_vals_;
#else
    // Host-only build: always fall back to host sampling.
    int gpu_sample(Sampler&, const std::vector<int>&, const std::vector<int>&) {
        return -1;
    }
#endif

    // Clear all recurrent state (KV cache + linear attention states)
    void clear_state() {
        context_full = false;   // a new conversation may run again
        kv_cache.clear();
        for (auto& s : linear_states) s.clear();
#if defined(LLM_USE_SYCL) || defined(LLM_USE_CUDA) || defined(LLM_USE_VULKAN)
        if (syf.active) {
            if (syf.gS)
                sy_zero(syf.gS, static_cast<size_t>(syf.nlin) *
                                config.linear_num_value_heads *
                                config.linear_key_head_dim *
                                config.linear_value_head_dim * 4);
            if (syf.gconv)
                sy_zero(syf.gconv, static_cast<size_t>(syf.nlin) *
                                (2 * config.linear_num_key_heads *
                                 config.linear_key_head_dim +
                                 config.linear_num_value_heads *
                                 config.linear_value_head_dim) *
                                config.linear_conv_kernel_dim * 4);
            sy_wait();
        }
#endif
    }

    bool load(const std::string& model_path, int context_override = 0) {
        fprintf(stderr, "Loading model from: %s\n", model_path.c_str());

        // Auto-detect format: directory = HuggingFace, file = GGUF
        if (is_directory(model_path)) {
            return load_from_hf(model_path, context_override);
        }

        if (!gguf.load(model_path)) {
            return false;
        }

        fprintf(stderr, "GGUF version: %u, tensors: %lu, metadata keys: %lu\n",
                gguf.version,
                static_cast<unsigned long>(gguf.tensor_count),
                static_cast<unsigned long>(gguf.metadata_kv_count));

        // Read model configuration from metadata
        if (!load_config()) return false;

        // Apply context length override
        apply_context_override(context_override);

        // Load tokenizer
        if (!tokenizer.load_from_gguf(gguf)) return false;

        // Allocate and load weights
        if (!load_weights()) return false;

        // Allocate inference buffers
        alloc_buffers();

        print_model_info();
        return true;
    }

    // Run forward pass for a single token at position pos.
    // Returns nullptr when the context is exhausted: pos used to be unbounded
    // against the allocated cache, so running past it wrote out of bounds rather
    // than failing.  Callers must handle nullptr by stopping the run.
    // need_logits=false computes and caches the state for this position but skips
    // the LM head; use it for every prefill token except the last.
    float* forward(int token, int pos, bool need_logits = true) {
        if (pos >= ctx_cap && !grow_ctx(pos + 1)) {
            if (!context_full) {
                fprintf(stderr, "\nContext exhausted at position %d (model limit %d); stopping.\n",
                        pos, config.max_seq_len);
            }
            context_full = true;
            return nullptr;
        }
#if defined(LLM_USE_SYCL) || defined(LLM_USE_CUDA) || defined(LLM_USE_VULKAN)
        if (syf.active) return forward_sycl(token, pos, need_logits);
#endif
        int dim = config.hidden_size;
        int kv_dim = config.kv_dim;
        int head_dim = config.head_dim;
        int num_heads = config.num_heads;
        int num_kv_heads = config.num_kv_heads;
        int kv_mul = num_heads / num_kv_heads; // GQA multiplier

        // Token embedding lookup (dequantized per row; the table stays native)
        const float* emb = embedding_row(token, dim);
        if (!emb) { fprintf(stderr, "Error: bad embedding lookup (token %d)\n", token); return logits.data(); }
        memcpy(x.data(), emb, dim * sizeof(float));

        // Process each transformer layer
        for (int l = 0; l < config.num_layers; l++) {
            const LayerWeights& lw = weights.layers[l];

            // Attention norm (applies to both full and linear attention layers)
            compute.rmsnorm(xb.data(), x.data(), lw.attn_norm, dim,
                            config.rms_norm_eps);

            // Determine if this is a standard attention or linear attention layer
            bool is_full_attention = (lw.layer_type != "linear_attention") ||
                                     lw.wq.valid();

            if (is_full_attention) {
                // Standard transformer attention (or fallback for linear layers with Q/K/V)

                // QKV projections
                compute.matmul_transposed_q(q.data(), xb.data(), lw.wq,
                                            num_heads * head_dim, dim);
                // Qwen3.5: attn_q fuses query + output gate; the gate is
                // applied to the attention output before o_proj
                if (lw.wq_gate.valid()) {
                    compute.matmul_transposed_q(qgate.data(), xb.data(),
                                                lw.wq_gate,
                                                num_heads * head_dim, dim);
                }
                compute.matmul_transposed_q(k.data(), xb.data(), lw.wk,
                                            num_kv_heads * head_dim, dim);
                compute.matmul_transposed_q(v.data(), xb.data(), lw.wv,
                                            num_kv_heads * head_dim, dim);

                // Add QKV bias (Qwen3-style models)
                if (lw.bq) compute.add(q.data(), q.data(), lw.bq, num_heads * head_dim);
                if (lw.bk) compute.add(k.data(), k.data(), lw.bk, kv_dim);
                if (lw.bv) compute.add(v.data(), v.data(), lw.bv, kv_dim);

                // Apply QK-norm: per-head RMSNorm on Q and K (Qwen3-style)
                if (lw.attn_q_norm) {
                    #ifdef LLM_USE_OPENMP
                    #pragma omp parallel for num_threads(region_threads())
                    #endif
                    for (int h = 0; h < num_heads; h++) {
                        compute.rmsnorm(q.data() + h * head_dim,
                                        q.data() + h * head_dim,
                                        lw.attn_q_norm, head_dim,
                                        config.rms_norm_eps);
                    }
                }
                if (lw.attn_k_norm) {
                    #ifdef LLM_USE_OPENMP
                    #pragma omp parallel for num_threads(region_threads())
                    #endif
                    for (int h = 0; h < num_kv_heads; h++) {
                        compute.rmsnorm(k.data() + h * head_dim,
                                        k.data() + h * head_dim,
                                        lw.attn_k_norm, head_dim,
                                        config.rms_norm_eps);
                    }
                }

                // Apply RoPE (separate Q and K dims for GQA correctness)
                compute.rope(q.data(), k.data(), num_heads * head_dim,
                             num_kv_heads * head_dim, head_dim,
                             pos, config.rope_theta, rope_freqs.data(),
                             config.rope_neox, config.rope_dim);

                // Store K, V in cache
                memcpy(kv_cache.key(l, pos), k.data(), kv_dim * sizeof(float));
                memcpy(kv_cache.value(l, pos), v.data(), kv_dim * sizeof(float));

                // Multi-head attention (contains compute.softmax -> region_threads)
                #ifdef LLM_USE_OPENMP
                #pragma omp parallel for num_threads(region_threads())
                #endif
                for (int h = 0; h < num_heads; h++) {
                    float* q_h = q.data() + h * head_dim;
                    float* att_h = att.data() + h * ctx_cap;
                    int kv_h = h / kv_mul; // GQA: map query head to kv head

                    // Compute attention scores: Q * K^T / sqrt(head_dim)
                    for (int t = 0; t <= pos; t++) {
                        float* k_t = kv_cache.key(l, t) + kv_h * head_dim;
                        float score = 0.0f;
                        for (int d = 0; d < head_dim; d++) {
                            score += q_h[d] * k_t[d];
                        }
                        att_h[t] = score / sqrtf(static_cast<float>(head_dim));
                    }

                    // Softmax over attention scores
                    compute.softmax(att_h, pos + 1);

                    // Weighted sum of values
                    float* out_h = xb2.data() + h * head_dim;
                    memset(out_h, 0, head_dim * sizeof(float));
                    for (int t = 0; t <= pos; t++) {
                        float* v_t = kv_cache.value(l, t) + kv_h * head_dim;
                        float w = att_h[t];
                        for (int d = 0; d < head_dim; d++) {
                            out_h[d] += w * v_t[d];
                        }
                    }
                }

                // Apply Qwen3.5 gated attention: out = out * sigmoid(gate)
                if (lw.wq_gate.valid()) {
                    #ifdef LLM_USE_OPENMP
                    #pragma omp parallel for
                    #endif
                    for (int i = 0; i < num_heads * head_dim; i++) {
                        xb2[i] *= sigmoid_f(qgate[i]);
                    }
                }

                // Output projection
                compute.matmul_transposed_q(xb.data(), xb2.data(), lw.wo, dim,
                                            num_heads * head_dim);

                // Residual connection
                compute.add(x.data(), x.data(), xb.data(), dim);
            } else if (l < static_cast<int>(linear_states.size()) &&
                       linear_states[l].num_v_heads > 0 && lw.w_qkv.valid()) {
                // Qwen3.5 GatedDeltaNet linear attention layer
                auto& ls = linear_states[l];
                int n_v_heads = ls.num_v_heads;
                int k_hd = ls.key_head_dim;
                int v_hd = ls.value_head_dim;
                int value_dim_gdn = ls.value_dim;
                int n_k_heads = config.linear_num_key_heads > 0
                                    ? config.linear_num_key_heads : config.num_heads;
                int key_dim_gdn = n_k_heads * k_hd;
                int qkv_dim = key_dim_gdn * 2 + value_dim_gdn;

                // 1. QKV projection: output = [Q(key_dim), K(key_dim), V(value_dim)]
                compute.matmul_transposed_q(gdn_qkv.data(), xb.data(),
                                            lw.w_qkv, qkv_dim, dim);
                float* gdn_q_ptr = gdn_qkv.data();
                float* gdn_k_ptr = gdn_qkv.data() + key_dim_gdn;
                float* gdn_v_ptr = gdn_qkv.data() + key_dim_gdn * 2;

                // 2. Gate z projection
                if (lw.w_attn_gate.valid()) {
                    compute.matmul_transposed_q(gdn_z.data(), xb.data(),
                                                lw.w_attn_gate, value_dim_gdn, dim);
                }

                // 3. Beta projection (per-head write strength)
                if (lw.w_ssm_beta.valid()) {
                    compute.matmul_transposed_q(gdn_beta.data(), xb.data(),
                                                lw.w_ssm_beta, n_v_heads, dim);
                    for (int h = 0; h < n_v_heads; h++) {
                        gdn_beta[h] = sigmoid_f(gdn_beta[h]);
                    }
                } else {
                    for (int h = 0; h < n_v_heads; h++) gdn_beta[h] = 1.0f;
                }

                // 4. Alpha projection (decay input)
                if (lw.w_ssm_alpha.valid()) {
                    compute.matmul_transposed_q(gdn_alpha.data(), xb.data(),
                                                lw.w_ssm_alpha, n_v_heads, dim);
                }

                // 5. Causal depthwise conv1d over the FULL mixed_qkv + SiLU
                //    (conv weights: [conv_width, qkv_dim] dequantized, channel
                //    c at offset c * conv_width)
                if (ls.conv_width > 0 && lw.ssm_conv1d_data) {
#ifdef LLM_USE_OPENMP
                    #pragma omp parallel for schedule(static) num_threads(region_threads())
#endif
                    for (int d = 0; d < qkv_dim; d++) {
                        float* cs = ls.channel_conv(d);
                        // Shift history left by 1, insert current value
                        for (int w = 0; w < ls.conv_width - 1; w++) {
                            cs[w] = cs[w + 1];
                        }
                        cs[ls.conv_width - 1] = gdn_qkv[d];
                        // Compute convolution output + SiLU in place
                        float sum = 0.0f;
                        const float* cw = lw.ssm_conv1d_data +
                                          static_cast<size_t>(d) * ls.conv_width;
                        for (int w = 0; w < ls.conv_width; w++) {
                            sum += cw[w] * cs[w];
                        }
                        gdn_qkv[d] = silu_f(sum);
                    }
                }

                // 6. Per-head log-decay: g = -exp(A_log) * softplus(a + dt_bias)
                //    (transformers Qwen3_5GatedDeltaNet)
                for (int h = 0; h < n_v_heads; h++) {
                    float base_rate = lw.ssm_a ? expf(lw.ssm_a[h]) : 1.0f;
                    float a_in = lw.w_ssm_alpha.valid() ? gdn_alpha[h] : 0.0f;
                    if (lw.ssm_dt_bias) a_in += lw.ssm_dt_bias[h];
                    gdn_dt[h] = -base_rate * softplus_f(a_in);
                }

                // 7. Per-head gated delta-rule recurrence, matching
                //    torch_recurrent_gated_delta_rule with
                //    use_qk_l2norm_in_kernel=True:
                //      q, k = l2norm(q, k); q *= 1/sqrt(k_hd)
                //      S *= exp(g); u = (v - Sᵀk) * beta; S += k ⊗ u; y = Sᵀq
                const float qs = 1.0f / sqrtf(static_cast<float>(k_hd));
                // Heads own disjoint state slabs and pred/y slices -> parallel
#ifdef LLM_USE_OPENMP
                #pragma omp parallel for schedule(static) num_threads(region_threads())
#endif
                for (int h = 0; h < n_v_heads; h++) {
                    float* S = ls.head_state(h);
                    int k_head = n_v_heads > n_k_heads
                                     ? h / (n_v_heads / n_k_heads) : h;
                    float* qh = gdn_q_ptr + k_head * k_hd;
                    float* kh = gdn_k_ptr + k_head * k_hd;
                    float* vh = gdn_v_ptr + h * v_hd;

                    // L2 norms (eps=1e-6, FLA convention)
                    float qn = 0.0f, kn = 0.0f;
                    for (int i = 0; i < k_hd; i++) {
                        qn += qh[i] * qh[i];
                        kn += kh[i] * kh[i];
                    }
                    qn = 1.0f / sqrtf(qn + 1e-6f);
                    kn = 1.0f / sqrtf(kn + 1e-6f);

                    float decay = expf(gdn_dt[h]);
                    float beta_h = gdn_beta[h];

                    // Decay the state, then prediction with decayed state
                    float* pred_h = gdn_pred.data() + h * v_hd;
                    for (int j = 0; j < v_hd; j++) {
                        float sum = 0.0f;
                        for (int i = 0; i < k_hd; i++) {
                            S[i * v_hd + j] *= decay;
                            sum += S[i * v_hd + j] * kh[i];
                        }
                        pred_h[j] = (vh[j] - sum * kn) * beta_h;
                    }

                    // State update: S[i][j] += k[i] * u[j]
                    for (int i = 0; i < k_hd; i++) {
                        float* Si = S + i * v_hd;
                        float ki = kh[i] * kn;
                        for (int j = 0; j < v_hd; j++) {
                            Si[j] += ki * pred_h[j];
                        }
                    }

                    // Query: y[h] = Sᵀ @ (q * scale)
                    float* yh = gdn_y.data() + h * v_hd;
                    for (int j = 0; j < v_hd; j++) {
                        float sum = 0.0f;
                        for (int i = 0; i < k_hd; i++) {
                            sum += S[i * v_hd + j] * qh[i];
                        }
                        yh[j] = sum * qn * qs;
                    }
                }

                // 8. Gated RMSNorm (Qwen3_5RMSNormGated, norm before gate):
                //    y = weight * (y * rsqrt(mean(y²) + eps)) * silu(z)
                //    (ssm_norm is per-head [v_hd], shared across heads)
                {
                    float eps = config.rms_norm_eps;
#ifdef LLM_USE_OPENMP
                    #pragma omp parallel for schedule(static) num_threads(region_threads())
#endif
                    for (int h = 0; h < n_v_heads; h++) {
                        float* yh = gdn_y.data() + h * v_hd;
                        float ss = 0.0f;
                        for (int j = 0; j < v_hd; j++) ss += yh[j] * yh[j];
                        ss = 1.0f / sqrtf(ss / v_hd + eps);
                        for (int j = 0; j < v_hd; j++) {
                            float wj = lw.ssm_norm ? lw.ssm_norm[j] : 1.0f;
                            float zj = gdn_z[h * v_hd + j];
                            yh[j] = yh[j] * ss * wj * silu_f(zj);
                        }
                    }
                }

                // 10. Output projection
                compute.matmul_transposed_q(xb.data(), gdn_y.data(),
                                            lw.w_ssm_out, dim, value_dim_gdn);

                // Residual connection
                compute.add(x.data(), x.data(), xb.data(), dim);
            }
            // else: linear attention layer without required weights — identity residual

            // FFN norm
            compute.rmsnorm(xb.data(), x.data(), lw.ffn_norm, dim,
                            config.rms_norm_eps);

            // Feed-forward network (SwiGLU)
            compute.matmul_transposed_q(hb.data(), xb.data(), lw.w_gate,
                                        config.intermediate_size, dim);
            compute.matmul_transposed_q(hb2.data(), xb.data(), lw.w_up,
                                        config.intermediate_size, dim);
            compute.silu_mul(hb.data(), hb.data(), hb2.data(),
                             config.intermediate_size);
            compute.matmul_transposed_q(xb.data(), hb.data(), lw.w_down,
                                        dim, config.intermediate_size);

            // Residual connection
            compute.add(x.data(), x.data(), xb.data(), dim);
        }

        if (!need_logits) return nullptr;   // see the note in forward_sycl

        // Final norm
        compute.rmsnorm(x.data(), x.data(), weights.output_norm, dim,
                        config.rms_norm_eps);

        // Output projection to vocab
        dbg_vec("h_cpu", x.data(), dim);
        compute.matmul_transposed_q(logits.data(), x.data(), weights.output,
                                    config.vocab_size, dim);
        dbg_vec("logits_cpu", logits.data(), config.vocab_size);

        return logits.data();
    }

    double count_parameters() const {
        double n = 0;
        n += static_cast<double>(config.vocab_size) * config.hidden_size; // token_embd
        n += config.hidden_size; // output_norm
        n += static_cast<double>(config.vocab_size) * config.hidden_size; // output

        for (int l = 0; l < config.num_layers; l++) {
            n += config.hidden_size; // attn_norm
            n += static_cast<double>(config.num_heads) * config.head_dim * config.hidden_size; // wq
            n += static_cast<double>(config.num_kv_heads) * config.head_dim * config.hidden_size; // wk
            n += static_cast<double>(config.num_kv_heads) * config.head_dim * config.hidden_size; // wv
            n += static_cast<double>(config.hidden_size) * config.num_heads * config.head_dim; // wo
            if (config.qkv_bias) {
                n += config.num_heads * config.head_dim; // bq
                n += config.kv_dim; // bk
                n += config.kv_dim; // bv
            }
            n += config.hidden_size; // ffn_norm
            n += static_cast<double>(config.intermediate_size) * config.hidden_size; // w_gate
            n += static_cast<double>(config.intermediate_size) * config.hidden_size; // w_up
            n += static_cast<double>(config.hidden_size) * config.intermediate_size; // w_down
        }
        return n;
    }

    // Returns total weight storage in bytes using the actual quantization types
    // recorded in the GGUF file.  More accurate than count_parameters()*4
    // when the model uses Q4_0 or Q8_0 weights.
    double count_weight_bytes() const {
        // The HF directory load path has no GGUF tensor table at all, which made
        // this return 0 and print "weights=0MB" in --info.  Those weights are
        // materialized as fp32, so account for them that way.
        if (gguf.tensors.empty()) return count_parameters() * 4.0;
        double bytes = 0;
        for (const auto& kv : gguf.tensors) {
            const auto& info = kv.second;
            size_t n = info.num_elements();
            size_t block_size = ggml_block_size(info.type);
            size_t type_size  = ggml_type_size(info.type);
            bytes += static_cast<double>(n / block_size) * type_size;
        }
        return bytes;
    }

private:
    bool load_config() {
        config.architecture = gguf.get_str("general.architecture", "llama");
        std::string arch = config.architecture;

        config.vocab_size = static_cast<int>(
            gguf.get_i64(arch + ".vocab_size",
                         gguf.get_i64("tokenizer.ggml.tokens",
                                      static_cast<int64_t>(tokenizer.vocab_size))));
        config.hidden_size = static_cast<int>(
            gguf.get_i64(arch + ".embedding_length", 0));
        config.intermediate_size = static_cast<int>(
            gguf.get_i64(arch + ".feed_forward_length", 0));
        config.num_layers = static_cast<int>(
            gguf.get_i64(arch + ".block_count", 0));
        config.num_heads = static_cast<int>(
            gguf.get_i64(arch + ".attention.head_count", 0));
        config.num_kv_heads = static_cast<int>(
            gguf.get_i64(arch + ".attention.head_count_kv", config.num_heads));
        config.max_seq_len = static_cast<int>(
            gguf.get_i64(arch + ".context_length", 2048));
        config.rms_norm_eps = static_cast<float>(
            gguf.get_f64(arch + ".attention.layer_norm_rms_epsilon", 1e-5));
        config.rope_theta = static_cast<float>(
            gguf.get_f64(arch + ".rope.freq_base", 10000.0));

        if (config.hidden_size == 0 || config.num_layers == 0 || config.num_heads == 0) {
            fprintf(stderr, "Error: incomplete model config (hidden=%d, layers=%d, heads=%d)\n",
                    config.hidden_size, config.num_layers, config.num_heads);
            return false;
        }

        config.head_dim = config.hidden_size / config.num_heads;

        // Override head_dim if explicitly specified (e.g. Qwen models)
        int explicit_head_dim = static_cast<int>(
            gguf.get_i64(arch + ".attention.key_length", 0));
        if (explicit_head_dim > 0) {
            config.head_dim = explicit_head_dim;
        }

        config.kv_dim = config.head_dim * config.num_kv_heads;

        // Use neox-style (halved) RoPE for Qwen and certain other models
        // See the HF-path comment for what rope_neox actually means here (HF
        // rotate_half, not GPT-NeoX's interleaved rotary) and why a missing
        // architecture name fails silently as subtly wrong text.
        if (arch == "qwen2" || arch == "qwen3" || arch == "qwen2moe" ||
            arch == "qwen35" || arch == "qwen35moe" || arch == "shenwen1" ||
            arch == "starcoder2" || arch == "phi3" || arch == "phi2" ||
            arch == "gpt_neox" || arch == "stablelm" || arch == "codeshell") {
            config.rope_neox = true;
        }

        // Mark hybrid architecture for Qwen3.5
        if (arch == "qwen35" || arch == "qwen35moe") {
            config.is_hybrid = true;

            // Read layer types from GGUF metadata.
            // In llama.cpp GGUF files, layer types are stored as an integer
            // array: 0 = full_attention, 1 = linear_attention
            std::string layer_types_key = arch + ".attention.layer_types";
            std::vector<int64_t> lt = gguf.get_i64_array(layer_types_key);
            if (!lt.empty()) {
                config.layer_types.clear();
                config.layer_types.reserve(lt.size());
                for (int64_t v : lt) {
                    config.layer_types.push_back(
                        v == 0 ? "full_attention" : "linear_attention");
                }
            } else if (int interval = static_cast<int>(
                    gguf.get_i64(arch + ".full_attention_interval", 0));
                    interval > 0) {
                // Some GGUF conversions (e.g. unsloth Qwen3.5) omit the
                // layer_types array and only store full_attention_interval.
                // Layer l is full attention when (l + 1) % interval == 0.
                config.layer_types.clear();
                config.layer_types.reserve(config.num_layers);
                for (int l = 0; l < config.num_layers; l++) {
                    config.layer_types.push_back(
                        (l + 1) % interval == 0
                            ? "full_attention" : "linear_attention");
                }
            }
        }

        // Read rope dimension count (for partial rotary factor)
        int rope_dim_count = static_cast<int>(
            gguf.get_i64(arch + ".rope.dimension_count", 0));
        if (rope_dim_count > 0) {
            config.rope_dim = rope_dim_count;
            if (config.head_dim > 0) {
                config.partial_rotary_factor =
                    static_cast<float>(rope_dim_count) / config.head_dim;
            }
        }

        // Read linear attention parameters (Qwen3.5 GatedDeltaNet)
        if (config.is_hybrid) {
            config.linear_key_head_dim = static_cast<int>(
                gguf.get_i64(arch + ".attention.linear_key_length", 0));
            config.linear_value_head_dim = static_cast<int>(
                gguf.get_i64(arch + ".attention.linear_value_length", 0));
            config.linear_num_key_heads = static_cast<int>(
                gguf.get_i64(arch + ".attention.linear_head_count_kv", 0));
            config.linear_num_value_heads = static_cast<int>(
                gguf.get_i64(arch + ".attention.linear_head_count", 0));
            config.linear_conv_kernel_dim = static_cast<int>(
                gguf.get_i64(arch + ".ssm.conv_kernel", 0));

            // Fallbacks for conversions that omit the linear_* keys (e.g.
            // unsloth qwen35 GGUFs).  Derive from ACTUAL TENSOR SHAPES:
            // metadata keys are ambiguous (in 9B, ssm.group_count=16 is the
            // number of KEY heads while time_step_rank/ssm_a length = 32 is
            // the number of VALUE heads; in 0.8B they coincidentally match).
            auto tensor_rows = [&](const char* name) -> int64_t {
                auto it = gguf.tensors.find(name);
                if (it != gguf.tensors.end() && it->second.n_dims >= 2)
                    return static_cast<int64_t>(it->second.dims[1]);
                return 0;
            };
            auto tensor_len = [&](const char* name) -> int64_t {
                auto it = gguf.tensors.find(name);
                if (it != gguf.tensors.end() && it->second.n_dims >= 1)
                    return static_cast<int64_t>(it->second.dims[0]);
                return 0;
            };
            int ssm_group = static_cast<int>(
                gguf.get_i64(arch + ".ssm.group_count", 0));
            int ssm_state = static_cast<int>(
                gguf.get_i64(arch + ".ssm.state_size", 0));

            // head_v_dim == ssm_norm length (per-head gated norm)
            if (config.linear_value_head_dim <= 0) {
                int64_t nv = tensor_len("blk.0.ssm_norm.weight");
                config.linear_value_head_dim =
                    nv > 0 ? static_cast<int>(nv) : ssm_state;
            }
            // num_v_heads == len(ssm_a) == in_proj_a/b output rows
            if (config.linear_num_value_heads <= 0) {
                int64_t na = tensor_len("blk.0.ssm_a");
                if (na <= 0) {
                    na = tensor_rows("blk.0.ssm_alpha.weight");
                }
                if (na <= 0) {
                    na = gguf.get_i64(arch + ".ssm.time_step_rank", 0);
                }
                config.linear_num_value_heads = static_cast<int>(na);
            }
            // head_k_dim: state_size, else same as head_v_dim
            if (config.linear_key_head_dim <= 0) {
                config.linear_key_head_dim = ssm_state > 0
                    ? ssm_state : config.linear_value_head_dim;
            }
            // num_k_heads from attn_qkv rows: rows = 2*key_dim + value_dim
            if (config.linear_num_key_heads <= 0 &&
                config.linear_key_head_dim > 0 &&
                config.linear_value_head_dim > 0 &&
                config.linear_num_value_heads > 0) {
                int64_t vdim = static_cast<int64_t>(
                    config.linear_num_value_heads) *
                    config.linear_value_head_dim;
                int64_t rows = tensor_rows("blk.0.attn_qkv.weight");
                if (rows > vdim) {
                    int64_t key_dim = (rows - vdim) / 2;
                    config.linear_num_key_heads = static_cast<int>(
                        key_dim / config.linear_key_head_dim);
                } else if (ssm_group > 0) {
                    config.linear_num_key_heads = ssm_group;
                }
            }
            if (config.linear_conv_kernel_dim <= 0) {
                // ssm_conv1d.weight dims = [conv_width, channels]
                int64_t cw = tensor_len("blk.0.ssm_conv1d.weight");
                config.linear_conv_kernel_dim = cw > 0
                    ? static_cast<int>(cw) : 4;  // Qwen3.5 default
            }
        }

        // Get vocab size from tokenizer if not in model metadata
        if (config.vocab_size == 0) {
            auto it = gguf.metadata.find("tokenizer.ggml.tokens");
            if (it != gguf.metadata.end()) {
                config.vocab_size = static_cast<int>(it->second.arr.size());
            }
        }

        return true;
    }

    // Load and dequantize a tensor from GGUF
    float* load_tensor(const std::string& name, int64_t expected_elements = -1,
                       bool optional = false) {
        auto it = gguf.tensors.find(name);
        if (it == gguf.tensors.end()) {
            if (!optional) {
                fprintf(stderr, "Warning: tensor '%s' not found\n", name.c_str());
            }
            return nullptr;
        }

        const GGUFTensorInfo& info = it->second;
        int64_t n = static_cast<int64_t>(info.num_elements());

        if (expected_elements > 0 && n != expected_elements) {
            fprintf(stderr, "Warning: tensor '%s' has %ld elements, expected %ld\n",
                    name.c_str(), static_cast<long>(n), static_cast<long>(expected_elements));
        }

        // Allocate storage and dequantize
        weight_storage.emplace_back(n);
        float* data = weight_storage.back().data();

        const void* raw = gguf.get_tensor_data(name);
        if (!raw) {
            fprintf(stderr, "Error: cannot get data for tensor '%s'\n", name.c_str());
            return nullptr;
        }

        dequantize(raw, data, n, info.type);
        return data;
    }

    // Load a weight tensor keeping it in its native quantization format.
    // For Q4_0/Q8_0/F16/F32: returns a pointer directly into the GGUF file
    // buffer (no copy, no allocation).  F16 weights are kept in their compact
    // format and consumed by the fused cpu_matmul_transposed_f16 kernel.
    // This is used for large projection matrices to preserve memory bandwidth.
    QuantWeight load_tensor_raw(const std::string& name,
                                int64_t expected_elements = -1,
                                bool optional = false) {
        auto it = gguf.tensors.find(name);
        if (it == gguf.tensors.end()) {
            if (!optional) {
                fprintf(stderr, "Warning: tensor '%s' not found\n", name.c_str());
            }
            return {};
        }

        const GGUFTensorInfo& info = it->second;
        int64_t n = static_cast<int64_t>(info.num_elements());

        if (expected_elements > 0 && n != expected_elements) {
            fprintf(stderr, "Warning: tensor '%s' has %ld elements, expected %ld\n",
                    name.c_str(), static_cast<long>(n), static_cast<long>(expected_elements));
        }

        const void* raw = gguf.get_tensor_data(name);
        if (!raw) {
            fprintf(stderr, "Error: cannot get data for tensor '%s'\n", name.c_str());
            return {};
        }

        // F32, F16 and integer-quantized types: use the raw GGUF pointer directly.
        // gguf.owned_data (or the mmap region) owns this memory and lives as
        // long as the Model object does.
        return {raw, info.type};
    }

    bool load_weights() {
        int dim = config.hidden_size;
        int kv_dim = config.kv_dim;
        int ffn = config.intermediate_size;
        int n_heads = config.num_heads;
        int head_dim = config.head_dim;

        // Keep the embedding table in the file's native type.  Lookups take one row
        // at a time (embedding_row) and, when the model ties embeddings, the LM head
        // reuses the same raw tensor -- so the full F32 copy is never needed.  For
        // Qwen3.5-0.8B that copy cost 1017 MB resident where BF16 is 508 MB and the
        // Q4_K_M file's Q6_K is 209 MB, and it was read ~4 KB per token.
        weights.token_embd_q = load_tensor_raw("token_embd.weight",
            static_cast<int64_t>(config.vocab_size) * dim, true);
        weights.output_norm = load_tensor("output_norm.weight", dim);
        weights.output = load_tensor_raw("output.weight",
            static_cast<int64_t>(config.vocab_size) * dim, true);
        if (!weights.output.valid()) weights.output = weights.token_embd_q;   // tied

        // embedding_row slices the table into whole blocks per row
        size_t eblk = ggml_block_size(weights.token_embd_q.type);
        if (weights.token_embd_q.valid() && weights.token_embd_q.type != GGML_TYPE_F32 &&
            (!eblk || static_cast<size_t>(dim) % eblk)) {
            fprintf(stderr, "Error: token_embd type %d (block %zu) does not divide dim %d\n",
                    static_cast<int>(weights.token_embd_q.type), eblk, dim);
            return false;
        }

        if (!weights.token_embd_q.valid() || !weights.output_norm) {
            fprintf(stderr, "Error: missing essential model weights\n");
            return false;
        }

        weights.layers.resize(config.num_layers);
        for (int l = 0; l < config.num_layers; l++) {
            std::string prefix = "blk." + std::to_string(l) + ".";

            // Determine layer type for hybrid architectures
            if (l < static_cast<int>(config.layer_types.size())) {
                weights.layers[l].layer_type = config.layer_types[l];
            }

            weights.layers[l].attn_norm = load_tensor(prefix + "attn_norm.weight", dim);

            // For Qwen3.5 linear attention layers, try loading GatedDeltaNet weights
            bool is_linear = weights.layers[l].layer_type == "linear_attention";
            if (is_linear) {
                // Try to load GatedDeltaNet-specific weights
                weights.layers[l].w_qkv = load_tensor_raw(prefix + "attn_qkv.weight", -1, true);
                weights.layers[l].w_attn_gate = load_tensor_raw(prefix + "attn_gate.weight", -1, true);
                weights.layers[l].w_ssm_beta = load_tensor_raw(prefix + "ssm_beta.weight", -1, true);
                weights.layers[l].w_ssm_alpha = load_tensor_raw(prefix + "ssm_alpha.weight", -1, true);
                weights.layers[l].ssm_a = load_tensor(prefix + "ssm_a", -1, true);
                weights.layers[l].w_ssm_conv1d = load_tensor_raw(prefix + "ssm_conv1d.weight", -1, true);
                weights.layers[l].ssm_conv1d_data = load_tensor(prefix + "ssm_conv1d.weight", -1, true);
                weights.layers[l].w_ssm_dt = load_tensor_raw(prefix + "ssm_dt.weight", -1, true);
                weights.layers[l].ssm_dt_bias = load_tensor(prefix + "ssm_dt.bias", -1, true);
                weights.layers[l].w_ssm_out = load_tensor_raw(prefix + "ssm_out.weight", -1, true);
                weights.layers[l].ssm_norm = load_tensor(prefix + "ssm_norm.weight", -1, true);
            }

            // Load standard attention weights.  On a linear_attention (GDN) layer
            // these genuinely do not exist, so `optional` must be true there --
            // the third argument is optional, not "expected", and used to be
            // inverted, which printed 4 warnings per GDN layer on every load.
            // expected_elements is -1 for attn_q because Qwen3.5 fuses query+gate
            // into it (2x the rows); the split below validates that shape and
            // errors if it is incompatible.
            weights.layers[l].wq = load_tensor_raw(prefix + "attn_q.weight",
                -1, is_linear);

            // Qwen3.5 full-attention layers store a fused query+gate in
            // attn_q.weight with rows interleaved per head:
            //   head h -> [q rows (head_dim), gate rows (head_dim)]
            // Split into pure query rows and a separate gate weight.
            // The split copies WHOLE output rows, which are self-contained
            // (each row = dim elements = dim/block_size quant blocks), so it
            // works for F32/F16/BF16 and all block-quantized types alike.
            if (!is_linear && weights.layers[l].wq.valid()) {
                auto qit = gguf.tensors.find(prefix + "attn_q.weight");
                if (qit != gguf.tensors.end()) {
                    const GGUFTensorInfo& qinfo = qit->second;
                    int64_t want = static_cast<int64_t>(n_heads) * head_dim;
                    int64_t rows = qinfo.n_dims >= 2
                                       ? static_cast<int64_t>(qinfo.dims[1]) : 0;
                    size_t blk = ggml_block_size(qinfo.type);
                    size_t bsz = ggml_type_size(qinfo.type);  // bytes / block
                    if (rows == 2 * want && blk > 0 && bsz > 0 &&
                        (size_t)dim % blk == 0) {
                        const uint8_t* src = static_cast<const uint8_t*>(
                            gguf.get_tensor_data(prefix + "attn_q.weight"));
                        size_t row_bytes = static_cast<size_t>(dim / blk) * bsz;
                        size_t head_bytes = static_cast<size_t>(head_dim) * row_bytes;
                        byte_storage.emplace_back(
                            static_cast<size_t>(want) * row_bytes);
                        byte_storage.emplace_back(
                            static_cast<size_t>(want) * row_bytes);
                        uint8_t* qdst = byte_storage[byte_storage.size() - 2].data();
                        uint8_t* gdst = byte_storage[byte_storage.size() - 1].data();
                        for (int h = 0; h < n_heads; h++) {
                            const uint8_t* hsrc = src + h * 2 * head_bytes;
                            memcpy(qdst + h * head_bytes, hsrc, head_bytes);
                            memcpy(gdst + h * head_bytes,
                                   hsrc + head_bytes, head_bytes);
                        }
                        weights.layers[l].wq = {qdst, qinfo.type};
                        weights.layers[l].wq_gate = {gdst, qinfo.type};
                    } else if (rows == 2 * want) {
                        fprintf(stderr,
                            "Error: fused Q+gate attn_q for '%s' type %d has "
                            "incompatible dim=%d block=%zu\n",
                            prefix.c_str(), static_cast<int>(qinfo.type),
                            dim, blk);
                        return false;
                    }
                }
            }

            weights.layers[l].wk = load_tensor_raw(prefix + "attn_k.weight",
                static_cast<int64_t>(kv_dim) * dim, is_linear);
            weights.layers[l].wv = load_tensor_raw(prefix + "attn_v.weight",
                static_cast<int64_t>(kv_dim) * dim, is_linear);
            weights.layers[l].wo = load_tensor_raw(prefix + "attn_output.weight",
                static_cast<int64_t>(dim) * n_heads * head_dim, is_linear);

            // Load QKV biases (optional, used by Qwen3-style models)
            weights.layers[l].bq = load_tensor(prefix + "attn_q.bias",
                static_cast<int64_t>(n_heads) * head_dim, true);
            weights.layers[l].bk = load_tensor(prefix + "attn_k.bias",
                static_cast<int64_t>(kv_dim), true);
            weights.layers[l].bv = load_tensor(prefix + "attn_v.bias",
                static_cast<int64_t>(kv_dim), true);

            if (l == 0 && weights.layers[l].bq) {
                config.qkv_bias = true;
            }

            // Load QK-norm weights (optional, used by Qwen3-style models)
            weights.layers[l].attn_q_norm = load_tensor(prefix + "attn_q_norm.weight",
                static_cast<int64_t>(head_dim), true);
            weights.layers[l].attn_k_norm = load_tensor(prefix + "attn_k_norm.weight",
                static_cast<int64_t>(head_dim), true);

            weights.layers[l].ffn_norm = load_tensor(prefix + "ffn_norm.weight", dim, true);
            // Qwen3.5 GGUF files use "post_attention_norm" instead of "ffn_norm"
            if (!weights.layers[l].ffn_norm) {
                weights.layers[l].ffn_norm = load_tensor(
                    prefix + "post_attention_norm.weight", dim);
            }
            weights.layers[l].w_gate = load_tensor_raw(prefix + "ffn_gate.weight",
                static_cast<int64_t>(ffn) * dim);
            weights.layers[l].w_up = load_tensor_raw(prefix + "ffn_up.weight",
                static_cast<int64_t>(ffn) * dim);
            weights.layers[l].w_down = load_tensor_raw(prefix + "ffn_down.weight",
                static_cast<int64_t>(dim) * ffn);

            // For standard attention layers, validate essential weights
            if (!is_linear) {
                if (!weights.layers[l].attn_norm ||
                    !weights.layers[l].wq.valid() ||
                    !weights.layers[l].wk.valid() ||
                    !weights.layers[l].wv.valid() ||
                    !weights.layers[l].wo.valid() ||
                    !weights.layers[l].ffn_norm ||
                    !weights.layers[l].w_gate.valid() ||
                    !weights.layers[l].w_up.valid() ||
                    !weights.layers[l].w_down.valid()) {
                    fprintf(stderr, "Error: missing weights for layer %d\n", l);
                    return false;
                }
            }

            fprintf(stderr, "\r  Loading layer %d/%d%s...",
                    l + 1, config.num_layers,
                    is_linear ? " (linear)" : "");
        }
        fprintf(stderr, "\n");

        // Gemma's RMSNorm is y = rmsnorm(x) * (1 + w). llama.cpp adds the 1.0 at
        // load time, so GGUF files carry the raw weight and a loader that does not
        // add it is off by one in every norm -- which reads as noise, not as a
        // slightly-wrong answer. Qwen3.5 needs the mirror-image treatment on the
        // HF path only, because its GGUF conversion bakes the +1 in; see the
        // comment there. Gemma's does not.
        if (config.architecture == "gemma" || config.architecture == "gemma2" ||
            config.architecture == "gemma3" || config.architecture == "gemma3n") {
            auto add1 = [](float* a, int n) {
                for (int i = 0; i < n; i++) a[i] += 1.0f;
            };
            if (weights.output_norm) add1(weights.output_norm, config.hidden_size);
            for (auto& lw : weights.layers) {
                if (lw.attn_norm) add1(lw.attn_norm, config.hidden_size);
                if (lw.ffn_norm) add1(lw.ffn_norm, config.hidden_size);
            }
            fprintf(stderr, "  Applied Gemma (1+weight) RMSNorm correction\n");
        }

        // Initialize KV cache
        init_ctx_cap();
        kv_cache.init(config.num_layers, ctx_cap, kv_dim);

        return true;
    }

    void alloc_buffers() {
        int dim = config.hidden_size;
        x.resize(dim);
        xb.resize(dim);
        // xb2 doubles as the attention output accumulator: it must hold
        // num_heads * head_dim floats, which can exceed hidden_size
        // (e.g. Qwen3.5: 8*256 = 2048 > 1024).
        xb2.resize(static_cast<size_t>(dim) >
                   static_cast<size_t>(config.num_heads) * config.head_dim
                       ? dim
                       : static_cast<size_t>(config.num_heads) * config.head_dim);
        q.resize(config.num_heads * config.head_dim);
        qgate.resize(config.num_heads * config.head_dim);
        k.resize(config.kv_dim);
        v.resize(config.kv_dim);
        att.resize(static_cast<size_t>(config.num_heads) * ctx_cap);
        hb.resize(config.intermediate_size);
        hb2.resize(config.intermediate_size);
        logits.resize(config.vocab_size);

        // Precompute RoPE frequency table: freqs[i] = 1 / theta^(2i / rope_dim)
        // Depends only on head_dim, rope_dim and rope_theta (all fixed at load
        // time), so computing once here avoids a heap allocation on every
        // forward() call.  When partial_rotary_factor < 1.0 (e.g. Qwen3.5
        // uses 0.25), only the first rope_dim positions get RoPE.
        if (config.rope_dim == 0) {
            config.rope_dim = config.head_dim;
        }
        int rope_dim = config.rope_dim;
        int half_rope = rope_dim / 2;
        rope_freqs.resize(half_rope);
        for (int i = 0; i < half_rope; i++) {
            rope_freqs[i] = 1.0f / powf(config.rope_theta,
                                        static_cast<float>(2 * i) / rope_dim);
        }

        // Allocate GatedDeltaNet recurrent states for hybrid models
        if (config.is_hybrid) {
            int lin_k_hd = config.linear_key_head_dim > 0
                               ? config.linear_key_head_dim : config.head_dim;
            int lin_v_hd = config.linear_value_head_dim > 0
                               ? config.linear_value_head_dim : config.head_dim;
            int lin_n_v = config.linear_num_value_heads > 0
                              ? config.linear_num_value_heads : config.num_kv_heads;
            int lin_n_k = config.linear_num_key_heads > 0
                              ? config.linear_num_key_heads : config.num_heads;
            int lin_cw = config.linear_conv_kernel_dim > 0
                             ? config.linear_conv_kernel_dim : 4;
            int lin_total_v = lin_n_v * lin_v_hd;
            int lin_total_k = lin_n_k * lin_k_hd;

            linear_states.resize(config.num_layers);
            for (int l = 0; l < config.num_layers; l++) {
                if (l < static_cast<int>(config.layer_types.size()) &&
                    config.layer_types[l] == "linear_attention") {
                    linear_states[l].init(lin_n_v, lin_k_hd, lin_v_hd, lin_cw,
                                          lin_total_k * 2 + lin_total_v);
                }
            }

            // Scratch buffers for GatedDeltaNet forward pass
            gdn_qkv.resize(lin_total_k * 2 + lin_total_v);
            gdn_z.resize(lin_total_v);
            gdn_beta.resize(lin_n_v);
            gdn_alpha.resize(lin_n_v);
            gdn_dt.resize(lin_n_v);
            gdn_y.resize(lin_total_v);
            gdn_conv_out.resize(lin_total_v);
            // per-head prediction storage so the head loop can run in parallel
            gdn_pred.resize(static_cast<size_t>(lin_n_v) * lin_v_hd);
        }
#if defined(LLM_USE_SYCL) || defined(LLM_USE_CUDA) || defined(LLM_USE_VULKAN)
        if ((compute.backend == Backend::SYCL || compute.backend == Backend::CUDA ||
             compute.backend == Backend::VULKAN) && !syf.active)
            init_sycl_forward();
#endif
    }

    // Default conversation context when no -c is given: models advertising a
    // longer window are auto-capped to this (raise deliberately; KV cache
    // memory scales linearly with it)
    static constexpr int DEFAULT_CONTEXT_CAP = 16384;

    void apply_context_override(int context_override) {
        if (context_override > 0 && context_override < config.max_seq_len) {
            fprintf(stderr, "Context length capped: %d -> %d\n",
                    config.max_seq_len, context_override);
            config.max_seq_len = context_override;
        } else if (context_override == 0 &&
                   config.max_seq_len > DEFAULT_CONTEXT_CAP) {
            fprintf(stderr, "Context length auto-capped: %d -> %d (use -c to override)\n",
                    config.max_seq_len, DEFAULT_CONTEXT_CAP);
            config.max_seq_len = DEFAULT_CONTEXT_CAP;
        }
    }

    void print_model_info() {
        fprintf(stderr, "Model loaded successfully!\n");
        fprintf(stderr, "  Architecture: %s\n", config.architecture.c_str());
        fprintf(stderr, "  Parameters: %.1fM\n", count_parameters() / 1e6);
        fprintf(stderr, "  Layers: %d, Heads: %d, KV Heads: %d\n",
                config.num_layers, config.num_heads, config.num_kv_heads);
        fprintf(stderr, "  Hidden: %d, FFN: %d, Vocab: %d\n",
                config.hidden_size, config.intermediate_size, config.vocab_size);
        fprintf(stderr, "  Context: %d, RoPE theta: %.0f\n",
                config.max_seq_len, config.rope_theta);

        // Report both: what the model *could* need at its full context window, and
        // what is allocated right now.  The KV cache grows on demand (reserve_ctx /
        // grow_ctx), so the earlier single number overstated the footprint of a
        // normal short generation by an order of magnitude.
        double kv_full_mb = 2.0 * config.num_layers * config.max_seq_len
                            * config.kv_dim * sizeof(float) / (1024.0 * 1024.0);
        double kv_now_mb = 2.0 * config.num_layers * ctx_cap
                           * config.kv_dim * sizeof(float) / (1024.0 * 1024.0);
        double weights_mb = count_weight_bytes() / (1024.0 * 1024.0);
        fprintf(stderr, "  Memory estimate: weights=%.0fMB, kv_cache=%.0fMB allocated"
                        " (%.0fMB at full %d context)\n",
                weights_mb, kv_now_mb, kv_full_mb, config.max_seq_len);

        if (config.qkv_bias) {
            fprintf(stderr, "  QKV bias: enabled (Qwen3-style)\n");
        }
        if (config.is_hybrid) {
            fprintf(stderr, "  Hybrid: yes (Qwen3.5 attention + GatedDeltaNet)\n");
        }
        if (config.is_moe) {
            fprintf(stderr, "  MoE: %d experts, %d active per token\n",
                    config.num_experts, config.num_experts_per_tok);
        }
        if (config.partial_rotary_factor < 1.0f) {
            fprintf(stderr, "  Partial rotary: %.0f%% (%d/%d dims)\n",
                    config.partial_rotary_factor * 100.0f,
                    config.rope_dim, config.head_dim);
        }
        if (is_hf_model) {
            fprintf(stderr, "  Format: HuggingFace SafeTensors (direct loading)\n");
        }
        fprintf(stderr, "  Backend: %s\n", backend_name(compute.backend));
    }

    // ---- HuggingFace model loading ----

    bool load_from_hf(const std::string& dir_path, int context_override) {
        is_hf_model = true;
        fprintf(stderr, "Detected HuggingFace model directory\n");

        // Load config.json
        std::string config_path = dir_path + "/config.json";
        if (!file_exists(config_path)) {
            fprintf(stderr, "Error: config.json not found in '%s'\n", dir_path.c_str());
            return false;
        }

        if (!hf_config.load(config_path)) {
            fprintf(stderr, "Error: failed to parse config.json\n");
            return false;
        }

        // Map HF config to ModelConfig
        config.architecture = hf_config.get_architecture();
        config.vocab_size = hf_config.vocab_size;
        config.hidden_size = hf_config.hidden_size;
        config.intermediate_size = hf_config.intermediate_size;
        config.num_layers = hf_config.num_hidden_layers;
        config.num_heads = hf_config.num_attention_heads;
        config.num_kv_heads = hf_config.num_key_value_heads;
        config.max_seq_len = hf_config.max_position_embeddings;
        config.rms_norm_eps = static_cast<float>(hf_config.rms_norm_eps);
        config.rope_theta = static_cast<float>(hf_config.rope_theta);
        config.head_dim = hf_config.head_dim;
        config.kv_dim = config.head_dim * config.num_kv_heads;
        config.is_hybrid = hf_config.is_hybrid();
        config.layer_types = hf_config.layer_types;
        config.linear_key_head_dim = hf_config.linear_key_head_dim;
        config.linear_value_head_dim = hf_config.linear_value_head_dim;
        config.linear_num_key_heads = hf_config.linear_num_key_heads;
        config.linear_num_value_heads = hf_config.linear_num_value_heads;
        config.linear_conv_kernel_dim = hf_config.linear_conv_kernel_dim;
        config.partial_rotary_factor = static_cast<float>(hf_config.partial_rotary_factor);
        config.rope_dim = static_cast<int>(config.head_dim * config.partial_rotary_factor);
        if (config.rope_dim == 0) config.rope_dim = config.head_dim;

        // MoE parameters
        config.is_moe = hf_config.is_moe();
        config.num_experts = hf_config.num_experts;
        config.num_experts_per_tok = hf_config.num_experts_per_tok;
        config.moe_intermediate_size = hf_config.moe_intermediate_size;
        config.shared_expert_intermediate_size = hf_config.shared_expert_intermediate_size;

        // Set RoPE style for specific model families.
        //
        // NAMING TRAP: `rope_neox` here means the *half-split* pairing -- element j
        // rotates with element j+rotary_dim/2 -- which is what HF calls
        // `rotate_half` (Llama/Qwen/Mistral and nearly every current decoder).
        // The interleaved (i, i+1) pairing is what HF calls `rotary`, and it is what
        // GPT-NeoX itself uses. So the flag name is backwards relative to HF
        // vocabulary; adding a new Qwen-derived architecture to the WRONG list
        // produces plausible-looking but subtly wrong text rather than an error.
        //
        // Anything that copies the Qwen2 attention block (including custom
        // checkpoints that rename model_type) must be listed here: `shenwen1` was
        // missing and got interleaved RoPE while its modeling_*.py uses
        // rotate_half -- verified against the reference implementation 2026-12-13.
        std::string arch = config.architecture;
        if (arch == "qwen2" || arch == "qwen3" || arch == "qwen2moe" ||
            arch == "qwen35" || arch == "qwen35moe" || arch == "shenwen1") {
            config.rope_neox = true;
        }
        // GPT-NeoX, StableLM, Phi-2, StarCoder2 also use NeoX-style interleaved RoPE
        if (arch == "gpt_neox" || arch == "stablelm" || arch == "phi2" ||
            arch == "starcoder2") {
            config.rope_neox = true;
        }

        fprintf(stderr, "HF model type: %s -> architecture: %s\n",
                hf_config.model_type.c_str(), config.architecture.c_str());

        // Apply context override
        apply_context_override(context_override);

        // Load tokenizer
        if (!load_hf_tokenizer(dir_path)) {
            fprintf(stderr, "Error: failed to load tokenizer\n");
            return false;
        }

        // Load SafeTensors weights
        if (!load_hf_weights(dir_path)) {
            fprintf(stderr, "Error: failed to load weights\n");
            return false;
        }

        // Allocate inference buffers
        alloc_buffers();

        print_model_info();
        return true;
    }

    bool load_hf_tokenizer(const std::string& dir_path) {
        HFTokenizerData hf_tok;
        std::string tok_path = dir_path + "/tokenizer.json";

        if (!file_exists(tok_path)) {
            fprintf(stderr, "Error: tokenizer.json not found in '%s'\n",
                    dir_path.c_str());
            return false;
        }

        if (!hf_tok.load_tokenizer_json(tok_path)) {
            return false;
        }

        // Load config for special token IDs
        std::string tok_config_path = dir_path + "/tokenizer_config.json";
        if (file_exists(tok_config_path)) {
            hf_tok.load_tokenizer_config(tok_config_path);
        }

        // Map to our Tokenizer struct
        tokenizer.vocab_size = static_cast<int>(hf_tok.vocab.size());
        tokenizer.id_to_token = hf_tok.vocab;
        tokenizer.token_to_id = hf_tok.token_to_id;
        tokenizer.tokenizer_model = "gpt2";  // HF BPE tokenizers use GPT-2 style

        // Set special token IDs
        if (hf_tok.bos_id >= 0) tokenizer.bos_token_id = hf_tok.bos_id;
        if (hf_tok.eos_id >= 0) tokenizer.eos_token_id = hf_tok.eos_id;
        tokenizer.eos_token_ids = hf_tok.eos_ids;

        // Load merges
        for (size_t i = 0; i < hf_tok.merges.size(); i++) {
            Tokenizer::BPEMerge merge;
            merge.left = hf_tok.merges[i].first;
            merge.right = hf_tok.merges[i].second;
            merge.rank = static_cast<int>(i);
            tokenizer.merges.push_back(merge);
            tokenizer.merge_ranks[merge.left + " " + merge.right] = merge.rank;
        }

        // Populate scores (uniform for BPE)
        tokenizer.token_scores.resize(tokenizer.vocab_size, 0.0f);

        // Set up added/special tokens
        for (const auto& at : hf_tok.added_tokens) {
            tokenizer.added_tokens.push_back(at.first);
        }
        // Sort by length descending for greedy matching
        std::sort(tokenizer.added_tokens.begin(), tokenizer.added_tokens.end(),
                  [](const std::string& a, const std::string& b) {
                      return a.size() > b.size();
                  });

        // Initialize GPT-2 byte mapping
        tokenizer.init_gpt2_byte_mapping();

        // Update vocab_size in config if needed
        if (config.vocab_size == 0 || config.vocab_size < tokenizer.vocab_size) {
            config.vocab_size = tokenizer.vocab_size;
        }

        fprintf(stderr, "Tokenizer loaded: %d tokens, %zu merges\n",
                tokenizer.vocab_size, tokenizer.merges.size());
        return true;
    }

    bool load_hf_weights(const std::string& dir_path) {
        // Find SafeTensors files
        auto st_files = find_safetensors_files(dir_path);
        if (st_files.empty()) {
            fprintf(stderr, "Error: no SafeTensors files found in '%s'\n",
                    dir_path.c_str());
            return false;
        }

        fprintf(stderr, "Loading %zu SafeTensors file(s)...\n", st_files.size());

        // Load all SafeTensors files
        if (st_files.size() == 1) {
            if (!safetensors.load(st_files[0])) return false;
        } else {
            if (!safetensors.load_multi(st_files)) return false;
        }

        fprintf(stderr, "  Found %zu tensors\n", safetensors.tensors.size());

        // Build a mapping from GGUF names to HF tensor info
        std::unordered_map<std::string, std::pair<std::string, size_t>> gguf_to_hf;
        for (const auto& kv : safetensors.tensors) {
            std::string gguf_name = hf_to_gguf_tensor_name(kv.first);
            gguf_to_hf[gguf_name] = {kv.first, kv.second.file_idx};
        }

        // Load embedding and output weights
        weights.token_embd = load_hf_tensor("token_embd.weight", gguf_to_hf);
        // HF tensors arrive as F32, so embedding_row's fast path applies directly
        if (weights.token_embd)
            weights.token_embd_q = {weights.token_embd, GGML_TYPE_F32};
        weights.output_norm = load_hf_tensor("output_norm.weight", gguf_to_hf);

        // Output/lm_head - may use weight tying
        float* output_w = load_hf_tensor("output.weight", gguf_to_hf, true);
        if (output_w) {
            weights.output = {output_w, GGML_TYPE_F32};
        } else if (hf_config.tie_word_embeddings && weights.token_embd) {
            weights.output = {weights.token_embd, GGML_TYPE_F32};
        }

        if (!weights.token_embd || !weights.output_norm || !weights.output.valid()) {
            fprintf(stderr, "Error: missing essential HF model weights\n");
            return false;
        }

        // Load layer weights
        weights.layers.resize(config.num_layers);
        for (int l = 0; l < config.num_layers; l++) {
            std::string gguf_prefix = "blk." + std::to_string(l) + ".";

            if (l < static_cast<int>(config.layer_types.size())) {
                weights.layers[l].layer_type = config.layer_types[l];
            }

            bool is_linear = weights.layers[l].layer_type == "linear_attention";

            weights.layers[l].attn_norm = load_hf_tensor(
                gguf_prefix + "attn_norm.weight", gguf_to_hf);

            if (!is_linear) {
                // Standard attention layer: try separate Q/K/V first, then combined QKV
                float* wq = load_hf_tensor(gguf_prefix + "attn_q.weight", gguf_to_hf, true);
                float* wk = load_hf_tensor(gguf_prefix + "attn_k.weight", gguf_to_hf, true);
                float* wv = load_hf_tensor(gguf_prefix + "attn_v.weight", gguf_to_hf, true);
                float* wo = load_hf_tensor(gguf_prefix + "attn_output.weight", gguf_to_hf, true);

                if (wq && wk && wv) {
                    // Separate Q/K/V (LLaMA / Qwen / Mistral style)
                    weights.layers[l].wq = {wq, GGML_TYPE_F32};
                    weights.layers[l].wk = {wk, GGML_TYPE_F32};
                    weights.layers[l].wv = {wv, GGML_TYPE_F32};
                } else {
                    // Combined QKV (Phi-3 / InternLM2 / GPT-NeoX / ChatGLM style)
                    // Shape: [q_size + k_size + v_size, hidden_size]
                    // q_size = num_heads * head_dim, k_size = v_size = kv_dim
                    float* wqkv_combined = load_hf_tensor(gguf_prefix + "attn_qkv.weight",
                                                           gguf_to_hf, true);
                    if (wqkv_combined) {
                        int q_size  = config.num_heads    * config.head_dim;
                        int kv_size = config.num_kv_heads * config.head_dim;
                        int dim     = config.hidden_size;
                        // Allocate split tensors
                        weight_storage.emplace_back(q_size  * dim);
                        float* wq_split = weight_storage.back().data();
                        weight_storage.emplace_back(kv_size * dim);
                        float* wk_split = weight_storage.back().data();
                        weight_storage.emplace_back(kv_size * dim);
                        float* wv_split = weight_storage.back().data();
                        // Split combined QKV: [Q rows, K rows, V rows] x hidden
                        memcpy(wq_split, wqkv_combined,
                               static_cast<size_t>(q_size)  * dim * sizeof(float));
                        memcpy(wk_split, wqkv_combined + q_size  * dim,
                               static_cast<size_t>(kv_size) * dim * sizeof(float));
                        memcpy(wv_split, wqkv_combined + (q_size + kv_size) * dim,
                               static_cast<size_t>(kv_size) * dim * sizeof(float));
                        weights.layers[l].wq = {wq_split, GGML_TYPE_F32};
                        weights.layers[l].wk = {wk_split, GGML_TYPE_F32};
                        weights.layers[l].wv = {wv_split, GGML_TYPE_F32};
                    }
                }
                if (wo) weights.layers[l].wo = {wo, GGML_TYPE_F32};
                if (!wo) {
                    // Retry output projection without early optional return
                    wo = load_hf_tensor(gguf_prefix + "attn_output.weight", gguf_to_hf);
                    if (wo) weights.layers[l].wo = {wo, GGML_TYPE_F32};
                }

                // Qwen3.5 fuses query+gate into q_proj with rows interleaved
                // per head ([q_head_dim rows][gate_head_dim rows]). Split like
                // the GGUF path; forward then applies sigmoid(gate) on the
                // attention output.
                if (weights.layers[l].wq.valid() && wq) {
                    auto qit = gguf_to_hf.find(gguf_prefix + "attn_q.weight");
                    if (qit != gguf_to_hf.end()) {
                        auto tit = safetensors.tensors.find(qit->second.first);
                        if (tit != safetensors.tensors.end() &&
                            !tit->second.shape.empty()) {
                            int64_t rows = static_cast<int64_t>(tit->second.shape[0]);
                            int64_t want = static_cast<int64_t>(config.num_heads) *
                                           config.head_dim;
                            int dim = config.hidden_size;
                            int hd = config.head_dim;
                            if (rows == 2 * want && dim > 0 && hd > 0) {
                                weight_storage.emplace_back(
                                    static_cast<size_t>(want) * dim);
                                float* qdst = weight_storage.back().data();
                                weight_storage.emplace_back(
                                    static_cast<size_t>(want) * dim);
                                float* gdst = weight_storage.back().data();
                                for (int h = 0; h < config.num_heads; h++) {
                                    const float* hs = wq + static_cast<size_t>(h) *
                                                  2 * hd * dim;
                                    memcpy(qdst + static_cast<size_t>(h) * hd * dim,
                                           hs,
                                           static_cast<size_t>(hd) * dim * sizeof(float));
                                    memcpy(gdst + static_cast<size_t>(h) * hd * dim,
                                           hs + static_cast<size_t>(hd) * dim,
                                           static_cast<size_t>(hd) * dim * sizeof(float));
                                }
                                weights.layers[l].wq = {qdst, GGML_TYPE_F32};
                                weights.layers[l].wq_gate = {gdst, GGML_TYPE_F32};
                            }
                        }
                    }
                }
            } else {
                // GatedDeltaNet linear attention layer
                float* wqkv = load_hf_tensor(gguf_prefix + "attn_qkv.weight",
                                              gguf_to_hf, true);
                if (wqkv) weights.layers[l].w_qkv = {wqkv, GGML_TYPE_F32};

                float* wgate = load_hf_tensor(gguf_prefix + "attn_gate.weight",
                                               gguf_to_hf, true);
                if (wgate) weights.layers[l].w_attn_gate = {wgate, GGML_TYPE_F32};

                float* wbeta = load_hf_tensor(gguf_prefix + "ssm_beta.weight",
                                               gguf_to_hf, true);
                if (wbeta) weights.layers[l].w_ssm_beta = {wbeta, GGML_TYPE_F32};

                float* walpha = load_hf_tensor(gguf_prefix + "ssm_alpha.weight",
                                                gguf_to_hf, true);
                if (walpha) weights.layers[l].w_ssm_alpha = {walpha, GGML_TYPE_F32};

                weights.layers[l].ssm_a = load_hf_tensor(
                    gguf_prefix + "ssm_a", gguf_to_hf, true);

                float* wconv = load_hf_tensor(gguf_prefix + "ssm_conv1d.weight",
                                               gguf_to_hf, true);
                if (wconv) {
                    weights.layers[l].w_ssm_conv1d = {wconv, GGML_TYPE_F32};
                    weights.layers[l].ssm_conv1d_data = wconv;
                }

                float* wdt = load_hf_tensor(gguf_prefix + "ssm_dt.weight",
                                              gguf_to_hf, true);
                if (wdt) weights.layers[l].w_ssm_dt = {wdt, GGML_TYPE_F32};
                weights.layers[l].ssm_dt_bias = load_hf_tensor(
                    gguf_prefix + "ssm_dt.bias", gguf_to_hf, true);

                float* wout = load_hf_tensor(gguf_prefix + "ssm_out.weight",
                                              gguf_to_hf, true);
                if (wout) weights.layers[l].w_ssm_out = {wout, GGML_TYPE_F32};

                weights.layers[l].ssm_norm = load_hf_tensor(
                    gguf_prefix + "ssm_norm.weight", gguf_to_hf, true);
            }

            // Biases (optional)
            weights.layers[l].bq = load_hf_tensor(
                gguf_prefix + "attn_q.bias", gguf_to_hf, true);
            weights.layers[l].bk = load_hf_tensor(
                gguf_prefix + "attn_k.bias", gguf_to_hf, true);
            weights.layers[l].bv = load_hf_tensor(
                gguf_prefix + "attn_v.bias", gguf_to_hf, true);
            if (l == 0 && weights.layers[l].bq) config.qkv_bias = true;

            // QK-norm weights (optional)
            weights.layers[l].attn_q_norm = load_hf_tensor(
                gguf_prefix + "attn_q_norm.weight", gguf_to_hf, true);
            weights.layers[l].attn_k_norm = load_hf_tensor(
                gguf_prefix + "attn_k_norm.weight", gguf_to_hf, true);

            // FFN weights
            weights.layers[l].ffn_norm = load_hf_tensor(
                gguf_prefix + "ffn_norm.weight", gguf_to_hf);

            float* wg = load_hf_tensor(gguf_prefix + "ffn_gate.weight", gguf_to_hf, true);
            if (wg) weights.layers[l].w_gate = {wg, GGML_TYPE_F32};

            float* wu = load_hf_tensor(gguf_prefix + "ffn_up.weight", gguf_to_hf, true);
            if (wu) weights.layers[l].w_up = {wu, GGML_TYPE_F32};

            // For models without a gated FFN (e.g. GPT-NeoX), map the single
            // MLP projection onto w_gate so the forward path can use it.
            if (!wg && wu) {
                weights.layers[l].w_gate = weights.layers[l].w_up;
            }

            float* wd = load_hf_tensor(gguf_prefix + "ffn_down.weight", gguf_to_hf, true);
            if (wd) weights.layers[l].w_down = {wd, GGML_TYPE_F32};

            // Validate essential weights for standard attention layers
            if (!is_linear) {
                bool attn_ok = weights.layers[l].wq.valid() &&
                               weights.layers[l].wk.valid() &&
                               weights.layers[l].wv.valid();
                bool ffn_ok  = weights.layers[l].w_gate.valid() &&
                               weights.layers[l].w_down.valid();
                if (!weights.layers[l].attn_norm || !attn_ok ||
                    !weights.layers[l].wo.valid() || !weights.layers[l].ffn_norm ||
                    !ffn_ok) {
                    fprintf(stderr, "Error: missing HF weights for layer %d\n", l);
                    return false;
                }
            }

            fprintf(stderr, "\r  Loading layer %d/%d%s...",
                    l + 1, config.num_layers,
                    is_linear ? " (linear)" : "");
        }
        fprintf(stderr, "\n");

        // Qwen3.5 uses (1 + weight) RMSNorm: the HF checkpoint stores the raw
        // weight (e.g. input_layernorm[0]=1.0) while the runtime applies
        // (1+weight). The GGUF conversion bakes the +1 into the stored tensor
        // (verified: GGUF norm == HF norm + 1 for attn/ffn/output/q/k norms,
        // but NOT for the GDN ssm_norm, which uses standard scaling). Add the
        // +1 here for HF-directory loads so forward matches the GGUF path.
        if (config.architecture == "qwen35" || config.architecture == "qwen35moe") {
            auto add1 = [](float* a, int n) {
                for (int i = 0; i < n; i++) a[i] += 1.0f;
            };
            if (weights.output_norm) add1(weights.output_norm, config.hidden_size);
            for (auto& lw : weights.layers) {
                if (lw.attn_norm) add1(lw.attn_norm, config.hidden_size);
                if (lw.ffn_norm) add1(lw.ffn_norm, config.hidden_size);
                if (lw.attn_q_norm) add1(lw.attn_q_norm, config.head_dim);
                if (lw.attn_k_norm) add1(lw.attn_k_norm, config.head_dim);
                // ssm_norm deliberately NOT shifted (standard RMSNorm scaling)
            }
            fprintf(stderr, "  Applied Qwen3.5 (1+weight) RMSNorm correction\n");
        }

        // Initialize KV cache
        init_ctx_cap();
        kv_cache.init(config.num_layers, ctx_cap, config.kv_dim);

        return true;
    }

    // Load a tensor from SafeTensors, dequantizing to F32
    float* load_hf_tensor(
        const std::string& gguf_name,
        const std::unordered_map<std::string, std::pair<std::string, size_t>>& name_map,
        bool optional = false)
    {
        auto it = name_map.find(gguf_name);
        if (it == name_map.end()) {
            if (!optional) {
                fprintf(stderr, "Warning: HF tensor for '%s' not found\n",
                        gguf_name.c_str());
            }
            return nullptr;
        }

        const std::string& hf_name = it->second.first;
        size_t file_idx = it->second.second;

        auto st_it = safetensors.tensors.find(hf_name);
        if (st_it == safetensors.tensors.end()) return nullptr;

        const SafeTensorInfo& info = st_it->second;
        int64_t n = info.num_elements();

        // Get raw data pointer
        const void* raw = safetensors.get_tensor_data(info, file_idx);
        if (!raw) {
            if (!optional) {
                fprintf(stderr, "Error: cannot get data for HF tensor '%s'\n",
                        hf_name.c_str());
            }
            return nullptr;
        }

        // Allocate and dequantize to F32
        weight_storage.emplace_back(n);
        float* data = weight_storage.back().data();
        safetensors.dequantize_to_f32(raw, data, n, info.dtype);
        return data;
    }
};

#endif // LLM_MODEL_H
