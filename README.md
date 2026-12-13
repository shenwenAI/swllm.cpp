<!-- Language Selector -->
<div align="center">

[🇺🇸 English](README.md) | [🇨🇳 简体中文](README_zh_CN.md)

</div>

# swllm.cpp

A lightweight, high-performance LLM (Large Language Model) inference engine written in C++ with multi-platform GPU acceleration (CUDA, Vulkan, Intel GPU) and CPU-only support. Designed for efficient local deployment of LLMs with minimal dependencies.

[![][license-shield]][license]
[![][stars-shield]][stars]
[![][cuda-shield]][cuda]
[![][rocm-shield]][rocm]
[![][intel-shield]][intel]
[![][cpu-shield]][cpu]

[license-shield]: https://img.shields.io/github/license/shenwenAI/swllm.cpp
[stars-shield]: https://img.shields.io/github/stars/shenwenAI/swllm.cpp
[cuda-shield]: https://img.shields.io/badge/CUDA-Supported-green
[rocm-shield]: https://img.shields.io/badge/ROCm-Supported-orange
[intel-shield]: https://img.shields.io/badge/Intel_GPU-Supported-blue
[cpu-shield]: https://img.shields.io/badge/CPU-Only-gray
[license]: LICENSE
[stars]: https://github.com/shenwenAI/swllm.cpp
[cuda]: https://developer.nvidia.com/cuda-toolkit
[rocm]: https://www.amd.com/en/products/graphics/workstations/amd-rocm.html
[intel]: https://www.intel.com/content/www/us/en/developer/tools/oneapi/dpcpp-compiler.html
[cpu]: #

## Features

- **Pure C++ Implementation** — No Python dependencies required for inference
- **Multi-Platform GPU Acceleration** — CUDA (NVIDIA), **Vulkan** (any vendor: AMD, Intel iGPU/Arc, NVIDIA — builds with plain g++/clang, no vendor toolkit), and Intel GPU via SYCL/DPC++ (Arc & iGPU, oneAPI)
- **CPU-Only Mode** — Optimized AVX2/AVX512 CPU inference without GPU
- **Single Header Design** — Header-only library for easy integration
- **Multiple Model Formats** — Direct HuggingFace format & GGUF support (standard, K-quant and FP8 types; the IQ series is not implemented)
- **Complete GGUF Quantization** — F32, F16, FP8, Q2/Q3/Q4/Q5/Q6/Q8 all variants (K_M/K_S/K_L/IQ_XS/IQ_XM/IQ_XL)
- **OpenAI-Compatible API** — `/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/health`; concurrent thread-per-connection server
- **Built-in Web Chat UI** — Served at `/` with i18n (en/zh/ja), streaming, tool-confirmation dialogs, collapsible thinking blocks; chat history and in-flight generations survive page refresh
- **Resumable Streaming** — Background generation jobs (`job_id` + `GET /v1/jobs/<id>`): a disconnect or refresh never aborts generation, and reconnecting tails the running job
- **Chat Templates** — Automatic ChatML-style templates for popular models
- **Interactive Mode** — Conversational REPL for testing

## Supported Models

### Latest Models (2024-2025)

| Model Family | Variants | Architecture | Format Support |
|--------------|----------|--------------|----------------|
| **Qwen3.5** | 0.8B, 9B verified (family-wide via tensor-shape geometry) | GatedDeltaNet + gated Attention | GGUF (BF16 / Q4_K_M); HF dir: no Q-gate split yet |
| **Qwen3.5 MoE** | 35B-A3B, 122B-A10B | Mixture of Experts | HF + GGUF |
| **Qwen3** | 0.6B, 1.7B, 4B, 8B, 14B, 32B | Standard Transformer | HF + GGUF |
| **MiniMax 2.5** | MiniMax-Text-01 | LLaMA-compatible | HF + GGUF |
| **Kimi 2.5** | Kimi-k1.5, Kimi-Dev | Long-context Transformer | HF + GGUF |
| **DeepSeek V3** | DeepSeek-V3, V3.1 | MoE + Multi-token | HF + GGUF |

### Mainstream Models

> **Read this before trusting a `--gpu` number.** The device-resident CUDA
> pipeline can still decline a model, in which case `--gpu` loads it but silently
> runs the **CPU** forward. Startup prints one of:
>
>     Device-resident forward: active (238 MB on GPU)              <- really on the GPU
>     Device-resident forward: unsupported weight type 6 ... falling back
>
> It declines when the model is MoE, when `head_dim <= 0`, or when a tensor uses a
> type that cannot be dequantized at all. The types with **native** device kernels
> are `F32` `F16` `BF16` `Q8_0` `Q4_K` `Q5_K` `Q6_K`; anything else that
> `dequantize()` understands (`Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q2_K`, `Q3_K`, the
> FP8 types) is expanded to F32 once at load time so the model still runs on the
> GPU. That costs roughly 7x the file size in VRAM for a fully expanded model, and
> if it does not fit, the CPU fallback still applies.
>
> Two older refusals are now gone: every non-Qwen architecture used to be refused
> because `rope_neox` doubled as an architecture whitelist (so Llama/Gemma/Mistral
> GGUF files ran the CPU forward under `--gpu`), and any non-native weight type used
> to disable residency for the whole file.

Verified on Tesla V100-SXM2-32GB (sm_70) + Xeon Gold 6133 with greedy decoding
(`-t 0 --top-k 1`), not inferred from the weight-name mapping:

| Model Family | Verified on | CPU output | GPU device-resident | Notes |
|--------------|-------------|------------|---------------------|-------|
| **Qwen3.5** (dense) | 0.8B / 9B / 27B `Q4_K_M` | ✅ coherent | ✅ yes | Hybrid attention + GatedDeltaNet |
| **LLaMA 3.2** | 1B, 3B `Q4_K_M` | ✅ coherent | ✅ yes | `arch=llama` |
| **SmolLM2** | 1.7B `Q4_K_M` | ✅ coherent | ✅ yes | `arch=llama` |
| **Mistral / Ministral** | Ministral-3-3B `Q4_K_M` | ✅ coherent | ✅ yes | `arch=mistral3` |
| **Gemma 3** | 1B `Q4_K_M` | ❌ produces noise | ❌ falls back | Two separate gaps, see below |
| **Phi-4** | Phi-4-mini `Q4_K_M` | ❌ load error | — | `missing weights for layer 0` |
| **Qwen MoE** | Qwen4-35B-A3B | ❌ load error | ❌ | MoE and split GGUF both unsupported |

**Gemma 3** fails for two independent reasons, only one of which is fixed:

1. Its RMSNorm is `rmsnorm(x) * (1 + w)`. llama.cpp adds the 1.0 at load time, so
   GGUF files store the raw weight. swllm only did this on the HF path for
   Qwen3.5; the GGUF path now applies it for `gemma`/`gemma2`/`gemma3`/`gemma3n`.
2. It still needs sliding-window attention (gemma3 alternates local and global
   layers) and per-layer-type RoPE theta, neither of which is implemented. It also
   trips the weight-type gate: `unsloth/gemma-3-1b-it-GGUF`'s `Q4_K_M` file
   contains `Q5_0` tensors (type 6), so it loses GPU residency as well.

Families listed in earlier revisions of this README as "Full support" — Yi 1.5,
Baichuan 2, InternLM 2.5, GLM-4, Command-R+, Falcon H1, StableLM 2, OLMo 2 — were
never verified end to end and should be treated as **untested**. Having weight-name
mapping for an architecture is not the same as that architecture running.

### Custom Architecture Support

The framework supports **custom model architectures** through:

1. **Automatic Detection**: Unknown `model_type` in `config.json` automatically falls back to generic transformer architecture
2. **Plugin Registration**: Register custom architectures via `register_architecture()` API
3. **Weight Mapping**: Flexible tensor name mapping for custom weight formats
4. **Configuration Override**: Manual config parameter override for non-standard models

```cpp
// Example: Register custom architecture
ModelConfig custom_config;
custom_config.architecture = "my_custom_arch";
custom_config.hidden_size = 4096;
custom_config.num_heads = 32;
// ... set other parameters
model.register_custom_config(custom_config);
```

> **Note:** Any LLaMA-architecture model in GGUF format is supported. Direct HuggingFace format models (`.safetensors` + `tokenizer.json` + `config.json`) are also supported without conversion. Custom models with standard transformer structure can be loaded even without explicit architecture registration.

## Quick Start

### Installation

#### Build with CUDA (NVIDIA GPU)

```bash
# Clone the repository
git clone https://github.com/shenwenAI/swllm.cpp.git
cd swllm.cpp

# Build with CUDA support
mkdir build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release -DGPU_BACKEND=CUDA
make -j$(nproc)
```

#### Build with Vulkan (AMD · Intel iGPU/Arc · NVIDIA)

One backend for every vendor. Unlike the CUDA and SYCL builds it needs **no vendor
toolkit** — a Vulkan loader plus `glslangValidator` (used at build time to compile the
GLSL kernels to SPIR-V) is enough, so it compiles with plain g++/clang and then runs on
ANV (Intel), RADV (AMD), NVK (NVIDIA) or lavapipe (software).

```bash
# Debian/Ubuntu prerequisites
sudo apt install libvulkan-dev glslang-tools vulkan-tools
# Fedora: sudo dnf install vulkan-headers glslang
# Khronos SDK: source $VULKAN_SDK/setup_env.sh so glslangValidator is on PATH

git clone https://github.com/shenwenAI/swllm.cpp.git
cd swllm.cpp
mkdir build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release -DGPU_BACKEND=Vulkan
make -j$(nproc)

./swllm -m model.gguf --gpu -p "Hello"
```

On Windows, install the Khronos Vulkan SDK and configure from a developer prompt —
`glslangValidator.exe`, the headers and `vulkan-1.lib` are all in there. If CMake does not
find them on its own, pass `-DVulkan_INCLUDE_DIR=%VULKAN_SDK%\Include` and
`-DVulkan_LIBRARY=%VULKAN_SDK%\Lib\vulkan-1.lib`.

The forward pass is fully device-resident, like the CUDA backend: weights, activations,
the KV-cache mirror and the GatedDeltaNet recurrent states all live in one storage buffer
(the "arena"), a token is recorded into a single command buffer, and the host synchronises
once per token instead of once per matmul. On integrated GPUs the arena is host-coherent
memory, so CPU and GPU share it with no staging copies at all.

Device-side weight types: F32, F16, BF16, Q8_0, Q4_K, Q5_K, Q6_K.

| Environment variable | Effect |
|----------------------|--------|
| `SWLLM_VK_ARENA_MB`  | Arena size in MB (default 2048). Qwen3.5-0.8B uses ~890 MB for BF16 and ~600 MB for Q4_K_M, so the default is enough; raise it for bigger models. On exhaustion the device pipeline reports it and falls back instead of producing noise. |
| `SWLLM_VK_DEVICE`    | Substring match against the device name to force a specific GPU (e.g. `llvmpipe` to exercise the backend with no GPU). |
| `SWLLM_VK_NOSUB`     | `1` forces the shared-memory reduction path (used to isolate subgroup bugs). |
| `SWLLM_VK_CACHE_DIR` | Directory for the persisted `VkPipelineCache`. |

> **Notes:**
> - Check a Vulkan device is visible first: `vulkaninfo --summary` should list your GPU.
> - **AMD GPUs: this is the working GPU path today** — the ROCm/HIP backend below is still unimplemented.
> - The backend probes subgroup arithmetic at startup and only uses it if the hardware answers correctly. Intel Gen8–10 (e.g. UHD 630) reports 32-wide subgroups but its vec4 driver backend reduces over just 16 lanes; without that check every GEMV would be silently wrong. If you see `reports 32-wide subgroups but fails the reduce check` in the log, that fallback is active and expected.
> - Tests: `ctest` runs `test_vulkan`, which cross-checks every kernel (including all four K-quant block layouts) against the CPU reference implementations.
> - Performance probe: `./build-vk/bench_gemv [N]` reports GB/s *and* G elements/s per weight type. Batch-1 decode here is governed by the element rate (`decode ≈ params / element-rate`), which is why quantizing 0.8B from BF16 to Q4_K_M (1.5x fewer bytes) barely changes tok/s. The baseline table lives in the header comment of `tests/bench_gemv.cpp`; run it after touching any kernel. It is not a ctest test on purpose — timings make bad CI gates.
> - Memory: the embedding table and (for tied models) the LM head stay in the file's native type, and an embedding lookup dequantizes just the one row a token needs. Qwen3.5-0.8B peaks at ~2.2 GB RSS instead of ~3.1 GB, on every backend.

**Measured — Intel UHD 630 (CoffeeLake-S GT2) on an i3-9100T, 4 cores, 7.6 GB RAM, Mesa ANV (Vulkan 1.4.354), Qwen3.5-0.8B, `seed 42`, 96 tokens, median of 2 runs:**

All columns rebuilt from one tree; generation speed in tok/s:

| weights | CPU (g++) | CPU (icpx, GPU unused) | SYCL (icpx) | **Vulkan (g++)** |
|---|---|---|---|---|
| BF16 (1436 MB) | 3.8 | **11.2** | 10.8 | 9.0 |
| Q4_K_M (494 MB) | 3.3 | 6.0 | 5.7 | **9.1** |

Two things this box makes visible:

- **For BF16 the compiler matters more than the iGPU.** The same CPU code built with `icpx`
  runs ~3x faster than with `g++` and beats both GPU paths, because batch-1 decode is
  memory-bandwidth bound and the iGPU shares the i3-9100T's RAM bus. On hardware with
  dedicated VRAM (Arc, RDNA2 such as a 680M) the GPU columns scale much better.
- **Vulkan wins decisively on quantized weights**, because Q4_K/Q5_K/Q6_K GEMV runs on the
  device while the SYCL backend has no block-quantized kernel and falls back to the CPU
  (9.1 vs 5.7 tok/s). That case is largely why this backend exists.

Compare builds with the compiler held fixed: `g++` CPU 3.8 → `g++` Vulkan 9.0 is 2.4x.
SYCL's 10.8 includes an `icpx` effect, not just its kernels'.

#### Build with ROCm (AMD GPU)

```bash
# Clone the repository
git clone https://github.com/shenwenAI/swllm.cpp.git
cd swllm.cpp

# Build with ROCm support
mkdir build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release -DGPU_BACKEND=ROCm \
    -DCMAKE_CXX_COMPILER=/opt/rocm/llvm/bin/clang++ \
    -DCMAKE_C_COMPILER=/opt/rocm/llvm/bin/clang
make -j$(nproc)
```

> **Status:** the ROCm/HIP backend is not implemented yet — this configuration silently builds the CPU engine. For AMD GPUs use the **Vulkan** build above; it runs on RADV with no extra toolkit.

#### Build with Intel GPU (Arc, iGPU)

```bash
# Clone the repository
git clone https://github.com/shenwenAI/swllm.cpp.git
cd swllm.cpp

# Source Intel oneAPI environment
source /opt/intel/oneapi/setvars.sh

# Build with Intel GPU support (SYCL/DPC++)
mkdir build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release -DGPU_BACKEND=SYCL \
    -DCMAKE_CXX_COMPILER=icpx \
    -DCMAKE_C_COMPILER=icx
make -j$(nproc)

# Run on the GPU
./swllm -m model.gguf --gpu -p "Hello"
```

> **Notes:**
> - Verify the device is visible first: `sycl-ls` should list a `[level_zero:gpu]` entry.
> - On Linux, non-root users must be in the `render` group to access `/dev/dri/renderD128` (`usermod -aG render <user>`, then re-login).
> - The SYCL path offloads F32/F16/BF16 projection weights to the GPU; block-quantized weights (Q4_K etc.) currently run on the fused CPU kernels.
> - Integrated GPUs (e.g. UHD 630) share system-RAM bandwidth with the CPU, so batch-1 decode may not beat a good CPU build; the win is on discrete Arc GPUs with dedicated VRAM.

#### Build for CPU-Only (No GPU Required)

```bash
# Clone the repository
git clone https://github.com/shenwenAI/swllm.cpp.git
cd swllm.cpp

# Build with CPU-only support (AVX2/AVX512 optimized)
mkdir build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release -DGPU_BACKEND=CPU
make -j$(nproc)
```

> **Note:** For best CPU performance, ensure your compiler supports AVX2 or AVX512 instructions. The build will auto-detect and enable appropriate instruction sets.

### Basic Usage

```bash
# Simple inference with GGUF model
./swllm -m model.gguf -p "Hello, world!"

# Load HuggingFace format model directly (no conversion needed)
./swllm -m ./Qwen3-0.6B/ -p "Hello, world!"

# With custom parameters (-n = max tokens, --threads = CPU workers)
./swllm -m model.gguf -p "Explain quantum computing:" -n 256 --threads 8

# Interactive chat mode
./swllm -m model.gguf -i

# CPU-only mode (when built without GPU support)
./swllm -m model.gguf -p "Hello!" --threads 16

# Any supported GGUF quantization (see the table below for the exact list)
./swllm -m model-Q4_K_M.gguf -p "Test"
./swllm -m model-Q8_0.gguf -p "Test"

# Fixed-length benchmark run: ignore EOS so -n tokens are always generated
./swllm -m model-Q4_K_M.gguf -p "Test" -n 200 --ignore-eos -t 0 --top-k 1
```

### Start HTTP Server

```bash
# Start OpenAI-compatible API server (Web chat UI included)
./swllm -m model.gguf --server --port 8080 --api-key mysecret

# Open the built-in Web UI
open http://localhost:8080/

# Chat completion (streaming)
curl -N http://localhost:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer mysecret" \
  -d '{
    "model": "model",
    "messages": [{"role": "user", "content": "Hello!"}],
    "stream": true
  }'
```

| Route | Method | Description |
|-------|--------|-------------|
| `/` , `/app.html` | GET | Built-in Web chat UI (standalone HTML also downloadable) |
| `/v1/chat/completions` | POST | Chat API, streaming (SSE) + non-streaming, tool calls |
| `/v1/completions` | POST | Legacy text-completion API |
| `/v1/models` | GET | Model listing |
| `/v1/jobs/<id>` | GET | Status / output of a background generation job |
| `/v1/upnp` | GET/POST | Router port-mapping toggle |
| `/health` | GET | Liveness probe (no auth) |

**Background generation & resume.** Chat requests accept an optional `job_id`. Generation runs on a detached worker writing to a job buffer, so a page refresh, network drop, or client timeout never aborts it; reconnecting with the same `job_id` (or polling `GET /v1/jobs/<id>`) retrieves the running/completed output. The Web UI uses this automatically via `localStorage`.

**Authentication.** When `--api-key` is set, all `/v1/*` routes require `Authorization: Bearer <key>` (the Web UI has a key field; `/` and `/health` stay open). Server-side tools (`/v1/tools/execute`: shell / code interpreter / file editor / web search) execute on the host and are **refused unless the server runs with `--api-key`** — never expose them unauthenticated.

## Benchmarks

Measured on one node: Tesla V100-SXM2-32GB (sm_70, 80 SM, ~900 GB/s HBM2) +
Intel Xeon Gold 6133 under a **9.2-core** cgroup quota, CUDA 12.6.85,
`-march=native`. Reference is llama.cpp master `e68935ee8bf4` built in the same
session with `-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=70 -DGGML_NATIVE=ON`.
Both engines get 9 threads (`-t 9` / `--threads 9`), greedy decoding, and
`-n 200` with `--ignore-eos` so decode is measured over a fixed token count.

**Every pair below was measured back to back.** This is a 9.2-core slice of a
shared 80-core host, and the same cell measured 28.5 / 18.7 / 35.1 / 27.5 tok/s at
four different times hours apart, so a ratio built from runs taken at different
moments is not meaningful. Full method notes, including a page-cache effect that
cost 1.5-1.9x on one pass, are in `BENCHMARK_V100.md`.

### GPU decode (tok/s, higher is better)

| model | llama.cpp | swllm | attainment |
|---|---:|---:|---:|
| Ministral-3-3B-Instruct Q4_K_M | 158.3 | 138.1 | **87.3%** |
| Qwen3.5-0.8B BF16 | 247.8 | 171.8 | 69.3% |
| SmolLM2-1.7B-Instruct Q4_K_M | 330.3 | 214.2 | 64.9% |
| Llama-3.2-3B-Instruct Q4_K_M | 216.6 | 138.7 | 64.0% |
| Llama-3.2-1B-Instruct Q4_K_M | 464.3 | 285.7 | 61.5% |
| Qwen3.6-27B Q4_K_M | 37.2 | 21.4 | 57.5% |
| Qwen3.5-9B Q4_K_M | 103.4 | 53.5 | 51.8% |
| Qwen3.5-0.8B Q4_K_M | 359.2 | 185.9 | 51.8% |
| Qwen3.5-0.8B Q8_0 | 333.6 | 167.6 | 50.2% |
| Qwen3.5-0.8B Q3_K_S | 365.4 | 150.3 | 41.1% |
| Qwen3.5-0.8B Q4_0 | 373.4 | 149.0 | 39.9% |
| gemma-3-1b-it Q4_K_M | 272.6 | 169.6 | 62.2% |

### CPU decode (tok/s, 9 threads)

| model | llama.cpp | swllm | attainment |
|---|---:|---:|---:|
| Qwen3.5-0.8B BF16 | 18.4 | 21.4 | **116.2%** |
| Qwen3.5-0.8B Q8_0 | 21.0 | 18.5 | **88.0%** |
| Qwen3.5-0.8B Q4_K_M | 27.5 | 10.5 | 38.1% |
| Qwen3.6-27B Q4_K_M | 1.71 | 0.70 | 40.9% |
| Qwen3.5-9B Q4_K_M | 5.5 | 1.8 | 33.0% |

### Prefill is not competitive, and the reason is structural

`Model::forward()` processes one token at a time and prefill just loops over it;
llama.cpp batches the whole prompt, so weights are read once for N tokens instead
of N times. On Qwen3.5-0.8B pp512: llama.cpp ~11600-15000 tok/s vs swllm ~193.
Batching it needs a batched quantized GEMM (today's `sy_gemv` is batch=1) plus
causally-masked batched attention. Note the ceiling on hybrid models: most
Qwen3.5 layers are GatedDeltaNet **recurrent** layers whose state updates per
token, so they cannot be batched across positions at all -- only the
full-attention layers and the FFN (about half the element work) can.

### Where the remaining GPU gap is

Not kernel launches. Whole-token CUDA Graph capture is implemented
(`SWLLM_GRAPH=1`) and measured **neutral** -- 177.4 vs 177.9 tok/s on 0.8B,
52.4 vs 52.6 on 9B, both inside noise. Decode here issues ~600 kernels per token
that each touch a 1024-wide vector, so the cost is GPU-side execution and
scheduling of many tiny kernels, which a graph does not remove. Fusing them is the
lever. See `OPTIMIZATION_GUIDE.md`.

## Command Line Options

| Option | Description | Default |
|--------|-------------|---------|
| `-m <path>` | Model file path (GGUF or HF directory) | Required |
| `-p <text>` | Prompt for generation | `Hello` |
| `-s <text>` | System prompt | `You are a helpful assistant.` |
| `-n <num>` | Maximum tokens to generate | 256 |
| `-c <num>` | Context length cap | model's, auto-capped to 16384 |
| `-t <num>` | Sampling **temperature** — *not* thread count, see `--threads` | 0.8 |
| `--threads <num>` | CPU worker threads (OpenMP) for the CPU backend | OpenMP default |
| `--ignore-eos` | Keep generating past EOS, so `-n` tokens are always produced. Matches `llama-bench`, which never stops early; without it a decode benchmark measures however many tokens the model felt like emitting | off |
| `--temperature/--top-k/--top-p/--repeat-penalty/--seed` | Sampling controls | 0.8 / 40 / 0.9 / 1.1 / random |
| `--gpu` / `--cpu` | Select GPU (CUDA or SYCL per build) or CPU backend | CPU |
| `-i` | Interactive chat mode | Disabled |
| `--server` | OpenAI-compatible HTTP server + Web UI | Disabled |
| `--port <num>` | Server port | 8080 |
| `--api-key <key>` | Require `Bearer` auth on `/v1/*` (also required for `/v1/tools/execute`) | none |
| `--model-name <name>` | Name reported by `/v1/models` | `swllm.cpp` |
| `--upnp` | Request router port mapping (UPnP IGD) | Disabled |
| `--no-chat-template` | Disable automatic ChatML template | Enabled |
| `--no-thinking` | Hide think-block reasoning output | shown |
| `--info` | Print model info and exit | — |

## Quantization Formats

swllm.cpp supports the standard GGUF types, the K-quant family and the FP8 types. **The IQ series is not implemented** — there is no `GGML_TYPE_IQ*` in the format enum, so IQ files cannot be loaded.

Supported: `F32` `F16` `BF16` `F8_E4M3` `F8_E5M2` `Q4_0` `Q4_1` `Q5_0` `Q5_1` `Q8_0` `Q8_1` `Q2_K` `Q3_K` `Q4_K` `Q5_K` `Q6_K`.

**Which of those actually run on the GPU depends on the backend.** The device-resident CUDA pipeline implements `F32` `F16` `BF16` `Q8_0` `Q4_K` `Q5_K` `Q6_K` only. For any other type — `Q2_K`, `Q3_K`, `Q4_0`, `Q5_0`, and the mixed-type `UD-*` files whose tensors span several formats — `--gpu` still loads the model but runs the **CPU** forward path, printing `Device-resident forward: unsupported weight type ... falling back`. Check for `Device-resident forward: active` in the startup log before trusting a `--gpu` number. On the CPU backend every supported type has a fused kernel except the rarely used `Q4_1`/`Q5_1`/`Q8_1`, which dequantize to a temporary F32 buffer.

### Hardware Compatibility Guide

| Target Hardware | Recommended Format | Quality Level |
|-----------------|-------------------|---------------|
| **High-End GPU** (RTX 4090, RX 7900 XTX, Arc A770) | Q8_0 / BF16 | Maximum |
| **Mid-Range GPU** (RTX 4070, RX 7800 XT, Arc A750) | Q6_K / Q5_K_M | Excellent |
| **Entry GPU** (RTX 3060 12GB, RX 7600, Arc A580) | Q4_K_M | Good (Recommended) |
| **Low VRAM GPU** (8GB or less) | Q3_K_M / Q3_K_S | Fair |
| **Ultra-Low VRAM** (4-6GB) | Q2_K | Minimum Viable |
| **CPU-Only** (System RAM) | Any format | Depends on format |

> **Note:** Memory usage varies by model size. Actual memory usage may vary by ~10-15%.

### Complete GGUF Quantization Table

#### 2-bit Quantization

| Format | Quality | Speed | Best For |
|--------|---------|-------|----------|
| **Q2_K** | Fair | Medium | Ultra-low VRAM GPUs (4-6GB) |

#### 3-bit Quantization

| Format | Quality | Speed | Best For |
|--------|---------|-------|----------|
| **Q3_K_S** | Good | Medium | Low VRAM GPUs (6-8GB) |
| **Q3_K_M** | Good | Medium | Low VRAM GPUs (8GB) |
| **Q3_K_L** | Very Good | Medium | Entry GPUs (8-10GB) |

#### 4-bit Quantization (Most Popular)

| Format | Quality | Speed | Best For |
|--------|---------|-------|----------|
| **Q4_K_S** | Good | Fast | Entry GPUs (8GB) |
| **Q4_K_M** | **Very Good** | Fast | **Most Users (8-12GB)** ⭐ |

#### 5-bit Quantization

| Format | Quality | Speed | Best For |
|--------|---------|-------|----------|
| **Q5_K_S** | Very Good | Medium | Mid-Range GPUs (10-12GB) |
| **Q5_K_M** | **Excellent** | Medium | **Quality-focused (12GB+)** ⭐ |

#### 6-bit Quantization

| Format | Quality | Speed | Best For |
|--------|---------|-------|----------|
| **Q6_K** | **Excellent** | Medium | High-quality inference (12-16GB) |

#### 8-bit Quantization

| Format | Quality | Speed | Best For |
|--------|---------|-------|----------|
| **Q8_0** | **Near-Lossless** | Fast | High-end GPUs (16-24GB) |

#### Brain Floating Point (BF16)

| Format | Quality | Speed | Best For |
|--------|---------|-------|----------|
| **BF16** | **Maximum** | Fast | Research/Development (24GB+) |

#### Integer Quantization (IQ Series) — NOT SUPPORTED

There is no `GGML_TYPE_IQ*` in the format enum (`src/gguf.h`), so IQ files cannot be
loaded at all. Earlier revisions of this README tabulated eight IQ formats with
quality and speed ratings; none of them were implemented. Use `Q2_K` / `Q3_K_*` for
low-bitrate work instead.

### Quick Selection Guide

```
🎯 Most Users: Q4_K_M (best balance of quality/speed/memory)
🏆 Quality Focus: Q5_K_M or Q6_K (excellent quality with reasonable size)
💾 Memory Constrained: Q3_K_M (good quality in minimal space)
🔬 Maximum Quality: Q8_0 or BF16 (near-lossless, requires high VRAM)
⚡ Ultra-Low Memory: Q2_K (minimum viable quality)
⚠️  IQ2_*/IQ3_*/IQ4_* are not implemented -- do not pick them
```

> **Tip:** For most use cases, **Q4_K_M** offers the best balance of quality, speed, and memory usage. For maximum quality with reduced size, use **Q5_K_M** or **Q6_K**. Test multiple formats to find the optimal choice for your specific hardware and use case.

## HTTP API

### Endpoints

#### `GET /v1/models`

List available models.

```bash
curl http://localhost:8080/v1/models
```

#### `POST /v1/chat/completions`

Generate chat completion.

```bash
curl http://localhost:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "model-name",
    "messages": [
      {"role": "system", "content": "You are a helpful assistant."},
      {"role": "user", "content": "What is the capital of France?"}
    ],
    "stream": false,
    "max_tokens": 256
  }'
```

#### Streaming Response

```bash
curl http://localhost:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "model-name",
    "messages": [{"role": "user", "content": "Count to 5"}],
    "stream": true
  }'
```

## Project Structure

```
swllm.cpp/
├── src/
│   ├── main.cpp           # CLI entry point
│   ├── gguf.h             # GGUF file format parser
│   ├── safetensors.h      # SafeTensors parser
│   ├── hf_loader.h        # HuggingFace directory loader
│   ├── tensor.h           # Tensor operations (CPU/GPU)
│   ├── model.h            # LLaMA transformer model
│   ├── tokenizer.h        # BPE tokenizer
│   ├── sampler.h          # Token sampling strategies
│   ├── server.h           # HTTP API server
│   └── cuda_kernels.cu    # CUDA GPU kernels
├── tests/
│   └── test_gguf.cpp      # Unit tests
├── CMakeLists.txt         # Build configuration
└── README.md              # This file
```

## Requirements

### Core Requirements

- **C++ Compiler** with C++17 support (GCC 8+, Clang 7+, MSVC 2019+)
- **CMake** 3.15+

### GPU Backend Options (Choose One)

#### NVIDIA CUDA
- **CUDA Toolkit** 11.0+
- **cuBLAS** (optional, for optimized matrix operations)
- NVIDIA GPU with compute capability 6.0+

#### AMD ROCm
- **ROCm** 5.0+ 
- **HIP SDK**
- AMD GPU (RDNA2/RDNA3 or CDNA architecture recommended)
- Linux OS required

#### Intel GPU (SYCL/DPC++)
- **Intel oneAPI Base Toolkit** 2023+
- **Intel oneAPI DPC++ Compiler**
- Intel Arc GPU or Intel integrated graphics (Iris Xe, UHD)
- Windows/Linux supported

### CPU-Only Mode

No special requirements - works on any x86_64 CPU with AVX2 support. AVX512 will be auto-detected and enabled if available.

## Getting Models

### GGUF Models

Download GGUF models from:

- [TheBloke's GGUF Collection](https://huggingface.co/models?search=gguf)
- [LM Studio](https://lmstudio.ai/models)
- [Ollama](https://ollama.ai/library)
- [HuggingFace GGUF Search](https://huggingface.co/models?search=gguf)

Example with Qwen3:

```bash
# Download a quantized model
# Visit: https://huggingface.co/models?search=gguf+qwen3

# Or use the HuggingFace hub
huggingface-cli download Qwen/Qwen3-0.6B-GGUF Qwen3-0.6B-Q4_K_M.gguf
```

### HuggingFace Format Models (Direct Support)

Use HuggingFace models directly without conversion:

```bash
# Download a HuggingFace model
huggingface-cli download Qwen/Qwen3-0.6B --local-dir ./Qwen3-0.6B

# Run directly (requires model.safetensors, tokenizer.json, config.json)
./swllm -m ./Qwen3-0.6B/ -p "Hello!"
```

Supported HuggingFace formats:
- `.safetensors` weight files
- `tokenizer.json` for tokenization
- `config.json` for model configuration
- `generation_config.json` (optional)

## Performance Tips

### GPU Optimization

#### NVIDIA GPU (Maximum Performance)

For **best NVIDIA GPU performance**, swllm.cpp includes specialized optimizations:

1. **Tensor Core Acceleration** — Automatic FP16/FP8 Tensor Core utilization on RTX 20/30/40 series
2. **Memory Coalescing** — Optimized memory access patterns for maximum bandwidth
3. **Kernel Fusion** — Fused attention and MLP kernels reduce memory transfers
4. **Multi-Stream Execution** — Overlap computation and data transfer
5. **Persistent Kernel** — Reduce kernel launch overhead for long sequences
6. **Flash Attention** — O(1) memory complexity attention implementation
7. **Paged KV Cache** — Efficient memory management for long context

**Recommended Settings:**
```bash
# Enable all optimizations (default for CUDA builds)
./swllm -m model.gguf -p "Hello" --gpu-layers 999

# For maximum throughput on datacenter GPUs (A100/H100)
./swllm -m model.gguf --server --port 8080 --batch-size 32
```

**Supported Architectures:**
- **Ampere** (RTX 30xx, A100): TF32/FP16 Tensor Cores
- **Ada Lovelace** (RTX 40xx): FP8 Tensor Cores + Sparse acceleration
- **Hopper** (H100): Transformer Engine + FP8 mixed precision
- **Volta/Turing** (V100, RTX 20xx): FP16 Tensor Cores

#### AMD GPU (ROCm)

1. **Matrix Core Support** — Leverage CDNA/RDNA matrix cores for FP16/INT8
2. **Wavefront Optimization** — Optimal wavefront size for GCN/RDNA architectures
3. **HBM2/HBM3 Bandwidth** — Maximize high-bandwidth memory utilization
4. **Async Compute** — Overlap compute and memory operations

**Recommended Settings:**
```bash
# Build with ROCm optimizations
cmake .. -DGPU_BACKEND=ROCm -DCMAKE_CXX_COMPILER=/opt/rocm/llvm/bin/clang++

# Run with optimal thread block size
./swllm -m model.gguf -p "Hello" --gpu-layers 999
```

**Supported Architectures:**
- **RDNA2** (RX 6000 series): Matrix Core acceleration
- **RDNA3** (RX 7000 series): Enhanced AI accelerators
- **CDNA2/3** (MI200/MI300): Datacenter-grade performance

#### Intel GPU (Arc, iGPU)

1. **Xe Matrix Extensions** — XMX acceleration for AI workloads
2. **Subgroup Operations** — Efficient SIMD execution
3. **Local Memory** — Optimize data reuse in L1 cache
4. **Unified Memory** — Zero-copy between CPU and GPU

**Recommended Settings:**
```bash
# Source oneAPI environment
source /opt/intel/oneapi/setvars.sh

# Build with SYCL optimizations
cmake .. -DGPU_BACKEND=SYCL -DCMAKE_CXX_COMPILER=icpx

# Run with device selection
./swllm -m model.gguf -p "Hello" --device gpu
```

**Supported Hardware:**
- **Arc A-Series** (A770, A750, A580): Full XMX support
- **Iris Xe** (11th/12th gen Intel): Integrated graphics acceleration
- **UHD Graphics** (Recent Intel): Basic GPU offload

### CPU Optimization

1. **CPU Threads** — Use `--threads` to match your physical core count (not hyperthreads). Under a container CPU quota, use the quota, not `nproc`: `cat /sys/fs/cgroup/cpu.max` and take `quota/period`. Oversubscribing a 9-core quota with 80 visible cores is measurably slower, and the auto default does not currently read the quota.
2. **Quantization** — Q4_K_M offers the best balance of speed and quality
3. **AVX512** — Enable AVX512 in BIOS if available for 2x CPU performance
4. **Memory Bandwidth** — Dual/quad-channel RAM improves CPU inference speed

### Model Selection

- **High-quality**: Q5_K_M or Q6_K
- **Balanced**: Q4_K_M (recommended)
- **Low-memory**: Q3_K_M
- **Ultra-low-memory**: Q2_K (the IQ series is not implemented)

## License

This project is licensed under the **[Apache-2.0 License](LICENSE)** (relicensed from GPL-3.0 in December 2026).

- ✅ Commercial use, modification, distribution, private use, patent grant
- ⚠️ Conditions: keep the copyright notice & license copy, state changes

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## Connect With Us

Stay updated with the latest developments, model releases, and community discussions:

<div align="center">

[![GitHub][github-badge]][github-link]
[![Hugging Face][hf-badge]][hf-link]
[![Twitter][twitter-badge]][twitter-link]

[github-badge]: https://img.shields.io/badge/GitHub-shenwenAI-181717?style=for-the-badge&logo=github
[github-link]: https://github.com/shenwenAI
[hf-badge]: https://img.shields.io/badge/Hugging_Face-shenwenAI-fcd022?style=for-the-badge&logo=huggingface
[hf-link]: https://huggingface.co/shenwenAI
[twitter-badge]: https://img.shields.io/badge/Twitter-@shenwenai-1DA1F2?style=for-the-badge&logo=twitter
[twitter-link]: https://x.com/shenwenai

</div>

## Acknowledgments

- [ggml](https://github.com/ggerganov/ggml) — Inspirational tensor computation library
- [llama.cpp](https://github.com/ggerganov/llama.cpp) — Pioneer in efficient LLM inference
- [HuggingFace](https://huggingface.co/) — Model formats and ecosystem
- [AMD ROCm](https://www.amd.com/en/products/graphics/workstations/amd-rocm.html) — AMD GPU computing platform
- [Intel oneAPI](https://www.intel.com/content/www/us/en/developer/tools/oneapi/overview.html) — Cross-architecture programming framework
- [SYCL/DPC++](https://www.khronos.org/sycl/) — Open standard for heterogeneous computing
