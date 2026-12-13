# GPU 推理速度优化指南

> **先读这一段：本仓库有两条 CUDA 路径，别优化错的那条。**
>
> | 文件 | 角色 | 谁在用 |
> |---|---|---|
> | `src/cuda_sy.cu` | `sy_*` 设备驻留前向：激活值、KV cache、GDN 状态常驻显存，一个 token = 一次异步提交 + 末尾一次同步 | **decode 实际走的路径**（`Model::forward_sycl`）。启动日志打印 `Device-resident forward: active` 时就是它 |
> | `src/cuda_kernels.cu` | `cuda_matmul*` / `cuda_rmsnorm` 等，经 `Compute::` 分派 | 设备驻留路径不可用时的回退（不支持的权重类型、MoE、`--cpu` 构建等） |
>
> 下面"已实施的优化"一节描述的内存池、权重缓存、`compute_stream`、`cublasSetStream`
> **全部属于 `cuda_kernels.cu`**。`cuda_sy.cu` 有自己独立的一套：权重缓存是
> `g_sy_weights`（`sy_weight` / `sy_weight_typed`），流是 `g_stream`。
> 想提速 decode，要看的是 `cuda_sy.cu`。
>
> 另：设备驻留路径只实现 F32/F16/BF16/Q8_0/Q4_K/Q5_K/Q6_K。其他类型（Q2_K、Q3_K、
> Q4_0、Q5_0，以及张量跨多种格式的 UD-* 文件）会打印
> `Device-resident forward: unsupported ... falling back` 并回退到 CPU 前向 ——
> 这时 `--gpu` 测到的其实是 CPU 速度。**采信任何 `--gpu` 数字前先确认看到了 `active`。**

## 问题分析

在 A100 GPU 上推理 0.5B 模型速度仅为 0.3 token/s，这明显低于预期性能。主要瓶颈在于：

1. **频繁的 CUDA 内存分配/释放** - 每个 token 生成时都进行 cudaMalloc/cudaFree
2. **同步的内存传输** - 使用 cudaMemcpy 而非异步传输
3. **权重重复传输** - 每个 token 都将权重从 CPU 传到 GPU
4. **未使用 CUDA Stream** - 无法重叠计算和数据传输

## 已实施的优化

### 1. GPU 内存池 (CUDAMemoryPool)

```cpp
// 避免频繁的 cudaMalloc/cudaFree
class CUDAMemoryPool {
    void* allocate(size_t size);
    void deallocate(void* ptr);
};
```

**效果**: 减少内存分配开销约 80-90%

### 2. 权重缓存 (GPUWeightCache)

```cpp
// 将权重持久化存储在 GPU 显存中
static std::unordered_map<const void*, GPUWeightCache> g_weight_cache;
```

**效果**: 消除权重的重复传输，节省约 70% 的 PCIe 带宽

### 3. CUDA Stream 异步执行

```cpp
static cudaStream_t compute_stream = nullptr;
cudaMemcpyAsync(..., compute_stream);
cudaStreamSynchronize(compute_stream);
```

**效果**: 允许数据传输与计算重叠

### 4. cuBLAS Stream 集成

```cpp
cublasSetStream(cublas_handle, compute_stream);
```

**效果**: 矩阵乘法也使用异步流

## 预期性能提升

上表来自一次 A100 + 0.5B 的早期会话，已不代表当前代码的任何可测量状态，保留会误导人。
当前实测数据（Tesla V100-SXM2-32GB / sm_70，与 llama.cpp 同机同模型同量化档对照）见
**`BENCHMARK_V100.md`**。

关于权重传输的那一条仍然成立且是设备驻留路径的核心：权重按宿主指针缓存
（`g_sy_weights`），只在首次触及时上传一次，之后每 token 零 PCIe 权重流量。
一个副作用值得知道——**懒上传发生在 prefill 期间**，所以用很短的 prompt 测 prefill
会把一次性上传成本算进平均值。本轮就因此把 0.8B 的 prefill 误读成 40–70 tok/s，
换 830-token prompt 摊薄后实为 176.5 tok/s。测 prefill 请用长 prompt。

## 进一步优化建议

### 1. 使用 FP16/BF16 推理

没有 `-DUSE_FP16` 这个开关（CMake 只有 `LLM_CUDA`、`LLM_OPENMP`、`GPU_BACKEND`）。
权重类型由模型文件本身决定，加载 BF16/F16 的 GGUF 即走对应对齐路径。

注意 **sm_70（Volta）没有 BF16 硬件支持**（sm_80+ 才有）：在 V100 上 BF16 档走
FP16/FP32 转换路径，这是预期行为而非异常。实测 0.8B BF16 的 decode 与 Q4_K_M 接近
（见 `BENCHMARK_V100.md`），因为 decode 是带宽/发射受限而不是算力受限。

### 2. 使用 INT8 量化模型

```bash
# 使用 Q8_0 或更低精度量化
./swllm -m model-Q8_0.gguf -p "test"
```

**预期提升**: 2-4x (取决于量化程度)

### 3. 批处理 prefill（当前最大的单项差距）

`Model::forward()` 一次只处理一个 token，prefill 也是逐 token 循环调用它；
llama.cpp 把整个 prompt 批处理。0.8B pp512 实测 llama.cpp 11629 tok/s、
swllm 193 tok/s —— 差 ~60×，这是结构性的：批处理让权重只从显存读一次服务 N 个 token，
而逐 token 要读 N 次。

```cpp
// 需要新增：一次处理 batch_size 个 token
float* forward_batch(int* tokens, int batch_size, int pos);
```

要做对需要三件事：量化权重的批量 GEMM 内核（现在的 `sy_gemv` 是 batch=1）、
带因果掩码的批量 attention、以及 KV 的批量写入。

**但要注意 Qwen3.5 这类混合架构的上限**：它多数层是 GatedDeltaNet **递归**层，
状态 `S` 逐 token 更新，本质上无法跨 token 批处理。只有 full-attention 层与 FFN
（约占一半元素工作量）可批。所以在 Qwen3.5 上批处理 prefill 的收益上限低于纯
Transformer 模型。

### 3b. 融合小内核（decode 的实际瓶颈）

本轮做过一次 CUDA Graph 实验，结论值得记录，因为它推翻了直觉：

decode 每 token 约 600 次 kernel launch，两点拟合给出 ~3.9 ms/token 的"固定开销"，
看起来完全被宿主提交速率卡住。把整 token 捕获成 `cudaGraphExec` 重放后（实现见
`SWLLM_GRAPH=1`），**A/B 实测在噪声内没有任何变化**：

    0.8B Q4_K_M   eager 177.4 / 177.7    graph 177.9 / 177.1 tok/s
    9B   Q4_K_M   eager  52.4 /  52.5    graph  52.6 /  52.7 tok/s

原因是那个"固定开销"分量其实随层数增长，是 **GPU 侧**工作量：0.8B 上 elementwise
内核只有 4 个 256 线程 block，跑在 80 个 SM 上，每个内核的执行+调度成本远大于其有效计算。
图能消除提交成本，消除不了这个。

**所以 decode 的下一项优化是融合，不是图**：把每层的 bias+rope、gate+residual、
以及 GDN 链（sigmoid / softplus / neg_exp_mul / l2norm×2 / gather×2 / conv /
pred / update / read，共约 11 个小内核）合并成少数几个内核。

### 4. 使用 Flash Attention

对于长序列，实现 Flash Attention 可以减少注意力机制的内存访问:

```cpp
// 需要重写 attention kernel
__global__ void flash_attention_kernel(...);
```

**预期提升**: 2-3x (对于长序列)

### 5. 多 GPU 并行

如果有多块 GPU，可以:
- 模型并行：将不同层分配到不同 GPU
- 数据并行：同时处理多个请求

## 性能监控

使用以下工具监控 GPU 利用率:

```bash
# 实时监控
watch -n 0.1 nvidia-smi

# 详细分析（需要先装 nsight-systems / 且容器允许 perf_event，最小集安装里没有）
nsys profile --stats=true ./swllm -m model.gguf -p "test"
```

`nvprof` 在 CUDA 12 已移除，用 `nsys` / `ncu` 代替。

## 编译说明

确保使用 Release 模式并启用 CUDA:

```bash
mkdir build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release -DGPU_BACKEND=CUDA \
         -DCMAKE_CUDA_ARCHITECTURES=80  # A100；V100/Volta 用 70
make -j$(nproc)
```

**Volta（sm_70）注意事项**

* `CMAKE_CUDA_ARCHITECTURES` 不给时，CMakeLists 默认展开成 `70;75;80;86;89;90`，
  编译时间是单架构的好几倍。明确传 `=70`。
* **CUDA 13.x 已移除 Volta 的离线编译支持**；锁 12.6（`cuda-nvcc-12-6`
  `cuda-cudart-dev-12-6` `libcublas-dev-12-6`）。
* **避开 12.9.x**：llama.cpp #28416，sm_70 + 12.9 工具链在空载 32G 卡上对权重 buffer
  `cudaMalloc` 会假 OOM（未修复；12.8 正常）。12.6 装不上再退 12.8，不要用 12.9。
* llama.cpp 的 CUDA 后端需要 `nvml.h`，最小集里要额外装 `cuda-nvml-dev-12-6`，
  否则 `ggml-cuda.cu:100: fatal error: nvml.h: No such file or directory`。

## 测试命令

```bash
# 定长基准（--ignore-eos 保证真的生成满 -n 个 token；-t 是温度不是线程数）
./swllm -m model.gguf -p "test prompt" -n 200 --gpu --ignore-eos -t 0 --top-k 1

# CPU 后端：线程数用 --threads，取 cgroup 配额而不是 nproc
cat /sys/fs/cgroup/cpu.max        # 例如 920000 100000 -> 9.2 核 -> --threads 9
./swllm -m model.gguf -p "test prompt" -n 200 --cpu --threads 9 --ignore-eos -t 0 --top-k 1

# 查看 GPU 使用情况
nvidia-smi dmon -s pucvmet

# 内核正确性（改任何量化内核后必跑）
./test_gpu_gemv      # 设备量化 GEMV vs dequantize+double 点积
./test_gpu           # elementwise / matmul / rope
./test_gguf model.gguf
```

> 没有 `-v` 标志。速度统计无条件打到 stderr（`Prefill speed` / `Generation speed`）。

### 关于 profiler

`nsys` / `nvprof` / `ncu` **不在** CUDA 最小集安装里（`cuda-nvcc-12-6`
`cuda-cudart-dev-12-6` `libcublas-dev-12-6` `cuda-nvrtc-dev-12-6` `cuda-nvml-dev-12-6`），
容器里通常也拿不到 `perf_event`。没有 profiler 时，下面两个手段足够定位：

1. **两点拟合**：同一架构跑一大一小两个模型，解 `t = F + size·R` 分离固定开销与
   带宽项。（本轮就是这么估出"3.9 ms/token 固定开销"的 —— 结论后来被 A/B 证伪，
   见下，但方法本身有效，关键是要用 A/B 验证。）
2. **微基准隔离**：`tests/` 里的差分测试可以改造成单内核吞吐探针，把内核效率与
   框架开销分开。本轮用它测得 Q6_K 248320×1024 在 9 线程下达 21.2 G elem/s，
   从而判定 CPU 的瓶颈不在 gemv 内核而在其余部分。
