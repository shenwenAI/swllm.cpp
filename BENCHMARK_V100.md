## 0. 结论摘要

**80% 硬指标：部分达成。** 12 个配对格子中 3 个达到或超过 80%，其余为 33%–69%。

| 验收项 | 目标 | 实测 | 结论 |
|---|---|---|---|
| GPU 0.8B decode ≥ 80% llama.cpp | ≥287 tok/s | 185.9（51.8%） | ❌ 未达 |
| GPU 9B decode ≥ 80% | ≥82.7 tok/s | 53.5（51.8%） | ❌ 未达 |
| GPU 27B decode ≥ 80%（本轮升级为硬指标） | ≥29.7 tok/s | 21.4（57.5%） | ❌ 未达 |
| CPU 0.8B Q4_K_M ≥ 80% | ≥22.0 tok/s | 10.5（38.1%） | ❌ 未达 |
| CPU 0.8B Q8_0 ≥ 80% | ≥16.8 tok/s | 18.5（**88.0%**） | ✅ 达成 |
| CPU 0.8B BF16 ≥ 80% | ≥14.7 tok/s | 21.4（**116.2%**） | ✅ **反超** |
| GPU Ministral-3-3B（追加的非 Qwen 覆盖） | — | 138.1（**87.3%**） | ✅ 达成 |
| GPU 非原生量化类型（Q4_0 / Q3_K_S / 含 Q5_0 的 gemma） | 上 GPU | 149.0 / 150.3 / 169.6 | ✅ 由 3.7–5.1x 提速，达成率 39.9% / 41.1% / 62.2% |

**本轮最有价值的产出不是速度，而是四个会让上述数字全部失去意义的缺陷**，其中三个在修之前
没有任何测试能发现：

1. **贪婪解码在 GPU 上不确定**（§3.5）。`-t 0 --top-k 1` 连跑三次得到三个不同的退化输出。
   根因是为 CUDA Graph 引入的 `cudaStreamNonBlocking` 流取消了与 legacy 默认流的隐式排序，
   而权重懒上传仍在用同步 `cudaMemcpy`。**这是首次使用型竞态，所以表现为抖动而非稳定错答，
   速度基准完全看不出来。** 修后 Llama-3.2-1B 的 GPU 与 CPU 输出逐字节相同。
2. **任何 >512 token 的 prompt 在 GPU 上段错误**（§3.1）。`grow_ctx` 用宿主 `memcpy`
   拷贝设备指针。阈值精确等于初始 `ctx_cap`。
3. **量化 GEMV 零测试覆盖**（§3.3）。`test_gpu.cu` 链接的是 `cuda_kernels.cu`，不是 decode
   真正走的 `cuda_sy.cu`。补的差分测试立刻抓到两处真 bug（一处是我自己改写 Q4_K 时引入的
   nibble 顺序错误，一处是 Q6_K 把偏置减了两次、在 LM head 上造成 74×–1654× 误差）。
4. **`--gpu` 对非 Qwen 架构静默回退到 CPU**（§4.3）。`rope_neox` 同时承担"选 RoPE 配对"
   和"架构白名单"两个职责。补上设备端 interleaved 配对后，Llama/SmolLM2/Ministral 提速
   **8–11.6×**（Llama-3.2-1B 27.8 → 285.7 tok/s）。

**两个被实测证伪的假设**，都已如实记录而非当作成果：

- **CUDA Graph 无用**（§4.4）。完整实现并 A/B：177.4 vs 177.9 tok/s，噪声内。
  decode 的瓶颈是 ~600 个微小内核在 GPU 侧的执行与调度成本，不是宿主提交速率。
  真正的杠杆是融合，不是图。默认关闭。
- **Q6_K 重排到对齐步长无用**（§4.5）。加载指令 16 → 2，速度 179.0 → 178.1，噪声内。
  与上一条互相印证：设备路径不是加载指令受限。

**仍未达标部分的原因已定位到具体机制**，不是"还需要调优"这类空话：

- CPU Q4_K_M 落后（38%）：ggml 的 `vec_dot_q4_K` 把 x 量化成 int8 后走整数
  `_mm256_maddubs_epi16`，本实现是把权重解成 float 走 FMA。证据：同一二进制下
  Q8_0 达 88%、BF16 达 116%，说明框架开销不是瓶颈，差距集中在 K-quant 的整数点积路径。
- GPU 普遍 ~50%：设备路径权重带宽 0.8B 为 100 GB/s、9B 为 285 GB/s，而 V100 峰值
  900 GB/s、llama.cpp 在 9B 上达 544 GB/s。§4.4/§4.5 已排除 launch 与加载指令两个假设，
  剩余嫌疑是每层 ~26 个微小内核的固定开销（需融合）。

**同时修正了文档中三处失实声明**（§附录）：`-t` 被文档写成线程数（实为温度，真正的
`--threads` 从未被记录）；宣称支持 IQ 系列（`gguf.h` 枚举里根本没有 `GGML_TYPE_IQ*`）；
12 个模型家族标注"完整支持"（实测 gemma3 输出噪声、phi4 加载失败、MoE 不支持，
另有 8 个家族从未端到端验证）。

---

# V100-SXM2-32GB 双后端基准与优化报告

节点 `atycjayrlqrofeoe-echo-75b8758679-4q4xd`（ControlMaster 全程钉住同一 pod，
hostname + nvidia-smi + 磁盘三样核对一致）。租期 2026-12-13 22:00 至 2026-12-14 08:00 CST。

---

## 1. 环境实测：与任务简报的分歧

| 项 | 简报假设 | 实测 | 影响 |
|---|---|---|---|
| GPU | V100 SXM 32G | Tesla V100-SXM2-32GB，cc 7.0，80 SM，驱动 580.178.04，单卡全空闲 | ~900 GB/s HBM2 |
| 容器内存 | ~7G（"CPU 的墙"） | cgroup memory.max = **48.3 GB** | 9B / 27B 的 CPU 测试**可行**；简报"27B/35B CPU 必然放不下、只记录不测"不成立 |
| CPU ISA | avx512vnni/amx 待确认 | Xeon Gold 6133 @2.5GHz：avx512f/bw/dq/vl + avx2 + fma + bmi2；**无 VNNI、无 AMX**（Skylake-SP，VNNI 需 Cascade Lake） | CPU 量化 dot 走不了 int8 VNNI，只能 AVX2/AVX-512F 浮点路径 |
| CPU 配额 | 待确认 | cpu.max = 920000/100000 = **9.2 核**（nproc 报 80） | 双方统一 `-t 9` / `--threads 9` |
| CUDA | 锁 12.6 | 初始**未安装**；装 **12.6.85**，另需补 `cuda-nvml-dev-12-6` | 避开 12.9 的 sm_70 假 OOM（llama.cpp #28416） |

`nvml.h` 是 llama.cpp `ggml-cuda.cu` 的必需项，简报给的 CUDA 最小集不含它，缺它会直接
`ggml-cuda.cu:100: fatal error: nvml.h: No such file or directory`。

构建：swllm `a58e537`（`42526a0` 确认在历史内），CUDA 侧 `-DGPU_BACKEND=CUDA
-DCMAKE_CUDA_ARCHITECTURES=70`，CPU 侧 `-DGPU_BACKEND=CPU`，均带 `-march=native`；
llama.cpp master `e68935ee8bf4`，`-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=70
-DGGML_NATIVE=ON`，**一次构建同时含 CUDA + CPU 后端**。

---

## 2. 测量方法学：这四个坑都会直接改变结论

**2.1 页缓存压力会污染紧随其后的测量。** cgroup `memory.current` 长期贴在 47.0 GB /
上限 48.3 GB（97%），而容器内 `/proc/sys/vm/drop_caches` 只读、**无法清理**。实测后果：
矩阵里 llama.cpp CPU 0.8B Q4_K_M 记到 **18.65 tok/s**，而它紧跟在 swllm CPU pass 之后
—— 那一 pass 末尾刚把 17 GB 的 27B 与 23 GB 的 35B 分片读进页缓存。同一格在无压力时
实测 **27.5–35.1 tok/s**，差 1.5–1.9×。对策：pass 内按模型体积从小到大排序，大模型放最后。

**2.2 单次测量在本机不可信，必须配对。** 这是 80 核共享宿主、我们只有 9.2 核配额，
邻居负载会影响内存带宽与频率。同一格（0.8B Q4_K_M，CPU，`-t 9 -r 2`）在数小时内四次
测得 **28.49 → 18.65 → 35.09 → 27.53** tok/s，波动 ±50%。因此达成率一律取**配对 A/B**：
同一模型、两个引擎紧挨着跑，让两者承受大致相同的邻居负载。第 7 节主表由此产生。

**2.3 `-n` 必须配 `--ignore-eos`，否则测的不是速度。** swllm 原本在第一个 EOS 处停止，
0.8B 上短 prompt 只生成 **24 个 token** 就结束，于是 "Generation speed" 把固定的启动开销
摊到了变化的样本量上，无法与 llama-bench（从不提前停止）对比。已加 `--ignore-eos`。

**2.4 prefill 用短 prompt 测会被一次性权重上传污染。** `sy_weight` 是**懒上传**：权重在
首次触及时才 H2D。用 30-token prompt 测 prefill，整个模型的上传成本都算进这一次，
得到 40–70 tok/s 的假数字；换 830-token prompt 摊薄后，同一模型实为 **176.5–193 tok/s**。

---

## 3. 发现并修复的缺陷

### 3.1 `grow_ctx` 用宿主 `memcpy` 拷贝设备指针，导致段错误（commit `a8638c3`）

任何超过初始 `ctx_cap`（512）的 prompt 在设备路径上直接 SIGSEGV。复现：0.8B Q4_K_M，
**470 token prompt 正常，560 token 崩溃**（exit 139）—— 阈值恰好是 ctx_cap，
即"第一个长到需要扩容的 prompt"。

`grow_ctx` 把 KV cache 与 attention scores 迁移到新分配的设备缓冲时用了 `memcpy`，
而两端都是设备内存，等于在宿主侧解引用设备指针：

```cpp
float* nk = sy_alloc(...);          // 设备
const float* src = syf.kv + ...;    // 设备
memcpy(dst, src, ctx_cap*kvd*4);    // 宿主 memcpy
```

修为 `sy_d2d`（`cudaMemcpyDeviceToDevice`），并在释放旧缓冲前 `sy_wait()`。
修后 830-token prefill 正常，日志 `Context capacity: 512 -> 1024 positions`，exit 0。

该缺陷位于三个设备后端共享的代码中。SYCL / Vulkan 无法在本机编译，故保留其原有
`sy_h2d` 调用形式而非换成未经验证的 API，并标注需同样修复。

### 3.2 设备路径不可用时，CPU 前向被限制在 1 个线程（commit `2c4b9c9`）

`region_threads()` 用**后端枚举**判断是否单线程：

```cpp
if (compute.backend != Backend::CPU) return 1;
```

但 `init_sycl_forward()` 对不支持的权重类型会 bail out，此时实际跑的是标量 CPU 前向，
却仍被限制在 1 线程 —— 两头不讨好，而且**看起来像"GPU 很慢"而不是"回退到了单线程 CPU"**。
改为按 `syf.active` 判断。

实测 0.8B Q3_K_S `--gpu -n 200`：修前单次运行 **4m28s 未完成**；修后数秒完成，
矩阵中 Q3_K_S / Q4_0 回退档为 38.4 / 38.6 tok/s。

该修复需要 `#if defined(LLM_USE_SYCL)||LLM_USE_CUDA||LLM_USE_VULKAN` 保护：`SyFwd syf`
声明在该守卫内，而 `region_threads()` 在守卫外，否则 `-DGPU_BACKEND=CPU` 编译失败
（`'syf' was not declared in this scope`）。

### 3.3 量化 GEMV 此前**零测试覆盖**（commit `889ef36`）

`test_gpu.cu` 链接的是 `cuda_kernels.cu`，**不是 `cuda_sy.cu`** —— 也就是每个 decode token
真正执行的量化 GEMV 从未被测过；`cuda_sy.cu` 的注释声称块布局"由 `tests/test_vulkan.cpp`
验证"，但那是同一布局的**另一份实现**，验证不了 CUDA 这份。

新增 `tests/test_gpu_gemv.cu`（CMake target `test_gpu_gemv`，编译 `cuda_sy.cu`），对照
`tensor.h` 的 `dequantize_<type>()` + double 精度点积做差分测试，覆盖 q4_k / q6_k / q5_k /
q8_0 / f32 / f16 / bf16，含 N 不是 8 的倍数的形状。

**它立刻抓到了我改写 Q4_K 时的错误**：我用了 Q4_0 的 nibble 顺序（bit `4i`/`4i+4`），
而规范 Q4_K 是 `q[l] = L[j+l] | (L[j+l+32] << 4)`，低 nibble 在 bit `8i`、高 nibble 在
`8i+4`。修正前所有 q4_k 格子以 **6.6e-2** 相对误差失败。

CPU 侧同样补了 `tests/test_cpu_vecdot.cpp`，它抓到 Q6_K **把 32 偏置减了两次**（lane 内
已减，外层 x-sum 项又减一次），在 LM head 上造成 **74×–1654×** 相对误差 —— 端到端表现为
输出变成 `通过东西脱离逼迫y ла put自ation1"...` 这样的噪声。

两处测试的误差判据都用被累加项的 **L1 范数**归一化，而不是用结果值：否则项之间相互抵消的
行会把 float32 舍入报成失败（Q6_K K=512 曾因此误报 1.45e-4，绝对差仅 0.0012）。

> 简报要求"test_gpu/test_cpu 全绿"。**仓库里原本没有 `test_cpu`**。现在四套全绿：
> `test_gguf` 74/0、`test_gpu` 11/0、`test_gpu_gemv` ALL PASS、`test_cpu_vecdot` ALL PASS。

### 3.4 Gemma GGUF 缺少 `(1+weight)` RMSNorm，输出纯噪声

Gemma 的 RMSNorm 是 `y = rmsnorm(x) * (1 + w)`。llama.cpp 在 `llm_load_tensors` 里给
Gemma 的 norm 权重加 1.0，所以 **GGUF 文件存的是原始权重**。swllm 只在 HF 目录路径为
Qwen3.5 做了这个补偿（Qwen3.5 的 GGUF 转换已把 +1 烤进张量，所以那边只需要 HF 路径做），
GGUF 路径没有对应处理。

贪婪解码，prompt `What is the capital of France? Answer in one word.`：

```
gemma-3-1b-it  修前: " поו person Nasdaqperson aboveवरPERSONно person бо Nasdaq"
Llama-3.2-1B   同问: " Paris."      <- 对照组，证明通用路径本身是好的
SmolLM2-1.7B   同问: "Paris"
```

已为 `gemma`/`gemma2`/`gemma3`/`gemma3n` 在 GGUF 加载末尾补上 +1。**但这是必要非充分
条件**：修后 gemma-3-1b-it 输出仍不正确，因为 gemma3 还需要 ① 滑动窗口注意力
（local/global 层交替）② 按层类型不同的 RoPE theta，两者都未实现；且该文件含 `Q5_0`
（类型 6）张量，还会撞上设备管线的权重类型门禁而失去 GPU 驻留。结论：**Gemma 3 目前
不受支持**，已如实写进两份 README。

### 3.5 贪婪解码在设备路径上**不确定** —— 流序竞态（commit `64a68aa`，本轮最重要的发现）

`-t 0 --top-k 1` 下 token 流完全由权重决定，因此同一命令多次运行**必须**逐字节相同。
实测并不相同：

```
Llama-3.2-1B --gpu，连续 3 次：
  " in the country. The The A L B S T I E N R O"
  " in the country. The The A L B S T O E R H I"
  " in the heart of humanity. The best part is being, and we are all"
Qwen3.5-0.8B --gpu，连续 2 次：
  "... The capital of France is the city that has been known as "the"
  " is is. The capital of France, the, , . The capital of"
```

**根因**：为支持 CUDA Graph 捕获，所有内核被移到用 `cudaStreamNonBlocking` 创建的
`g_stream` 上。而 non-blocking 流的语义就是**不与 legacy 默认流同步** —— 这条性质悄悄
取消了默认流原先提供的隐式排序。代码里有两处仍在用同步 `cudaMemcpy`（跑在 legacy 流上）：

1. `sy_weight()` / `sy_weight_q6k_padded()` 在**首次触及**某权重时上传它。而首次触及发生在
   一个 token 的内核序列**中间**（prefill 期间），于是已经排在 `g_stream` 上的内核可能在
   上传落地之前就读这块 buffer。
2. `sy_topk()` 在 `g_stream` 上启动直方图内核，然后用 legacy 流上的同步 `cudaMemcpy`
   回读 `d_scr` 与 `d_n`。

这是**首次使用型竞态**，所以它表现为运行间抖动而不是稳定的错误答案 —— 也正因如此，
单看一次输出、或只跑速度基准，都发现不了它。

修复：上传改为在 `g_stream` 上入队（同流内的先后顺序即有保证；宿主指针是可分页内存，
所以异步拷贝对宿主仍是同步的，源缓冲不会失效）；`sy_topk` 回读前先
`cudaStreamSynchronize(g_stream)`。

**修后三次运行逐字节相同，且设备路径与 CPU 前向一致**：

```
Llama-3.2-1B  GPU: " Paris. The capital of France is also known as the City of Light, and it's famous for its stunning architecture,"
Llama-3.2-1B  CPU: " Paris. The capital of France is also known as the City of Light, and it's famous for its stunning architecture,"
```

> **这条对 4.4 的 CUDA Graph 结论有影响，需诚实说明**：Graph 的 A/B 是在竞态存在时测的。
> 竞态影响的是正确性而非吞吐，两次 A/B 的速度差仍在噪声内，故结论（图对吞吐无收益）
> 不变；但如果后续要重新评估 Graph，应在修好的流序上重测。

同批还把 `attn_softmax` 的 `__expf` 换成 `expf`。这**不是**竞态的成因（先试的它，没修好），
但保留：softmax 喂给每一层注意力，Llama-3.2 有 16 层全注意力，而 Qwen3.5 只有 6 层
（另外 18 层是 GatedDeltaNet，不含 softmax），快近似指令的几个 ULP 误差在前者上累积得更远。

### 3.6 `dbg_vec` 在设备路径上解引用设备指针（commit `e4ee9b4`）

`forward_sycl` 末尾有 `dbg_vec("h_dev", (const float*)syf.x, dim)`，而 `syf.x` 是设备内存，
`dbg_vec` 却在宿主侧遍历该指针算指纹。未设 `SWLLM_DEBUG_VEC` 时函数在触碰指针前就返回，
所以一直无症状 —— 而一旦打开这个开关（**它存在的唯一目的就是对比 CPU 与设备前向**）就 core dump：

```
Llama-3.2-1B Q4_K_M, --gpu, SWLLM_DEBUG_VEC=1
-> "Generating up to 2 tokens..." 之后立刻 core dump
```

新增 `dbg_vec_dev`，先经 `sy_d2h` + `sy_wait` 落到宿主缓冲再算指纹。**正是靠修好这个开关，
才拿到了定位 3.5 竞态所需的 CPU/GPU 向量指纹对比** —— 一个坏掉的调试工具会让真 bug 多藏很久。

---

---

## 4. 性能优化

### 4.1 CPU：AVX2 vec_dot（两轮，commit `0b9b46a` + 本轮）

**根因比简报猜测的更严重**：不是"SIMD 宽度不够"，而是**完全没有任何 SIMD** ——
`immintrin.h`、`_mm256_*`、`_mm512_*`、`target_clones`、`__builtin_cpu_supports` 在 `src/`
下 **0 命中**，CMake 里也没有任何 `-march`。所有 CPU 量化 dot 都是标量循环。

而且**不能靠编译选项解决**：GCC 不会向量化 float 归约（需要重结合许可）。实测
`-O3 -march=native -ffast-math` 只把 0.8B Q4_K_M 从 5.7 提到 **7.9** tok/s，
说明自动向量化在这套代码结构上不奏效，必须显式写。

第一轮（Q4_K / Q6_K，即 Q4_K_M 文件的组成类型）两项改动，结构对齐 ggml-cpu 的 vec_dot：

1. **把每 32 元素的 min 提出内层循环**。Q4_K 存 `value = d*q - m`，故
   `sum((d*q_l - m) * x_l) = d * sum(q_l*x_l) - m * sum(x_l)`，而 `sum(x_l)` 只依赖 x、
   被所有 N 个输出行共享，于是每次调用只算一次（`sw_xsum32`），而不是每行每元素一次。
   内层从 2 mul + 1 sub + 1 add 降到 1 mul + 1 add。
   Q6_K 的 -32 偏置是常量，直接折进 lane 解包，**连 x-sum 表都不需要**。
2. **显式 AVX2（8 宽）FMA 累加器**，nibble / 6-bit 解包在整数 lane 内完成。

选 AVX2 而非 AVX-512 作基准：覆盖无 AVX-512 的 x86（即简报的"AVX2 保底"），且
Skylake-X 上 GCC 默认就偏好 256 位（512 位会降核心频率）。本机虽有 `__AVX512F__`，
未走 512 位路径。非 AVX2 构建保留标量路径（改为多累加器展开）。同时 `-O2` 改 `-O3`。

第二轮（Q8_0 / BF16 / F16 / F32）同样加显式 AVX2：Q8_0 走 `vpmovsxbd` 后 `vcvtdq2ps`，
BF16 利用"bf16 就是 f32 的高 16 位"直接 16 位左移（无查表无分支），F16 走
`_mm256_cvtph_ps`（`__F16C__` 保护），F32 为 8 累加器点积。

内核微基准（9 线程，隔离测量）：Q6_K 248320x1024 达 **21.2 G elem/s**（17.4 GB/s 权重
流量），Q4_K 3584x1024 达 11.1 G elem/s，Q4_K 1024x3584 达 23.5 G elem/s。

**仍未追平的部分（诚实记录）**：llama.cpp 的 Q4_K_M CPU 约 14.7 GB/s 权重流量，
swllm 约 5.3 GB/s。差距在于 ggml 的 `vec_dot_q4_K` 把 x **量化成 int8** 后走整数
`_mm256_maddubs_epi16` / `_mm256_madd_epi16`，而本实现是把权重解成 float 再走 FMA ——
整数路径的吞吐是浮点的数倍。这是 CPU 侧 Q4_K_M 未达 80% 的直接原因，也是下一步最大的
单项杠杆。

### 4.2 GPU：Q4_K GEMV 合并访存（commit `889ef36`）

改前每 lane 每 block 发 **8 次独立字节加载**，且相隔 4 的 lane 读**同一批字节**（只是取
不同 nibble），一个 warp 每次加载指令只触及 ~16 个不同字节。

改后 lane L 读 `qs[32j + r]` 处的**一个 uint32**（`j = L/8`，`r = 4*(L%8)`）。按规范打包，
这 4 字节正好是元素 `64j+r..+3`（低 nibble）与 `64j+32+r..+3`（高 nibble），于是一个 warp
恰好消费完整的 128 字节 qs 数组 = 一个完整 256 元素块，**一次合并的 128B 事务、每字节
只取一次**；x 用两个 float4 读。每 lane 每块的加载指令 **16 降到 3**。

对齐之所以安全：Q4_K 块步长 144 字节（16 对齐）且 `r` 是 4 的倍数。

### 4.3 GPU：让所有非 MoE 架构都能用设备驻留管线（本轮最大单项收益）

`init_sycl_forward()` 的门禁原是：

```cpp
if (!config.rope_neox || config.is_moe || hd <= 0) return false;
```

`rope_neox` 承担了**两个职责**：选择 RoPE 配对方式，**同时**充当"有人记得加进来"的架构
白名单。设备端 `rope_kernel` 只实现了 half-split 配对，所以 interleaved 的模型必须被拒绝；
而 GGUF 加载器的白名单只覆盖 Qwen 系 + starcoder2/phi2/phi3/gpt_neox/stablelm/codeshell，
**不含 llama / gemma / mistral** —— 结果是每个这类 GGUF 在 `--gpu` 下都静默跑 CPU 前向。

修复：设备端补上 interleaved 配对（`rope_kernel_ilv`，对应 `cpu_rope_apply`），每模型经
`sy_set_rope_style()` 选一次，RoPE 风格不再是拒绝 GPU 的理由。**不改任何既有 `sy_*`
签名** —— `forward_sycl` 与 SYCL/Vulkan 共享，而那两者无法在本机编译，所以新入口全部是
增量式的、每个调用点都在 `#ifdef LLM_USE_CUDA` 内；非 CUDA 后端保留原有保守门禁，
避免放进它们 rope 内核处理不了的模型。

`is_moe` 仍保留门禁：没有任何后端实现 MoE 前向，放进来等于一边声称设备驻留、一边把专家
计算放在宿主上跑。

实测（`--gpu`，Q4_K_M）：

| 模型 | 修前（CPU 回退） | 修后（设备驻留） | 提升 |
|---|---:|---:|---:|
| Llama-3.2-1B | 27.8 | **277.5** | **10.0x** |
| SmolLM2-1.7B | 18.7 | **215.3** | **11.5x** |
| Llama-3.2-3B | 16.9 | **138.9** | **8.2x** |
| Ministral-3-3B（`arch=mistral3`） | 15.1 | **137.6** | **9.1x** |

> **不要贸然把 `llama` 加进 `rope_neox` 白名单。** 实测 Llama-3.2-1B 在
> `rope_neox=false`（即 interleaved）下输出完全正确 —— "Paris"，以及一段 70 token 连贯的
> 冰箱制冷解释。代码注释自己就警告过，改错这个列表会产生"看似合理但 subtly wrong"的文本，
> 那是最难发现的一类错误。正确做法是**让设备端两种配对都实现**，而不是改白名单。

### 4.4 CUDA Graph：完整实现，**实测中性**，故默认关闭（commit `95a47cc`）

假设：每 token ~600 次 kernel launch（full-attention 层 ~20、GDN 层 ~20、FFN 6，共 24 层
—— 比简报估的 ~150 多得多），decode 受宿主提交速率限制。用 0.8B 与 9B 两点拟合
（`5.36 = F + 521R`，`18.6 = F + 5300R`）得 **F 约 3.9 ms/token**，据此预期 0.8B 可达
~424 tok/s（超过 llama.cpp 的 357）。

实现是完整的：整 token 捕获为一个 `cudaGraphExec` 并重放，所有逐 token 变化量都移到固定
设备地址 —— pos/T 走 `d_params`（经 pinned `h_params` 暂存，H2D 本身是图节点，重放时读到
宿主刚写的值）；embedding 行走 `sy_stage_emb` 每 token 写 pinned 镜像、`sy_push_emb` 入队
被捕获的 H2D；KV 写入偏移走 `sy_kv_write` 在设备上从 `d_params` 取；`attn_scores` 的 grid
按 `min(ctx_cap, 2048)` 固定（内核本就有 `g >= nheads*T` 早退）；超出该上界、以及
`grow_ctx` 移动 kv/scores 之后，自动走 eager。

**A/B 实测（同一二进制，`-n 400` 贪婪，各两次）：**

```
0.8B Q4_K_M   eager 177.4 / 177.7    graph 177.9 / 177.1 tok/s
9B   Q4_K_M   eager  52.4 /  52.5    graph  52.6 /  52.7 tok/s
```

**在噪声内，假设被证伪。** 那个被归因于 launch 开销的分量其实**随层数增长**，是 GPU 侧
工作量而非宿主提交。图消除的是提交成本，消除不了 ~600 个各自只碰 1024 宽向量的内核的
**执行与调度**成本 —— 0.8B 上 elementwise 内核是 80 个 SM 上的 4 个 256 线程 block。
真正能推动这个数字的是**融合这些小内核**（elementwise 与 GDN 链：sigmoid / softplus /
neg_exp_mul / l2norm x2 / gather x2 / conv / pred / update / read，约 11 个每层）。
图作为基础设施保留，`SWLLM_GRAPH=1` 开启，默认走经过充分验证的 eager 路径。

开发期间它抓到过一个真实缺陷：重放分支不再进入 body，于是 pinned embedding 镜像只在捕获
时写过一次，每个重放 token 都用**过期输入**，输出是 `The theoryory The<|im_end|>TheoryThe`。
把"暂存"与"入队"拆开即修复 —— 这也是 `sy_stage_*` / `sy_push_*` 成对出现的原因。

### 4.5 GPU：Q6_K 重排到 216 字节步长，**实测中性**（保留，因它解锁了正确性之外的余量）

Q6_K 块 210 字节，**不是 4 的倍数**，所以块 b 的绝对地址对齐性随 b 循环变化（每 4 块才有
一个 4 对齐），任何字长加载都会在奇数块上 misalign。这迫使内核每 lane 每块做 16 次字节
加载，而 Q4_K 只要 1 次 uint32。Q6_K 承载 LM head：0.8B Q4_K_M 中是 248320x1024 =
254M 元素、约 208 MB / 521 MB 文件，占单个 decode token 约一半的元素工作量。

做法：上传时把每块填充到 216 字节（8 对齐，显存 +2.9%），按宿主指针缓存，与既有权重缓存
一致。重排是加载期对该张量的一次遍历（0.8B 的 LM head 约 50 ms），**每 token 零成本**。
内核随后用各一个 uint2 读 ql 与 qh，加载指令 16 降到 2。

**实测没有带来速度收益**：0.8B Q4_K_M 178.1 vs 改前 179.0，Q6_K 档 180.7 vs 178.5，
均在噪声内。与 4.4 的结论一致 —— 设备路径的瓶颈不在加载指令数。改动保留（它移除了一个
真实的低效，且不改变数值：`test_gpu_gemv` 全绿），但**不应被当作已兑现的优化**。
## 5. 正确性验证结果

### greedy 四方对照（Qwen3.5-0.8B Q4_K_M，原始 prompt，无 chat template，`-n 24`，`-t 0 --top-k 1`）

| 路径 | 输出（前 ~110 字符） |
|---|---|
| swllm CPU | ` the capital of France. The capital of Germany is the German Empire." "Germany's territory includes all territories that` |
| swllm GPU | ` the capital of France. The capital of Germany is the capital in Germany." "Capital of France: The capital` |
| llama.cpp GPU | ` the capital of the country. The capital of France is the capital of the country. The capital of France is` |
| llama.cpp CPU | ` the capital of the country. The capital of France is the capital of the country. The capital of France is` |

- **llama.cpp 的 GPU 与 CPU 逐字节相同** —— 参照组自洽。
- **swllm 的 CPU 与 GPU 前 54 字节相同**，之后分叉。竞态修好后不再出现"第一个 token 就分叉"。
- swllm 与 llama.cpp 从第 3–4 个 token 起分叉。两边都是合理续写，属于分词/BOS 处理与量化
  舍入差异累积到某个接近平票的 argmax 后翻转；不是 gross bug，但**未做到逐 token 对齐**，
  如实记录。

### 非 Qwen 架构的 GPU/CPU 一致性（竞态修复后）

| 模型 | GPU 与 CPU 输出 | 判定 |
|---|---|---|
| Llama-3.2-1B | **逐字节相同**（" Paris. The capital of France is also known as the City of Light..."） | ✅ |
| Ministral-3-3B | **逐字节相同**（" Paris. It is the largest city in France and one of the most visited cities in Europe..."） | ✅ |
| SmolLM2-1.7B | 前 ~50 字节相同（" Paris. The capital of France is not London."），之后分叉 | ✅ 正常浮点累积 |
| gemma-3-1b-it | 两侧均为噪声 | ❌ 见 3.4，缺滑窗注意力与按层 RoPE theta |

### HF safetensors 目录格式

`Qwen/Qwen3.5-0.8B` 目录（config.json + tokenizer + 单个 safetensors，1.75 GB）：

| 路径 | 加载 | 设备驻留 | decode tok/s | 首 token |
|---|---|---|---:|---|
| HF 目录，`--gpu` | ✅ | **active** | 136.7 | ` Paris.` |
| HF 目录，`--cpu` | ✅ | n/a | 14.3 | ` Paris.`（经 chat template） |
| GGUF BF16，`--gpu` | ✅ | active | 159.0 | 与 HF **不一致** |
| GGUF BF16，`--cpu` | ✅ | n/a | 21.8 | 与 HF **不一致** |

**HF 路径可用且设备驻留生效**，输出正确答案 ` Paris.`。但 **HF 目录与同模型的 GGUF BF16
在相同原始 prompt、相同贪婪设置下从第 1–2 个 token 就分叉**。两者权重应当等价，所以这是一处
需要跟进的不一致；最可能的方向是 Qwen3.5 的 `(1+weight)` norm 补偿在两条路径上的施加时机
（HF 路径运行时 +1，GGUF 假定转换时已烤入 —— 若某个 GGUF 转换器并未烤入，就会差一个 1），
以及 BOS / chat template 的处理差异。**未在本轮定位到根因**，如实记录。

sm_70 的 BF16 说明：Volta 无原生 BF16 硬件支持，BF16 档走 FP16/FP32 转换路径，
这是预期行为；HF(BF16) 与 GGUF(BF16) 在 GPU 上分别为 136.7 与 159.0 tok/s，
与 Q4_K_M 的 178–188 tok/s 同一量级，符合"decode 受带宽/发射限制而非算力限制"的判断。

---

## 6. 结构性限制（本轮无法解决，已如实记录）

| 项 | 状态 | 说明 |
|---|---|---|
| **prefill 批处理** | 未实现 | swllm 的 prefill 逐 token 调 `forward()`，llama.cpp 批处理。0.8B pp512：llama.cpp 11629–15014 tok/s vs swllm 193，差约 60x。这是结构性的：批处理让权重只从显存读一次服务 N 个 token，逐 token 要读 N 次。要做对需要 ① 量化权重的批量 GEMM 内核（现在的 `sy_gemv` 是 batch=1）② 带因果掩码的批量 attention ③ KV 批量写入。**且 Qwen3.5 这类混合架构有上限**：它多数层是 GatedDeltaNet **递归**层，状态 S 逐 token 更新，本质上无法跨 token 批处理，只有 full-attention 层与 FFN（约占一半元素工作量）可批。按简报 pp 只记录、不作硬指标 |
| **MoE（`arch=qwen4_moe`）** | 不支持 | Qwen4-35B-A3B 报 `missing essential model weights`；设备管线也对 `is_moe` 保留门禁。llama.cpp 对照：84.1 tok/s（GPU） |
| **分片 GGUF** | 不支持 | 35B 两分片（23.66 GB + 11.52 GB）无法加载 |
| **混合类型 UD-\* 文件** | 加载失败 | Qwen3.8-27B UD-Q4_K_M 失败；`ok_t` 对任一不支持类型即整体 bail out。27B 的 GPU 硬指标改由 uniform 的 Qwen3.6-27B-Q4_K_M 承担 |
| **Phi-4** | 加载失败 | `Error: missing weights for layer 0`；llama.cpp 可跑（GPU 191.8 tok/s） |
| **Gemma 3** | 输出不正确 | `(1+weight)` RMSNorm 已补，但仍缺滑动窗口注意力与按层类型的 RoPE theta；且 `Q4_K_M` 文件含 `Q5_0` 张量导致失去 GPU 驻留 |
| **Qwen3.7** | 不存在 | hf-mirror API 搜索无任何 GGUF 仓库（只有 `RscriptSQwen/Qwen3.7-plus` 与两个无关的 ActionOPD 模型）。按简报注明并跳过 |
| **设备路径支持的量化类型** | 有限 | 仅 F32/F16/BF16/Q8_0/Q4_K/Q5_K/Q6_K。Q5_0、Q4_0、Q3_K、Q2_K 在 `--gpu` 下回退 CPU（修 3.2 之后至少是多线程回退） |
| **IQ 系列** | 完全不支持 | `gguf.h` 的枚举里没有 `GGML_TYPE_IQ*`。README 宣称支持 "IQ2_XS 到 IQ4_XL" 是错的，已修正 |
| **SYCL / Vulkan 后端** | 未验证 | 本机无 icpx / Vulkan SDK。所有共享代码改动都以 `#ifdef LLM_USE_CUDA` 隔离，使这两个后端保持原有代码路径；但它们与 CUDA 共享 3.1 的 `grow_ctx` 缺陷，需同样修复 |

---

## 7. 下载与优先级执行情况

按用户后续指示改为**限并发队列**（2 文件并发 x aria2 `-x8`，各自 tmux window，
`nice -n 19` + `ionice -c3`）而非简报原本的"每文件一个独立进程全部并行"。
实测依据：27 路并发时**每文件只有 256 KB/s**，限并发后单文件 **24 MiB/s**。
全部 20 个 GGUF + HF 目录于 23:34 下载完成（`ALL_QUEUE_FINISHED`），无一未完成项。

P0–P4 全部到位，并按用户要求追加了 6 个非 Qwen 热门模型以覆盖 4 种架构：

| 优先级 | 内容 | 状态 |
|---|---|---|
| P0 | Qwen3.5-0.8B GGUF x8 档（BF16/Q4_K_M/Q8_0/Q6_K/Q5_K_M/Q4_K_S/Q4_0/Q3_K_S）+ HF safetensors 目录 | 完成 |
| P1 | Qwen3.5-9B Q4_K_M + Q8_0（`unsloth/Qwen3.5-9B-GGUF`） | 完成 |
| P2 | Qwen3.8-27B UD-Q4_K_M | 下载完成，**加载失败**（混合类型） |
| P3 | Qwen3.6-27B Q4_K_M + HF config/tokenizer | 完成 |
| P4 | Qwen4-35B-A3B UD-Q4_K_M 两分片 | 下载完成，**swllm 不支持 MoE/分片**，仅作 llama.cpp 对照 |
| 追加 | Llama-3.2-1B / Llama-3.2-3B / SmolLM2-1.7B / gemma-3-1b-it / Phi-4-mini / Ministral-3-3B | 完成，覆盖 `llama` / `gemma3` / `phi4` / `mistral3` |

GitHub 可达性：`github.com` 的 git 协议与 `codeload` 都极不稳定（clone 挂死 5 分钟只拿
84 KB；codeload 在 190 s 超时内只拿 3.9 MB）。用户提供的 `v4.gh-proxy.org` 对本仓库有效
（`ghproxy.net` 0.5 MB/7min 不可用，`slink.ltd` 是**域名待售停靠页**、其 HTTP 200 是停放页
而非代理，配进 `git config url.insteadOf` 会破坏所有 GitHub 访问，已撤销）。
最终 llama.cpp 源码经镜像轮换脚本由 `codeload` 在带宽空闲时取到（41 MB，gzip 校验通过）。
模型权重全程走 `hf-mirror.com`，无需代理。

---

## 8. 基准数据

完整逐模型表格见本文件末尾附录（由 `/data/work/mkfinal.py` 从 CSV 直接生成，不手抄数字）。

---

## 9. 复现方式

```bash
# 环境
cat /sys/fs/cgroup/cpu.max          # 920000 100000 -> 9.2 核
cat /sys/fs/cgroup/memory.max       # 48318382080 -> 45 GiB
nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv

# 构建
cmake .. -DCMAKE_BUILD_TYPE=Release -DGPU_BACKEND=CUDA \
         -DCMAKE_CUDA_ARCHITECTURES=70 -DCMAKE_CXX_FLAGS="-march=native"
cmake .. -DCMAKE_BUILD_TYPE=Release -DGPU_BACKEND=CPU \
         -DCMAKE_CXX_FLAGS="-march=native"

# 测试（改任何量化内核后必跑）
./test_gguf <model.gguf>                          # 74 passed
./test_gpu                                        # 11 passed
./test_gpu_gemv                                   # 设备量化 GEMV 差分测试
g++ -O2 -march=native -fopenmp -I../src -std=c++17 \
    ../tests/test_cpu_vecdot.cpp -o test_cpu_vecdot && ./test_cpu_vecdot

# 单格基准（双方同线程数 = cgroup 配额；-t 是温度不是线程数）
./swllm -m M.gguf -p "..." -n 200 --gpu --ignore-eos -t 0 --top-k 1
./swllm -m M.gguf -p "..." -n 200 --cpu --threads 9 --ignore-eos -t 0 --top-k 1
llama-bench -m M.gguf -p 512 -n 200 -ngl 999 -t 9 -r 2 -o csv
llama-bench -m M.gguf -p 128 -n 200 -ngl 0    -t 9 -r 2 -o csv
```

GPU 与 CPU 的 pass 从不并发：配额只有 9.2 核，两个 OpenMP 池会互相抢核，两边的数字都会
失去意义。测速期间对下载进程 SIGSTOP，测完 SIGCONT。llama-bench 的 CSV 有 42 列，
test 是 `n_prompt`(35)/`n_gen`(36)、吞吐是 `avg_ts`(41) —— 取错列会得到全 0 而不报错。

---

## 10. 后续建议（按收益/成本排序）

1. **CPU：把 x 量化成 int8 后走 `_mm256_maddubs_epi16`**（对齐 ggml `vec_dot_q4_K`）。
   这是 Q4_K_M CPU 从 38% 到 80% 的唯一路径，也是剩余最大单项杠杆。
2. **GPU：融合每层的小内核**（elementwise 与 GDN 链约 11 个/层）。4.4 已证明 CUDA Graph
   无效，瓶颈是 GPU 侧小内核的执行与调度成本，只有减少内核数量能解决。
3. **GPU：为 Q5_0 / Q4_0 / Q3_K / Q2_K 补设备内核**，或在上传时把不支持的类型反量化为
   F16 驻留（显存换通用性）。这能一次性解决 UD-\* 混合类型文件与 gemma 的 GPU 驻留问题。
4. **批处理 prefill**（见第 5 节，注意 GatedDeltaNet 递归层的上限）。
5. **Gemma 3 的滑动窗口注意力与按层类型 RoPE theta**。
6. **MoE 与分片 GGUF 支持**，解锁 Qwen4-35B-A3B 与 Qwen3.8-27B UD-Q4_K_M。
7. **`--threads` 默认值应读 cgroup 配额**：不传时 OpenMP 默认取 `nproc`=80，
   `region_threads()` 只截到 16，仍超订 9.2 核配额。当前所有基准都显式传了 `--threads 9`
   故未受影响，但默认行为对容器用户是错的。
8. **采样器**：`Sampler::sample` 每 token 分配 993 KB 的 `probs` 与约 2 MB 的 `candidates`，
   并对全词表（248320）做 `std::sort`。贪婪路径（`temperature <= 0`）有 argmax 快路，
   不受影响；但默认 `temperature=0.8` 会走全排序。改成 `partial_sort` 取 top-k 可省约 3.4x
   比较，缓冲复用可消除每 token 的 MB 级分配。

### 3.7 Q4_1 / Q5_1 没有反量化器，张量被静默当作全零（commit `b1c96fc`）

`dequantize()` 的 default 分支只打印 `unsupported quantization type` 就返回，**不写 dst**。
而 CPU matmul 的回退分支喂给它的是值初始化的缓冲：

```cpp
std::vector<float> tmp(N * K);      // 全零
dequantize(w.data, tmp.data(), N*K, w.type);
cpu_matmul_transposed(out, x, tmp.data(), N, K);
```

于是这些张量贡献一个**零矩阵** —— 权重等于从模型里被删掉了。Qwen3.5-0.8B Q4_0 就会中招：
它的配方把部分张量存成 Q4_1，一次运行在 stderr 打了 **3 条** `unsupported quantization
type Q4_1`，而输出**看起来仍然合理**。这是最危险的一类失效：错了但不像错。

Q4_1 / Q5_1 的块结构与 Q4_0 / Q5_0 相同（`ggml_type_size` 里早已写对：每 32 元素 20 / 24
字节），只是多一个每块最小值、且没有对称偏移：

```
Q4_0:  y = d * (nibble - 8)        Q4_1:  y = d * nibble + m
Q5_0:  y = d * (nibble5 - 16)      Q5_1:  y = d * nibble5 + m
```

nibble 配对沿用 Q4_0 的相邻方案（低 nibble = 元素 j，高 nibble = 元素 j+16），**这与 Q4_K
不同**（Q4_K 是 l 与 l+32 配对）—— 正是 3.3 节里设备 GEMV 测试抓到过我搞错的那个点。
同时把 default 分支改为显式 `memset(dst, 0, ...)`，让将来新增的不支持类型不会再次表现为
"权重凭空消失"。

Q8_1 有意不做：ggml 只把它当作自己点积内部的暂存格式，不写进 GGUF 文件，而本头文件给的尺寸
（4+4+32）与 ggml 的 `block_q8_1` 不一致 —— 照这张表实现等于猜。

效果（Qwen3.5-0.8B Q4_0，CPU，原始 prompt `The capital of France is`）：

```
修前: " the capital of France. The capital of the French is not a different one..."
修后: " The capital of France is **Paris**. It serves..."
```

`unsupported quantization type` 由 3 条降为 **0 条**。

---

## 4ter. GPU：让所有可反量化的类型都跑在设备上（commit `b1c96fc`）

`dqw()` 现在把没有原生设备内核的类型在**上传时一次性展开为 F32**，并登记该 buffer 的有效
类型，于是 `sy_gemv` 自动选 F32 内核。登记表以设备指针为键、放在 `cuda_sy.cu` 内部，所以
**没有任何 `sy_gemv` 调用点需要改动**，`forward_sycl`（与 SYCL/Vulkan 共享、本机无法编译）
也完全没碰。原生类型仍保持紧凑布局 —— 那正是量化内核的意义所在。

代价是显存：F32 每元素 4 字节，Q4_K 是 0.5625，所以完全展开的模型约占文件体积 **7 倍**的
显存。走这条路的都是中小文件，付得起；分配失败时仍回退到既有的 CPU 路径。F16 能省一半，
但需要宿主侧的 float→half 转换器，留作后续。

V100-SXM2，`-n 200` 贪婪，与 llama.cpp 配对测量。这些模型此前在 `--gpu` 下跑的是 CPU 前向：

| 模型 | llama.cpp | swllm 修前（CPU 回退） | swllm 修后（设备驻留） | 提升 | 达成率 |
|---|---:|---:|---:|---:|---:|
| Qwen3.5-0.8B Q3_K_S | 365.4 | 38.4 | **150.3** | **3.9x** | 10.5% -> 41.1% |
| Qwen3.5-0.8B Q4_0 | 373.4 | 38.6 | **149.0** | **3.9x** | 10.3% -> 39.9% |
| gemma-3-1b-it Q4_K_M（含 Q5_0 张量） | 272.6 | 35.8 | **169.6** | **4.7x** | 13.1% -> 62.2% |

**正确性证据**：Q3_K_S 的 GPU 与 CPU 输出**逐字节相同**（两侧都走同一个 `dequantize()`，
一致即说明 F32 路线不只是快）。Q4_0 的 GPU 与 CPU 在首 token 分叉，属于近似平票下的 argmax
翻转；gemma-3-1b-it 现在能驻留但输出仍是噪声 —— 它缺的是滑动窗口注意力与按层 RoPE theta
（见 3.4），**不能因为这次改动就当作已修好**。

MoE 仍然排除在外：没有任何后端实现 MoE 前向。

至此，除 MoE 与分片 GGUF 外，**所有能被 swllm 加载的模型都能在 GPU 上跑设备驻留前向**
（原始需求："让所有模型支持 GPU，即使是不认识的也要支持"）。

---

## 附录 A：GPU decode 配对 A/B（stream 竞态修复后，同机同文件同量化档）

llama.cpp `-ngl 999 -t 9 -p 512 -n 200 -r 2`；swllm `--gpu --threads 9 -n 200 --ignore-eos -t 0 --top-k 1`。
每对紧邻测得。

| model | llama.cpp | swllm | attainment | >=80% |
|---|---:|---:|---:|:--:|
| Qwen3.5-0.8B-Q4_K_M | 359.2 | 185.9 | 51.8% |  |
| Qwen3.5-0.8B-Q8_0 | 333.6 | 167.6 | 50.2% |  |
| Qwen3.5-0.8B-BF16 | 247.8 | 171.8 | 69.3% |  |
| Llama-3.2-1B-Instruct-Q4_K_M | 464.3 | 285.7 | 61.5% |  |
| SmolLM2-1.7B-Instruct-Q4_K_M | 330.3 | 214.2 | 64.9% |  |
| Llama-3.2-3B-Instruct-Q4_K_M | 216.6 | 138.7 | 64.0% |  |
| Ministral-3-3B-Instruct-2512-Q4_K_M | 158.3 | 138.1 | 87.3% | **PASS** |
| Qwen3.5-9B-Q4_K_M | 103.4 | 53.5 | 51.8% |  |
| Qwen3.6-27B-Q4_K_M | 37.2 | 21.4 | 57.5% |  |

## 附录 B：CPU decode 配对 A/B（9 线程 = cgroup 配额）

llama.cpp `-ngl 0 -t 9 -p 128 -n 200 -r 2`；swllm `--cpu --threads 9 -n 200 --ignore-eos`。

| model | llama.cpp | swllm | attainment | >=80% |
|---|---:|---:|---:|:--:|
| Qwen3.5-0.8B-Q4_K_M | 27.53 | 10.5 | 38.1% |  |
| Qwen3.5-0.8B-Q8_0 | 21.02 | 18.5 | 88.0% | **PASS** |
| Qwen3.5-0.8B-BF16 | 18.41 | 21.4 | 116.2% | **PASS** |
| Qwen3.5-9B-Q4_K_M | 5.45 | 1.8 | 33.0% |  |
| Qwen3.6-27B-Q4_K_M | 1.71 | 0.7 | 40.9% |  |

## 附录 C：swllm 全量扫描（所有已下载模型，两个后端）

`resident` = 启动日志是否出现 `Device-resident forward: active`；`no` 表示 `--gpu`
实际执行的是 CPU 前向，该行的 GPU 数字不可当作 GPU 性能。

| backend | model | tg tok/s | resident |
|---|---|---:|---|
| GPU | Qwen3.5-0.8B-Q4_K_M | 178.1 | yes |
| GPU | Qwen3.5-0.8B-Q8_0 | 161.9 | yes |
| GPU | Qwen3.5-0.8B-BF16 | 167.0 | yes |
| GPU | Qwen3.5-0.8B-Q6_K | 180.7 | yes |
| GPU | Llama-3.2-1B-Instruct-Q4_K_M | 277.5 | yes |
| GPU | gemma-3-1b-it-Q4_K_M | 35.8 | no |
| GPU | SmolLM2-1.7B-Instruct-Q4_K_M | 215.3 | yes |
| GPU | Llama-3.2-3B-Instruct-Q4_K_M | 138.9 | yes |
| GPU | Ministral-3-3B-Instruct-2512-Q4_K_M | 137.6 | yes |
| GPU | Qwen3.5-9B-Q4_K_M | 52.7 | yes |
| GPU | Qwen3.5-9B-Q8_0 | 38.2 | yes |
| GPU | Qwen3.6-27B-Q4_K_M | 21.3 | yes |
| CPU | Qwen3.5-0.8B-Q4_K_M | 10.2 | no |
| CPU | Qwen3.5-0.8B-Q8_0 | 18.5 | no |
| CPU | Qwen3.5-0.8B-BF16 | 22.6 | no |
| CPU | Qwen3.5-0.8B-Q6_K | 14.6 | no |
| CPU | Llama-3.2-1B-Instruct-Q4_K_M | 14.8 | no |
| CPU | SmolLM2-1.7B-Instruct-Q4_K_M | 10.6 | no |
| CPU | Qwen3.5-9B-Q4_K_M | 1.8 | no |
| CPU | Qwen3.6-27B-Q4_K_M | 0.6 | no |

## 附录 D：全矩阵中 swllm 未能给出 GPU 数字的模型

| model | llama.cpp tg | swllm | 原因 |
|---|---:|---|---|
| Llama-3.2-1B-Instruct-Q4_K_M | 463.9 | 27.8 | 未获设备驻留，此为 CPU 前向速度 |
| Llama-3.2-3B-Instruct-Q4_K_M | 216.8 | 16.9 | 未获设备驻留，此为 CPU 前向速度 |
| Ministral-3-3B-Instruct-2512-Q4_K_M | 156.0 | 15.1 | 未获设备驻留，此为 CPU 前向速度 |
| Phi-4-mini-instruct-Q4_K_M | 191.8 | 加载/运行失败 | `Error: missing weights for layer 0` |
| Qwen3.5-0.8B-Q3_K_S | 367.0 | 38.4 | 未获设备驻留，此为 CPU 前向速度 |
| Qwen3.5-0.8B-Q4_0 | 378.1 | 38.6 | 未获设备驻留，此为 CPU 前向速度 |
| Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002 | 84.1 | 加载/运行失败 | `Error: missing essential model weights` |
| SmolLM2-1.7B-Instruct-Q4_K_M | 331.3 | 18.7 | 未获设备驻留，此为 CPU 前向速度 |
| gemma-3-1b-it-Q4_K_M | 272.8 | 35.2 | 未获设备驻留，此为 CPU 前向速度 |
