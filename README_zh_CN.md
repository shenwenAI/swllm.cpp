<!-- Language Selector -->
<div align="center">

[🇺🇸 English](README.md) | [🇨🇳 简体中文](README_zh_CN.md)

</div>

# swllm.cpp

一个用 C++ 编写的高性能轻量级大语言模型（LLM）推理引擎，支持多平台 GPU 加速（CUDA、Vulkan、Intel GPU）和纯 CPU 模式。专为高效的本地 LLM 部署而设计，依赖极少。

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

## 特性

- **纯 C++ 实现** — 推理无需 Python 依赖
- **多平台 GPU 加速** — CUDA (NVIDIA)、**Vulkan**（通吃 AMD / Intel 核显与 Arc / NVIDIA，用 g++ 或 clang 就能编，不需要厂商工具链）、Intel GPU（SYCL/DPC++，Arc 与核显，基于 oneAPI）
- **纯 CPU 模式** — 优化的 AVX2/AVX512 CPU 推理，无需 GPU
- **单头文件设计** — 头文件库，易于集成
- **多种模型格式** — 直接支持 HuggingFace 格式和 GGUF（标准 / K-quant / FP8 类型；IQ 系列未实现）
- **完整 GGUF 量化支持** — F32、F16、FP8、Q2/Q3/Q4/Q5/Q6/Q8 所有变体（K_M/K_S/K_L/IQ_XS/IQ_XM/IQ_XL）
- **OpenAI 兼容 API** — `/v1/chat/completions`、`/v1/completions`、`/v1/models`、`/health`；每连接一线程的并发服务器
- **内置 Web 聊天界面** — 访问 `/` 即用；中英日三语、流式输出、工具确认弹窗、思考过程折叠展示；刷新页面不丢对话与进行中的生成
- **断线续传** — 后台生成任务（`job_id` + `GET /v1/jobs/<id>`）：断网、刷新、超时都不会中断生成，重连即可继续接收
- **聊天模板** — 自动为流行模型应用 ChatML 风格模板
- **交互模式** — 对话式 REPL 测试

## 支持的模型

### 最新模型（2024-2025）

| 模型系列 | 变体 | 架构 | 格式支持 |
|----------|------|------|----------|
| **Qwen3.5** | 已验证 0.8B、9B（按张量形状自适应各规模） | GatedDeltaNet + 门控注意力 | GGUF（BF16 / Q4_K_M）；HF 目录暂未拆分 Q 门控 |
| **Qwen3.5 MoE** | 35B-A3B, 122B-A10B | 混合专家 | HF + GGUF |
| **Qwen3** | 0.6B, 1.7B, 4B, 8B, 14B, 32B | 标准 Transformer | HF + GGUF |
| **MiniMax 2.5** | MiniMax-Text-01 | LLaMA 兼容 | HF + GGUF |
| **Kimi 2.5** | Kimi-k1.5, Kimi-Dev | 长上下文 Transformer | HF + GGUF |
| **DeepSeek V3** | DeepSeek-V3, V3.1 | MoE + 多 token | HF + GGUF |

> **采信任何 `--gpu` 数字之前先读这一段。** 设备驻留 CUDA 管线仍然可能拒绝某个模型，
> 此时 `--gpu` 会把模型加载进来、却**静默地跑 CPU 前向**。启动日志会打印其中之一：
>
>     Device-resident forward: active (238 MB on GPU)              <- 真的在 GPU 上
>     Device-resident forward: unsupported weight type 6 ... falling back
>
> 拒绝的条件是：模型是 MoE、`head_dim <= 0`、或张量使用了**根本无法反量化**的类型。
> 拥有**原生**设备内核的类型是 `F32` `F16` `BF16` `Q8_0` `Q4_K` `Q5_K` `Q6_K`；
> 其余只要 `dequantize()` 认得的类型（`Q4_0`、`Q4_1`、`Q5_0`、`Q5_1`、`Q2_K`、`Q3_K`、
> FP8 系列）都会在加载时一次性展开为 F32，模型因此仍能跑在 GPU 上。代价是完全展开的模型
> 约占文件体积 7 倍的显存；放不下时仍会回退到 CPU。
>
> 两条旧的限制已经消除：过去所有非 Qwen 架构都会被拒（因为 `rope_neox` 同时充当架构白名单，
> Llama/Gemma/Mistral 于是在 `--gpu` 下跑 CPU 前向）；过去任何非原生权重类型也会让整个文件
> 失去 GPU 驻留。

### 主流模型

以下状态在 Tesla V100-SXM2-32GB (sm_70) + Xeon Gold 6133 上用贪婪解码
（`-t 0 --top-k 1`）实测验证，不是从权重名映射推断的：

| 模型系列 | 验证型号 | CPU 输出 | GPU 设备驻留 | 备注 |
|----------|----------|----------|--------------|------|
| **Qwen3.5**（dense） | 0.8B / 9B / 27B `Q4_K_M` | ✅ 连贯 | ✅ 是 | 混合注意力 + GatedDeltaNet |
| **LLaMA 3.2** | 1B, 3B `Q4_K_M` | ✅ 连贯 | ✅ 是 | `arch=llama` |
| **SmolLM2** | 1.7B `Q4_K_M` | ✅ 连贯 | ✅ 是 | `arch=llama` |
| **Mistral / Ministral** | Ministral-3-3B `Q4_K_M` | ✅ 连贯 | ✅ 是 | `arch=mistral3` |
| **Gemma 3** | 1B `Q4_K_M` | ❌ 输出噪声 | ❌ 回退 | 两个独立缺口，见下 |
| **Phi-4** | Phi-4-mini `Q4_K_M` | ❌ 加载失败 | — | `missing weights for layer 0` |
| **Qwen MoE** | Qwen4-35B-A3B | ❌ 加载失败 | ❌ | MoE 与分片 GGUF 均不支持 |

**Gemma 3** 因两个互相独立的原因失败，目前只修好了一个：

1. 它的 RMSNorm 是 `rmsnorm(x) * (1 + w)`。llama.cpp 在加载时加 1.0，所以 GGUF 存的是
   原始权重。swllm 此前只在 HF 路径为 Qwen3.5 做这件事；GGUF 路径现在会对
   `gemma`/`gemma2`/`gemma3`/`gemma3n` 应用同样的补偿。
2. 它仍然需要滑动窗口注意力（gemma3 的 local/global 层交替）以及按层类型不同的
   RoPE theta，两者都未实现。它还会撞上权重类型门禁：
   `unsloth/gemma-3-1b-it-GGUF` 的 `Q4_K_M` 文件里含 `Q5_0`（类型 6）张量，
   因此同样失去 GPU 驻留。

本 README 早先版本中标为"完整支持"的系列 —— Yi 1.5、Baichuan 2、InternLM 2.5、GLM-4、
Command-R+、Falcon H1、StableLM 2、OLMo 2 —— 从未经过端到端验证，应视为**未测试**。
某个架构有权重名映射，与该架构真能跑起来，是两件事。

### 自定义架构支持

本框架支持**自定义模型架构**：

1. **自动检测**：`config.json` 中未知的 `model_type` 会自动回退到通用 Transformer 架构
2. **插件注册**：通过 `register_architecture()` API 注册自定义架构
3. **权重映射**：灵活的张量名称映射，支持自定义权重格式
4. **配置覆盖**：手动覆盖配置参数以支持非标准模型

```cpp
// 示例：注册自定义架构
ModelConfig custom_config;
custom_config.architecture = "my_custom_arch";
custom_config.hidden_size = 4096;
custom_config.num_heads = 32;
// ... 设置其他参数
model.register_custom_config(custom_config);
```

> **注意：** GGUF 格式的任何 LLaMA 架构模型都受支持。HuggingFace 格式模型（`.safetensors` + `tokenizer.json` + `config.json`）无需转换即可直接使用。具有标准 Transformer 结构的自定义模型即使没有显式架构注册也可以加载。

---

## 🚀 快速开始 - 编译教程

### 选择你的操作系统和硬件

<details open>
<summary><strong>🪟 Windows 用户</strong></summary>

#### Windows + NVIDIA GPU (CUDA)

**前置要求：**
- Windows 10/11 (64 位)
- Visual Studio 2019 或更高版本（需安装 C++ 桌面开发组件）
- CUDA Toolkit 11.0+ （从 [NVIDIA 官网](https://developer.nvidia.com/cuda-toolkit) 下载）
- CMake 3.15+ （从 [CMake 官网](https://cmake.org/download/) 下载）

**编译步骤：**

1. **安装 Visual Studio**
   - 下载 [Visual Studio Community](https://visualstudio.microsoft.com/vs/community/)
   - 安装时勾选"使用 C++ 的桌面开发"

2. **安装 CUDA Toolkit**
   - 访问 [CUDA Toolkit Archive](https://developer.nvidia.com/cuda-toolkit-archive)
   - 下载并安装适合你显卡的版本（推荐 CUDA 12.x）
   - 安装完成后重启电脑

3. **验证 CUDA 安装**
   ```cmd
   nvcc --version
   ```

4. **克隆项目**
   ```cmd
   git clone https://github.com/shenwenAI/swllm.cpp.git
   cd swllm.cpp
   ```

5. **创建构建目录并编译**
   ```cmd
   mkdir build
   cd build
   cmake .. -DCMAKE_BUILD_TYPE=Release -DGPU_BACKEND=CUDA -G "Visual Studio 17 2022" -A x64
   cmake --build . --config Release -j 8
   ```

6. **运行测试**
   ```cmd
   Release\swllm.exe -m path\to\model.gguf -p "你好，世界！"
   ```

#### Windows + AMD GPU (ROCm)

> ⚠️ **注意：** ROCm 在 Windows 上的支持有限，建议使用 WSL2 或 Linux 以获得最佳 AMD GPU 支持。

**替代方案：使用 WSL2**

1. 安装 [WSL2](https://learn.microsoft.com/zh-cn/windows/wsl/install)
2. 安装 Ubuntu 22.04 LTS
3. 按照下方 [Linux + AMD GPU](#linux--amd-gpu-rocm) 的说明操作

#### Windows + Intel GPU (Arc/核显)

**前置要求：**
- Windows 10/11
- Visual Studio 2019+
- Intel oneAPI Base Toolkit 2023+

**编译步骤：**

1. **安装 Intel oneAPI**
   - 下载 [Intel oneAPI Base Toolkit](https://www.intel.com/content/www/us/en/developer/tools/oneapi/base-toolkit-download.html)
   - 安装时确保包含 DPC++ 编译器

2. **设置环境变量**
   ```cmd
   call "C:\Program Files (x86)\Intel\oneAPI\setvars.bat"
   ```

3. **克隆并编译**
   ```cmd
   git clone https://github.com/shenwenAI/swllm.cpp.git
   cd swllm.cpp
   mkdir build && cd build
   cmake .. -DCMAKE_BUILD_TYPE=Release -DGPU_BACKEND=SYCL ^
       -DCMAKE_CXX_COMPILER=icx ^
       -DCMAKE_C_COMPILER=icx
   cmake --build . --config Release -j 8
   ```

#### Windows + CPU Only

**最简单的编译方式：**

```cmd
git clone https://github.com/shenwenAI/swllm.cpp.git
cd swllm.cpp
mkdir build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release -DGPU_BACKEND=CPU -G "Visual Studio 17 2022" -A x64
cmake --build . --config Release -j 8
```

</details>

<details>
<summary><strong>🍎 macOS (Apple Silicon / Intel)</strong></summary>

#### macOS + Apple Silicon (M1/M2/M3)

macOS 上使用 Metal GPU 加速或 CPU 加速。

**前置要求：**
- macOS 11.0+ (Big Sur 或更高)
- Xcode Command Line Tools
- CMake 3.15+

**编译步骤：**

1. **安装 Xcode Command Line Tools**
   ```bash
   xcode-select --install
   ```

2. **安装 CMake**
   ```bash
   brew install cmake
   ```

3. **克隆项目**
   ```bash
   git clone https://github.com/shenwenAI/swllm.cpp.git
   cd swllm.cpp
   ```

4. **编译（Metal GPU 加速）**
   ```bash
   mkdir build && cd build
   cmake .. -DCMAKE_BUILD_TYPE=Release -DGPU_BACKEND=METAL
   make -j$(sysctl -n hw.ncpu)
   ```

5. **运行测试**
   ```bash
   ./swllm -m model.gguf -p "你好，世界！"
   ```

#### macOS + Intel CPU

仅 CPU 模式（无 GPU 加速）：

```bash
git clone https://github.com/shenwenAI/swllm.cpp.git
cd swllm.cpp
mkdir build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release -DGPU_BACKEND=CPU
make -j$(sysctl -n hw.ncpu)
```

</details>

<details>
<summary><strong>🐧 Linux 用户</strong></summary>

#### Linux + NVIDIA GPU (CUDA)

**前置要求：**
- Ubuntu 20.04+ / Debian 11+ / CentOS 8+ / Fedora 35+
- GCC 8+ 或 Clang 10+
- CUDA Toolkit 11.0+
- CMake 3.15+

**编译步骤：**

1. **安装 CUDA Toolkit**

   **Ubuntu/Debian:**
   ```bash
   wget https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/x86_64/cuda-keyring_1.1-1_all.deb
   sudo dpkg -i cuda-keyring_1.1-1_all.deb
   sudo apt-get update
   sudo apt-get -y install cuda-toolkit-12-0
   ```

   **CentOS/RHEL:**
   ```bash
   wget https://developer.download.nvidia.com/compute/cuda/repos/rhel8/x86_64/cuda-rhel8.repo
   sudo cp cuda-rhel8.repo /etc/yum.repos.d/
   sudo yum install -y cuda-toolkit-12-0
   ```

2. **验证 CUDA 安装**
   ```bash
   nvcc --version
   nvidia-smi
   ```

3. **安装编译工具**
   ```bash
   sudo apt-get update
   sudo apt-get install -y build-essential cmake git
   ```

4. **克隆并编译**
   ```bash
   git clone https://github.com/shenwenAI/swllm.cpp.git
   cd swllm.cpp
   mkdir build && cd build
   cmake .. -DCMAKE_BUILD_TYPE=Release -DGPU_BACKEND=CUDA
   make -j$(nproc)
   ```

5. **运行测试**
   ```bash
   ./swllm -m model.gguf -p "你好，世界！"
   ```

#### Vulkan（AMD / Intel 核显与 Arc / NVIDIA，一套编译通吃）

与其它 GPU 后端最大的区别：**不需要厂商工具链**。只要系统有 Vulkan 加载器，加上编译期用的
`glslangValidator`（把 GLSL kernel 编成 SPIR-V），用普通的 g++ / clang / MSVC 就能编出来，
运行时走 ANV（Intel）、RADV（AMD）、NVK（NVIDIA）或 lavapipe（纯软件）都行。
**AMD 显卡目前推荐用这条路径**，不必等 ROCm/HIP 后端。

**前置要求：**
- Linux：`libvulkan1` + Vulkan ICD（Debian/Ubuntu `mesa-vulkan-drivers`）、`libvulkan-dev`、`glslang-tools`
- Windows：装 [Vulkan SDK](https://vulkan.lunarg.com/)（自带 `vulkan-1.lib`、`vulkan.h` 与 `glslangValidator.exe`），显卡驱动自带 ICD
- 验证设备可见：`vulkaninfo --summary` 能列出你的 GPU

**编译步骤（Linux）：**
```bash
sudo apt install libvulkan-dev glslang-tools vulkan-tools
git clone https://github.com/shenwenAI/swllm.cpp.git
cd swllm.cpp && mkdir build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release -DGPU_BACKEND=Vulkan
make -j$(nproc)
./swllm -m model.gguf --gpu -p "你好，世界！"
```

**编译步骤（Windows，以 Vulkan SDK + Visual Studio 为例）：**
```powershell
# 先把 SDK 加进 PATH，让 glslangValidator.exe 可被找到
# （装过 Vulkan SDK 后一般会有 $env:VULKAN_SDK；也可用 "x64 Native Tools Command Prompt"）
cmake .. -DGPU_BACKEND=Vulkan
cmake --build . --config Release
```
如果 CMake 没自动找到头文件/库（报错 "needs the Vulkan headers and loader"），显式指定即可：
```powershell
cmake .. -DGPU_BACKEND=Vulkan `
  -DVulkan_INCLUDE_DIR="$env:VULKAN_SDK\Include" `
  -DVulkan_LIBRARY="$env:VULKAN_SDK\Lib\vulkan-1.lib"
```

**实现方式：**和 CUDA 后端一样是「整 token 驻留设备」——权重、激活、KV cache 镜像、
GatedDeltaNet 递归状态全部放在同一块 storage buffer（arena）里，一个 token 录制成一条
command buffer，每 token 只同步一次，而不是每次矩阵乘都回主机。核显上 arena 用的是
host-coherent 内存，CPU 和 GPU 直接共享同一块物理页，连搬运都省了。

设备端支持的权重类型：F32、F16、BF16、Q8_0、Q4_K、Q5_K、Q6_K。

| 环境变量 | 作用 |
|---|---|
| `SWLLM_VK_ARENA_MB` | arena 大小（MB，默认 2048）。Qwen3.5-0.8B 实测 BF16 占约 890 MB、Q4_K_M 占约 600 MB，默认值就够；换更大的模型再调高。空间不够时会明确报错并回退，不会静默出乱码 |
| `SWLLM_VK_DEVICE` | 按设备名子串强制指定 GPU（例如填 `llvmpipe` 可在没有显卡时跑通后端） |
| `SWLLM_VK_NOSUB` | 置 1 强制走 shared-memory 归约路径 |
| `SWLLM_VK_CACHE_DIR` | 持久化 `VkPipelineCache` 的目录 |

> **注意：**
> - 后端启动时会**实测** subgroup 求和是否正确，只有验过才用。Intel Gen8–10（如 UHD 630）驱动上报 32 宽 subgroup，实际 vec4 后端只按 16 车道归约；不做这个检查每个 GEMV 都会静默算错。日志里出现 `reports 32-wide subgroups but fails the reduce check` 说明回退已生效，属正常。
> - `ctest` 会跑 `test_vulkan`，逐个 kernel 与 CPU 参考实现对拍（含四种 K-quant 的块布局）。
> - 性能探针：`./build-vk/bench_gemv [N]` 会同时给出 GB/s 和 **G 元素/秒**。batch=1 解码由**元素吞吐**决定（`decode ≈ 参数量 ÷ 元素速率`），这就是 0.8B 从 BF16 量化到 Q4_K_M（字节少 1.5 倍）却几乎不涨速度的原因。基线数值写在 `tests/bench_gemv.cpp` 顶部注释里，改过任何 kernel 都建议跑一次。它故意不进 ctest —— 计时类断言是最容易变绿的假门禁。
> - 内存：embedding 表（以及 tied 模型的 LM head）保持文件原类型，取嵌入时只反量化当前那**一行**。Qwen3.5-0.8B 峰值 RSS 从约 3.1 GB 降到约 2.2 GB，所有后端都受益。

**实测数据 —— Intel UHD 630（CoffeeLake-S GT2）+ i3-9100T（4 核）+ 7.6 GB 内存，Mesa ANV（Vulkan 1.4.354），Qwen3.5-0.8B，`seed 42`，生成 96 token，2 次取中位：**

四个 column 都用同一份代码重新编译，生成 96 token 的速度（tok/s）：

| 权重 | CPU（g++） | CPU（icpx，不走 GPU） | SYCL（icpx） | **Vulkan（g++）** |
|---|---|---|---|---|
| BF16（1436 MB） | 3.8 | **11.2** | 10.8 | 9.0 |
| Q4_K_M（494 MB） | 3.3 | 6.0 | 5.7 | **9.1** |

这台机器能把两件事看得很清楚：

- **BF16 下「编译器」比「核显」影响更大。** 同样的 CPU 代码用 `icpx` 编比 `g++` 快约 3 倍，
  甚至比两条 GPU 路径都快——因为 batch=1 解码是**内存带宽受限**的，核显又和 i3-9100T 共用同一条
  内存总线。换成有独立显存的卡（Arc、680M 这类 RDNA2）GPU 列的表现会好得多。
- **量化权重上 Vulkan 明显胜出**，因为 Q4_K/Q5_K/Q6_K 的 GEMV 真跑在设备上，而 SYCL 后端没有
  块量化 kernel，这些权重会退回 CPU（5.7 vs 9.1 tok/s）。这正是这个后端存在的意义。

比较时请把编译器固定：`g++` CPU 3.8 → `g++` Vulkan 9.0 是 2.4 倍；SYCL 的 10.8 里有相当一部分
是 `icpx` 的功劳，而不是 kernel 本身。

#### Linux + AMD GPU (ROCm)

**前置要求：**
- Ubuntu 22.04 / RHEL 9 / SLES 15
- AMD GPU (RDNA2/RDNA3 或 CDNA 架构)
- ROCm 5.0+
- CMake 3.15+

**编译步骤：**

1. **安装 ROCm**

   **Ubuntu 22.04:**
   ```bash
   wget https://repo.radeon.com/amdgpu-install/6.0.2/ubuntu/jammy/amdgpu-install_6.0.2.60002-1_all.deb
   sudo apt install ./amdgpu-install_6.0.2.60002-1_all.deb
   sudo amdgpu-install --usecase=hip,rocm
   ```

   **RHEL 9:**
   ```bash
   sudo dnf config-manager --add-repo https://repo.radeon.com/amdgpu/6.0.2/rhel/9.2/main/x86_64/
   sudo dnf install amdgpu-dkms rocm-hip-sdk
   ```

2. **验证 ROCm 安装**
   ```bash
   rocminfo
   hipinfo
   ```

3. **克隆并编译**
   ```bash
   git clone https://github.com/shenwenAI/swllm.cpp.git
   cd swllm.cpp
   mkdir build && cd build
   cmake .. -DCMAKE_BUILD_TYPE=Release -DGPU_BACKEND=ROCm \
       -DCMAKE_CXX_COMPILER=/opt/rocm/llvm/bin/clang++ \
       -DCMAKE_C_COMPILER=/opt/rocm/llvm/bin/clang
   make -j$(nproc)
   ```

   > **状态说明：** ROCm/HIP 后端尚未实现，此配置会静默构建为 CPU 引擎。AMD 显卡请直接用上面的 **Vulkan** 后端（走 RADV，不需要 ROCm），或选择 CUDA / Intel SYCL。

#### Linux + Intel GPU (Arc/核显)

**前置要求：**
- Ubuntu 22.04+ / Fedora 38+
- Intel Arc GPU 或 Iris Xe 核显
- Intel oneAPI 2023+

**编译步骤：**

1. **安装 Intel oneAPI**
   ```bash
   wget https://apt.repos.intel.com/intel-gpg-keys/GPG-PUB-KEY-INTEL-SW-PRODUCTS.PUB
   sudo apt-key add *.PUB
   echo "deb https://apt.repos.intel.com/oneapi all main" | sudo tee /etc/apt/sources.list.d/oneAPI.list
   sudo apt update
   sudo apt install intel-basekit intel-hpckit
   ```

2. **设置环境**
   ```bash
   source /opt/intel/oneapi/setvars.sh
   ```

3. **克隆并编译**
   ```bash
   git clone https://github.com/shenwenAI/swllm.cpp.git
   cd swllm.cpp
   mkdir build && cd build
   cmake .. -DCMAKE_BUILD_TYPE=Release -DGPU_BACKEND=SYCL \
       -DCMAKE_CXX_COMPILER=icpx \
       -DCMAKE_C_COMPILER=icx
   make -j$(nproc)
   ```

4. **用 GPU 运行**
   ```bash
   ./swllm -m model.gguf --gpu -p "你好"
   ```

   > **说明：**
   > - 先用 `sycl-ls` 确认能看到 `[level_zero:gpu]` 设备
   > - 非 root 用户需加入 `render` 组才能访问 `/dev/dri/renderD128`：`usermod -aG render <用户>`（需重新登录）
   > - SYCL 后端将 F32/F16/BF16 投影权重放到 GPU；块量化权重（Q4_K 等）目前走 CPU 融合核
   > - 核显（如 UHD 630）与 CPU 共享内存带宽，batch=1 解码未必快于优质 CPU 构建；收益主要在独显 Arc（自带显存）

#### Linux + CPU Only

**最简单的编译方式：**

```bash
git clone https://github.com/shenwenAI/swllm.cpp.git
cd swllm.cpp
mkdir build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release -DGPU_BACKEND=CPU
make -j$(nproc)
```

</details>

---

## 基本使用

```bash
# 使用 GGUF 模型进行简单推理
./swllm -m model.gguf -p "你好，世界！"

# 直接加载 HuggingFace 格式模型（无需转换）
./swllm -m ./Qwen3-0.6B/ -p "你好，世界！"

# 自定义参数（-n = 最大生成数，--threads = CPU 线程数）
./swllm -m model.gguf -p "解释量子计算：" -n 256 --threads 8

# 交互式聊天模式
./swllm -m model.gguf -i

# CPU 模式（当编译时未启用 GPU 支持）
./swllm -m model.gguf -p "你好！" --threads 16

# 使用任意受支持的 GGUF 量化格式（完整列表见下表）
./swllm -m model-Q4_K_M.gguf -p "测试"
./swllm -m model-Q8_0.gguf -p "测试"

# 定长基准测试：忽略 EOS，保证生成满 -n 个 token
./swllm -m model-Q4_K_M.gguf -p "测试" -n 200 --ignore-eos -t 0 --top-k 1
```

### 启动 HTTP 服务器

```bash
# 启动 OpenAI 兼容 API 服务器（内置 Web 聊天界面）
./swllm -m model.gguf --server --port 8080 --api-key mysecret

# 打开内置 Web 界面
open http://localhost:8080/

# 流式对话
curl -N http://localhost:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer mysecret" \
  -d '{
    "model": "model",
    "messages": [{"role": "user", "content": "你好！"}],
    "stream": true
  }'
```

| 路由 | 方法 | 说明 |
|------|------|------|
| `/`、`/app.html` | GET | 内置 Web 聊天界面（可下载独立 HTML） |
| `/v1/chat/completions` | POST | 对话接口，流式（SSE）+ 非流式，支持工具调用 |
| `/v1/completions` | POST | 传统文本补全接口 |
| `/v1/models` | GET | 模型列表 |
| `/v1/jobs/<id>` | GET | 查询后台生成任务的状态 / 输出 |
| `/v1/upnp` | GET/POST | 路由器端口映射开关 |
| `/health` | GET | 健康检查（无需鉴权） |

**后台生成与断线续传。** 对话请求可携带可选的 `job_id`。生成在独立线程运行并写入任务缓冲区，因此刷新页面、断网或客户端超时都**不会中断生成**；用相同 `job_id` 重连或轮询 `GET /v1/jobs/<id>` 即可取回进行中或已完成的结果。Web 界面已自动使用此机制。

**鉴权与工具安全。** 设置 `--api-key` 后，所有 `/v1/*` 需要 `Authorization: Bearer <key>`（`/` 与 `/health` 保持开放，Web 界面有输入框）。服务端工具（`/v1/tools/execute`：shell / 代码解释器 / 文件编辑 / 网页搜索）在主机上执行，**未设置 `--api-key` 时一律拒绝**——切勿无鉴权暴露。

---

## 基准测试

单节点实测：Tesla V100-SXM2-32GB（sm_70，80 SM，~900 GB/s HBM2）+ Intel Xeon Gold
6133，cgroup 配额 **9.2 核**，CUDA 12.6.85，`-march=native`。对照组是同一轮会话内构建的
llama.cpp master `e68935ee8bf4`（`-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=70
-DGGML_NATIVE=ON`）。两边都用 9 线程（`-t 9` / `--threads 9`）、贪婪解码、
`-n 200` 配 `--ignore-eos`，因此 decode 是在固定 token 数上测的。

**下表每一对都是紧挨着测的。** 这是 80 核共享宿主上的 9.2 核切片，同一格在相隔数小时的
四个时刻分别测得 28.5 / 18.7 / 35.1 / 27.5 tok/s，所以用不同时刻的两次运行去算比值没有
意义。完整方法学说明（包括一次让某个 pass 慢了 1.5-1.9 倍的页缓存效应）见
`BENCHMARK_V100.md`。

### GPU decode（tok/s，越高越好）

| 模型 | llama.cpp | swllm | 达成率 |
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

### CPU decode（tok/s，9 线程）

| 模型 | llama.cpp | swllm | 达成率 |
|---|---:|---:|---:|
| Qwen3.5-0.8B BF16 | 18.4 | 21.4 | **116.2%** |
| Qwen3.5-0.8B Q8_0 | 21.0 | 18.5 | **88.0%** |
| Qwen3.5-0.8B Q4_K_M | 27.5 | 10.5 | 38.1% |
| Qwen3.6-27B Q4_K_M | 1.71 | 0.70 | 40.9% |
| Qwen3.5-9B Q4_K_M | 5.5 | 1.8 | 33.0% |

Q4_K_M 落后的原因很具体：ggml 的 `vec_dot_q4_K` 把 x **量化成 int8** 后走整数
`_mm256_maddubs_epi16`，而本实现是把权重解成 float 再走 FMA。Q8_0 与 BF16 已达/超标，
说明差距在 K-quant 的整数点积路径，不在框架开销。

### prefill 不具竞争力，且原因是结构性的

`Model::forward()` 一次只处理一个 token，prefill 就是对其循环调用；llama.cpp 把整个
prompt 批处理，于是权重只读一次服务 N 个 token，而不是读 N 次。Qwen3.5-0.8B pp512：
llama.cpp 约 11600-15000 tok/s，swllm 约 193。批处理需要 ① 批量量化 GEMM（现在的
`sy_gemv` 是 batch=1）② 带因果掩码的批量 attention。混合架构还有天花板：Qwen3.5 多数层
是 GatedDeltaNet **递归**层，状态逐 token 更新，本质上无法跨 token 批处理，只有
full-attention 层与 FFN（约占一半元素工作量）可批。

### GPU 剩余差距在哪里

不在 kernel launch。整 token 的 CUDA Graph 捕获已实现（`SWLLM_GRAPH=1`），但**实测中性**
—— 0.8B 为 177.4 vs 177.9 tok/s，9B 为 52.4 vs 52.6，均在噪声内。decode 每 token 发出
约 600 个内核、每个只碰 1024 宽的向量，成本在 GPU 侧对大量微小内核的执行与调度，
图消不掉。真正的杠杆是**融合**，见 `OPTIMIZATION_GUIDE.md`。

## 命令行选项

| 选项 | 描述 | 默认值 |
|------|------|--------|
| `-m <path>` | 模型文件路径（GGUF 或 HF 目录） | 必需 |
| `-p <text>` | 生成提示词 | `Hello` |
| `-s <text>` | 系统提示词 | `You are a helpful assistant.` |
| `-n <num>` | 最大生成 token 数 | 256 |
| `-c <num>` | 上下文长度上限 | 模型值，自动截断至 16384 |
| `-t <num>` | 采样**温度** —— 不是线程数，线程数见 `--threads` | 0.8 |
| `--threads <num>` | CPU 后端的 OpenMP 工作线程数 | OpenMP 默认 |
| `--ignore-eos` | 越过 EOS 继续生成，保证产出满 `-n` 个 token。与 `llama-bench` 的口径一致（它从不提前停止）；不加这个开关，decode 基准测到的只是模型自己想输出的长度 | 关闭 |
| `--temperature/--top-k/--top-p/--repeat-penalty/--seed` | 采样控制 | 0.8 / 40 / 0.9 / 1.1 / 随机 |
| `--gpu` / `--cpu` | 选择 GPU（按构建为 CUDA 或 SYCL）或 CPU 后端 | CPU |
| `-i` | 交互式聊天模式 | 禁用 |
| `--server` | 启动 HTTP API 服务器 + Web 界面 | 禁用 |
| `--port <num>` | 服务器端口 | 8080 |
| `--api-key <key>` | `/v1/*` 要求 Bearer 鉴权（`/v1/tools/execute` 必需） | 无 |
| `--model-name <name>` | `/v1/models` 上报的模型名 | `swllm.cpp` |
| `--upnp` | 通过路由器 UPnP 自动映射端口 | 禁用 |
| `--no-chat-template` | 禁用自动 ChatML 模板 | 启用 |
| `--no-thinking` | 隐藏模型的思考块输出 | 显示 |
| `--info` | 仅打印模型信息后退出 | — |

---

## 量化格式

swllm.cpp 支持标准 GGUF 类型、K-quant 家族与 FP8 类型。**IQ 系列未实现** ——
`src/gguf.h` 的类型枚举里没有 `GGML_TYPE_IQ*`，IQ 文件根本无法加载。

已支持：`F32` `F16` `BF16` `F8_E4M3` `F8_E5M2` `Q4_0` `Q4_1` `Q5_0` `Q5_1` `Q8_0`
`Q8_1` `Q2_K` `Q3_K` `Q4_K` `Q5_K` `Q6_K`。

**其中哪些真能跑在 GPU 上，取决于后端。** 设备驻留 CUDA 管线只实现了
`F32` `F16` `BF16` `Q8_0` `Q4_K` `Q5_K` `Q6_K`。其他任何类型 —— `Q2_K`、`Q3_K`、
`Q4_0`、`Q5_0`，以及张量跨多种格式的 `UD-*` 文件 —— 即使加了 `--gpu` 也会加载模型但
执行 **CPU** 前向，并打印 `Device-resident forward: unsupported weight type ...
falling back`。**文件里只要有一个这样的张量，整个模型就失去 GPU 驻留。**
采信任何 `--gpu` 数字前，先确认启动日志里是 `Device-resident forward: active`。

### 硬件兼容性指南

| 目标硬件 | 推荐格式 | 质量等级 |
|----------|----------|----------|
| **高端 GPU** (RTX 4090, RX 7900 XTX, Arc A770) | Q8_0 / BF16 | 最高 |
| **中端 GPU** (RTX 4070, RX 7800 XT, Arc A750) | Q6_K / Q5_K_M | 优秀 |
| **入门 GPU** (RTX 3060 12GB, RX 7600, Arc A580) | Q4_K_M | 良好（推荐）⭐ |
| **低显存 GPU** (8GB 或更少) | Q3_K_M / Q3_K_S | 一般 |
| **超低显存** (4-6GB) | Q2_K | 最低可用 |
| **纯 CPU** (系统内存) | 任意格式 | 取决于格式 |

> **注意：** 内存使用量因模型大小而异。实际内存使用量可能有约 10-15% 的偏差。

### 快速选择指南

```
🎯 大多数用户：Q4_K_M（质量/速度/内存的最佳平衡）
🏆 质量优先：Q5_K_M 或 Q6_K（优秀质量，合理大小）
💾 内存受限：Q3_K_M（最小空间内的良好质量）
🔬 最高质量：Q8_0 或 BF16（近乎无损，需要高显存）
⚡ 超低内存：Q2_K（最低可用质量）
⚠️  IQ2_*/IQ3_*/IQ4_* 系列未实现 —— 不要选
```

> **提示：** 对于大多数用例，**Q4_K_M** 提供了质量、速度和内存使用的最佳平衡。对于追求最大质量且减小体积的用户，使用 **Q5_K_M** 或 **Q6_K**。测试多种格式以找到最适合你特定硬件和用例的选择。

---

## 获取模型

### GGUF 模型

从以下来源下载 GGUF 模型：

- [TheBloke 的 GGUF 合集](https://huggingface.co/models?search=gguf)
- [LM Studio](https://lmstudio.ai/models)
- [Ollama](https://ollama.ai/library)
- [HuggingFace GGUF 搜索](https://huggingface.co/models?search=gguf)

Qwen3 示例：

```bash
# 下载量化模型
# 访问：https://huggingface.co/models?search=gguf+qwen3

# 或使用 HuggingFace hub
huggingface-cli download Qwen/Qwen3-0.6B-GGUF Qwen3-0.6B-Q4_K_M.gguf
```

### HuggingFace 格式模型（直接支持）

直接使用 HuggingFace 模型，无需转换：

```bash
# 下载 HuggingFace 模型
huggingface-cli download Qwen/Qwen3-0.6B --local-dir ./Qwen3-0.6B

# 直接运行（需要 model.safetensors、tokenizer.json、config.json）
./swllm -m ./Qwen3-0.6B/ -p "你好！"
```

支持的 HuggingFace 格式：
- `.safetensors` 权重文件
- `tokenizer.json` 用于分词
- `config.json` 用于模型配置
- `generation_config.json`（可选）

---

## 项目结构

```
swllm.cpp/
├── src/
│   ├── main.cpp           # CLI 入口点
│   ├── gguf.h             # GGUF 文件格式解析器
│   ├── safetensors.h      # SafeTensors 解析器
│   ├── hf_loader.h        # HuggingFace 目录加载器
│   ├── tensor.h           # 张量操作（CPU/GPU）
│   ├── model.h            # LLaMA Transformer 模型
│   ├── tokenizer.h        # BPE 分词器
│   ├── sampler.h          # Token 采样策略
│   ├── server.h           # HTTP API 服务器
│   └── cuda_kernels.cu    # CUDA GPU 内核
├── tests/
│   └── test_gguf.cpp      # 单元测试
├── CMakeLists.txt         # 构建配置
└── README.md              # 本文件
```

---

## 要求

### 核心要求

- **C++ 编译器** 支持 C++17（GCC 8+、Clang 7+、MSVC 2019+）
- **CMake** 3.15+

### GPU 后端选项（选择一个）

#### NVIDIA CUDA
- **CUDA Toolkit** 11.0+
- **cuBLAS**（可选，用于优化的矩阵运算）
- 计算能力 6.0+ 的 NVIDIA GPU

#### AMD ROCm
- **ROCm** 5.0+
- **HIP SDK**
- AMD GPU（推荐 RDNA2/RDNA3 或 CDNA 架构）
- 需要 Linux 操作系统

#### Intel GPU (SYCL/DPC++)
- **Intel oneAPI Base Toolkit** 2023+
- **Intel oneAPI DPC++ 编译器**
- Intel Arc GPU 或 Intel 集成显卡（Iris Xe、UHD）
- 支持 Windows/Linux

### 纯 CPU 模式

无特殊要求 - 适用于任何支持 AVX2 的 x86_64 CPU。如果可用，将自动检测并启用 AVX512。

---

## 许可证

本项目自 v2026-12 起采用 **[Apache License 2.0](LICENSE)**（原为 GPL-3.0，已重新授权）。

- ✅ 允许商用、修改、分发、私有使用、专利授权
- ⚠️ 条件：保留版权声明与许可证副本、标注修改
- 📄 全文见 [LICENSE](LICENSE)；许可证徽章自动同步

> 变更说明：本次 GPL-3.0 → Apache-2.0 重授权由项目版权方完成，合并历史中原 GPL 条款不再适用。

---

## 贡献

欢迎贡献代码、报告问题或提出建议！请查看我们的 [贡献指南](CONTRIBUTING.md)。

---

## 关注我们

获取最新开发动态、模型发布和社区讨论：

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

---

## 致谢

感谢以下开源项目：

- [llama.cpp](https://github.com/ggerganov/llama.cpp) - GGUF 格式和量化灵感
- [transformers](https://github.com/huggingface/transformers) - 模型架构参考
- [ggml](https://github.com/ggerganov/ggml) - 张量运算库

---

<div align="center">

**Made with ❤️ by the swllm.cpp team**

[返回顶部](#swllmcpp)

</div>
