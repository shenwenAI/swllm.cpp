---
name: swllm-maintenance
description: 维护 swllm.cpp 推理引擎:构建、测试、跑 GGUF 模型、诊断加载/输出/崩溃问题。适用于新增模型支持、修复推理错误、验证模型能否正确运行。
---

# swllm.cpp 维护指南

单头文件式 C++17 LLM 推理引擎。全部逻辑在 `src/` 头文件中,唯一编译单元是 `src/main.cpp`。

## 基本命令

```bash
cmake --build build -j4                      # 增量构建(CPU)
cd build && ctest --output-on-failure        # 跑测试(test_gguf)
./build/swllm -m <model.gguf> --info         # 只验证能否加载
./build/swllm -m <model.gguf> -p "..." -n 40 --seed 42   # 最小生成验证
./build/swllm -m <model.gguf> -i             # 交互;--server 为 API 服务
cp build/swllm swllm                         # 仓库跟踪根目录二进制,更新源码后要同步

# GPU 后端(三选一;Vulkan 不需要厂商工具链)
cmake -B build-vk -DGPU_BACKEND=Vulkan && cmake --build build-vk -j4   # 需 libvulkan-dev + glslang-tools
cmake -B build-cuda -DGPU_BACKEND=CUDA && cmake --build build-cuda -j4
cmake -B build-sycl -DGPU_BACKEND=SYCL -DCMAKE_CXX_COMPILER=icpx       # 需 oneAPI
./build-vk/bench_gemv                        # GEMV 吞吐回归(不是 ctest,基线在文件头注释)
```

模型文件:`/home/Admin/swllm.cpp/Qwen3.5-0.8B-BF16.gguf`(unsloth BF16 量化)。`*.gguf` 已在 .gitignore,禁止提交。

## 代码地图

- `src/model.h` — Model 类:`parse_metadata`(GGUF 元数据→config)、`load_weights`(GGUF 路径)/`load_weights_hf`+`load_from_hf`(HF 目录路径)、`forward()`(逐 token,含全注意力 + GatedDeltaNet 混合分支)、`alloc_buffers()`(scratch 缓冲 + linear_states 初始化,两条加载路径共用)
- `src/tensor.h` — compute 核:`matmul_transposed_q`(权重按 `[输出行, 输入列]` 行主序;支持 F32/F16/BF16/Q4_0/Q8_0 原生类型)、`cpu_rope_apply`/`cpu_rope_neox_apply`(带 `rotary_dim` 参数支持 partial rotary)、`dequantize`、`QuantWeight{ptr,type}`
- `src/gguf.h` — GGUF 解析;`GGML_TYPE_BF16=30`(本仓库自定义枚举值);`dims[0]` 是最快维(列),`dims[1]` 是行数
- `src/gguf.h::ggml_type_size`、`safetensors.h`、`tokenizer.h`、`sampler.h`、`server.h`

GPU 后端是一条"共享 API + 三份实现"的结构:

- `src/sycl_kernels.hpp` — **唯一的跨边界接口**:`sycl_*`(ping-pong 路径)和 `sy_*`(整 token 驻留路径)。刻意不含任何 GPU 类型,好让 `main.cpp`/`tensor.h` 不带 GPU 宏也能编译。名字带 sycl 只是历史原因,CUDA 和 Vulkan 实现的是同一组符号
- `src/cuda_sy.cu` / `src/vulkan_sy.cpp` / `src/sycl_kernels.cpp` — 同一 API 的三份实现;改语义要三处对齐
- `src/vulkan/*.comp` — 16 个 GLSL kernel。`common.glsl` 是共享头(arena 的两个视图、统一 push-constant 结构 `pc`、`seg_id()/seg_lane()`、`seg32_*/wg_*` 归约、`ld8/ld16/ldw` 字节读)。**所有 kernel 共用同一份 push-constant 布局**,新 kernel 别再自造
- `cmake/VulkanShaders.cmake` + `cmake/vk_gen_header.cmake` — `.comp → .spv → build-*/vk_shaders.h`(内嵌为 uint 数组,无运行时找文件)
- `tests/test_vulkan.cpp` — 进 ctest;含一轮读**真实 GGUF** 与 `tensor.h` fused kernel 对拍,可传模型路径作 argv[1]
- `tests/bench_gemv.cpp` — `bench_gemv`,手工性能回归

## 参考实现(本机,勿重新下载)

- **HuggingFace transformers 源码**(最权威):`/vol1/docker/overlay2/c7234e5d0cb17012b336187a2b7b2b56c23635561d01917bffcaecb7807417a9/diff/usr/local/lib/python3.12/site-packages/transformers/models/`,有 `qwen3_5/`、`qwen3_next/`、`qwen3/` 等。改 forward 语义前先读对应 `modeling_*.py`
- **llama.cpp 完整源码**:`/home/Admin/llama.cpp/llama.cpp/`(`gguf-py/examples/models/` 或 `convert_hf_to_gguf.py` 可查 GGUF 张量命名/布局约定,`tests/snapshots/*.schema` 可查标准张量名)

## 已知坑(2026-12-12 修复 Qwen3.5 时踩过)

1. **unsloth GGUF 缺元数据键**:没有 `qwen35.attention.layer_types` 和 `linear_*` 键,只有 `full_attention_interval` 和 `ssm.*`。加载时要用 `(l+1) % interval == 0` 推导混合层类型,从 `ssm.group_count/state_size/inner_size` + `attn_qkv` 行数推导 GDN 维度
2. **GGUF dims 顺序**:`dims=[in_cols, out_rows]`,第一维是快维。判断"行数/输出数"看 `dims[1]`
3. **Qwen3.5 全注意力的 `attn_q` 融合 query+gate**,行数 = 2×num_heads×head_dim,**按 head 交错**(head h 的前 head_dim 行是 q,后 head_dim 行是 gate)。必须拆分,然后 `attn_out *= sigmoid(gate)` 再 o_proj
4. **Qwen3.5 ≠ Qwen3-Next**:GDN 投影是分开的 `in_proj_qkv/z/b/a`(连续 [q][k][v] 布局),不是 Next 的组交错 qkvz;conv1d 覆盖**全部 6144 通道**且后接 SiLU;q/k 要做 L2-norm(eps=1e-6);decay `g = -exp(A_log)*softplus(a + dt_bias)`(dt_bias 是 `ssm_dt.bias` 张量);递归顺序是**先衰减再预测**;输出归一化是 gated RMSNorm:`w*(y*rsqrt(mean(y²)+eps))*silu(z)`,norm 权重按 head 共享 `[v_hd]`
5. **partial rotary**:`rope.dimension_count < head_dim` 时只旋转前 rope_dim 维,neox 配对是 `(i, i+rope_dim/2)`;`rope_freqs` 表只有 `rope_dim/2` 项,循环到 head_dim 会越界
6. **scratch 缓冲尺寸**:`xb2` 兼做注意力输出累加器,需要 `num_heads*head_dim`(可大于 hidden_size);曾因按 hidden_size 分配导致堆越界 + 退出时 double free
7. HF 目录加载路径(`load_from_hf`)**尚未**支持 Qwen3.5 的 Q+gate 拆分;CUDA 路径的 `cuda_rope` 不支持 partial rotary
8. **SIGPIPE 杀手**:`--server` 对端断开后 send() 会触发 SIGPIPE,默认直接杀死整个进程——日志里没有任何崩溃痕迹,表现就是"服务器无响应地消失"。已修(MSG_NOSIGNAL + signal(SIGPIPE,SIG_IGN));新增任何 send 路径时保持这个约定
9. **pkill -f 反噬自己**:`pkill -f "port 18083"` 会匹配到执行该命令的 shell 自身命令行并把它杀掉(exit 143/144),后续命令全部没跑——看起来像"服务器又崩了"。杀测试服务器一律用启动时保存的 PID
10. 生成任务与连接解耦:`POST /v1/chat/completions` 支持自定义 `job_id`,生成在独立线程写入 job buffer(断连不终止生成),`GET /v1/jobs/<id>` 取回;WebUI 用 localStorage 保存 history+pending job 实现刷新续连。**块量化权重的 GPU 支持按后端不同**:SYCL 只有 F32/F16/BF16,Q4_K/Q5_K/Q6_K 会整条退回 CPU(9B Q4_K 即如此);CUDA 与 Vulkan 有量化 GEMV。所以"GPU 没生效"要先看是哪个后端

## GPU 后端坑(2026-12-13 加 Vulkan 时逐个踩实,UHD 630 + Mesa ANV)

1. **Intel Gen8-10 的 subgroup 是骗人的**:设备上报 `subgroupSize=32`、basic/ballot/shuffle/arith 全支持,`gl_SubgroupSize` 在 shader 里也读 32,但 vec4 后端实际按 SIMD16 执行 —— 对 id 0..31 做 `subgroupAdd` 返回 **120**(=0..15 之和)而不是 496。表现:GEMV/attention/topk 结果全错,而 norm/rope/GDN 之类"恰好没用归约"的 kernel 全过,模型输出乱码。规则:**永远不要信设备查询**,后端启动时用 `subgroup_probe.comp` 实测,不过就退回 shared-memory 归约。日志里 `reports 32-wide subgroups but fails the reduce check` = 回退生效,属正常,不是故障。
2. **subgroup 成员划分是实现定义的**:2D workgroup(如 32×8)里 Intel 不保证"一个 subgroup = x 维的 32 个连续 id"。规则:kernel 用 1D workgroup,并用 `seg_id()/seg_lane()` 从 `gl_SubgroupID`/`gl_SubgroupInvocationID` **反推**行与道号,不要假设线性 id 分块。分支条件对整个 workgroup 必须一致(退回路径含 barrier,分歧即挂死)。
3. **传输排序**:`sy_h2d/sy_d2h` 看着可以直接 memcpy(arena 是 host-coherent),但**源在设备上**的传输必须先 drain —— `model.h` 是在 `sy_wait()` **之前**就 `sy_d2h(logits)`。症状极其迷惑:所有单 kernel 测试通过,端到端全是噪声。设备→设备(写 KV 镜像那条)要录成 copy dispatch 而不是 memcpy,否则每 token 白白多 12 次同步。
4. **K-quant 的 nibble 配对**:`q[l] = L[j+l] | (L[j+l+32] << 4)` —— 一个字节装元素 l 和 **l+32**,不是相邻两个(Q4_0 才是相邻配对)。`src/cuda_sy.cu` 曾按 Q4_0 配对实现 Q4_K/Q5_K/Q6_K(整块 nibble 被静默置换)、Q8_0 块循环 `for (s = threadIdx.x; s < nb; s += 32)` 每块只读 1 个元素(32 丢 31)、Q6_K 用 `float(q - 32u)` 无符号下溢。权威参照:`tensor.h::dequantize_q4_k` / `cpu_matmul_transposed_q4_k`,以及本机 llama.cpp 的 `quantize_row_q4_K_ref`。
5. **GLSL 按字节偏移索引会腰斩吞吐**:`bfa.f[(off>>2)+i]` 每次访问一次移位,挡住地址强度削减;进循环前算好字基址 → **5.6 → 8.1 tok/s**。同理 `uint8_t` 进 SSBO 要额外扩展(`shader_8bit_storage` + `explicit_arithmetic_types_int8`),直接读 `uint` 字再移位掩码省事得多(`ld8/ld16`,以及处理 Q6_K 那 210B 非对齐块的 `ldw`)。
6. **别去优化 dispatch 数量**:实测单次 dispatch **4.6 µs**(批量提交)、单次 drain **57.8 µs**。一个 token 约 600 个 dispatch ≈ 2.8 ms,占 110 ms 的 2.5%;topk 里那两次 drain 占 0.2%。融合小 kernel / 去 drain 的理论上限就是个位数百分点,收益远低于引入 `#ifdef` 分叉让三套后端语义脱钩的风险。
7. **decode 时间 ≈ 参数量 ÷ 元素吞吐,不是字节 ÷ 带宽**:kernel 元素速率约 Q4_K 8.6 / BF16 7.6 G elem/s,于是 `898.7M ÷ 8.6e9 ≈ 104 ms` == 实测 9.1 tok/s。**在核显上量化基本不涨速度**(字节少 1.5 倍,元素数一个不少)。三种"看着合理"的改写都被实测否掉并已回退,别再试:x 放 shared tile(-5%)、split-K 每行一整个 workgroup(慢 2.5×)、nibble 配对+单字加载(持平)。要提速得换思路(减少每 token 的元素数,或在有独立显存的卡上跑)。
8. **给 CPU kernel 计时不能用 arena 指针**:那是 device allocation 的映射,缓存语义不同于 malloc 内存,曾让 CPU 列低报 4×(0.7 vs 端到端隐含 ~2.5 G elem/s),从而把 GPU 的相对优势夸大成 12 倍。测 CPU 侧要把权重拷进 `std::vector`。
9. **构建/工具链**:
   - 不少发行版只有 `libvulkan.so.1` 没有 dev 符号链接,`find_library` 会失败 → CMake 里已加 `find_file` 兜底。
   - `CMAKE_CURRENT_LIST_DIR` 在 **function 内部**展开的是调用方文件所在目录,记模块目录必须提前 `set(... CACHE INTERNAL)`。
   - glslangValidator 的 `-I<dir>` **中间不能有空格**;`half` 是保留字;`#include` 需要 `GL_GOOGLE_include_directive`;用了 `subgroupBroadcastFirst` 就必须额外 require `GL_KHR_shader_subgroup_ballot`(只 require arithmetic 会报"required extension not requested",而它的错误会级联成下一个 `void main()` 处"unexpected VOID",别被误导)。
   - 缓存文件名的 sanitize 只能作用在 basename 上;把整条路径里的 `/` 一起替换会写出 `_root_.cache_...` 到 CWD。
10. **Vulkan 环境变量**:`SWLLM_VK_ARENA_MB`(默认 2048;0.8B 实测 BF16 常驻 ~890 MB、Q4_K_M ~600 MB,装不下会明确报错并回退而不是出乱码)、`SWLLM_VK_DEVICE`(按设备名子串强制选卡,填 `llvmpipe` 可在没有显卡时跑通整条后端)、`SWLLM_VK_NOSUB=1`(强制 shared 归约)、`SWLLM_VK_CACHE_DIR`(VkPipelineCache 目录)。
11. **没 OpenMP 的构建不会自己承认单线程**:`CPU threads` 那行原本整句包在 `#ifdef LLM_USE_OPENMP` 里,所以缺 OpenMP 时**什么都不打印**,用户只能从"CPU 占用 6%"反推(`region_threads()` 在 `#else` 分支 `return 1`)。现已改为无条件打印,CMake 的 not-found 也从 STATUS 提到 WARNING。看到 GPU"不如预期"先确认这行。

## 调试配方

```bash
# 1. 看 GGUF 元数据/张量名(自己写解析脚本放 /tmp,勿在模型目录运行;必须 python3 -I)
python3 -I /tmp/llm-scripts/dump_gguf.py <model.gguf>

# 2. 内存/UB 错误定位(OpenMP 关掉便于栈回溯)
g++ -std=c++17 -g -O1 -fsanitize=address,undefined -I src src/main.cpp -o /tmp/llm-scripts/swllm_asan -lpthread -lm
ASAN_OPTIONS=detect_leaks=0 /tmp/llm-scripts/swllm_asan -m <model.gguf> -p "hi" -n 4

# 3. 输出乱码的排查顺序:层类型识别 → 张量布局(尺寸警告)→ 对照 modeling_*.py 逐步核对 forward → 检查 scratch 缓冲越界(ASan)

# 4. GPU 后端:比"两条路径输出文本"可靠得多的判据 —— 逐位比 logits 指纹
SWLLM_DEBUG_VEC=1 ./build-vk/swllm -m <model> --cpu -n 1 --seed 42 -p "hi" 2>&1 | grep logits
SWLLM_DEBUG_VEC=1 ./build-vk/swllm -m <model> --gpu -n 1 --seed 42 -p "hi" 2>&1 | grep logits
#    期望 argmax 相同、sum 相对差 ~1e-5。文本不同不等于有 bug(近似平票会被 1e-5 翻转),
#    但指纹差到 1e-3 级别就是有 bug —— 反过来"文本看着通顺"也证明不了正确。

# 5. 隔离 subgroup 归约问题(见 GPU 坑 #1)
SWLLM_VK_NOSUB=1 ./build-vk/swllm -m <model> --gpu -n 20   # 强制 shared-memory 归约

# 6. kernel 吞吐回归(改过任何 .comp 都要跑;基线写在 tests/bench_gemv.cpp 头部)
./build-vk/bench_gemv            # 默认 N=8192;可 ./build-vk/bench_gemv 32768
#    注:SWLLM_VK_NOBAR=1 只是量 barrier 成本用的,结果无意义,别拿它验证正确性
```

## 验证标准(改完必须全过)

1. `ctest` 通过(GPU 后端构建下应包含 `test_vulkan`)
2. `--info` 无 error 加载成功
3. 中文 + 英文各一次 `-n 40+` 生成:语句连贯、能正常 EOS 停止、**退出无 crash**(之前有 double free 的教训)
4. ASan 跑 `-n 4` 无 ERROR / runtime error
5. **动过 GPU kernel 额外两条**:
   - `bench_gemv` 与文件头基线比对,元素吞吐掉超过 ~10% 要么说明原因要么回退;
   - CPU vs 设备 **logits 指纹**逐位对比(调试配方 #4)。GPU 改动的失败模式是"输出通顺但内容不同"或"只有用到归约/量化的 kernel 出错",光看文本和 ctest 都会漏过去。
6. 优化类改动**必须先量再留**:这一路加过 x-staging、split-K、nibble 配对三种"理论上更快"的写法,全部实测持平或负收益并回退。没有 before/after 数字的性能改动不要合进来。

## Git 约定

- 仓库:`https://github.com/shenwenAI/swllm.cpp`,main 为默认分支;新工作开 `fix/<topic>` 或 `feat/<topic>` 分支
- 本仓库通过 merge PR 流程;push 需要 GitHub PAT(机器上无凭据时先向用户要)
- commit 身份用 repo 本地配置(user.name/user.email),缺失时先问用户
- commit message 末尾保留 `Co-Authored-By: Claude Code <noreply@anthropic.com>`
- 不提交 `*.gguf`、`build/`;更新源码后同步根目录 `swllm` 二进制再一并提交
