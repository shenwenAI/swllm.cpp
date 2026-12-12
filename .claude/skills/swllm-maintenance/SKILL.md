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
```

模型文件:`/home/Admin/swllm.cpp/Qwen3.5-0.8B-BF16.gguf`(unsloth BF16 量化)。`*.gguf` 已在 .gitignore,禁止提交。

## 代码地图

- `src/model.h` — Model 类:`parse_metadata`(GGUF 元数据→config)、`load_weights`(GGUF 路径)/`load_weights_hf`+`load_from_hf`(HF 目录路径)、`forward()`(逐 token,含全注意力 + GatedDeltaNet 混合分支)、`alloc_buffers()`(scratch 缓冲 + linear_states 初始化,两条加载路径共用)
- `src/tensor.h` — compute 核:`matmul_transposed_q`(权重按 `[输出行, 输入列]` 行主序;支持 F32/F16/BF16/Q4_0/Q8_0 原生类型)、`cpu_rope_apply`/`cpu_rope_neox_apply`(带 `rotary_dim` 参数支持 partial rotary)、`dequantize`、`QuantWeight{ptr,type}`
- `src/gguf.h` — GGUF 解析;`GGML_TYPE_BF16=30`(本仓库自定义枚举值);`dims[0]` 是最快维(列),`dims[1]` 是行数
- `src/gguf.h::ggml_type_size`、`safetensors.h`、`tokenizer.h`、`sampler.h`、`server.h`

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
10. 生成任务与连接解耦:`POST /v1/chat/completions` 支持自定义 `job_id`,生成在独立线程写入 job buffer(断连不终止生成),`GET /v1/jobs/<id>` 取回;WebUI 用 localStorage 保存 history+pending job 实现刷新续连。9B 模型 Q4_K 权重在 SYCL 路径会回落 CPU(GEMV kernel 只支持 F32/F16/BF16)

## 调试配方

```bash
# 1. 看 GGUF 元数据/张量名(自己写解析脚本放 /tmp,勿在模型目录运行;必须 python3 -I)
python3 -I /tmp/llm-scripts/dump_gguf.py <model.gguf>

# 2. 内存/UB 错误定位(OpenMP 关掉便于栈回溯)
g++ -std=c++17 -g -O1 -fsanitize=address,undefined -I src src/main.cpp -o /tmp/llm-scripts/swllm_asan -lpthread -lm
ASAN_OPTIONS=detect_leaks=0 /tmp/llm-scripts/swllm_asan -m <model.gguf> -p "hi" -n 4

# 3. 输出乱码的排查顺序:层类型识别 → 张量布局(尺寸警告)→ 对照 modeling_*.py 逐步核对 forward → 检查 scratch 缓冲越界(ASan)
```

## 验证标准(改完必须全过)

1. `ctest` 通过
2. `--info` 无 error 加载成功
3. 中文 + 英文各一次 `-n 40+` 生成:语句连贯、能正常 EOS 停止、**退出无 crash**(之前有 double free 的教训)
4. ASan 跑 `-n 4` 无 ERROR / runtime error

## Git 约定

- 仓库:`https://github.com/shenwenAI/swllm.cpp`,main 为默认分支;新工作开 `fix/<topic>` 或 `feat/<topic>` 分支
- 本仓库通过 merge PR 流程;push 需要 GitHub PAT(机器上无凭据时先向用户要)
- commit 身份用 repo 本地配置(user.name/user.email),缺失时先问用户
- commit message 末尾保留 `Co-Authored-By: Claude Code <noreply@anthropic.com>`
- 不提交 `*.gguf`、`build/`;更新源码后同步根目录 `swllm` 二进制再一并提交
