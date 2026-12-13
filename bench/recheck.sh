#!/bin/bash
# Targeted re-measurement of the cells the acceptance criteria actually name,
# plus the newly GPU-enabled architectures. The full matrix stays as the record;
# this is the fast loop for iterating on a kernel change.
#
# llama.cpp reference numbers do not move when swllm changes, so they are read
# from the matrix run rather than re-measured.
SW_CPU=/data/work/swllm.cpp/build-cpu/swllm
SW_CUDA=/data/work/swllm.cpp/build-cuda/swllm
OUT=${1:-/data/work/recheck.csv}
THREADS=9
TG=${TG:-200}
PROMPT="Explain the theory of relativity in simple terms."

M08=/data/models/Qwen3.5-0.8B-GGUF
M9=/data/models/Qwen3.5-9B-GGUF
M27=/data/models/Qwen3.6-27B-GGUF

CELLS="
gpu|$M08/Qwen3.5-0.8B-Q4_K_M.gguf
gpu|$M08/Qwen3.5-0.8B-Q8_0.gguf
gpu|$M08/Qwen3.5-0.8B-BF16.gguf
gpu|$M08/Qwen3.5-0.8B-Q6_K.gguf
gpu|/data/models/Llama-3.2-1B-GGUF/Llama-3.2-1B-Instruct-Q4_K_M.gguf
gpu|/data/models/gemma-3-1b-it-GGUF/gemma-3-1b-it-Q4_K_M.gguf
gpu|/data/models/SmolLM2-1.7B-GGUF/SmolLM2-1.7B-Instruct-Q4_K_M.gguf
gpu|/data/models/Llama-3.2-3B-GGUF/Llama-3.2-3B-Instruct-Q4_K_M.gguf
gpu|/data/models/Ministral-3-3B-GGUF/Ministral-3-3B-Instruct-2512-Q4_K_M.gguf
gpu|$M9/Qwen3.5-9B-Q4_K_M.gguf
gpu|$M9/Qwen3.5-9B-Q8_0.gguf
gpu|$M27/Qwen3.6-27B-Q4_K_M.gguf
cpu|$M08/Qwen3.5-0.8B-Q4_K_M.gguf
cpu|$M08/Qwen3.5-0.8B-Q8_0.gguf
cpu|$M08/Qwen3.5-0.8B-BF16.gguf
cpu|$M08/Qwen3.5-0.8B-Q6_K.gguf
cpu|/data/models/Llama-3.2-1B-GGUF/Llama-3.2-1B-Instruct-Q4_K_M.gguf
cpu|/data/models/SmolLM2-1.7B-GGUF/SmolLM2-1.7B-Instruct-Q4_K_M.gguf
cpu|$M9/Qwen3.5-9B-Q4_K_M.gguf
cpu|$M27/Qwen3.6-27B-Q4_K_M.gguf
"

echo "ts,backend,model,tg_tps,resident,coherent_head" > "$OUT"
echo "$CELLS" | while IFS='|' read -r be m; do
  [ -z "$m" ] && continue
  [ -f "$m" ] || { echo "  MISSING $m"; continue; }
  [ "$be" = "gpu" ] && bin=$SW_CUDA || bin=$SW_CPU
  flag=--$be
  out=$(CUDA_VISIBLE_DEVICES=0 timeout 2400 $bin -m "$m" -p "$PROMPT" -n $TG \
        $flag --threads $THREADS --ignore-eos -t 0 --top-k 1 2>&1)
  tps=$(printf '%s' "$out" | grep -a "Generation speed" | grep -oaE '[0-9.]+' | head -1)
  res=$(printf '%s' "$out" | grep -aq "Device-resident forward: active" && echo yes || echo no)
  [ -z "$tps" ] && tps=$(printf '%s' "$out" | grep -aiE 'error|fail|missing' | head -1 | tr -d ',' | cut -c1-40)
  echo "$(date +%T),$be,$(basename $m .gguf),${tps},$res," >> "$OUT"
  printf '  %-4s %-42s %-10s resident=%s\n' "$be" "$(basename $m .gguf)" "$tps" "$res"
done
echo "recheck done $(date +%T)"
