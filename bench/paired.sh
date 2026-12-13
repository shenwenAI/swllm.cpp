#!/bin/bash
# Paired A/B: for each cell, run llama.cpp and swllm back to back.
#
# This node is a 9.2-core cgroup slice of an 80-core shared host. Single-shot
# numbers drift a lot -- the same cell (0.8B Q4_K_M, CPU, -t 9, -r 2) measured
# 28.49, 18.65 and 35.09 tok/s at three different times. Interleaving the two
# engines per cell means both see roughly the same neighbour load, which is the
# only way the ratio means anything here.
LB=/data/work/llama.cpp/build/bin/llama-bench
SWC=/data/work/swllm.cpp/build-cpu/swllm
SWG=/data/work/swllm.cpp/build-cuda/swllm
OUT=${1:-/data/work/paired.csv}
P="Explain the theory of relativity in simple terms."
LP=$(printf 'The history of computing is long and interesting. %.0s' $(seq 1 20))

echo "backend,model,llama_tg,swllm_tg,pct,llama_pp,swllm_pp" > "$OUT"

cell(){ # $1=backend(gpu|cpu) $2=model
  local be=$1 m=$2 ngl tflag lraw lt lp st sp
  if [ "$be" = gpu ]; then ngl=999; tflag="--gpu"; else ngl=0; tflag="--cpu"; fi
  lraw=$(CUDA_VISIBLE_DEVICES=0 timeout 2400 $LB -m "$m" -p 128 -n 200 -ngl $ngl -t 9 -r 2 -o csv 2>/dev/null)
  lp=$(printf '%s' "$lraw"|tail -2|tr -d '"'|awk -F, '$36==0{print $41}'|head -1)
  lt=$(printf '%s' "$lraw"|tail -2|tr -d '"'|awk -F, '$35==0{print $41}'|head -1)
  local bin=$SWC; [ "$be" = gpu ] && bin=$SWG
  local o1 o2
  o1=$(CUDA_VISIBLE_DEVICES=0 timeout 2400 $bin -m "$m" -p "$P" -n 200 $tflag --threads 9 --ignore-eos -t 0 --top-k 1 2>&1)
  st=$(printf '%s' "$o1"|grep -a "Generation speed"|grep -oaE '[0-9.]+'|head -1)
  o2=$(CUDA_VISIBLE_DEVICES=0 timeout 2400 $bin -m "$m" -p "$LP" -n 1 $tflag --threads 9 -t 0 --top-k 1 2>&1)
  sp=$(printf '%s' "$o2"|grep -a "Prefill speed"|grep -oaE '[0-9.]+'|head -1)
  local pct=""
  [ -n "$lt" ] && [ -n "$st" ] && pct=$(awk -v a="$st" -v b="$lt" 'BEGIN{printf "%.1f%%", 100*a/b}')
  echo "$be,$(basename $m .gguf),$lt,$st,$pct,$lp,$sp" >> "$OUT"
  printf '  %-4s %-38s llama=%-9s swllm=%-9s %s\n' "$be" "$(basename $m .gguf)" "${lt:-FAIL}" "${st:-FAIL}" "$pct"
}

M08=/data/models/Qwen3.5-0.8B-GGUF
echo "=== paired A/B start $(date +%T) ==="
# hard-requirement cells first
cell cpu $M08/Qwen3.5-0.8B-Q4_K_M.gguf
cell cpu $M08/Qwen3.5-0.8B-Q8_0.gguf
cell cpu $M08/Qwen3.5-0.8B-BF16.gguf
cell gpu $M08/Qwen3.5-0.8B-Q4_K_M.gguf
cell cpu /data/models/Qwen3.5-9B-GGUF/Qwen3.5-9B-Q4_K_M.gguf
cell gpu /data/models/Qwen3.5-9B-GGUF/Qwen3.5-9B-Q4_K_M.gguf
cell gpu /data/models/Qwen3.6-27B-GGUF/Qwen3.6-27B-Q4_K_M.gguf
# non-Qwen coverage
cell gpu /data/models/Llama-3.2-1B-GGUF/Llama-3.2-1B-Instruct-Q4_K_M.gguf
cell gpu /data/models/SmolLM2-1.7B-GGUF/SmolLM2-1.7B-Instruct-Q4_K_M.gguf
cell gpu /data/models/Ministral-3-3B-GGUF/Ministral-3-3B-Instruct-2512-Q4_K_M.gguf
cell gpu /data/models/Llama-3.2-3B-GGUF/Llama-3.2-3B-Instruct-Q4_K_M.gguf
# slowest cell last (27B on CPU is ~0.6-1.8 tok/s) so it can be cut if time runs out
cell cpu /data/models/Qwen3.6-27B-GGUF/Qwen3.6-27B-Q4_K_M.gguf
echo "=== paired A/B done $(date +%T) ==="
