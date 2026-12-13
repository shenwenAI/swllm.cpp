#!/bin/bash
# Full benchmark matrix: swllm and llama.cpp, GPU and CPU, one pass at a time.
#
# Passes never overlap. The cgroup quota is 9.2 cores, so two OpenMP pools -- or
# a benchmark and a model load -- would compete for the same cores and the numbers
# would not mean anything. Downloads are already finished, so nothing else is
# fighting for CPU either.
#
# Per pass both engines get identical pp/tg/thread settings, which is what makes
# the ratio in the report a fair one.
LB=/data/work/llama.cpp/build/bin/llama-bench
SW_CPU=/data/work/swllm.cpp/build-cpu/swllm
SW_CUDA=/data/work/swllm.cpp/build-cuda/swllm
OUT=/data/work/matrix
mkdir -p $OUT
THREADS=9
PROMPT="Explain the theory of relativity in simple terms."
# Long prompt for the prefill measurement. Built with printf rather than a nested
# python -c: the command substitution swallowed a closing paren and silently
# benchmarked an empty prompt, which reported a plausible-looking but meaningless
# pp number. swllm prints the real prompt token count, so it is recorded too.
LONGP=$(printf 'The history of computing is long and interesting. %.0s' $(seq 1 90))

# ordered: the hard-requirement models first, then non-Qwen, then the MoE shards
# that swllm cannot load (llama.cpp reference only)
MODELS="
/data/models/Qwen3.5-0.8B-GGUF/Qwen3.5-0.8B-Q4_K_M.gguf
/data/models/Qwen3.5-0.8B-GGUF/Qwen3.5-0.8B-Q8_0.gguf
/data/models/Qwen3.5-0.8B-GGUF/Qwen3.5-0.8B-BF16.gguf
/data/models/Qwen3.5-0.8B-GGUF/Qwen3.5-0.8B-Q6_K.gguf
/data/models/Qwen3.5-0.8B-GGUF/Qwen3.5-0.8B-Q5_K_M.gguf
/data/models/Qwen3.5-0.8B-GGUF/Qwen3.5-0.8B-Q4_K_S.gguf
/data/models/Qwen3.5-0.8B-GGUF/Qwen3.5-0.8B-Q4_0.gguf
/data/models/Qwen3.5-0.8B-GGUF/Qwen3.5-0.8B-Q3_K_S.gguf
/data/models/Qwen3.5-9B-GGUF/Qwen3.5-9B-Q4_K_M.gguf
/data/models/Qwen3.5-9B-GGUF/Qwen3.5-9B-Q8_0.gguf
/data/models/Qwen3.8-27B-GGUF/Qwen3.8-27B-UD-Q4_K_M.gguf
/data/models/Qwen3.6-27B-GGUF/Qwen3.6-27B-Q4_K_M.gguf
/data/models/Llama-3.2-1B-GGUF/Llama-3.2-1B-Instruct-Q4_K_M.gguf
/data/models/gemma-3-1b-it-GGUF/gemma-3-1b-it-Q4_K_M.gguf
/data/models/SmolLM2-1.7B-GGUF/SmolLM2-1.7B-Instruct-Q4_K_M.gguf
/data/models/Llama-3.2-3B-GGUF/Llama-3.2-3B-Instruct-Q4_K_M.gguf
/data/models/Ministral-3-3B-GGUF/Ministral-3-3B-Instruct-2512-Q4_K_M.gguf
/data/models/Phi-4-mini-GGUF/Phi-4-mini-instruct-Q4_K_M.gguf
/data/models/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf
"

stamp(){ date +%T; }

# ---------------------------------------------------------------- llama.cpp ---
llama_pass(){ # $1=ngl $2=pp $3=tg $4=maxGB $5=outfile
  local ngl=$1 pp=$2 tg=$3 maxgb=$4 out=$5
  echo "engine,ngl,model,pp,tg,tput,threads" > "$out"
  for m in $MODELS; do
    local gb=$(( $(stat -c%s "$m") / 1000000000 ))
    if [ "$gb" -gt "$maxgb" ]; then
      echo "llama,$ngl,$(basename $m),SKIP_big,,,, " >> "$out"; continue
    fi
    echo "[$(stamp)] llama ngl=$ngl $(basename $m) (${gb}GB)"
    local raw rc
    raw=$(CUDA_VISIBLE_DEVICES=0 timeout 3000 $LB -m "$m" -p $pp -n $tg \
          -ngl $ngl -t $THREADS -r 2 -o csv 2>&1); rc=$?
    if [ $rc -ne 0 ]; then
      local why=$(printf '%s' "$raw" | grep -iE 'error|fail|abort|unsupported' | head -1 | tr -d ',')
      echo "llama,$ngl,$(basename $m),FAIL_rc${rc},,${why:0:60},$THREADS" >> "$out"
      continue
    fi
    printf '%s\n' "$raw" | tail -n +2 | while IFS= read -r line; do
      [ -z "$line" ] && continue
      t=$(echo "$line" | tr -d '"' | cut -d, -f41)
      np=$(echo "$line" | tr -d '"' | cut -d, -f35)
      ng=$(echo "$line" | tr -d '"' | cut -d, -f36)
      kind=tg; [ "$np" != "0" ] && kind=pp
      echo "llama,$ngl,$(basename $m),$kind,$t,$t,$THREADS" >> "$OUT/tmprow"
      echo "llama,$ngl,$(basename $m),$kind,$np$ng,$t,$THREADS" >> "$out"
    done
    rm -f "$OUT/tmprow"
  done
  echo "[$(stamp)] llama ngl=$ngl DONE"
}

# -------------------------------------------------------------------- swllm ---
swllm_pass(){ # $1=backend $2=pp $3=tg $4=maxGB $5=outfile
  local be=$1 pp=$2 tg=$3 maxgb=$4 out=$5 bin
  [ "$be" = "gpu" ] && bin=$SW_CUDA || bin=$SW_CPU
  echo "engine,backend,model,kind,tokens,tput,threads,resident" > "$out"
  for m in $MODELS; do
    local gb=$(( $(stat -c%s "$m") / 1000000000 ))
    if [ "$gb" -gt "$maxgb" ]; then
      echo "swllm,$be,$(basename $m),SKIP_big,,,$THREADS," >> "$out"; continue
    fi
    echo "[$(stamp)] swllm $be $(basename $m) (${gb}GB)"
    # prefill: -n 1 so almost all the work is prompt processing
    local o1 o2 res pp_tps tg_tps
    o1=$(CUDA_VISIBLE_DEVICES=0 timeout 3000 $bin -m "$m" -p "$LONGP" -n 1 $([ $be = gpu ] && echo --gpu || echo --cpu) --threads $THREADS -t 0 --top-k 1 2>&1)
    o2=$(CUDA_VISIBLE_DEVICES=0 timeout 3000 $bin -m "$m" -p "$PROMPT" -n $tg $([ $be = gpu ] && echo --gpu || echo --cpu) --threads $THREADS --ignore-eos -t 0 --top-k 1 2>&1)
    pp_tps=$(printf '%s' "$o1" | grep -a "Prefill speed" | grep -oaE '[0-9.]+' | head -1)
    tg_tps=$(printf '%s' "$o2" | grep -a "Generation speed" | grep -oaE '[0-9.]+' | head -1)
    res=$(printf '%s' "$o2" | grep -ao "Device-resident forward: active" >/dev/null && echo yes || echo no)
    [ -z "$pp_tps" ] && pp_tps=$(printf '%s' "$o1" | grep -aiE 'error|fail|unsupported|memory' | head -1 | tr -d ',' | cut -c1-40)
    [ -z "$tg_tps" ] && tg_tps=$(printf '%s' "$o2" | grep -aiE 'error|fail|unsupported|memory' | head -1 | tr -d ',' | cut -c1-40)
    local npt=$(printf '%s' "$o1" | grep -a "Prompt tokens" | grep -oaE '[0-9]+' | head -1)
    echo "swllm,$be,$(basename $m),pp,${npt:-$pp},$pp_tps,$THREADS,$res" >> "$out"
    echo "swllm,$be,$(basename $m),tg,$tg,$tg_tps,$THREADS,$res" >> "$out"
  done
  echo "[$(stamp)] swllm $be DONE"
}

echo "=== MATRIX START $(stamp) ==="
swllm_pass gpu 512 200 40 $OUT/swllm_gpu.csv   2>&1 | tee $OUT/log_swllm_gpu.txt
llama_pass 999 512 200 40 $OUT/llama_gpu.csv   2>&1 | tee $OUT/log_llama_gpu.txt
swllm_pass cpu 128 128 20 $OUT/swllm_cpu.csv   2>&1 | tee $OUT/log_swllm_cpu.txt
llama_pass 0   128 128 20 $OUT/llama_cpu.csv   2>&1 | tee $OUT/log_llama_cpu.txt
echo "=== MATRIX DONE $(stamp) ==="
