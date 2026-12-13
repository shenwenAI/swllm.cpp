#!/bin/bash
# Re-run the GPU pairs after the stream-ordering fix: that fix changed what the
# device path computes, so the pre-fix GPU numbers are no longer the numbers this
# binary produces. Paired (llama.cpp then swllm, back to back) for the same reason
# as before -- shared 80-core host, 9.2-core quota, +-50% drift across hours.
LB=/data/work/llama.cpp/build/bin/llama-bench
SWG=/data/work/swllm.cpp/build-cuda/swllm
OUT=/data/work/paired_gpu2.csv
P="Explain the theory of relativity in simple terms."
echo "model,llama_tg,swllm_tg,pct" > $OUT
for M in /data/models/Qwen3.5-0.8B-GGUF/Qwen3.5-0.8B-Q4_K_M.gguf \
         /data/models/Qwen3.5-0.8B-GGUF/Qwen3.5-0.8B-Q8_0.gguf \
         /data/models/Qwen3.5-0.8B-GGUF/Qwen3.5-0.8B-BF16.gguf \
         /data/models/Llama-3.2-1B-GGUF/Llama-3.2-1B-Instruct-Q4_K_M.gguf \
         /data/models/SmolLM2-1.7B-GGUF/SmolLM2-1.7B-Instruct-Q4_K_M.gguf \
         /data/models/Llama-3.2-3B-GGUF/Llama-3.2-3B-Instruct-Q4_K_M.gguf \
         /data/models/Ministral-3-3B-GGUF/Ministral-3-3B-Instruct-2512-Q4_K_M.gguf \
         /data/models/Qwen3.5-9B-GGUF/Qwen3.5-9B-Q4_K_M.gguf \
         /data/models/Qwen3.6-27B-GGUF/Qwen3.6-27B-Q4_K_M.gguf ; do
  lt=$(CUDA_VISIBLE_DEVICES=0 timeout 2400 $LB -m "$M" -p 512 -n 200 -ngl 999 -t 9 -r 2 -o csv 2>/dev/null|tail -2|tr -d "\""|awk -F, "\$35==0{print \$41}"|head -1)
  st=$(CUDA_VISIBLE_DEVICES=0 timeout 2400 $SWG -m "$M" -p "$P" -n 200 --gpu --threads 9 --ignore-eos -t 0 --top-k 1 2>&1|grep -a "Generation speed"|grep -oaE "[0-9.]+"|head -1)
  pct=$(awk -v a="$st" -v b="$lt" "BEGIN{if(a&&b)printf \"%.1f%%\",100*a/b; else print \"-\"}")
  echo "$(basename $M .gguf),$lt,$st,$pct" >> $OUT
  printf "  %-40s llama=%-10s swllm=%-9s %s\n" "$(basename $M .gguf)" "${lt:-FAIL}" "${st:-FAIL}" "$pct"
done
echo GPU2_DONE
