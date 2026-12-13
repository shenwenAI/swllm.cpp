#!/usr/bin/env python3
"""Generate the data appendix for BENCHMARK_V100.md straight from the CSVs.

Numbers are never transcribed by hand: the paired A/B CSVs are the source of truth,
so a table cannot drift from the measurement it claims to report.
"""
import csv
import os

W = "/data/work"


def rows(path):
    if not os.path.exists(path):
        return []
    with open(path, newline="") as fh:
        return list(csv.reader(fh))


def f(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


print("\n---\n\n## 附录 A：GPU decode 配对 A/B（stream 竞态修复后，同机同文件同量化档）\n")
print("llama.cpp `-ngl 999 -t 9 -p 512 -n 200 -r 2`；swllm `--gpu --threads 9 -n 200 --ignore-eos -t 0 --top-k 1`。")
print("每对紧邻测得。\n")
print("| model | llama.cpp | swllm | attainment | >=80% |")
print("|---|---:|---:|---:|:--:|")
for r in rows(W + "/paired_gpu2.csv")[1:]:
    if len(r) < 4:
        continue
    l, s = f(r[1]), f(r[2])
    ok = "**PASS**" if (l and s and s / l >= 0.80) else ""
    print("| %s | %.1f | %.1f | %s | %s |" % (r[0], l or 0, s or 0, r[3], ok))

print("\n## 附录 B：CPU decode 配对 A/B（9 线程 = cgroup 配额）\n")
print("llama.cpp `-ngl 0 -t 9 -p 128 -n 200 -r 2`；swllm `--cpu --threads 9 -n 200 --ignore-eos`。\n")
print("| model | llama.cpp | swllm | attainment | >=80% |")
print("|---|---:|---:|---:|:--:|")
for r in rows(W + "/paired.csv")[1:]:
    if len(r) < 5 or r[0] != "cpu":
        continue
    l, s = f(r[2]), f(r[3])
    if not l or not s:
        continue
    ok = "**PASS**" if s / l >= 0.80 else ""
    print("| %s | %.2f | %.1f | %s | %s |" % (r[1].replace(".gguf", ""), l, s, r[4], ok))

print("\n## 附录 C：swllm 全量扫描（所有已下载模型，两个后端）\n")
print("`resident` = 启动日志是否出现 `Device-resident forward: active`；`no` 表示 `--gpu`")
print("实际执行的是 CPU 前向，该行的 GPU 数字不可当作 GPU 性能。\n")
print("| backend | model | tg tok/s | resident |")
print("|---|---|---:|---|")
for r in rows(W + "/recheck.csv")[1:]:
    if len(r) < 5:
        continue
    print("| %s | %s | %s | %s |" % (r[1].upper(), r[2], r[3], r[4]))

print("\n## 附录 D：全矩阵中 swllm 未能给出 GPU 数字的模型\n")
sg = {}
for r in rows(W + "/matrix/swllm_gpu.csv"):
    if len(r) >= 8 and r[0] == "swllm" and r[3] == "tg":
        sg[r[2]] = (f(r[5]), r[7], r[5])
lg = {}
for r in rows(W + "/matrix/llama_gpu.csv"):
    if len(r) >= 6 and r[0] == "llama" and r[3] == "tg":
        v = f(r[5])
        if v:
            lg[r[2]] = v
print("| model | llama.cpp tg | swllm | 原因 |")
print("|---|---:|---|---|")
for m in sorted(lg):
    s = sg.get(m)
    if s and s[0] is None:
        print("| %s | %.1f | 加载/运行失败 | `%s` |"
              % (m.replace(".gguf", ""), lg[m], (s[2] or "")[:44]))
    elif s and s[1] == "no":
        print("| %s | %.1f | %.1f | 未获设备驻留，此为 CPU 前向速度 |"
              % (m.replace(".gguf", ""), lg[m], s[0]))
