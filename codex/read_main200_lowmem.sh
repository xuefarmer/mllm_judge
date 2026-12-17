#!/usr/bin/env bash
set -euo pipefail
cd /media/data6/xuejj/mllm-judge-insight
PY=/media/data2/xuejj/anaconda3/envs/qwen3/bin/python
CUDA_VISIBLE_DEVICES=2 "$PY" codex/read_facts.py \
  --run-dir codex/runs/main200 \
  --extractions codex/runs/main200/extractions_hybrid_v4.jsonl \
  --device cuda:0 --max-pixels 262144 \
  --output codex/runs/main200/readings_v4_262144.jsonl \
  > codex/runs/main200/readings_v4_262144.log 2>&1
CUDA_VISIBLE_DEVICES=2 "$PY" codex/read_facts.py \
  --run-dir codex/runs/mllm_replacements19 \
  --extractions codex/runs/mllm_replacements19/extractions_hybrid_v4.jsonl \
  --device cuda:0 --max-pixels 262144 \
  --output codex/runs/mllm_replacements19/readings_v4_262144.jsonl \
  > codex/runs/mllm_replacements19/readings_v4_262144.log 2>&1
echo "MAIN200_READER_262144_DONE $(date -Is)" >> codex/runs/main200/readings_v4_262144.log
