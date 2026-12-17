#!/usr/bin/env bash
set -euo pipefail
cd /media/data6/xuejj/mllm-judge-insight
PY=/media/data2/xuejj/anaconda3/envs/qwen3/bin/python
# Let the already-running main-roster extraction finish; never duplicate it.
while pgrep -f '[c]odex/extract_facts.py --run-dir codex/runs/main200' >/dev/null; do
  sleep 30
done
# Preserve separate run dirs and output files for every stage.
CUDA_VISIBLE_DEVICES=0 "$PY" codex/extract_facts.py \
  --run-dir codex/runs/mllm_replacements19 --device cuda:0 --prompt-version v4 \
  > codex/runs/mllm_replacements19/extraction_v4.log 2>&1
# Development-set reader pilot: English v4 questions, all images, no-thinking.
"$PY" codex/read_facts.py --run-dir codex/runs/dev20b \
  --extractions codex/runs/dev20b/extractions_hybrid_v4.jsonl \
  --device cuda:0 --output codex/runs/dev20b/readings_v4.jsonl \
  > codex/runs/dev20b/readings_v4.log 2>&1
echo "SERIAL_EXPLORATION_CHAIN_DONE $(date -Is)" >> codex/runs/dev20b/readings_v4.log
