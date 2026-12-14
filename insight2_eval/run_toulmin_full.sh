#!/usr/bin/env bash
# Full Toulmin six-field run for the 1,000-item delivery set.
# Usage:
#   bash run_toulmin_full.sh
#   bash run_toulmin_full.sh --retry-incomplete
set -u

cd /media/data6/xuejj/mllm-judge-insight/insight2_eval

PY=${PY:-/media/data2/xuejj/anaconda3/envs/qwen3/bin/python}
GPU=${GPU:-7}
MAX_NEW=${MAX_NEW:-512}
JSON_ONLY=${JSON_ONLY:-1}
OUT=${OUT:-../insight2_toulmin_1000/delivery_en_1000/six_field_4b.jsonl}
LOG=${LOG:-../insight2_toulmin_1000/delivery_en_1000/six_field_4b.log}

export PYTHONUNBUFFERED=1

EXTRA=()
if [ "$JSON_ONLY" = "1" ]; then
  EXTRA+=(--json-only)
fi

"$PY" eval_toulmin_4b.py \
  --data ../insight2_toulmin_1000/delivery_en_1000/full.jsonl \
  --model /media/data6/xuejj/Qwen3-VL-4B-Thinking \
  --gpu "$GPU" \
  --max-new-tokens "$MAX_NEW" \
  --json-fallback \
  --fallback-max-new-tokens 192 \
  --repetition-penalty 1.05 \
  --no-repeat-ngram-size 8 \
  "${EXTRA[@]}" \
  --output "$OUT" \
  "$@" 2>&1 | tee -a "$LOG"
