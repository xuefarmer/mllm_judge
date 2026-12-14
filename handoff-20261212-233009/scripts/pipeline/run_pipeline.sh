#!/bin/bash
# Couples Insight1 + Insight2 + Insight3 into one baseline-vs-insights experiment.
set -u
cd "$(dirname "$0")/../.."
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONPATH=scripts/pipeline:scripts/insight2
PY=.venv-mlx/bin/python
MODEL_PATH="$PWD/models/Qwen3-VL-8B-Instruct-mlx-8bit"
MANIFEST="${MANIFEST:-data/insight2_vlrb/random_math30_seed42.json}"
OUT="${OUT:-results/pipeline/math30_3insights_qwen3vl8b.json}"
INSIGHTS="${INSIGHTS:-1,2,3}"
LIMIT="${LIMIT:-0}"
PORT="${PORT:-8081}"

"$PY" -m mlx_vlm server --model "$MODEL_PATH" --host 127.0.0.1 --port "$PORT" \
  --log-level WARNING >/tmp/qwen3vl${PORT}.log 2>&1 &
SERVER_PID=$!
trap 'kill "$SERVER_PID" 2>/dev/null' EXIT
for _ in $(seq 1 120); do
  if curl -s -m 5 "http://127.0.0.1:${PORT}/health" | grep -q '"model_ready":true'; then
    break
  fi
  sleep 2
done
curl -s -m 5 "http://127.0.0.1:${PORT}/health" | grep -q '"model_ready":true' || {
  echo "SERVER NOT READY"
  exit 1
}
echo "[stage0] server ready on :${PORT}"

EXTRA=()
if [ "$LIMIT" != "0" ]; then
  EXTRA+=(--limit "$LIMIT")
fi

"$PY" scripts/pipeline/run_pipeline.py \
  --model "$MODEL_PATH" \
  --endpoint "http://127.0.0.1:${PORT}/v1/chat/completions" \
  --manifest "$MANIFEST" \
  --out "$OUT" \
  --insights "$INSIGHTS" \
  "${EXTRA[@]}"
echo ALL_DONE
