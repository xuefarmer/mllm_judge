#!/bin/bash
# Run the coupled 3-insight pipeline against DashScope / Model Studio (no local server).
set -eu
cd "$(dirname "$0")/../.."
if [ -f .env ]; then
  set -a
  # shellcheck disable=SC1091
  source .env
  set +a
fi
: "${DASHSCOPE_API_KEY:?Set DASHSCOPE_API_KEY in .env}"
export PYTHONPATH=scripts/pipeline:scripts/insight2
export PIPELINE_IMAGE_MODE="${PIPELINE_IMAGE_MODE:-base64}"
PY="${PYTHON:-python3}"
MODEL="${QWEN_API_MODEL:-qwen3-vl-plus}"
BASE="${DASHSCOPE_BASE_URL:-https://dashscope.aliyuncs.com/compatible-mode/v1}"
ENDPOINT="${ENDPOINT:-${BASE%/}/chat/completions}"
POOL="${POOL:-data/insight2_vlrb/pool.jsonl}"
MANIFEST="${MANIFEST:?Set MANIFEST to a JSON manifest with items[].uid}"
OUT="${OUT:?Set OUT to a new output JSON path}"
INSIGHTS="${INSIGHTS:-1}"
LIMIT="${LIMIT:-1}"
WORKERS="${WORKERS:-1}"

EXTRA=()
if [ "$LIMIT" != "0" ]; then
  EXTRA+=(--limit "$LIMIT")
fi

echo "[api] model=$MODEL endpoint=$ENDPOINT manifest=$MANIFEST limit=$LIMIT"
"$PY" scripts/pipeline/run_pipeline.py \
  --model "$MODEL" \
  --endpoint "$ENDPOINT" \
  --pool "$POOL" \
  --manifest "$MANIFEST" \
  --out "$OUT" \
  --insights "$INSIGHTS" \
  --item-workers "$WORKERS" \
  "${EXTRA[@]}"
echo ALL_DONE
