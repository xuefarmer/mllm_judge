#!/usr/bin/env bash
# Compare text extractors with the frozen Flash run, without sending images or reviews.
set -eu
cd "$(dirname "$0")"
case "${1:-}" in
  ""|--run) ;;
  *) echo 'Usage: bash i1_v4_transfer16_pro.sh [--run]' >&2; exit 2 ;;
esac
test "$#" -le 1
python3 i1_hy_transfer16.py
export I1_ENDPOINT='https://api.deepseek.com/v1/chat/completions'
export I1_MODEL='deepseek-v4-pro'
p=runs/dsflash_v4_transfer16
exec python3 i1_hy.py --version extract --items "$p/items.jsonl" --count 16 \
    --prompts "$p/prompts.json" --out "$p/results_pro" "$@"
