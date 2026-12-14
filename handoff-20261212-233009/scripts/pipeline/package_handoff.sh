#!/usr/bin/env bash
set -euo pipefail

root="$(cd "$(dirname "$0")/../.." && pwd)"
files=(
  HANDOFF.md
  .env.example
  scripts/pipeline/package_handoff.sh
  scripts/pipeline/run_pipeline.py
  scripts/pipeline/run_pipeline_api.sh
  scripts/pipeline/run_pipeline.sh
  scripts/pipeline/replay_insight1_case.py
  scripts/pipeline/schema.py
  scripts/pipeline/insight1_visual.py
  scripts/pipeline/insight2_reasoning.py
  scripts/pipeline/insight3_checklist.py
  scripts/pipeline/validate_insights.py
  scripts/pipeline/calibrate_insight1_threshold.py
  scripts/pipeline/screen_baseline.py
  scripts/pipeline/diagnose_ceiling.py
  scripts/hyjev_qwen8b/extract_instruction_v2.py
  scripts/hyjev_qwen8b/neutral_q_common.py
  scripts/insight2/run_anchored_summary.py
  scripts/insight2/run_order_review10.py
  scripts/insight2/run_triplet_pilot.py
  scripts/insight2/backward_common.py
  scripts/insight2/calc_tool.py
  scripts/insight2/build_pool.py
  scripts/insight2/screen.py
  scripts/insight2/mine_extra.py
  scripts/insight2/build_reasoning_set.py
)

for path in "${files[@]}"; do
  if [[ ! -f "$root/$path" || -L "$root/$path" ]]; then
    printf 'Missing regular handoff file: %s\n' "$path" >&2
    exit 1
  fi
done

if [[ $# -eq 1 && "$1" == --list ]]; then
  printf '%s\n' "${files[@]}"
  exit 0
fi
if [[ $# -ne 1 || "$1" != *.tar.gz ]]; then
  printf 'Usage: bash %s --list | OUTPUT.tar.gz\n' "$0" >&2
  exit 2
fi
if [[ -e "$1" || -L "$1" || ! -d "$(dirname "$1")" ]]; then
  printf 'Choose a new archive path in an existing directory: %s\n' "$1" >&2
  exit 2
fi
COPYFILE_DISABLE=1 tar -czf "$1" -C "$root" -- "${files[@]}"
printf 'Handoff archive: %s\n' "$1"
