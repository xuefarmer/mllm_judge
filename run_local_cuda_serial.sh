#!/usr/bin/env bash
# Serial local runner for the reproducible I1/I2 experiments.
# Uses physical GPU 6 and 7 one task at a time (round-robin), never both GPUs
# in the same process. Every stage is resumable; rerun the same command after
# an interruption.
#
# Stages:
#   1. I1 local evidence on VLRB-100:
#        prepare -> extract-local V2 -> probe features ->
#        joint judge arms -> logprob arm -> historical_joint summary
#   2. I1 new-protocol short-answer reader features on the local 4,427 set:
#        i1_probe_collect per dataset -> threshold-free signal summary
#   3. I2 old four-arm reproduction on VLRB-100 (can skip with SKIP_I2_REPRO=1)
#   4. Optional I1 key/irrelevant mechanism, only if reviewed_facts and
#      excluded_pair_ids already exist (i1_tonight.py)
#
# Not run here because they need new annotation or a new experiment runner:
#   - generating independent reviewed_facts / first-error labels
#   - I2 candidate-level 2x2 experiment
#   - I2 Toulmin-1000 step-level proxy runner
#   - HY evidence (requires saved HY output or a working HY key)

set -uo pipefail

ROOT="${ROOT:-/media/data6/xuejj/mllm-judge-insight}"
EVAL_DIR="$ROOT/insight2_eval"
PY="${PY:-/media/data2/xuejj/anaconda3/envs/qwen3/bin/python}"
MODEL="${MODEL:-/media/data6/xuejj/Qwen3-VL-4B-Thinking}"
VLRB="${VLRB:-/media/data6/xuejj/mllm_as_a_judge/data/VL-RewardBench/data/test-00000-of-00001.parquet}"
DATA_ROOT="${DATA_ROOT:-/media/data6/xuejj/mllm_as_a_judge/data}"
MMRB_DIR="${MMRB_DIR:-$DATA_ROOT/MMRB2/reasoning}"
VALID_DIR="${VALID_DIR:-/media/data6/xuejj/mllm_as_a_judge/validation/set}"
GPU_A="${GPU_A:-0}"
GPU_B="${GPU_B:-2}"
GPUS=("$GPU_A" "$GPU_B")
I1_MAX_PIXELS="${I1_MAX_PIXELS:-1310720}"
SHORTQA_MAX_PIXELS="${SHORTQA_MAX_PIXELS:-401408}"
LOG_DIR="${LOG_DIR:-$ROOT/logs/local_pipeline}"
MASTER_LOG="$LOG_DIR/master.log"
TASK_NO=0

mkdir -p "$LOG_DIR" "$ROOT/i1_runs" "$ROOT/judge_runs"
export PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTHON_BIN="$PY"

log() {
    echo "[$(date '+%F %T')] $*" | tee -a "$MASTER_LOG"
}

# i1_vlrb_pilot.extract-local checks this exact DEFAULT_MODEL path.
if [[ ! -e /media/data6/xuejj/models/Qwen3-VL-4B-Thinking ]]; then
    mkdir -p /media/data6/xuejj/models
    ln -sfn "$MODEL" /media/data6/xuejj/models/Qwen3-VL-4B-Thinking
fi

cd "$EVAL_DIR" || exit 1

run_cpu() {
    local name="$1"
    shift
    local log_file="$LOG_DIR/${name}.log"
    log "START $name (cpu)"
    "$@" >>"$log_file" 2>&1
    local rc=$?
    if [[ $rc -eq 0 ]]; then
        log "DONE  $name"
    else
        log "FAILED $name rc=$rc; see $log_file"
    fi
    return $rc
}

# Commands are invoked with --device cuda:0 / --gpu 0 after masking the
# physical card with CUDA_VISIBLE_DEVICES. Retry once on the other card.
run_gpu() {
    local name="$1"
    shift
    local log_file="$LOG_DIR/${name}.log"
    local idx=$((TASK_NO % 2))
    TASK_NO=$((TASK_NO + 1))
    local gpu="${GPUS[$idx]}"
    local rc=0
    local attempt
    log "START $name (physical GPU $gpu)"
    for attempt in 1 2; do
        echo "--- attempt $attempt on physical GPU $gpu ---" >>"$log_file"
        CUDA_VISIBLE_DEVICES="$gpu" "$@" >>"$log_file" 2>&1
        rc=$?
        if [[ $rc -eq 0 ]]; then
            break
        fi
        echo "attempt $attempt failed rc=$rc" >>"$log_file"
        if [[ $attempt -eq 1 ]]; then
            idx=$((TASK_NO % 2))
            TASK_NO=$((TASK_NO + 1))
            gpu="${GPUS[$idx]}"
            sleep 15
        fi
    done
    if [[ $rc -eq 0 ]]; then
        log "DONE  $name"
    else
        log "FAILED $name rc=$rc; see $log_file"
    fi
    return $rc
}

# ============================================================================
# 1. I1 local evidence on VLRB-100 (rebuild of i1_joint100-style artifacts)
# ============================================================================
RUN_I1="$ROOT/i1_runs/i1_joint100_rebuild"
I1_SUMMARY_DIR="$ROOT/judge_runs/i1_local"

if [[ ! -f "$RUN_I1/samples.jsonl" ]]; then
    run_cpu i1_01_prepare \
        "$PY" "$EVAL_DIR/i1_vlrb_pilot.py" prepare \
        --run-dir "$RUN_I1" --parquet "$VLRB" --limit 100 --seed 42 \
        || exit 1
else
    log "SKIP  i1_01_prepare (samples.jsonl already exists)"
fi

run_gpu i1_02_extract_local \
    "$PY" "$EVAL_DIR/i1_vlrb_pilot.py" extract-local \
    --run-dir "$RUN_I1" --parquet "$VLRB" --model "$MODEL" \
    --device cuda:0 --limit 100 --skip-reference-pool --version v2 \
    || exit 1

run_cpu i1_03_probe_manifest \
    "$PY" "$EVAL_DIR/i1_joint_eval.py" \
    --run-dir "$RUN_I1" --parquet "$VLRB" --manifest-only \
    || exit 1

run_gpu i1_04_probe_collect \
    "$PY" "$EVAL_DIR/i1_probe_collect.py" \
    --manifest "$RUN_I1/joint_probe_manifest.jsonl" \
    --image-root "$RUN_I1" \
    --run-dir "$RUN_I1/joint_probe" \
    --model "$MODEL" --device cuda:0 \
    --max-pixels "$I1_MAX_PIXELS" \
    || exit 1

run_gpu i1_05_joint_judge \
    "$PY" "$EVAL_DIR/i1_joint_eval.py" \
    --run-dir "$RUN_I1" --parquet "$VLRB" \
    --probe-dir "$RUN_I1/joint_probe" \
    --model "$MODEL" --device cuda:0 \
    --max-pixels "$I1_MAX_PIXELS" \
    || exit 1

run_gpu i1_06_logprob_arm \
    "$PY" "$EVAL_DIR/i1_logprob_arm.py" \
    --run-dir "$RUN_I1" --parquet "$VLRB" \
    --probe-dir "$RUN_I1/joint_probe" \
    --model "$MODEL" --device cuda:0 \
    || exit 1

# Paired bootstrap summary using the same analysis function as i1_tonight.py.
if [[ -f "$RUN_I1/i1_joint_judgments.jsonl" && -f "$RUN_I1/i1_joint_judgments_logprob.jsonl" ]]; then
    mkdir -p "$I1_SUMMARY_DIR"
    run_cpu i1_07_summary \
        env EVAL_DIR="$EVAL_DIR" "$PY" - \
        "$RUN_I1" "$I1_SUMMARY_DIR/joint_summary.json" <<'PY'
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, os.environ["EVAL_DIR"])
from i1_vlrb_pilot import read_jsonl
from i1_tonight_analysis import historical_joint

run_dir = Path(sys.argv[1])
out_path = Path(sys.argv[2])
joint = {r["sample_id"]: r for r in read_jsonl(run_dir / "i1_joint_judgments.jsonl")}
logprob = {r["sample_id"]: r for r in read_jsonl(run_dir / "i1_joint_judgments_logprob.jsonl")}
summary = historical_joint(joint, logprob, 20216)
out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
print(json.dumps(summary, ensure_ascii=False, indent=2))
PY
else
    log "SKIP  i1_07_summary (joint judgments missing)"
fi

# ============================================================================
# 2. I1 new-protocol short-answer reader features on all 4,427 short QA items
# ============================================================================
SHORTQA_MANIFEST_DIR="$ROOT/i1_runs/shortqa_manifests"
SHORTQA_RUN="$ROOT/i1_runs/shortqa_probe"
mkdir -p "$SHORTQA_MANIFEST_DIR" "$SHORTQA_RUN"

run_cpu shortqa_00_manifests \
    env SRC_DIR="$VALID_DIR" OUT_DIR="$SHORTQA_MANIFEST_DIR" \
    "$PY" - <<'PY'
import collections
import json
import os
from pathlib import Path

src = Path(os.environ["SRC_DIR"]) / "manifest.jsonl"
out_dir = Path(os.environ["OUT_DIR"])
groups = collections.defaultdict(list)
with src.open(encoding="utf-8") as f:
    for line in f:
        if not line.strip():
            continue
        r = json.loads(line)
        row = {
            "sample_id": r["item_id"],
            "question": r["question"],
            "image": r["image_path"],
            "gold": r["gold_answers"],
            "source": r["dataset"],
            "image_sha256": r["image_sha1"],
        }
        groups[r["dataset"]].append(row)
for ds, rows in sorted(groups.items()):
    path = out_dir / f"{ds}.jsonl"
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(ds, len(rows), path)
PY
[[ $? -eq 0 ]] || exit 1

for ds in countbench cvbench daquar docvqa; do
    run_gpu "shortqa_probe_${ds}" \
        "$PY" "$EVAL_DIR/i1_probe_collect.py" \
        --manifest "$SHORTQA_MANIFEST_DIR/${ds}.jsonl" \
        --image-root "$VALID_DIR" \
        --run-dir "$SHORTQA_RUN" \
        --model "$MODEL" --device cuda:0 \
        --max-pixels "$SHORTQA_MAX_PIXELS" --max-new-tokens 32 \
        || exit 1
done

if [[ -f "$SHORTQA_RUN/probe_features.jsonl" ]]; then
    run_cpu shortqa_05_summary \
        "$PY" - "$SHORTQA_RUN/probe_features.jsonl" "$SHORTQA_RUN/summary.json" <<'PY'
import json
import sys
from collections import defaultdict
from pathlib import Path

features_path = Path(sys.argv[1])
out_path = Path(sys.argv[2])
rows = [json.loads(l) for l in features_path.open(encoding="utf-8") if l.strip()]
signals = ("first_answer_top2_margin", "answer_mean_logprob",
           "prefill_selectivity", "prefill_image_share")


def auroc(y, s):
    pairs = sorted(zip(s, y))
    n = len(pairs)
    n1 = sum(y)
    if n == 0 or n1 == 0 or n1 == n:
        return None
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and pairs[j + 1][0] == pairs[i][0]:
            j += 1
        avg = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[k] = avg
        i = j + 1
    s1 = sum(ranks[k] for k in range(n) if pairs[k][1])
    return float((s1 - n1 * (n1 + 1) / 2.0) / (n1 * (n - n1)))


def risk_coverage(y, s, coverages=(0.5, 0.8, 0.9)):
    order = sorted(range(len(y)), key=lambda i: -s[i])
    out = {}
    for c in coverages:
        k = max(1, round(c * len(y)))
        out[f"{c:.2f}"] = float(sum(y[i] for i in order[:k]) / k)
    return out


def summarize(items):
    out = {"n": len(items), "accuracy": (sum(x["y"] for x in items) / len(items)) if items else None,
           "signals": {}}
    for key in signals:
        vals = [(x[key], x["y"]) for x in items if x.get(key) is not None]
        if not vals:
            continue
        y = [v[1] for v in vals]
        s = [v[0] for v in vals]
        out["signals"][key] = {
            "n": len(vals),
            "auroc": auroc(y, s),
            "risk_coverage": risk_coverage(y, s),
        }
    return out


usable = []
for r in rows:
    if r.get("reader_status") != "answered" or r.get("y_exact") is None:
        continue
    item = {"source": r.get("source") or "unknown", "y": float(r["y_exact"])}
    if all(r.get(k) is not None for k in signals):
        item.update({k: float(r[k]) for k in signals})
    usable.append(item)

by_source = defaultdict(list)
for item in usable:
    by_source[item["source"]].append(item)
report = {
    "features": len(rows),
    "usable_answered_with_gold": len(usable),
    "overall": summarize(usable),
    "by_source": {k: summarize(v) for k, v in sorted(by_source.items())},
}
# Equal-weight mean AUROC across sources.
for key in signals:
    vals = [report["by_source"][src]["signals"].get(key, {}).get("auroc")
            for src in report["by_source"]]
    vals = [v for v in vals if v is not None]
    report.setdefault("equal_weight_auroc", {})[key] = sum(vals) / len(vals) if vals else None
out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
print(json.dumps(report, ensure_ascii=False, indent=2))
PY
else
    log "SKIP  shortqa_05_summary (probe_features.jsonl missing)"
fi

# ============================================================================
# 3. I2 old four-arm reproduction on VLRB-100
# ============================================================================
if [[ "${SKIP_I2_REPRO:-0}" != "1" ]]; then
    run_gpu i2_01_four_arm_repro \
        "$PY" "$EVAL_DIR/direct_judge_eval.py" \
        --benchmark vlrb \
        --ids-file "$ROOT/judge_runs/vlrb_i2_struct100_manifest.jsonl" \
        --modes think,i2_toulmin_struct,i2_flat_ctrl,i2_shuffled_ctrl \
        --data-root "$DATA_ROOT" --model "$MODEL" --device cuda:0 \
        --max-new-tokens 1536 --think-budget 1536 \
        --answer-max-new-tokens 96 --swap-half \
        --output "$ROOT/judge_runs/vlrb_i2_struct100_repro.jsonl" \
        || exit 1
else
    log "SKIP  i2_01_four_arm_repro (SKIP_I2_REPRO=1)"
fi

# ============================================================================
# 4. Optional I1 key/irrelevant mechanism, if annotations are present
# ============================================================================
REVIEWED_FACTS="${REVIEWED_FACTS:-$ROOT/data/i1_tonight_reviewed_facts.jsonl}"
EXCLUDED_IDS="${EXCLUDED_PAIR_IDS:-$ROOT/data/excluded_pair_ids.txt}"
if [[ -f "$REVIEWED_FACTS" && -f "$EXCLUDED_IDS" ]]; then
    run_gpu i1_08_mechanism \
        bash "$EVAL_DIR/run_i1_tonight.sh" \
        --run-dir "$RUN_I1" \
        --out-dir "$ROOT/judge_runs/i1_tonight_local" \
        --vlrb-parquet "$VLRB" \
        --mmrb2-reasoning "$MMRB_DIR" \
        --reviewed-facts "$REVIEWED_FACTS" \
        --excluded-pair-ids "$EXCLUDED_IDS" \
        --model "$MODEL" --device cuda:0 --require-mechanism \
        || exit 1
else
    log "SKIP  i1_08_mechanism (need $REVIEWED_FACTS and $EXCLUDED_IDS)"
fi

log "ALL SERIAL STAGES FINISHED (or skipped as logged above)."
