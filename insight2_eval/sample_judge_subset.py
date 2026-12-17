#!/usr/bin/env python3
"""Build a stratified evaluation subset for the four pairwise judge benchmarks.

Defaults:
  VLRB            300
  MLLM pair       300
  MLLM score      200
  MLLM batch      100
  MMRB2           100 per config (400 total)
  Multi-Crit      200 open_ended + 100 reasoning (300 total)

Outputs one JSONL manifest with item_id / benchmark / stratum / split.
Use it with direct_judge_eval.py --ids-file <manifest>.
"""
import argparse
import glob
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path

DATA_ROOT = Path("/media/data6/xuejj/mllm_as_a_judge/data")


def allocate(sizes, total_n):
    """Proportional allocation with largest remainders, without replacement."""
    names = sorted(sizes)
    pop = sum(sizes.values())
    if total_n >= pop:
        return {k: sizes[k] for k in names}
    if total_n <= 0:
        return {k: 0 for k in names}
    raw = {k: total_n * sizes[k] / pop for k in names}
    quota = {k: int(math.floor(raw[k])) for k in names}
    rem = total_n - sum(quota.values())
    order = sorted(names, key=lambda k: (raw[k] - quota[k], sizes[k]),
                   reverse=True)
    for k in order[:rem]:
        quota[k] += 1
    # never exceed stratum size
    for k in names:
        quota[k] = min(quota[k], sizes[k])
    return quota


def sample_groups(groups, strata, total_n, seed):
    sizes = Counter(strata[i] for i in groups)
    quota = allocate(dict(sizes), total_n)
    rng = random.Random(seed)
    picked = []
    for st in sorted(sizes):
        k = quota.get(st, 0)
        if k <= 0:
            continue
        idxs = [i for i in groups if strata[i] == st]
        picked.extend(rng.sample(idxs, k))
    return picked


def vlrb_stratum(qs):
    s = (qs or "").strip()
    if s == "POVID_preference_data_for_VLLMs":
        return "POVID"
    if s == "wildvision-battle":
        return "wildvision"
    if s.lower() == "coco":
        return "COCO"
    if s.lower() == "vqav2":
        return "VQAv2"
    if s == "OK-VQA":
        return "OK-VQA"
    if s in ("LCS-558K", "GQA", "TextVQA", "OCR-VQA"):
        return s
    if not s:
        return "unknown"
    return "other"


def load_vlrb_rows():
    import pandas as pd
    p = DATA_ROOT / "VL-RewardBench/data/test-00000-of-00001.parquet"
    df = pd.read_parquet(p, columns=["id", "query_source"])
    rows = []
    for row_idx, (_, r) in enumerate(df.iterrows()):
        rows.append({
            "item_id": "vlrb:%s:%d" % (r["id"], row_idx),
            "benchmark": "vlrb",
            "stratum": vlrb_stratum(r.get("query_source")),
            "split": "test",
        })
    return rows


def load_mllm_rows():
    p = DATA_ROOT / "MLLM-as-a-Judge/Benchmark/pair.jsonl"
    raw = []
    for line_idx, line in enumerate(open(p, encoding="utf-8")):
        if not line.strip():
            continue
        r = json.loads(line)
        r["_line_idx"] = line_idx
        raw.append(r)
    counts = Counter(str(r.get("original_dataset") or "unknown")
                     for r in raw)
    top = {k for k, _ in counts.most_common(10)}
    rows = []
    for r in raw:
        ds = str(r.get("original_dataset") or "unknown")
        rows.append({
            "item_id": "mllm_pair:%s:%d" % (
                r.get("pair_id", r["id"]), r["_line_idx"]),
            "benchmark": "mllm_pair",
            "stratum": ds if ds in top else "other",
            "split": "pair",
        })
    return rows


def _load_mllm_simple(fn, benchmark, split, id_fn):
    p = DATA_ROOT / "MLLM-as-a-Judge/Benchmark" / fn
    raw = []
    for line_idx, line in enumerate(open(p, encoding="utf-8")):
        if not line.strip():
            continue
        r = json.loads(line)
        r["_line_idx"] = line_idx
        raw.append(r)
    counts = Counter(str(r.get("original_dataset") or "unknown")
                     for r in raw)
    top = {k for k, _ in counts.most_common(10)}
    rows = []
    for r in raw:
        ds = str(r.get("original_dataset") or "unknown")
        rows.append({
            "item_id": "%s:%s:%d" % (
                benchmark, id_fn(r), r["_line_idx"]),
            "benchmark": benchmark,
            "stratum": ds if ds in top else "other",
            "split": split,
        })
    return rows


def load_mllm_score_rows():
    return _load_mllm_simple(
        "score.jsonl", "mllm_score", "score",
        lambda r: r.get("score_id", r.get("id", r["_line_idx"])))


def load_mllm_batch_rows():
    return _load_mllm_simple(
        "batch.jsonl", "mllm_batch", "batch",
        lambda r: r.get("id", r["_line_idx"]))


def load_mmrb2_rows():
    import pandas as pd
    rows = []
    for cfg in ("edit", "interleaved", "reasoning", "t2i"):
        for fp in sorted(glob.glob(str(
                DATA_ROOT / "MMRB2" / cfg / "test-*.parquet"))):
            df = pd.read_parquet(fp, columns=["pair_id", "prompt_source"])
            for _, r in df.iterrows():
                rows.append({
                    "item_id": "mmrb2:%s:%s" % (cfg, r["pair_id"]),
                    "benchmark": "mmrb2",
                    "config": cfg,
                    "stratum": "%s|%s" % (
                        cfg, r.get("prompt_source") or "unknown"),
                    "split": cfg,
                })
    return rows


def load_multicrit_rows():
    rows = []
    for split, fn in (
        ("open_ended", "multi-crit-openEnded-flatten.jsonl"),
        ("reasoning", "multi-crit-reasoning-flatten.jsonl"),
    ):
        p = DATA_ROOT / "Multi-Crit/files" / fn
        for line in open(p, encoding="utf-8"):
            if not line.strip():
                continue
            r = json.loads(line)
            rows.append({
                "item_id": "multicrit:%s:%s" % (split, r["question_id"]),
                "benchmark": "multicrit",
                "stratum": "%s|%s" % (
                    split, r.get("criterion") or "unknown"),
                "split": split,
            })
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="../judge_runs/subset_v0.jsonl")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--vlrb", type=int, default=300)
    ap.add_argument("--mllm-pair", type=int, default=300)
    ap.add_argument("--mllm-score", type=int, default=200)
    ap.add_argument("--mllm-batch", type=int, default=100)
    ap.add_argument("--mmrb2-per-config", type=int, default=100)
    ap.add_argument("--mmrb2-configs", default="edit,interleaved,reasoning,t2i")
    ap.add_argument("--multicrit-open", type=int, default=200)
    ap.add_argument("--multicrit-reasoning", type=int, default=100)
    args = ap.parse_args()

    out = []
    # VLRB
    rows = load_vlrb_rows()
    idx = list(range(len(rows)))
    picked = sample_groups(idx, [r["stratum"] for r in rows],
                           args.vlrb, args.seed)
    for i in picked:
        out.append(rows[i])
    # MLLM pair / score / batch
    for loader, n, off in (
        (load_mllm_rows, args.mllm_pair, 1),
        (load_mllm_score_rows, args.mllm_score, 11),
        (load_mllm_batch_rows, args.mllm_batch, 21),
    ):
        rows = loader()
        idx = list(range(len(rows)))
        picked = sample_groups(idx, [r["stratum"] for r in rows],
                               n, args.seed + off)
        for i in picked:
            out.append(rows[i])
    # MMRB2: sample per config
    rows = load_mmrb2_rows()
    cfgs = [c.strip() for c in args.mmrb2_configs.split(",") if c.strip()]
    for cfg in cfgs:
        sub = [r for r in rows if r["config"] == cfg]
        idx = list(range(len(sub)))
        picked = sample_groups(idx, [r["stratum"] for r in sub],
                               args.mmrb2_per_config, args.seed + 2)
        for i in picked:
            out.append(sub[i])
    # Multi-Crit: sample per split
    rows = load_multicrit_rows()
    for split, n in (("open_ended", args.multicrit_open),
                     ("reasoning", args.multicrit_reasoning)):
        sub = [r for r in rows if r["split"] == split]
        idx = list(range(len(sub)))
        picked = sample_groups(idx, [r["stratum"] for r in sub],
                               n, args.seed + 3)
        for i in picked:
            out.append(sub[i])

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    by_b = Counter(r["benchmark"] for r in out)
    print("wrote", out_path, "n", len(out), dict(by_b))
    for b in ("vlrb", "mllm_pair", "mllm_score", "mllm_batch",
              "mmrb2", "multicrit"):
        sub = [r for r in out if r["benchmark"] == b]
        if not sub:
            continue
        print("\n##", b, len(sub))
        print(" ", dict(Counter(r["stratum"] for r in sub).most_common()))


if __name__ == "__main__":
    main()
