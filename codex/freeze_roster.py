#!/usr/bin/env python3
"""Freeze a stratified 200-item I1 roster, excluding previously exposed IDs."""
import argparse
import importlib.util
import json
import random
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("subset", ROOT / "insight2_eval/sample_judge_subset.py")
subset = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(subset)


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def seen_ids():
    seen = set()
    paths = [ROOT / "judge_runs/subset_v0.jsonl", ROOT / "judge_runs/subset_i1_scope.jsonl",
             ROOT / "judge_runs/subset_pilot500.jsonl", ROOT / "judge_runs/subset_smoke20.jsonl",
             ROOT / "i1_runs/scope100/samples.jsonl", ROOT / "i1_runs/i1_joint100_rebuild/samples.jsonl"]
    for path in paths:
        if path.exists():
            for row in read_jsonl(path):
                seen.add(row.get("item_id", row.get("sample_id", "")))
    return seen


def sample(rows, n, seed, excluded):
    eligible = [(i, r) for i, r in enumerate(rows) if r["item_id"] not in excluded]
    if len(eligible) < n:
        raise ValueError(f"Only {len(eligible)} unseen items for requested {n}")
    # Preserve each loader's source strata via the existing proportional sampler.
    local = [r for _, r in eligible]
    ids = subset.sample_groups(list(range(len(local))), [r["stratum"] for r in local], n, seed)
    return [local[i] for i in ids]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=ROOT / "codex/roster_i1_200.jsonl")
    ap.add_argument("--seed", type=int, default=20261217)
    ap.add_argument("--data-root", type=Path, default=subset.DATA_ROOT)
    args = ap.parse_args()
    if args.out.exists():
        ap.error(f"Refusing to overwrite roster: {args.out}")
    subset.DATA_ROOT = args.data_root
    excluded = seen_ids()
    sets = [
        sample(subset.load_vlrb_rows(), 50, args.seed, excluded),
        sample(subset.load_mllm_rows(), 50, args.seed + 1, excluded),
        sample([r for r in subset.load_mmrb2_rows() if r["config"] == "reasoning"], 50, args.seed + 2, excluded),
    ]
    mc = [r for r in subset.load_multicrit_rows() if r["split"] == "open_ended"]
    mr = [r for r in subset.load_multicrit_rows() if r["split"] == "reasoning"]
    sets.append(sample(mc, 25, args.seed + 3, excluded) + sample(mr, 25, args.seed + 4, excluded))
    rows = [r for group in sets for r in group]
    if len({r["item_id"] for r in rows}) != 200:
        raise ValueError("Roster IDs are not unique")
    rows.sort(key=lambda r: (r["benchmark"], r["stratum"], r["item_id"]))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    print(json.dumps({"out": str(args.out), "seed": args.seed, "items": len(rows),
        "by_benchmark": dict(Counter(r["benchmark"] for r in rows)),
        "multicrit_by_split": dict(Counter(r["split"] for r in rows if r["benchmark"] == "multicrit")),
        "excluded_prior_ids": len(excluded)}, indent=2))


if __name__ == "__main__":
    main()
