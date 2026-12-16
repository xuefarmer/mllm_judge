#!/usr/bin/env python3
"""Independent diagnostic: do logits/attention/hidden signals predict reader errors?

No Judge and no model training. Optionally labels local reader answers against
independent HY answers to the same neutral questions, then reports AUROC and
risk-coverage for each signal, overall and per source.
"""

import argparse
import json
import math
import os
import statistics
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from i1_hy_evidence import HY_ANSWER_SYSTEM
from i1_vlrb_pilot import hy_json, normalize, read_jsonl, write_row

SIGNALS = ("answer_mean_logprob", "first_answer_top2_margin",
           "prefill_selectivity", "prefill_image_share")


def hidden_consistency(array):
    x = array.astype(np.float64)
    x /= np.linalg.norm(x, axis=1, keepdims=True) + 1e-12
    return float(np.mean(np.sum(x[:-1] * x[1:], axis=1)))


def collect_labels(args):
    key = os.environ.get("HY4_API_KEY")
    if not key:
        raise ValueError("Set HY4_API_KEY in the environment")
    manifest = {r["sample_id"]: r for r in read_jsonl(args.run_dir / args.manifest)}
    rows = read_jsonl(args.run_dir / args.features)
    path = args.run_dir / "hy_probe_labels.jsonl"
    prior = read_jsonl(path) if path.exists() else []
    done = {r["sample_id"] for r in prior}
    pending = [r for r in rows if r["sample_id"] not in done]
    if args.limit:
        pending = pending[:args.limit]

    def label(row):
        meta = manifest[row["sample_id"]]
        ref = hy_json(key, HY_ANSWER_SYSTEM, {"question": row["question"]},
                      args.image_root / meta["image"], max_tokens=512)
        answer = ref.get("answer")
        if not isinstance(answer, str):
            raise ValueError("Invalid HY reference answer")
        return {"sample_id": row["sample_id"], "reference": answer.strip(),
                "visible_evidence": ref.get("visible_evidence", ""),
                "label_source": "hy4"}

    failures = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool, path.open("a", encoding="utf-8") as out:
        futures = {pool.submit(label, row): row["sample_id"] for row in pending}
        for i, future in enumerate(futures, 1):
            try:
                write_row(out, future.result())
            except Exception as exc:
                failures.append((futures[future], type(exc).__name__))
            if i % 50 == 0 or i == len(futures):
                print(f"{i}/{len(futures)} labeled; failures {len(failures)}", flush=True)
    print(json.dumps({"labeled": len(pending), "failures": failures[:10]}, ensure_ascii=False))
    if failures:
        raise SystemExit(1)


def report(args):
    rows = {r["sample_id"]: r for r in read_jsonl(args.run_dir / args.features)}
    labels = {r["sample_id"]: r for r in read_jsonl(args.run_dir / "hy_probe_labels.jsonl")}
    manifest = {r["sample_id"]: r for r in read_jsonl(args.run_dir / args.manifest)}
    data, dropped = [], Counter()
    for sid, row in rows.items():
        if row["reader_status"] != "answered" or sid not in labels:
            dropped[row["reader_status"] if row["reader_status"] != "answered" else "unlabeled"] += 1
            continue
        ref = normalize(labels[sid]["reference"])
        if ref in {"unknown", "uncertain", "", "cannot tell"}:
            dropped["unscorable_reference"] += 1
            continue
        correct = float(normalize(row["answer"]) == ref)
        values = {k: row.get(k) for k in SIGNALS}
        if any(v is None or not math.isfinite(v) for v in values.values()):
            dropped["missing_signal"] += 1
            continue
        values["hidden_consistency"] = hidden_consistency(np.load(args.run_dir / args.hidden_root / row["hidden_path"]))
        data.append({"source": manifest[sid].get("source"), "y": correct, "signals": values})
    out = {"n": len(data), "positive": sum(d["y"] for d in data), "dropped": dropped,
           "sources": Counter(d["source"] for d in data), "overall": {}, "by_source": {}}

    def metrics(items):
        y = np.array([d["y"] for d in items])
        if len(y) < 5 or len(set(y)) < 2:
            return None
        result = {}
        for name in (*SIGNALS, "hidden_consistency"):
            s = np.array([d["signals"][name] for d in items])
            if np.std(s) == 0:
                continue
            order = np.argsort(-s)
            coverage = {str(q): float(y[order[:max(1, round(q * len(y)))]].mean())
                        for q in (0.5, 0.7, 0.9)}
            result[name] = {"auroc": float(roc_auc_score(y, s)), "risk_coverage": coverage}
        result["base_rate"] = float(y.mean())
        return result

    out["overall"] = metrics(data)
    groups = defaultdict(list)
    for d in data:
        groups[d["source"]].append(d)
    for source, items in sorted(groups.items(), key=lambda kv: str(kv[0])):
        out["by_source"][str(source)] = metrics(items)
    if out["overall"]:
        ranked = sorted(((v["auroc"], k) for k, v in out["overall"].items()
                         if isinstance(v, dict)), reverse=True)
        out["best_signal"] = ranked[0][1] if ranked else None
    print(json.dumps(out, indent=2, allow_nan=False))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--features", default="joint_probe/probe_features.jsonl")
    ap.add_argument("--hidden-root", default="joint_probe")
    ap.add_argument("--manifest", default="joint_probe_manifest.jsonl")
    ap.add_argument("--image-root", type=Path)
    ap.add_argument("--collect-labels", action="store_true")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()
    args.image_root = args.image_root or args.run_dir
    if args.collect_labels:
        collect_labels(args)
    else:
        report(args)


if __name__ == "__main__":
    main()
