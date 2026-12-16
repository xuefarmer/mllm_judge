#!/usr/bin/env python3
"""Evaluate I1 linear probes against logits/attention baselines.

Splits are image-disjoint. All metrics are computed on the test split; the
validation split only selects the layer and L2 strength. Use --labels to supply
independent answer-correctness labels (sample_id + verdict), never model scores.
"""

import argparse
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.preprocessing import StandardScaler


def read_jsonl(path):
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def ece(prob, y, bins=10):
    if len(y) == 0:
        return None
    edges = np.linspace(0, 1, bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        idx = (prob >= lo) & (prob < hi if hi < 1 else prob <= hi)
        if idx.any():
            total += idx.sum() / len(y) * abs(prob[idx].mean() - y[idx].mean())
    return float(total)


def risk_coverage(prob, y, coverages=(0.5, 0.7, 0.9)):
    order = np.argsort(-prob)
    return {str(c): {"n": max(1, round(c * len(y))),
                     "accuracy": float(y[order[:max(1, round(c * len(y)))]].mean())}
            for c in coverages if len(y)}


def split(rows, seed):
    groups = defaultdict(list)
    for r in rows:
        key = r.get("image_sha256") or r["sample_id"]
        groups[key].append(r)
    keys = sorted(groups, key=lambda k: hashlib.sha256(k.encode()).hexdigest())
    rng = np.random.RandomState(seed)
    rng.shuffle(keys)
    n = len(keys)
    a, b = max(1, round(0.6 * n)), max(2, round(0.8 * n))
    b = min(b, n - 1) if n > 2 else n
    out = [[] for _ in range(3)]
    for i, key in enumerate(keys):
        out[0 if i < a else 1 if i < b else 2].extend(groups[key])
    return out


def fit(X, y, train, val, c_grid):
    scaler = StandardScaler().fit(X[train])
    best = None
    for c in c_grid:
        clf = LogisticRegression(C=c, max_iter=4000, class_weight="balanced")
        clf.fit(scaler.transform(X[train]), y[train])
        p = clf.predict_proba(scaler.transform(X[val]))[:, 1] if len(val) else None
        score = roc_auc_score(y[val], p) if p is not None and len(set(y[val])) > 1 else 0.5
        if best is None or score > best[0]:
            best = (score, c, clf, scaler)
    return best


def metrics(clf, scaler, X, y, idx):
    p = clf.predict_proba(scaler.transform(X[idx]))[:, 1]
    yy = y[idx]
    return {"n": len(idx), "auroc": float(roc_auc_score(yy, p)) if len(set(yy)) > 1 else None,
            "brier": float(brier_score_loss(yy, p)), "ece": ece(p, yy),
            "risk_coverage": risk_coverage(p, yy)}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--features", type=Path, required=True)
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--labels", type=Path,
                    help="JSONL with sample_id and verdict (correct/incorrect)")
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--min-train", type=int, default=20)
    args = ap.parse_args()
    rows = read_jsonl(args.features)
    labels = {}
    if args.labels:
        labels = {r["sample_id"]: r["verdict"] for r in read_jsonl(args.labels)}
    usable = []
    for r in rows:
        if r["reader_status"] != "answered":
            continue
        if args.labels:
            verdict = labels.get(r["sample_id"])
            if verdict not in {"correct", "incorrect"}:
                continue
            y = 1.0 if verdict == "correct" else 0.0
        else:
            y = r.get("y_exact")
        if y is None or r.get("first_answer_top2_margin") is None or r.get("answer_mean_logprob") is None:
            continue
        usable.append((r, float(y)))
    hidden = []
    for r, _ in usable:
        array = np.load(args.run_dir / r["hidden_path"])
        hidden.append(array.astype(np.float32))
    y = np.array([label for _, label in usable])
    H = np.stack(hidden)
    cfg = usable[0][0]["config"]
    layer_ids = cfg["hidden_layers"]
    signals = np.array([
        [r["first_answer_top2_margin"], r["answer_mean_logprob"],
         math.log(r["prefill_selectivity"]), r["prefill_image_share"]]
        for r, _ in usable], dtype=np.float32)
    parts = split([r for r, _ in usable], args.seed)
    lookup = {r["sample_id"]: i for i, (r, _) in enumerate(usable)}
    sets = {name: np.array([lookup[r["sample_id"]] for r in part], dtype=int)
            for name, part in zip(("train", "val", "test"), parts)}
    train, val, test = sets["train"], sets["val"], sets["test"]
    report = {"n_usable": len(usable), "n_positive": int(y.sum()),
              "splits": {k: len(v) for k, v in sets.items()},
              "sources": Counter(r.get("source") for r, _ in usable),
              "hidden_shape": list(H.shape), "layers": layer_ids}
    if len(train) < args.min_train or len(set(y[train])) < 2 or len(set(y[test])) < 2:
        report["status"] = "insufficient_labels_for_probe_decision"
        print(json.dumps(report, indent=2))
        return
    groups = {"logits_only": signals[:, :2], "attention_only": signals[:, 2:],
              "logits_attention": signals}
    c_grid = (1e-4, 1e-3, 1e-2, 1e-1, 1.0)
    for name, X in {**groups, **{f"hidden_layer_{layer_ids[j]}": H[:, j, :]
                                 for j in range(H.shape[1])}}.items():
        _, c, clf, scaler = fit(X, y, train, val, c_grid)
        report[name] = {"C": c, "val_auroc": float(fit(X, y, train, val, c_grid)[0]),
                        "test": metrics(clf, scaler, X, y, test)}
    best_layer = max((k for k in report if k.startswith("hidden_layer_")),
                     key=lambda k: report[k]["val_auroc"])
    j = int(best_layer.rsplit("_", 1)[1])
    X = np.hstack((H[:, layer_ids.index(j), :], signals))
    _, c, clf, scaler = fit(X, y, train, val, c_grid)
    report["best_layer"] = j
    report["probe_plus_signals"] = {"C": c, "test": metrics(clf, scaler, X, y, test)}
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
