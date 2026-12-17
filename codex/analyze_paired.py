#!/usr/bin/env python3
"""Analyze arm/order judge outputs with item-level paired bootstrap."""
import argparse
import json
import random
from collections import defaultdict
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("predictions", type=Path, help="JSONL: item_id, arm, order, gold, pred")
    p.add_argument("--seed", type=int, default=9173)
    p.add_argument("--bootstrap", type=int, default=10000)
    a = p.parse_args()
    data = defaultdict(lambda: defaultdict(list))
    for n, line in enumerate(a.predictions.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        r = json.loads(line)
        for k in ("item_id", "arm", "order", "gold", "pred"):
            if k not in r:
                raise ValueError(f"line {n}: missing {k}")
        if r["order"] not in ("AB", "BA"):
            raise ValueError(f"line {n}: order must be AB or BA")
        data[r["item_id"]][r["arm"]].append(r)
    if not data:
        raise ValueError("No rows")
    arms = sorted({arm for item in data.values() for arm in item})
    items = {}
    for iid, per_arm in data.items():
        items[iid] = {}
        for arm, rs in per_arm.items():
            if len(rs) != 2 or {r["order"] for r in rs} != {"AB", "BA"}:
                raise ValueError(f"{iid}/{arm}: expected one AB and one BA row")
            if len({r["gold"] for r in rs}) != 1:
                raise ValueError(f"{iid}/{arm}: inconsistent gold")
            # An item-arm score is the mean over the two counterbalanced orders.
            items[iid][arm] = sum(r["pred"] == r["gold"] for r in rs) / 2
    complete = [i for i in items if all(a in items[i] for a in arms)]
    if len(complete) != len(items):
        raise ValueError("Arms have different item coverage; report/fix missingness before comparison")
    rng = random.Random(a.seed)
    out = {"items": len(complete), "arms": {}, "paired": {}}
    for arm in arms:
        out["arms"][arm] = {"accuracy_order_averaged": sum(items[i][arm] for i in complete)/len(complete),
                            "correct_order_trials": sum(items[i][arm]*2 for i in complete),
                            "trials": 2*len(complete)}
    for ref in arms:
        for arm in arms:
            if arm == ref:
                continue
            diffs = [items[i][arm]-items[i][ref] for i in complete]
            draws = []
            for _ in range(a.bootstrap):
                draws.append(sum(diffs[rng.randrange(len(diffs))] for _ in diffs)/len(diffs))
            sorted_draws = sorted(draws)
            base_correct = {i: items[i][ref] for i in complete}
            rescued = harmed = 0
            for i in complete:
                # Strict rescue/harm requires both order predictions to switch correctly/incorrectly.
                rr = {r["order"]: r for r in data[i][arm]}
                br = {r["order"]: r for r in data[i][ref]}
                for order in ("AB", "BA"):
                    rescued += br[order]["pred"] != br[order]["gold"] and rr[order]["pred"] == rr[order]["gold"]
                    harmed += br[order]["pred"] == br[order]["gold"] and rr[order]["pred"] != rr[order]["gold"]
            out["paired"][f"{arm} - {ref}"] = {"mean_difference": sum(diffs)/len(diffs),
                "bootstrap_95ci": [sorted_draws[int(.025*a.bootstrap)], sorted_draws[min(a.bootstrap-1,int(.975*a.bootstrap))]],
                "rescued_order_trials": rescued, "harmed_order_trials": harmed}
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
