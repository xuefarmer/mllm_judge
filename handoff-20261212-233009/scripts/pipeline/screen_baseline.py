#!/usr/bin/env python3
"""Run the plain baseline judge on every pool item in both orders and keep the items
the baseline gets wrong in at least one order. The output manifest is the evaluation
set for the insights comparison (an item the baseline always gets right cannot show
whether attached records help)."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from run_pipeline import ORDERS, order_layout, run_judge
from schema import ROOT, clean_question, default_api_endpoint, default_api_model, require_vision, save_json

DEFAULT_POOL = ROOT / "data/insight2_vlrb/reasoning_pool.jsonl"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool", type=Path, default=DEFAULT_POOL)
    parser.add_argument("--out", type=Path, default=ROOT / "results/pipeline/baseline_screen_qwen3vlplus.json")
    parser.add_argument("--manifest-out", type=Path, default=ROOT / "data/insight2_vlrb/reasoning_baseline_hard.json")
    parser.add_argument("--endpoint", default=default_api_endpoint())
    parser.add_argument("--model", default=default_api_model())
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()

    require_vision(args.endpoint, args.model)
    items = [json.loads(line) for line in args.pool.read_text(encoding="utf-8").splitlines() if line.strip()]
    report = json.loads(args.out.read_text(encoding="utf-8")) if args.out.exists() else {
        "meta": {"model": args.model, "pool": str(args.pool)}, "cases": {}}
    if report["meta"]["model"] != args.model:
        parser.error("Existing screen used another model; use another --out.")

    jobs = []
    for item in items:
        case = report["cases"].setdefault(item["uid"], {})
        for order in ORDERS:
            if order not in case:
                jobs.append((item, order))

    def one(item, order):
        a, b, expected = order_layout(item, order)
        return run_judge(args.endpoint, args.model, clean_question(item["prompt_text"]), a, b,
                         item["image_paths"], expected, order)

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(one, item, order): (item["uid"], order) for item, order in jobs}
        for n, fut in enumerate(as_completed(futures), start=1):
            uid, order = futures[fut]
            try:
                row = fut.result()
            except Exception as exc:  # noqa: BLE001 - keep screening other items
                print(f"[{n}/{len(jobs)}] {uid} {order} ERROR {exc}", flush=True)
                continue
            row.pop("raw_text", None)
            report["cases"][uid][order] = row
            save_json(args.out, report)
            print(f"[{n}/{len(jobs)}] {uid} {order} pick={row['pick']} correct={row['correct']}", flush=True)

    hard = []
    for uid, case in report["cases"].items():
        if all(o in case for o in ORDERS) and not all(case[o]["correct"] for o in ORDERS):
            hard.append({"uid": uid, "baseline": {o: case[o]["correct"] for o in ORDERS}})
    done = sum(all(o in c for o in ORDERS) for c in report["cases"].values())
    save_json(args.manifest_out, {
        "description": "Items the plain baseline judge gets wrong in at least one order.",
        "source": str(args.pool), "model": args.model, "screened": done, "items": hard,
    })
    print(f"screened {done} items, hard {len(hard)} -> {args.manifest_out}")


if __name__ == "__main__":
    main()
