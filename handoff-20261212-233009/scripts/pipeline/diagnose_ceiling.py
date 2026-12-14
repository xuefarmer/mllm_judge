#!/usr/bin/env python3
"""Ceiling diagnosis: does the judge use a perfect record at all?

Judge-only conditions, both orders, no insight generation:
- baseline:      original pairwise prompt.
- oracle:        the wrong answer gets one record in the current I2 format, quoting the
                 human-annotated first error with the annotation as Rebuttal.
- oracle_noisy:  oracle record plus the records a real run attached to the correct answer
                 (results/pipeline/all63_3insights_qwen3vlplus.json), i.e. both sides flagged.

If oracle barely beats baseline, the bottleneck is the judge's use of records, not insight
quality. If oracle helps but oracle_noisy does not, false flags on correct answers cancel it.
"""

from __future__ import annotations

import argparse
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from run_pipeline import (JUDGE_MAX_TOKENS, ORDERS, RECORDS_HEADER, judge_messages, load_items,
                          order_layout, parse_pick)
from schema import ROOT, call_chat, clean_question, clip, require_vision, save_json

CONDITIONS = ("baseline", "oracle", "oracle_noisy")
LOCK = threading.Lock()


def oracle_line(label, ann):
    return f"- {label}｜Claim「{clip(ann['first_error'])}」｜Rebuttal: {ann['diagnosis']}"


def real_line(label, rec):
    if rec["kind"] == "visual_conflict":
        return f"- {label}｜读图：原文「{clip(rec.get('claim') or '')}」；只看图回答「{rec['question']}」得到：{rec['reading']}"
    return (f"- {label}｜第 {rec.get('step')} 句 Claim「{clip(rec.get('claim') or '')}」｜"
            f"Qualifier: {rec.get('qualifier') or '-'}｜Rebuttal: {rec.get('rebuttal') or '-'}｜"
            f"Backing: {rec.get('backing') or '-'}")


def records_text(cond, order, ann, gold_recs):
    wrong_label = "Assistant B" if order == "gold_first" else "Assistant A"
    gold_label = "Assistant A" if order == "gold_first" else "Assistant B"
    lines = []
    if cond == "oracle_noisy":
        lines += [real_line(gold_label, r) for r in gold_recs]
    lines.append(oracle_line(wrong_label, ann))
    lines.sort(key=lambda s: s.split("｜", 1)[0])
    return RECORDS_HEADER + "\n" + "\n".join(lines)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, default=ROOT / "data/insight2_vlrb/reasoning_all63.json")
    p.add_argument("--pool", type=Path, default=ROOT / "data/insight2_vlrb/reasoning_pool.jsonl")
    p.add_argument("--annotations", type=Path, default=ROOT / "data/insight2_vlrb/error_annotations.jsonl")
    p.add_argument("--real", type=Path, default=ROOT / "results/pipeline/all63_3insights_qwen3vlplus.json")
    p.add_argument("--endpoint", default="http://127.0.0.1:8081/v1/chat/completions")
    p.add_argument("--model", default=str(ROOT / "models/Qwen3-VL-8B-Instruct-mlx-8bit"))
    p.add_argument("--conditions", default=",".join(CONDITIONS))
    p.add_argument("--out", type=Path, default=ROOT / "results/pipeline/ceiling_local8b.json")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--limit", type=int, default=0)
    args = p.parse_args()

    conds = [c for c in args.conditions.split(",") if c]
    items = load_items(args.pool, args.manifest, limit=args.limit)
    ann = {r["uid"]: r for r in (json.loads(l) for l in args.annotations.read_text().splitlines() if l.strip())}
    real = json.loads(args.real.read_text())["cases"] if args.real.exists() else {}
    require_vision(args.endpoint, args.model)

    report = json.loads(args.out.read_text()) if args.out.exists() else {"meta": {"model": args.model}, "cases": {}}
    jobs = []
    for it in items:
        uid = it["uid"]
        case = report["cases"].setdefault(uid, {})
        gold_recs = ((real.get(uid) or {}).get("candidates", {}).get("gold", {}) or {}).get("records") or []
        case["n_gold_noise"] = len(gold_recs)
        for cond in conds:
            for order in ORDERS:
                if f"{cond}/{order}" in case:
                    continue
                extra = None if cond == "baseline" else records_text(cond, order, ann[uid], gold_recs)
                jobs.append((it, uid, cond, order, extra))
    print(f"{len(jobs)} judge calls", flush=True)

    def work(it, uid, cond, order, extra):
        a, b, expected = order_layout(it, order)
        msgs = judge_messages(clean_question(it["prompt_text"]), a, b, it["image_paths"])
        if extra:
            msgs[0]["content"][0]["text"] += "\n\n" + extra
        resp = call_chat(args.endpoint, args.model, msgs, max_tokens=JUDGE_MAX_TOKENS, timeout=900)
        pick = parse_pick(resp["text"])
        return {"pick": pick, "correct": pick == expected, "finish_reason": resp.get("finish_reason"),
                "raw_text": resp["text"]}

    t0 = time.time()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = {pool.submit(work, *j): j for j in jobs}
        for n, f in enumerate(as_completed(futs), 1):
            it, uid, cond, order, _ = futs[f]
            try:
                r = f.result()
            except Exception as exc:  # noqa: BLE001
                print(uid, cond, order, "ERROR", repr(exc), flush=True)
                continue
            with LOCK:
                report["cases"][uid][f"{cond}/{order}"] = {k: r[k] for k in ("pick", "correct", "finish_reason", "raw_text")}
                save_json(args.out, report)
            print(f"[{n}/{len(jobs)} {time.time()-t0:.0f}s] {uid} {cond}/{order} correct={r['correct']}", flush=True)

    summary = {}
    for cond in conds:
        rows = [c.get(f"{cond}/{o}") for c in report["cases"].values() for o in ORDERS]
        rows = [r for r in rows if r]
        summary[cond] = {"correct": sum(r["correct"] for r in rows), "n": len(rows)}
    print("summary:", json.dumps(summary))


if __name__ == "__main__":
    main()
