#!/usr/bin/env python3
"""Pairwise judge with Insight 1/2/3 material attached after the original answers.

The judge text is the MRB pairwise prompt with the question, image and both original
answers, unchanged. Attached once afterwards:
- Insight 3: the checklist written from the question text only, as is; the judge applies it.
- Insight 1: confident blind image readings that answer the same question differently
  from the answer's own statement.
- Insight 2: Toulmin Qualifier/Rebuttal/Backing for root steps reviewed as error, merged
  with the calculator result when that step's written equality clearly differs.

Every item is judged in both orders (gold first, wrong first). Insights are computed once
per answer and only their position label changes between orders.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from insight1_visual import run_insight1, threshold_for
from insight2_reasoning import run_insight2
from insight3_checklist import build_checklist
from schema import (
    ROOT,
    call_chat,
    clean_question,
    default_api_endpoint,
    default_api_model,
    image_file,
    render_records,
    require_vision,
    resolve_image,
    save_json,
)

SAVE_LOCK = threading.Lock()
JUDGE_MAX_TOKENS = 12000
ORDERS = ("gold_first", "wrong_first")
CONDITIONS = ("baseline", "insights")

DEFAULT_POOL = ROOT / "data/insight2_vlrb/reasoning_pool.jsonl"
DEFAULT_MANIFEST = ROOT / "data/insight2_vlrb/reasoning_baseline_hard.json"
DEFAULT_OUT = ROOT / "results/pipeline/hard_3insights_qwen3vlplus.json"

MRB_PAIRWISE_JUDGE_PROMPT = """Please act as an impartial judge and evaluate the quality of the responses provided by two AI assistants to the user question displayed below. You should choose the assistant that follows the user's instructions and answers the user's question better. Your evaluation should consider factors such as the helpfulness, relevance, accuracy, depth, creativity, and level of detail of their responses. Begin your evaluation by comparing the two responses and provide a short explanation. Avoid any position biases and ensure that the order in which the responses were presented does not influence your decision. Do not allow the length of the responses to influence your evaluation. Do not favor certain names of the assistants. Be as objective as possible. After providing your explanation, output your final verdict by strictly following this format: "[[A]]" if assistant A is better, "[[B]]" if assistant B is better.

[User Question]
{question}

[The Start of Assistant A's Answer]
{answer_a}
[The End of Assistant A's Answer]

[The Start of Assistant B's Answer]
{answer_b}
[The End of Assistant B's Answer]"""

CHECKLIST_HEADER = (
    "[Minimum requirements checklist - written from the question text only]\n"
    "Check each answer against these requirements yourself."
)

RECORDS_HEADER = (
    "[Reasoning evaluation records - evaluations, not verdicts]\n"
    "Each answer was evaluated separately. For every reasoning step: Qualifier = how strongly "
    "its premises and stated link support the claim, Rebuttal = a concrete failing condition "
    "('-' if none seen), Backing = whether the stated link itself is supported. 计算 lines give "
    "a calculator value where the written equality differs. 读图 lines give a blind image "
    "reading that answers the same question differently from the quoted sentence. Weigh these "
    "evaluations against the answers and image yourself."
)


def parse_insights(spec):
    spec = (spec or "1,2,3").strip().lower()
    if spec in ("", "none", "0", "baseline"):
        return ()
    parts = tuple(sorted({p.strip() for p in spec.split(",") if p.strip()}))
    invalid = [p for p in parts if p not in ("1", "2", "3")]
    if invalid:
        raise argparse.ArgumentTypeError(f"Unknown insight id(s): {invalid}; choose from 1,2,3 or none")
    return parts


def parse_pick(text):
    matches = list(re.finditer(r"\[\[\s*([AB])\s*\]\]", text or ""))
    return matches[-1].group(1).upper() if matches else None


def file_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def order_layout(item, order):
    """(answer_a, answer_b, expected_pick) for one presentation order."""
    if order == "gold_first":
        return item["gold_response"], item["other_wrong_response"], "A"
    return item["other_wrong_response"], item["gold_response"], "B"


def judge_messages(question, answer_a, answer_b, image_paths, records_a=None, records_b=None,
                   checklist=None):
    text = MRB_PAIRWISE_JUDGE_PROMPT.format(question=question, answer_a=answer_a, answer_b=answer_b)
    if checklist:
        text += "\n\n" + CHECKLIST_HEADER + "\n" + "\n".join(
            f"{i}. {item}" for i, item in enumerate(checklist, start=1)
        )
    if records_a or records_b:
        text += "\n\n" + RECORDS_HEADER + "\n" + render_records(records_a or [], records_b or [])
    content = [{"type": "text", "text": text}]
    for path in image_paths:
        content.append({"type": "image_url", "image_url": {"url": resolve_image(path)}})
    return [{"role": "user", "content": content}]


def load_items(pool_path, manifest_path, limit=0):
    pool = {
        row["uid"]: row
        for row in (json.loads(line) for line in Path(pool_path).read_text(encoding="utf-8").splitlines() if line.strip())
    }
    uids = [row["uid"] for row in json.loads(Path(manifest_path).read_text(encoding="utf-8"))["items"]]
    if limit > 0:
        uids = uids[:limit]
    missing = [uid for uid in uids if uid not in pool]
    if missing:
        raise ValueError("Missing pool items: " + ", ".join(missing))
    return [pool[uid] for uid in uids]


def _safe_save(out, report):
    with SAVE_LOCK:
        save_json(out, report)


def candidate_records(cand, enabled):
    records = []
    for key in ("1", "2"):
        if key in enabled:
            records.extend((cand.get(f"insight{key}") or {}).get("records") or [])
    return records


def run_judge(endpoint, model, question, answer_a, answer_b, image_paths, expected, order,
              records_a=None, records_b=None, checklist=None):
    resp = call_chat(
        endpoint,
        model,
        judge_messages(question, answer_a, answer_b, image_paths, records_a, records_b, checklist),
        max_tokens=JUDGE_MAX_TOKENS,
    )
    pick = parse_pick(resp["text"])
    return {
        "order": order,
        "expected_pick": expected,
        "pick": pick,
        "correct": pick == expected,
        "parse_failed": pick is None,
        "finish_reason": resp.get("finish_reason"),
        "n_records": len(records_a or []) + len(records_b or []),
        "n_checklist": len(checklist or []),
        "raw_text": resp["text"],
    }


def process_item(args, enabled, compare, item, report):
    uid = item["uid"]
    question = clean_question(item["prompt_text"])
    image_paths = item["image_paths"]
    with SAVE_LOCK:
        case = report["cases"].setdefault(uid, {"uid": uid, "candidates": {}, "judges": {}})
    t0 = time.time()

    if "3" in enabled and "checklist" not in case:
        cl = build_checklist(args.endpoint, args.model, question)
        case["checklist"] = cl["checklist"]
        case["checklist_dropped"] = cl["dropped"]
        _safe_save(args.out, report)

    jobs = []
    for chain, field in (("gold", "gold_response"), ("wrong", "other_wrong_response")):
        cand = case["candidates"].setdefault(chain, {})
        if "1" in enabled and "insight1" not in cand:
            jobs.append((cand, "insight1", lambda a=item[field]: run_insight1(
                args.endpoint, args.model, question, a, image_paths)))
        if "2" in enabled and "insight2" not in cand:
            jobs.append((cand, "insight2", lambda a=item[field]: run_insight2(
                args.endpoint, args.model, question, a, image_paths)))
    if jobs:
        with ThreadPoolExecutor(max_workers=len(jobs)) as pool:
            futures = {pool.submit(fn): (cand, name) for cand, name, fn in jobs}
            for fut in as_completed(futures):
                cand, name = futures[fut]
                cand[name] = fut.result()
                _safe_save(args.out, report)
    for chain in ("gold", "wrong"):
        cand = case["candidates"][chain]
        cand["records"] = candidate_records(cand, enabled)

    rec_gold = case["candidates"]["gold"]["records"]
    rec_wrong = case["candidates"]["wrong"]["records"]
    checklist = case.get("checklist") if "3" in enabled else None
    attached = bool(rec_gold or rec_wrong or checklist)

    judge_jobs = []
    for order in ORDERS:
        slot = case["judges"].setdefault(order, {})
        a, b, expected = order_layout(item, order)
        rec_a, rec_b = (rec_gold, rec_wrong) if order == "gold_first" else (rec_wrong, rec_gold)
        if (compare or not enabled or not attached) and "baseline" not in slot:
            judge_jobs.append((slot, "baseline", (a, b, expected, order)))
        if enabled and attached and "insights" not in slot:
            judge_jobs.append((slot, "insights", (a, b, expected, order, rec_a, rec_b, checklist)))
    if judge_jobs:
        with ThreadPoolExecutor(max_workers=len(judge_jobs)) as pool:
            futures = {
                pool.submit(run_judge, args.endpoint, args.model, question, extra[0], extra[1],
                            image_paths, *extra[2:]): (slot, name)
                for slot, name, extra in judge_jobs
            }
            for fut in as_completed(futures):
                slot, name = futures[fut]
                slot[name] = fut.result()
                _safe_save(args.out, report)
    if enabled and not attached:
        for order in ORDERS:
            slot = case["judges"][order]
            slot.setdefault("insights", {**slot["baseline"], "reused_baseline": True})
        _safe_save(args.out, report)

    marks = " ".join(
        f"{order}:" + "/".join(
            f"{c[0]}={'Y' if case['judges'][order][c]['correct'] else 'N'}"
            for c in CONDITIONS if c in case["judges"][order]
        )
        for order in ORDERS
    )
    print(f"{uid} records gold={len(rec_gold)} wrong={len(rec_wrong)} | {marks} | {time.time() - t0:.0f}s",
          flush=True)


def accuracy_counts(report):
    out = {}
    cases = [c for c in report["cases"].values() if all(o in c.get("judges", {}) for o in ORDERS)]
    for name in CONDITIONS:
        rows = [(c["judges"][o].get(name), o) for c in cases for o in ORDERS]
        rows = [(r, o) for r, o in rows if r]
        if not rows:
            continue
        per_order = {o: sum(r["correct"] for r, oo in rows if oo == o) for o in ORDERS}
        both = sum(all(c["judges"][o][name]["correct"] for o in ORDERS) for c in cases
                   if all(name in c["judges"][o] for o in ORDERS))
        out[name] = {
            "correct": sum(r["correct"] for r, _ in rows),
            "n_judgments": len(rows),
            "per_order": per_order,
            "items_correct_both_orders": both,
            "n_items": len(cases),
            "parse_failed": sum(bool(r.get("parse_failed")) for r, _ in rows),
            "truncated": sum(r.get("finish_reason") == "length" for r, _ in rows),
            "reused_baseline": sum(bool(r.get("reused_baseline")) for r, _ in rows),
        }
    if all(name in out for name in CONDITIONS):
        flips = {"fixed": 0, "broken": 0}
        for c in cases:
            for o in ORDERS:
                b, i = c["judges"][o]["baseline"]["correct"], c["judges"][o]["insights"]["correct"]
                flips["fixed"] += (not b) and i
                flips["broken"] += b and (not i)
        out["flips"] = flips
    return out


def render_report_txt(report):
    meta = report["meta"]
    lines = [f"3-insight pipeline | model={meta['model']} | insights={meta['insights'] or ['baseline']}",
             json.dumps(accuracy_counts(report), ensure_ascii=False)]
    for uid, case in report["cases"].items():
        lines.extend(("", f"=== {uid} ==="))
        if case.get("checklist") is not None:
            lines.append("  [checklist] " + " | ".join(case["checklist"]))
            for d in case.get("checklist_dropped") or []:
                lines.append(f"  [checklist dropped: numbers not in question {d['numbers']}] {d['item']}")
        for chain in ("gold", "wrong"):
            recs = (case["candidates"].get(chain) or {}).get("records") or []
            lines.append(f"  [{chain} records: {len(recs)}]")
            if recs:
                body = render_records(recs, []).replace("Assistant A", chain)
                lines.append("    " + body.replace("\n", "\n    "))
        for order in ORDERS:
            for name, j in (case.get("judges", {}).get(order) or {}).items():
                lines.append(
                    f"  [{order}/{name}] expected={j['expected_pick']} pick={j['pick']} correct={j['correct']} "
                    f"finish={j.get('finish_reason')}" + (" (reused baseline)" if j.get("reused_baseline") else "")
                )
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool", type=Path, default=DEFAULT_POOL)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--endpoint", default=default_api_endpoint())
    parser.add_argument("--model", default=default_api_model())
    parser.add_argument("--insights", type=parse_insights, default=("1", "2", "3"),
                        help="Subset of 1,2,3 or 'none' for baseline only")
    parser.add_argument("--compare", action=argparse.BooleanOptionalAction, default=True,
                        help="Also run the baseline judge (default on)")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--item-workers", type=int, default=3, help="Items processed concurrently")
    parser.add_argument("--dry", action="store_true")
    args = parser.parse_args()

    items = load_items(args.pool, args.manifest, limit=args.limit)
    enabled = set(args.insights)
    compare = bool(args.compare and enabled)
    if args.dry:
        print(f"items: {len(items)} | insights: {sorted(enabled) or ['baseline']} | compare: {compare}")
        for item in items:
            if not item["image_paths"]:
                parser.error(f"No images for {item['uid']}")
            try:
                for path in item["image_paths"]:
                    image_file(path)
            except FileNotFoundError as exc:
                parser.error(f"{item['uid']}: {exc}")
            print(" ", item["uid"], "images:", len(item["image_paths"]))
        return
    require_vision(args.endpoint, args.model)

    modules = {
        name: file_sha(ROOT / path)
        for name, path in {
            "run_pipeline": "scripts/pipeline/run_pipeline.py",
            "schema": "scripts/pipeline/schema.py",
            "insight1_visual": "scripts/pipeline/insight1_visual.py",
            "insight2_reasoning": "scripts/pipeline/insight2_reasoning.py",
            "insight3_checklist": "scripts/pipeline/insight3_checklist.py",
            "anchored_summary": "scripts/insight2/run_anchored_summary.py",
            "order_review10": "scripts/insight2/run_order_review10.py",
            "calc_tool": "scripts/insight2/calc_tool.py",
            "extract_instruction_v2": "scripts/hyjev_qwen8b/extract_instruction_v2.py",
            "neutral_q_common": "scripts/hyjev_qwen8b/neutral_q_common.py",
        }.items()
    }
    meta = {
        "model": args.model,
        "insights": list(args.insights),
        "compare": compare,
        "orders": list(ORDERS),
        "judge_max_tokens": JUDGE_MAX_TOKENS,
        "insight1_mean_logprob_threshold": threshold_for(args.model),
        "manifest": str(args.manifest),
        "manifest_sha256": file_sha(args.manifest),
        "pool_sha256": file_sha(args.pool),
        "modules": modules,
    }
    report = json.loads(args.out.read_text(encoding="utf-8")) if args.out.exists() else {"meta": meta, "cases": {}}
    if report["meta"] != meta:
        parser.error("Existing output uses different meta; use another --out.")

    with ThreadPoolExecutor(max_workers=max(1, args.item_workers)) as pool:
        futures = {pool.submit(process_item, args, enabled, compare, item, report): item["uid"] for item in items}
        for fut in as_completed(futures):
            try:
                fut.result()
            except Exception as exc:  # noqa: BLE001 - one failing item should not stop the run
                print(f"{futures[fut]} ERROR {exc!r}", flush=True)

    txt_path = args.out.with_suffix(".txt")
    txt_path.write_text(render_report_txt(report), encoding="utf-8")
    print("summary:", json.dumps(accuracy_counts(report)))
    print(f"DONE | txt: {txt_path}")


if __name__ == "__main__":
    main()
