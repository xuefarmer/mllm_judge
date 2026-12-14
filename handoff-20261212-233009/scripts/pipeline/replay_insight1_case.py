#!/usr/bin/env python3
"""Replay one saved I1 reading without re-running extraction or blind reading."""

import argparse
import json
import re
from pathlib import Path

from insight1_visual import contradiction, explicit_abstain
from run_pipeline import ORDERS, order_layout, run_judge
from schema import clean_question, image_file, save_json, squash


def load_replay(pool_path, trace_path, uid, side, qid):
    with pool_path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                item = json.loads(line)
                if item["uid"] == uid:
                    break
        else:
            raise ValueError(f"UID not in pool: {uid}")
    saved = json.loads(trace_path.read_text(encoding="utf-8"))
    case = saved["cases"][uid]
    if case.get("insight") == "1":
        trace = case[side]["trace"]
    else:
        trace = case["candidates"][side]["insight1"]
    reading = next((r for r in trace["readings"] if r["qid"] == qid), None)
    if reading is None:
        raise ValueError(f"No I1 reading for {uid}/{side}/{qid}")
    return item, trace, reading, saved.get("meta", {}).get("model")


def candidate_quote(candidate, claim):
    claim = squash(claim)
    if claim:
        pattern = r"\s+".join(re.escape(word) for word in claim.split())
        match = re.search(pattern, squash(candidate), flags=re.IGNORECASE)
        if match:
            return match.group(0)
    raise ValueError("Saved claim does not match a candidate substring (ignoring case and whitespace)")


def visual_record(reading, answer):
    return {
        "source": "insight1",
        "kind": "visual_conflict",
        "qid": reading["qid"],
        "question": reading["question_zh"],
        "claim": reading["claim"],
        "claim_verbatim": True,
        "reading": answer,
        "mean_logprob": None,
    }


def judge_condition(args, item, record=None):
    results = {}
    for order in args.order:
        a, b, expected = order_layout(item, order)
        side_a = "gold" if order == "gold_first" else "wrong"
        rec_a = [record] if record and args.side == side_a else []
        rec_b = [record] if record and args.side != side_a else []
        results[order] = run_judge(
            args.endpoint, args.model, clean_question(item["prompt_text"]), a, b,
            item["image_paths"], expected, order, rec_a, rec_b,
        )
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pool", type=Path, required=True)
    p.add_argument("--trace", type=Path, required=True)
    p.add_argument("--uid", required=True)
    p.add_argument("--qid", required=True)
    p.add_argument("--side", choices=("gold", "wrong"), required=True)
    p.add_argument("--order", choices=ORDERS, action="append", help="Default: both orders")
    p.add_argument("--oracle-answer", help="Optional manually verified visual answer; only for diagnosis")
    p.add_argument("--run", action="store_true", help="Make model calls; default is a read-only preview")
    p.add_argument("--endpoint")
    p.add_argument("--model")
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    args.order = tuple(dict.fromkeys(args.order or ORDERS))
    if args.run and not (args.endpoint and args.model and args.out):
        p.error("--run requires --endpoint, --model and --out")
    if args.out and args.out.exists():
        p.error("Output already exists; choose a new --out")
    if args.run and args.out.with_suffix(args.out.suffix + ".tmp").exists():
        p.error("Temporary output already exists; choose a new --out")

    try:
        item, trace, reading, source_model = load_replay(args.pool, args.trace, args.uid, args.side, args.qid)
        candidate = item["gold_response" if args.side == "gold" else "other_wrong_response"]
        claim = candidate_quote(candidate, reading["claim"])
        if not squash(reading["question_zh"]):
            raise ValueError("Replay requires a nonempty question")
        if not squash(reading["answer"]) or explicit_abstain(reading["answer"]):
            raise ValueError("Cannot inject an empty or explicitly abstained saved reading")
        if args.oracle_answer is not None and (not squash(args.oracle_answer) or explicit_abstain(args.oracle_answer)):
            raise ValueError("Oracle answer must be a definite, manually verified visual fact")
        if not item["image_paths"]:
            raise ValueError("I1 replay requires at least one image")
        for path in item["image_paths"]:
            image_file(path)
    except (KeyError, ValueError, OSError) as exc:
        p.error(str(exc))

    report = {
        "uid": args.uid,
        "side": args.side,
        "orders": args.order,
        "source_trace": str(args.trace),
        "source_model": source_model,
        "pool": str(args.pool),
        "replay_model": args.model,
        "saved_blind": trace.get("blind"),
        "saved_reading": reading,
        "candidate_quote": claim,
        "oracle_answer": args.oracle_answer,
        "diagnostic_only": True,
    }
    if not args.run:
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return

    report["judges"] = {"baseline": judge_condition(args, item)}
    save_json(args.out, report)
    label = contradiction(args.endpoint, args.model, reading["question_zh"], reading["claim"], reading["answer"])
    report["replayed_contradiction"] = label
    matched_reading = {**reading, "claim": claim}
    if label == "contradictory":
        report["judges"]["saved_reading"] = judge_condition(args, item, visual_record(matched_reading, reading["answer"]))
    save_json(args.out, report)
    if args.oracle_answer is not None:
        report["judges"]["oracle"] = judge_condition(args, item, visual_record(matched_reading, args.oracle_answer))
        save_json(args.out, report)
    print(f"{args.uid}/{args.qid}: contradiction={label}; conditions={','.join(report['judges'])}; out={args.out}")


if __name__ == "__main__":
    main()
