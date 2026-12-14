#!/usr/bin/env python3
"""Calibrate the Insight 1 mean_logprob threshold for an API model.

Uses the 20-item visual-answer gold (results/formal/auto_questions_20/visual_answer_gold):
1. one batched blind read per item through insight1_visual.blind_read_batch, so the
   confidence is measured exactly as in the pipeline (answer-string span only);
2. each answer labeled against the human gold with the label definitions of
   evaluate_reading_factual_accuracy.INSTRUCTION (one answer per call);
3. threshold sweep. Selection follows judge_filtered_readings: the strictest threshold
   that still keeps at least 80% of correct readings.
"""

import argparse
import json
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from insight1_visual import blind_read_batch, explicit_abstain
from schema import ROOT, call_chat, default_api_endpoint, default_api_model, require_vision, save_json

GOLD = ROOT / "results/formal/auto_questions_20/visual_answer_gold/annotations.json"
RETAIN_CORRECT = 0.8
LABELS = ("correct", "partial", "wrong", "abstain", "incomplete")

LABEL_INSTRUCTION = """给定一个问题和人工事实参考答案，评价一份模型回答与参考答案的一致程度。不要猜测图片内容，以提供的人工参考答案为准。

标签：
- correct：核心答案、数值、对象、集合或位置关系与参考答案一致；同义表达、合理详略差异也算正确。数值在提供容差内算正确。
- partial：答对一部分，但遗漏或增加了影响完整性的对象、集合成员、属性或限定；没有直接给出与参考答案完全相反的核心值。
- wrong：核心数值、对象、集合、位置或是否结论与参考答案不相容。
- abstain：明确表示不确定、无法判断或未回答。若参考答案就是“不确定”，此情况应判 correct。
- incomplete：回答明显截断或为空，无法评价。

只输出 JSON：{"label":"correct|partial|wrong|abstain|incomplete"}"""

LABEL_SCHEMA = {
    "type": "object",
    "properties": {"label": {"type": "string", "enum": list(LABELS)}},
    "required": ["label"],
    "additionalProperties": False,
}


def label_answer(endpoint, model, entry, answer):
    extras = []
    if entry.get("acceptable_answers"):
        extras.append("可接受答案：" + " / ".join(entry["acceptable_answers"]))
    if entry.get("numeric_tolerance") is not None:
        extras.append(f"数值绝对容差：{entry['numeric_tolerance']}（与答案同单位）")
    text = (LABEL_INSTRUCTION + "\n\n[问题]\n" + entry["question"] + "\n\n[人工事实参考答案]\n"
            + (entry["gold_answer"] or "(无可用金标)") + ("\n" + "\n".join(extras) if extras else "")
            + "\n\n[回答]\n" + answer)
    resp = call_chat(endpoint, model, [{"role": "user", "content": text}], schema=LABEL_SCHEMA,
                     schema_name="reading_label", max_tokens=32)
    try:
        return json.loads(resp["text"])["label"]
    except (json.JSONDecodeError, KeyError):
        match = re.search(r"correct|partial|wrong|abstain|incomplete", resp["text"] or "")
        return match.group(0) if match else "incomplete"


def sweep(rows):
    usable = [r for r in rows if r["status"] == "answerable" and not explicit_abstain(r["answer"])
              and r["mean_logprob"] is not None]
    n_correct = sum(r["label"] == "correct" for r in usable)
    n_wrong = sum(r["label"] == "wrong" for r in usable)
    table = []
    for t in sorted({round(r["mean_logprob"], 4) for r in usable} | {-0.1, -0.05, -0.2, -0.3, -0.5}):
        kept = [r for r in usable if r["mean_logprob"] >= t]
        table.append({
            "threshold": t,
            "kept": len(kept),
            "correct_retention": sum(r["label"] == "correct" for r in kept) / n_correct if n_correct else None,
            "wrong_rejection": 1 - sum(r["label"] == "wrong" for r in kept) / n_wrong if n_wrong else None,
            "wrong_share_kept": sum(r["label"] == "wrong" for r in kept) / len(kept) if kept else None,
        })
    eligible = [row for row in table if row["correct_retention"] is not None
                and row["correct_retention"] >= RETAIN_CORRECT]
    chosen = max(eligible, key=lambda row: row["threshold"]) if eligible else None
    return {"n_usable": len(usable), "n_correct": n_correct, "n_wrong": n_wrong,
            "table": table, "chosen": chosen}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--endpoint", default=default_api_endpoint())
    parser.add_argument("--model", default=default_api_model())
    parser.add_argument("--out", type=Path, default=ROOT / "results/pipeline/insight1_threshold_calibration.json")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    require_vision(args.endpoint, args.model)

    gold = json.loads(GOLD.read_text(encoding="utf-8"))
    report = json.loads(args.out.read_text(encoding="utf-8")) if args.out.exists() else {
        "meta": {"model": args.model, "gold": str(GOLD)}, "items": {}}
    if report["meta"]["model"] != args.model:
        parser.error("Existing calibration used another model; use another --out.")

    def read_item(item):
        rows, meta = blind_read_batch(args.endpoint, args.model, item["images"],
                                      [e["question"] for e in item["entries"]])
        return item["uid"], rows, meta

    todo = [item for item in gold["items"] if item["uid"] not in report["items"]]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for fut in as_completed([pool.submit(read_item, item) for item in todo]):
            uid, rows, meta = fut.result()
            report["items"][uid] = {"blind": meta, "rows": rows}
            save_json(args.out, report)
            print(f"read {uid}: {len(rows)} answers, alignment={meta['token_alignment']}", flush=True)

    label_jobs = []
    for item in gold["items"]:
        rec = report["items"][item["uid"]]
        for entry, row in zip(item["entries"], rec["rows"]):
            row.update(question=entry["question"], status=entry["status"], gold_answer=entry["gold_answer"])
            if "label" not in row:
                label_jobs.append((entry, row))
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(label_answer, args.endpoint, args.model, e, r["answer"]): r for e, r in label_jobs}
        for fut in as_completed(futures):
            futures[fut]["label"] = fut.result()
    save_json(args.out, report)

    rows = [r for rec in report["items"].values() for r in rec["rows"]]
    report["summary"] = sweep(rows)
    save_json(args.out, report)
    s = report["summary"]
    print(f"usable={s['n_usable']} correct={s['n_correct']} wrong={s['n_wrong']}")
    for row in s["table"]:
        if row["threshold"] in (-0.5, -0.3, -0.2, -0.1, -0.05, 0.0) or row is s["chosen"]:
            print(row)
    print("chosen:", s["chosen"])


if __name__ == "__main__":
    main()
