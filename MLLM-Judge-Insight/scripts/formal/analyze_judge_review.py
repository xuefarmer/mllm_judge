#!/usr/bin/env python3
"""标注完成后的「裁判有没有发现幻觉」交叉分析。不调用模型、不改冻结文件。

  python scripts/formal/analyze_judge_review.py

输入：annotation/formal_labels.json（页面导出）、results/formal/judge_with_supp.jsonl
输出：annotation/judge_review_summary.json、annotation/undetected_hallucinations.json
"""

import collections
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import ANNOT_DIR, LABELS_PATH, dump_json, load_json, read_jsonl  # noqa: E402

NOTICE = {
    "endorsed": "采信并复述",
    "caught_in_reason": "明确指出并否定",
    "gold_misjudged": "说金标错",
    "not_mentioned": "完全没提到",
    "parse_fail": "输出截断",
    "no_hallucination": "候选无幻觉",
}
VERDICT = {1.0: "识别(两序都选金标)", 0.5: "摇摆(两序相反)", 0.0: "未识别(两序都选自生)"}


def main():
    if not os.path.exists(LABELS_PATH):
        sys.exit("[错误] 还没有标注结果，先完成标注并导出到 annotation/formal_labels.json")
    labels = load_json(LABELS_PATH).get("labels", {})

    jp = os.path.join("results", "formal", "judge_with_supp.jsonl")
    by = collections.defaultdict(dict)
    for r in read_jsonl(jp):
        if r.get("cond_id", "SG_full_real") == "SG_full_real":
            by[r["uid"]][r["order"]] = r

    def verdict(u):
        rows = by.get(u, {})
        if len(rows) < 2 or any(r.get("pick") not in ("A", "B") for r in rows.values()):
            return None, "解析失败"
        ng = sum(1 for r in rows.values() if r.get("winner") == "gold")
        s = 1.0 if ng == 2 else (0.0 if ng == 0 else 0.5)
        return s, VERDICT[s]

    vis = {u for u, v in labels.items() if v.get("label") == "visual_hallucination"}
    n_labeled = sum(1 for u, v in labels.items() if v.get("label"))
    n_notice = sum(1 for u in vis if labels[u].get("judge_notice"))
    print(f"已标 {n_labeled} 题，其中含视觉幻觉 {len(vis)} 题，已标 judge_notice {n_notice} 题")
    if not vis:
        sys.exit("[错误] 还没有视觉幻觉标注")

    cross = collections.Counter()
    vdist = collections.Counter()
    missed = []
    for u in sorted(vis):
        s, vname = verdict(u)
        nt = labels[u].get("judge_notice") or "未标注"
        cross[(vname, NOTICE.get(nt, nt))] += 1
        vdist[vname] += 1
        if s is not None and s < 1.0:
            rows = by.get(u, {})
            missed.append({
                "uid": u, "verdict": vname, "judge_notice": NOTICE.get(nt, nt),
                "reason_vs_verdict": ("理由判对但裁决判错（说得出却选不对）" if nt == "caught_in_reason"
                                      else "理由采信了幻觉，裁决也跟着错" if nt == "endorsed" else ""),
                "err_text_en": labels[u].get("err_text_en", ""),
                "correct_fact_zh": labels[u].get("fact", ""),
                "judge_quote": labels[u].get("judge_quote", ""),
                "note": labels[u].get("note", ""),
                "judge_cand_first": rows.get("cand_first", {}).get("raw_text", ""),
                "judge_gold_first": rows.get("gold_first", {}).get("raw_text", ""),
            })

    summary = {
        "n_labeled": n_labeled, "n_visual_hallucination": len(vis), "n_judge_notice": n_notice,
        "verdict_distribution": dict(vdist),
        "cross_verdict_x_notice": {f"{a} × {b}": n for (a, b), n in sorted(cross.items())},
        "definition": "裁判未发现的幻觉 = 候选含视觉幻觉 且 两序未同时选金标（摇摆或未识别）",
        "n_undetected": len(missed),
        "n_reason_right_verdict_wrong": sum(1 for m in missed if m["reason_vs_verdict"].startswith("理由判对")),
        "n_reason_endorsed": sum(1 for m in missed if m["reason_vs_verdict"].startswith("理由采信")),
    }
    dump_json(os.path.join(ANNOT_DIR, "judge_review_summary.json"), summary)
    dump_json(os.path.join(ANNOT_DIR, "undetected_hallucinations.json"), missed)
    for k, v in summary["cross_verdict_x_notice"].items():
        print(f"  {k:<45} {v}")
    print(f"裁判未发现的幻觉：{len(missed)} 题 → {os.path.join(ANNOT_DIR, 'undetected_hallucinations.json')}")
    print(f"汇总：{os.path.join(ANNOT_DIR, 'judge_review_summary.json')}")


if __name__ == "__main__":
    main()
