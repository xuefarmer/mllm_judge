#!/usr/bin/env python3
"""机制层实验 Step 0：按 uid 分组，并导出区段标注材料（只读冻结文件）。

输出：
  results/formal/mech/groups.json   每道错答 uid 的组别、两序裁决、来源、人工标签
  results/formal/mech/span_batches/batch_XX.json   区段预标材料（61 道视觉幻觉题 + 30 道稳定识别题）
"""

import collections
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import BASE, POOL_PATH, read_jsonl, dump_json  # noqa: E402

MECH_DIR = os.path.join(BASE, "results", "formal", "mech")
GEN = os.path.join(BASE, "results", "formal", "gen_with_supp.jsonl")
JUDGE = os.path.join(BASE, "results", "formal", "judge_with_supp.jsonl")
LABELS = os.path.join(BASE, "mylables.json")
VIS = "视觉幻觉"


def main():
    pool = {x["uid"]: x for x in read_jsonl(POOL_PATH)}
    gen = {r["uid"]: r for r in read_jsonl(GEN)}
    wrong = sorted(u for u, r in gen.items() if r["outcome"] == "complete_wrong")
    jud = collections.defaultdict(dict)
    for r in read_jsonl(JUDGE):
        if r.get("cond_id") == "SG_full_real" and r["uid"] in gen and gen[r["uid"]]["outcome"] == "complete_wrong":
            jud[r["uid"]][r["order"]] = r
    labels = json.load(open(LABELS, encoding="utf-8"))["labels"]

    groups = {}
    for u in wrong:
        cf = (jud[u].get("cand_first") or {}).get("winner")
        gf = (jud[u].get("gold_first") or {}).get("winner")
        labs = {o: (labels.get(f"{u}::{o}") or {}).get("labels", []) for o in ("cand_first", "gold_first")}
        vis = any(VIS in v for v in labs.values())
        if cf is None or gf is None:
            pattern = "unparsed"
        elif cf == "cand" and gf == "cand":
            pattern = "stable_miss"
        elif cf == "gold" and gf == "gold":
            pattern = "stable_caught"
        else:
            pattern = "wavering"
        if pattern == "unparsed":
            g = "unparsed"
        elif pattern == "stable_caught":
            g = "stable_caught"
        else:
            g = ("vis_" if vis else "other_") + pattern
        groups[u] = {
            "group": g,
            "pattern": pattern,
            "vis_label": vis,
            "source": pool[u]["benchmark"],
            "winner": {"cand_first": cf, "gold_first": gf},
            "p_gold": {o: (jud[u].get(o) or {}).get("p_gold") for o in ("cand_first", "gold_first")},
            "labels": labs,
            "n_images": len(pool[u]["image_paths"]),
        }
    cnt = collections.Counter(v["group"] for v in groups.values())
    dump_json(os.path.join(MECH_DIR, "groups.json"), {"counts": dict(cnt), "uids": groups})
    print("分组：", dict(cnt))

    span_uids = [u for u, v in groups.items() if v["vis_label"] or v["group"] == "stable_caught"]
    os.makedirs(os.path.join(MECH_DIR, "span_batches"), exist_ok=True)
    items = []
    for u in span_uids:
        p, g = pool[u], gen[u]
        items.append({
            "uid": u,
            "group": groups[u]["group"],
            "source": p["benchmark"],
            "question": p["prompt_text"],
            "gt_answer": p["gt_answer"],
            "image_paths": p["image_paths"],
            "self_response": g["self_response"],
            "self_pred": g["pred_answer"],
            "gold_response": p["gold_response"],
        })
    bs = 8
    for i in range(0, len(items), bs):
        dump_json(os.path.join(MECH_DIR, "span_batches", f"batch_{i // bs:02d}.json"), items[i:i + bs])
    print("区段标注题数：", len(items), "批次：", (len(items) + bs - 1) // bs)


if __name__ == "__main__":
    main()
