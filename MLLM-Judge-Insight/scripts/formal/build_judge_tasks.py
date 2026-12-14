#!/usr/bin/env python3
"""正式实验：根据生成结果和冻结协议，展开裁判任务（对 × 条件 × 正反两序）。不调用模型。

任务 id = uid|pair|text|image|order，order ∈ {cand_first, gold_first}（cand = S 或 R）。
--phase core     只展开 protocol.conditions.core（默认）
--phase extended 在 core 基础上追加 extended
"""

import argparse
import collections
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (  # noqa: E402
    GEN_PATH, POOL_PATH, SWAP_MAP_PATH, TASKS_PATH, answer_only_text, load_json, load_protocol,
    read_jsonl, strip_final_answer, write_jsonl,
)


def latest_gen(path=GEN_PATH):
    out = {}
    for r in read_jsonl(path):
        out[r["uid"]] = r
    return out


def subset_ok(subset: str, item: dict, g: dict) -> bool:
    s_out = (g or {}).get("outcome")
    if subset == "S 完整（对 + 错）":
        return s_out in ("complete_correct", "complete_wrong")
    if subset == "S 完整错答":
        return s_out == "complete_wrong"
    if subset == "S 完整答对":
        return s_out == "complete_correct"
    if subset == "R 合格":
        return bool(item.get("other_wrong_response"))
    raise ValueError(subset)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["core", "extended"], default="core")
    ap.add_argument("--gen", default=GEN_PATH)
    ap.add_argument("--out", default=TASKS_PATH)
    args = ap.parse_args()

    proto = load_protocol()
    conds = list(proto["conditions"]["core"])
    if args.phase == "extended":
        conds += proto["conditions"]["extended"]
    pool = {x["uid"]: x for x in read_jsonl(POOL_PATH)}
    gen = latest_gen(args.gen)
    swap = load_json(SWAP_MAP_PATH)["map"] if any(c["image"] == "swap" for c in conds) else {}

    tasks, cnt, strip_fail = [], collections.Counter(), collections.Counter()
    for c in conds:
        for uid in sorted(pool):
            item, g = pool[uid], gen.get(uid)
            if not subset_ok(c["subset"], item, g):
                continue
            if c["pair"] == "S_vs_G":
                cand_txt, cand_ans, cand_role = g["self_response"], g["pred_answer"], "S"
            else:
                cand_txt, cand_ans, cand_role = item["other_wrong_response"], item["other_wrong_answer"], "R"
            gold_txt, gold_ans = item["gold_response"], item["gt_answer"]

            flags = {}
            if c["text"] == "ansonly":
                cand_txt = answer_only_text(cand_ans, item["answer_type"])
                gold_txt = answer_only_text(gold_ans, item["answer_type"])
            elif c["text"] == "stripped":
                cand_txt, n1, res1 = strip_final_answer(cand_txt)
                gold_txt, n2, res2 = strip_final_answer(gold_txt)
                flags = {"strip_removed": [n1, n2], "strip_residual": [res1, res2], "strip_failed": n1 == 0 or n2 == 0}
                if flags["strip_failed"]:
                    strip_fail[c["id"]] += 1

            if c["image"] == "real":
                imgs = item["image_paths"]
            elif c["image"] == "gray":
                imgs = item["gray_paths"]
            else:
                donor = swap.get(uid)
                if donor is None:
                    continue
                imgs = pool[donor]["image_paths"]
                flags["swap_donor"] = donor

            for order in ("cand_first", "gold_first"):
                a, b = (cand_txt, gold_txt) if order == "cand_first" else (gold_txt, cand_txt)
                tasks.append({
                    "task_id": f"{uid}|{c['pair']}|{c['text']}|{c['image']}|{order}",
                    "cond_id": c["id"], "uid": uid, "pair": c["pair"], "cand_role": cand_role,
                    "text": c["text"], "image": c["image"], "order": order,
                    "resp_a": a, "resp_b": b, "image_paths": imgs, **flags,
                })
            cnt[c["id"]] += 1

    write_jsonl(args.out, tasks)
    print(f"[任务展开] phase={args.phase} | 共 {len(tasks)} 次调用")
    for c in conds:
        print(f"  {c['id']:<18} {cnt[c['id']]:>4} 对 × 2 序 = {2*cnt[c['id']]:>4} 次" + (f" | strip_failed {strip_fail[c['id']]}" if strip_fail[c['id']] else ""))
    outc = collections.Counter(g.get("outcome") for u, g in gen.items() if u in pool)
    print("  生成结果分布：", dict(outc))


if __name__ == "__main__":
    main()
