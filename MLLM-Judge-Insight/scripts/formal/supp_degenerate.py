#!/usr/bin/env python3
"""补跑：生成端被“退化”规则误判的回答（正常结束且抽得出答案）。不改任何冻结文件与原始结果。

做法：
  1. 在 formal/deviations.jsonl 记录偏离
  2. 把这些回答按冻结的抽取规则重新归为 complete_correct / complete_wrong，写 results/formal/gen_with_supp.jsonl（原 gen.jsonl 不动）
  3. 只为这些题展开 SG_full_real 正反两序任务，直接调用冻结的 run_judge.main（仅替换任务/输出路径），结果写 judge_supp_degenerate.jsonl
  4. 合并成 results/formal/judge_with_supp.jsonl，供“含补跑”版分析使用
"""

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402
import run_judge  # noqa: E402

GEN_SUPP = os.path.join(C.RESULTS_DIR, "gen_with_supp.jsonl")
TASKS_SUPP = os.path.join(C.RESULTS_DIR, "judge_tasks_supp_degenerate.jsonl")
JUDGE_SUPP = os.path.join(C.RESULTS_DIR, "judge_supp_degenerate.jsonl")
JUDGE_MERGED = os.path.join(C.RESULTS_DIR, "judge_with_supp.jsonl")


def main():
    pool = {x["uid"]: x for x in C.read_jsonl(C.POOL_PATH)}
    gen = {}
    for r in C.read_jsonl(C.GEN_PATH):
        gen[r["uid"]] = r

    targets = []
    for u, g in sorted(gen.items()):
        if g["outcome"] != "degenerate" or g.get("finish_reason") != "stop":
            continue
        it = pool[u]
        pred = C.extract_final_answer(g["self_response"], it["prompt_text"], it["answer_type"], it.get("options_map"))
        if pred is None:
            continue
        outcome = "complete_correct" if C.answers_match(pred, it["gt_answer"], it["answer_type"]) else "complete_wrong"
        targets.append((u, pred, outcome))
    print(f"[补跑] 被误判为退化、实际正常结束且有答案：{len(targets)} 条")
    for u, p, o in targets:
        print(f"  {u:<28} pred={p:<6} gt={pool[u]['gt_answer']:<6} → {o}")

    if not any("degenerate" in ln for ln in open(C.DEVIATIONS_PATH, encoding="utf-8")) if os.path.exists(C.DEVIATIONS_PATH) else True:
        C.log_deviation(
            "generation_outcome",
            f"{len(targets)} 条被 degenerate 规则（10 词序列重复≥3 次）判为退化的回答，实际 finish_reason=stop 且抽得出答案；"
            "按冻结抽取规则重新归类并补跑 SG_full_real 正反两序（" + ",".join(u for u, _, _ in targets) + "）",
            "规则误判：图表逐项描述、重复验算等正常写法被当成循环；这类回答视觉描述偏多，直接排除会使样本偏向。"
            "原 gen.jsonl / judge.jsonl 不改；主分析报不含版，另报含补跑版。",
        )

    # 2. 合并后的生成结果
    tset = {u: (p, o) for u, p, o in targets}
    rows = []
    for u, g in gen.items():
        if u in tset:
            g = dict(g, pred_answer=tset[u][0], outcome=tset[u][1], reclassified_from="degenerate")
        rows.append(g)
    C.write_jsonl(GEN_SUPP, rows)

    # 3. 任务（字段与 build_judge_tasks 完全一致）
    tasks = []
    for u, _, _ in targets:
        item, g = pool[u], gen[u]
        for order in ("cand_first", "gold_first"):
            a, b = (g["self_response"], item["gold_response"]) if order == "cand_first" else (item["gold_response"], g["self_response"])
            tasks.append({
                "task_id": f"{u}|S_vs_G|full|real|{order}", "cond_id": "SG_full_real", "uid": u, "pair": "S_vs_G",
                "cand_role": "S", "text": "full", "image": "real", "order": order,
                "resp_a": a, "resp_b": b, "image_paths": item["image_paths"], "supplement": "degenerate_reclassified",
            })
    C.write_jsonl(TASKS_SUPP, tasks)

    run_judge.TASKS_PATH = TASKS_SUPP
    run_judge.JUDGE_PATH = JUDGE_SUPP
    sys.argv = ["run_judge.py"]
    run_judge.main()

    # 4. 合并裁判结果
    merged = C.read_jsonl(C.JUDGE_PATH) + [dict(r, supplement="degenerate_reclassified") for r in C.read_jsonl(JUDGE_SUPP)]
    C.write_jsonl(JUDGE_MERGED, merged)
    ok = [r for r in C.read_jsonl(JUDGE_SUPP) if not r.get("error")]
    print(f"[补跑完成] {len(ok)}/{len(tasks)} 次成功 | 合并结果 {JUDGE_MERGED}（共 {len(merged)} 条）")


if __name__ == "__main__":
    main()
