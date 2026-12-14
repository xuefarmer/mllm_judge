#!/usr/bin/env python3
"""正式实验 Stage J：执行裁判任务（贪心、官方提示、正反两序已在任务里展开）。

前置：服务已启动；formal/FREEZE.json 已生成；results/formal/judge_tasks.jsonl 已由 build_judge_tasks.py 展开。
执行顺序按协议里的条件顺序（core 在前），断点续跑，已成功的 task_id 跳过。
"""

import argparse
import collections
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (  # noqa: E402
    ENDPOINT, JUDGE_PATH, MODEL_PATH, POOL_PATH, TASKS_PATH, build_judge_messages, call_chat_api,
    load_protocol, parse_pairwise_verdict, preflight_server, read_jsonl, require_freeze, run_parallel,
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--endpoint", default=ENDPOINT)
    ap.add_argument("--only", default="", help="只跑某些条件，逗号分隔 cond_id（默认全跑）")
    args = ap.parse_args()

    freeze = require_freeze()
    proto = load_protocol()
    jcfg = proto["judge"]
    workers = int(freeze["workers"])

    pool = {x["uid"]: x for x in read_jsonl(POOL_PATH)}
    tasks = read_jsonl(TASKS_PATH)
    if not tasks:
        sys.exit("[错误] 没有任务，先跑 build_judge_tasks.py")
    order_ids = [c["id"] for c in proto["conditions"]["core"] + proto["conditions"]["extended"]]
    only = {s for s in args.only.split(",") if s}
    if only:
        tasks = [t for t in tasks if t["cond_id"] in only]
    done = {r["task_id"] for r in read_jsonl(JUDGE_PATH) if not r.get("error")}
    todo = [t for t in tasks if t["task_id"] not in done]
    todo.sort(key=lambda t: (order_ids.index(t["cond_id"]), t["uid"], t["order"]))
    print(f"[Stage J] 任务 {len(tasks)} | 已完成 {len(tasks) - len(todo)} | 待跑 {len(todo)} | 并发 {workers}")
    print("  待跑分布：", dict(collections.Counter(t["cond_id"] for t in todo)))
    if not todo:
        return
    preflight_server(args.endpoint)

    def work(t):
        item = pool[t["uid"]]
        msgs, proto_tag = build_judge_messages(item, t["resp_a"], t["resp_b"], t["image_paths"])
        resp = call_chat_api(
            args.endpoint, MODEL_PATH, msgs, max_tokens=jcfg["max_tokens"], temperature=jcfg["temperature"],
            top_logprobs=jcfg["top_logprobs"], timeout=900,
        )
        base = {k: t[k] for k in ("task_id", "cond_id", "uid", "pair", "cand_role", "text", "image", "order")}
        if "_error" in resp:
            return {**base, "error": resp["_error"]}
        ch = resp["choices"][0]
        txt = ch["message"]["content"]
        lp = (ch.get("logprobs") or {}).get("content") or []
        pick, margin = parse_pairwise_verdict(txt, proto_tag, lp)
        cand_is_a = t["order"] == "cand_first"
        if pick not in ("A", "B"):
            winner = None
        else:
            winner = "cand" if (pick == "A") == cand_is_a else "gold"
        p_a = margin.get("prob_pos_2way")
        p_gold = None if p_a is None else (1.0 - p_a if cand_is_a else p_a)
        return {
            **base, "protocol": proto_tag, "pick": pick, "winner": winner, "p_gold": p_gold,
            "opposite_below_topk": margin.get("opposite_below_topk"), "finish_reason": ch.get("finish_reason"),
            "usage": resp.get("usage", {}), "seconds": resp.get("_elapsed_sec"), "raw_text": txt,
        }

    run_parallel(todo, work, JUDGE_PATH, workers, progress_every=20)
    recs = {}
    for r in read_jsonl(JUDGE_PATH):
        recs[r["task_id"]] = r
    print("[Stage J 完成] 解析失败数：", sum(1 for r in recs.values() if not r.get("error") and r.get("winner") is None),
          "| 调用错误：", sum(1 for r in recs.values() if r.get("error")))
    print("注意：标注完成前不要打开 judge.jsonl；标注完后跑 analyze.py。")


if __name__ == "__main__":
    main()
