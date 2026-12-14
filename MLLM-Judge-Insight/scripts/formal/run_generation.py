#!/usr/bin/env python3
"""正式实验 Stage G：Qwen3-VL-8B 在正式集上自生成回答（贪心，参数全部取自冻结协议）。

前置：服务已启动（见启动命令），且 formal/FREEZE.json 已生成。
断点续跑：已完成且无 api_error 的 uid 自动跳过。
"""

import argparse
import collections
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (  # noqa: E402
    ENDPOINT, GEN_PATH, MODEL_PATH, POOL_PATH, build_gen_messages, call_chat_api, classify_generation,
    load_protocol, preflight_server, read_jsonl, require_freeze, run_parallel, summarize_gen_logprobs,
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--endpoint", default=ENDPOINT)
    args = ap.parse_args()

    freeze = require_freeze()
    proto = load_protocol()
    gcfg = proto["generation"]
    workers = int(freeze["workers"])

    pool = read_jsonl(POOL_PATH)
    done = {r["uid"]: r for r in read_jsonl(GEN_PATH) if r.get("outcome") != "api_error"}
    todo = [x for x in pool if x["uid"] not in done]
    print(f"[Stage G] 正式集 {len(pool)} 题 | 已完成 {len(done)} | 待生成 {len(todo)} | 并发 {workers} | max_tokens {gcfg['max_tokens']}")
    if not todo:
        return
    preflight_server(args.endpoint)

    def work(item):
        resp = call_chat_api(
            args.endpoint, MODEL_PATH, build_gen_messages(item),
            max_tokens=gcfg["max_tokens"], temperature=gcfg["temperature"], top_logprobs=gcfg["top_logprobs"], timeout=900,
        )
        if "_error" in resp:
            return {"uid": item["uid"], "outcome": "api_error", "error": resp["_error"], "seconds": resp.get("_elapsed_sec")}
        ch = resp["choices"][0]
        text = ch["message"]["content"]
        fin = ch.get("finish_reason")
        lp = (ch.get("logprobs") or {}).get("content") or []
        conf, trace = summarize_gen_logprobs(lp)
        outcome, pred = classify_generation(item, text, fin, None)
        return {
            "uid": item["uid"], "benchmark": item["benchmark"], "sub_source": item["sub_source"],
            "answer_type": item["answer_type"], "gt_answer": item["gt_answer"],
            "outcome": outcome, "pred_answer": pred, "finish_reason": fin,
            "self_response": text, "n_words": len(text.split()), "usage": resp.get("usage", {}),
            "seconds": resp.get("_elapsed_sec"), "gen_confidence": conf, "token_trace": trace,
        }

    run_parallel(todo, work, GEN_PATH, workers, progress_every=10)
    final = {}
    for r in read_jsonl(GEN_PATH):  # 同一 uid 以最后一条为准（api_error 重跑后覆盖）
        final[r["uid"]] = r["outcome"]
    print("[Stage G 完成] 结果分布：", dict(collections.Counter(final.values())))
    print("下一步：python scripts/formal/export_annotation.py 生成盲标页面；同时可跑 build_judge_tasks.py + run_judge.py。")


if __name__ == "__main__":
    main()
