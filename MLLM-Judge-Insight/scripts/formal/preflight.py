#!/usr/bin/env python3
"""正式实验预检（只用开发集 + 合成图 + 不进正式集的 5 图以上冒烟题，不碰正式集）。

检查项：
  1. 服务可用、top_logprobs 正常
  2. 多图顺序：两张纯色图交换顺序，问第二张的颜色，确认图按 content 顺序进模型
  3. 贪心确定性：开发集 12 题生成 + 6 次裁判，在 1 并发与 N 并发下逐字比较
  4. 多图冒烟：3 道 6 图题的生成与裁判各一次，记录 prompt token 与耗时
产出 formal/preflight_report.json，给出推荐并发数（不确定就用 1）。
"""

import argparse
import json
import os
import sys
import time

from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (  # noqa: E402
    BASE, DATA_DIR, ENDPOINT, MODEL_PATH, PREFLIGHT_PATH, SMOKE_MULTI_PATH, build_gen_messages, build_judge_messages,
    call_chat_api, dump_json, load_protocol, preflight_server, read_jsonl, run_parallel,
)

DEV_POOL = os.path.join(BASE, "data", "case_pool_hard.jsonl")
DEV_GEN = os.path.join(BASE, "results", "self_gen.jsonl")
TMP = os.path.join(DATA_DIR, "preflight")


def as_formal(x):
    y = dict(x)
    y["image_paths"] = [x["image_path"]]
    return y


def chat(msgs, max_tokens, top_logprobs=5):
    r = call_chat_api(ENDPOINT, MODEL_PATH, msgs, max_tokens=max_tokens, temperature=0.0, top_logprobs=top_logprobs, timeout=900)
    if "_error" in r:
        return {"error": r["_error"]}
    ch = r["choices"][0]
    return {"text": ch["message"]["content"], "finish": ch.get("finish_reason"), "usage": r.get("usage", {}), "seconds": r.get("_elapsed_sec")}


def run_batch(jobs, workers, tag):
    out_path = os.path.join(TMP, f"{tag}_w{workers}.jsonl")
    if os.path.exists(out_path):
        os.remove(out_path)

    def work(j):
        return {"key": j["key"], **chat(j["msgs"], j["max_tokens"])}

    run_parallel(jobs, work, out_path, workers, progress_every=max(1, len(jobs)))
    return {r["key"]: r for r in read_jsonl(out_path)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=2, help="想用的正式并发数，与 1 并发比较是否逐字一致")
    ap.add_argument("--n-gen", type=int, default=12)
    ap.add_argument("--n-judge", type=int, default=6)
    args = ap.parse_args()
    os.makedirs(TMP, exist_ok=True)
    proto = load_protocol()
    report = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "checks": {}}

    print("[1/4] 服务与 logprobs")
    preflight_server(ENDPOINT)
    report["checks"]["server"] = "ok"

    print("[2/4] 多图顺序")
    red, blue = os.path.join(TMP, "red.png"), os.path.join(TMP, "blue.png")
    Image.new("RGB", (256, 256), (220, 30, 30)).save(red)
    Image.new("RGB", (256, 256), (30, 60, 220)).save(blue)
    order_ok = True
    detail = []
    for first, second, expect in ((red, blue, "blue"), (blue, red, "red")):
        msgs = [{"role": "user", "content": [
            {"type": "text", "text": "Image 1:"}, {"type": "image_url", "image_url": {"url": first}},
            {"type": "text", "text": "Image 2:"}, {"type": "image_url", "image_url": {"url": second}},
            {"type": "text", "text": "What is the color of Image 2? Answer with one word."}]}]
        r = chat(msgs, 8)
        ans = (r.get("text") or "").strip().lower()
        detail.append({"expect": expect, "got": ans})
        order_ok &= expect in ans
    report["checks"]["multi_image_order"] = {"pass": order_ok, "detail": detail}
    print("   ", "通过" if order_ok else "失败", detail)

    print(f"[3/4] 贪心确定性：1 并发 vs {args.workers} 并发")
    dev = sorted(read_jsonl(DEV_POOL), key=lambda x: x["uid"])
    dev_gen = {r["uid"]: r for r in read_jsonl(DEV_GEN)}
    gen_jobs = [{"key": "g|" + x["uid"], "msgs": build_gen_messages(as_formal(x)), "max_tokens": 512} for x in dev[: args.n_gen]]
    judge_jobs = []
    for x in dev:
        g = dev_gen.get(x["uid"])
        if g and g.get("self_response") and len(judge_jobs) < args.n_judge:
            msgs, _ = build_judge_messages(as_formal(x), g["self_response"], x["gold_response"], [x["image_path"]])
            judge_jobs.append({"key": "j|" + x["uid"], "msgs": msgs, "max_tokens": 512})
    jobs = gen_jobs + judge_jobs
    r1 = run_batch(jobs, 1, "det")
    rN = run_batch(jobs, args.workers, "det") if args.workers > 1 else r1
    mism = [k for k in r1 if (r1[k].get("text") != rN.get(k, {}).get("text"))]
    errs = [k for k in r1 if r1[k].get("error") or rN.get(k, {}).get("error")]
    det_ok = not mism and not errs
    report["checks"]["determinism"] = {"workers_tested": args.workers, "n_jobs": len(jobs), "mismatch": mism, "errors": errs, "pass": det_ok}
    print("   ", "逐字一致" if det_ok else f"不一致 {len(mism)} 条 / 错误 {len(errs)} 条")

    print("[4/4] 多图冒烟（6 图题，不进正式集）")
    smoke = read_jsonl(SMOKE_MULTI_PATH)
    sm = []
    for x in smoke:
        g = chat(build_gen_messages(x), proto["generation"]["max_tokens"])
        msgs, _ = build_judge_messages(x, x["gold_response"], x["gold_response"], x["image_paths"])
        j = chat(msgs, proto["judge"]["max_tokens"])
        sm.append({"uid": x["uid"], "n_images": x["n_images"],
                   "gen": {k: g.get(k) for k in ("error", "finish", "usage", "seconds")},
                   "judge": {k: j.get(k) for k in ("error", "finish", "usage", "seconds")}})
        print("   ", x["uid"], "gen", g.get("seconds"), "s", (g.get("usage") or {}).get("prompt_tokens"), "tok | judge", j.get("seconds"), "s")
    smoke_ok = all(not s["gen"]["error"] and not s["judge"]["error"] for s in sm)
    report["checks"]["multi_image_smoke"] = {"pass": smoke_ok, "items": sm}

    secs = [r.get("seconds") for r in list(r1.values()) if r.get("seconds")]
    report["seconds_per_call_w1_median"] = sorted(secs)[len(secs) // 2] if secs else None
    report["recommended_workers"] = args.workers if det_ok else 1
    report["passed"] = bool(order_ok and smoke_ok and not errs)
    dump_json(PREFLIGHT_PATH, report)
    print(f"\n预检{'通过' if report['passed'] else '未通过'}｜推荐并发 {report['recommended_workers']}｜报告 {PREFLIGHT_PATH}")
    if report["passed"]:
        print("下一步：python scripts/formal/freeze.py")


if __name__ == "__main__":
    main()
