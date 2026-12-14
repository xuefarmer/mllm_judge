#!/usr/bin/env python3
"""冻结协议：记录协议、脚本、正式集、换图映射的 sha256 与预检确定的并发数，写入 formal/FREEZE.json。
冻结后 run_generation / run_judge 每次启动都会校验，任何改动都会被拦截。

  python scripts/formal/freeze.py
  python scripts/formal/freeze.py --force --reason "为什么必须改"   # 重新冻结，原因写入 formal/deviations.jsonl
"""

import argparse
import glob
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (  # noqa: E402
    DEV_UIDS_PATH, FREEZE_PATH, MODEL_PATH, POOL_PATH, PREFLIGHT_PATH, check_prompt_hashes, current_hashes,
    dump_json, load_json, load_protocol, log_deviation, read_jsonl, sha256_file,
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--reason", default="")
    args = ap.parse_args()

    if os.path.exists(FREEZE_PATH) and not args.force:
        sys.exit("[拦截] 已经冻结过。确需重新冻结：--force --reason '原因'（会写入偏离日志）。")
    if args.force:
        if not args.reason:
            sys.exit("[拦截] --force 必须同时给 --reason")
        log_deviation("freeze", "重新冻结协议", args.reason)

    if not os.path.exists(PREFLIGHT_PATH):
        sys.exit("[拦截] 没有预检报告，先跑 preflight.py")
    pre = load_json(PREFLIGHT_PATH)
    if not pre.get("passed"):
        sys.exit(f"[拦截] 预检未通过：{pre.get('checks')}")
    bad = check_prompt_hashes()
    if bad:
        sys.exit(f"[拦截] 提示词与协议记录的哈希不符：{bad}")

    pool = read_jsonl(POOL_PATH)
    seen = set(load_json(DEV_UIDS_PATH)["seen_uids"])
    leak = [x["uid"] for x in pool if x["uid"] in seen]
    if leak:
        sys.exit(f"[拦截] 正式集里有已看过的题：{leak[:5]}")

    proto = load_protocol()
    hashes = current_hashes(proto)
    missing = [k for k, v in hashes.items() if v == "MISSING"]
    if missing:
        sys.exit(f"[拦截] 冻结文件缺失：{missing}")

    model_fp = {os.path.basename(p): os.path.getsize(p) for p in sorted(glob.glob(os.path.join(MODEL_PATH, "*.safetensors")))}
    cfg = os.path.join(MODEL_PATH, "config.json")
    freeze = {
        "protocol_version": proto["version"],
        "frozen_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "workers": pre["recommended_workers"],
        "preflight": {"determinism": pre["checks"]["determinism"]["pass"], "seconds_per_call_w1_median": pre.get("seconds_per_call_w1_median")},
        "n_formal": len(pool),
        "hashes": hashes,
        "model_fingerprint": {"config_sha256": sha256_file(cfg) if os.path.exists(cfg) else None, "weights": model_fp},
        "forced": bool(args.force), "reason": args.reason,
    }
    dump_json(FREEZE_PATH, freeze)
    print(f"[已冻结] {FREEZE_PATH} | 正式集 {len(pool)} 题 | 并发 {freeze['workers']}")
    print("下一步：python scripts/formal/run_generation.py")


if __name__ == "__main__":
    main()
