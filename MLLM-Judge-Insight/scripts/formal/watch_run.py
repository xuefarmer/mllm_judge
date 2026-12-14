#!/usr/bin/env python3
"""运行监控：在下列任一情况发生时退出并打印原因（供后台等待使用，不调用模型）。
  - 到达指定里程碑：preflight / freeze / gen / judge
  - auto_run.log 出现 Traceback / [拦截] / [错误]
  - 8080 服务掉线
  - 连续 --stall-min 分钟没有任何进展（server.log、gen.jsonl、judge.jsonl 都不增长）
用法：python scripts/formal/watch_run.py --until gen
"""

import argparse
import json
import os
import socket
import sys
import time

BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
P = {
    "auto": os.path.join(BASE, "results/formal/auto_run.log"),
    "server": os.path.join(BASE, "results/formal/server.log"),
    "preflight": os.path.join(BASE, "formal/preflight_report.json"),
    "freeze": os.path.join(BASE, "formal/FREEZE.json"),
    "pool": os.path.join(BASE, "data/formal/formal_pool.jsonl"),
    "gen": os.path.join(BASE, "results/formal/gen.jsonl"),
    "tasks": os.path.join(BASE, "results/formal/judge_tasks.jsonl"),
    "judge": os.path.join(BASE, "results/formal/judge.jsonl"),
}


def size(p):
    return os.path.getsize(p) if os.path.exists(p) else 0


def jsonl(p):
    out = []
    if os.path.exists(p):
        with open(p, encoding="utf-8") as f:
            for ln in f:
                try:
                    out.append(json.loads(ln))
                except Exception:
                    pass
    return out


def port_up():
    s = socket.socket()
    s.settimeout(3)
    try:
        s.connect(("127.0.0.1", 8080))
        return True
    except Exception:
        return False
    finally:
        s.close()


def status():
    n_pool = sum(1 for _ in open(P["pool"], encoding="utf-8"))
    gen = {}
    for r in jsonl(P["gen"]):
        gen[r["uid"]] = r.get("outcome")
    tasks = {t["task_id"] for t in jsonl(P["tasks"])}
    judge = {}
    for r in jsonl(P["judge"]):
        judge[r["task_id"]] = r
    gen_ok = sum(1 for v in gen.values() if v != "api_error")
    j_ok = sum(1 for r in judge.values() if not r.get("error"))
    return {
        "pool": n_pool, "gen_done": gen_ok, "gen_api_error": sum(1 for v in gen.values() if v == "api_error"),
        "tasks": len(tasks), "judge_done": j_ok, "judge_error": sum(1 for r in judge.values() if r.get("error")),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--until", choices=["preflight", "freeze", "gen", "judge"], required=True)
    ap.add_argument("--stall-min", type=float, default=20)
    ap.add_argument("--interval", type=float, default=30)
    args = ap.parse_args()

    last_sig, last_change = None, time.time()
    while True:
        st = status()
        auto = open(P["auto"], encoding="utf-8", errors="ignore").read() if os.path.exists(P["auto"]) else ""
        for marker in ("Traceback", "[拦截]", "[错误]"):
            if marker in auto:
                i = auto.rfind(marker)
                print(f"EVENT=error marker={marker}\n{auto[max(0, i - 800): i + 1500]}\nSTATUS={st}")
                return
        if not port_up():
            print(f"EVENT=server_down STATUS={st}")
            return
        if st["gen_api_error"] >= 5 or st["judge_error"] >= 10:
            print(f"EVENT=api_errors STATUS={st}")
            return
        done = {
            "preflight": os.path.exists(P["preflight"]),
            "freeze": os.path.exists(P["freeze"]),
            "gen": st["gen_done"] >= st["pool"],
            "judge": st["tasks"] > 0 and st["judge_done"] >= st["tasks"],
        }[args.until]
        if done:
            print(f"EVENT=reached_{args.until} STATUS={st}")
            return
        sig = (size(P["server"]), size(P["gen"]), size(P["judge"]), size(P["auto"]))
        if sig != last_sig:
            last_sig, last_change = sig, time.time()
        elif time.time() - last_change > args.stall_min * 60:
            print(f"EVENT=stalled {args.stall_min} min STATUS={st}\nAUTO_TAIL={auto[-1500:]}")
            return
        time.sleep(args.interval)


if __name__ == "__main__":
    sys.exit(main())
