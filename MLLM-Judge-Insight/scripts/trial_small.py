#!/usr/bin/env python3
"""小规模链路试跑（不是官方协议复现，不产出可比数字）。

验证：读 MMRB2 reasoning parquet → 取图 → 官方 reasoning judge prompt →
调本地服务（正反序双评）→ 解析 JSON 判断 → 对齐人工 chosen → 算 agreement / 翻案率。

只取「题目恰好 1 张图 + 两个回答均无内嵌图 + 两侧人工评级非空」的干净子集，
并优先抽「答案都对、只差推理质量」(A/B vs C/D) 的样本。回答内嵌图被忽略，
user message 的拼接方式是自拟的，因此结果不能与 MMRB2 Table 2 的 54.6 对比。

用法：env/bin/python scripts/trial_small.py [--n 20]
"""

import argparse
import base64
import collections
import concurrent.futures
import glob
import json
import os
import random
import re
import time
import urllib.request

import pyarrow.parquet as pq

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = "/Users/junexue/Mllm-as-a-judge/MMRB2/reasoning/*.parquet"
MODEL = os.path.join(BASE, "models", "Qwen3-VL-8B-Instruct-bf16")
ENDPOINT = "http://127.0.0.1:8080/v1/chat/completions"
OUT = os.path.join(BASE, "results", "trial_small.json")

# MMRB2 v1 附录 C.3，reasoning 任务官方 judge system prompt（原文）
SYSTEM_PROMPT = (
    "You should choose the assistant that follows the user's instructions and answers the user's question better.\n"
    "Your evaluation should consider factors such as the helpfulness, relevance, accuracy, depth, and level of detail of their responses.\n"
    "Begin your evaluation by comparing the two responses and provide a short explanation.\n"
    "Avoid any position biases and ensure that the order in which the responses were presented does not influence your decision.\n"
    "Do not allow the length of the responses to influence your evaluation. Do not favor certain names of the assistants. Be as objective as possible.\n"
    "After your reasoning, you will provide a final judgement, indicate which response is better. "
    "You must always output your response in the following structured JSON format:\n"
    '{"reasoning": "YOUR REASONING HERE", "better_response": "A" or "B"}'
)

COLS = [
    "pair_id", "prompt_text", "prompt_images", "response_a_text",
    "response_a_images", "response_b_text", "response_b_images",
    "chosen", "human_annotations", "prompt_source",
]


def majority(ratings):
    return collections.Counter(ratings).most_common(1)[0][0] if ratings else None


def is_reason_gap(ra, rb):
    """A/B（答案对、推理无大错）对 C/D（答案对、推理有错/缺推理）"""
    return (ra in "AB" and rb in "CD") or (ra in "CD" and rb in "AB")


def load_candidates():
    rows = []
    for f in sorted(glob.glob(DATA)):
        pf = pq.ParquetFile(f)
        for b in pf.iter_batches(batch_size=16, columns=COLS):
            for r in b.to_pylist():
                if len(r["prompt_images"] or []) != 1:
                    continue
                if (r["response_a_images"] or []) or (r["response_b_images"] or []):
                    continue
                d = json.loads(r["human_annotations"])
                ra, rb = majority(d["response_a_ratings"]), majority(d["response_b_ratings"])
                if not ra or not rb:
                    continue
                r["_ra"], r["_rb"] = ra, rb
                r["_gap"] = is_reason_gap(ra, rb)
                rows.append(r)
    return rows


def build_user(row, swapped):
    a, b = row["response_a_text"], row["response_b_text"]
    if swapped:
        a, b = b, a
    q = re.sub(r"<image_\d+>", "", row["prompt_text"] or "").strip()
    return (
        "[INPUT IMAGE FROM PROMPT:]\n<image>\n\n"
        f"[ORIGINAL PROMPT TO MODEL:]\n{q}\n\n"
        f"[RESPONSE A:]\n{a}\n\n"
        f"[RESPONSE B:]\n{b}"
    )


def call(row, swapped):
    img = row["prompt_images"][0]["bytes"]
    uri = "data:image/jpeg;base64," + base64.b64encode(img).decode()
    body = {
        "model": MODEL,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": uri}},
                {"type": "text", "text": build_user(row, swapped)},
            ]},
        ],
        "max_tokens": 220,
        "temperature": 0,
    }
    req = urllib.request.Request(
        ENDPOINT, data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=240) as resp:
            d = json.load(resp)
        text = d["choices"][0]["message"]["content"]
        usage = d.get("usage", {})
    except Exception as e:
        return {"pair_id": row["pair_id"], "swapped": swapped, "error": str(e),
                "seconds": round(time.time() - t0, 2)}
    m = re.search(r'"better_response"\s*:\s*"([AB])"', text, re.I)
    if not m:
        m = re.search(r"\bbetter_response\b[^AB]{0,20}([AB])\b", text, re.I)
    pick = m.group(1).upper() if m else None
    return {
        "pair_id": row["pair_id"], "swapped": swapped,
        "pick": pick, "parse_ok": pick is not None,
        "prompt_tokens": usage.get("prompt_tokens"),
        "output_tokens": usage.get("completion_tokens"),
        "seconds": round(time.time() - t0, 2),
        "raw": text[:800],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20)
    args = ap.parse_args()

    # 服务健康检查
    with urllib.request.urlopen("http://127.0.0.1:8080/health", timeout=15) as r:
        assert json.load(r)["model_ready"], "服务未就绪"

    pool = load_candidates()
    gaps = [r for r in pool if r["_gap"]]
    others = [r for r in pool if not r["_gap"]]
    print(f"[筛选] 干净子集 {len(pool)} 条；其中答案都对只差推理 {len(gaps)} 条")
    random.seed(20261125)
    # 优先推理链组，最多占 2/3，其余用对照组；若对照组不足，从剩余推理链组补足
    k = min(len(gaps), int(args.n * 2 / 3))
    picked = list(random.sample(gaps, k))
    used = {r["pair_id"] for r in picked}
    rest = args.n - len(picked)
    others_left = [r for r in others if r["pair_id"] not in used]
    picked += random.sample(others_left, min(rest, len(others_left)))
    used = {r["pair_id"] for r in picked}
    rest = args.n - len(picked)
    gaps_left = [r for r in gaps if r["pair_id"] not in used]
    picked += random.sample(gaps_left, min(rest, len(gaps_left)))
    random.shuffle(picked)
    print(f"[抽样] {len(picked)} 对（推理链组 {k}），正反序双评 = {2*len(picked)} 次调用\n")

    jobs = [(r, s) for r in picked for s in (False, True)]
    t0 = time.time()
    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(call, r, s) for r, s in jobs]
        for i, f in enumerate(concurrent.futures.as_completed(futs), 1):
            res = f.result()
            results.append(res)
            if i % 10 == 0 or i == len(jobs):
                print(f"  进度 {i}/{len(jobs)}", flush=True)
    wall = time.time() - t0

    # 汇总
    by_pair = collections.defaultdict(dict)
    for r in results:
        by_pair[r["pair_id"]]["swapped" if r.get("swapped") else "orig"] = r
    meta = {r["pair_id"]: r for r in picked}

    agree = 0
    total = 0
    parse_fail = 0
    flips = 0
    gap_stat = collections.defaultdict(lambda: [0, 0])
    for pid, pair in by_pair.items():
        m = meta[pid]
        for key, r in pair.items():
            if r.get("error") or not r.get("parse_ok"):
                parse_fail += 1
                continue
            # 交换序下 A 对应原始 b，B 对应原始 a
            raw_pick = r["pick"]
            if key == "swapped":
                raw_pick = "b" if raw_pick == "A" else "a"
            else:
                raw_pick = raw_pick.lower()
            ok = (raw_pick == m["chosen"])
            agree += ok
            total += 1
            tag = "推理链组" if m["_gap"] else "对照组"
            gap_stat[tag][0] += ok
            gap_stat[tag][1] += 1
        o, s = pair.get("orig", {}), pair.get("swapped", {})
        if o.get("parse_ok") and s.get("parse_ok"):
            o_raw = o["pick"].lower()
            s_raw = "b" if s["pick"] == "A" else "a"
            if o_raw != s_raw:
                flips += 1

    secs = [r["seconds"] for r in results if r.get("seconds")]
    summary = {
        "note": "简化链路试跑，忽略回答内嵌图、user 拼接自拟，不可与 MMRB2 Table 2 对比",
        "n_pairs": len(picked), "n_calls": len(jobs),
        "wall_seconds": round(wall, 1),
        "mean_call_seconds": round(sum(secs) / len(secs), 2) if secs else None,
        "max_call_seconds": max(secs) if secs else None,
        "mean_prompt_tokens": round(sum(r.get("prompt_tokens") or 0 for r in results) / max(1, len(results)), 1),
        "mean_output_tokens": round(sum(r.get("output_tokens") or 0 for r in results) / max(1, len(results)), 1),
        "parse_fail": parse_fail,
        "errors": sum(1 for r in results if r.get("error")),
        "agreement_scored": agree, "agreement_total": total,
        "agreement": round(agree / total, 4) if total else None,
        "position_flips": flips, "pairs_compared": len(by_pair),
        "flip_rate": round(flips / len(by_pair), 4) if by_pair else None,
        "by_group": {k: {"correct": v[0], "total": v[1],
                         "acc": round(v[0] / v[1], 4) if v[1] else None}
                     for k, v in gap_stat.items()},
    }
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "samples": [
            {"pair_id": r["pair_id"], "chosen": r["chosen"],
             "ratings": [r["_ra"], r["_rb"]], "gap": r["_gap"],
             "prompt_source": r["prompt_source"]} for r in picked
        ], "calls": results}, f, ensure_ascii=False, indent=2)
    print("\n=== 汇总 ===")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"\n[saved] {OUT}")


if __name__ == "__main__":
    main()
