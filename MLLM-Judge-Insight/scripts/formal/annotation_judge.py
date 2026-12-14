#!/usr/bin/env python3
"""把裁判原始输出接进标注页：切分 → 并行翻译 → 校验合并。不调用模型。

  python scripts/formal/annotation_judge.py prep     # 生成 annotation/translate/jsrc_XX.json
  python scripts/formal/annotation_judge.py check   # 校验各块译文行数并合并为 zh_judge.json
  python scripts/formal/annotation_judge.py stats   # 查看覆盖率

译文格式：{ "uid::order": {"judge": [逐行中文]} }，与 jsrc 逐字段等长。
"""

import glob
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import ANNOT_DIR, read_jsonl  # noqa: E402

TDIR = os.path.join(ANNOT_DIR, "translate")
GEN_SUPP = os.path.join("results", "formal", "gen_with_supp.jsonl")
JUDGE_SUPP = os.path.join("results", "formal", "judge_with_supp.jsonl")
N_CHUNKS = 24


def judge_pairs():
    gen = {r["uid"]: r for r in read_jsonl(GEN_SUPP)}
    wrong = {u for u, g in gen.items() if g["outcome"] == "complete_wrong"}
    rows = {}
    for r in read_jsonl(JUDGE_SUPP):
        if r["uid"] not in wrong or r.get("cond_id", "SG_full_real") != "SG_full_real":
            continue
        key = f"{r['uid']}::{r['order']}"
        rows[key] = {
            "judge": (r.get("raw_text") or "").split("\n"),
            "_order": r["order"],
            "_pick": r.get("pick"),
            "_winner": r.get("winner"),
            "_finish": r.get("finish_reason"),
        }
    return rows


def prep():
    os.makedirs(TDIR, exist_ok=True)
    rows = judge_pairs()
    keys = sorted(rows)
    total = sum(sum(len(x) for x in rows[k]["judge"]) for k in keys)
    acc, buckets = 0, [dict() for _ in range(N_CHUNKS)]
    for k in keys:
        i = min(N_CHUNKS - 1, int(acc / total * N_CHUNKS))
        buckets[i][k] = {"judge": rows[k]["judge"]}
        acc += sum(len(x) for x in rows[k]["judge"])
    for i, b in enumerate(buckets):
        with open(os.path.join(TDIR, f"jsrc_{i:02d}.json"), "w", encoding="utf-8") as f:
            json.dump(b, f, ensure_ascii=False, indent=1)
    print(f"[prep] {len(keys)} 条裁判输出 / {total} 字符 / {N_CHUNKS} 块")
    for i, b in enumerate(buckets):
        print(f"  jsrc_{i:02d}.json  {len(b):>3} 条  {sum(sum(len(x) for x in v['judge']) for v in b.values()):>6} 字符")


def check():
    src = {}
    for f in sorted(glob.glob(os.path.join(TDIR, "jsrc_*.json"))):
        src.update(json.load(open(f, encoding="utf-8")))
    merged, problems = {}, []
    for f in sorted(glob.glob(os.path.join(TDIR, "jzh_*.json"))):
        try:
            z = json.load(open(f, encoding="utf-8"))
        except Exception as e:
            problems.append(f"{os.path.basename(f)} 非法 JSON: {e}")
            continue
        for k, v in z.items():
            if k not in src:
                problems.append(f"{os.path.basename(f)} 多余键 {k}")
                continue
            for fld, lines in src[k].items():
                if fld not in v or len(v[fld]) != len(lines):
                    problems.append(f"{os.path.basename(f)} {k}.{fld} 行数 {len(v.get(fld, []))} != {len(lines)}")
            merged[k] = v
    missing = sorted(set(src) - set(merged))
    cjk = re.compile(r"[\u4e00-\u9fff]")
    tot = hit = 0
    for k, v in merged.items():
        for a, b in zip(src[k]["judge"], v.get("judge", [])):
            if re.search(r"[A-Za-z]{4,}\s+[A-Za-z]{3,}\s+[A-Za-z]{3,}", a):
                tot += 1
                hit += bool(cjk.search(b))
    print(f"[check] 源文件 {len(src)} 条，译文 {len(merged)} 条，缺失 {len(missing)} 条")
    print(f"[check] 英文句 {tot} 行，译出中文 {hit} 行（{100*hit/max(1,tot):.1f}%）")
    if problems:
        print("[check] 问题：")
        for p in problems[:30]:
            print("  ", p)
    if missing:
        print("[check] 缺失示例：", missing[:10])
    if not problems and not missing:
        with open(os.path.join(TDIR, "zh_judge.json"), "w", encoding="utf-8") as f:
            json.dump(merged, f, ensure_ascii=False, indent=1)
        print(f"[check] OK → {os.path.join(TDIR, 'zh_judge.json')}")
    else:
        sys.exit(1)


def stats():
    p = os.path.join(TDIR, "zh_judge.json")
    if not os.path.exists(p):
        print("尚无 zh_judge.json")
        return
    z = json.load(open(p, encoding="utf-8"))
    print(f"[stats] {len(z)} 条裁判输出译文，覆盖 {len({k.split('::')[0] for k in z})} 道题")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "stats"
    {"prep": prep, "check": check, "stats": stats}[cmd]()
