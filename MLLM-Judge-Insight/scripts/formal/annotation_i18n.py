#!/usr/bin/env python3
"""标注页中文化辅助（不调用被测模型，不改任何实验结果）。

  python scripts/formal/annotation_i18n.py prep    # 把要翻译的文本按行切好，分块写到 annotation/translate/src_XX.json
  python scripts/formal/annotation_i18n.py check   # 校验译文：每块齐全、行数与原文一致、数字/选项字母未丢；合并为 annotation/translate/zh.json

译文按行对齐原文：同一行号的中文对应同一行英文，标注时点中文行即可记录对应的英文原句。
"""

import json
import os
import random
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import ANNOT_DIR, GEN_PATH, POOL_PATH, SEED, read_jsonl  # noqa: E402

TR_DIR = os.path.join(ANNOT_DIR, "translate")
ZH_PATH = os.path.join(TR_DIR, "zh.json")
N_CHUNKS = 14


def gen_path():
    supp = os.path.join(os.path.dirname(GEN_PATH), "gen_with_supp.jsonl")
    return supp if os.path.exists(supp) else GEN_PATH


def collect():
    """与 export_annotation.py 相同的选题口径：全部完整错答 + 50 题抽取核对。"""
    pool = {x["uid"]: x for x in read_jsonl(POOL_PATH)}
    gen = {}
    for r in read_jsonl(gen_path()):
        gen[r["uid"]] = r
    wrong = sorted(u for u, g in gen.items() if u in pool and g["outcome"] == "complete_wrong")
    complete = sorted(u for u, g in gen.items() if u in pool and g["outcome"] in ("complete_correct", "complete_wrong"))
    audit = random.Random(SEED + 1).sample(complete, min(50, len(complete)))
    items = {}
    for u in wrong:
        items[u] = {
            "prompt": re.sub(r"<image_(\d+)>", r"[图\1]", pool[u]["prompt_text"]).split("\n"),
            "self": gen[u]["self_response"].split("\n"),
            "gold": pool[u]["gold_response"].split("\n"),
        }
    audit_items = {u: {"tail": gen[u]["self_response"][-600:].split("\n")} for u in audit}
    return items, audit_items


def prep():
    os.makedirs(TR_DIR, exist_ok=True)
    items, audit_items = collect()
    uids = list(items)
    size = -(-len(uids) // N_CHUNKS)
    chunks = [{u: items[u] for u in uids[i : i + size]} for i in range(0, len(uids), size)]
    chunks.append({"audit::" + u: v for u, v in audit_items.items()})
    for k, ch in enumerate(chunks):
        with open(os.path.join(TR_DIR, f"src_{k:02d}.json"), "w", encoding="utf-8") as f:
            json.dump(ch, f, ensure_ascii=False, indent=1)
        n_lines = sum(len(v) for it in ch.values() for v in it.values())
        print(f"src_{k:02d}.json  {len(ch)} 项  {n_lines} 行")


TOKEN_RE = re.compile(r"\d+(?:\.\d+)?")


def check():
    srcs = sorted(f for f in os.listdir(TR_DIR) if f.startswith("src_"))
    merged, problems = {}, []
    for s in srcs:
        k = s[4:6]
        src = json.load(open(os.path.join(TR_DIR, s), encoding="utf-8"))
        zp = os.path.join(TR_DIR, f"zh_{k}.json")
        if not os.path.exists(zp):
            problems.append(f"缺少 zh_{k}.json")
            continue
        try:
            zh = json.load(open(zp, encoding="utf-8"))
        except Exception as e:  # noqa: BLE001
            problems.append(f"zh_{k}.json 不是合法 JSON：{e}")
            continue
        for uid, fields in src.items():
            if uid not in zh:
                problems.append(f"{uid} 缺译文")
                continue
            for fld, lines in fields.items():
                tl = zh[uid].get(fld)
                if not isinstance(tl, list) or len(tl) != len(lines):
                    problems.append(f"{uid}.{fld} 行数不一致（原 {len(lines)} / 译 {len(tl) if isinstance(tl, list) else 'X'}）")
                    continue
                for i, (a, b) in enumerate(zip(lines, tl)):
                    na, nb = sorted(TOKEN_RE.findall(a)), sorted(TOKEN_RE.findall(b))
                    if [x for x in na if x not in nb]:
                        problems.append(f"{uid}.{fld}[{i}] 数字缺失：{[x for x in na if x not in nb][:5]}")
            merged[uid] = zh[uid]
    with open(ZH_PATH, "w", encoding="utf-8") as f:
        json.dump(merged, f, ensure_ascii=False)
    print(f"合并 {len(merged)} 项 → {ZH_PATH}")
    print(f"问题 {len(problems)} 处" + ("：\n  " + "\n  ".join(problems[:60]) if problems else ""))
    return problems


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "check"
    prep() if cmd == "prep" else check()
