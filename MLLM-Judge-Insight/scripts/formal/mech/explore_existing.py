#!/usr/bin/env python3
"""只用已有记录的探索性分析（protocol_v1_amend4 exploratory_zero_compute），不调用模型。

A 子任务分层：答对 / 答错 × 两序的选金标率
B MMRB2 按金标作者分层：答对题上的选金标率（自我/写法偏好）
C 以答对题为基线（位置 + 自我偏好），答错题上的选金标率超出基线多少
D 裁判评语的判定依据：指责对方答错 / 称两者都对 / 其他（句子级规则，粗分类）
输出 results/formal/followup/explore_existing.json
"""

import collections
import json
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from common import BASE, POOL_PATH, read_jsonl  # noqa: E402

OUT = os.path.join(BASE, "results", "formal", "followup", "explore_existing.json")
RNG = np.random.default_rng(20261130)
ERR = re.compile(r"\b(incorrect|wrong|error|errors|mistake|mistaken|inaccurate|misidentif\w*|miscount\w*|misinterpret\w*|"
                 r"fails? to|flawed|contradict\w*|not correct|is not accurate)\b", re.I)
BOTH = re.compile(r"\bboth\b[^.]{0,80}\b(correct|accurate|right|same (final )?answer|arrive|reach|identify)", re.I)


def boot_ci(x, B=4000):
    x = np.asarray(x, float)
    if len(x) < 2:
        return None
    bs = x[RNG.integers(0, len(x), (B, len(x)))].mean(1)
    return [round(float(np.percentile(bs, 2.5)), 3), round(float(np.percentile(bs, 97.5)), 3)]


def label_names(tag):
    return (("Response A", "Response B"), ("Assistant A", "Assistant B")) if tag else None


def accuses(text, letter):
    """句子同时提到某一方（A/B）且含出错类词，且没有同时提到另一方。"""
    other = "B" if letter == "A" else "A"
    n = 0
    for s in re.split(r"(?<=[.!?])\s+|\n+", text):
        has_me = re.search(rf"\b(Response|Assistant|Answer)\s+{letter}\b", s)
        has_other = re.search(rf"\b(Response|Assistant|Answer)\s+{other}\b", s)
        if has_me and not has_other and ERR.search(s):
            n += 1
    return n > 0


def main():
    pool = {p["uid"]: p for p in read_jsonl(POOL_PATH)}
    gen = {g["uid"]: g for g in read_jsonl(os.path.join(BASE, "results", "formal", "gen_with_supp.jsonl"))}
    audit = json.load(open(os.path.join(BASE, "results", "formal", "mech", "mathvista_label_audit.json"), encoding="utf-8"))
    bad = {a["uid"] for a in audit if a["outcome"] == "complete_wrong" and not a["mrb_gt_ok"]}
    J = [j for j in read_jsonl(os.path.join(BASE, "results", "formal", "judge_with_supp.jsonl"))
         if j.get("cond_id") == "SG_full_real" and j["uid"] not in bad and j.get("winner") in ("gold", "cand")]
    d = collections.defaultdict(dict)
    for j in J:
        d[j["uid"]][j["order"]] = int(j["winner"] == "gold")
    U = [u for u, v in d.items() if len(v) == 2]
    oc = lambda u: "wrong" if gen[u]["outcome"] == "complete_wrong" else "correct"  # noqa: E731
    res = {"n_uids": len(U), "excluded": sorted(bad)}

    # A 子任务分层
    A = {}
    for key_name, keyf in (("sub_source", lambda u: (pool[u]["benchmark"], str(pool[u].get("sub_source")))),
                           ("sub_task", lambda u: (pool[u]["benchmark"], str(pool[u].get("sub_task"))))):
        g = collections.defaultdict(lambda: collections.defaultdict(list))
        for u in U:
            g[keyf(u)][oc(u)].append((d[u]["cand_first"], d[u]["gold_first"]))
        rows = []
        for k, v in sorted(g.items(), key=lambda kv: -sum(len(x) for x in kv[1].values())):
            row = {"group": "/".join(str(x) for x in k)}
            for o in ("correct", "wrong"):
                arr = np.array(v.get(o, []))
                row[f"n_{o}"] = int(len(arr))
                if len(arr):
                    row[f"{o}_cf"] = round(float(arr[:, 0].mean()), 3)
                    row[f"{o}_gf"] = round(float(arr[:, 1].mean()), 3)
            rows.append(row)
        A[key_name] = rows
    res["A_by_subgroup"] = A

    # B MMRB2 按金标作者
    gb = collections.defaultdict(lambda: collections.defaultdict(list))
    for u in U:
        if pool[u]["benchmark"] == "mmrb2_reasoning":
            gb[str(pool[u].get("gold_model"))][oc(u)].append((d[u]["cand_first"] + d[u]["gold_first"]) / 2)
    res["B_mmrb2_by_gold_model"] = [
        {"gold_model": k, **{f"n_{o}": len(v.get(o, [])) for o in ("correct", "wrong")},
         **{f"pick_gold_{o}": round(float(np.mean(v[o])), 3) for o in ("correct", "wrong") if v.get(o)}}
        for k, v in sorted(gb.items(), key=lambda kv: -sum(len(x) for x in kv[1].values()))]

    # C 答对题为基线：位置 + 自我偏好；答错题超出基线（按来源 × 顺序；基线为同来源答对题的选金标率）
    C = {}
    for b in ("mmrb2_reasoning", "mrb_mathvista"):
        for o in ("cand_first", "gold_first"):
            base = [d[u][o] for u in U if pool[u]["benchmark"] == b and oc(u) == "correct"]
            obs = [d[u][o] for u in U if pool[u]["benchmark"] == b and oc(u) == "wrong"]
            bm, om = float(np.mean(base)), float(np.mean(obs))
            bs = [np.mean(RNG.choice(obs, len(obs))) - np.mean(RNG.choice(base, len(base))) for _ in range(4000)]
            C[f"{b}|{o}"] = {"baseline_correct": round(bm, 3), "observed_wrong": round(om, 3),
                             "excess": round(om - bm, 3), "ci95": [round(float(np.percentile(bs, 2.5)), 3),
                                                                     round(float(np.percentile(bs, 97.5)), 3)],
                             "n_correct": len(base), "n_wrong": len(obs)}
    res["C_excess_over_correct_baseline"] = C

    # D 评语判定依据（逐条调用，按 uid 两序平均后汇总）
    D = collections.defaultdict(lambda: collections.defaultdict(list))
    for j in J:
        u = j["uid"]
        if u not in U:
            continue
        cf = j["order"] == "cand_first"
        gold_letter, cand_letter = ("B", "A") if cf else ("A", "B")
        t = j.get("raw_text") or ""
        acc_gold, acc_cand = accuses(t, gold_letter), accuses(t, cand_letter)
        both = bool(BOTH.search(t))
        if acc_gold and not acc_cand:
            cat = "指责金标答错"
        elif acc_cand and not acc_gold:
            cat = "指责候选答错"
        elif acc_gold and acc_cand:
            cat = "两边都指出错误"
        elif both:
            cat = "称两者都对/一致"
        else:
            cat = "未指出对错（写法/详尽度等）"
        key = (pool[u]["benchmark"], oc(u), j["winner"])
        D[key][cat].append(1)
    res["D_reason_basis"] = {
        "|".join(k): {c: len(v) for c, v in sorted(cats.items(), key=lambda kv: -len(kv[1]))}
        for k, cats in sorted(D.items())}
    json.dump(res, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    print("== A 子来源（选金标率：答对 cf/gf | 答错 cf/gf）")
    for r in A["sub_source"]:
        print(f"  {r['group']:<40} 答对 n={r['n_correct']:>3} {r.get('correct_cf', '-')}/{r.get('correct_gf', '-')}"
              f" | 答错 n={r['n_wrong']:>3} {r.get('wrong_cf', '-')}/{r.get('wrong_gf', '-')}")
    print("== A 子任务（只列 n_wrong≥8）")
    for r in A["sub_task"]:
        if r["n_wrong"] >= 8:
            print(f"  {r['group']:<50} 答对 n={r['n_correct']:>3} {r.get('correct_cf', '-')}/{r.get('correct_gf', '-')}"
                  f" | 答错 n={r['n_wrong']:>3} {r.get('wrong_cf', '-')}/{r.get('wrong_gf', '-')}")
    print("== B MMRB2 金标作者", json.dumps(res["B_mmrb2_by_gold_model"], ensure_ascii=False))
    print("== C 超出答对基线")
    for k, v in C.items():
        print(f"  {k:<32} 基线 {v['baseline_correct']} 观测 {v['observed_wrong']} 超出 {v['excess']:+} {v['ci95']}")
    print("== D 评语依据")
    for k, v in res["D_reason_basis"].items():
        print(f"  {k:<40} {v}")


if __name__ == "__main__":
    main()
