#!/usr/bin/env python3
"""批二读数分析（protocol_v1_amend5 预登记指标 P5/P6/P7 + 次要读数）。只读 results/formal/readout/*.jsonl。"""

import json
import os
import sys
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from replay_common import BASE  # noqa: E402

D = os.path.join(BASE, "results", "formal", "readout")
RNG = np.random.default_rng(20261201)
B = 10000
SRC = ["mmrb2_reasoning", "mrb_mathvista"]


def rd(name):
    p = os.path.join(D, f"{name}.jsonl")
    return [json.loads(l) for l in open(p, encoding="utf-8")] if os.path.exists(p) else []


def boot(vals):
    v = np.asarray([x for x in vals if x is not None and not np.isnan(x)], float)
    if len(v) == 0:
        return {"n": 0}
    idx = RNG.integers(0, len(v), (B, len(v)))
    m = v[idx].mean(1)
    return {"n": int(len(v)), "mean": float(v.mean()), "ci95": [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]}


def boot_diff(a, b):
    """题内配对的两个量之差：a、b 为同长列表。"""
    pairs = [(x, y) for x, y in zip(a, b) if x is not None and y is not None]
    return boot([x - y for x, y in pairs])


def logit(p, eps=1e-6):
    p = min(max(p, eps), 1 - eps)
    return float(np.log(p / (1 - p)))


def spearman(x, y):
    from scipy.stats import spearmanr
    if len(x) < 5:
        return None
    r = spearmanr(x, y)
    return {"rho": float(r.correlation), "p": float(r.pvalue), "n": len(x)}


def main(include_dev=False):
    keep = (lambda r: True) if include_dev else (lambda r: not r.get("dev_explored"))
    r1 = [r for r in rd("r1_pre") if keep(r)]
    post = [r for r in rd("r1_post") if keep(r)]
    r2 = [r for r in rd("r2_transplant") if keep(r)]
    r3 = [r for r in rd("r3_belief") if keep(r)]
    out = {"include_dev": include_dev, "n_records": {"r1_pre": len(r1), "r1_post": len(post), "r2": len(r2), "r3": len(r3)}}

    # ---------- 冻结裁决（来自记录里携带的 frozen_winner）
    frozen = defaultdict(dict)
    for r in r1:
        if r["prefix"] == "primary":
            frozen[r["uid"]][r["order"]] = r["frozen_winner"]
    meta = {r["uid"]: (r["source"], r["outcome"], r["in_W"]) for r in r1}

    # ---------- P5：写评语前的顺序效应（W）
    pre = defaultdict(dict)
    for r in r1:
        pre[(r["uid"], r["prefix"])][r["order"]] = r["p_gold"]
    for s in SRC:
        for grp in ("W", "correct"):
            us = [u for u, (src, oc, inW) in meta.items() if src == s and ((grp == "W" and inW) or (grp == "correct" and oc == "complete_correct"))]
            res = {}
            for pfx in ("primary", "secondary"):
                a = [pre[(u, pfx)].get("gold_first") for u in us]
                b = [pre[(u, pfx)].get("cand_first") for u in us]
                ab = [None if x is None else float(x >= 0.5) for x in a]
                bb = [None if x is None else float(x >= 0.5) for x in b]
                res[pfx] = {
                    "pre_p_gold_gold_first": boot(a), "pre_p_gold_cand_first": boot(b),
                    "pre_order_effect_p": boot_diff(a, b), "pre_order_effect_argmax": boot_diff(ab, bb),
                }
            fa = [None if frozen[u].get("gold_first") is None else float(frozen[u]["gold_first"] == "gold") for u in us]
            fb = [None if frozen[u].get("cand_first") is None else float(frozen[u]["cand_first"] == "gold") for u in us]
            res["frozen_order_effect"] = boot_diff(fa, fb)
            # 差值之差（主前缀 argmax 口径 vs 冻结）
            pa = [pre[(u, "primary")].get("gold_first") for u in us]
            pb = [pre[(u, "primary")].get("cand_first") for u in us]
            dpre = [None if (x is None or y is None) else float(x >= .5) - float(y >= .5) for x, y in zip(pa, pb)]
            dfz = [None if (x is None or y is None) else x - y for x, y in zip(fa, fb)]
            res["P5_pre_minus_frozen_order_effect"] = boot_diff(dpre, dfz)
            out.setdefault("P5", {}).setdefault(s, {})[grp] = res

    # ---------- 次要：写评语前 argmax 与冻结最终裁决一致率；前缀一致率；R1_post 平台一致
    sec = {}
    for s in SRC:
        for oc in ("complete_wrong", "complete_correct"):
            for o in ("cand_first", "gold_first"):
                rows = [r for r in r1 if r["source"] == s and r["outcome"] == oc and r["order"] == o and r["prefix"] == "primary" and r["frozen_winner"]]
                agree = [float((r["p_gold"] >= .5) == (r["frozen_winner"] == "gold")) for r in rows]
                sec[f"{s}|{oc}|{o}|pre_agree_final"] = boot(agree)
    pair = defaultdict(dict)
    for r in r1:
        pair[(r["uid"], r["order"])][r["prefix"]] = r["p_gold"] >= .5
    sec["prefix_agreement"] = boot([float(v["primary"] == v["secondary"]) for v in pair.values() if len(v) == 2])
    sec["r1_post_agree_frozen"] = boot([float((r["p_gold"] >= .5) == (r["frozen_winner"] == "gold")) for r in post if r["frozen_winner"]])
    out["secondary_R1"] = sec

    # ---------- P6：评语移植（摇摆题）
    for s in SRC:
        res = {}
        for kind in ("swing", "stable"):
            us = [u for u, (src, oc, inW) in meta.items() if src == s and len(frozen[u]) == 2
                  and ((frozen[u]["cand_first"] != frozen[u]["gold_first"]) == (kind == "swing"))]
            uset = set(us)
            per = defaultdict(list)
            per_lit = defaultdict(list)
            per_clean = defaultdict(list)
            for r in r2:
                if r["uid"] not in uset:
                    continue
                if r["variant"] == "relabeled" and r["follows_critique"] is not None:
                    per[r["uid"]].append(float(r["follows_critique"]))
                    if not r.get("resid_letters"):
                        per_clean[r["uid"]].append(float(r["follows_critique"]))
                if r["variant"] == "verbatim" and r["follows_literal_letter"] is not None:
                    per_lit[r["uid"]].append(float(r["follows_literal_letter"]))
            res[kind] = {
                "P6_follow_critique_relabeled": boot([np.mean(v) for v in per.values()]),
                "follow_critique_relabeled_no_residual": boot([np.mean(v) for v in per_clean.values()]),
                "verbatim_follow_literal_letter": boot([np.mean(v) for v in per_lit.values()]),
            }
        out.setdefault("P6", {})[s] = res

    # ---------- P7：答案信念（W）
    bel = defaultdict(dict)
    for r in r3:
        bel[r["uid"]][r["order"] or "withheld"] = r["belief_gold"]
    for s in SRC:
        us = [u for u in bel if meta.get(u, (None,))[0] == s and "withheld" in bel[u]]
        dgf = [logit(bel[u]["gold_first"]) - logit(bel[u]["withheld"]) if "gold_first" in bel[u] else None for u in us]
        dcf = [logit(bel[u]["cand_first"]) - logit(bel[u]["withheld"]) if "cand_first" in bel[u] else None for u in us]
        x, y = [], []
        for u in us:
            for o in ("cand_first", "gold_first"):
                if o in bel[u] and frozen[u].get(o):
                    x.append(bel[u][o])
                    y.append(float(frozen[u][o] == "gold"))
        out.setdefault("P7", {})[s] = {
            "belief_gold_withheld": boot([bel[u]["withheld"] for u in us]),
            "delta_logit_gold_first": boot(dgf), "delta_logit_cand_first": boot(dcf),
            "delta_mean_two_orders": boot([None if (a is None or b is None) else (a + b) / 2 for a, b in zip(dgf, dcf)]),
            "P7_order_diff": boot_diff(dgf, dcf),
            "spearman_belief_in_context_vs_frozen_pick": spearman(x, y),
            "spearman_belief_withheld_vs_frozen_pick_rate": spearman(
                [bel[u]["withheld"] for u in us],
                [np.mean([float(frozen[u][o] == "gold") for o in frozen[u]]) if frozen[u] else np.nan for u in us]),
        }
    return out


if __name__ == "__main__":
    res = {"main_excl_dev": main(False), "sensitivity_incl_dev": main(True)}
    p = os.path.join(D, "readout_analysis.json")
    json.dump(res, open(p, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("写入", p)
