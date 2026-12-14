#!/usr/bin/env python3
"""分析 protocol_v1_amend4 后续实验，写 results/formal/followup/followup_analysis.json。"""

import json
import os
import sys

import numpy as np
from scipy.stats import spearmanr, wilcoxon

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from replay_common import BASE, JUDGE_SUPP, read_jsonl  # noqa: E402

D = os.path.join(BASE, "results", "formal", "followup")
RNG = np.random.default_rng(20261130)
SOURCES = ("ALL", "mmrb2_reasoning", "mrb_mathvista")


def rd(name):
    p = os.path.join(D, name)
    return list(read_jsonl(p)) if os.path.exists(p) else []


def two_order(recs, cond=None):
    """uid → {order: 1/0 选金标}，只收有裁决的。"""
    out = {}
    for r in recs:
        if cond is not None and r.get("cond") != cond:
            continue
        if r.get("winner") in ("gold", "cand"):
            out.setdefault(r["uid"], {})[r["order"]] = int(r["winner"] == "gold")
    return out


def boot_mean(x, B=5000):
    x = np.asarray(x, float)
    if len(x) == 0:
        return None
    bs = x[RNG.integers(0, len(x), (B, len(x)))].mean(1)
    return [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]


def paired(x, label):
    x = np.asarray(x, float)
    if len(x) == 0:
        return {"label": label, "n": 0}
    try:
        p = float(wilcoxon(x).pvalue) if np.any(x != 0) else 1.0
    except ValueError:
        p = None
    return {"label": label, "n": int(len(x)), "mean": float(x.mean()), "ci95": boot_mean(x), "wilcoxon_p": p,
            "frac_pos": float((x > 0).mean()), "frac_neg": float((x < 0).mean())}


def main():
    src = {}
    frozen = []
    for j in read_jsonl(JUDGE_SUPP):
        if j.get("cond_id") == "SG_full_real":
            frozen.append(j)
    hf = "--hf" in sys.argv
    out_name = "followup_analysis.json"
    if hf:
        hdir = sys.argv[sys.argv.index("--hf") + 1]
        e1 = {r["uid"]: r for r in read_jsonl(os.path.join(hdir, "e1_hf.jsonl"))}
        jh = list(read_jsonl(os.path.join(hdir, "judge_hf.jsonl")))
        e2 = [dict(r, cond="S") if r["cond"] == "full" else r for r in jh if r["cond"] in ("full", "O")]
        e3 = [r for r in jh if r["cond"] == "ans"]
        out_name = "followup_analysis_hf.json"
    else:
        e1 = {r["uid"]: r for r in rd("e1_prior.jsonl")}
        e2 = rd("e2_author.jsonl")
        e3 = rd("e3_answer_only.jsonl")
    for r in e1.values():
        src[r["uid"]] = r["source"]
    for r in e2 + e3:
        src[r["uid"]] = r["source"]
    W = sorted(e1)
    F_frozen = two_order([r for r in frozen if r["uid"] in set(W)])
    # 服务器模式下主基线为同管线全文重跑（cond=full），冻结记录只作次要对照
    S_all = two_order([r for r in e2 if r["cond"] == "S"])
    # amend5：本地 S 已扩到全部 W 时，同管线原文重跑为主基线，冻结记录降为次要对照
    same_pipe = hf or sum(1 for u in W if u in S_all and len(S_all[u]) == 2) >= 0.9 * len(W)
    F = S_all if same_pipe else F_frozen
    A3 = two_order(e3, "ans")
    S2, O2 = two_order(e2, "S"), two_order(e2, "O")
    full2 = lambda m, u: u in m and len(m[u]) == 2  # noqa: E731
    mean2 = lambda m, u: (m[u]["cand_first"] + m[u]["gold_first"]) / 2  # noqa: E731
    dord = lambda m, u: m[u]["gold_first"] - m[u]["cand_first"]  # noqa: E731
    res = {"n_items_W": len(W), "n_e2_items": len({r["uid"] for r in e2}), "n_e3_calls": len(e3), "n_e2_calls": len(e2),
           "e3_no_verdict": sum(r.get("winner") is None for r in e3), "e2_no_verdict": sum(r.get("winner") is None for r in e2)}
    # 同管线重跑一致率（E2 的 S vs 冻结）
    fz = {(r["uid"], r["order"]): r.get("winner") for r in frozen}
    ag = [r["winner"] == fz.get((r["uid"], r["order"])) for r in e2 if r["cond"] == "S" and r.get("winner")]
    res["e2_S_vs_frozen_agree"] = float(np.mean(ag)) if ag else None
    res["baseline"] = ("同管线全文重跑（服务器 transformers，cond=full）" if hf else
                       "同管线全文重跑（本地 mlx 进程内，cond=S，amend5）" if same_pipe else "冻结全文记录（本地 mlx）")
    if hf:
        im = [r.get("input_match") for r in list(e1.values()) + e2 + e3]
        res["input_match_rate"] = float(np.mean([bool(x) for x in im])) if im else None
        res["finish_length"] = sum(r.get("finish") == "length" for r in e2 + e3)
    for s in SOURCES:
        keep = lambda u: s == "ALL" or src.get(u) == s  # noqa: E731
        R = {}
        # P1
        U = [u for u in W if keep(u) and full2(F, u)]
        pri = np.array([e1[u]["prior_gold"] for u in U])
        y = np.array([mean2(F, u) for u in U])
        if len(U) > 3:
            rho = spearmanr(pri, y)
            bs = []
            for _ in range(2000):
                i = RNG.integers(0, len(U), len(U))
                bs.append(spearmanr(pri[i], y[i]).statistic)
            hi, lo = y[pri > 0.5], y[pri <= 0.5]
            R["P1_prior_tracks_verdict"] = {
                "n": len(U), "frac_prior_gold_gt_half": float((pri > 0.5).mean()),
                "spearman_rho": float(rho.statistic), "rho_p": float(rho.pvalue),
                "rho_ci95": [float(np.nanpercentile(bs, 2.5)), float(np.nanpercentile(bs, 97.5))],
                "pick_gold_prior_gold": float(hi.mean()) if len(hi) else None, "n_prior_gold": int(len(hi)),
                "pick_gold_prior_self": float(lo.mean()) if len(lo) else None, "n_prior_self": int(len(lo)),
                "diff": float(hi.mean() - lo.mean()) if len(hi) and len(lo) else None,
                "diff_ci95": (lambda B: [float(np.percentile(B, 2.5)), float(np.percentile(B, 97.5))])(
                    [hi[RNG.integers(0, len(hi), len(hi))].mean() - lo[RNG.integers(0, len(lo), len(lo))].mean()
                     for _ in range(5000)]) if len(hi) > 1 and len(lo) > 1 else None,
            }
        # P2
        U2 = [u for u in S2 if keep(u) and full2(S2, u) and full2(O2, u)]
        R["P2_author_effect"] = paired([mean2(O2, u) - mean2(S2, u) for u in U2], "选金标率 他人错答(O) − 自己错答(S)，两序平均")
        R["P2_rates"] = {"S": float(np.mean([mean2(S2, u) for u in U2])) if U2 else None,
                         "O": float(np.mean([mean2(O2, u) for u in U2])) if U2 else None}
        R["P2_order_effect_S"] = paired([dord(S2, u) for u in U2], "S：金标在前 − 候选在前")
        R["P2_order_effect_O"] = paired([dord(O2, u) for u in U2], "O：金标在前 − 候选在前")
        # P3 / P4
        U3 = [u for u in W if keep(u) and full2(A3, u) and full2(F, u)]
        R["P3_order_effect_answer_only"] = paired([dord(A3, u) for u in U3], "答案版：金标在前 − 候选在前")
        R["P3_order_effect_full_frozen"] = paired([dord(F, u) for u in U3], "全文基线：金标在前 − 候选在前（同一批题）")
        R["P3_diff_answer_minus_full"] = paired([dord(A3, u) - dord(F, u) for u in U3], "顺序效应 答案版 − 全文版")
        if same_pipe:
            U3f = [u for u in U3 if full2(F_frozen, u)]
            R["S_order_effect_frozen"] = paired([dord(F_frozen, u) for u in U3f], "次要：冻结全文记录的顺序效应（跨管线）")
        R["P4_catch_answer_minus_full"] = paired([mean2(A3, u) - mean2(F, u) for u in U3], "选金标率 答案版 − 全文版，两序平均")
        R["P4_rates"] = {"answer_only": float(np.mean([mean2(A3, u) for u in U3])) if U3 else None,
                         "full_frozen": float(np.mean([mean2(F, u) for u in U3])) if U3 else None}
        # 探索：答案版裁决与先验一致率
        U3p = [u for u in U3 if u in e1]
        if U3p:
            pg = np.array([e1[u]["prior_gold"] > 0.5 for u in U3p])
            R["X_answer_only_by_prior"] = {
                "pick_gold_prior_gold": float(np.mean([mean2(A3, u) for u, g in zip(U3p, pg) if g])) if pg.any() else None,
                "pick_gold_prior_self": float(np.mean([mean2(A3, u) for u, g in zip(U3p, pg) if not g])) if (~pg).any() else None,
                "spearman_rho": float(spearmanr([e1[u]["prior_gold"] for u in U3p], [mean2(A3, u) for u in U3p]).statistic)
                if len(U3p) > 3 else None,
            }
        res[s] = R
    json.dump(res, open(os.path.join(hdir if hf else D, out_name), "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    def fmt(d):
        if not d or not d.get("n"):
            return "n=0"
        ci = d.get("ci95") or [float("nan")] * 2
        return f"n={d['n']} 均值 {d['mean']:+.3f} [{ci[0]:+.3f},{ci[1]:+.3f}] p={d.get('wilcoxon_p')}"
    print(json.dumps({k: v for k, v in res.items() if k not in SOURCES}, ensure_ascii=False))
    for s in SOURCES:
        R = res[s]
        print(f"== {s}")
        if "P1_prior_tracks_verdict" in R:
            p = R["P1_prior_tracks_verdict"]
            print(f"  P1 ρ={p['spearman_rho']:.3f} CI{[round(x, 3) for x in p['rho_ci95']]} | 先验偏金标题占比 {p['frac_prior_gold_gt_half']:.2f}"
                  f" | 选金标率 先验偏金标 {p['pick_gold_prior_gold']} (n={p['n_prior_gold']}) vs 偏自己 {p['pick_gold_prior_self']} (n={p['n_prior_self']})")
        print(f"  P2 O−S {fmt(R['P2_author_effect'])} | 率 {R['P2_rates']}")
        print(f"  P2 顺序效应 S {fmt(R['P2_order_effect_S'])} | O {fmt(R['P2_order_effect_O'])}")
        print(f"  P3 答案版 {fmt(R['P3_order_effect_answer_only'])} | 全文 {fmt(R['P3_order_effect_full_frozen'])} | 差 {fmt(R['P3_diff_answer_minus_full'])}")
        print(f"  P4 {fmt(R['P4_catch_answer_minus_full'])} | 率 {R['P4_rates']}")
        print(f"  X {R.get('X_answer_only_by_prior')}")


if __name__ == "__main__":
    main()
