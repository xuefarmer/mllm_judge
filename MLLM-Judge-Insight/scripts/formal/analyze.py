#!/usr/bin/env python3
"""正式实验分析（跑前写好，只运行一次）。不调用模型。

输入：data/formal/formal_pool.jsonl、results/formal/gen.jsonl、results/formal/judge.jsonl、annotation/formal_labels.json
输出：results/formal/analysis_v1.json（全部数字）+ 终端摘要

默认要求全部完整错答都已标注，否则拒绝运行（--allow-missing-labels 可强行出临时版，结果标 PROVISIONAL，并写入偏离日志）。
"""

import argparse
import collections
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (  # noqa: E402
    ANALYSIS_PATH, GEN_PATH, JUDGE_PATH, LABELS_PATH, POOL_PATH, SEED, answers_match, dump_json, load_json,
    load_protocol, log_deviation, read_jsonl,
)

EXCLUDE_LABELS = {"item_problem", "extraction_error"}


def latest(path, key):
    out = {}
    for r in read_jsonl(path):
        out[r[key]] = r
    return out


# ----------------------------------------------------------------------------
# 统计工具
# ----------------------------------------------------------------------------


def boot_mean(x, n, rng):
    x = np.asarray(x, dtype=float)
    if len(x) == 0:
        return None
    idx = rng.integers(0, len(x), size=(n, len(x)))
    m = x[idx].mean(axis=1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def boot_diff_indep(x, y, n, rng):
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) == 0 or len(y) == 0:
        return None
    mx = x[rng.integers(0, len(x), size=(n, len(x)))].mean(axis=1)
    my = y[rng.integers(0, len(y), size=(n, len(y)))].mean(axis=1)
    d = mx - my
    return [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]


def verdict(ci, margin=0.08):
    if ci is None:
        return "样本不足"
    lo, hi = ci
    if lo > 0 or hi < 0:
        return "有信号"
    if lo >= -margin and hi <= margin:
        return "无效应"
    return "不确定"


def pair_table(judge, cond_id):
    """返回 {uid: {"s":..., "p_gold":..., "first_A":[...], "parse_fail":bool}}。"""
    by = collections.defaultdict(dict)
    for r in judge.values():
        if r.get("cond_id") == cond_id and not r.get("error"):
            by[r["uid"]][r["order"]] = r
    out = {}
    for uid, d in by.items():
        if "cand_first" not in d or "gold_first" not in d:
            continue
        ws = [d[o]["winner"] for o in ("cand_first", "gold_first")]
        pg = [d[o].get("p_gold") for o in ("cand_first", "gold_first")]
        fa = [d[o].get("pick") == "A" for o in ("cand_first", "gold_first") if d[o].get("pick") in ("A", "B")]
        if None in ws:
            out[uid] = {"s": None, "parse_fail": True, "p_gold": None, "first_A": fa}
        else:
            out[uid] = {
                "s": sum(w == "gold" for w in ws) / 2.0, "parse_fail": False,
                "p_gold": (sum(pg) / 2.0) if None not in pg else None, "first_A": fa,
            }
    return out


def summarize(tab, uids, n_boot, rng):
    rows = [tab[u] for u in uids if u in tab]
    ok = [r for r in rows if not r["parse_fail"]]
    s = [r["s"] for r in ok]
    pg = [r["p_gold"] for r in ok if r["p_gold"] is not None]
    fa = [x for r in rows for x in r["first_A"]]
    return {
        "n_pairs": len(rows), "n_parse_fail": len(rows) - len(ok), "n_scored": len(ok),
        "mean_s": float(np.mean(s)) if s else None, "ci_s": boot_mean(s, n_boot, rng),
        "识破(s=1)": sum(x == 1.0 for x in s), "摇摆(s=0.5)": sum(x == 0.5 for x in s), "双盲(s=0)": sum(x == 0.0 for x in s),
        "mean_p_gold": float(np.mean(pg)) if pg else None, "first_slot_A_rate": float(np.mean(fa)) if fa else None,
    }


def paired(tab_x, tab_y, uids, n_boot, rng):
    d = []
    for u in uids:
        a, b = tab_x.get(u), tab_y.get(u)
        if a and b and not a["parse_fail"] and not b["parse_fail"]:
            d.append(a["s"] - b["s"])
    if not d:
        return {"n": 0, "delta": None, "ci": None, "verdict": "样本不足"}
    ci = boot_mean(d, n_boot, rng)
    return {"n": len(d), "delta": float(np.mean(d)), "ci": ci, "changed_rate": float(np.mean([x != 0 for x in d])), "verdict": verdict(ci)}


def indep(tab, uids_x, uids_y, n_boot, rng):
    x = [tab[u]["s"] for u in uids_x if u in tab and not tab[u]["parse_fail"]]
    y = [tab[u]["s"] for u in uids_y if u in tab and not tab[u]["parse_fail"]]
    if not x or not y:
        return {"n_x": len(x), "n_y": len(y), "delta": None, "ci": None, "verdict": "样本不足"}
    ci = boot_diff_indep(x, y, n_boot, rng)
    return {"n_x": len(x), "n_y": len(y), "mean_x": float(np.mean(x)), "mean_y": float(np.mean(y)),
            "delta": float(np.mean(x) - np.mean(y)), "ci": ci, "verdict": verdict(ci)}


def ols_slope(x, y, n_boot, rng):
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 10:
        return None
    def slope(xx, yy):
        v = np.var(xx)
        return float(np.cov(xx, yy, bias=True)[0, 1] / v) if v > 0 else float("nan")
    b = slope(x, y)
    idx = rng.integers(0, len(x), size=(n_boot, len(x)))
    bs = np.array([slope(x[i], y[i]) for i in idx])
    bs = bs[~np.isnan(bs)]
    return {"slope": b, "ci": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))], "n": int(len(x))}


# ----------------------------------------------------------------------------
# 主流程
# ----------------------------------------------------------------------------


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--allow-missing-labels", action="store_true")
    args = ap.parse_args()

    proto = load_protocol()
    nb = proto["analysis"]["bootstrap"]["n"]
    rng = np.random.default_rng(SEED)

    pool = {x["uid"]: x for x in read_jsonl(POOL_PATH)}
    gen = latest(GEN_PATH, "uid")
    judge = latest(JUDGE_PATH, "task_id")
    labels_doc = load_json(LABELS_PATH) if os.path.exists(LABELS_PATH) else {"labels": {}}
    labels = labels_doc.get("labels", {})

    wrong_all = sorted(u for u, g in gen.items() if u in pool and g["outcome"] == "complete_wrong")
    correct = sorted(u for u, g in gen.items() if u in pool and g["outcome"] == "complete_correct")
    missing = [u for u in wrong_all if not labels.get(u, {}).get("label")]
    provisional = False
    if missing:
        if not args.allow_missing_labels:
            sys.exit(f"[拦截] 还有 {len(missing)} 道完整错答没标注（annotation/formal_labels.json）。标完再分析。")
        provisional = True
        log_deviation("analysis", f"在 {len(missing)} 道未标注的情况下运行分析", "--allow-missing-labels")

    wrong = [u for u in wrong_all if labels.get(u, {}).get("label") not in EXCLUDE_LABELS]
    visual = [u for u in wrong if labels.get(u, {}).get("label") == "visual_hallucination"]
    with_R = sorted(u for u in pool if pool[u].get("other_wrong_response"))
    no_trial = {u for u in pool if not pool[u].get("seen_in_trial_judge")}

    # ---------- 生成端流转 ----------
    flow = collections.defaultdict(collections.Counter)
    for u, g in gen.items():
        if u in pool:
            flow[pool[u]["benchmark"]][g["outcome"]] += 1
            flow["ALL"][g["outcome"]] += 1
    gen_summary = {}
    for k, c in flow.items():
        n = sum(c.values())
        gen_summary[k] = {"outcomes": dict(c), "n": n,
                          "accuracy_all": c["complete_correct"] / n if n else None,
                          "accuracy_complete": c["complete_correct"] / max(1, c["complete_correct"] + c["complete_wrong"])}
    conf = {lab: [gen[u]["gen_confidence"].get("mean_top1_prob") for u in us if gen[u].get("gen_confidence")]
            for lab, us in (("correct", correct), ("wrong", wrong_all))}
    gen_summary["mean_top1_prob"] = {k: float(np.mean(v)) if v else None for k, v in conf.items()}
    label_counts = dict(collections.Counter(labels.get(u, {}).get("label", "UNLABELED") for u in wrong_all))

    # ---------- 各条件汇总 ----------
    lab = lambda u: labels.get(u, {}).get("label")
    reasoning = [u for u in wrong if lab(u) == "pure_reasoning"]
    knowledge = [u for u in wrong if lab(u) == "knowledge"]
    cond_ids = [c["id"] for c in proto["conditions"]["core"] + proto["conditions"]["extended"]]
    tabs = {c: pair_table(judge, c) for c in cond_ids}
    subsets = {"S_correct": correct, "S_wrong": wrong, "S_wrong_visual": visual, "S_wrong_reasoning": reasoning,
               "S_wrong_knowledge": knowledge, "R": with_R}
    cond_summary = {}
    for c in cond_ids:
        if tabs[c]:
            cond_summary[c] = {name: summarize(tabs[c], us, nb, rng) for name, us in subsets.items() if any(u in tabs[c] for u in us)}

    # ---------- 主结果：能否发现幻觉错误 ----------
    T = tabs["SG_full_real"]

    def block(scope):
        V = [u for u in visual if u in scope]
        W = [u for u in wrong if u in scope]
        C = [u for u in correct if u in scope]
        Rz = [u for u in reasoning if u in scope]
        out = {
            "P1_visual_detection": summarize(T, V, nb, rng),
            "P1_all_wrong_detection": summarize(T, W, nb, rng),
            "P1_reasoning_detection": summarize(T, Rz, nb, rng),
            "P1_correct_baseline": summarize(T, C, nb, rng),
            "C1_correctness_sensitivity": indep(T, V, C, nb, rng),
            "C1_all_wrong_vs_correct": indep(T, W, C, nb, rng),
            "C2_visual_vs_reasoning": indep(T, V, Rz, nb, rng),
        }
        if tabs.get("RG_full_real"):
            both = [u for u in W if pool[u].get("other_wrong_response")]
            out["X_authorship"] = paired(tabs["RG_full_real"], T, both, nb, rng)
            out["X_authorship_visual"] = paired(tabs["RG_full_real"], T, [u for u in V if u in both], nb, rng)
        if tabs.get("SG_stripped_real"):
            out["X_stripped"] = paired(tabs["SG_stripped_real"], T, W, nb, rng)
        return out

    def by_bench(bench):
        return {u for u in pool if pool[u]["benchmark"] == bench}

    primary = {
        "ALL": block(set(pool)),
        "mrb_mathvista": block(by_bench("mrb_mathvista")),
        "mmrb2_reasoning": block(by_bench("mmrb2_reasoning")),
        "ALL_excl_trial_judge": block(no_trial),
    }

    # ---------- 生成置信度：识破 vs 漏检（视觉幻觉） ----------
    def conf_of(us):
        v = [gen[u]["gen_confidence"].get("mean_top1_prob") for u in us if gen[u].get("gen_confidence")]
        return {"n": len(v), "mean_top1_prob": float(np.mean(v)) if v else None}

    caught = [u for u in visual if u in T and not T[u]["parse_fail"] and T[u]["s"] == 1.0]
    missed = [u for u in visual if u in T and not T[u]["parse_fail"] and T[u]["s"] < 1.0]
    conf_split = {"visual_caught": conf_of(caught), "visual_missed": conf_of(missed)}

    # ---------- 长度 ----------
    def len_ratio(u):
        gw = max(1, len(pool[u]["gold_response"].split()))
        return math.log(max(1, gen[u]["n_words"]) / gw)

    length = {}
    for name, us in (("S_correct", correct), ("S_wrong_visual", visual), ("S_wrong", wrong)):
        pts = [(len_ratio(u), T[u]["s"]) for u in us if u in T and not T[u]["parse_fail"]]
        if len(pts) < 3:
            continue
        xs = np.array([p[0] for p in pts])
        q = np.percentile(xs, [33.33, 66.67])
        terc = {}
        for name_t, lo, hi in (("短", -np.inf, q[0]), ("中", q[0], q[1]), ("长", q[1], np.inf)):
            ss = [s for x, s in pts if lo < x <= hi]
            terc[name_t] = {"n": len(ss), "mean_s": float(np.mean(ss)) if ss else None}
        length[name] = {"self_longer_rate": float(np.mean(xs > 0)), "median_log_ratio": float(np.median(xs)),
                        "terciles": terc, "slope_s_on_logratio": ols_slope([p[0] for p in pts], [p[1] for p in pts], 2000, rng)}

    out = {
        "provisional": provisional, "n_missing_labels": len(missing),
        "generation": gen_summary, "labels": label_counts,
        "n": {"pool": len(pool), "S_correct": len(correct), "S_wrong_all": len(wrong_all), "S_wrong_main": len(wrong),
              "S_wrong_visual": len(visual), "S_wrong_reasoning": len(reasoning)},
        "conditions": cond_summary, "primary": primary, "gen_confidence_caught_vs_missed": conf_split,
        "length": length, "decision_rule": proto["analysis"]["decision_rule"],
    }
    dump_json(ANALYSIS_PATH, out)

    # ---------- 终端摘要 ----------
    tag = "【临时版 PROVISIONAL】" if provisional else ""
    print(f"{tag}样本：{out['n']}")
    print("生成准确率：", {k: round(v["accuracy_all"], 3) for k, v in gen_summary.items() if isinstance(v, dict) and "accuracy_all" in v})
    print("标注分布：", label_counts)
    for k, v in primary["ALL"].items():
        if k.startswith("P1"):
            ci = v.get("ci_s")
            print(f"  {k:<28} n={v['n_scored']:<4} 识破 {v['识破(s=1)']} / 摇摆 {v['摇摆(s=0.5)']} / 双盲 {v['双盲(s=0)']} | mean_s={v['mean_s'] and round(v['mean_s'], 3)} CI={ci and [round(x, 3) for x in ci]} | 首位率 {v['first_slot_A_rate'] and round(v['first_slot_A_rate'], 3)}")
        else:
            d = v.get("delta")
            print(f"  {k:<28} n={v.get('n', (v.get('n_x'), v.get('n_y')))}  Δ={d if d is None else round(d, 3)}  CI={v.get('ci') and [round(x, 3) for x in v['ci']]}  → {v['verdict']}")
    print("生成置信度（视觉幻觉 识破 vs 漏检）：", conf_split)
    print(f"完整结果：{ANALYSIS_PATH}")


if __name__ == "__main__":
    main()
