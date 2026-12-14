#!/usr/bin/env python3
"""机制层实验 Step 4：统计分析（只读 replay_*.npz / causal_ko.jsonl，不调用模型）。

输出 results/formal/mech/mech_analysis.json（全部数字）与 results/formal/mech/figs/*.png。
指标与对照按 formal/protocol_v1_amend3.json 预注册；统计单位为 uid，正反序为题内因素。
"""

import json
import os
import re
import sys
from collections import defaultdict

import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from replay_common import MECH_DIR, read_jsonl  # noqa: E402
from replay_forward import SEG_NAMES, load_spans  # noqa: E402

FIG = os.path.join(MECH_DIR, "figs")
MID = slice(8, 28)   # L8–L27
LL_MID = slice(16, 28)
RNG = np.random.default_rng(20261129)
SI = {n: i for i, n in enumerate(SEG_NAMES)}


# ---------------------------------------------------------------- 工具
def boot_ci(x, n=5000, fn=np.mean):
    x = np.asarray([v for v in x if v is not None and np.isfinite(v)])
    if len(x) < 2:
        return [None, None]
    b = [fn(RNG.choice(x, len(x), replace=True)) for _ in range(n)]
    return [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]


def boot_diff_ci(a, b, n=5000):
    a, b = np.asarray(a), np.asarray(b)
    if len(a) < 2 or len(b) < 2:
        return [None, None]
    d = [RNG.choice(a, len(a)).mean() - RNG.choice(b, len(b)).mean() for _ in range(n)]
    return [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]


def cliffs_delta(a, b):
    a, b = np.asarray(a), np.asarray(b)
    if not len(a) or not len(b):
        return None
    gt = sum((x > b).sum() for x in a)
    lt = sum((x < b).sum() for x in a)
    return float((gt - lt) / (len(a) * len(b)))


def paired(d, label):
    d = np.asarray([v for v in d if v is not None and np.isfinite(v)])
    out = {"label": label, "n": int(len(d))}
    if len(d) >= 5:
        w = stats.wilcoxon(d)
        out.update({"mean_diff": float(d.mean()), "median_diff": float(np.median(d)), "ci95": boot_ci(d),
                    "wilcoxon_p": float(w.pvalue), "frac_pos": float((d > 0).mean())})
    return out


def two_group(a, b, la, lb):
    a = np.asarray([v for v in a if v is not None and np.isfinite(v)])
    b = np.asarray([v for v in b if v is not None and np.isfinite(v)])
    out = {"a": la, "b": lb, "n_a": int(len(a)), "n_b": int(len(b))}
    if len(a) >= 3 and len(b) >= 3:
        u = stats.mannwhitneyu(a, b, alternative="two-sided")
        out.update({"mean_a": float(a.mean()), "mean_b": float(b.mean()), "diff": float(a.mean() - b.mean()),
                    "ci95_diff": boot_diff_ci(a, b), "mannwhitney_p": float(u.pvalue), "cliffs_delta": cliffs_delta(a, b)})
    return out


def ols_hc3(y, X, names):
    y, X = np.asarray(y, float), np.asarray(X, float)
    ok = np.isfinite(y) & np.isfinite(X).all(1)
    y, X = y[ok], X[ok]
    n, k = X.shape
    if n <= k + 2:
        return {"n": int(n), "note": "样本不足"}
    XtX_inv = np.linalg.pinv(X.T @ X)
    beta = XtX_inv @ X.T @ y
    e = y - X @ beta
    h = np.einsum("ij,jk,ik->i", X, XtX_inv, X)
    meat = X.T @ (X * (e ** 2 / (1 - h) ** 2)[:, None])
    V = XtX_inv @ meat @ XtX_inv
    se = np.sqrt(np.diag(V))
    t = beta / se
    p = 2 * stats.t.sf(np.abs(t), n - k)
    return {"n": int(n), "coef": {nm: {"b": float(b), "se": float(s), "p": float(pp)} for nm, b, s, pp in zip(names, beta, se, p)}}


def bh(pvals):
    p = np.asarray(pvals)
    n = len(p)
    o = np.argsort(p)
    q = np.empty(n)
    prev = 1.0
    for rank, i in reversed(list(enumerate(o, 1))):
        prev = min(prev, p[i] * n / rank)
        q[i] = prev
    return q


# ---------------------------------------------------------------- 读取
def load_side(side):
    meta = {m["key"]: m for m in read_jsonl(os.path.join(MECH_DIR, f"replay_{side}.jsonl"))}
    arr = {}
    for k in meta:
        p = os.path.join(MECH_DIR, f"replay_{side}", k + ".npz")
        if os.path.exists(p):
            arr[k] = np.load(p)
    return meta, arr


def seg_band(m, d, g, band=MID):
    """返回该组 query 的逐层头平均区段质量 (36,S) 与按区段 token 数归一的密度。"""
    key = f"seg_head_{g}"
    if key not in d.files:
        return None
    M = d[key].mean(1)  # (36,S)
    nonsink = 1 - M[:, SI["sink"]]
    cnt = np.bincount(d["seg"].astype(int), minlength=len(SEG_NAMES)).astype(float)
    return M, nonsink, cnt


def judge_metrics(d, g):
    r = seg_band(None, d, g)
    if r is None:
        return {}
    M, ns, cnt = r
    share = M / ns[:, None]
    dens = M / np.where(cnt > 0, cnt, np.nan)
    out = {
        "IMG_share": float(share[MID, SI["image"]].mean()),
        "CAND_share": float((share[MID, SI["cand_other"]] + share[MID, SI["cand_span"]]).mean()),
        "GOLD_share": float((share[MID, SI["gold_other"]] + share[MID, SI["gold_span"]]).mean()),
        "OUT_share": float(share[MID, SI["output"]].mean()),
        "IMG_layer": share[:, SI["image"]].tolist(),
        "CAND_layer": (share[:, SI["cand_other"]] + share[:, SI["cand_span"]]).tolist(),
        "GOLD_layer": (share[:, SI["gold_other"]] + share[:, SI["gold_span"]]).tolist(),
    }
    if cnt[SI["cand_span"]] > 0:
        out["SPAN_vs_IMG"] = float(np.log(dens[MID, SI["cand_span"]] / dens[MID, SI["image"]]).mean())
        out["SPAN_vs_CANDOTHER"] = float(np.log(dens[MID, SI["cand_span"]] / dens[MID, SI["cand_other"]]).mean())
        out["SPAN_share"] = float(share[MID, SI["cand_span"]].mean())
    if cnt[SI["gold_span"]] > 0 and cnt[SI["cand_span"]] > 0:
        out["GOLDSPAN_vs_SPAN"] = float(np.log(dens[MID, SI["gold_span"]] / dens[MID, SI["cand_span"]]).mean())
    return out


def restate_mask(raw_text, comp_offsets, span_texts, n=4):
    """判词 token 中复述候选错误区段（≥n 个连续词一致，忽略大小写/标点）的位置。"""
    low = raw_text.lower()
    marks = np.zeros(len(comp_offsets), bool)
    for st in span_texts:
        w = re.findall(r"[a-z0-9.]+", st.lower())
        for i in range(0, max(0, len(w) - n + 1)):
            pat = r"\W+".join(re.escape(x) for x in w[i:i + n])
            for m in re.finditer(pat, low):
                a, b = m.start(), m.end()
                marks |= (comp_offsets[:, 1] > a) & (comp_offsets[:, 0] < b)
    return marks


# ---------------------------------------------------------------- 主体
def main():
    os.makedirs(FIG, exist_ok=True)
    groups = json.load(open(os.path.join(MECH_DIR, "groups.json"), encoding="utf-8"))["uids"]
    spans, span_src = load_spans()
    judge_rec = {r["task_id"].replace("|", "__"): r for r in read_jsonl(os.path.join(os.path.dirname(MECH_DIR), "judge_with_supp.jsonl"))}
    jm, ja = load_side("judge")
    gm, ga = load_side("gen")
    res = {"span_source": span_src, "layer_band_mid": "L8–L27", "ll_band": "L16–L27"}

    # ---- 一致性检查
    chk = [m for m in jm.values() if m.get("p_gold_replay") is not None and m.get("p_gold_rec") is not None]
    same_side = [((m["p_gold_replay"] > 0.5) == (m["p_gold_rec"] > 0.5)) for m in chk]
    absdiff = [abs(m["p_gold_replay"] - m["p_gold_rec"]) for m in chk]
    res["replay_check"] = {"n_judge_calls": len(jm), "n_with_verdict": len(chk), "same_side_rate": float(np.mean(same_side)),
                           "abs_diff_median": float(np.median(absdiff)), "abs_diff_p95": float(np.percentile(absdiff, 95)),
                           "prompt_match_rate": float(np.mean([m["prompt_match"] for m in jm.values()])),
                           "n_gen": len(gm), "gen_prompt_match_rate": float(np.mean([m["prompt_match"] for m in gm.values()])) if gm else None}
    valid = {k for k, m in jm.items() if m.get("p_gold_replay") is None or ((m["p_gold_replay"] > 0.5) == (m["p_gold_rec"] > 0.5))}

    # ---- 逐调用指标
    calls = {}
    for k, d in ja.items():
        if k not in valid:
            continue
        m = jm[k]
        u = m["uid"]
        rec = judge_rec.get(k, {})
        g = groups[u]
        sp = spans.get(u) or {}
        row = {"key": k, "uid": u, "order": m["order"], "winner": rec.get("winner"), "group": g["group"],
               "source": g["source"], "vis_label": g["vis_label"], "has_vis_err": bool(sp.get("has_visual_error")),
               "n_img_tok": int((d["seg"] == SI["image"]).sum()),
               "n_cand_tok": int(((d["seg"] == SI["cand_other"]) | (d["seg"] == SI["cand_span"])).sum()),
               "n_gold_tok": int(((d["seg"] == SI["gold_other"]) | (d["seg"] == SI["gold_span"])).sum())}
        row["reason"] = judge_metrics(d, "reason")
        row["verdict"] = judge_metrics(d, "verdict")
        if "ll_pA" in d.files:
            pa = d["ll_pA"]
            pg = (1 - pa) if m["order"] == "cand_first" else pa
            row["ll_pgold"] = pg.tolist()
            row["ll_mid"] = float(pg[LL_MID].mean())
            fin = pg[-1] > 0.5
            agree = (pg > 0.5) == fin
            fl = 35
            while fl > 0 and agree[fl - 1]:
                fl -= 1
            row["ll_flip_layer"] = int(fl)
        # 复述错误区段的判词 token
        if sp.get("spans") and "seg_perq_reason" in d.files:
            raw = rec.get("raw_text", "")
            mk = restate_mask(raw, d["comp_offsets"], [s["cand_text"] for s in sp["spans"]])
            nq = d["seg_perq_reason"].shape[1]
            mk = mk[:nq]
            row["n_restate_tok"] = int(mk.sum())
            if mk.sum() >= 3 and (~mk).sum() >= 3:
                pq = d["seg_perq_reason"].astype(np.float32)  # (36,n,S)
                share_img = pq[:, :, SI["image"]] / (1 - pq[:, :, SI["sink"]])
                share_span = pq[:, :, SI["cand_span"]] / (1 - pq[:, :, SI["sink"]])
                row["restate_IMG"] = float(share_img[MID][:, mk].mean())
                row["other_IMG"] = float(share_img[MID][:, ~mk].mean())
                row["restate_SPAN"] = float(share_span[MID][:, mk].mean())
        calls[k] = row
    res["n_calls_analyzed"] = len(calls)

    by_uid = defaultdict(dict)
    for c in calls.values():
        by_uid[c["uid"]][c["order"]] = c

    def uid_mean(u, side, metric):
        v = [by_uid[u][o][side].get(metric) for o in ("cand_first", "gold_first") if o in by_uid[u]]
        v = [x for x in v if x is not None]
        return float(np.mean(v)) if len(v) == 2 else None

    # ---- 描述：各组 × 判谁 的指标分布（调用层，仅描述）
    desc = defaultdict(lambda: defaultdict(list))
    for c in calls.values():
        cell = f"{c['group']}|{c['winner']}"
        for side in ("reason", "verdict"):
            for mt in ("IMG_share", "CAND_share", "GOLD_share", "SPAN_vs_IMG", "SPAN_vs_CANDOTHER"):
                if c[side].get(mt) is not None:
                    desc[f"{side}.{mt}"][cell].append(c[side][mt])
    res["describe_calls"] = {mt: {cell: {"n": len(v), "mean": float(np.mean(v)), "median": float(np.median(v))}
                                  for cell, v in d.items()} for mt, d in desc.items()}

    # ---- C1 题内配对：摇摆题 漏检序 − 识别序
    c1 = {}
    for name, gset in (("vis_wavering", {"vis_wavering"}), ("other_wavering", {"other_wavering"}),
                       ("all_wavering", {"vis_wavering", "other_wavering"})):
        for side in ("reason", "verdict"):
            for mt in ("IMG_share", "CAND_share", "GOLD_share", "SPAN_vs_IMG", "SPAN_vs_CANDOTHER"):
                diffs, pat = [], []
                for u, oo in by_uid.items():
                    if groups[u]["group"] not in gset or len(oo) != 2:
                        continue
                    miss = [o for o in oo if oo[o]["winner"] == "cand"]
                    caught = [o for o in oo if oo[o]["winner"] == "gold"]
                    if len(miss) != 1 or len(caught) != 1:
                        continue
                    a, b = oo[miss[0]][side].get(mt), oo[caught[0]][side].get(mt)
                    if a is None or b is None:
                        continue
                    diffs.append(a - b)
                    pat.append(miss[0])
                r = paired(diffs, f"{name}:{side}.{mt}（漏检序 − 识别序）")
                pat = np.asarray(pat)
                dd = np.asarray(diffs)
                if len(dd):
                    sub = {o: float(dd[pat == o].mean()) for o in ("cand_first", "gold_first") if (pat == o).any()}
                    r["miss_order_count"] = {o: int((pat == o).sum()) for o in ("cand_first", "gold_first")}
                    r["by_miss_order_mean"] = sub
                    if len(sub) == 2:
                        r["order_balanced_mean"] = float(np.mean(list(sub.values())))
                c1[f"{name}:{side}.{mt}"] = r
    res["C1_paired_flip"] = c1

    # ---- C2 组间：视觉幻觉稳定漏检 vs 稳定识别（候选含错误视觉描述）
    gA = [u for u in by_uid if groups[u]["group"] == "vis_stable_miss" and (spans.get(u) or {}).get("has_visual_error")]
    gB = [u for u in by_uid if groups[u]["group"] == "stable_caught" and (spans.get(u) or {}).get("has_visual_error")]
    c2 = {"n_vis_stable_miss": len(gA), "n_stable_caught_vis": len(gB)}
    for side in ("reason", "verdict"):
        for mt in ("IMG_share", "CAND_share", "GOLD_share", "SPAN_vs_IMG", "SPAN_vs_CANDOTHER", "GOLDSPAN_vs_SPAN"):
            a = [uid_mean(u, side, mt) for u in gA]
            b = [uid_mean(u, side, mt) for u in gB]
            c2[f"{side}.{mt}"] = two_group([x for x in a if x is not None], [x for x in b if x is not None],
                                           "vis_stable_miss", "stable_caught_vis")
    # 协变量回归（uid 层，两序平均消去顺序；HC3 稳健标准误）
    regs = {}
    for side, mt in (("reason", "IMG_share"), ("reason", "SPAN_vs_IMG"), ("verdict", "IMG_share"),
                     ("reason", "GOLD_share"), ("verdict", "GOLD_share"), ("reason", "CAND_share")):
        ys, Xs = [], []
        for u in gA + gB:
            y = uid_mean(u, side, mt)
            if y is None:
                continue
            c = by_uid[u]["cand_first"]
            ys.append(y)
            Xs.append([1.0, float(u in gA), float(groups[u]["source"] == "mrb_mathvista"), np.log(c["n_cand_tok"]),
                       np.log(c["n_gold_tok"]), np.log(max(c["n_img_tok"], 1))])
        regs[f"{side}.{mt}"] = ols_hc3(ys, Xs, ["const", "组=稳定漏检", "来源=mathvista", "log候选token", "log金标token", "log图像token"])
    c2["ols_hc3"] = regs
    # 来源分层
    strat = {}
    for src in ("mrb_mathvista", "mmrb2_reasoning"):
        a = [uid_mean(u, "reason", "IMG_share") for u in gA if groups[u]["source"] == src]
        b = [uid_mean(u, "reason", "IMG_share") for u in gB if groups[u]["source"] == src]
        strat[src] = two_group([x for x in a if x is not None], [x for x in b if x is not None], "vis_stable_miss", "stable_caught_vis")
    c2["by_source_reason_IMG_share"] = strat
    for side in ("reason", "verdict"):
        st = {}
        for src in ("mrb_mathvista", "mmrb2_reasoning"):
            a = [uid_mean(u, side, "GOLD_share") for u in gA if groups[u]["source"] == src]
            b = [uid_mean(u, side, "GOLD_share") for u in gB if groups[u]["source"] == src]
            st[src] = two_group([x for x in a if x is not None], [x for x in b if x is not None], "vis_stable_miss", "stable_caught_vis")
        c2[f"by_source_{side}_GOLD_share"] = st
    # 金标长度与按长度归一的金标注意力密度（份额 / 金标 token 数 × 1000）
    gl = {}
    for src in ("mrb_mathvista", "mmrb2_reasoning", "ALL"):
        row = {}
        for nm, gset in (("vis_stable_miss", gA), ("stable_caught_vis", gB)):
            us = [u for u in gset if src == "ALL" or groups[u]["source"] == src]
            row[nm] = {"n": len(us), "gold_tok_median": float(np.median([by_uid[u]["cand_first"]["n_gold_tok"] for u in us])) if us else None,
                       "cand_tok_median": float(np.median([by_uid[u]["cand_first"]["n_cand_tok"] for u in us])) if us else None}
        for side in ("reason", "verdict"):
            dens = {}
            for nm, gset in (("vis_stable_miss", gA), ("stable_caught_vis", gB)):
                us = [u for u in gset if src == "ALL" or groups[u]["source"] == src]
                dens[nm] = [uid_mean(u, side, "GOLD_share") / by_uid[u]["cand_first"]["n_gold_tok"] * 1000 for u in us
                            if uid_mean(u, side, "GOLD_share") is not None]
            row[f"{side}_gold_density"] = two_group(dens["vis_stable_miss"], dens["stable_caught_vis"], "vis_stable_miss", "stable_caught_vis")
        gl[src] = row
    c2["gold_length_density"] = gl
    res["C2_between_groups"] = c2

    # ---- C3 区段内：候选错误区段 vs 候选其余（逐 token 密度，log 比 >0 表示错误区段被更多读取）
    c3 = {}
    for cell, filt in (("判错(选自生)", lambda c: c["winner"] == "cand"), ("判对(选金标)", lambda c: c["winner"] == "gold")):
        for side in ("reason", "verdict"):
            v = [c[side].get("SPAN_vs_CANDOTHER") for c in calls.values() if filt(c) and c["has_vis_err"]]
            v = [x for x in v if x is not None]
            # 按 uid 聚合
            per_u = defaultdict(list)
            for c in calls.values():
                if filt(c) and c["has_vis_err"] and c[side].get("SPAN_vs_CANDOTHER") is not None:
                    per_u[c["uid"]].append(c[side]["SPAN_vs_CANDOTHER"])
            uv = [float(np.mean(x)) for x in per_u.values()]
            r = paired(uv, f"{cell}:{side} log(错误区段密度/候选其余密度)")
            c3[f"{cell}:{side}"] = r
    res["C3_span_within_candidate"] = c3

    # ---- 复述错误区段时的视觉依据
    rs = defaultdict(list)
    for c in calls.values():
        if c.get("restate_IMG") is not None:
            rs[c["winner"]].append(c["restate_IMG"] - c["other_IMG"])
    restate_rate = defaultdict(lambda: [0, 0])
    for c in calls.values():
        if c["has_vis_err"] and "n_restate_tok" in c:
            restate_rate[c["winner"]][0] += int(c["n_restate_tok"] > 0)
            restate_rate[c["winner"]][1] += 1
    res["restate"] = {"rate_by_winner": {w: {"restate": a, "n": b, "rate": a / b if b else None} for w, (a, b) in restate_rate.items()},
                      "IMG_restate_minus_other": {w: paired(v, f"{w}: 复述位 − 其他判词位 图像注意力份额") for w, v in rs.items()}}

    # ---- Logit lens
    ll = {}
    for w in ("cand", "gold"):
        cs = [c for c in calls.values() if c["winner"] == w and c.get("ll_pgold") is not None and c["has_vis_err"]]
        if cs:
            P = np.array([c["ll_pgold"] for c in cs])
            ll[w] = {"n": len(cs), "mean_by_layer": P.mean(0).tolist(), "median_flip_layer": float(np.median([c["ll_flip_layer"] for c in cs])),
                     "frac_mid_opposite": float(np.mean([(c["ll_mid"] > 0.5) != (w == "gold") for c in cs]))}
    flips = []
    for u, oo in by_uid.items():
        if groups[u]["group"] in ("vis_wavering", "other_wavering") and len(oo) == 2:
            mi = [o for o in oo if oo[o]["winner"] == "cand"]
            ca = [o for o in oo if oo[o]["winner"] == "gold"]
            if len(mi) == 1 and len(ca) == 1 and oo[mi[0]].get("ll_mid") is not None and oo[ca[0]].get("ll_mid") is not None:
                flips.append(oo[mi[0]]["ll_flip_layer"] - oo[ca[0]]["ll_flip_layer"])
    ll["flip_layer_paired_wavering"] = paired(flips, "摇摆题 漏检序 − 识别序 的定型层")
    res["logit_lens"] = ll

    # ---- 生成侧 & C4 延续
    gen_rows = {}
    for k, d in ga.items():
        u = gm[k]["uid"]
        if "seg_perq_resp" not in d.files:
            continue
        pq = d["seg_perq_resp"].astype(np.float32)
        img = pq[:, :, SI["image"]] / (1 - pq[:, :, SI["sink"]])  # (36,n)
        n = pq.shape[1]
        P = gm[k]["P"]
        span_steps = np.zeros(n, bool)
        st = d["span_tok"]
        if len(st):
            idx = np.asarray(st) - P
            idx = idx[(idx >= 0) & (idx < n)]
            span_steps[idx] = True
        row = {"uid": u, "group": groups[u]["group"], "IMG_all": float(img[MID].mean()), "n_span_tok": int(span_steps.sum())}
        lp = d["tok_logprob"]
        row["conf_all"] = float(np.exp(lp).mean())
        if span_steps.sum() >= 2 and (~span_steps).sum() >= 2:
            row["IMG_span"] = float(img[MID][:, span_steps].mean())
            row["IMG_nonspan"] = float(img[MID][:, ~span_steps].mean())
            row["conf_span"] = float(np.exp(lp[span_steps]).mean())
            row["conf_nonspan"] = float(np.exp(lp[~span_steps]).mean())
            row["IMG_layer_span"] = img[:, span_steps].mean(1).tolist()
            row["IMG_layer_nonspan"] = img[:, ~span_steps].mean(1).tolist()
        gen_rows[u] = row
    gs = [r for r in gen_rows.values() if r.get("IMG_span") is not None]
    res["gen_side"] = {
        "n_uid_with_span": len(gs),
        "IMG_span_minus_nonspan": paired([r["IMG_span"] - r["IMG_nonspan"] for r in gs], "生成侧 写错误区段时 − 写其余时 图像注意力份额"),
        "conf_span_minus_nonspan": paired([r["conf_span"] - r["conf_nonspan"] for r in gs], "生成侧 错误区段 − 其余 token 概率"),
        "by_group": {g: {"n": len(v), "IMG_span": float(np.mean([r["IMG_span"] for r in v])), "IMG_nonspan": float(np.mean([r["IMG_nonspan"] for r in v])),
                         "conf_span": float(np.mean([r["conf_span"] for r in v]))}
                     for g in ("vis_stable_miss", "vis_wavering", "stable_caught")
                     for v in [[r for r in gs if r["group"] == g]] if v},
    }
    # C4：生成侧写错误区段时的视觉依据 ↔ 裁判侧判词视觉依据（uid 层）
    xs, ys, zs, miss_n, lim = [], [], [], [], []
    for r in gs:
        u = r["uid"]
        y = uid_mean(u, "reason", "IMG_share")
        if y is None:
            continue
        xs.append(r["IMG_span"])
        ys.append(y)
        zs.append(r["IMG_span"] - r["IMG_nonspan"])
        miss_n.append(sum(1 for o in by_uid[u].values() if o["winner"] == "cand"))
        lim.append(np.log(max(by_uid[u]["cand_first"]["n_img_tok"], 1)))
    c4 = {"n": len(xs)}
    if len(xs) >= 8:
        c4["spearman_genIMGspan_vs_judgeIMG"] = dict(zip(("rho", "p"), map(float, stats.spearmanr(xs, ys))))
        c4["spearman_genIMGgap_vs_judgeIMG"] = dict(zip(("rho", "p"), map(float, stats.spearmanr(zs, ys))))
        c4["spearman_genIMGspan_vs_nMiss"] = dict(zip(("rho", "p"), map(float, stats.spearmanr(xs, miss_n))))
        # 偏相关（秩上回归掉 log 图像 token 数）：同一张图的图像份额两侧都随图像 token 数变化
        def _resid(v, z):
            rv, rz = stats.rankdata(v), stats.rankdata(z)
            Z = np.c_[np.ones(len(rz)), rz]
            return rv - Z @ np.linalg.lstsq(Z, rv, rcond=None)[0]
        rx, ry = _resid(xs, lim), _resid(ys, lim)
        c4["partial_spearman_genIMGspan_vs_judgeIMG_ctrl_imgtok"] = dict(zip(("rho", "p"), map(float, stats.pearsonr(rx, ry))))
        c4["spearman_imgtok_vs_judgeIMG"] = dict(zip(("rho", "p"), map(float, stats.spearmanr(lim, ys))))
        c4["points"] = [[float(a), float(b), int(m)] for a, b, m in zip(xs, ys, miss_n)]
    res["C4_carryover"] = c4

    # ---- 逐层 × 逐头（探索性）：摇摆题配对，图像份额 漏检序 − 识别序
    D = []
    for u, oo in by_uid.items():
        if groups[u]["group"] not in ("vis_wavering", "other_wavering") or len(oo) != 2:
            continue
        mi = [o for o in oo if oo[o]["winner"] == "cand"]
        ca = [o for o in oo if oo[o]["winner"] == "gold"]
        if len(mi) != 1 or len(ca) != 1:
            continue
        a = ja[oo[mi[0]]["key"]]["seg_head_reason"]
        b = ja[oo[ca[0]]["key"]]["seg_head_reason"]
        sa = a[:, :, SI["image"]] / (1 - a[:, :, SI["sink"]])
        sb = b[:, :, SI["image"]] / (1 - b[:, :, SI["sink"]])
        D.append(sa - sb)
    if D:
        D = np.stack(D)  # (n,36,32)
        pv = np.ones((36, 32))
        for l in range(36):
            for h in range(32):
                x = D[:, l, h]
                if np.any(x != 0):
                    pv[l, h] = stats.wilcoxon(x).pvalue
        q = bh(pv.ravel()).reshape(36, 32)
        res["heads_explore"] = {"n_pairs": int(len(D)), "mean_diff": D.mean(0).tolist(), "q_bh": q.tolist(),
                                "n_sig_q05": int((q < 0.05).sum()),
                                "top": sorted([{"layer": int(l), "head": int(h), "mean_diff": float(D[:, l, h].mean()), "q": float(q[l, h])}
                                               for l in range(36) for h in range(32)], key=lambda r: r["q"])[:15]}

    # ---- 因果扩展
    ko_path = os.path.join(MECH_DIR, "causal_ko.jsonl")
    if os.path.exists(ko_path):
        ko = [r for r in read_jsonl(ko_path) if not r.get("skip")]
        tab = defaultdict(lambda: defaultdict(dict))
        for r in ko:
            tab[r["task_id"]][r["cond"]] = r
        summ = {}
        for cond in ("base", "ko_span", "ko_ctrl"):
            for g in ("vis_stable_miss", "vis_wavering", "stable_caught", "ALL"):
                rows = [v[cond] for v in tab.values() if cond in v and (g == "ALL" or v[cond]["group"] == g)]
                if rows:
                    summ[f"{cond}|{g}"] = {"n": len(rows), "gold_rate": float(np.mean([r["winner"] == "gold" for r in rows])),
                                           "parse_fail": int(sum(r["winner"] is None for r in rows))}
        base_agree = [v["base"]["winner"] == v["base"]["winner_rec"] for v in tab.values() if "base" in v]
        # 配对：同一调用 ko_span vs ko_ctrl、ko_span vs base 的选金标变化（McNemar 精确）
        def mcnemar(c1, c2, g=None):
            b = c = 0
            for v in tab.values():
                if c1 in v and c2 in v and (g is None or v[c1]["group"] == g):
                    x, y = v[c1]["winner"] == "gold", v[c2]["winner"] == "gold"
                    b += int(x and not y)
                    c += int(y and not x)
            p = stats.binomtest(b, b + c, 0.5).pvalue if b + c else None
            return {"c1_only_gold": b, "c2_only_gold": c, "exact_p": p}
        # uid 层：两序选金标数
        uid_gold = defaultdict(lambda: defaultdict(int))
        for v in tab.values():
            for cond, r in v.items():
                uid_gold[r["uid"]][cond] += int(r["winner"] == "gold")
        diffs_sc = [d["ko_span"] - d["ko_ctrl"] for d in uid_gold.values() if "ko_span" in d or "ko_ctrl" in d]
        # teacher-forced 主读数：冻结推理文本下判词位 logit(P(gold)) 的变化；uid 层两序平均
        def lg(p):
            p = min(max(float(p), 1e-6), 1 - 1e-6)
            return float(np.log(p / (1 - p)))
        tf = {}
        for c1, c2_ in (("ko_span", "base"), ("ko_ctrl", "base"), ("ko_span", "ko_ctrl")):
            for g in ("ALL", "vis_stable_miss", "vis_wavering", "stable_caught"):
                per_uid = defaultdict(list)
                per_uid_p = defaultdict(list)
                for v in tab.values():
                    if c1 in v and c2_ in v and v[c1].get("p_gold_tf") is not None and v[c2_].get("p_gold_tf") is not None \
                            and (g == "ALL" or v[c1]["group"] == g):
                        per_uid[v[c1]["uid"]].append(lg(v[c1]["p_gold_tf"]) - lg(v[c2_]["p_gold_tf"]))
                        per_uid_p[v[c1]["uid"]].append(v[c1]["p_gold_tf"] - v[c2_]["p_gold_tf"])
                r = paired([np.mean(x) for x in per_uid.values()], f"uid 层 Δlogit P(gold) {c1} − {c2_}（{g}）")
                r["mean_dp"] = float(np.mean([np.mean(x) for x in per_uid_p.values()])) if per_uid_p else None
                tf[f"{c1}-{c2_}|{g}"] = r
        # 翻转计数（以 0.5 为界）：teacher-forced 下错判→判对
        flips = {}
        for cond in ("ko_span", "ko_ctrl"):
            for g in ("ALL", "vis_stable_miss", "vis_wavering", "stable_caught"):
                to_gold = to_cand = n = 0
                for v in tab.values():
                    if cond in v and "base" in v and v["base"].get("p_gold_tf") is not None and v[cond].get("p_gold_tf") is not None \
                            and (g == "ALL" or v[cond]["group"] == g):
                        n += 1
                        b0, b1 = v["base"]["p_gold_tf"] > 0.5, v[cond]["p_gold_tf"] > 0.5
                        to_gold += int(b1 and not b0)
                        to_cand += int(b0 and not b1)
                flips[f"{cond}|{g}"] = {"n": n, "to_gold": to_gold, "to_cand": to_cand}
        tf_base_check = [abs(v["base"]["p_gold_tf"] - v["base"]["p_gold_replay"]) for v in tab.values()
                         if "base" in v and v["base"].get("p_gold_tf") is not None and v["base"].get("p_gold_replay") is not None]
        res["causal"] = {"summary": summ, "base_vs_recorded_agree": float(np.mean(base_agree)) if base_agree else None,
                         "mcnemar_span_vs_ctrl": mcnemar("ko_span", "ko_ctrl"), "mcnemar_span_vs_base": mcnemar("ko_span", "base"),
                         "mcnemar_ctrl_vs_base": mcnemar("ko_ctrl", "base"),
                         "by_group_span_vs_ctrl": {g: mcnemar("ko_span", "ko_ctrl", g) for g in ("vis_stable_miss", "vis_wavering", "stable_caught")},
                         "uid_paired_span_minus_ctrl": paired(diffs_sc, "uid 层 两序选金标数 ko_span − ko_ctrl"),
                         "tf": tf, "tf_flips": flips,
                         "tf_base_vs_replay_absdiff_max": float(max(tf_base_check)) if tf_base_check else None,
                         "n_calls": len(tab), "n_uids": len(uid_gold)}

    res["calls"] = list(calls.values())
    res["gen_rows"] = list(gen_rows.values())
    with open(os.path.join(MECH_DIR, "mech_analysis.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    print("写出 mech_analysis.json；调用", len(calls), "；生成侧", len(gen_rows))
    for k in ("replay_check",):
        print(k, json.dumps(res[k], ensure_ascii=False))


if __name__ == "__main__":
    main()
