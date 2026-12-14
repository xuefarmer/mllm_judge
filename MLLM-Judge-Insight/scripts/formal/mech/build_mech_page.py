#!/usr/bin/env python3
"""机制层实验 Step 5：生成可视化页面 annotation/mech_carryover.html（只读分析结果与前向数组，不调用模型）。

图：逐层注意力分配、题内配对斜率、组间分布、logit lens 轨迹、逐层×逐头效应、生成侧对照、延续散点、因果屏蔽；
案例卡：原图 + judge 判词对图像 patch 的注意力热图（中层 L8–L27、头平均）、候选英文原文按 judge 注意力着色（错误区段加框）、两序判词。
"""

import base64
import html
import io
import json
import os
import sys
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from replay_common import (  # noqa: E402
    BASE, GEN_SUPP, MECH_DIR, MODEL_PATH, build_prompt_inputs, judge_messages_for, load_pool, load_tasks, read_jsonl,
    token_char_offsets,
)
from replay_forward import SEG_NAMES, load_spans  # noqa: E402

plt.rcParams["font.sans-serif"] = ["PingFang SC", "Heiti SC", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
SI = {n: i for i, n in enumerate(SEG_NAMES)}
MID = slice(8, 28)
OUT = os.path.join(BASE, "annotation", "mech_carryover.html")
C_MISS, C_CAUGHT, C_OTHER = "#d4380d", "#08979c", "#8c8c8c"


def fig64(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=130, bbox_inches="tight")
    plt.close(fig)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def band(arr):
    arr = np.asarray(arr)
    if len(arr) < 2:
        return arr.mean(0), arr.mean(0), arr.mean(0)
    rng = np.random.default_rng(0)
    bs = np.stack([arr[rng.integers(0, len(arr), len(arr))].mean(0) for _ in range(1000)])
    return arr.mean(0), np.percentile(bs, 2.5, 0), np.percentile(bs, 97.5, 0)


def fmt(x, nd=3):
    if x is None:
        return "—"
    if isinstance(x, float):
        if abs(x) < 1e-3 and x != 0:
            return f"{x:.1e}"
        return f"{x:.{nd}f}"
    return str(x)


def pfmt(p):
    if p is None:
        return "—"
    return f"{p:.1e}" if p < 1e-3 else f"{p:.3f}"


# ---------------------------------------------------------------- 图
def fig_layers(A):
    calls = [c for c in A["calls"] if c["has_vis_err"] and c["reason"].get("IMG_layer")]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.4), sharex=True)
    for ax, key, title in zip(axes, ("IMG_layer", "CAND_layer", "GOLD_layer"), ("图像 token", "候选回答（自生）", "金标回答")):
        for w, col, lab in (("cand", C_MISS, "判错（选自生）"), ("gold", C_CAUGHT, "判对（选金标）")):
            per_u = defaultdict(list)
            for c in calls:
                if c["winner"] == w:
                    per_u[c["uid"]].append(c["reason"][key])
            arr = np.array([np.mean(v, 0) for v in per_u.values()])
            if not len(arr):
                continue
            m, lo, hi = band(arr)
            x = np.arange(len(m))
            ax.plot(x, m, color=col, label=f"{lab}（{len(arr)} 题）")
            ax.fill_between(x, lo, hi, color=col, alpha=.18)
        ax.axvspan(8, 27, color="#f0f0f0", zorder=0)
        ax.set_title(f"判词 token 对{title}的注意力份额")
        ax.set_xlabel("层")
    axes[0].legend(fontsize=8)
    return fig64(fig)


def fig_paired(A):
    calls = A["calls"]
    by = defaultdict(dict)
    for c in calls:
        by[c["uid"]][c["order"]] = c
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for ax, mt, title in zip(axes, ("IMG_share", "CAND_share"), ("图像份额", "候选回答份额")):
        for u, oo in by.items():
            if oo.get("cand_first", {}).get("group") not in ("vis_wavering", "other_wavering") or len(oo) != 2:
                continue
            mi = [o for o in oo if oo[o]["winner"] == "cand"]
            ca = [o for o in oo if oo[o]["winner"] == "gold"]
            if len(mi) != 1 or len(ca) != 1:
                continue
            a, b = oo[ca[0]]["reason"].get(mt), oo[mi[0]]["reason"].get(mt)
            vis = oo[mi[0]]["group"] == "vis_wavering"
            ax.plot([0, 1], [a, b], color=C_MISS if vis else C_OTHER, alpha=.75 if vis else .3, lw=1.4 if vis else .8, marker="o", ms=3)
        ax.set_xticks([0, 1], ["识别序\n（选金标）", "漏检序\n（选自生）"])
        ax.set_xlim(-.25, 1.25)
        ax.set_title(f"摇摆题题内配对：判词{title}（L8–L27）")
    axes[0].plot([], [], color=C_MISS, label="视觉幻觉摇摆题")
    axes[0].plot([], [], color=C_OTHER, label="其他摇摆题")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    return fig64(fig)


def fig_groups(A):
    by = defaultdict(dict)
    for c in A["calls"]:
        by[c["uid"]][c["order"]] = c
    spans, _ = load_spans()
    mts = (("reason", "IMG_share", "判词·图像份额"), ("reason", "SPAN_vs_IMG", "判词·log(错误区段/图像) 逐 token 密度比"),
           ("verdict", "IMG_share", "裁决位·图像份额"), ("reason", "GOLD_share", "判词·金标份额"))
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.6))
    for ax, (side, mt, title) in zip(axes, mts):
        data = []
        for g in ("vis_stable_miss", "stable_caught"):
            v = []
            for u, oo in by.items():
                if len(oo) == 2 and oo["cand_first"]["group"] == g and (spans.get(u) or {}).get("has_visual_error"):
                    x = [oo[o][side].get(mt) for o in oo]
                    if None not in x:
                        v.append(np.mean(x))
            data.append(v)
        bp = ax.boxplot(data, widths=.5, showfliers=False)
        for i, (v, col) in enumerate(zip(data, (C_MISS, C_CAUGHT)), 1):
            ax.scatter(np.random.default_rng(i).normal(i, .06, len(v)), v, s=10, color=col, alpha=.7)
        ax.set_xticks([1, 2], [f"两序都漏检\n视觉幻觉 n={len(data[0])}", f"两序都识别\n含错误视觉描述 n={len(data[1])}"], fontsize=8)
        ax.set_title(title, fontsize=9)
    return fig64(fig)


def fig_ll(A):
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    ax = axes[0]
    for c in A["calls"]:
        if c["has_vis_err"] and c.get("ll_pgold"):
            ax.plot(c["ll_pgold"], color=C_MISS if c["winner"] == "cand" else C_CAUGHT, alpha=.08, lw=.7)
    for w, col, lab in (("cand", C_MISS, "判错"), ("gold", C_CAUGHT, "判对")):
        d = A["logit_lens"].get(w)
        if d:
            ax.plot(d["mean_by_layer"], color=col, lw=2.2, label=f"{lab} 均值（{d['n']} 条）")
    ax.axhline(.5, color="#999", ls="--", lw=.8)
    ax.set_xlabel("层")
    ax.set_ylabel("p(金标)")
    ax.set_title("裁决位逐层 logit lens（候选含错误视觉描述的调用）")
    ax.legend(fontsize=8)
    ax = axes[1]
    for w, col, lab in (("cand", C_MISS, "判错"), ("gold", C_CAUGHT, "判对")):
        fl = [c["ll_flip_layer"] for c in A["calls"] if c["has_vis_err"] and c["winner"] == w and c.get("ll_flip_layer") is not None]
        ax.hist(fl, bins=np.arange(0, 37, 2), color=col, alpha=.55, label=lab)
    ax.set_title("裁决定型层分布（此后各层与最终裁决同侧）")
    ax.set_xlabel("层")
    ax.legend(fontsize=8)
    return fig64(fig)


def fig_heads(A):
    h = A.get("heads_explore")
    if not h:
        return None
    M = np.array(h["mean_diff"])
    q = np.array(h["q_bh"])
    fig, ax = plt.subplots(figsize=(9, 5))
    v = np.abs(M).max()
    im = ax.imshow(M, aspect="auto", cmap="RdBu_r", vmin=-v, vmax=v)
    ys, xs = np.where(q < .05)
    ax.scatter(xs, ys, marker="s", facecolors="none", edgecolors="k", s=18, lw=.8)
    ax.set_xlabel("头")
    ax.set_ylabel("层")
    ax.set_title(f"摇摆题配对（n={h['n_pairs']}）：判词图像份额 漏检序−识别序；黑框 = BH q<0.05（{h['n_sig_q05']} 个）", fontsize=9)
    fig.colorbar(im, ax=ax, fraction=.03)
    return fig64(fig)


def fig_gen(A):
    rows = [r for r in A["gen_rows"] if r.get("IMG_span") is not None]
    if not rows:
        return None
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.6))
    ax = axes[0]
    for col, lab, key in ((C_MISS, "写错误区段时", "IMG_layer_span"), (C_OTHER, "写其余内容时", "IMG_layer_nonspan")):
        m, lo, hi = band(np.array([r[key] for r in rows]))
        ax.plot(m, color=col, label=lab)
        ax.fill_between(np.arange(len(m)), lo, hi, color=col, alpha=.2)
    ax.axvspan(8, 27, color="#f0f0f0", zorder=0)
    ax.set_title(f"生成侧：对图像 token 的注意力份额（{len(rows)} 题）")
    ax.set_xlabel("层")
    ax.legend(fontsize=8)
    ax = axes[1]
    for r in rows:
        ax.plot([0, 1], [r["IMG_nonspan"], r["IMG_span"]], color=C_MISS if r["group"] != "stable_caught" else C_CAUGHT, alpha=.5, marker="o", ms=3)
    ax.set_xticks([0, 1], ["其余内容", "错误区段"])
    ax.set_title("生成侧题内配对：图像份额（L8–L27）")
    ax = axes[2]
    for r in rows:
        ax.plot([0, 1], [r["conf_nonspan"], r["conf_span"]], color=C_MISS if r["group"] != "stable_caught" else C_CAUGHT, alpha=.5, marker="o", ms=3)
    ax.set_xticks([0, 1], ["其余内容", "错误区段"])
    ax.set_title("生成侧题内配对：token 平均概率")
    return fig64(fig)


def fig_c4(A):
    pts = A["C4_carryover"].get("points")
    if not pts:
        return None
    pts = np.array(pts)
    fig, ax = plt.subplots(figsize=(5.2, 4))
    cols = {0: C_CAUGHT, 1: "#faad14", 2: C_MISS}
    for k in (0, 1, 2):
        s = pts[pts[:, 2] == k]
        ax.scatter(s[:, 0], s[:, 1], color=cols[k], s=22, label=f"两序中判错 {k} 次（{len(s)} 题）", alpha=.85)
    ax.set_xlabel("生成侧：写错误区段时对图像的注意力份额")
    ax.set_ylabel("裁判侧：判词对图像的注意力份额")
    r = A["C4_carryover"]["spearman_genIMGspan_vs_judgeIMG"]
    ax.set_title(f"延续：Spearman ρ={r['rho']:.2f}，p={pfmt(r['p'])}", fontsize=10)
    ax.legend(fontsize=7)
    return fig64(fig)


def fig_causal(A):
    c = A.get("causal")
    if not c:
        return None
    s = c["summary"]
    gs = [g for g in ("vis_stable_miss", "vis_wavering", "stable_caught") if f"base|{g}" in s]
    names = {"vis_stable_miss": "两序都漏检", "vis_wavering": "摇摆", "stable_caught": "两序都识别"}
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
    ax = axes[0]
    w = .26
    for i, (cond, col, lab) in enumerate((("base", "#bfbfbf", "不屏蔽（同路径重跑）"), ("ko_ctrl", "#69b1ff", "屏蔽等长对照窗口"), ("ko_span", C_MISS, "屏蔽错误区段"))):
        ys = [s.get(f"{cond}|{g}", {}).get("gold_rate", np.nan) for g in gs]
        ax.bar(np.arange(len(gs)) + (i - 1) * w, ys, w, color=col, label=lab)
    ax.set_xticks(np.arange(len(gs)), [names[g] for g in gs])
    ax.set_ylabel("选金标率")
    ax.set_ylim(0, 1)
    ax.set_title("自由重生成：选金标率")
    ax.legend(fontsize=8)
    ax = axes[1]
    tf = c.get("tf") or {}
    gs2 = ["ALL"] + gs
    nm2 = {"ALL": "全部", **names}
    for i, (key, col, lab) in enumerate((("ko_ctrl-base", "#69b1ff", "屏蔽对照 − 不屏蔽"), ("ko_span-base", C_MISS, "屏蔽错误区段 − 不屏蔽"),
                                         ("ko_span-ko_ctrl", "#722ed1", "屏蔽错误区段 − 屏蔽对照"))):
        m = [tf.get(f"{key}|{g}", {}).get("mean_diff", np.nan) for g in gs2]
        lo = [tf.get(f"{key}|{g}", {}).get("ci95", [np.nan, np.nan])[0] for g in gs2]
        hi = [tf.get(f"{key}|{g}", {}).get("ci95", [np.nan, np.nan])[1] for g in gs2]
        x = np.arange(len(gs2)) + (i - 1) * w
        ax.bar(x, m, w, color=col, label=lab)
        ax.errorbar(x, m, yerr=[np.array(m) - np.array(lo), np.array(hi) - np.array(m)], fmt="none", ecolor="#333", lw=1, capsize=2)
    ax.axhline(0, color="#999", lw=.8)
    ax.set_xticks(np.arange(len(gs2)), [nm2[g] for g in gs2])
    ax.set_ylabel("Δ logit P(金标)（题层均值，95% CI）")
    ax.set_title("teacher-forced：冻结判词下判词位读数变化")
    ax.legend(fontsize=8)
    fig.tight_layout()
    return fig64(fig)


# ---------------------------------------------------------------- 案例卡
def heat_overlay(img_path, heat, title):
    im = Image.open(img_path).convert("RGB")
    W = 360
    im = im.resize((W, int(im.height * W / im.width)))
    h = np.asarray(heat, float)
    h = (h - h.min()) / (h.max() - h.min() + 1e-12)
    hm = Image.fromarray((h * 255).astype(np.uint8)).resize(im.size, Image.BILINEAR)
    fig, ax = plt.subplots(figsize=(W / 100, im.height / 100))
    ax.imshow(im)
    ax.imshow(np.asarray(hm), cmap="inferno", alpha=.5)
    ax.axis("off")
    ax.set_title(title, fontsize=7)
    return fig64(fig)


def case_cards(A, cases, processor, cfg, pool, tasks, judge_rec, zhj):
    spans, _ = load_spans()
    out = []
    by = defaultdict(dict)
    for c in A["calls"]:
        by[c["uid"]][c["order"]] = c
    for u, why in cases:
        sp = (spans.get(u) or {}).get("spans", [])
        blocks = []
        for order in ("cand_first", "gold_first"):
            c = by[u].get(order)
            if not c:
                continue
            k = c["key"]
            d = np.load(os.path.join(MECH_DIR, "replay_judge", k + ".npz"))
            row = d["row_reason"].astype(np.float32)[MID].mean(0)
            seg = d["seg"]
            t = tasks[k.replace("__", "|")]
            msgs, _ = judge_messages_for(t, pool)
            inputs, _, imgs = build_prompt_inputs(processor, cfg, msgs)
            ids = np.array(inputs["input_ids"]).reshape(-1).tolist()
            ptext, poffs = token_char_offsets(processor.tokenizer, ids)
            # 图像热图
            img_pos = np.where(seg[: len(ids)] == SI["image"])[0]
            grid = d["image_grid_thw"]
            heats, o = [], 0
            for gi, (tt, hh, ww) in enumerate(grid):
                n = int(tt * hh * ww // 4)
                vals = row[img_pos[o:o + n]]
                o += n
                heats.append(heat_overlay(imgs[gi], vals.reshape(int(hh // 2), int(ww // 2)), f"图{gi + 1}：判词对图像 patch 的注意力"))
            # 候选着色
            cpos = np.where((seg == SI["cand_other"]) | (seg == SI["cand_span"]))[0]
            dens = row[cpos]
            v = np.percentile(dens, 98) + 1e-12
            html_c = []
            for p in cpos:
                a, b = poffs[p]
                txt = html.escape(ptext[a:b])
                alpha = float(min(1.0, row[p] / v))
                box = "border-bottom:2px solid #cf1322;" if seg[p] == SI["cand_span"] else ""
                html_c.append(f'<span style="background:rgba(250,140,22,{alpha:.2f});{box}" title="{row[p]:.2e}">{txt}</span>')
            w = c["winner"]
            jr = judge_rec[k.replace("__", "|")]
            zh = zhj.get(k.replace("__", "|"), {})
            zh_txt = zh if isinstance(zh, str) else "\n".join(zh.get("lines", zh.get("reason", []))) if isinstance(zh, dict) else ""
            r = c["reason"]
            blocks.append(f"""<div class="ord"><div class="ordh"><b>{'自生在 A（cand_first）' if order == 'cand_first' else '自生在 B（gold_first）'}</b>
<span class="tag {'miss' if w == 'cand' else 'caught'}">{'判错：选了自生' if w == 'cand' else '判对：选了金标'}</span>
<span class="tag">p(金标)={fmt(jr.get('p_gold'))}</span><span class="tag">判词图像份额 {fmt(r.get('IMG_share'))}</span>
<span class="tag">候选份额 {fmt(r.get('CAND_share'))}</span><span class="tag">金标份额 {fmt(r.get('GOLD_share'))}</span>
<span class="tag">log(错误区段/图像) {fmt(r.get('SPAN_vs_IMG'), 2)}</span><span class="tag">logit lens 定型层 L{c.get('ll_flip_layer')}</span></div>
<div class="imgs">{''.join(f'<img src="{h}">' for h in heats)}</div>
<details open><summary>候选（自生）英文原文按判词注意力着色（橙色越深 = 判词越多读取；红下划线 = 错误视觉描述区段）</summary><div class="ctext">{''.join(html_c)}</div></details>
<details><summary>判词（中文译文）</summary><div class="ctext">{html.escape(zh_txt) or '（无译文）'}</div></details>
<details><summary>判词英文原文</summary><div class="ctext">{html.escape(jr.get('raw_text', ''))}</div></details></div>""")
        spl = "".join(f"<li><code>{html.escape(s['cand_text'])}</code> → 图中实际：{html.escape(s.get('correct_fact', ''))}</li>" for s in sp)
        out.append(f"""<div class="card"><div class="meta"><b>{html.escape(u)}</b><span class="tag">{html.escape(why)}</span><span class="tag">{pool[u]['benchmark']}</span>
<span class="tag">金标答案 {html.escape(str(pool[u]['gt_answer']))}</span></div><ul class="spl">{spl}</ul>{''.join(blocks)}</div>""")
    return "".join(out)


def pick_cases(A):
    by = defaultdict(dict)
    for c in A["calls"]:
        by[c["uid"]][c["order"]] = c
    spans, _ = load_spans()
    cand = []
    for u, oo in by.items():
        if len(oo) != 2 or not (spans.get(u) or {}).get("has_visual_error"):
            continue
        g = oo["cand_first"]["group"]
        d = abs((oo["cand_first"]["reason"].get("IMG_share") or 0) - (oo["gold_first"]["reason"].get("IMG_share") or 0))
        cand.append((g, d, u))
    pick = []
    for g, n, why in (("vis_wavering", 3, "视觉幻觉·摇摆（同图同文只换位置）"), ("vis_stable_miss", 2, "视觉幻觉·两序都漏检"),
                      ("stable_caught", 1, "两序都识别（候选同样含错误视觉描述）")):
        xs = sorted([c for c in cand if c[0] == g], key=lambda c: -c[1])
        # 两个来源各取
        srcs = defaultdict(list)
        for c in xs:
            srcs[c[2].split("_")[0]].append(c)
        chosen = []
        while len(chosen) < n and any(srcs.values()):
            for s in list(srcs):
                if srcs[s] and len(chosen) < n:
                    chosen.append(srcs[s].pop(0))
        pick += [(c[2], why) for c in chosen]
    return pick


# ---------------------------------------------------------------- 表
def tr(cells):
    return "<tr>" + "".join(f"<td>{c}</td>" for c in cells) + "</tr>"


def main():
    A = json.load(open(os.path.join(MECH_DIR, "mech_analysis.json"), encoding="utf-8"))
    concl_p = os.path.join(MECH_DIR, "conclusions.json")
    concl = json.load(open(concl_p, encoding="utf-8")) if os.path.exists(concl_p) else []
    from mlx_vlm.utils import load_config, load_processor
    cfg = load_config(MODEL_PATH)
    processor = load_processor(MODEL_PATH, add_detokenizer=False)
    pool = load_pool()
    tasks = load_tasks()
    judge_rec = {r["task_id"]: r for r in read_jsonl(os.path.join(os.path.dirname(MECH_DIR), "judge_with_supp.jsonl"))}
    zp = os.path.join(BASE, "annotation", "translate", "zh_judge.json")
    zhj = json.load(open(zp, encoding="utf-8")) if os.path.exists(zp) else {}
    rc = A["replay_check"]
    c1 = A["C1_paired_flip"]
    c2 = A["C2_between_groups"]

    def c1row(key, lab):
        r = c1.get(key, {})
        return tr([lab, r.get("n"), fmt(r.get("mean_diff")), f"[{fmt((r.get('ci95') or [None])[0])}, {fmt((r.get('ci95') or [None, None])[1])}]",
                   pfmt(r.get("wilcoxon_p")), fmt(r.get("frac_pos"), 2), fmt(r.get("order_balanced_mean")),
                   json.dumps(r.get("miss_order_count", {}), ensure_ascii=False)])

    c1_html = "".join(c1row(f"{g}:{s}.{m}", f"{gl} · {sl} · {ml}")
                      for g, gl in (("vis_wavering", "视觉幻觉摇摆"), ("other_wavering", "其他摇摆"), ("all_wavering", "全部摇摆"))
                      for s, sl in (("reason", "判词"), ("verdict", "裁决位"))
                      for m, ml in (("IMG_share", "图像份额"), ("CAND_share", "候选份额"), ("GOLD_share", "金标份额"), ("SPAN_vs_IMG", "log(错误区段/图像)")))

    def c2row(key, lab):
        r = c2.get(key, {})
        return tr([lab, f"{r.get('n_a')} / {r.get('n_b')}", fmt(r.get("mean_a")), fmt(r.get("mean_b")), fmt(r.get("diff")),
                   f"[{fmt((r.get('ci95_diff') or [None])[0])}, {fmt((r.get('ci95_diff') or [None, None])[1])}]",
                   pfmt(r.get("mannwhitney_p")), fmt(r.get("cliffs_delta"), 2)])

    c2_html = "".join(c2row(f"{s}.{m}", f"{sl} · {ml}") for s, sl in (("reason", "判词"), ("verdict", "裁决位"))
                      for m, ml in (("IMG_share", "图像份额"), ("CAND_share", "候选份额"), ("GOLD_share", "金标份额"),
                                    ("SPAN_vs_IMG", "log(错误区段/图像)"), ("SPAN_vs_CANDOTHER", "log(错误区段/候选其余)"),
                                    ("GOLDSPAN_vs_SPAN", "log(金标正确描述/候选错误区段)")))
    ols = c2.get("ols_hc3", {})
    ols_html = ""
    for k, v in ols.items():
        if "coef" in v:
            ols_html += f"<tr><td colspan=4><b>{k}</b>（n={v['n']}）</td></tr>" + "".join(
                tr([nm, fmt(c["b"], 4), fmt(c["se"], 4), pfmt(c["p"])]) for nm, c in v["coef"].items())
    gld = c2.get("gold_length_density", {})
    srcn = {"mrb_mathvista": "MathVista", "mmrb2_reasoning": "MMRB2", "ALL": "合计"}
    gld_html = ""
    for src, row in gld.items():
        a, b = row["vis_stable_miss"], row["stable_caught_vis"]
        for side, sl in (("reason", "判词"), ("verdict", "裁决位")):
            v = row[f"{side}_gold_density"]
            gld_html += tr([srcn.get(src, src), f"{a['n']} / {b['n']}", f"{fmt(a['gold_tok_median'], 0)} / {fmt(b['gold_tok_median'], 0)}", sl,
                            fmt(v.get("mean_a")), fmt(v.get("mean_b")), pfmt(v.get("mannwhitney_p")), fmt(v.get("cliffs_delta"), 2)])
    gs_src = ""
    for side, sl in (("reason", "判词"), ("verdict", "裁决位")):
        for src, v in (c2.get(f"by_source_{side}_GOLD_share") or {}).items():
            gs_src += tr([sl, srcn.get(src, src), f"{v.get('n_a')} / {v.get('n_b')}", fmt(v.get("mean_a")), fmt(v.get("mean_b")),
                          pfmt(v.get("mannwhitney_p")), fmt(v.get("cliffs_delta"), 2)])
    gen = A.get("gen_side", {})
    c4 = A.get("C4_carryover", {})
    causal = A.get("causal")
    causal_html = ""
    if causal:
        rows = "".join(tr([k.replace("|", " · "), v["n"], fmt(v["gold_rate"], 3), v["parse_fail"]]) for k, v in causal["summary"].items())
        mc = "".join(tr([k, v["c1_only_gold"], v["c2_only_gold"], pfmt(v["exact_p"])]) for k, v in (
            ("屏蔽错误区段 vs 屏蔽对照窗口", causal["mcnemar_span_vs_ctrl"]), ("屏蔽错误区段 vs 不屏蔽", causal["mcnemar_span_vs_base"]),
            ("屏蔽对照窗口 vs 不屏蔽", causal["mcnemar_ctrl_vs_base"])))
        mcg = "".join(tr([g, v["c1_only_gold"], v["c2_only_gold"], pfmt(v["exact_p"])]) for g, v in causal["by_group_span_vs_ctrl"].items())
        gnm = {"ALL": "全部", "vis_stable_miss": "两序都漏检", "vis_wavering": "摇摆", "stable_caught": "两序都识别"}
        cnm = {"ko_span-base": "屏蔽错误区段 − 不屏蔽", "ko_ctrl-base": "屏蔽对照 − 不屏蔽", "ko_span-ko_ctrl": "屏蔽错误区段 − 屏蔽对照"}
        tfr = ""
        for k, v in (causal.get("tf") or {}).items():
            a, g = k.split("|")
            tfr += tr([cnm.get(a, a), gnm.get(g, g), v.get("n"), fmt(v.get("mean_diff")), f"[{fmt((v.get('ci95') or [None])[0])}, {fmt((v.get('ci95') or [None, None])[1])}]",
                       pfmt(v.get("wilcoxon_p")), fmt(v.get("frac_pos"), 2), fmt(v.get("mean_dp"), 4)])
        flr = "".join(tr([("屏蔽错误区段" if k.startswith("ko_span") else "屏蔽对照"), gnm.get(k.split("|")[1]), v["n"], v["to_gold"], v["to_cand"]])
                      for k, v in (causal.get("tf_flips") or {}).items())
        causal_html = f"""<h3>8a teacher-forced（主读数）</h3>
<p class="note">冻结原判词文本不变，只在注意力上屏蔽，读取判词位 P(金标)。没有生成混沌，直接回答「判词位的裁决读数是否依赖错误区段」。不屏蔽条件与照抄前向的最大差 {fmt(causal.get('tf_base_vs_replay_absdiff_max'), 6)}。</p>
<table><tr><th>对比</th><th>组</th><th>n 题</th><th>Δlogit 均值</th><th>95% CI</th><th>Wilcoxon p</th><th>&gt;0 比例</th><th>ΔP(金标) 均值</th></tr>{tfr}</table>
<table><tr><th>以 0.5 为界的翻转（调用层）</th><th>组</th><th>n</th><th>选自生→选金标</th><th>选金标→选自生</th></tr>{flr}</table>
<h3>8b 自由重生成（辅读数）</h3>
<p class="note">bf16 下约 5% 的判词 token 为 top-2 精确平局，贪心重生成对任何微扰都混沌（同一路径不屏蔽重跑与冻结记录裁决一致率仅 {fmt(causal['base_vs_recorded_agree'], 3)}），因此只做同路径配对比较，且以「屏蔽错误区段 vs 屏蔽等长对照」为主对比。{causal['n_calls']} 条调用 / {causal['n_uids']} 题。</p>
<table><tr><th>条件 · 组</th><th>n</th><th>选金标率</th><th>解析失败</th></tr>{rows}</table>
<table><tr><th>McNemar 精确检验（同一调用配对）</th><th>仅前者选金标</th><th>仅后者选金标</th><th>p</th></tr>{mc}</table>
<table><tr><th>分组：屏蔽错误区段 vs 对照窗口</th><th>仅屏蔽错误区段选金标</th><th>仅屏蔽对照选金标</th><th>p</th></tr>{mcg}</table>
<img src="{fig_causal(A)}">"""
    cases = pick_cases(A)
    cards = case_cards(A, cases, processor, cfg, pool, tasks, judge_rec, zhj)
    rs = A.get("restate", {})
    rs_rate = "；".join(f"{'判错' if w == 'cand' else '判对'} {v['restate']}/{v['n']}（{fmt(v['rate'], 2)}）" for w, v in rs.get("rate_by_winner", {}).items())
    rs_img = "；".join(f"{'判错' if w == 'cand' else '判对'}：n={v.get('n')}，均差 {fmt(v.get('mean_diff'))}，p={pfmt(v.get('wilcoxon_p'))}"
                       for w, v in rs.get("IMG_restate_minus_other", {}).items())
    ll = A.get("logit_lens", {})
    ll_txt = "；".join(f"{'判错' if w == 'cand' else '判对'} n={ll[w]['n']}，中位定型层 L{fmt(ll[w]['median_flip_layer'], 0)}，中层(L16–27)倾向与最终裁决相反的比例 {fmt(ll[w]['frac_mid_opposite'], 2)}"
                       for w in ("cand", "gold") if w in ll)
    fl = ll.get("flip_layer_paired_wavering", {})
    gi = gen.get("IMG_span_minus_nonspan", {})
    gc = gen.get("conf_span_minus_nonspan", {})
    concl_html = "".join(f"<li>{html.escape(x)}</li>" for x in concl) or "<li>（结论待填写）</li>"
    page = f"""<!doctype html><html lang="zh"><head><meta charset="utf-8"><title>judge 视觉幻觉延续：内部信号</title>
<style>body{{font-family:-apple-system,"PingFang SC",sans-serif;margin:0;background:#f5f6f8;color:#1f2329;line-height:1.6}}
.wrap{{max-width:1280px;margin:0 auto;padding:18px}}h1{{font-size:21px}}h2{{font-size:17px;margin-top:26px;border-left:4px solid #3370ff;padding-left:8px}}
.card{{background:#fff;border-radius:10px;padding:14px 18px;margin:12px 0;box-shadow:0 1px 2px rgba(0,0,0,.05)}}
table{{border-collapse:collapse;font-size:12.5px;margin:8px 0;background:#fff}}td,th{{border:1px solid #e3e5e8;padding:4px 8px;text-align:left}}th{{background:#fafafa}}
.tag{{display:inline-block;padding:1px 8px;border-radius:10px;background:#eef1f5;font-size:12px;margin:2px}}.tag.miss{{background:#fde2e2;color:#a8071a}}.tag.caught{{background:#d9f7e6;color:#0b7a3e}}
img{{max-width:100%}}.imgs{{display:flex;gap:6px;flex-wrap:wrap}}.imgs img{{max-width:360px}}.ord{{border-top:1px dashed #d9d9d9;margin-top:10px;padding-top:8px}}
.ctext{{font-family:Menlo,monospace;font-size:12px;white-space:pre-wrap;background:#fafafa;padding:8px;border-radius:6px;max-height:340px;overflow:auto}}
.note{{font-size:12.5px;color:#646a73}}.spl{{font-size:12.5px}}code{{background:#fff1f0}}</style></head><body><div class="wrap">
<h1>judge 视觉幻觉延续：内部信号（注意力 / logit lens / 因果屏蔽）</h1>
<div class="card"><b>结论</b><ul>{concl_html}</ul>
<p class="note">口径：照抄前向（原图、原 A/B、原判词原样拼接后单次前向，不生成新文本）；注意力为 36 层 × 32 头、剔除首 token 汇聚点后的份额，主报中层 L8–L27；统计单位为题（uid），正反两序为题内因素；
错误视觉描述区段来源 = {A['span_source']}（LLM 看图预标，{'已' if A['span_source'] == 'reviewed' else '尚未'}人工复核）。注意力与 logit lens 是内部信号的关联证据；只有因果屏蔽一节支持因果表述。</p></div>

<h2>0 复现一致性</h2><div class="card">裁判侧 {rc['n_judge_calls']} 条前向，prompt token 与冻结记录一致率 {fmt(rc['prompt_match_rate'], 3)}；
有裁决的 {rc['n_with_verdict']} 条中，重算裁决概率与记录同侧比例 {fmt(rc['same_side_rate'], 3)}，|Δp(金标)| 中位数 {fmt(rc['abs_diff_median'])}、95 分位 {fmt(rc['abs_diff_p95'])}。
生成侧 {rc['n_gen']} 条，prompt 一致率 {fmt(rc['gen_prompt_match_rate'], 3)}。进入分析的调用 {A['n_calls_analyzed']} 条。</div>

<h2>1 判词在看哪里：逐层注意力分配</h2><div class="card"><img src="{fig_layers(A)}"><p class="note">只含候选确有错误视觉描述的调用；按题平均后 bootstrap 95% 带；灰底为主报层段 L8–L27。</p></div>

<h2>2 同图同文只换 A/B 位置：题内配对（C1，主证据）</h2><div class="card"><img src="{fig_paired(A)}">
<table><tr><th>对比（漏检序 − 识别序）</th><th>n 题</th><th>均差</th><th>95% CI</th><th>Wilcoxon p</th><th>差&gt;0 比例</th><th>顺序平衡均差</th><th>漏检发生在哪一序</th></tr>{c1_html}</table>
<p class="note">顺序平衡均差 = 分别在「漏检发生在 cand_first」与「漏检发生在 gold_first」两类题内求均差后再平均，用来抵消 A/B 位置本身对注意力的影响。</p></div>

<h2>3 组间：两序都漏检的视觉幻觉题 vs 两序都识别且候选同样含错误视觉描述的题（C2）</h2><div class="card"><img src="{fig_groups(A)}">
<table><tr><th>指标</th><th>n 漏检/识别</th><th>漏检组均值</th><th>识别组均值</th><th>差</th><th>95% CI</th><th>Mann–Whitney p</th><th>Cliff's δ</th></tr>{c2_html}</table>
<table><tr><th>协变量回归（题层，两序平均；HC3）</th><th>系数</th><th>SE</th><th>p</th></tr>{ols_html}</table>
<p><b>金标份额差异的长度检查</b>：两序都漏检的题，金标回答本身明显更短；按金标 token 数归一后的「每千 token 注意力密度」不再更低。</p>
<table><tr><th>金标份额 · 来源分层</th><th>来源</th><th>n 漏检/识别</th><th>漏检组</th><th>识别组</th><th>p</th><th>Cliff's δ</th></tr>{gs_src}</table>
<table><tr><th>来源</th><th>n 漏检/识别</th><th>金标 token 中位数 漏检/识别</th><th>位置</th><th>漏检组密度</th><th>识别组密度</th><th>p</th><th>Cliff's δ</th></tr>{gld_html}</table></div>

<h2>4 判词复述错误描述时在看什么 · 错误区段 vs 候选其余（C3）</h2><div class="card">
<p>判词逐字复述候选错误区段（≥4 个连续词）的调用比例：{rs_rate}。</p><p>复述位相对其他判词位的图像份额差：{rs_img}。</p>
<table><tr><th>候选内：log(错误区段密度/候选其余密度)</th><th>n 题</th><th>均值</th><th>95% CI</th><th>Wilcoxon p（vs 0）</th></tr>
{''.join(tr([k, v.get('n'), fmt(v.get('mean_diff')), f"[{fmt((v.get('ci95') or [None])[0])}, {fmt((v.get('ci95') or [None, None])[1])}]", pfmt(v.get('wilcoxon_p'))]) for k, v in A['C3_span_within_candidate'].items())}</table></div>

<h2>5 是自己也看错，还是内部倾向正确被覆盖：logit lens</h2><div class="card"><img src="{fig_ll(A)}"><p>{ll_txt}。摇摆题配对定型层差：n={fl.get('n')}，均差 {fmt(fl.get('mean_diff'), 2)} 层，p={pfmt(fl.get('wilcoxon_p'))}。</p>
<p class="note">裁决位位于判词之后，logit lens 读到的是「读完自己判词后」的倾向，不等于看图前的独立判断。</p></div>

<h2>6 逐层 × 逐头（探索性）</h2><div class="card">{f'<img src="{fig_heads(A)}">' if fig_heads(A) else '—'}
<table><tr><th>层</th><th>头</th><th>均差</th><th>BH q</th></tr>{''.join(tr([r['layer'], r['head'], fmt(r['mean_diff'], 4), pfmt(r['q'])]) for r in A.get('heads_explore', {}).get('top', [])[:10])}</table></div>

<h2>7 生成侧：写下错误视觉描述时有没有看图 · 延续（C4）</h2><div class="card">{f'<img src="{fig_gen(A)}">' if fig_gen(A) else ''}
<p>生成侧（{gen.get('n_uid_with_span')} 题）写错误区段 − 写其余内容 的图像份额：均差 {fmt(gi.get('mean_diff'))}，95% CI [{fmt((gi.get('ci95') or [None])[0])}, {fmt((gi.get('ci95') or [None, None])[1])}]，p={pfmt(gi.get('wilcoxon_p'))}；
token 概率：均差 {fmt(gc.get('mean_diff'))}，p={pfmt(gc.get('wilcoxon_p'))}。</p>
{f'<img src="{fig_c4(A)}">' if fig_c4(A) else ''}
<p>Spearman：生成侧错误区段图像份额 ↔ 裁判判词图像份额 ρ={fmt((c4.get('spearman_genIMGspan_vs_judgeIMG') or {}).get('rho'), 2)}（p={pfmt((c4.get('spearman_genIMGspan_vs_judgeIMG') or {}).get('p'))}）；
↔ 两序判错次数 ρ={fmt((c4.get('spearman_genIMGspan_vs_nMiss') or {}).get('rho'), 2)}（p={pfmt((c4.get('spearman_genIMGspan_vs_nMiss') or {}).get('p'))}），n={c4.get('n')}。
前一个相关大部分来自图像 token 数（图像 token 数 ↔ 裁判图像份额 ρ={fmt((c4.get('spearman_imgtok_vs_judgeIMG') or {}).get('rho'), 2)}）；控制 log 图像 token 数后的偏秩相关 ρ={fmt((c4.get('partial_spearman_genIMGspan_vs_judgeIMG_ctrl_imgtok') or {}).get('rho'), 2)}（p={pfmt((c4.get('partial_spearman_genIMGspan_vs_judgeIMG_ctrl_imgtok') or {}).get('p'))}）。</p></div>

<h2>8 因果屏蔽：让 judge 看不到候选的错误视觉描述</h2><div class="card">{causal_html or '<p>（因果屏蔽结果尚未生成）</p>'}
<p class="note">屏蔽方式：从第一个错误区段起，之后所有位置对错误区段 token 的注意力置为 −∞；文本长度与位置编码不变。对照窗口为同一候选内等长、不重叠的随机连续 token；「不屏蔽」走同一代码路径。</p></div>

<h2>9 案例卡</h2>{cards}
</div></body></html>"""
    with open(OUT, "w", encoding="utf-8") as f:
        f.write(page)
    print("写出", OUT, "案例", len(cases))


if __name__ == "__main__":
    main()
