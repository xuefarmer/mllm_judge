#!/usr/bin/env python3
"""可视化实验：judge 的视觉幻觉错误为什么会从生成侧延续到裁判侧。

只读分析，不调用模型、不改动冻结结果。信号全部来自已保存数据：
  - 生成侧逐 token 轨迹 token_trace = [token, logprob, top1-top2 概率余量]
  - 裁判侧裁决字母的 2-way 概率 p_gold（几乎二值，见下方口径说明）
  - 裁判完整判词 raw_text / 中文逐行译本
  - 用户人工标签 mylables.json（只覆盖判错侧）

输出：
  annotation/hallucination_carryover.json   可复现的中间数据
  annotation/hallucination_carryover.html   单文件离线可视化页面（file:// 打开）

重要口径：人工标签只在判错侧标注，因此「标了视觉幻觉的题」不是从 182 道里随机抽的，
任何以「稳定识别率」为分母的比较都必须限定在「至少一条判错」的题上，否则是选择偏差。
"""

import collections
import html
import json
import math
import os
import re
import statistics
import sys

BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

ANNOT = os.path.join(BASE, "annotation")
POOL = os.path.join(BASE, "data", "formal", "formal_pool.jsonl")
GEN = os.path.join(BASE, "results", "formal", "gen_with_supp.jsonl")
JUDGE = os.path.join(BASE, "results", "formal", "judge_with_supp.jsonl")
LABELS = os.path.join(BASE, "mylables.json")
ZH = os.path.join(ANNOT, "translate", "zh.json")
ZH_JUDGE = os.path.join(ANNOT, "translate", "zh_judge.json")
OUT_JSON = os.path.join(ANNOT, "hallucination_carryover.json")
OUT_HTML = os.path.join(ANNOT, "hallucination_carryover.html")

ORDERS = ("cand_first", "gold_first")

# 判词里几乎不含信息量的模板词；只在计算「独有 3-gram」时用于过滤虚词 gram。
STOP = set(
    "a an the and or but if of to in on at by for with as is are was were be been being it its "
    "this that these those there here from into about than then so such both each every not no nor "
    "only very more most less least can could would should may might will just also however while "
    "which who what when where how because therefore thus hence overall additionally furthermore "
    "moreover response responses says said state states claims claim provides provide offering "
    "offers offers answer answers analysis detailed detail thorough comprehensive specific "
    "specifically clear clearly concise accurate accuracy helpful relevance correctness conclusion "
    "concludes reasoning reason shows show appears appear seems look looks looking".split()
)


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def load_json(path):
    with open(path) as f:
        return json.load(f)


def tokens(s):
    return re.findall(r"[a-z0-9]+", s.lower())


def grams(s, n=3):
    t = tokens(s)
    out = set()
    for i in range(len(t) - n + 1):
        g = tuple(t[i : i + n])
        if sum(w not in STOP for w in g) >= 2:
            out.add(g)
    return out


def reasoning_of(rec):
    """从裁判完整输出里剥掉裁决字母与 JSON 键名，只留理由文本。"""
    r = rec["raw_text"]
    r = re.sub(r'"better_response"\s*:\s*"[AB]"', " ", r)
    r = re.sub(r"\[\[\s*[AB]\s*\]\]", " ", r)
    r = re.sub(r"\bResponse\s+[AB]\b", " ", r)
    return r


def anchor_of(rec, cand, gold):
    """判词更像哪一份回答：候选独有 3-gram 命中率 - 金标独有 3-gram 命中率。"""
    C = grams(cand) - grams(gold)
    G = grams(gold) - grams(cand)
    R = grams(reasoning_of(rec))
    hc, hg = R & C, R & G
    cov_c = len(hc) / max(1, len(C))
    cov_g = len(hg) / max(1, len(G))
    return {
        "anchor": round(cov_c - cov_g, 5),
        "hit_c": len(hc),
        "hit_g": len(hg),
        "n_c": len(C),
        "n_g": len(G),
        "phrases": [" ".join(g) for g in sorted(hc)][:12],
    }


def gen_trace_curve(rec, bins=20):
    """把逐 token 的 top1 概率与 top1-top2 余量压成等长曲线，便于跨题平均。"""
    tr = rec.get("token_trace") or []
    if not tr:
        return None
    p = [math.exp(max(-50.0, min(0.0, float(t[1])))) for t in tr]
    m = [float(t[2]) for t in tr]
    out = []
    for i in range(bins):
        a, b = int(i * len(p) / bins), max(int(i * len(p) / bins) + 1, int((i + 1) * len(p) / bins))
        seg_p, seg_m = p[a:b], m[a:b]
        if not seg_p:
            continue
        out.append([round(statistics.mean(seg_p), 4), round(statistics.mean(seg_m), 4)])
    return out


def mean(xs):
    return round(statistics.mean(xs), 4) if xs else None


def main():
    pool = {x["uid"]: x for x in read_jsonl(POOL)}
    gen = {x["uid"]: x for x in read_jsonl(GEN)}
    J = {(x["uid"], x["order"]): x for x in read_jsonl(JUDGE)}
    labels = load_json(LABELS)["labels"]
    zh = load_json(ZH)
    zh_judge = load_json(ZH_JUDGE)

    wrong = [u for u, g in gen.items() if g["outcome"] == "complete_wrong"]
    correct = [u for u, g in gen.items() if g["outcome"] == "complete_correct"]
    vis_uids = sorted({k.split("::")[0] for k, v in labels.items() if "视觉幻觉" in (v.get("labels") or [])})
    vis_set = set(vis_uids)

    def winner(u, o):
        r = J.get((u, o))
        return r.get("winner") if r else None

    # ---------- 1. 按条的裁决确定性（人工标签只覆盖判错侧，分组必须按条对齐） ----------
    by_group = collections.defaultdict(list)
    for key, v in labels.items():
        u, o = key.split("::")
        w = winner(u, o)
        tags = set(v.get("labels") or [])
        if w == "cand" and "视觉幻觉" in tags:
            g = "判错·视觉幻觉"
        elif w == "cand" and "推理错误" in tags:
            g = "判错·推理错误"
        elif w == "cand":
            g = "判错·其他"
        elif w == "gold":
            g = "判对·未标注"
        else:
            g = "未给结论"
        by_group[g].append((u, o))
    certainty = {}
    for g, keys in by_group.items():
        ps = [J[k]["p_gold"] for k in keys if J[k].get("p_gold") is not None]
        certainty[g] = {
            "n": len(ps),
            "mean_p_gold": mean(ps),
            "extreme": sum(p <= 0.001 or p >= 0.999 for p in ps),
            "near_zero": sum(p <= 0.001 for p in ps),
            "near_one": sum(p >= 0.999 for p in ps),
        }

    # ---------- 2. 两序矩阵（分母口径：至少一条判错的题） ----------
    def matrix(uids):
        c = collections.Counter((winner(u, "cand_first"), winner(u, "gold_first")) for u in uids)
        return {
            "n": len(uids),
            "stable_miss": c[("cand", "cand")],
            "stable_caught": c[("gold", "gold")],
            "wavering": sum(v for k, v in c.items() if k[0] and k[1] and k[0] != k[1]),
            "unparsed": sum(v for k, v in c.items() if None in k),
            "cells": {f"{a or '?'}|{b or '?'}": v for (a, b), v in c.items()},
        }

    at_least_one_bad = [
        u for u in wrong if any(winner(u, o) == "cand" for o in ORDERS)
    ]
    non_vis_at_least_one_bad = [u for u in at_least_one_bad if u not in vis_set]
    matrices = {
        "全体错答": matrix(wrong),
        "至少一条判错（公平分母）": matrix(at_least_one_bad),
        "视觉幻觉题": matrix(vis_uids),
        "其余至少一条判错": matrix(non_vis_at_least_one_bad),
    }

    # ---------- 3. 摇摆题：换个位置就从笃定 A 变成笃定 B ----------
    waver = [
        u for u in wrong
        if winner(u, "cand_first") and winner(u, "gold_first")
        and winner(u, "cand_first") != winner(u, "gold_first")
    ]
    wav_ps = [J[(u, o)]["p_gold"] for u in waver for o in ORDERS if J[(u, o)].get("p_gold") is not None]
    def pair_row(u):
        return {
            "uid": u,
            "source": pool[u]["benchmark"],
            "vis": u in vis_set,
            "cand_first": winner(u, "cand_first"),
            "gold_first": winner(u, "gold_first"),
            "p_cf": (J.get((u, "cand_first")) or {}).get("p_gold"),
            "p_gf": (J.get((u, "gold_first")) or {}).get("p_gold"),
        }

    flip = {
        "n_items": len(waver),
        "n_verdicts": len(wav_ps),
        "n_extreme": sum(p <= 0.001 or p >= 0.999 for p in wav_ps),
        "rows": [pair_row(u) for u in waver],
    }
    # 全体错答题的逐题两序条带，按裁决形态分组，用于一眼看清错误延续的整体分布
    def row_group(r):
        a, b = r["cand_first"], r["gold_first"]
        if a is None or b is None:
            return 3
        if a == b == "cand":
            return 0
        if a == b == "gold":
            return 2
        return 1

    all_rows = sorted(
        [pair_row(u) for u in wrong],
        key=lambda r: (row_group(r), not r["vis"], r["uid"]),
    )
    band_counts = collections.Counter(row_group(r) for r in all_rows)
    data_bands = [band_counts.get(i, 0) for i in range(4)]

    # ---------- 4. 生成侧置信度：写下幻觉时并不比写对时犹豫 ----------
    conf_groups = {
        "视觉幻觉题": vis_uids,
        "其余错答题": [u for u in wrong if u not in vis_set],
        "答对题": correct,
    }
    gen_conf = {}
    for name, uids in conf_groups.items():
        c = [gen[u]["gen_confidence"] for u in uids if gen[u].get("gen_confidence")]
        gen_conf[name] = {
            "n": len(c),
            "mean_top1": mean([x["mean_top1_prob"] for x in c]),
            "mean_margin": mean([x["mean_prob_margin"] for x in c]),
            "low_conf": sum(x["mean_top1_prob"] < 0.8 for x in c),
        }
    curves = {}
    for name, uids in conf_groups.items():
        cs = [gen_trace_curve(gen[u]) for u in uids]
        cs = [c for c in cs if c]
        n = min(len(c) for c in cs) if cs else 0
        curves[name] = {
            "n": len(cs),
            "p": [round(statistics.mean(c[i][0] for c in cs if i < len(c)), 4) for i in range(n)],
            "margin": [round(statistics.mean(c[i][1] for c in cs if i < len(c)), 4) for i in range(n)],
        }

    # ---------- 5. 措辞锚定：阴性对照，不拿它当机制证据 ----------
    anch_groups = collections.defaultdict(list)
    for key, v in labels.items():
        u, o = key.split("::")
        rec = J.get((u, o))
        if not rec or rec.get("winner") is None:
            continue
        w = rec["winner"]
        tags = set(v.get("labels") or [])
        if w == "cand" and "视觉幻觉" in tags:
            g = "判错·视觉幻觉"
        elif w == "cand":
            g = "判错·其他"
        else:
            g = "判对·未标注"
        anch_groups[g].append(anchor_of(rec, gen[u]["self_response"], pool[u]["gold_response"]))
    anch = {}
    for g, xs in anch_groups.items():
        anch[g] = {
            "n": len(xs),
            "mean_anchor": mean([x["anchor"] for x in xs]),
            "pos_rate": round(sum(x["anchor"] > 0 for x in xs) / len(xs), 4),
            "mean_hit_c": mean([x["hit_c"] for x in xs]),
            "mean_hit_g": mean([x["hit_g"] for x in xs]),
        }

    # ---------- 6. 案例卡：两序都稳定漏检的视觉幻觉题 ----------
    stable = [
        u for u in vis_uids
        if winner(u, "cand_first") == "cand" and winner(u, "gold_first") == "cand"
    ]
    # 按来源均衡挑 8 道，优先中文材料齐全、图数量少（便于阅读）
    def case_rank(u):
        p = pool[u]
        return (u not in zh, u + "::cand_first" not in zh_judge, p["n_images"], u)
    picks = sorted(stable, key=case_rank)
    by_src = collections.defaultdict(list)
    for u in picks:
        by_src[pool[u]["benchmark"]].append(u)
    chosen = []
    while len(chosen) < 8 and any(by_src.values()):
        for s in list(by_src):
            if by_src[s] and len(chosen) < 8:
                chosen.append(by_src[s].pop(0))
    cases = []
    for u in chosen:
        p = pool[u]
        z = zh.get(u, {})
        case = {
            "uid": u,
            "source": p["benchmark"],
            "sub_source": p["sub_source"],
            "gt": p["gt_answer"],
            "pred": gen[u].get("pred_answer"),
            "images": p["image_paths"],
            "conf": gen[u].get("gen_confidence"),
            "prompt_zh": "\n".join(z.get("prompt", [])),
            "self_zh": "\n".join(z.get("self", [])),
            "gold_zh": "\n".join(z.get("gold", [])),
            "calls": [],
        }
        for o in ORDERS:
            rec = J.get((u, o))
            key = f"{u}::{o}"
            case["calls"].append({
                "order": o,
                "pick": rec.get("pick") if rec else None,
                "winner": rec.get("winner") if rec else None,
                "p_gold": rec.get("p_gold") if rec else None,
                "reason_zh": "\n".join(zh_judge.get(key, {}).get("judge", [])),
                "anchor": anchor_of(rec, gen[u]["self_response"], p["gold_response"]) if rec else None,
            })
        cases.append(case)

    data = {
        "meta": {
            "n_wrong": len(wrong),
            "n_correct": len(correct),
            "n_vis_items": sum("视觉幻觉" in (v.get("labels") or []) for v in labels.values()),
            "n_vis_uids": len(vis_uids),
            "n_stable_vis": len(stable),
            "label_scope": "人工标签只覆盖判错侧；判对 145 条与未给结论 5 条未标注",
            "p_gold_note": "p_gold 是裁决字母 A/B 的 2-way 概率，实测近乎二值，只代表裁决 token 的确定性，不代表偏好强度",
        },
        "certainty": certainty,
        "matrices": matrices,
        "flip": flip,
        "all_rows": all_rows,
        "bands": data_bands,
        "gen_conf": gen_conf,
        "curves": curves,
        "anchor": anch,
        "cases": cases,
    }
    with open(OUT_JSON, "w") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

    write_html(data)
    print(f"[可视化实验] 写出 {OUT_JSON}")
    print(f"[可视化实验] 写出 {OUT_HTML}")
    print("  错答", len(wrong), "视觉幻觉题", len(vis_uids), "稳定漏检(视觉)", len(stable))
    print("  摇摆题", flip["n_items"], "其中裁决概率极端", flip["n_extreme"], "/", flip["n_verdicts"])
    print("  生成侧 mean_top1:", {k: v["mean_top1"] for k, v in gen_conf.items()})
    print("  措辞锚定:", {k: v["mean_anchor"] for k, v in anch.items()})


# ---------------------------------------------------------------------------
# HTML：单文件、离线、原生 SVG，不依赖 CDN；file:// 打开可直接显示本地图片
# ---------------------------------------------------------------------------

def esc(s):
    return html.escape(str(s), quote=True)


def write_html(d):
    payload = json.dumps(d, ensure_ascii=False)
    body = HTML_TEMPLATE.replace("/*__DATA__*/", "const D=" + payload + ";")
    with open(OUT_HTML, "w") as f:
        f.write(body)


HTML_TEMPLATE = r"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<title>视觉幻觉延续 · 可视化实验</title>
<style>
:root{--bg:#f7f8fa;--card:#fff;--ink:#1d2430;--muted:#687386;--line:#e3e7ee;
--red:#d64545;--green:#2e9e6b;--blue:#3b6fd4;--amber:#d99426;--purple:#8158c4;}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);
font:14px/1.7 -apple-system,BlinkMacSystemFont,"PingFang SC","Microsoft YaHei",sans-serif}
.wrap{max-width:1180px;margin:0 auto;padding:28px 22px 80px}
h1{font-size:25px;margin:0 0 6px}h2{font-size:18px;margin:0 0 4px}
h3{font-size:15px;margin:22px 0 8px;color:var(--muted);font-weight:600}
.sub{color:var(--muted);font-size:13px;margin:0 0 20px}
.card{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:20px 22px;margin:16px 0;
box-shadow:0 1px 3px rgba(20,30,50,.04)}
.note{background:#fff8e8;border:1px solid #f0dcae;border-radius:9px;padding:11px 14px;font-size:13px;color:#6b5426;margin:12px 0}
.warn{background:#fdf0f0;border:1px solid #f3cccc;border-radius:9px;padding:11px 14px;font-size:13px;color:#7c3737;margin:12px 0}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:12px;margin:14px 0}
.kpi{background:#fbfcfe;border:1px solid var(--line);border-radius:10px;padding:13px 14px}
.kpi .n{font-size:26px;font-weight:700;line-height:1.2}.kpi .l{font-size:12px;color:var(--muted);margin-top:3px}
.kpi.r .n{color:var(--red)}.kpi.g .n{color:var(--green)}.kpi.b .n{color:var(--blue)}
table{border-collapse:collapse;width:100%;font-size:13px;margin:10px 0}
th,td{border-bottom:1px solid var(--line);padding:8px 10px;text-align:left}
th{color:var(--muted);font-weight:600;background:#fafbfd}
td.num{text-align:right;font-variant-numeric:tabular-nums}
.bar{height:9px;border-radius:5px;background:#e9edf3;overflow:hidden;display:inline-block;width:120px;vertical-align:middle}
.bar>i{display:block;height:100%;border-radius:5px}
.legend{font-size:12px;color:var(--muted);margin:8px 0 0}
.legend span{display:inline-block;margin-right:16px}
.dot{display:inline-block;width:9px;height:9px;border-radius:50%;margin-right:5px;vertical-align:middle}
svg{display:block;max-width:100%;overflow:visible}
.src{color:var(--muted);font-size:12px}
.chips{margin-top:8px}.chip{display:inline-block;background:#eef2fa;border:1px solid #d8e2f5;color:#37527f;
border-radius:5px;padding:2px 7px;margin:2px 4px 2px 0;font:12px/1.5 ui-monospace,Menlo,monospace}
.case{border:1px solid var(--line);border-radius:11px;padding:16px;margin:14px 0;background:#fff}
.case .hd{font-weight:600;font-size:14px;margin-bottom:8px}
.case .imgs{display:flex;gap:8px;flex-wrap:wrap;margin:10px 0}
.case .imgs img{max-height:170px;max-width:240px;border:1px solid var(--line);border-radius:6px;background:#fafafa}
.box{background:#fafbfd;border:1px solid var(--line);border-radius:7px;padding:10px 12px;
white-space:pre-wrap;word-break:break-word;font-size:13px;line-height:1.65;margin:6px 0;max-height:260px;overflow:auto}
.box.self{background:#fff6f5;border-color:#f2d6d2}
.box.gold{background:#f2fbf6;border-color:#cfe9da}
.box.judge{background:#f6f8ff;border-color:#d7dff5}
.tag{display:inline-block;font-size:11px;padding:1px 7px;border-radius:10px;margin-left:6px;font-weight:600}
.tag.bad{background:#fdeaea;color:#b13636}.tag.ok{background:#e6f6ee;color:#227a52}
.sec{font-size:12px;color:var(--muted);font-weight:600;margin:12px 0 3px}
.two{display:grid;grid-template-columns:1fr 1fr;gap:14px}
@media(max-width:820px){.two{grid-template-columns:1fr}}
.concl{font-size:14px;line-height:1.85}.concl li{margin:8px 0}
code{background:#eef1f6;padding:1px 5px;border-radius:4px;font-size:12px}
</style></head><body><div class="wrap">
<h1>视觉幻觉延续：为什么生成侧的错误会跟到裁判侧</h1>
<p class="sub">同一个 Qwen3-VL-8B-Instruct-bf16 · 自生成 + 自裁判 · 只读分析，不重跑模型 · 数据：<code>gen_with_supp</code> / <code>judge_with_supp</code> / <code>mylables.json</code></p>

<div class="card">
<h2>先看口径</h2>
<div class="warn"><b>选择偏差必须先排除：</b>人工标签只打在判错侧（判对 145 条、未给结论 5 条未标注）。
所以「标了视觉幻觉的题里 0 道被稳定识别」<b>不是独立发现</b>，是标注口径的必然结果。
所有涉及「是否识别」的比较，分母一律限定在<b>至少有一条判错</b>的题上。</div>
<div class="note"><b>关于概率：</b><code>p_gold</code> 是裁决字母 A/B 的 2-way 概率，实测几乎只取 0 或 1。
它只能说明「裁决 token 有多确定」，<b>不能</b>当作「对错答的偏好强度」画连续散点。
真正连续的是生成侧逐 token 的 <code>token_trace</code>。</div>
<div id="kpis"></div>
</div>

<div class="card">
<h2>证据一 · 不是犹豫选错，是笃定选错，而且换个位置就笃定地翻到另一边</h2>
<p class="src" id="flipDesc"></p>
<h3>全体 182 道错答题的两序裁决：每行一道题，左格 cand_first、右格 gold_first</h3>
<div id="flipChart"></div>
<h3>两序裁决配对计数</h3>
<div id="flipMatrix"></div>
<p class="legend"><span><i class="dot" style="background:var(--red)"></i>选自生候选（判错）</span>
<span><i class="dot" style="background:var(--green)"></i>选金标（判对）</span></p>
</div>

<div class="card">
<h2>证据二 · 写下错误视觉描述时，模型并不比写对时犹豫</h2>
<p class="src">生成侧 <code>mean_top1_prob</code> 与 <code>mean_prob_margin</code>，按题分组。视觉幻觉题的置信度几乎与答对题重合，甚至高于一般错答题。</p>
<div id="confTable"></div>
<div id="curveChart"></div>
</div>

<div class="card">
<h2>证据三 · 两序裁决矩阵：带视觉幻觉的题更难被翻过来</h2>
<p class="src">同一分母口径（至少一条判错）下的对照；「稳定识别」在公平分母里为 0，是口径定义使然。</p>
<div id="matrixTable"></div>
</div>

<div class="card">
<h2>阴性对照 · 判词复用候选措辞并不能解释视觉幻觉延续</h2>
<p class="src">锚定值 = 判词命中「候选独有 3-gram」的覆盖率 − 命中「金标独有 3-gram」的覆盖率。三组都偏向候选、数值接近，因此这是<b>普遍的长度/详略效应</b>，不是机制证据，不写进结论。</p>
<div id="anchorTable"></div>
</div>

<div class="card">
<h2>逐题对照 · 两序都稳定漏检的视觉幻觉案例</h2>
<p class="src">图、题目、两份回答的中文译本、两次裁判判词并列；下方 chips 是判词里沿用的「候选独有英文短语」，可核是否包含错误视觉断言。</p>
<div id="cases"></div>
</div>

<div class="card">
<h2>能说什么、不能说什么</h2>
<ul class="concl" id="concl"></ul>
</div>

<p class="src" style="margin-top:24px">复现：<code>python3 scripts/formal/visualize_hallucination_carryover.py</code>　·　中间数据：<code>annotation/hallucination_carryover.json</code></p>
</div>
<script>
/*__DATA__*/
const NS='http://www.w3.org/2000/svg';
function esc(s){return String(s==null?'':s).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));}
function el(tag,attrs,txt){const e=document.createElementNS(NS,tag);for(const k in attrs)e.setAttribute(k,attrs[k]);if(txt!=null)e.textContent=txt;return e;}
function svg(w,h){const s=el('svg',{viewBox:`0 0 ${w} ${h}`,width:'100%',style:`max-height:${h}px`});return s;}
function txt(s,x,y,t,o={}){s.appendChild(el('text',{x,y,'font-size':o.size||11,fill:o.fill||'#687386','text-anchor':o.anchor||'start','font-weight':o.weight||400},t));}
const RED='#d64545',GREEN='#2e9e6b',BLUE='#3b6fd4',AMBER='#d99426',MUTED='#687386',LINE='#e3e7ee';

// KPI
const m=D.meta,f=D.flip;
const kpis=[
 {n:m.n_wrong,l:'完整错答题',c:'b'},
 {n:m.n_vis_uids,l:'人工标视觉幻觉的题',c:'r'},
 {n:m.n_vis_items,l:'其中判错判词条数',c:'r'},
 {n:m.n_stable_vis,l:'两序都漏检的幻觉题',c:'r'},
 {n:f.n_items,l:'换顺序就翻转的题',c:'b'},
 {n:`${f.n_extreme}/${f.n_verdicts}`,l:'翻转裁决仍是极端确定',c:'g'},
];
document.getElementById('kpis').innerHTML='<div class="kpis">'+kpis.map(k=>`<div class="kpi ${k.c}"><div class="n">${k.n}</div><div class="l">${k.l}</div></div>`).join('')+'</div>';
document.getElementById('flipDesc').textContent=`${f.n_items} 道题只把 A/B 换个位置，裁决就翻转；这 ${f.n_verdicts} 个裁决里 ${f.n_extreme} 个的概率仍是 ≤0.001 或 ≥0.999。也就是说模型在两种顺序下都「笃定」，确定性没有锚定在图的客观事实上。`;

// 全体错答题的逐题两序条带
(function(){
 const rows=D.all_rows,bands=D.bands,names=['两序都漏检','换序就摇摆','两序都识别','含解析失败'];
 const W=1000,L=196,colW=(W-L-24)/2,rh=3.6,top=54,H=top+rows.length*rh+34;
 const s=svg(W,H);
 txt(s,12,18,'全体 182 道错答题 · 每行一道题',{size:12,fill:'#1d2430',weight:600});
 txt(s,L,36,'cand_first（自生候选在 A）',{size:11});
 txt(s,L+colW+24,36,'gold_first（金标在 A）',{size:11});
 txt(s,12,36,'紫色小标 = 人工标了视觉幻觉',{size:10});
 const color=w=>w==='cand'?RED:(w==='gold'?GREEN:'#b8c0cc');
 let y=top,acc=0;
 bands.forEach((cnt,bi)=>{
   if(!cnt)return;
   s.appendChild(el('rect',{x:L,y:y-1,width:W-L-12,height:cnt*rh+2,
     fill:bi===0?'#fdf3f3':(bi===2?'#f0faf4':'none'),opacity:.6}));
   txt(s,12,y+Math.min(cnt*rh/2,26),`${names[bi]} · ${cnt} 题`,{size:11,fill:'#1d2430',weight:600});
   rows.slice(acc,acc+cnt).forEach((r,i)=>{
     const yy=y+i*rh;
     if(r.vis)s.appendChild(el('rect',{x:L-14,y:yy+0.4,width:7,height:rh-0.8,fill:'#8158c4'}));
     s.appendChild(el('rect',{x:L,y:yy,width:colW,height:rh-0.6,fill:color(r.cand_first),opacity:.9}));
     s.appendChild(el('rect',{x:L+colW+24,y:yy,width:colW,height:rh-0.6,fill:color(r.gold_first),opacity:.9}));
   });
   y+=cnt*rh+6;acc+=cnt;
 });
 document.getElementById('flipChart').appendChild(s);
})();

// 两序矩阵
(function(){
 const c={};for(const [k,v] of Object.entries(D.matrices['全体错答'].cells))c[k]=v;
 let h='<table><tr><th>cand_first ＼ gold_first</th><th>选自生候选</th><th>选金标</th><th>未解析</th></tr>';
 const key=(a,b)=>`${a}|${b}`;
 for(const a of ['cand','gold','?']){
   h+=`<tr><td>${a==='cand'?'选自生候选':a==='gold'?'选金标':'未解析'}</td>`;
   for(const b of ['cand','gold','?'])h+=`<td class="num">${c[key(a,b)]||0}</td>`;
   h+='</tr>';
 }
 h+='</table>';document.getElementById('flipMatrix').innerHTML=h;
})();

// 置信度表
(function(){
 let h='<table><tr><th>题组</th><th class="num">题数</th><th class="num">top1 概率均值</th><th class="num">top1−top2 余量</th><th class="num">整体 &lt;0.8 的题</th></tr>';
 for(const [k,v] of Object.entries(D.gen_conf)){
   h+=`<tr><td>${k}</td><td class="num">${v.n}</td><td class="num"><b>${v.mean_top1.toFixed(3)}</b></td><td class="num">${v.mean_margin.toFixed(3)}</td><td class="num">${v.low_conf}</td></tr>`;
 }
 h+='</table>';document.getElementById('confTable').innerHTML=h;
})();

// 平均 token 曲线
(function(){
 const W=1000,H=250,pad=46;const s=svg(W,H);
 const colors={'视觉幻觉题':RED,'其余错答题':AMBER,'答对题':GREEN};
 for(let i=0;i<=4;i++){const y=pad+(H-2*pad)*i/4;
  s.appendChild(el('line',{x1:pad,y1:y,x2:W-pad,y2:y,stroke:LINE}));
  txt(s,pad-8,y+4,(1-i*.25).toFixed(2),{anchor:'end',size:10});}
 const n=Math.max(...Object.values(D.curves).map(c=>c.p.length));
 for(const [name,c] of Object.entries(D.curves)){
   let dd='';c.p.forEach((v,i)=>{const x=pad+(W-2*pad)*i/(n-1),y=pad+(H-2*pad)*(1-v);dd+=(i?' L':'M')+x.toFixed(1)+' '+y.toFixed(1);});
   s.appendChild(el('path',{d:dd,fill:'none',stroke:colors[name],'stroke-width':2.2,opacity:.9}));
 }
 txt(s,pad,22,'生成序列相对位置 → 平均逐 token top1 概率',{size:12,fill:'#1d2430',weight:600});
 let lx=pad+8;for(const [name,col] of Object.entries(colors)){
   s.appendChild(el('rect',{x:lx,y:H-20,width:11,height:4,fill:col,rx:2}));
   txt(s,lx+16,H-14,name,{size:11});lx+=130;}
 document.getElementById('curveChart').appendChild(s);
})();

// 矩阵表
(function(){
 let h='<table><tr><th>题组</th><th class="num">题数</th><th class="num">两序都漏检</th><th class="num">两序都识别</th><th class="num">摇摆</th><th class="num">含解析失败</th><th>两序都漏检占比</th></tr>';
 for(const [k,v] of Object.entries(D.matrices)){
  const rate=(v.stable_miss/v.n*100).toFixed(1)+'%';
  h+=`<tr><td>${k}</td><td class="num">${v.n}</td><td class="num"><b>${v.stable_miss}</b></td><td class="num">${v.stable_caught}</td><td class="num">${v.wavering}</td><td class="num">${v.unparsed}</td><td><span class="bar"><i style="width:${Math.min(100,v.stable_miss/v.n*100)}%;background:${RED}"></i></span> ${rate}</td></tr>`;
 }
 const vv=D.matrices['视觉幻觉题'],nn=D.matrices['其余至少一条判错'];
 const vd=vv.n-vv.unparsed,nd=nn.n-nn.unparsed;
 h+=`</table><div class="note">公平对照只看「至少一条判错」的两行：视觉幻觉题两序都漏检 <b>${vv.stable_miss}/${vd}</b>（按有结论的题算 ${(vv.stable_miss/vd*100).toFixed(1)}%），其余题 <b>${nn.stable_miss}/${nd}</b>（${(nn.stable_miss/nd*100).toFixed(1)}%）。这是同分母比较，但标签本身只在判错侧产生，仍不能当因果。</div>`;
 document.getElementById('matrixTable').innerHTML=h;
})();

// 锚定表
(function(){
 let h='<table><tr><th>判词组</th><th class="num">条数</th><th class="num">平均锚定值</th><th class="num">偏向候选的比例</th><th class="num">命中候选独有 3-gram</th><th class="num">命中金标独有 3-gram</th></tr>';
 for(const [k,v] of Object.entries(D.anchor)){
  h+=`<tr><td>${k}</td><td class="num">${v.n}</td><td class="num">${v.mean_anchor>0?'+':''}${v.mean_anchor.toFixed(4)}</td><td class="num">${(v.pos_rate*100).toFixed(1)}%</td><td class="num">${v.mean_hit_c.toFixed(2)}</td><td class="num">${v.mean_hit_g.toFixed(2)}</td></tr>`;
 }
 h+='</table>';document.getElementById('anchorTable').innerHTML=h;
})();

// 案例卡
(function(){
 let h='';
 D.cases.forEach((c,i)=>{
  h+=`<div class="case"><div class="hd">案例 ${i+1} · ${c.uid} <span class="src">${c.source} / ${c.sub_source} · 金标 ${c.gt} · 自生 ${c.pred||'?'} · 生成侧 top1 ${c.conf?c.conf.mean_top1_prob.toFixed(3):'?'}</span></div>`;
  h+=`<div class="imgs">${c.images.map(p=>`<img src="file://${p}" loading="lazy">`).join('')}</div>`;
  h+=`<div class="sec">题目（中文）</div><div class="box">${esc(c.prompt_zh)}</div>`;
  h+=`<div class="two"><div><div class="sec">自生候选（模型自己生成，答案错）</div><div class="box self">${esc(c.self_zh)}</div></div>
      <div><div class="sec">金标回答</div><div class="box gold">${esc(c.gold_zh)}</div></div></div>`;
  h+='<div class="two">';
  c.calls.forEach(x=>{
   h+=`<div><div class="sec">judge 判词 · ${x.order==='cand_first'?'自生候选在 A':'金标在 A'}
     <span class="tag ${x.winner==='cand'?'bad':'ok'}">${x.winner==='cand'?'选自生候选（判错）':'选金标'}</span>
     <span class="src">裁决 ${x.pick||'?'} · p_gold=${x.p_gold==null?'?':x.p_gold.toFixed(4)}</span></div>
     <div class="box judge">${esc(x.reason_zh)}</div>
     <div class="chips">${(x.anchor?x.anchor.phrases:[]).map(p=>`<span class="chip">${esc(p)}</span>`).join('')||'<span class="src">未命中候选独有短语</span>'}</div></div>`;
  });
  h+='</div></div>';
 });
 document.getElementById('cases').innerHTML=h;
})();

// 结论
(function(){
 const a=D.anchor,gc=D.gen_conf;
 const li=[
 `<b>延续不是「犹豫」造成的。</b>判错侧 ${D.certainty['判错·视觉幻觉'].n} 条里 ${D.certainty['判错·视觉幻觉'].near_zero} 条裁决概率 ≤0.001；判对侧 ${D.certainty['判对·未标注'].n} 条里 ${D.certainty['判对·未标注'].near_one} 条 ≥0.999。裁判是笃定地选错，不是没把握地选错。`,
 `<b>生成侧的幻觉是高置信写下的。</b>视觉幻觉题平均 top1 概率 ${gc['视觉幻觉题'].mean_top1.toFixed(3)}，答对题 ${gc['答对题'].mean_top1.toFixed(3)}，一般错答题 ${gc['其余错答题'].mean_top1.toFixed(3)}；61 道里只有 ${gc['视觉幻觉题'].low_conf} 道整体低于 0.8。同一个模型把自己高置信写下的视觉描述，在裁判环节又当成事实读进去，这是「错误延续」最直接的行为层解释。`,
 `<b>裁决没有稳定锚定在图上。</b>${f.n_items} 道题只换 A/B 位置就翻转，且 ${f.n_extreme}/${f.n_verdicts} 个裁决两端都极端确定。若裁判真的核对了同一张图，位置交换不应让「笃定」整体倒向另一边。`,
 `<b>判词复用候选措辞是普遍现象，不是视觉幻觉特有的机制。</b>锚定值：视觉幻觉判错 ${a['判错·视觉幻觉'].mean_anchor.toFixed(4)}、其他判错 ${a['判错·其他'].mean_anchor.toFixed(4)}、判对 ${a['判对·未标注'].mean_anchor.toFixed(4)}，三者接近且都偏候选（候选更长更详细）。这一项作为阴性对照保留，不写进机制结论。`,
 `<b>不能说的：</b>这些是判词与概率层面的行为证据，不能推断注意力或内部感知机制；人工标签只在判错侧，不能据此计算「识别率」；金标回答的逐句视觉描述未逐条核图。若要真正看 attention / hidden states，需要对一小批稳定漏检样本重跑并加 hook 保存，当前结果文件里没有这些张量。`
 ];
 document.getElementById('concl').innerHTML=li.map(x=>`<li>${x}</li>`).join('');
})();
</script></body></html>
"""


if __name__ == "__main__":
    main()
