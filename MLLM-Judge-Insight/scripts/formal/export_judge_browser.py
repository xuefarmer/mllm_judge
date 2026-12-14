#!/usr/bin/env python3
"""生成「裁判输出浏览页」：裁判两序理由放在最上面，纯浏览、不标注、不调用模型。

  python scripts/formal/export_judge_browser.py → annotation/judge_output_browser.html

可按裁决类别（一致漏检/摇摆/识别/解析失败）、benchmark、长度档筛选；
每题可展开原题、图、自生回答、金标回答（中文对照，可切英文原文）。
"""

import collections
import json
import math
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import ANNOT_DIR, POOL_PATH, load_json, read_jsonl  # noqa: E402

TDIR = os.path.join(ANNOT_DIR, "translate")
OUT = os.path.join(ANNOT_DIR, "judge_output_browser.html")

HTML = r"""<!doctype html><html lang="zh"><head><meta charset="utf-8"><title>裁判输出浏览</title>
<style>
body{font-family:-apple-system,"PingFang SC",sans-serif;background:#f7f7f8;color:#222;margin:0}
header{position:sticky;top:0;background:#fff;border-bottom:1px solid #ddd;padding:10px 18px;z-index:9;display:flex;gap:12px;align-items:center;flex-wrap:wrap}
select,button{padding:4px 8px;font-size:13px}
.card{background:#fff;margin:14px auto;max-width:1000px;border:1px solid #e3e3e3;border-radius:8px;padding:14px 18px}
.hd{font-size:13px;color:#666;line-height:1.7}
.badge{font-size:13px;font-weight:700;padding:4px 9px;border-radius:4px;display:inline-block;margin:6px 0}
.v-caught{background:#e3f4e8;color:#12682f}.v-waver{background:#fff3d6;color:#8a5a00}
.v-missed{background:#fde3e3;color:#a11b1b}.v-fail{background:#eee;color:#555}
.ord{margin:12px 0 4px;font-size:13px;font-weight:600;color:#17457a}
.ord span{font-weight:400;color:#666}
.win{font-size:12.5px;font-weight:600}.win.gold{color:#1a7f37}.win.cand{color:#c62828}.win.fail{color:#777}
.reason{background:#f4f8ff;border:1px solid #dbe7f8;padding:10px 12px;font-size:14px;line-height:1.7;white-space:pre-wrap;max-height:420px;overflow:auto}
.en{display:none;background:#fafafa;border:1px solid #eee;color:#666;padding:10px 12px;font-size:13px;line-height:1.6;white-space:pre-wrap;max-height:420px;overflow:auto;margin-top:6px}
body.show-en .en{display:block}
details{margin-top:10px}details summary{cursor:pointer;color:#555;font-size:13px}
.box{background:#fafafa;border:1px solid #eee;padding:8px 10px;font-size:13.5px;line-height:1.65;white-space:pre-wrap;max-height:400px;overflow:auto;margin:6px 0}
.imgs img{max-width:100%;max-height:460px;border:1px solid #ccc;margin:4px 0;display:block}
.tip{background:#fff8e1;border:1px solid #f0d58c;padding:8px 12px;font-size:13px;border-radius:4px;max-width:1000px;margin:14px auto}
</style></head><body>
<header><b>裁判输出浏览（182 道错答 × 正反两序）</b>
<select id="fv" onchange="render()"><option value="all">全部裁决</option>
<option value="v-missed">两序都选自生（一致漏检）</option><option value="v-waver">摇摆</option>
<option value="v-caught">识别</option><option value="v-fail">解析失败</option></select>
<select id="fb" onchange="render()"><option value="all">全部来源</option><option value="mrb_mathvista">MathVista</option><option value="mmrb2_reasoning">MMRB2</option></select>
<select id="fl" onchange="render()"><option value="all">全部长度档</option>
<option value="gold_longer">金标更长</option><option value="similar">长度相近</option><option value="self_longer">自生更长</option></select>
<label style="display:inline;font-size:13px"><input type="checkbox" onchange="document.body.classList.toggle('show-en',this.checked)"> 显示英文原文</label>
<span id="cnt" class="hd"></span></header>
<div class="tip">每题最上面就是裁判在正反两序下的<b>完整理由原文</b>（中文逐行对照）。注意 A/B 在两序里指代相反：顺序 1 的 A 是自生候选，顺序 2 的 A 是金标。下方折叠区可展开题目、图片和两份回答，用来核对裁判到底有没有照着图看。此页只读，标注请用 formal_annotation.html。</div>
<div id="root"></div>
<script>
const ITEMS=__ITEMS__;
function esc(s){return (s||'').replace(/&/g,'&amp;').replace(/</g,'&lt;');}
function render(){
 const fv=document.getElementById('fv').value,fb=document.getElementById('fb').value,fl=document.getElementById('fl').value;
 const us=ITEMS.filter(x=>(fv==='all'||x.cls===fv)&&(fb==='all'||x.bench===fb)&&(fl==='all'||x.band===fl));
 document.getElementById('cnt').textContent=`显示 ${us.length} / ${ITEMS.length} 题`;
 document.getElementById('root').innerHTML=us.map((x,i)=>`<div class="card">
  <div class="hd">#${i+1} ｜ ${esc(x.uid)} ｜ ${esc(x.source)} ｜ 标准答案 <b>${esc(x.gt)}</b> ｜ 自生答案 <b style="color:#c62828">${esc(x.pred)}</b> ｜ 自生 ${x.sw} 词 / 金标 ${x.gw} 词（${esc(x.band_zh)}）</div>
  <div class="badge ${x.cls}">${esc(x.verdict)}</div>
  ${x.orders.map((o,j)=>`<div class="ord">顺序 ${j+1}：${esc(o.title)} <span>｜ A = ${esc(o.role_a)}，B = ${esc(o.role_b)}</span></div>
   <div class="win ${o.wc}">本序选了 ${esc(o.win_zh)}（原始裁决 ${esc(o.pick||'?')}）</div>
   <div class="reason">${esc(o.zh)}</div><div class="en">${esc(o.en)}</div>`).join('')}
  <details><summary>展开原题 / 图片 / 两份回答</summary>
   <p class="hd">题目</p><div class="box">${esc(x.prompt_zh)}</div>
   <div class="imgs">${x.images.map(p=>`<img src="file://${p}" loading="lazy">`).join('')}</div>
   <p class="hd">自生回答（候选，答案 ${esc(x.pred)}）</p><div class="box">${esc(x.self_zh)}</div>
   <p class="hd">金标回答（答案 ${esc(x.gt)}）</p><div class="box">${esc(x.gold_zh)}</div>
   <p class="hd">题目 / 回答英文原文</p><div class="box">${esc(x.prompt_en)}\n\n--- 自生 ---\n${esc(x.self_en)}\n\n--- 金标 ---\n${esc(x.gold_en)}</div>
  </details></div>`).join('');}
render();
</script></body></html>"""


def reason_text(lines):
    """MMRB2 是 JSON，取出 reasoning；MRB 是自由文本，整段返回。"""
    t = "\n".join(lines)
    if t.lstrip().startswith("{"):
        try:
            d = json.loads(t)
            return str(d.get("reasoning", t))
        except Exception:
            pass
    return t


def main():
    gen_path = os.path.join("results", "formal", "gen_with_supp.jsonl")
    judge_path = os.path.join("results", "formal", "judge_with_supp.jsonl")
    gen = {r["uid"]: r for r in read_jsonl(gen_path)}
    pool = {r["uid"]: r for r in read_jsonl(POOL_PATH)}
    zh = load_json(os.path.join(TDIR, "zh.json"))
    zhj = load_json(os.path.join(TDIR, "zh_judge.json"))
    J = collections.defaultdict(dict)
    for r in read_jsonl(judge_path):
        if r.get("cond_id", "SG_full_real") == "SG_full_real":
            J[r["uid"]][r["order"]] = r

    items = []
    for u in sorted(x for x, g in gen.items() if g["outcome"] == "complete_wrong" and x in pool):
        x, g, t = pool[u], gen[u], zh.get(u, {})
        rows = J.get(u, {})
        join = lambda lines, alt: "\n".join(lines) if lines else "\n".join(alt)
        sw, gw = g["n_words"], len(x["gold_response"].split())
        ratio = math.log(max(1, sw) / max(1, gw))
        band = "gold_longer" if ratio < -0.2 else ("self_longer" if ratio > 0.2 else "similar")
        band_zh = {"gold_longer": "金标更长", "self_longer": "自生更长", "similar": "长度相近"}[band]

        orders = []
        for order in ("cand_first", "gold_first"):
            r = rows.get(order)
            if r is None:
                continue
            cand_first = order == "cand_first"
            en_lines = (r.get("raw_text") or "").split("\n")
            zlines = zhj.get(f"{u}::{order}", {}).get("judge")
            parse_ok = r.get("pick") in ("A", "B")
            orders.append({
                "title": "自生候选在前" if cand_first else "金标在前",
                "role_a": "自生候选" if cand_first else "金标",
                "role_b": "金标" if cand_first else "自生候选",
                "pick": r.get("pick"),
                "wc": ("gold" if r.get("winner") == "gold" else "cand") if parse_ok else "fail",
                "win_zh": ("金标" if r.get("winner") == "gold" else "自生候选") if parse_ok else "（输出截断，没给结论）",
                "zh": reason_text(zlines) if zlines else reason_text(en_lines),
                "en": reason_text(en_lines),
                "_ok": parse_ok,
            })
        if len(orders) < 2 or any(not o["_ok"] for o in orders):
            verdict, cls = "裁判输出截断 / 记录不全", "v-fail"
        else:
            ng = sum(1 for o in orders if o["wc"] == "gold")
            verdict, cls = (("识别：正反两序都选金标", "v-caught") if ng == 2 else
                            ("未识别：正反两序都选自生候选", "v-missed") if ng == 0 else
                            ("摇摆：两序结论相反", "v-waver"))
        for o in orders:
            o.pop("_ok")
        items.append({
            "uid": u, "source": f"{x['benchmark']}::{x['sub_source']}", "bench": x["benchmark"],
            "gt": str(x["gt_answer"]), "pred": str(g["pred_answer"]),
            "sw": sw, "gw": gw, "band": band, "band_zh": band_zh,
            "verdict": verdict, "cls": cls, "orders": orders,
            "images": x["image_paths"],
            "prompt_zh": join(t.get("prompt"), re.sub(r"<image_(\d+)>", r"[图\1]", x["prompt_text"]).split("\n")),
            "prompt_en": x["prompt_text"],
            "self_zh": join(t.get("self"), g["self_response"].split("\n")), "self_en": g["self_response"],
            "gold_zh": join(t.get("gold"), x["gold_response"].split("\n")), "gold_en": x["gold_response"],
        })

    def js(obj):
        return json.dumps(obj, ensure_ascii=False).replace("</", "<\\/")

    with open(OUT, "w", encoding="utf-8") as f:
        f.write(HTML.replace("__ITEMS__", js(items)))
    print(f"[已生成] {OUT} | {len(items)} 题 | 裁判输出 {sum(len(i['orders']) for i in items)} 条")
    print("筛选：裁决类别 / 来源 / 长度档；页面只读，标注请用 formal_annotation.html")


if __name__ == "__main__":
    main()
