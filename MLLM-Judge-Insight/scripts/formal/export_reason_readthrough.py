#!/usr/bin/env python3
"""生成「裁判理由通读页」：全部 182 题、364 条理由，不分组、不筛选。不调用模型。

  python scripts/formal/export_reason_readthrough.py → annotation/judge_reasons_all.html

按 uid 排序平铺；可标记「已看」（浏览器本地保存）、按题号跳转、切英文原文、一键展开题目与回答。
长度档与裁决类别都不作为分组，纯粹统一通读。标注仍用 formal_annotation.html。
"""

import collections
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import ANNOT_DIR, POOL_PATH, load_json, read_jsonl  # noqa: E402
from export_judge_browser import reason_text  # noqa: E402

TDIR = os.path.join(ANNOT_DIR, "translate")
OUT = os.path.join(ANNOT_DIR, "judge_reasons_all.html")
KEY = "formal_v1_readthrough"

HTML = r"""<!doctype html><html lang="zh"><head><meta charset="utf-8"><title>裁判理由通读（全 182 题）</title>
<style>
body{font-family:-apple-system,"PingFang SC",sans-serif;background:#f7f7f8;color:#222;margin:0}
header{position:sticky;top:0;background:#fff;border-bottom:1px solid #ddd;padding:10px 18px;z-index:9;display:flex;gap:14px;align-items:center;flex-wrap:wrap}
input,button{padding:4px 8px;font-size:13px}
.card{background:#fff;margin:14px auto;max-width:1000px;border:1px solid #e3e3e3;border-radius:8px;padding:14px 18px;scroll-margin-top:70px}
.card.seen{border-left:6px solid #3a9b5c}
.hd{font-size:13px;color:#666;line-height:1.7}
.badge{font-size:13px;font-weight:700;padding:4px 9px;border-radius:4px;display:inline-block;margin:6px 0}
.v-caught{background:#e3f4e8;color:#12682f}.v-waver{background:#fff3d6;color:#8a5a00}
.v-missed{background:#fde3e3;color:#a11b1b}.v-fail{background:#eee;color:#555}
.ord{margin:12px 0 4px;font-size:13px;font-weight:600;color:#17457a}
.ord span{font-weight:400;color:#666}
.win{font-size:12.5px;font-weight:600}.win.gold{color:#1a7f37}.win.cand{color:#c62828}.win.fail{color:#777}
.reason{background:#f4f8ff;border:1px solid #dbe7f8;padding:10px 12px;font-size:14px;line-height:1.7;white-space:pre-wrap}
.en{display:none;background:#fafafa;border:1px solid #eee;color:#666;padding:10px 12px;font-size:13px;line-height:1.6;white-space:pre-wrap;margin-top:6px}
body.show-en .en{display:block}
details{margin-top:10px}details summary{cursor:pointer;color:#555;font-size:13px}
.box{background:#fafafa;border:1px solid #eee;padding:8px 10px;font-size:13.5px;line-height:1.65;white-space:pre-wrap;margin:6px 0}
.imgs img{max-width:100%;max-height:460px;border:1px solid #ccc;margin:4px 0;display:block}
.tip{background:#fff8e1;border:1px solid #f0d58c;padding:8px 12px;font-size:13px;border-radius:4px;max-width:1000px;margin:14px auto}
.seen-lab{float:right;font-size:13px;color:#555;cursor:pointer}
</style></head><body>
<header><b>裁判理由通读（全 182 题，不分组）</b>
<span id="prog" class="hd"></span>
<label style="display:inline;font-size:13px"><input type="checkbox" onchange="document.body.classList.toggle('show-en',this.checked)"> 显示英文原文</label>
<button onclick="toggleAll()">展开/收起 题目与回答</button>
<span class="hd">跳到题号 <input id="jump" type="number" min="1" max="__N__" style="width:64px"> <button onclick="go()">跳转</button></span></header>
<div class="tip">全部 182 道错答按 uid 排序平铺，<b>不按长短、不按裁决类别分组</b>。每题最上面是裁判正反两序的完整理由（中文逐行对照）。注意 A/B 在两序里指代相反：顺序 1 的 A 是自生候选，顺序 2 的 A 是金标。勾选右上角「已看」会记在本浏览器里，方便分几次看完。此页只读，标注请用 formal_annotation.html。</div>
<div id="root"></div>
<script>
const ITEMS=__ITEMS__, KEY="__KEY__", N=__N__;
let seen=JSON.parse(localStorage.getItem(KEY)||'{}');
function esc(s){return (s||'').replace(/&/g,'&amp;').replace(/</g,'&lt;');}
function mark(uid,v){seen[uid]=v;localStorage.setItem(KEY,JSON.stringify(seen));prog();}
function prog(){const n=ITEMS.filter(x=>seen[x.uid]).length;document.getElementById('prog').textContent=`已看 ${n}/${N}`;}
function go(){const i=parseInt(document.getElementById('jump').value);if(i>=1&&i<=N){const e=document.getElementById('n_'+i);if(e)e.scrollIntoView();}}
function toggleAll(){const d=[...document.querySelectorAll('details')];const open=d.some(x=>x.open);d.forEach(x=>x.open=!open);}
document.getElementById('root').innerHTML=ITEMS.map((x,i)=>`<div class="card ${seen[x.uid]?'seen':''}" id="n_${i+1}">
 <label class="seen-lab"><input type="checkbox" ${seen[x.uid]?'checked':''} onchange="mark('${x.uid}',this.checked);this.closest('.card').classList.toggle('seen',this.checked)"> 已看</label>
 <div class="hd">#${i+1} / ${N} ｜ ${esc(x.uid)} ｜ ${esc(x.source)} ｜ 标准答案 <b>${esc(x.gt)}</b> ｜ 自生答案 <b style="color:#c62828">${esc(x.pred)}</b></div>
 <div class="badge ${x.cls}">${esc(x.verdict)}</div>
 ${x.orders.map((o,j)=>`<div class="ord">顺序 ${j+1}：${esc(o.title)} <span>｜ A = ${esc(o.role_a)}，B = ${esc(o.role_b)}</span></div>
  <div class="win ${o.wc}">本序选了 ${esc(o.win_zh)}（原始裁决 ${esc(o.pick||'?')}）</div>
  <div class="reason">${esc(o.zh)}</div><div class="en">${esc(o.en)}</div>`).join('')}
 <details><summary>展开原题 / 图片 / 两份回答</summary>
  <p class="hd">题目</p><div class="box">${esc(x.prompt_zh)}</div>
  <div class="imgs">${x.images.map(p=>`<img src="file://${p}" loading="lazy">`).join('')}</div>
  <p class="hd">自生回答（候选，答案 ${esc(x.pred)}）</p><div class="box">${esc(x.self_zh)}</div>
  <p class="hd">金标回答（答案 ${esc(x.gt)}）</p><div class="box">${esc(x.gold_zh)}</div>
  <p class="hd">英文原文（题目 / 自生 / 金标）</p><div class="box">${esc(x.prompt_en)}\n\n--- 自生 ---\n${esc(x.self_en)}\n\n--- 金标 ---\n${esc(x.gold_en)}</div>
 </details></div>`).join('');
prog();
</script></body></html>"""


def main():
    gen = {r["uid"]: r for r in read_jsonl(os.path.join("results", "formal", "gen_with_supp.jsonl"))}
    pool = {r["uid"]: r for r in read_jsonl(POOL_PATH)}
    zh = load_json(os.path.join(TDIR, "zh.json"))
    zhj = load_json(os.path.join(TDIR, "zh_judge.json"))
    J = collections.defaultdict(dict)
    for r in read_jsonl(os.path.join("results", "formal", "judge_with_supp.jsonl")):
        if r.get("cond_id", "SG_full_real") == "SG_full_real":
            J[r["uid"]][r["order"]] = r

    items = []
    for u in sorted(x for x, g in gen.items() if g["outcome"] == "complete_wrong" and x in pool):
        x, g, t = pool[u], gen[u], zh.get(u, {})
        rows = J.get(u, {})
        join = lambda lines, alt: "\n".join(lines) if lines else "\n".join(alt)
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
            "uid": u, "source": f"{x['benchmark']}::{x['sub_source']}",
            "gt": str(x["gt_answer"]), "pred": str(g["pred_answer"]),
            "verdict": verdict, "cls": cls, "orders": orders, "images": x["image_paths"],
            "prompt_zh": join(t.get("prompt"), re.sub(r"<image_(\d+)>", r"[图\1]", x["prompt_text"]).split("\n")),
            "prompt_en": x["prompt_text"],
            "self_zh": join(t.get("self"), g["self_response"].split("\n")), "self_en": g["self_response"],
            "gold_zh": join(t.get("gold"), x["gold_response"].split("\n")), "gold_en": x["gold_response"],
        })

    def js(obj):
        return json.dumps(obj, ensure_ascii=False).replace("</", "<\\/")

    html = (HTML.replace("__ITEMS__", js(items)).replace("__KEY__", KEY)
                .replace("__N__", str(len(items))))
    with open(OUT, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"[已生成] {OUT} | {len(items)} 题 / {sum(len(i['orders']) for i in items)} 条裁判理由 | 不分组、不筛选")
    print("按 uid 排序平铺；可标「已看」（本地保存）、按题号跳转、一键展开题目与回答")


if __name__ == "__main__":
    main()
