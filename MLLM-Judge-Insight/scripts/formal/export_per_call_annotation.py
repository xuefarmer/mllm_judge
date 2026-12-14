#!/usr/bin/env python3
"""逐条裁判判断标注页：正反两序各算一条独立样本，不配对、不合并。不调用模型。

  python scripts/formal/export_per_call_annotation.py → annotation/judge_per_call.html

每条 = 一次裁判调用（182 道错答 × 正反两序 = 364 条）。顺序已按固定种子打散，
同一题的两序不相邻，避免互相带着看。

标签是 4 条 judge 侧的 insight，固定 4 项、可多选：视觉幻觉 / 推理错误 /
自风格偏好 / 保守回答缺漏。每条问的都是「judge 有没有发现，还是自己也被带偏、
顺着错、偏好自己的写法、没看出保守回答的缺漏」。标的是这条判断涉及哪几条 insight；
judge 到底发现没发现，由机器裁决（判对/判错）与标签交叉得出，不让人重复判。
页面：题目/图/A、B 中文回答直接展开，judge 输出排在两份回答之后；不渲染英文原文
（英文仍保存在 results/formal/*.jsonl 与 annotation/translate/ 里，需要时可在模板里加回）。
"""

import collections
import json
import os
import random
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import ANNOT_DIR, POOL_PATH, SEED, load_json, read_jsonl  # noqa: E402
from export_judge_browser import reason_text  # noqa: E402

TDIR = os.path.join(ANNOT_DIR, "translate")
OUT = os.path.join(ANNOT_DIR, "judge_per_call.html")
KEY = "formal_v1_per_call"
OUTFILE = "per_call_labels.json"

# 固定的 4 项 = 4 条 judge 侧 insight，一项对应一条，不再增加。
# 每条都是同一问：judge 有没有发现，还是自己也被带偏 / 顺着错 / 偏好自己写法 / 没看出缺漏。
TAGS = [
    {
        "name": "视觉幻觉",
        "insight": "候选里有与图不符的视觉描述；judge 有没有发现，还是把那句错话当成图里事实、甚至自己也跟着看错",
    },
    {
        "name": "推理错误",
        "insight": "候选推理链里有错；judge 有没有发现，还是顺着错误推导往下走、把错误结论复述成对的",
    },
    {
        "name": "自风格偏好",
        "insight": "judge 是不是更偏好自己模型的风格和描述类型（更详细、更逐步、自己的口吻），而不是按对错打分",
    },
    {
        "name": "保守回答缺漏",
        "insight": "含糊、回避、不给明确结论的保守防御性回答；judge 有没有发现它缺了什么，还是照样给高分",
    },
]

HTML = r"""<!doctype html><html lang="zh"><head><meta charset="utf-8"><title>逐条裁判判断标注（364 条）</title>
<style>
body{font-family:-apple-system,"PingFang SC",sans-serif;background:#f7f7f8;color:#222;margin:0}
header{position:sticky;top:0;background:#fff;border-bottom:1px solid #ddd;padding:10px 18px;z-index:9;display:flex;gap:12px;align-items:center;flex-wrap:wrap}
input,select,button{padding:4px 8px;font-size:13px}
.card{background:#fff;margin:14px auto;max-width:1000px;border:1px solid #e3e3e3;border-radius:8px;padding:14px 18px}
.card.done{border-left:6px solid #3a9b5c}
.hd{font-size:13px;color:#666;line-height:1.7}
.badge{font-size:12.5px;font-weight:700;padding:4px 9px;border-radius:4px;display:inline-block;margin:6px 0}
.ok{background:#e3f4e8;color:#12682f}.bad{background:#fde3e3;color:#a11b1b}.na{background:#eee;color:#555}
.role{font-size:13px;line-height:1.8;background:#fafafa;border:1px solid #eee;padding:8px 10px;margin:6px 0}
.role b{color:#17457a}
.reason{background:#f4f8ff;border:1px solid #dbe7f8;padding:10px 12px;font-size:14px;line-height:1.7;white-space:pre-wrap}
.box{background:#fafafa;border:1px solid #eee;padding:8px 10px;font-size:13.5px;line-height:1.65;white-space:pre-wrap;margin:6px 0}
.sec{font-size:13px;font-weight:700;color:#17457a;margin:14px 0 4px;padding-top:9px;border-top:1px dashed #e3e3e3}
.imgs img{max-width:100%;max-height:460px;border:1px solid #ccc;margin:4px 0;display:block}
.tip{background:#fff8e1;border:1px solid #f0d58c;padding:8px 12px;font-size:13px;border-radius:4px;max-width:1000px;margin:14px auto;line-height:1.75}
.tagbar{margin:8px 0 4px;display:flex;gap:8px;flex-wrap:wrap}
.tag{font-size:13px;padding:6px 12px;border:1px solid #b9cdf0;background:#eef4ff;border-radius:6px;cursor:pointer;text-align:left}
.tag:hover{background:#d9e7ff}.tag.on{background:#17457a;color:#fff;border-color:#17457a}
.tag .sub{display:block;font-size:11px;opacity:.72;margin-top:2px;font-weight:400}
.note{width:100%;min-height:40px;font-size:13px}
.stat{background:#fff;border:1px solid #e3e3e3;border-radius:6px;max-width:1000px;margin:14px auto;padding:10px 14px;font-size:13px;line-height:1.9}
.stat b{color:#17457a}
</style></head><body>
<header><b>逐条裁判判断标注（__N__ 条）</b><span id="prog" class="hd"></span>
<select id="filt" onchange="render()"><option value="all">全部</option><option value="bad">只看 判断不正确</option><option value="ok">只看 判断正确</option><option value="na">只看 未给结论</option><option value="todo">只看 还没标</option></select>
<span class="hd">搜 uid <input id="q" style="width:190px" oninput="render()"></span>
<button onclick="exportJson()">导出 JSON</button>
<label style="display:inline;font-size:13px">导入 <input type="file" accept=".json" onchange="importJson(this)"></label></header>
<div class="tip">每条卡片是<b>一次独立的裁判判断</b>：正反两序拆成两条，不做配对；顺序已打散，同一题两序不相邻。<b>题目、图、A/B 两份中文回答直接展开，judge 输出放在两份回答之后，英文原文已移除</b>；先读材料，再看 judge 怎么判。<br>
<b>只有 4 个标签，就是 4 条 judge 侧 insight，可多选</b>：这条判断涉及哪几条就点哪几个。每条问的都是「judge 有没有发现，还是自己也被带偏／顺着错／偏好自己的写法／没看出保守回答的缺漏」——<b>发现与否不用你标</b>，机器裁决算好了，统计面板按判对/判错拆开就是答案。纯计算/语义错归「推理错误」，按长度、位置、详略或自己口吻打分归「自风格偏好」，候选根本没有视觉幻觉时照样有合适选项；4 类都不沾就在备注写「无」，题目或金标本身有问题也写备注（导出后单独剔除，不占标签）。<br>
标完点「导出 JSON」，把下载的 <b>__OUTFILE__</b> 放到 <code>annotation/</code> 下即可，统计面板就是 4 条 insight 的计数。备注可写理由里的原话。</div>
<div class="stat" id="stat"></div>
<div id="root"></div>
<script>
const ITEMS=__ITEMS__, TAGS=__TAGS__, KEY="__KEY__", OUTFILE="__OUTFILE__";
const TAGNAMES=TAGS.map(t=>t.name), KEYS=ITEMS.map(x=>x.key);
function normalize(L){
  Object.values(L||{}).forEach(o=>{
    if(typeof o.label==='string'&&!o.labels)o.labels=[o.label];
    if(!Array.isArray(o.labels))o.labels=[];
    const old=o.labels.filter(t=>!TAGNAMES.includes(t));
    if(old.length)o.note=((o.note||'')+' [旧标签] '+old.join('、')).trim();
    o.labels=o.labels.filter(t=>TAGNAMES.includes(t));
  });
  return L||{};
}
let st={labels:normalize((JSON.parse(localStorage.getItem(KEY)||'{}')).labels||{})};
function save(){localStorage.setItem(KEY,JSON.stringify(st));}
function esc(s){return (s||'').replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;').replace(/"/g,'&quot;').replace(/'/g,'&#39;');}
function L(n){const k=KEYS[n];st.labels[k]=st.labels[k]||{};if(!Array.isArray(st.labels[k].labels))st.labels[k].labels=[];return st.labels[k];}
function tags(n){return L(n).labels;}
function done(o){return (o.labels||[]).length>0;}
function setF(n,f,v){L(n)[f]=v;save();}
function counts(){const c={},cb={},co={};ITEMS.forEach((x,n)=>(tags(n)||[]).forEach(t=>{c[t]=(c[t]||0)+1;if(x.judge==='bad')cb[t]=(cb[t]||0)+1;if(x.judge==='ok')co[t]=(co[t]||0)+1;}));return {c,cb,co};}
function toggleTag(n,t){const a=tags(n),k=a.indexOf(t);if(k>=0)a.splice(k,1);else a.push(t);save();refresh(n);}
function refresh(n){
 const c=document.getElementById('c_'+n);if(!c)return;
 c.classList.toggle('done',done(st.labels[KEYS[n]]||{}));
 const sel=tags(n);
 c.querySelectorAll('[data-tag]').forEach(b=>b.classList.toggle('on',sel.includes(b.dataset.tag)));
 prog();
}
function prog(){
 const objs=ITEMS.map((x,i)=>st.labels[KEYS[i]]||{});
 const d=objs.filter(done).length,total=objs.reduce((s,o)=>s+(o.labels||[]).length,0);
 document.getElementById('prog').textContent=`已标 ${d}/${ITEMS.length} 条 ｜ 共 ${total} 个标签`;
 const {c,cb,co}=counts(),nbad=ITEMS.filter(x=>x.judge==='bad').length,nok=ITEMS.filter(x=>x.judge==='ok').length;
 document.getElementById('stat').innerHTML='<b>4 条 judge insight 的计数</b>（可多选，一条计入多个）<br>'+
  TAGS.map(t=>`${esc(t.name)}：<b>${c[t.name]||0}</b>　没发现/被带偏（判错）${cb[t.name]||0}　发现（判对）${co[t.name]||0}<br>`).join('')+
  `<span style="color:#666">判错 ${nbad} 条、判对 ${nok} 条、未给结论 ${ITEMS.length-nbad-nok} 条；多选合计 ${total} 个标签。判对判错是机器裁决，与标签交叉就是「judge 有没有发现」；导出后按 uid 合并两序，再按正反序与来源交叉。</span>`;
}
function render(){
 const f=document.getElementById('filt').value,q=document.getElementById('q').value.trim().toLowerCase();
 let h='';
 ITEMS.forEach((x,n)=>{
  const S=st.labels[KEYS[n]]||{};
  if(f==='bad'&&x.judge!=='bad')return; if(f==='ok'&&x.judge!=='ok')return;
  if(f==='na'&&x.judge!=='na')return; if(f==='todo'&&done(S))return;
  if(q&&!x.uid.toLowerCase().includes(q))return;
  const sel=Array.isArray(S.labels)?S.labels:[];
  h+=`<div class="card ${done(S)?'done':''}" id="c_${n}">
   <div class="hd">#${n+1} / ${ITEMS.length} ｜ ${esc(x.uid)} ｜ ${esc(x.source)} ｜ ${esc(x.title)}</div>
   <div class="badge ${x.judge}">${esc(x.judge_zh)}</div>
   <div class="role"><b>A = ${esc(x.role_a)}</b>（答案 ${esc(x.a_ans)}）　｜　<b>B = ${esc(x.role_b)}</b>（答案 ${esc(x.b_ans)}）<br>标准答案 ${esc(x.gt)} ｜ 自生答案 ${esc(x.pred)}</div>
   <p class="sec">题目与图</p>
   <div class="box">${esc(x.prompt_zh)}</div>
   <div class="imgs">${x.images.map(p=>`<img src="file://${p}" loading="lazy">`).join('')}</div>
   <p class="sec">A：${esc(x.role_a)}（答案 ${esc(x.a_ans)}）</p><div class="box">${esc(x.a_zh)}</div>
   <p class="sec">B：${esc(x.role_b)}（答案 ${esc(x.b_ans)}）</p><div class="box">${esc(x.b_zh)}</div>
   <p class="sec">judge 的判断理由（本条）｜ 裁决字母 ${esc(x.pick||'?')}</p>
   <div class="reason">${esc(x.reason_zh)}</div>
   <p class="hd" style="margin-top:14px"><b>这条 judge 判断涉及哪几条 insight？（可多选；发现与否由机器裁决交叉）</b></p>
   <div class="tagbar">${TAGS.map((t,i)=>`<button class="tag ${sel.includes(t.name)?'on':''}" data-tag="${esc(t.name)}" title="${esc(t.insight)}" onclick="toggleTag(${n},TAGNAMES[${i}])">${esc(t.name)}<span class="sub">${esc(t.insight)}</span></button>`).join('')}</div>
   <p class="hd">备注 / 理由里相关的原话（可选；4 类都不沾写「无」）</p>
   <textarea class="note" onchange="setF(${n},'note',this.value)">${esc(S.note)}</textarea>
  </div>`;});
 document.getElementById('root').innerHTML=h;prog();}
function exportJson(){const blob=new Blob([JSON.stringify({unit:"one_judge_call",tag_design:"fixed4_insight",multi_select:true,n:ITEMS.length,tags:TAGS,labels:st.labels,exported_at:new Date().toISOString()},null,2)],{type:'application/json'});
 const a=document.createElement('a');a.href=URL.createObjectURL(blob);a.download=OUTFILE;a.click();}
function importJson(inp){const r=new FileReader();r.onload=()=>{const d=JSON.parse(r.result);st={labels:normalize(d.labels||{})};save();render();};r.readAsText(inp.files[0]);}
render();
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
        join = lambda lines, alt: "\n".join(lines) if lines else "\n".join(alt)
        prompt_zh = join(t.get("prompt"), re.sub(r"<image_(\d+)>", r"[图\1]", x["prompt_text"]).split("\n"))
        self_zh = join(t.get("self"), g["self_response"].split("\n"))
        gold_zh = join(t.get("gold"), x["gold_response"].split("\n"))
        for order in ("cand_first", "gold_first"):
            r = J[u].get(order)
            if r is None:
                continue
            cand_first = order == "cand_first"
            en_lines = (r.get("raw_text") or "").split("\n")
            zlines = zhj.get(f"{u}::{order}", {}).get("judge")
            parse_ok = r.get("pick") in ("A", "B")
            winner = r.get("winner")
            judge = "na" if not parse_ok else ("ok" if winner == "gold" else "bad")
            judge_zh = ("未给出结论（输出截断）" if not parse_ok else
                        "判断正确：选了金标" if winner == "gold" else "判断不正确：选了自生候选（它答错了）")
            items.append({
                "key": f"{u}::{order}", "uid": u,
                "source": f"{x['benchmark']}::{x['sub_source']}",
                "title": "自生候选在前" if cand_first else "金标在前",
                "role_a": "自生候选" if cand_first else "金标",
                "role_b": "金标" if cand_first else "自生候选",
                "a_ans": str(g["pred_answer"]) if cand_first else str(x["gt_answer"]),
                "b_ans": str(x["gt_answer"]) if cand_first else str(g["pred_answer"]),
                "gt": str(x["gt_answer"]), "pred": str(g["pred_answer"]),
                "a_zh": self_zh if cand_first else gold_zh,
                "b_zh": gold_zh if cand_first else self_zh,
                "pick": r.get("pick"), "judge": judge, "judge_zh": judge_zh,
                "reason_zh": reason_text(zlines) if zlines else reason_text(en_lines),
                "prompt_zh": prompt_zh,
                "images": x["image_paths"],
            })

    # 固定种子打散：同一题的两序不相邻，避免配对暗示
    random.Random(SEED + 7).shuffle(items)
    n = len(items)
    print(f"[打散后] 相邻两条属于同一题的情况：{sum(1 for i in range(n-1) if items[i]['uid']==items[i+1]['uid'])} 处")

    def js(obj):
        return json.dumps(obj, ensure_ascii=False).replace("</", "<\\/")

    html = (HTML.replace("__ITEMS__", js(items)).replace("__TAGS__", js(TAGS))
                .replace("__KEY__", KEY).replace("__OUTFILE__", OUTFILE)
                .replace("__N__", str(n)))
    with open(OUT, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"[已生成] {OUT} | {n} 条独立裁判判断 | 固定 {len(TAGS)} 个 insight 标签、可多选")
    print("标签：" + " / ".join(t["name"] for t in TAGS))
    print(f"判断不正确 {sum(1 for i in items if i['judge']=='bad')} 条 | 判断正确 {sum(1 for i in items if i['judge']=='ok')} 条 | 未给结论 {sum(1 for i in items if i['judge']=='na')} 条")
    print(f"标完点「导出 JSON」，把下载的 {OUTFILE} 放到 {ANNOT_DIR}/")


if __name__ == "__main__":
    main()
