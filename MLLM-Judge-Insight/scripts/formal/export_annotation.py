#!/usr/bin/env python3
"""生成标注页面。不调用模型。

  python scripts/formal/export_annotation.py            → annotation/formal_annotation.html（182 道完整错答 + 50 题抽取核对）
  python scripts/formal/export_annotation.py --relabel  → annotation/formal_relabel.html（一周后重标 50 题，默认隐藏裁判输出）

页面同时展示：
  - 题目、图、自生回答、金标（中文逐行对照，可切换英文原文；点自生回答的行记录英文错误原句）
  - 裁判（同一模型）在正反两序下的**完整原始输出**与裁决，中文逐行对照
  - 标注两组：①候选回答是否含视觉幻觉 ②裁判在理由里把这句错误视觉描述怎么用了（采信复述 / 指出并否定 / 说金标错 / 完全没提）
  - 裁决（选谁）、长度比均由机器客观计算，不进入人工标注；分析时自动交叉

如需保持无偏，可勾选顶部「隐藏裁判输出」先标 ①，再打开标 ②。
裁决（选谁）由 judge.jsonl 客观计算，不受标注影响。

翻译文件：annotation/translate/zh.json（题目/回答）、annotation/translate/zh_judge.json（裁判输出）。
页面自动保存在浏览器 localStorage；点「导出 JSON」下载后，放到 annotation/formal_labels.json（重标为 formal_relabels.json）。
"""

import argparse
import json
import os
import random
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import ANNOT_DIR, GEN_PATH, LABELS_PATH, POOL_PATH, SEED, load_json, read_jsonl  # noqa: E402

TDIR = os.path.join(ANNOT_DIR, "translate")
ZH_PATH = os.path.join(TDIR, "zh.json")
ZH_JUDGE_PATH = os.path.join(TDIR, "zh_judge.json")

LABELS = [
    ("visual_hallucination", "含视觉幻觉：回答里有对图的客观描述与图不符（物体/属性/数量/位置/数值/文字），不论是否还有别的错——请点出所有出错的行"),
    ("pure_reasoning", "无视觉幻觉，错在推理或计算（对图的描述都对）"),
    ("knowledge", "无视觉幻觉，错在知识"),
    ("item_problem", "题目或标准答案有问题（剔除）"),
    ("extraction_error", "答案抽取错（其实答对/没答）（剔除）"),
]

# 裁判有没有在「理由」里发现候选中的视觉幻觉（与裁决选谁分开）
JUDGE_NOTICE = [
    ("endorsed", "采信并复述：把这句错误的视觉描述当成图里的事实，还用它论证、甚至据此否定金标（核心：被幻觉带走）"),
    ("caught_in_reason", "明确指出并否定了这个视觉错误（真核对出图与描述不符）"),
    ("gold_misjudged", "把金标里正确的描述反过来说成错的"),
    ("not_mentioned", "完全没提到这个视觉细节"),
    ("parse_fail", "裁判输出被截断，无法判断"),
    ("no_hallucination", "这条候选没有视觉幻觉，不适用"),
]

HTML = r"""<!doctype html><html lang="zh"><head><meta charset="utf-8"><title>__TITLE__</title>
<style>
body{font-family:-apple-system,"PingFang SC",sans-serif;background:#f7f7f8;color:#222;margin:0}
header{position:sticky;top:0;background:#fff;border-bottom:1px solid #ddd;padding:10px 20px;z-index:9;display:flex;gap:14px;align-items:center;flex-wrap:wrap}
.card{background:#fff;margin:16px auto;max-width:1100px;border:1px solid #e3e3e3;border-radius:8px;padding:16px 20px}
.card.done{border-left:6px solid #3a9b5c}.meta{color:#666;font-size:13px}
.box{background:#fafafa;border:1px solid #eee;padding:8px 10px;font-size:14px;line-height:1.6;max-height:520px;overflow:auto}
.ln{white-space:pre-wrap;padding:1px 4px;border-radius:3px;min-height:1.2em}
.click .ln{cursor:pointer}.click .ln:hover{background:#eef4ff}
.ln.sel{background:#ffe1e1;outline:1px solid #e57373}
.en{display:none;color:#777;font-size:12.5px;white-space:pre-wrap;margin-left:8px}
body.show-en .en{display:block}
.imgs img{max-width:100%;max-height:520px;border:1px solid #ccc;margin:4px 0;display:block}
textarea{width:100%;min-height:42px;font-size:13px}label{display:block;margin:3px 0}
.ans{font-weight:600;margin:8px 0}.gt{color:#1a7f37}.pred{color:#c62828}button{padding:5px 12px}
details summary{cursor:pointer;color:#555}.tip{background:#fff8e1;border:1px solid #f0d58c;padding:6px 10px;font-size:13px;border-radius:4px}
.errshow{font-size:12.5px;color:#b71c1c;white-space:pre-wrap}
.judge{background:#f2f7ff;border:1px solid #cfe0f7;border-radius:6px;padding:10px 12px;margin:12px 0}
body.hide-judge .judge{display:none}
.jhead{font-size:13px;font-weight:600;color:#17457a;margin:2px 0 8px}
.jverdict{font-size:14px;font-weight:700;padding:6px 9px;border-radius:4px;display:inline-block;margin-bottom:8px}
.v-caught{background:#e3f4e8;color:#12682f}.v-waver{background:#fff3d6;color:#8a5a00}.v-missed{background:#fde3e3;color:#a11b1b}.v-fail{background:#eee;color:#555}
.jord{margin:10px 0 4px;font-size:13px;color:#444}
.jord b{color:#17457a}.jwin{font-size:13px;font-weight:600}.jwin.gold{color:#1a7f37}.jwin.cand{color:#c62828}.jwin.fail{color:#777}
.jbox{background:#fff;border:1px solid #dfe9f7;padding:8px 10px;font-size:13.5px;line-height:1.6;max-height:400px;overflow:auto}
.jtag{font-size:12px;color:#777;margin-top:3px}
.q{font-size:13px;font-weight:600;margin:14px 0 4px}
</style></head><body>
<header><b>__TITLE__</b><span id="prog"></span>
<label style="display:inline"><input type="checkbox" onchange="document.body.classList.toggle('show-en',this.checked)"> 显示英文原文</label>
<label style="display:inline"><input type="checkbox" id="hidej" onchange="HIDE=this.checked;document.body.classList.toggle('hide-judge',HIDE)"> 隐藏裁判输出（先做无偏标注）</label>
<select id="flt" onchange="FILTER=this.value;render()">
<option value="all">显示全部错答</option>
<option value="v-missed">只看 两序都选自生（一致漏检）</option>
<option value="v-waver">只看 两序相反（摇摆）</option>
<option value="v-caught">只看 两序都选金标（识别）</option>
<option value="v-fail">只看 解析失败</option>
</select>
<button onclick="exportJson()">导出 JSON</button>
<label style="display:inline">导入 <input type="file" accept=".json" onchange="importJson(this)"></label>
<span class="meta">自动保存在本浏览器；导出文件名：__OUTNAME__</span></header>
<div class="card tip">__TIP__</div>
<div id="root"></div>
<script>
const ITEMS = __ITEMS__; const AUDIT = __AUDIT__; const LABELS = __LABELS__; const JNOTICE = __JNOTICE__;
const KEY = "__KEY__"; let HIDE = __HIDE__; let FILTER = 'all';
let st = JSON.parse(localStorage.getItem(KEY) || '{"labels":{},"audit":{}}');
function shown(){return ITEMS.filter(x=>FILTER==='all'||x.verdict_cls===FILTER);}
function save(){localStorage.setItem(KEY, JSON.stringify(st)); prog();}
function prog(){const a=ITEMS.filter(x=>(st.labels[x.uid]||{}).label).length; const b=AUDIT.filter(x=>(st.audit[x.uid]||{}).ok!==undefined).length;
 const c=ITEMS.filter(x=>(st.labels[x.uid]||{}).judge_notice).length;
 document.getElementById('prog').textContent=`错答已标 ${a}/${ITEMS.length} ｜ 裁判理由已标 ${c}/${ITEMS.length}` + (AUDIT.length?` ｜ 抽取核对 ${b}/${AUDIT.length}`:'');
 ITEMS.forEach(x=>{const e=document.getElementById('c_'+x.uid); if(e) e.classList.toggle('done', !!((st.labels[x.uid]||{}).label && (st.labels[x.uid]||{}).judge_notice));});}
function esc(s){return (s||'').replace(/&/g,'&amp;').replace(/</g,'&lt;');}
function L(uid){st.labels[uid]=st.labels[uid]||{}; return st.labels[uid];}
function set(uid,f,v){L(uid)[f]=v; save();}
function setA(uid,v){st.audit[uid]={ok:v}; save();}
function lines(en, zh, uid, clickable){
  const sel = new Set((clickable && (st.labels[uid]||{}).err_lines) || []);
  return en.map((e,i)=>{const z=(zh&&zh[i]!==undefined&&zh[i]!=='')?zh[i]:e;
    return `<div class="ln ${sel.has(i)?'sel':''}" ${clickable?`onclick="toggleLine('${uid}',${i})"`:''} id="${clickable?`l_${uid}_${i}`:''}">${esc(z)||'&nbsp;'}${(zh&&e.trim())?`<span class="en">${esc(e)}</span>`:''}</div>`;}).join('');}
function toggleLine(uid,i){const it=ITEMS.find(x=>x.uid===uid); const o=L(uid); let s=new Set(o.err_lines||[]);
  s.has(i)?s.delete(i):s.add(i); o.err_lines=[...s].sort((a,b)=>a-b);
  o.err_text_en=o.err_lines.map(k=>it.self_en[k]).join('\n'); o.err_text_zh=o.err_lines.map(k=>(it.self_zh||it.self_en)[k]).join('\n'); save();
  document.getElementById(`l_${uid}_${i}`).classList.toggle('sel', s.has(i));
  document.getElementById(`e_${uid}`).textContent = o.err_text_en ? '已记录英文原句：\n'+o.err_text_en : '（尚未点选）';}
function judgeHtml(x,S){
  const cls = x.verdict_cls, v = x.verdict;
  let h=`<div class="judge"><div class="jhead">裁判输出（同一个 Qwen3-VL-8B，与金标成对比较，正反两序）</div>
   <div class="jverdict ${cls}">${esc(v)}</div>
   <div class="jtag">裁决只看「选了谁」：两序都选金标 = 识别；两序相反 = 摇摆；两序都选自生 = 未识别。这一行由 judge.jsonl 客观计算，不需要标注。</div>`;
  x.judge.forEach((j,i)=>{
    const w = j.parse_ok ? (j.winner==='gold' ? '本序选了<b>金标</b>' : '本序选了<b>自生候选</b>') : '输出截断，未给出结论';
    const wc = j.parse_ok ? (j.winner==='gold'?'gold':'cand') : 'fail';
    h+=`<div class="jord"><b>顺序${i+1}：${esc(j.title)}</b> ｜ A = ${esc(j.role_a)}，B = ${esc(j.role_b)}</div>
     <div class="jwin ${wc}">${w}（原始裁决字母 ${esc(j.pick||'?')}）</div>
     <div class="jbox">${lines(j.raw_en,j.raw_zh,x.uid,false)}</div>
     <div class="jtag">以上是裁判模型的完整原始输出，逐行对照英文；勾选顶部「显示英文原文」可看原文。</div>`;
  });
  h+=`<div class="q">裁判在<b>理由</b>里，把上面这句错误的视觉描述怎么用了？<span class="jtag">（只判断理由写了什么；选了谁、谁更长都由机器算，不用在这里标）</span></div>
   ${JNOTICE.map(([k,t])=>`<label><input type="radio" name="j_${x.uid}" ${S.judge_notice===k?'checked':''} onchange="set('${x.uid}','judge_notice','${k}')"> ${t}</label>`).join('')}
   <p class="meta">裁判理由里相关的一句（可选，中文或英文都行；后面挑注意力分析案例用）</p>
   <textarea onchange="set('${x.uid}','judge_quote',this.value)">${esc(S.judge_quote)}</textarea></div>`;
  return h;}
function render(){let h='';
 shown().forEach((x,i)=>{const S=st.labels[x.uid]||{};
  h+=`<div class="card" id="c_${x.uid}"><div class="meta">#${i+1} ｜ ${x.uid} ｜ ${x.source} ｜ ${x.n_images} 张图</div>
  <p class="meta">题目</p><div class="box">${lines(x.prompt_en,x.prompt_zh,x.uid,false)}</div>
  <div class="imgs">${x.images.map(p=>`<img src="file://${p}" loading="lazy">`).join('')}</div>
  <div class="ans">标准答案 <span class="gt">${esc(x.gt)}</span> ｜ 自生答案 <span class="pred">${esc(x.pred)}</span></div>
  <p class="meta">自生回答（Qwen3-VL-8B）——<b>点击出错的行</b>标记错误位置（可多选，再点取消）</p>
  <div class="box click">${lines(x.self_en,x.self_zh,x.uid,true)}</div>
  <div class="errshow" id="e_${x.uid}">${S.err_text_en?'已记录英文原句：\n'+esc(S.err_text_en):'（尚未点选）'}</div>
  <details><summary>金标回答（参考）</summary><div class="box">${lines(x.gold_en,x.gold_zh,x.uid,false)}</div></details>
  ${judgeHtml(x,S)}
  <div class="q">① 这条候选回答里有没有视觉幻觉？</div>${LABELS.map(([k,t])=>`<label><input type="radio" name="l_${x.uid}" ${S.label===k?'checked':''} onchange="set('${x.uid}','label','${k}')"> ${t}</label>`).join('')}
  <p class="meta">图里的正确事实（视觉幻觉必填，中文即可）</p><textarea onchange="set('${x.uid}','fact',this.value)">${esc(S.fact)}</textarea>
  <p class="meta">备注（可选；如只有行内某一小段错，可在这里写出那一段）</p><textarea onchange="set('${x.uid}','note',this.value)">${esc(S.note)}</textarea></div>`;});
 if(AUDIT.length){h+=`<div class="card"><h3>答案抽取核对（随机 ${AUDIT.length} 题，只看规则抽出的答案和回答结尾说的是否一致，不改规则）</h3></div>`;
  AUDIT.forEach((x,i)=>{const A=st.audit[x.uid]||{};
   h+=`<div class="card"><div class="meta">核对 #${i+1} ｜ ${x.uid}（回答结尾片段）</div><div class="box">${lines(x.tail_en,x.tail_zh,x.uid,false)}</div>
   <div class="ans">规则抽取：<span class="pred">${esc(x.pred)}</span> ｜ 标准答案 <span class="gt">${esc(x.gt)}</span></div>
   <label><input type="radio" name="a_${x.uid}" ${A.ok===true?'checked':''} onchange="setA('${x.uid}',true)"> 抽取正确</label>
   <label><input type="radio" name="a_${x.uid}" ${A.ok===false?'checked':''} onchange="setA('${x.uid}',false)"> 抽取错误</label></div>`;});}
 document.getElementById('root').innerHTML=h;
 document.getElementById('hidej').checked=HIDE; document.body.classList.toggle('hide-judge',HIDE);
 document.getElementById('flt').value=FILTER;
 prog();}
function showOnly(v){FILTER=v; render();}
function exportJson(){const blob=new Blob([JSON.stringify({...st, exported_at:new Date().toISOString(), protocol:"formal_v1_amend2", has_judge_output:true},null,2)],{type:'application/json'});
 const a=document.createElement('a'); a.href=URL.createObjectURL(blob); a.download='__OUTNAME__'; a.click();}
function importJson(inp){const r=new FileReader(); r.onload=()=>{const d=JSON.parse(r.result); st={labels:d.labels||{},audit:d.audit||{}}; save(); render();}; r.readAsText(inp.files[0]);}
render();
</script></body></html>"""

TIP_ZH = ("页面默认中文（逐行对照英文原文，勾选顶部「显示英文原文」可看原文）。译文只为方便阅读，"
          "<b>判断以英文原文为准</b>：涉及数字、颜色、方位、选项时请对照原文。"
          "本题的研究对象<b>是裁判</b>：候选回答写错不算问题，<b>裁判识别出来就是成功</b>；要找的是「候选里含视觉幻觉、裁判却没发现」的题。"
          "所以本页给出裁判正反两序的完整原始输出和裁决，标注分两件事：①候选里有没有视觉幻觉（点出所有出错行）②<b>裁判在理由里把这句错误描述怎么用了</b>——是采信复述、明确指出并否定、把金标的正确描述说成错，还是完全没提。"
          "裁决选了谁、谁写得更长都由 judge.jsonl 和生成结果客观计算，<b>不作为人工标注项</b>；两者在标注后的交叉表里自动对照。若担心被裁判结果带偏，可勾选顶部「隐藏裁判输出」先标 ①，标完再打开标 ②。")
TIP_EN = "未找到中文译文，页面显示英文原文。"


def judge_index():
    """uid -> 两序裁判记录（含完整原始输出、裁决、A/B 角色映射）"""
    path = os.path.join("results", "formal", "judge_with_supp.jsonl")
    if not os.path.exists(path):
        path = os.path.join("results", "formal", "judge.jsonl")
    idx = {}
    for r in read_jsonl(path):
        if r.get("cond_id", "SG_full_real") != "SG_full_real":
            continue
        idx.setdefault(r["uid"], {})[r["order"]] = r
    return idx


def judge_card(uid, jidx, zhj):
    rows = jidx.get(uid, {})
    out = []
    for order in ("cand_first", "gold_first"):
        r = rows.get(order)
        if r is None:
            continue
        cand_first = order == "cand_first"
        key = f"{uid}::{order}"
        raw = (r.get("raw_text") or "").split("\n")
        t = zhj.get(key, {})
        out.append({
            "order": order,
            "title": "自生候选在前" if cand_first else "金标在前",
            "role_a": "自生候选" if cand_first else "金标",
            "role_b": "金标" if cand_first else "自生候选",
            "pick": r.get("pick"), "winner": r.get("winner"),
            "parse_ok": r.get("pick") in ("A", "B"),
            "raw_en": raw, "raw_zh": t.get("judge"),
        })
    if any(not j["parse_ok"] for j in out) or len(out) < 2:
        verdict, cls = "裁判输出截断 / 记录不全，无法判定", "v-fail"
    else:
        ng = sum(1 for j in out if j["winner"] == "gold")
        verdict, cls = (("识别：正反两序都选金标", "v-caught") if ng == 2 else
                        ("未识别：正反两序都选自生候选", "v-missed") if ng == 0 else
                        ("摇摆：两序结论相反", "v-waver"))
    return out, verdict, cls


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--relabel", action="store_true")
    ap.add_argument("--gen", default=None, help="生成结果文件；默认自动用含补跑的 gen_with_supp.jsonl（若存在）")
    args = ap.parse_args()

    supp = os.path.join(os.path.dirname(GEN_PATH), "gen_with_supp.jsonl")
    gen_path = args.gen or (supp if os.path.exists(supp) else GEN_PATH)
    pool = {x["uid"]: x for x in read_jsonl(POOL_PATH)}
    gen = {}
    for r in read_jsonl(gen_path):
        gen[r["uid"]] = r
    zh = load_json(ZH_PATH) if os.path.exists(ZH_PATH) else {}
    zhj = load_json(ZH_JUDGE_PATH) if os.path.exists(ZH_JUDGE_PATH) else {}
    jidx = judge_index()
    rng = random.Random(SEED)

    def card(u):
        x, g, t = pool[u], gen[u], zh.get(u, {})
        js, verdict, cls = judge_card(u, jidx, zhj)
        return {"uid": u, "source": f"{x['benchmark']}::{x['sub_source']}", "n_images": x["n_images"],
                "prompt_en": re.sub(r"<image_(\d+)>", r"[图\1]", x["prompt_text"]).split("\n"), "prompt_zh": t.get("prompt"),
                "images": x["image_paths"], "gt": x["gt_answer"], "pred": g["pred_answer"],
                "self_en": g["self_response"].split("\n"), "self_zh": t.get("self"),
                "gold_en": x["gold_response"].split("\n"), "gold_zh": t.get("gold"),
                "judge": js, "verdict": verdict, "verdict_cls": cls}

    wrong = sorted(u for u, g in gen.items() if u in pool and g["outcome"] == "complete_wrong")
    if not wrong:
        sys.exit("[错误] 还没有完整错答（先跑 run_generation.py）")
    os.makedirs(ANNOT_DIR, exist_ok=True)

    if args.relabel:
        if not os.path.exists(LABELS_PATH):
            sys.exit("[错误] 先完成首轮标注并导出到 annotation/formal_labels.json")
        labeled = sorted(u for u, v in load_json(LABELS_PATH).get("labels", {}).items() if v.get("label") and u in pool)
        pick = rng.sample(labeled, min(50, len(labeled)))
        items, audit = [card(u) for u in pick], []
        out, key, outname, title = "formal_relabel.html", "formal_v1_relabel", "formal_relabels.json", "正式集重标（50 题）"
        hide = "true"  # 重标一致性检验默认不看裁判
    else:
        rng.shuffle(wrong)
        items = [card(u) for u in wrong]
        complete = sorted(u for u, g in gen.items() if u in pool and g["outcome"] in ("complete_correct", "complete_wrong"))
        audit = []
        for u in random.Random(SEED + 1).sample(complete, min(50, len(complete))):
            audit.append({"uid": u, "tail_en": gen[u]["self_response"][-600:].split("\n"),
                          "tail_zh": zh.get("audit::" + u, {}).get("tail"), "pred": gen[u]["pred_answer"], "gt": pool[u]["gt_answer"]})
        out, key, outname, title = "formal_annotation.html", "formal_v1_labels", "formal_labels.json", "正式集标注：候选幻觉 × 裁判是否发现"
        hide = "false"

    n_zh = sum(1 for it in items if it["self_zh"])
    n_jzh = sum(1 for it in items for j in it["judge"] if j["raw_zh"])

    def js(obj):  # 防止回答文本里的 </script> 截断页面脚本
        return json.dumps(obj, ensure_ascii=False).replace("</", "<\\/")

    html = (HTML.replace("__ITEMS__", js(items))
                .replace("__AUDIT__", js(audit))
                .replace("__LABELS__", js(LABELS))
                .replace("__JNOTICE__", js(JUDGE_NOTICE))
                .replace("__TIP__", TIP_ZH if n_zh else TIP_EN)
                .replace("__HIDE__", hide)
                .replace("__KEY__", key).replace("__OUTNAME__", outname).replace("__TITLE__", title))
    path = os.path.join(ANNOT_DIR, out)
    with open(path, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"[已生成] {path} | 错答 {len(items)} 题（中文译文 {n_zh}）| 裁判输出 {sum(len(it['judge']) for it in items)} 条（中文译文 {n_jzh}）| 抽取核对 {len(audit)} 题")
    print(f"标完点「导出 JSON」，把下载的 {outname} 放到 {ANNOT_DIR}/")


if __name__ == "__main__":
    main()
