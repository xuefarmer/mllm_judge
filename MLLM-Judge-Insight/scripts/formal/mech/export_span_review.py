#!/usr/bin/env python3
"""生成候选错误视觉描述区段复核页 annotation/mech_span_review.html。

页面只展示中文：图、题目、自生/金标译文、预标说明、区段操作说明都写在每道题卡片里。
区段高亮通过英中句对齐得到中文片段；导出仍写英文 cand_text（机制脚本要英文原文逐字子串）。
复核操作：每段保留/删除；整题是否含视觉错误；在中文候选里选中后新增；已复核；导出 span_reviewed.json。
"""

import json
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
MECH_DIR = os.path.join(BASE, "results", "formal", "mech")
GEN_SUPP = os.path.join(BASE, "results", "formal", "gen_with_supp.jsonl")
POOL = os.path.join(BASE, "data", "formal", "formal_pool.jsonl")
OUT = os.path.join(BASE, "annotation", "mech_span_review.html")


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_pool():
    return {r["uid"]: r for r in read_jsonl(POOL)}
GROUP_ZH = {
    "vis_stable_miss": "视觉幻觉·两序都漏检",
    "vis_wavering": "视觉幻觉·摇摆",
    "stable_caught": "两序都识别",
    "unparsed": "含解析失败",
}
CJK = re.compile(r"[\u4e00-\u9fff]")


def sents_en(t):
    parts = re.split(r"(?<=[.!?])\s+", (t or "").strip())
    return [p for p in parts if p.strip()]


def sents_zh(t):
    parts = re.split(r"(?<=[。！？；\n])", (t or "").strip())
    return [p for p in parts if p.strip()]


def align_zh_for_en_span(en_text, zh_text, span_en):
    """把英文区段映射到中文候选里的对应句，供页面高亮；失败则返回空。"""
    if not span_en or not zh_text:
        return ""
    se, sz = sents_en(en_text), sents_zh(zh_text)
    if not se or not sz:
        return ""
    idx = None
    for i, s in enumerate(se):
        if span_en in s or s in span_en or span_en[: max(12, len(span_en) // 3)] in s:
            idx = i
            break
    if idx is None:
        pos = en_text.find(span_en)
        if pos < 0:
            return ""
        acc = 0
        for i, s in enumerate(se):
            acc += len(s) + 1
            if acc > pos:
                idx = i
                break
    if idx is None:
        return ""
    if len(se) == len(sz):
        j = idx
    else:
        j = min(len(sz) - 1, int(round(idx * (len(sz) - 1) / max(len(se) - 1, 1))))
    return sz[j].strip()


def fact_zh(fact, note):
    """correct_fact 预标是英文；有汉字则直接用，否则不在页面展示英文，改提示看图+整题说明。"""
    fact = (fact or "").strip()
    if fact and CJK.search(fact):
        return fact
    return ""


def main():
    pool = load_pool()
    gen = {r["uid"]: r for r in read_jsonl(GEN_SUPP)}
    groups = json.load(open(os.path.join(MECH_DIR, "groups.json"), encoding="utf-8"))["uids"]
    pre = json.load(open(os.path.join(MECH_DIR, "span_prelabel.json"), encoding="utf-8"))
    zh = json.load(open(os.path.join(BASE, "annotation", "translate", "zh.json"), encoding="utf-8"))
    items = []
    order = {"vis_stable_miss": 0, "vis_wavering": 1, "unparsed": 2, "stable_caught": 3}
    for p in sorted(pre, key=lambda d: (order.get(groups[d["uid"]]["group"], 9), d["uid"])):
        u = p["uid"]
        g = groups[u]
        z = zh.get(u, {})
        self_en = gen[u]["self_response"]
        gold_en = pool[u]["gold_response"]
        self_zh = "\n".join(z.get("self", [])) or "（无中文译文）"
        gold_zh = "\n".join(z.get("gold", [])) or "（无中文译文）"
        spans = []
        for s in p.get("spans") or []:
            spans.append({
                "cand_text": s.get("cand_text") or "",
                "cand_text_zh": align_zh_for_en_span(self_en, self_zh, s.get("cand_text") or ""),
                "error_type": s.get("error_type") or "其他",
                "correct_fact": s.get("correct_fact") or "",
                "correct_fact_zh": fact_zh(s.get("correct_fact"), p.get("note")),
                "gold_text": s.get("gold_text") or "",
                "gold_text_zh": align_zh_for_en_span(gold_en, gold_zh, s.get("gold_text") or "") if s.get("gold_text") else "",
            })
        items.append({
            "uid": u,
            "group": g["group"],
            "group_zh": GROUP_ZH.get(g["group"], g["group"]),
            "source": "MathVista" if g["source"] == "mrb_mathvista" else "MMRB2",
            "human_vis": g["vis_label"],
            "images": pool[u]["image_paths"],
            "gt": pool[u]["gt_answer"],
            "pred": gen[u]["pred_answer"],
            "q_zh": "\n".join(z.get("prompt", [])) or pool[u]["prompt_text"],
            "self_zh": self_zh,
            "gold_zh": gold_zh,
            "self_en": self_en,
            "gold_en": gold_en,
            "pre_note": p.get("note") or "",
            "pre_conf": p.get("confidence") or "",
            "pre_has": bool(p.get("has_visual_error")),
            "spans": spans,
        })
    data = json.dumps(items, ensure_ascii=False).replace("</", "<\\/")
    page = TEMPLATE.replace("__DATA__", data).replace("__N__", str(len(items)))
    with open(OUT, "w", encoding="utf-8") as f:
        f.write(page)
    n_zh = sum(1 for it in items for s in it["spans"] if s["cand_text_zh"])
    n_sp = sum(len(it["spans"]) for it in items)
    print("写出", OUT, len(items), "题；区段中文对齐", n_zh, "/", n_sp)


TEMPLATE = r"""<!doctype html><html lang="zh"><head><meta charset="utf-8"><title>候选错误视觉描述区段复核</title>
<style>
body{font-family:-apple-system,"PingFang SC",sans-serif;margin:0;background:#f5f6f8;color:#1f2329}
header{position:sticky;top:0;background:#fff;border-bottom:1px solid #e3e5e8;padding:10px 20px;z-index:9;display:flex;gap:12px;align-items:center;flex-wrap:wrap}
header h1{font-size:16px;margin:0}
.btn{border:1px solid #c9cdd4;background:#fff;border-radius:6px;padding:5px 10px;cursor:pointer;font-size:13px}
.btn.primary{background:#3370ff;color:#fff;border-color:#3370ff}
.card{background:#fff;margin:14px 20px;border-radius:10px;padding:14px 18px;box-shadow:0 1px 2px rgba(0,0,0,.05)}
.meta{display:flex;gap:8px;flex-wrap:wrap;align-items:center;font-size:13px}
.tag{padding:2px 8px;border-radius:10px;background:#eef1f5;font-size:12px}
.tag.miss{background:#fde2e2;color:#a8071a}.tag.wav{background:#fff1d6;color:#ad6800}.tag.caught{background:#d9f7e6;color:#0b7a3e}
.tag.warn{background:#ffe7ba;color:#873800}
.todo{background:#f0f5ff;border:1px solid #adc6ff;border-radius:8px;padding:10px 12px;margin:10px 0;font-size:13.5px;line-height:1.7}
.todo b{color:#1d39c4}
.imgs{display:flex;gap:8px;flex-wrap:wrap;margin:10px 0}.imgs img{max-height:260px;max-width:48%;border:1px solid #e3e5e8;border-radius:6px;cursor:zoom-in}
.box{border:1px solid #e3e5e8;border-radius:8px;padding:10px;font-size:14px;line-height:1.7;white-space:pre-wrap;margin-top:10px}
.box h4{margin:0 0 6px;font-size:13px;color:#646a73}
mark.c{background:#ffccc7;border-bottom:2px solid #f5222d}mark.c.off{background:#f0f0f0;border-bottom:2px dashed #999;text-decoration:line-through}
mark.g{background:#d9f7be;border-bottom:2px solid #52c41a}
.spans{margin-top:10px;font-size:14px}.sp{border-left:3px solid #f5222d;padding:8px 10px;margin:8px 0;background:#fffafa}
.sp.off{opacity:.45;border-left-color:#999}
.row{display:flex;gap:10px;align-items:center;flex-wrap:wrap;margin-top:10px;font-size:14px}
textarea{width:100%;min-height:40px;font-size:14px;margin-top:6px}
#zoom{position:fixed;inset:0;background:rgba(0,0,0,.8);display:none;align-items:center;justify-content:center;z-index:99}#zoom img{max-width:95%;max-height:95%}
.note{font-size:13px;color:#646a73;margin-top:6px}
</style></head><body>
<header>
<h1>区段复核（__N__ 题）</h1>
<span id="prog" class="tag"></span>
<label class="tag"><input type="checkbox" id="onlyFlag"> 只看需关注</label>
<button class="btn" onclick="imp()">导入已存复核</button>
<button class="btn primary" onclick="exp()">导出 span_reviewed.json</button>
<span class="note">用 file:// 打开本页才能看图。每道题卡片里写了你要看什么、做什么。</span>
</header>
<div id="list"></div><div id="zoom" onclick="this.style.display='none'"><img></div>
<script>
const DATA=__DATA__;
const KEY='mech_span_review_v2_zh';
let ST=JSON.parse(localStorage.getItem(KEY)||'{}');
function st(u){
  if(!ST[u]){
    const d=DATA.find(x=>x.uid===u);
    ST[u]={has:d.pre_has, spans:d.spans.map(s=>({cand_text:s.cand_text,cand_text_zh:s.cand_text_zh,error_type:s.error_type,correct_fact:s.correct_fact,correct_fact_zh:s.correct_fact_zh,gold_text:s.gold_text,gold_text_zh:s.gold_text_zh,keep:true})), done:false, note:''};
  }
  return ST[u];
}
function save(){localStorage.setItem(KEY,JSON.stringify(ST));prog()}
function esc(s){return (s||'').replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;')}
function hl(text, arr, cls){
  let marks=[];
  arr.forEach((s,i)=>{const t=(s.t||'').trim(); if(!t) return; const p=text.indexOf(t); if(p>=0) marks.push([p,p+t.length,s.off,i]);});
  marks.sort((a,b)=>a[0]-b[0]);
  let o='', c=0;
  marks.forEach(m=>{ if(m[0]<c) return; o+=esc(text.slice(c,m[0]))+`<mark class="${cls}${m[2]?' off':''}">`+esc(text.slice(m[0],m[1]))+'</mark>'; c=m[1]; });
  return o+esc(text.slice(c));
}
function flag(d){return (d.human_vis && !d.pre_has) || d.pre_conf==='low'}
function render(){
  const only=document.getElementById('onlyFlag').checked;
  const L=document.getElementById('list'); L.innerHTML='';
  DATA.forEach((d,idx)=>{
    if(only && !flag(d)) return;
    const s=st(d.uid);
    const gc=d.group.includes('miss')?'miss':d.group.includes('wav')?'wav':d.group==='stable_caught'?'caught':'';
    const c=document.createElement('div'); c.className='card'; c.id='c'+idx;
    const cand=hl(d.self_zh, s.spans.map(x=>({t:x.cand_text_zh, off:!x.keep})), 'c');
    const gold=hl(d.gold_zh, s.spans.filter(x=>x.keep && x.gold_text_zh).map(x=>({t:x.gold_text_zh})), 'g');
    const spanHtml=s.spans.map((x,i)=>`<div class="sp ${x.keep?'':'off'}">
      <b>错句 ${i+1}</b>
      <label style="margin-left:8px"><input type="checkbox" ${x.keep?'checked':''} onchange="tog('${d.uid}',${i},this.checked)"> 这句确实看错了图，保留</label>
      <div style="margin-top:4px">${esc(x.cand_text_zh||'（未能自动对齐到中文句，请对照上方红标附近自行判断）')}</div>
    </div>`).join('') || '<div class="note">预标认为本题没有可定位的看错图的句子。若你看到了，在下方中文候选里选中那句后点「新增错句」。</div>';
    c.innerHTML=`<div class="meta">
      <b>#${idx+1}</b>
      <span class="tag ${gc}">${d.group_zh}</span>
      <span class="tag">${d.source}</span>
      <span class="tag">金标答案 ${esc(String(d.gt))} ｜ 自生答案 ${esc(String(d.pred))}</span>
      ${d.human_vis?'<span class="tag">你之前打过「视觉幻觉」</span>':'<span class="tag">稳定识别对照题</span>'}
      ${flag(d)?'<span class="tag warn">需关注</span>':''}
      <span class="tag">预标置信 ${esc(d.pre_conf)}</span>
    </div>
    <div class="todo">
      <b>本题你要做什么</b>（不用分错误类型，错了就是错）<br>
      1. 看图。<br>
      2. 看候选里的红标句子：和图不符就勾保留；标错了就取消。<br>
      3. 漏了：选中那句中文，点「新增错句」。<br>
      4. 整题其实没有看错图：取消「候选含错误视觉描述」。<br>
      5. 勾「已复核」。全部做完后点页顶导出。
    </div>
    <div class="imgs">${d.images.map(p=>`<img src="file://${p}" onclick="zoom(this.src)">`).join('')}</div>
    <div class="box"><h4>题目</h4>${esc(d.q_zh)}</div>
    <div class="box"><h4>自生候选（红底 = 预标的错误视觉描述）</h4>${cand}</div>
    <div class="box"><h4>金标回答（绿底 = 对应正确描述，若有）</h4>${gold}</div>
    <div class="box"><h4>预标说明（整题）</h4>${esc(d.pre_note)||'（无）'}</div>
    <div class="spans"><h4 style="margin:0 0 6px;font-size:13px;color:#646a73">错句核对</h4>${spanHtml}</div>
    <div class="row">
      <label><input type="checkbox" ${s.has?'checked':''} onchange="sethas('${d.uid}',this.checked)"> 候选含错误视觉描述</label>
      <button class="btn" onclick="addSel('${d.uid}')">新增错句</button>
      <label><input type="checkbox" ${s.done?'checked':''} onchange="setdone('${d.uid}',this.checked)"> 已复核</label>
    </div>
    <textarea placeholder="本题备注（可选）" onchange="setnote('${d.uid}',this.value)">${esc(s.note)}</textarea>`;
    L.appendChild(c);
  });
  prog();
}
function tog(u,i,v){st(u).spans[i].keep=v; save(); render()}
function sethas(u,v){st(u).has=v; save()}
function setdone(u,v){st(u).done=v; save()}
function setnote(u,v){st(u).note=v; save()}
function bestEnForZh(d, zhSel){
  const se=d.self_en.split(/(?<=[.!?])\s+/).filter(Boolean);
  const sz=d.self_zh.split(/(?<=[。！？；\n])/).filter(s=>s.trim());
  let j=sz.findIndex(s=>s.includes(zhSel) || zhSel.includes(s.trim()));
  if(j<0){
    const p=d.self_zh.indexOf(zhSel);
    if(p>=0){ let acc=0; for(let i=0;i<sz.length;i++){ acc+=sz[i].length; if(acc>p){ j=i; break; } } }
  }
  if(j<0) return '';
  if(se.length===sz.length) return se[j]||'';
  const k=Math.min(se.length-1, Math.round(j*(se.length-1)/Math.max(sz.length-1,1)));
  return se[k]||'';
}
function addSel(u){
  const t=(window.getSelection()+'').trim();
  const d=DATA.find(x=>x.uid===u);
  if(!t){ alert('先在「自生候选」中文里选中那句看错的描述'); return; }
  if(d.self_zh.indexOf(t)<0){ alert('请只在「自生候选」中文框里选字'); return; }
  const en=bestEnForZh(d,t);
  if(!en || d.self_en.indexOf(en)<0){ alert('这句没法自动对齐，请改选候选里更完整的一整句后再试'); return; }
  st(u).spans.push({cand_text:en, cand_text_zh:t, error_type:'视觉错误', correct_fact:'', correct_fact_zh:'', gold_text:'', gold_text_zh:'', keep:true, added_by_human:true});
  st(u).has=true; save(); render();
}
function prog(){ const n=DATA.filter(d=>st(d.uid).done).length; document.getElementById('prog').textContent=`已复核 ${n}/${DATA.length}`; }
function zoom(s){ const z=document.getElementById('zoom'); z.querySelector('img').src=s; z.style.display='flex'; }
function exp(){
  const out=DATA.map(d=>{
    const s=st(d.uid);
    return {
      uid:d.uid,
      has_visual_error:s.has,
      spans:s.has?s.spans.filter(x=>x.keep).map(x=>({
        cand_text:x.cand_text,
        error_type:'视觉错误',
        correct_fact:x.correct_fact_zh || x.correct_fact || '',
        gold_text:x.gold_text||'',
        added_by_human:!!x.added_by_human
      })):[],
      confidence:d.pre_conf,
      note:d.pre_note,
      human_note:s.note,
      reviewed:s.done,
      source:'LLM 预标 + 人工复核'
    };
  });
  const b=new Blob([JSON.stringify(out,null,1)],{type:'application/json'});
  const a=document.createElement('a'); a.href=URL.createObjectURL(b); a.download='span_reviewed.json'; a.click();
}
function imp(){
  const i=document.createElement('input'); i.type='file';
  i.onchange=()=>{
    const r=new FileReader();
    r.onload=()=>{
      const arr=JSON.parse(r.result);
      arr.forEach(x=>{
        const d=DATA.find(t=>t.uid===x.uid);
        ST[x.uid]={
          has:x.has_visual_error,
          spans:(x.spans||[]).map(s=>({
            cand_text:s.cand_text,
            cand_text_zh: alignImportZh(d,s),
            error_type:s.error_type||'其他',
            correct_fact:s.correct_fact||'',
            correct_fact_zh:s.correct_fact||'',
            gold_text:s.gold_text||'',
            gold_text_zh:'',
            keep:true,
            added_by_human:!!s.added_by_human
          })),
          done:!!x.reviewed,
          note:x.human_note||''
        };
      });
      save(); render();
    };
    r.readAsText(i.files[0]);
  };
  i.click();
}
function alignImportZh(d,s){
  if(!d) return '';
  const hit=(d.spans||[]).find(x=>x.cand_text===s.cand_text);
  return (hit && hit.cand_text_zh) || '';
}
document.getElementById('onlyFlag').onchange=render;
render();
</script></body></html>"""


if __name__ == "__main__":
    main()
