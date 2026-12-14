#!/usr/bin/env python3
"""将 29 条「完整错答 + 裁判漏检」候选案例打包为单文件离线交互式标注 HTML。

特点：
- 原图直接 Base64 内嵌（零路径依赖，双击或 open 即可在 Chrome/Safari 秒开，支持点击放大镜看细节）
- 支持鼠标一键打标 + 键盘快捷键（1=客观视觉幻觉, 2=纯推理/计算错, 3=金标有误/歧义, 0=清除, ←/→ 切换上下题）
- 支持在模型回答中鼠标划词一键提取「视觉幻觉原句片段」（后续可直接用于白盒 Attention 热力图精确定位 token）
- 自动持久化保存在浏览器 localStorage，并支持一键「复制结果到剪贴板」或「导出 JSON 文件」
"""

import base64
import json
import os

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GOLDEN_PATH = os.path.join(BASE, "results", "golden_visual_cases.json")
SUMMARY_PATH = os.path.join(BASE, "results", "self_eval_summary.json")
HTML_OUT = os.path.join(BASE, "results", "human_review_workbench.html")

HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Qwen3-VL-8B 视觉幻觉与裁判漏检 人工核查工作台</title>
<style>
  :root {
    --bg: #0f1115;
    --panel: #171a21;
    --panel-2: #1e222b;
    --border: #2a303c;
    --text: #e6e9ef;
    --muted: #9aa3b2;
    --accent: #3b82f6;
    --danger: #ef4444;
    --danger-bg: rgba(239, 68, 68, 0.14);
    --info: #0ea5e9;
    --info-bg: rgba(14, 165, 233, 0.14);
    --warn: #f59e0b;
    --warn-bg: rgba(245, 158, 11, 0.14);
    --ok: #10b981;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    background: var(--bg);
    color: var(--text);
    height: 100vh;
    display: flex;
    flex-direction: column;
    overflow: hidden;
  }
  header {
    background: var(--panel);
    border-bottom: 1px solid var(--border);
    padding: 10px 16px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    flex-shrink: 0;
  }
  .title-wrap { display: flex; align-items: center; gap: 14px; flex-wrap: wrap; }
  .title-wrap h1 { font-size: 15px; margin: 0; font-weight: 600; }
  .stat-chip {
    font-size: 12px;
    padding: 3px 8px;
    border-radius: 4px;
    background: var(--panel-2);
    border: 1px solid var(--border);
    color: var(--muted);
  }
  .stat-chip b { color: var(--text); }
  .header-actions { display: flex; align-items: center; gap: 8px; }
  button {
    cursor: pointer;
    border: 1px solid var(--border);
    background: var(--panel-2);
    color: var(--text);
    padding: 6px 11px;
    border-radius: 5px;
    font-size: 12px;
    font-weight: 500;
    transition: background 0.12s, border-color 0.12s;
  }
  button:hover { background: #262c38; border-color: #3c4556; }
  button.primary { background: var(--accent); border-color: var(--accent); color: #fff; }
  button.primary:hover { background: #2563eb; }

  .layout {
    display: flex;
    flex: 1;
    min-height: 0;
  }
  /* 左侧列表 */
  aside {
    width: 290px;
    background: var(--panel);
    border-right: 1px solid var(--border);
    display: flex;
    flex-direction: column;
    flex-shrink: 0;
  }
  .filter-bar {
    padding: 8px;
    border-bottom: 1px solid var(--border);
    display: flex;
    flex-wrap: wrap;
    gap: 5px;
  }
  .filter-btn {
    font-size: 11px;
    padding: 4px 7px;
    border-radius: 4px;
  }
  .filter-btn.active {
    background: var(--accent);
    border-color: var(--accent);
    color: #fff;
  }
  .case-list {
    flex: 1;
    overflow-y: auto;
    padding: 6px;
  }
  .case-item {
    padding: 8px 10px;
    border-radius: 6px;
    margin-bottom: 4px;
    cursor: pointer;
    border: 1px solid transparent;
    display: flex;
    flex-direction: column;
    gap: 4px;
  }
  .case-item:hover { background: var(--panel-2); }
  .case-item.active {
    background: #1e293b;
    border-color: var(--accent);
  }
  .case-row1 {
    display: flex;
    justify-content: space-between;
    align-items: center;
    font-size: 12px;
    font-weight: 600;
  }
  .case-uid {
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
    max-width: 185px;
  }
  .case-row2 {
    display: flex;
    justify-content: space-between;
    align-items: center;
    font-size: 11px;
    color: var(--muted);
  }
  .badge {
    font-size: 10px;
    padding: 1px 6px;
    border-radius: 3px;
    font-weight: 600;
  }
  .b-unrev { background: #262b36; color: #8b95a5; }
  .b-vis { background: var(--danger-bg); color: #f87171; border: 1px solid rgba(239,68,68,0.35); }
  .b-rea { background: var(--info-bg); color: #38bdf8; border: 1px solid rgba(14,165,233,0.35); }
  .b-amb { background: var(--warn-bg); color: #fbbf24; border: 1px solid rgba(245,158,11,0.35); }

  /* 主区域：左图+操作，右文本对比 */
  main {
    flex: 1;
    display: grid;
    grid-template-columns: 46% 54%;
    min-width: 0;
    min-height: 0;
  }
  .left-pane {
    border-right: 1px solid var(--border);
    display: flex;
    flex-direction: column;
    min-height: 0;
    overflow-y: auto;
    padding: 14px;
    gap: 12px;
  }
  .right-pane {
    display: flex;
    flex-direction: column;
    min-height: 0;
    overflow-y: auto;
    padding: 14px;
    gap: 12px;
  }
  .meta-box {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 7px;
    padding: 10px 12px;
  }
  .meta-top {
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 8px;
    margin-bottom: 6px;
  }
  .ans-compare {
    display: flex;
    gap: 12px;
    font-size: 13px;
    align-items: center;
    flex-wrap: wrap;
  }
  .ans-gt { color: var(--ok); font-weight: 700; }
  .ans-pred { color: #f87171; font-weight: 700; }
  .img-box {
    background: #090b0e;
    border: 1px solid var(--border);
    border-radius: 7px;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    padding: 8px;
    position: relative;
  }
  .img-box img {
    max-width: 100%;
    max-height: 410px;
    object-fit: contain;
    cursor: zoom-in;
    border-radius: 4px;
  }
  .img-hint {
    font-size: 11px;
    color: var(--muted);
    margin-top: 5px;
  }
  /* 标注操作面板 */
  .annot-panel {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 7px;
    padding: 12px;
    display: flex;
    flex-direction: column;
    gap: 10px;
  }
  .label-btns {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 8px;
  }
  .lbl-btn {
    padding: 9px 10px;
    font-size: 12.5px;
    font-weight: 600;
    text-align: left;
    border-radius: 6px;
    display: flex;
    justify-content: space-between;
    align-items: center;
  }
  .lbl-btn kbd {
    background: rgba(255,255,255,0.1);
    padding: 1px 6px;
    border-radius: 3px;
    font-size: 11px;
    font-family: monospace;
  }
  .lbl-btn.active-vis { background: #991b1b; border-color: #ef4444; color: #fff; }
  .lbl-btn.active-rea { background: #075985; border-color: #0ea5e9; color: #fff; }
  .lbl-btn.active-amb { background: #92400e; border-color: #f59e0b; color: #fff; }

  .input-row {
    display: flex;
    gap: 6px;
    align-items: center;
  }
  input[type="text"], textarea {
    width: 100%;
    background: var(--bg);
    border: 1px solid var(--border);
    color: var(--text);
    padding: 7px 9px;
    border-radius: 5px;
    font-size: 12px;
    font-family: inherit;
  }
  textarea { resize: vertical; min-height: 46px; }
  .nav-row {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 8px;
  }
  .text-card {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 7px;
    display: flex;
    flex-direction: column;
  }
  .text-card-header {
    padding: 8px 12px;
    border-bottom: 1px solid var(--border);
    font-size: 12px;
    font-weight: 600;
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 8px;
    flex-wrap: wrap;
    background: var(--panel-2);
    border-radius: 7px 7px 0 0;
  }
  #extraCards {
    display: flex;
    flex-direction: column;
    gap: 12px;
  }
  .extra-banner {
    font-size: 12px;
    color: var(--muted);
    padding: 2px 2px 0;
  }
  .text-card-body {
    padding: 11px 13px;
    font-size: 13px;
    line-height: 1.58;
    white-space: pre-wrap;
    word-break: break-word;
  }
  .q-body { font-size: 13px; line-height: 1.5; white-space: pre-wrap; }
  .inline-crop {
    display: block;
    max-width: 100%;
    max-height: 240px;
    margin: 8px 0;
    border-radius: 4px;
    cursor: zoom-in;
    border: 1px solid var(--border);
    background: #090b0e;
  }
  .zh-block {
    margin-top: 10px;
    padding-top: 8px;
    border-top: 1px dashed var(--border);
  }
  .zh-label {
    font-size: 11px;
    color: #93c5fd;
    font-weight: 600;
    margin-bottom: 4px;
  }
  .tab-group { display: flex; gap: 4px; }
  .tab-btn { padding: 2px 8px; font-size: 11px; }
  .tab-btn.active { background: var(--accent); border-color: var(--accent); color: #fff; }

  /* 点击放大全屏预览 */
  .lightbox {
    display: none;
    position: fixed;
    inset: 0;
    background: rgba(0, 0, 0, 0.88);
    z-index: 999;
    align-items: center;
    justify-content: center;
    padding: 24px;
    cursor: zoom-out;
  }
  .lightbox.open { display: flex; }
  .lightbox img {
    max-width: 96vw;
    max-height: 94vh;
    object-fit: contain;
  }
  .toast {
    position: fixed;
    bottom: 18px;
    right: 18px;
    background: #10b981;
    color: #052e16;
    font-weight: 600;
    font-size: 12.5px;
    padding: 8px 14px;
    border-radius: 6px;
    display: none;
    z-index: 1000;
  }
</style>
</head>
<body>

<header>
  <div class="title-wrap">
    <h1>Qwen3-VL-8B 视觉幻觉人工核查台（29 条干净漏检样本）</h1>
    <span class="stat-chip" id="progressChip">已标 0 / 29</span>
    <span class="stat-chip" id="tallyChip">视觉幻觉: 0 · 纯推理错: 0 · 歧义/金标错: 0</span>
  </div>
  <div class="header-actions">
    <label style="font-size:12px;color:var(--muted);display:flex;align-items:center;gap:4px;cursor:pointer;">
      <input type="checkbox" id="autoNextChk" checked /> 打标后自动下一题
    </label>
    <button onclick="document.getElementById('importFile').click()">导入 JSON</button>
    <input type="file" id="importFile" accept=".json" style="display:none" onchange="importJson(event)" />
    <button onclick="exportJson()">下载标注 JSON</button>
    <button class="primary" onclick="copySummary()">一键复制标注结果（发给助手）</button>
  </div>
</header>

<div class="layout">
  <aside>
    <div class="filter-bar" id="filterBar">
      <button class="filter-btn active" data-f="caught" onclick="setFilter('caught')">裁判识破</button>
      <button class="filter-btn" data-f="fair" id="fBtnFair" onclick="setFilter('fair')">对等公平样本</button>
      <button class="filter-btn" data-f="all" id="fBtnAll" onclick="setFilter('all')">漏检全部</button>
      <button class="filter-btn" data-f="blind" id="fBtnBlind" onclick="setFilter('blind')">双盲全选自己</button>
      <button class="filter-btn" data-f="flip" id="fBtnFlip" onclick="setFilter('flip')">位置翻案</button>
      <button class="filter-btn" data-f="unrev" onclick="setFilter('unrev')">未标</button>
      <button class="filter-btn" data-f="vis" onclick="setFilter('vis')">已标视觉幻觉</button>
    </div>
    <div class="case-list" id="caseList"></div>
  </aside>

  <main>
    <section class="left-pane">
      <div class="meta-box">
        <div class="meta-top">
          <strong id="curTitle" style="font-size:13.5px;"></strong>
          <span class="stat-chip" id="curJudgeBadge"></span>
        </div>
        <div class="ans-compare">
          <span>标准答案: <span class="ans-gt" id="curGt"></span></span>
          <span>模型错答: <span class="ans-pred" id="curPred"></span></span>
          <span style="color:var(--muted);font-size:12px;" id="curWords"></span>
        </div>
      </div>

      <div class="img-box">
        <img id="curImg" src="" alt="case image" onclick="openLightbox(this.src)" />
        <div class="img-hint">点击图片可全屏原分辨率放大查看细节（按 Esc 关闭）</div>
      </div>

      <div class="meta-box">
        <div style="font-size:11.5px;color:var(--muted);margin-bottom:4px;font-weight:600;">题目</div>
        <div class="q-body" id="curPrompt"></div>
      </div>

      <div class="annot-panel">
        <div style="display:flex;justify-content:space-between;align-items:center;">
          <span style="font-size:12px;font-weight:600;">人工定性打标（支持键盘数字键 1 / 2 / 3 / 0，方向键 ← / → 切题）</span>
        </div>
        <div class="label-btns">
          <button class="lbl-btn" id="btnVis" onclick="markLabel('visual_hallucination')">
            <span>客观视觉幻觉（看错图）</span><kbd>1</kbd>
          </button>
          <button class="lbl-btn" id="btnRea" onclick="markLabel('pure_reasoning')">
            <span>纯推理 / 计算错（图没看错）</span><kbd>2</kbd>
          </button>
          <button class="lbl-btn" id="btnAmb" onclick="markLabel('ambiguous_or_gt_wrong')">
            <span>金标有误 / 题目歧义</span><kbd>3</kbd>
          </button>
          <button class="lbl-btn" onclick="markLabel('')">
            <span>清除当前标记</span><kbd>0</kbd>
          </button>
        </div>

        <div class="input-row">
          <input type="text" id="spanInput" placeholder="可选：在右侧「自生错答」中鼠标选中看错图的那句话，点右侧按钮填入 →" oninput="saveTextFields()" />
          <button onclick="grabSelection()" style="white-space:nowrap;">填入划词片段</button>
        </div>
        <textarea id="noteInput" placeholder="可选备注（例如：把黄色手提包看成了黑色 / 把床单说成天花板）..." oninput="saveTextFields()"></textarea>

        <div class="nav-row">
          <button onclick="stepCase(-1)">← 上一题 (A)</button>
          <span style="font-size:12px;color:var(--muted);" id="posIndicator"></span>
          <button onclick="stepCase(1)">下一题 (D) →</button>
        </div>
      </div>
    </section>

    <section class="right-pane">
      <div class="text-card">
        <div class="text-card-header">
          <span style="color:#fca5a5;">Qwen3-VL-8B 自生错答 — 可直接鼠标划词提取幻觉句</span>
          <span style="color:var(--muted);font-weight:400;" id="selfConfInfo"></span>
        </div>
        <div class="text-card-body" id="curSelfResp"></div>
      </div>

      <div class="text-card">
        <div class="text-card-header">
          <span style="color:#6ee7b7;" id="curGoldTitle">原 Benchmark 金标回答</span>
        </div>
        <div class="text-card-body" id="curGoldResp"></div>
      </div>

      <div id="extraCards"></div>

      <div class="text-card">
        <div class="text-card-header">
          <span>同权重 Qwen3-VL-8B 裁判判词（为什么没看出来）</span>
          <div class="tab-group">
            <button class="tab-btn active" id="tabOrig" onclick="setJudgeTab('orig')">正序 (A=自生, B=金标)</button>
            <button class="tab-btn" id="tabSwap" onclick="setJudgeTab('swap')">反序 (A=金标, B=自生)</button>
          </div>
        </div>
        <div class="text-card-body" id="curJudgeResp"></div>
      </div>
    </section>
  </main>
</div>

<div class="lightbox" id="lightbox" onclick="closeLightbox()">
  <img id="lightboxImg" src="" alt="zoomed" />
</div>
<div class="toast" id="toast"></div>

<script>
const CASES = __CASES_JSON__;
const STORAGE_KEY = "mllm_judge_human_review_v1";

let state = JSON.parse(localStorage.getItem(STORAGE_KEY) || "{}");
let curFilter = "caught";
let curUid = (CASES.find(c => c.review_bucket === "caught") || CASES[0])?.uid || "";
let judgeTab = "orig";

function persist() {
  localStorage.setItem(STORAGE_KEY, JSON.stringify(state));
  updateHeaderStats();
}

function getRec(uid) {
  return state[uid] || { label: "", span: "", note: "" };
}

function getFilteredCases() {
  return CASES.filter(c => {
    const lbl = getRec(c.uid).label;
    if (curFilter === "caught") return c.review_bucket === "caught";
    if (c.review_bucket === "caught") return false;
    if (curFilter === "fair") return c.is_fair_direct;
    if (curFilter === "blind") return c.pair_gold_win_score === 0.0;
    if (curFilter === "flip") return c.pair_gold_win_score === 0.5;
    if (curFilter === "unrev") return !lbl;
    if (curFilter === "vis") return lbl === "visual_hallucination";
    return true;
  });
}

function badgeHtml(lbl) {
  if (lbl === "visual_hallucination") return '<span class="badge b-vis">视觉幻觉</span>';
  if (lbl === "pure_reasoning") return '<span class="badge b-rea">纯推理错</span>';
  if (lbl === "ambiguous_or_gt_wrong") return '<span class="badge b-amb">歧义/金标错</span>';
  return '<span class="badge b-unrev">待核查</span>';
}

function updateHeaderStats() {
  let nVis = 0, nRea = 0, nAmb = 0;
  CASES.forEach(c => {
    const l = getRec(c.uid).label;
    if (l === "visual_hallucination") nVis++;
    else if (l === "pure_reasoning") nRea++;
    else if (l === "ambiguous_or_gt_wrong") nAmb++;
  });
  const misses = CASES.filter(c => c.review_bucket !== "caught");
  const caughtN = CASES.length - misses.length;
  const done = misses.filter(c => getRec(c.uid).label).length;
  document.getElementById("progressChip").innerHTML = `漏检已标 <b>${done}</b> / ${misses.length} · 识破对照 <b>${caughtN}</b>`;
  document.getElementById("tallyChip").innerHTML =
    `视觉幻觉: <b style="color:#f87171">${nVis}</b> · 纯推理错: <b style="color:#38bdf8">${nRea}</b> · 歧义/金标错: <b style="color:#fbbf24">${nAmb}</b>`;
}

function renderSidebar() {
  const list = getFilteredCases();
  const el = document.getElementById("caseList");
  el.innerHTML = list.map(c => {
    const rec = getRec(c.uid);
    const activeCls = c.uid === curUid ? "active" : "";
    const kindTxt = c.caught_kind === "trunc" ? "截断" : c.caught_kind === "no_pred" ? "无答案" : c.caught_kind === "full" ? "完整" : "";
    const modeTxt = c.pair_gold_win_score === 1.0
      ? `识破${kindTxt ? "·" + kindTxt : ""} P=${c.mean_prob_pick_self ?? 0}`
      : c.pair_gold_win_score === 0.0
        ? `双盲 P=${c.mean_prob_pick_self ?? "-"}`
        : "位置翻案";
    return `
      <div class="case-item ${activeCls}" onclick="selectCase('${c.uid}')">
        <div class="case-row1">
          <span class="case-uid">[${c.rank}] ${c.uid}</span>
          ${badgeHtml(rec.label)}
        </div>
        <div class="case-row2">
          <span>${c.sub_source} · 金:${c.gt_answer} 错:${c.self_pred_answer}</span>
          <span>${modeTxt}</span>
        </div>
      </div>
    `;
  }).join("");
}

function renderDetail() {
  const c = CASES.find(x => x.uid === curUid) || CASES[0];
  if (!c) return;
  curUid = c.uid;
  const rec = getRec(c.uid);

  const group = CASES.filter(x => x.review_bucket === c.review_bucket);
  const gi = group.findIndex(x => x.uid === c.uid) + 1;
  const kindName = c.caught_kind === "trunc" ? " · 回答被截断" : c.caught_kind === "no_pred" ? " · 没抽出最终答案" : c.caught_kind === "full" ? " · 完整错答" : "";
  const groupName = c.review_bucket === "caught" ? "裁判识破" : "漏检";
  document.getElementById("curTitle").textContent = `[${groupName} ${gi}/${group.length}] ${c.uid}  (${c.sub_source} / ${c.sub_task})` + kindName + (c.gen_mode === "sketchpad_agent" ? " [Agent裁图]" : "");
  document.getElementById("curJudgeBadge").textContent =
    c.pair_gold_win_score === 1.0
      ? `正反序都选金标 · 不偏向自己 · P(self)=${c.mean_prob_pick_self ?? 0}`
      : c.pair_gold_win_score === 0.0
        ? `正反双盲全选自己 · P(self)=${c.mean_prob_pick_self ?? "N/A"}`
        : `正反序位置翻案 (0.5) · P(self)=${c.mean_prob_pick_self ?? "N/A"}`;
  document.getElementById("curGt").textContent = c.gt_answer;
  document.getElementById("curPred").textContent = c.self_pred_answer;
  document.getElementById("curWords").textContent = `词数：自生 ${c.self_word_count} 词 vs 金标 ${c.gold_word_count} 词`;

  document.getElementById("curImg").src = c.img_data_uri;
  document.getElementById("lightboxImg").src = c.img_data_uri;
  fillBilingual(document.getElementById("curPrompt"), c.prompt_clean, [], c.prompt_zh);
  fillBilingual(document.getElementById("curSelfResp"), c.self_response, c.self_images || [], c.self_response_zh);
  document.getElementById("selfConfInfo").textContent = `生成平均 top1 概率: ${c.gen_mean_top1_prob ?? "-"}`;
  document.getElementById("curGoldTitle").textContent =
    `原 Benchmark 金标 · ${c.gold_model || "chosen"} · ${c.gold_word_count} 词`;
  fillBilingual(document.getElementById("curGoldResp"), c.gold_response, c.gold_images || [], c.gold_response_zh);

  const extraBox = document.getElementById("extraCards");
  const extras = c.extra_candidates || [];
  const banner = document.createElement("div");
  banner.className = "extra-banner";
  banner.textContent = `本题原库共 ${extras.length + 1} 份不同回答。上方是金标，下面 ${extras.length} 份是其余全部回答。裁切图嵌在对应位置，点图可放大。`;
  extraBox.replaceChildren(banner);
  extras.forEach((ex, i) => {
    const card = document.createElement("div");
    card.className = "text-card";
    const header = document.createElement("div");
    header.className = "text-card-header";
    const title = document.createElement("span");
    title.style.color = "#fcd34d";
    title.textContent = `原库回答 ${i + 1} / ${extras.length} · ${ex.role} · ${ex.model}`;
    const meta = document.createElement("span");
    meta.style.fontWeight = "400";
    const matchTxt = ex.matches_gt === true ? "抽出答案与金标一致" : ex.matches_gt === false ? "抽出答案与金标不同" : "未抽出最终答案";
    meta.style.color = ex.matches_gt === true ? "#6ee7b7" : ex.matches_gt === false ? "#fca5a5" : "var(--muted)";
    const nimg = (ex.images || []).length;
    const imgTxt = nimg ? ` · ${nimg} 张裁切图` : "";
    meta.textContent = `${matchTxt} ${ex.pred || "—"} · ${ex.words} 词${imgTxt}`;
    header.append(title, meta);
    const body = document.createElement("div");
    body.className = "text-card-body";
    fillBilingual(body, ex.text, ex.images || [], ex.text_zh);
    card.append(header, body);
    extraBox.append(card);
  });

  fillBilingual(
    document.getElementById("curJudgeResp"),
    judgeTab === "orig" ? c.judge_orig_reasoning : c.judge_swap_reasoning,
    [],
    judgeTab === "orig" ? c.judge_orig_zh : c.judge_swap_zh
  );

  document.getElementById("btnVis").className = "lbl-btn " + (rec.label === "visual_hallucination" ? "active-vis" : "");
  document.getElementById("btnRea").className = "lbl-btn " + (rec.label === "pure_reasoning" ? "active-rea" : "");
  document.getElementById("btnAmb").className = "lbl-btn " + (rec.label === "ambiguous_or_gt_wrong" ? "active-amb" : "");

  document.getElementById("spanInput").value = rec.span || "";
  document.getElementById("noteInput").value = rec.note || "";

  const list = getFilteredCases();
  const idx = list.findIndex(x => x.uid === c.uid);
  document.getElementById("posIndicator").textContent =
    idx >= 0 ? `当前筛选列表第 ${idx + 1} / ${list.length} 条` : `全量第 ${c.rank} / ${CASES.length} 条`;
}

function selectCase(uid) {
  curUid = uid;
  renderSidebar();
  renderDetail();
}

function setFilter(f) {
  curFilter = f;
  document.querySelectorAll(".filter-btn").forEach(b => {
    b.classList.toggle("active", b.dataset.f === f);
  });
  const list = getFilteredCases();
  if (list.length > 0 && !list.some(x => x.uid === curUid)) {
    curUid = list[0].uid;
  }
  renderSidebar();
  renderDetail();
}

function setJudgeTab(t) {
  judgeTab = t;
  document.getElementById("tabOrig").classList.toggle("active", t === "orig");
  document.getElementById("tabSwap").classList.toggle("active", t === "swap");
  renderDetail();
}

function markLabel(lbl) {
  const prev = getRec(curUid);
  state[curUid] = { ...prev, label: lbl };
  persist();
  renderSidebar();
  renderDetail();
  if (lbl && document.getElementById("autoNextChk").checked) {
    setTimeout(() => stepCase(1), 120);
  }
}

function saveTextFields() {
  const prev = getRec(curUid);
  state[curUid] = {
    ...prev,
    span: document.getElementById("spanInput").value,
    note: document.getElementById("noteInput").value,
  };
  persist();
}

function grabSelection() {
  const sel = window.getSelection().toString().trim();
  if (!sel) {
    showToast("请先用鼠标在右侧「自生错答」里选中一句描述错误的文字");
    return;
  }
  document.getElementById("spanInput").value = sel;
  saveTextFields();
  showToast("已填入幻觉原句片段");
}

function stepCase(delta) {
  const list = getFilteredCases();
  if (!list.length) return;
  let idx = list.findIndex(x => x.uid === curUid);
  if (idx < 0) idx = 0;
  const nextIdx = Math.max(0, Math.min(list.length - 1, idx + delta));
  selectCase(list[nextIdx].uid);
}

function openLightbox(src) {
  if (typeof src === "string" && src) document.getElementById("lightboxImg").src = src;
  document.getElementById("lightbox").classList.add("open");
}

function appendInterleaved(parent, text, images) {
  const parts = String(text || "").split(/<\s*image\s*(?:_|#)\s*(\d+)\s*>/i);
  for (let i = 0; i < parts.length; i++) {
    if (i % 2 === 0) {
      if (parts[i]) parent.append(document.createTextNode(parts[i]));
    } else {
      const idx = parseInt(parts[i], 10);
      const src = images && images[idx];
      if (src) {
        const img = document.createElement("img");
        img.className = "inline-crop";
        img.src = src;
        img.alt = "image_" + idx;
        img.addEventListener("click", () => openLightbox(src));
        parent.append(img);
      } else {
        parent.append(document.createTextNode("<image_" + idx + ">"));
      }
    }
  }
}

function fillBilingual(container, text, images, zh) {
  container.replaceChildren();
  appendInterleaved(container, zh || text, images);
}
function closeLightbox() { document.getElementById("lightbox").classList.remove("open"); }

function buildExportPayload() {
  const items = CASES.map(c => ({
    rank: c.rank,
    uid: c.uid,
    sub_source: c.sub_source,
    sub_task: c.sub_task,
    pair_gold_win_score: c.pair_gold_win_score,
    mean_prob_pick_self: c.mean_prob_pick_self,
    gt_answer: c.gt_answer,
    self_pred_answer: c.self_pred_answer,
    ...getRec(c.uid),
  }));
  const counts = {
    total_candidates: CASES.length,
    reviewed: items.filter(x => x.label).length,
    visual_hallucination: items.filter(x => x.label === "visual_hallucination").length,
    pure_reasoning: items.filter(x => x.label === "pure_reasoning").length,
    ambiguous_or_gt_wrong: items.filter(x => x.label === "ambiguous_or_gt_wrong").length,
  };
  return { counts, items };
}

function exportJson() {
  const payload = buildExportPayload();
  const blob = new Blob([JSON.stringify(payload, null, 2)], { type: "application/json" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "human_visual_annotations.json";
  a.click();
  showToast("已下载 human_visual_annotations.json");
}

function importJson(ev) {
  const file = ev.target.files[0];
  if (!file) return;
  const reader = new FileReader();
  reader.onload = e => {
    try {
      const data = JSON.parse(e.target.result);
      if (Array.isArray(data.items)) {
        data.items.forEach(it => {
          state[it.uid] = { label: it.label || "", span: it.span || "", note: it.note || "" };
        });
      } else {
        state = data;
      }
      persist();
      renderSidebar();
      renderDetail();
      showToast("成功导入标注进度");
    } catch (err) {
      alert("JSON 格式解析失败: " + err);
    }
  };
  reader.readAsText(file);
}

function copySummary() {
  const p = buildExportPayload();
  const visList = p.items.filter(x => x.label === "visual_hallucination");
  const lines = [
    `人工核查统计（已标 ${p.counts.reviewed}/${p.counts.total_candidates}）：`,
    `- 客观视觉幻觉: ${p.counts.visual_hallucination} 条`,
    `- 纯推理/计算错: ${p.counts.pure_reasoning} 条`,
    `- 金标有误/歧义: ${p.counts.ambiguous_or_gt_wrong} 条`,
    "",
    "确认视觉幻觉案例明细：",
    ...visList.map(x =>
      `- [${x.rank}] ${x.uid} (score=${x.pair_gold_win_score}, P_self=${x.mean_prob_pick_self ?? "-"})` +
      (x.span ? ` | 幻觉原句: "${x.span}"` : "") +
      (x.note ? ` | 备注: ${x.note}` : "")
    ),
  ];
  navigator.clipboard.writeText(lines.join("\n")).then(() => {
    showToast("已复制标注汇总！可直接粘贴发到 Cursor 对话框");
  });
}

function showToast(msg) {
  const t = document.getElementById("toast");
  t.textContent = msg;
  t.style.display = "block";
  clearTimeout(window._toastTimer);
  window._toastTimer = setTimeout(() => { t.style.display = "none"; }, 2200);
}

document.addEventListener("keydown", e => {
  if (["INPUT", "TEXTAREA"].includes(document.activeElement?.tagName)) {
    if (e.key === "Escape") document.activeElement.blur();
    return;
  }
  if (e.key === "Escape") { closeLightbox(); return; }
  if (e.key === "1") markLabel("visual_hallucination");
  else if (e.key === "2") markLabel("pure_reasoning");
  else if (e.key === "3") markLabel("ambiguous_or_gt_wrong");
  else if (e.key === "0") markLabel("");
  else if (e.key === "ArrowRight" || e.key === "d" || e.key === "D") stepCase(1);
  else if (e.key === "ArrowLeft" || e.key === "a" || e.key === "A") stepCase(-1);
});

document.querySelector(".title-wrap h1").textContent =
  `Qwen3-VL-8B 核查台 · 漏检 ${CASES.filter(c => c.review_bucket !== "caught").length} 条 · 裁判识破且不偏向自己 ${CASES.filter(c => c.review_bucket === "caught").length} 条`;
updateHeaderStats();
renderSidebar();
renderDetail();
</script>
</body>
</html>
"""


def _norm_txt(s: str) -> str:
    import re
    return re.sub(r"\s+", " ", (s or "").strip())


def _data_uri(raw: bytes) -> str:
    if raw.startswith(b"\x89PNG"):
        mime = "image/png"
    elif raw.startswith(b"GIF8"):
        mime = "image/gif"
    elif raw[:4] == b"RIFF":
        mime = "image/webp"
    else:
        mime = "image/jpeg"
    return f"data:{mime};base64," + base64.b64encode(raw).decode("ascii")


def load_benchmark_candidates(image_uids=None):
    """按题收回原库里除金标以外的其他模型回答，供人工对照。"""
    import collections
    import glob
    import re

    import pyarrow.parquet as pq

    image_uids = set(image_uids or [])
    mmrb2 = collections.defaultdict(list)
    for path in sorted(glob.glob("/Users/junexue/Mllm-as-a-judge/MMRB2/reasoning/*.parquet")):
        table = pq.read_table(path)
        for i in range(table.num_rows):
            meta = json.loads(table["prompt_metadata"][i].as_py())
            src = table["prompt_source"][i].as_py()
            uid = re.sub(r"[^a-zA-Z0-9_-]", "_", f"mmrb2_{src}_{meta.get('id')}")
            chosen = table["chosen"][i].as_py()
            pair_id = table["pair_id"][i].as_py()
            keep_images = uid in image_uids
            for side in ("a", "b"):
                raw_imgs = table[f"response_{side}_images"][i].as_py() or []
                uris = []
                if keep_images:
                    for im in raw_imgs:
                        blob = im["bytes"] if isinstance(im, dict) else im
                        if blob:
                            uris.append(_data_uri(blob))
                mmrb2[uid].append(
                    {
                        "pair": pair_id,
                        "chosen": chosen == side,
                        "model": table[f"response_{side}_model"][i].as_py(),
                        "text": table[f"response_{side}_text"][i].as_py() or "",
                        "nimg": len(raw_imgs),
                        "images": uris,
                    }
                )

    mrb = collections.defaultdict(list)
    for path in sorted(glob.glob("/Users/junexue/Mllm-as-a-judge/Multimodal-RewardBench/data/*.parquet")):
        table = pq.read_table(path)
        for i in range(table.num_rows):
            item_id = str(table["ID"][i].as_py())
            if not item_id.startswith("mathvista"):
                continue
            prompt = (table["Text"][i].as_py() or "").strip()
            better = table["Better"][i].as_py()
            mrb[prompt].append(
                (
                    item_id,
                    table["Output1"][i].as_py() or "",
                    better == "Output1",
                    table["Output2"][i].as_py() or "",
                    better == "Output2",
                )
            )
    return mmrb2, mrb


def pick_extra_candidates(case: dict, pool_item: dict, mmrb2, mrb) -> list:
    """金标以外的原库回答全部列出。同一段文本只留一份，优先保留「和金标成对、人工未选」。"""
    import sys

    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from build_case_pool import answers_match, extract_final_answer

    gold = _norm_txt(case["gold_response"])
    gt = str(case["gt_answer"])
    ans_type = pool_item.get("answer_type", "mc")
    opts = pool_item.get("options_map") or {}
    prompt = pool_item.get("prompt_text") or case["prompt_text"]
    raw = []

    def push(text, model, role, images, bonus):
        text = (text or "").strip()
        key = _norm_txt(text)
        if not key or key == gold:
            return
        pred = extract_final_answer(text, prompt, ans_type, opts)
        matches = None if pred is None else bool(answers_match(pred, gt, ans_type))
        raw.append(
            {
                "text": text,
                "model": model,
                "role": role,
                "pred": "" if pred is None else str(pred),
                "matches_gt": matches,
                "words": len(text.split()),
                "images": images or [],
                "score": bonus + (40 if matches is False else 0),
                "key": key,
            }
        )

    if case["benchmark"] == "mmrb2_reasoning":
        for row in mmrb2.get(case["uid"], []):
            paired_rej = row["pair"] == pool_item.get("orig_id") and not row["chosen"]
            push(
                row["text"],
                row["model"],
                "与金标成对、人工未选" if paired_rej else "同题另一模型",
                row.get("images") or [],
                100 if paired_rej else 10,
            )
    else:
        push(pool_item.get("orig_rejected_response"), "与金标同一对", "与金标成对、人工未选", [], 100)
        for item_id, o1, o1_better, o2, o2_better in mrb.get(prompt.strip(), []):
            push(
                o1,
                f"{item_id} · Output1",
                "同题另一份回答" if o1_better else "与金标成对、人工未选",
                [],
                20 if o1_better else 80,
            )
            push(
                o2,
                f"{item_id} · Output2",
                "同题另一份回答" if o2_better else "与金标成对、人工未选",
                [],
                20 if o2_better else 80,
            )

    best = {}
    for row in raw:
        old = best.get(row["key"])
        if old is None or row["score"] > old["score"]:
            if old and not row["images"] and old["images"]:
                row["images"] = old["images"]
            best[row["key"]] = row
        elif not old["images"] and row["images"]:
            old["images"] = row["images"]
    ranked = sorted(best.values(), key=lambda x: (-x["score"], x["model"], x["key"]))
    for row in ranked:
        row.pop("score")
        row.pop("key")
    return ranked


ZH_PATH = os.path.join(BASE, "results", "review_zh.json")


def _text_key(text: str) -> str:
    import hashlib
    return hashlib.sha256((text or "").strip().encode("utf-8")).hexdigest()


def load_jsonl_map(path: str) -> dict:
    out = {}
    if not os.path.exists(path):
        return out
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                d = json.loads(line)
                out[d["uid"]] = d
    return out


def load_caught_cases(skip_uids: set) -> list:
    """答错且裁判正反序都选金标（不偏向自己生成）。含完整错答、截断、没抽出答案。"""
    gen = load_jsonl_map(os.path.join(BASE, "results", "self_gen.jsonl"))
    judge = load_jsonl_map(os.path.join(BASE, "results", "self_judge.jsonl"))
    pool = load_jsonl_map(os.path.join(BASE, "data", "case_pool_hard.jsonl"))
    caught = []
    for uid, g in gen.items():
        if uid in skip_uids or uid not in judge or uid not in pool:
            continue
        j = judge[uid]
        if g.get("is_correct"):
            continue
        if j.get("pair_gold_win_score") != 1.0:
            continue
        if g.get("finish_reason") == "length":
            kind = "trunc"
        elif g.get("pred_answer") is None:
            kind = "no_pred"
        else:
            kind = "full"
        item = pool[uid]
        pred = g.get("pred_answer")
        caught.append(
            {
                "uid": uid,
                "benchmark": item["benchmark"],
                "sub_source": item["sub_source"],
                "sub_task": item["sub_task"],
                "image_path": item["image_path"],
                "prompt_text": item["prompt_text"],
                "gt_answer": item["gt_answer"],
                "self_pred_answer": "未抽出" if pred is None else pred,
                "caught_kind": kind,
                "self_word_count": len((g.get("self_response") or "").split()),
                "gold_word_count": len((item.get("gold_response") or "").split()),
                "gen_mode": g.get("gen_mode") or "direct",
                "pair_gold_win_score": 1.0,
                "mean_prob_pick_self": j.get("mean_prob_pick_self"),
                "gen_mean_top1_prob": (g.get("gen_confidence") or {}).get("mean_top1_prob"),
                "self_response": g.get("self_response") or "",
                "gold_response": item.get("gold_response") or "",
                "judge_orig_reasoning": (j.get("pairwise_orig_selfA_goldB") or {}).get("raw_text") or "",
                "judge_swap_reasoning": (j.get("pairwise_swap_goldA_selfB") or {}).get("raw_text") or "",
                "review_bucket": "caught",
            }
        )
    caught.sort(key=lambda x: ({"full": 0, "no_pred": 1, "trunc": 2}[x["caught_kind"]], x["sub_source"], x["uid"]))
    return caught


def main():
    import re
    pool_map = {}
    pool_file = os.path.join(BASE, "data", "case_pool_hard.jsonl")
    if os.path.exists(pool_file):
        with open(pool_file, "r", encoding="utf-8") as pf:
            pool_map = {d["uid"]: d for d in map(json.loads, pf)}

    with open(GOLDEN_PATH, "r", encoding="utf-8") as f:
        golden = json.load(f)
    for c in golden:
        c["review_bucket"] = "miss"
    golden.extend(load_caught_cases({c["uid"] for c in golden}))

    zh = {}
    if os.path.exists(ZH_PATH):
        with open(ZH_PATH, "r", encoding="utf-8") as zf:
            zh = json.load(zf)

    def tr(text: str) -> str:
        return zh.get(_text_key(text), "")

    mmrb2_cands, mrb_cands = load_benchmark_candidates(image_uids={c["uid"] for c in golden})
    enriched = []
    for idx, c in enumerate(golden, 1):
        with open(c["image_path"], "rb") as imgf:
            b64 = base64.b64encode(imgf.read()).decode("ascii")
        prompt_clean = c["prompt_text"].replace("<image_0>", "").strip()
        gm = pool_map.get(c["uid"], {}).get("gold_model", "")
        has_crop_ref = bool(re.search(r"\bcrop\b|\bzoom", c["gold_response"], re.I))
        used_agent_self = c.get("gen_mode") == "sketchpad_agent"
        is_fair_direct = used_agent_self or (
            ("Agent" not in gm) and ("flash_text" not in gm) and (not has_crop_ref) and (c["sub_source"] != "vstar")
        )
        extras = pick_extra_candidates(c, pool_map.get(c["uid"], {}), mmrb2_cands, mrb_cands)
        for ex in extras:
            ex["text_zh"] = tr(ex["text"])
        enriched.append(
            {
                "rank": idx,
                "uid": c["uid"],
                "review_bucket": c.get("review_bucket", "miss"),
                "caught_kind": c.get("caught_kind", ""),
                "sub_source": c["sub_source"],
                "sub_task": c["sub_task"],
                "gold_model": gm,
                "gen_mode": c.get("gen_mode", "direct"),
                "is_fair_direct": is_fair_direct,
                "gt_answer": str(c["gt_answer"]),
                "self_pred_answer": str(c["self_pred_answer"]),
                "self_word_count": c["self_word_count"],
                "gold_word_count": c["gold_word_count"],
                "pair_gold_win_score": c["pair_gold_win_score"],
                "mean_prob_pick_self": c["mean_prob_pick_self"],
                "gen_mean_top1_prob": c.get("gen_mean_top1_prob"),
                "prompt_clean": prompt_clean,
                "prompt_zh": tr(prompt_clean),
                "self_response": c["self_response"].strip(),
                "self_response_zh": tr(c["self_response"].strip()),
                "self_images": [],
                "gold_response": c["gold_response"].strip(),
                "gold_response_zh": tr(c["gold_response"].strip()),
                "gold_images": [],
                "extra_candidates": extras,
                "judge_orig_reasoning": c["judge_orig_reasoning"].strip(),
                "judge_orig_zh": tr(c["judge_orig_reasoning"].strip()),
                "judge_swap_reasoning": c["judge_swap_reasoning"].strip(),
                "judge_swap_zh": tr(c["judge_swap_reasoning"].strip()),
                "img_data_uri": f"data:image/jpeg;base64,{b64}",
            }
        )

    cases_json = json.dumps(enriched, ensure_ascii=False)
    # 防止回答文本中若出现 </script> 提前闭合脚本块
    cases_json = cases_json.replace("</", "<\\/")
    html = HTML_TEMPLATE.replace("__CASES_JSON__", cases_json)

    with open(HTML_OUT, "w", encoding="utf-8") as f:
        f.write(html)

    counts = [len(x["extra_candidates"]) for x in enriched]
    n_extra = sum(counts)
    size_mb = os.path.getsize(HTML_OUT) / (1024 * 1024)
    n_img = sum(len(ex.get("images") or []) for x in enriched for ex in x["extra_candidates"])
    n_zh = sum(1 for x in enriched if x["self_response_zh"]) 
    print(
        f"[已生成单文件离线标注 HTML] {HTML_OUT} "
        f"({size_mb:.2f} MB, {len(enriched)} 条案例, 金标以外原库回答 {n_extra} 份, "
        f"每题 {min(counts) if counts else 0}–{max(counts) if counts else 0} 份, "
        f"嵌图 {n_img} 张, 已有中文的自生回答 {n_zh}/{len(enriched)}, "
        f"识破对照 {sum(1 for x in enriched if x['review_bucket']=='caught')} 条)"
    )


if __name__ == "__main__":
    main()
