> **I1 新服务器请先读 [START_HERE.md](START_HERE.md)。** 下方是历史材料，旧启动命令和实验目标已更新。

# 项目交接：MLLM Judge Insight（给下一个 AI）

更新时间：2026-12-16  
工作目录：`/media/data6/xuejj/mllm-judge-insight`  
最新设计以 [EXPERIMENT_PLAN.md](EXPERIMENT_PLAN.md) 顶部“最新远程交接（2026-12-16 晚）”和 [README.md](README.md#2026-12-16-远程续跑) 为准；README 下半部分“明天实验计划”和 `EXPERIMENT_PLAN.md` 的历史章节已被顶部新计划取代。

---

## 0. 一页总结

目标是把一个**多模态 Judge** 做到四个 judge benchmark 上的 SOTA，方法必须围绕最初的三个 insight 展开。当前阶段先做机制验证，不训练、不用校准集、不设跨题绝对阈值；但用户明确允许后续**训练、training-free 或魔改**，只要能服从最初的三个 insight 并把 Judge 做强。

当前最重要的共同问题：

> 当候选回答的最终答案本身不足以区分好坏时，Judge 能否检出决定胜负的错误，并据此改变最终选择？

最新实验结论：

1. **I1 外部视觉事实证据**：VL-RewardBench 100 题上，全部本地证据相对无证据有小幅正向探索信号（52→60，+8pp，CI +1～+15），但 attention/logprob 筛选证据相对等量随机没有稳定优势；HY 25 题无差异（13/25 vs 13/25）。
2. **I1 短答可靠性**：单次前向 confidence/attention 信号在 4,427 短 QA 上只有中等相关性（selectivity 等权 AUROC ≈0.599），跨数据集差异大，不能做统一阈值。
3. **I2 六字段 Toulmin 附件**：VL-RewardBench 100 题四臂中，`think` 72/100、`i2_toulmin_struct` 71/100、`i2_flat_ctrl` 74/100、`i2_shuffled_ctrl` 74/100；没有证据支持六字段附件有收益。
4. **I2 下一轮假设**：不是继续附六字段，而是在“候选最终答案都对、已有首错标注”的题上，做「原序步骤列表 vs 显式前提–规则–结论链接」×「无独立核验 vs 同一独立核验」的四臂配对实验。**尚未实现，原推理题池和首错标注目前不在本机**。
5. **I1 下一轮关键机制**：三臂 `baseline / key_fact / irrelevant_fact`（同图真实但无关的事实作为长度/额外文本控制），主对比 `key_fact - irrelevant_fact`；本机有 MMRB2 reasoning 数据和图片，但尚无独立复核的 `reviewed_facts` 与 `excluded_pair_ids`。

---

## 1. 最初的三个 Insight（不可偏离的雏形）

### Insight 1：视觉事实的独立抽取、盲读、可靠性筛选与证据注入

原始构想：

- 对每个候选 response，让 Judge 模型单独提取其中重要的**客观视觉事实**，转写成中性疑问句；
- 再用同一模型只看图片、不看候选回答，独立回答这些中性问题（blind read）；
- 若答案的置信度或图像 attention 观察不足，就拦截/弃权该答案；
- 最后把有效答案与原始 response 一起拼接，交给最终 Judge 判断 A/B。

当前实现/演化：

- `i1_vlrb_pilot.py` 的 `extract-local` 使用 V2/V3 prompt 从 Response A/B 抽中性问题；V2 top-2 是当前倾向版本（V2 平均 3.65 问/response、0 空抽取；V3 过严，平均 1.15、7/20 空）。
- `i1_probe_collect.py` 对中性问题做本地 `Qwen3-VL-4B-Thinking` no-thinking 短答，记录：
  `first_answer_top2_margin`、`answer_mean_logprob`、`prefill_selectivity`、`prefill_image_share`、hidden states（层 12–24）。
- 证据臂：`baseline`（无证据）、`unfiltered`（全部证据）、`attention_topk`、`random_matched`、`logprob_topk`；证据通过同一 wrapper 注入最终 Judge，最终 Judge 始终看原题、原图和原始 Response A/B。
- 历史 `handoff-20261212-233009/` 还有更早的“盲读 + 矛盾核验”版本（`insight1_visual.py`、`validate_insights.py`、`replay_insight1_case.py`）；当前 `insight2_eval` 主线是证据效果与筛选信号对照，不要把两套流程混成一个数字。
- 结论要点：全量证据的相对收益目前只是 100 题上的探索性信号；attention/logprob 的筛选优势不成立；短答信号可靠性是分开的另一个问题。

### Insight 2：把候选推理转写为 Toulmin，再把有效内容接回 response

原始构想：

- Judge 模型先把每个 response 的关键逻辑推理过程转写为 Toulmin 结构；
- 输入三元组（D/W/C：Data / Warrant / Claim），输出三元组或补全六字段（加 Qualifier / Rebuttal / Backing）；
- 最后把有效、有用的内容与原始 response 一起拼接，再交给最终 Judge。

当前实现（`insight2_eval/direct_judge_eval.py`）：

- `think_i2`：对每个 Response 单独提取最多 **3 个**最重要的 Toulmin triples（D/W/C，no-thinking）；再 no-thinking 填 Q/R/B；最终 Judge 看原题、图、**原始 Response A/B 全文** + 六字段 units；只有最终 Judge 开 thinking。
- 严格 `Answer:` 解析；有 `--think-budget`、`--answer-max-new-tokens`，预算触顶时强制追加 `</think>\n\nAnswer:`，并记录 `think_budget_hit`、`truncated`、`n_gen_tokens`。
- 当前旧四臂：`think`、`i2_toulmin_struct`、`i2_flat_ctrl`、`i2_shuffled_ctrl`。`flat`/`shuffled` 是控制组，用来区分“分组/字段顺序/内容”与“显式 Toulmin 标签”的作用。
- 旧实现只抽最多 3 步，没有做“首错覆盖/定位”；因此旧结果不能证明逐步推理核验或真正的“前提–规则–结论链接”无用。

### Insight 3：题面最小要求清单（checklist）

旧交接中的第三个 insight（`handoff-20261212-233009/scripts/pipeline/insight3_checklist.py`）：

- 只根据**题面文本**生成“最低要求/要点 checklist”，不依赖任何候选答案，也不做逐候选对齐；
- 过滤掉题面中不存在的数字，最多保留 4 条；
- 把 checklist 原样附给最终 Judge，由 Judge 自己逐条对照回答。

当前状态：入口保留但尚未接入当前四 benchmark 主实验；后续实现“完整三 insight”时必须把它单列为 I3 消融（`Ours / -I1 / -I2 / -I3`），不要和 I1/I2 混为一个模块。

---

## 2. 最终目标、范围和不变量

### 最终目标

- 在四个 MLLM judge benchmark 上做出 SOTA 级别的 Judge 表现；
- 核心方法必须从 I1/I2/I3 三个 insight 生长出来，可以：
  - training-free 的 prompt/证据/核验编排；
  - 小规模训练（probe、selector、轻量 adapter 等）；
  - 必要时魔改 Judge 的输入/结构/训练目标；
- 但所有创新最终要回答：**是否让 Judge 在最终 A/B（或 score/batch）判断上真实提升，且不是把好处归因于额外调用预算/文本长度/格式提示**。

### 当前阶段的约束（最新远程计划）

- **不训练、不用校准集、不定跨题绝对阈值**；优先做 training-free 机制验证。
- 不做按题型/benchmark 的分别阈值；不能用同一份数据集同时选阈值和报告阈值效果。
- MMRB2 只做 **Reasoning**；不做 edit / interleaved / t2i（图像编辑/生成/纯视觉审美不属于 I1 文本事实可核验范围）。
- 不要擅自过滤数据集行/组；任何过滤、排除、失败处理都要记录分母和原因。
- 最终 Judge 当前使用本地 `Qwen3-VL-4B-Thinking`；用户明确拒绝把 instruct 模型替代最终 thinking Judge（历史 8B-Instruct 流程只作历史参考）。
- 显存预算 16GB/卡；实际运行机器有 CUDA 0 和 2（串行使用），当前工具沙箱看不到 GPU 不代表实际机器没有。
- 不要提交模型、图片、原始题目/回答、隐状态、运行日志或凭据到 Git；仓库和 HF 数据集保持私有。

---

## 3. Benchmark 与 scope

本地根目录：`/media/data6/xuejj/mllm_as_a_judge/data/`

| Benchmark | 本地数据 | 规模 | 任务/标签 | 备注 |
|---|---|---:|---|---|
| VL-RewardBench | `VL-RewardBench/data/test-00000-of-00001.parquet` | 1,247 | 单图 pairwise，`human_ranking` 得 A/B gold | 当前主要 pilot 集；最新 I1/I2 实验均用其中 100 题 |
| MLLM-as-a-Judge | `MLLM-as-a-Judge/Benchmark/{pair,score,batch}.jsonl` + `image/` | pair 7,756；score 5,719；batch 1,469 | pair 标签 A/B/C/None；score 1–5；batch 排序串（如 CDAB） | 需覆盖 pair/score/batch 三任务；脚本 `direct_judge_eval.py` 已适配 |
| MMRB2 | `MMRB2/{edit,interleaved,reasoning,t2i}/test-*.parquet` | 每 config 1,000 | 多图/图文交错 pairwise preference | I1/I2 只做 `reasoning`；其余 config 排除 |
| Multi-Crit | `Multi-Crit/files/multi-crit-{openEnded,reasoning}-flatten.jsonl` + `images.zip` | open_ended 1,000；reasoning 425 | 按 `criterion` 的 pairwise `preference` | 需 criterion-aware 和指标拆分 |

**I1 scope**：VL-RewardBench、MLLM-as-a-Judge pair/score/batch、MMRB2 **reasoning only**、Multi-Crit。

**主要本地 manifest**（均在 `judge_runs/`）：

- `subset_v0.jsonl`：1,600 条分层抽样总表（VLRB 300、MLLM pair 300、score 200、batch 100、MMRB2 400、Multi-Crit 300）。
- `subset_i1_scope.jsonl`：1,300 条，MMRB2 只保留 reasoning。
- `subset_i1_scope_smoke.jsonl`：14 条 scope smoke。
- `subset_pilot500.jsonl`：500 条 pilot；`subset_smoke20.jsonl`：20 条。
- `vlrb_i2_struct100_manifest.jsonl`：I2 四臂使用的 100 条 VLRB 题单。
- `vlrb_smoke10.jsonl`、`vlrb_modes3_smoke10*.jsonl`、`vlrb_think_i2_probe10_v2..v6.jsonl`：历史小 probe 输出，不能作为主结论。
- `i1_runs/scope100/`：346 条带图的 pairwise run-dir（VL-RB 100、MLLM pair 46、MMRB2 reasoning 100、Multi-Crit 100），含 `samples.jsonl`、`benchmark.parquet`、`images/`。
- `i1_runs/i1_joint100_rebuild/`：本轮本机重建的 VLRB 100 I1 run-dir（`i1_vlrb_pilot.py prepare` 生成，兼容 `i1_tonight.py`）。

---

## 4. 数据与已有结果资产

### 4.1 短 QA 验证集（I1 reader 可靠性）

路径：`/media/data6/xuejj/mllm_as_a_judge/validation/set/`

- `manifest.jsonl`：**4,427 条**（CountBench 488、CV-Bench 1,197、DocVQA 1,746、DAQUAR 996），2,793 张图。
- `fresh_holdout_manifest.jsonl`：600 条；它是这 4,427 条的**子集**，不是额外 600 条。
- 字段：`item_id, dataset, source, image_path, image_sha1, image_size, question, gold_answers, gold_display, answer_type, task_type, is_yes_no, split, meta`。
- 关键点：这四类数据源特意避开了四 judge benchmark 的 upstream 来源（README 有验证）。

已有结果：

- `validation/results/full_results.jsonl`：4,427 条完整 reader 结果（config：`prompt_version=v3_concise_answer_constraint`, dtype=float16, max_pixels=401408, max_new_tokens=512, greedy）。
- `validation/results/full_prefill.jsonl`：4,427 个 unique item 的 `prefill_match / prefill_image_share / prefill_selectivity / n_q / n_img / layer`（有重复行但值一致）。
- `validation/results/full_analysis_clean.json`（n=4,102 usable）：
  - `prefill_selectivity` 等权 held-out AUROC ≈ **0.599**；
  - 按数据集：CountBench **0.657**、CV-Bench **0.647**、DAQUAR **0.577**、DocVQA **0.514**；
  - 高置信子组（n=2,052）：低视觉注意力组错误率 15.1% vs 高视觉注意力组 8.7%，差 **6.4pp**，CI 约 **[3.7, 9.2]pp**；
  - 但按数据集后 DAQUAR n 很小、DocVQA 几乎无差异，且绝对阈值不能跨数据集。
- 其他历史文件：`frozen_prefill_thresholds.json`、`full_analysis.json`、`full/prefill_*.jsonl`、`cmac100*`、`etvb100*`、`claim100*`、`prefill_match_analysis.json` 等，多为探索/历史实验；不要把它们当当前主实验。
- `scripts/reader_signals/` 下有 `extract_reader_signals.py`、`prefill_visual_match.py`、`analyze_reader_signals.py`、`analyze_prefill_match.py`。
- 新脚本 `insight2_eval/i1_probe_collect.py` 是 no-thinking 短答 reader，记录 logits/attention/hidden state + `y_exact/y_f1`；需把 manifest 字段转成 `sample_id, question, image, gold` 格式。`i1_probe_eval.py` 会训练 logistic probe（当前计划不做训练决策），不要误跑当成主实验。

### 4.2 Toulmin 1000（I2 步骤级数据/代理）

路径：`/media/data6/xuejj/mllm-judge-insight/insight2_toulmin_1000/delivery_en_1000/`

- `full.jsonl`：1,000 条，**500 valid / 500 invalid**；字段 `id, category, title, task, modality, image, toulmin{D,W,C}, valid, reason, visual_evidence, review_status, source`。
- 分类：`applied_logic` 300、`math_figure` 200、`chart_reasoning` 200、`pure_math` 200、`calculation_check` 100；742 text-only、258 image_text（258 张图都在 `images/`）。
- `blind.jsonl`：盲化版本；`six_field_4b.jsonl`：已有六字段补齐输出；`analyze_toulmin_predictions.py` 显示格式完整率 ~99.1%，但这只是**格式完整率**，不是 `valid` 判定准确率。
- 可用来做 I2 的步骤级代理实验（原序 D/W/C vs 显式前提–规则–结论链接；计算类 vs 非计算类）；具体 judge runner 尚未实现。
- 旧 `MLLM-Judge-Insight/data/formal/formal_pool.jsonl` 547 条（MathVista 290 + MMRB2 reasoning 257，带 `gold_response` / `other_wrong_response`，`other_wrong_answer` 全部不等于 `gt_answer`）、`results/formal/gen.jsonl` 547 条、`judge.jsonl` 1,022 条、`span_reviewed.json` 91 条人工复核视觉错误 span（其中 78 条有视觉错误）是更早的视觉幻觉实验数据；它们不满足当前 I2 “两边最终答案都对”的条件，也没有推理首错标注，不能替代新题池。

### 4.3 MMRB2 reasoning（I1 三臂机制候选池）

本地 `/media/data6/xuejj/mllm_as_a_judge/data/MMRB2/reasoning/` 有完整 parquet 和图片（多图在 parquet 内）。每条含 `pair_id, prompt_text, prompt_images, response_a_text, response_a_images, response_b_text, response_b_images, chosen, prompt_source, response_a_model, response_b_model, human_annotations, prompt_metadata`；`prompt_metadata` 中有标准答案选项。

- 本机已有 manifest 中 MMRB2 reasoning 已见 pair ID 约 130 个（`subset_v0/subset_i1_scope/subset_pilot500/subset_smoke20/scope100/...` 可汇总为 `excluded_pair_ids.txt`）。
- 用简单正则从 response 末尾解析最终选项，约 163 对已经是“两边最终答案都对”；用本地 4B 解析可更多；因此本地可以筛选候选池。
- **但 `reviewed_facts`（独立复核的 key_fact/irrelevant_fact）尚不存在**。三臂机制要求：
  `pair_id, split(smoke/main), review_source, both_final_correct=true, visual_decisive=true, control_verified=true, key_fact{question,answer}, irrelevant_fact{question,answer}`；
  且 key/irrelevant 不能从候选偏好反推、无关事实需同图真实且长度匹配（`i1_tonight.load_mechanism` 会校验）。可以自己做新的复核，但不能把它称为远端已冻结的那份复核。

### 4.4 旧 HY 证据与不可用 API

- 远端曾有 25 题 HY evidence，用 `hy_evidence.jsonl`、`hy_probe_labels.jsonl` 保存；本机目前**没有**这些文件。
- HY 调用在 `i1_vlrb_pilot.py:hy_json`：endpoint `https://tokenlink.woa.com/openapi/v1/chat/completions`，`Authorization: Bearer $HY4_API_KEY`，`model=hy4`、`temperature=0`、`stream=false`，支持图片 base64 输入；调用分两阶段：HY 从候选抽中性问题（无图）+ HY 盲读图片回答（只看图+问题）。
- 最近一次用用户提供的 key 试调用返回 HTTP 401（三种认证 header 都是 401）；key 不写入仓库。不要默认调用 HY，`i1_tonight.py` 只有显式 `--refresh-hy-evidence N` / `--refresh-hy-labels N` 才请求 API，且离线模式禁止 refresh。
- 不要把 HY 参考当人工金标；25 题是限流后的探索性子集，不能与本地 100 题直接横比。

---

## 5. 已完成的实验与关键数字

### 5.1 I1 本地证据，VL-RewardBench 100（远端完成）

同 100 道题、同一批候选和顺序、本地 4B thinking judge：

| 条件 | 正确数/100 |
|---|---:|
| 无证据 baseline | 52 |
| 全量证据 unfiltered | 60 |
| attention top-k | 60 |
| 等数量随机 random matched | 57 |
| 审计后 logprob top-k | 57 |

- 全量证据相对无证据：救回 11、伤害 3，净差 **+8pp**，按题配对 bootstrap 95% CI **[+1, +15]pp**；这是探索性正向信号，未证明可迁移。
- attention vs random：**+3pp**，CI **[−3, +9]pp**；logprob vs random：**0pp**，CI **[−5, +5]pp** → 没有稳定筛选优势。
- 历史 logprob 有 7 个空证据记录按同题 baseline 纠偏，其中 3 个预测变化；不覆盖原始记录。
- 这条实验的价值：提示“证据内容可能有用”，但“如何选证据”仍未被证明；下一步必须做三臂机制（关键事实 vs 同图真实但无关事实）来排除长度/额外文本/提示效应。

### 5.2 HY 证据，25 题（远端完成）

- 无证据 13/25；加 HY Q/A 13/25；救回 2、伤害 2；95% CI **[−16, +16]pp**。
- 模型 `Qwen3-VL-4B-Thinking`，greedy，思考/续写预算 1536/96；思考触顶分别 9/25 与 12/25。
- 使用已保存 HY 提取/盲读结果，没有请求 API；该批不是随机样本，不能断言 HY 无效，也不能和 100 题本地证据直接对比。

### 5.3 独立短答诊断（远端小样本）

- 371 条本地 feature、74 条 HY 参考，过滤后 47 条可用；只有 10 道题有同题正误对。
- 与 HY 参考的一致性排序：首答 token margin / 平均 logprob / attention selectivity / 图像 attention share 分别约 **0.86 / 0.76 / 0.63 / 0.55**。
- 固定 70% 预算仅在 12 道可完整评估的题上比较，实际保留率 64.7%；样本太小且 HY 参考不是人工金标，不能据此宣布某信号胜出。
- 不要把“正确性排序 AUROC”直接当成“下游证据效用”。

### 5.4 本地 4,427 短 QA 的已有 reader 信号结果

- 见 §4.1 的 `full_analysis_clean.json` 数字；现有结果基于 Thinking reader + `v3_concise_answer_constraint` prompt，**不是**新计划 no-thinking 协议；重跑 `i1_probe_collect.py` 时要注意 prompt/max_pixels 不同，不要跨协议直接对比。
- 新计划下的 no-think 4,427 probe 采集正在本机脚本中排队执行（见 §7）。

### 5.5 I2 旧四臂，VL-RewardBench 100（远端完成）

同一批 100 题、同题 A/B 顺序（50 道反序）、思考预算 1536：

| 条件 | 对题数/100 | 思考预算触顶/100 |
|---|---:|---:|
| `think` | 72 | 40 |
| `i2_toulmin_struct` | 71 | 51 |
| `i2_flat_ctrl` | 74 | 54 |
| `i2_shuffled_ctrl` | 74 | 57 |

- 六字段相对 `think`：救回 5、伤害 6，净差 −1pp，CI **[−8, +5]pp**。
- 六字段相对 flat：−3pp，CI **[−8, +2]pp**；相对 shuffled：−3pp，CI **[−10, +3]pp**。
- 结论：**不支持把六字段附件直接附给 Judge 有收益**；也不证明逐步推理核验或 Toulmin 理论无用，因为旧实现每候选最多抽 3 步，没有测首错覆盖和定位；flat 保留了步骤分组与字段顺序，主要消弱的只是显式标签。

### 5.6 I2 下一轮（尚未实现）

设计目标：在**两边最终答案都对、已有关键推理错误标注**的题上：

- 2×2 四臂：
  1. 原序步骤列表 vs 显式“前提–规则–结论”链接；
  2. 无独立核验 vs 同一条独立核验；
- 各臂固定原候选、原图、原文步骤、Judge 和预算；
- 核验不得包含 A/B、偏好提示或候选偏好信息；
- 先看关键错误定位，再看最终裁决救回/伤害；
- 分开分析“计算错误”与“非计算推理错误”；
- 原推理题池和首错标注**尚未随 Git 发布**，需要从别处恢复或自己新建复核标注。不要用旧六字段/扩四榜代替此实验。

### 5.7 I1 历史 pilot/smoke（仅链路，不足以结论）

- `i1_runs/smoke14/local4b_item_e2e_thinking.jsonl`：10 条 pairwise，baseline / v2_top2 / v3_top4 的 verdict 10/10 相同，均 4/10 正确；说明流程能跑，但不能说明证据有用。
- I2 10 条 probe：v5 `think` 8/10、`think_i2` 8/10，预测完全相同；v6 `think_i2` 7/10；仅 10 条，不能得出结论。
- 历史 `judge_runs/vlrb_think_i2_probe10_v2/v3/v4` 有旧 bug（parser/截断/旧 prompt），只做历史参考；当前以带 `think_budget_hit`、`toulmin_triples` 字段的输出为准。
- `i1_global_calibration.json` 是历史 I1 全局标准化文件；当前主实验明确不加载、不使用。

---

## 6. 代码与入口

主要目录：`/media/data6/xuejj/mllm-judge-insight/insight2_eval/`

- `direct_judge_eval.py`：四个 judge benchmark adapter；支持 `nothink`、`think`、`think_i2`、`i2_toulmin_struct`、`i2_flat_ctrl`、`i2_shuffled_ctrl`、其它 I2 变体；strict Answer parser；`--think-budget`、`--answer-max-new-tokens`、`--swap-half`、`--ids-file`、`--data-root`、`--device`。
- `i1_vlrb_pilot.py`：I1 pilot；`prepare`、`read`、`extract-local`、`hy-audit`、`replay`、`e2e`、`equal-budget`；`DEFAULT_MODEL` 指向 `/media/data6/xuejj/models/Qwen3-VL-4B-Thinking`，实际权重在 `/media/data6/xuejj/Qwen3-VL-4B-Thinking`，跑 `extract-local` 前需建软链或改常量。
- `i1_joint_eval.py`：四臂本地证据（baseline/unfiltered/attention_topk/random_matched）；`i1_logprob_arm.py` 追加 logprob_topk；`i1_probe_collect.py` 采集 reader signals/hidden；`i1_probe_eval.py` 训练 probe 评估（当前不需要跑）；`i1_signal_diagnostic.py` 用 HY 参考做诊断（当前无 HY）。
- `i1_tonight.py` / `run_i1_tonight.sh`：最新 I1 综合入口（需历史 `i1_joint100` 产物 + `reviewed_facts` + `excluded_pair_ids`；支持 `--dry-run` / `--report-only` / `--require-mechanism`）；`i1_tonight_analysis.py` 包含 `historical_joint` 配对 bootstrap。
- `i1_hy_evidence.py`、`i1_hy_judge_arm.py`：HY 证据生成/裁决（需 key；默认禁发请求）。
- `prepare_i1_benchmarks.py`：本地未跟踪辅助脚本，可把 pairwise benchmark 转成 I1 run-dir。
- `sample_judge_subset.py`：分层抽样；已有 `--mmrb2-configs`。
- `check_i2_probe.py`：检查 `think_i2` 的 triples/units/原始 response 是否进 prompt。
- `eval_toulmin_4b.py`、`analyze_toulmin_predictions.py`、`run_toulmin_full.sh`：Toulmin 1000 六字段补齐链路。
- `run_local_cuda_serial.sh`：本机串行运行脚本（见 §7）。
- `handoff-20261212-233009/`：更早的 pipeline/handoff 文档和脚本（含 I1/I2/I3 原始实现，供历史溯源）。

其他位置：

- 历史 `Mllm-as-a-judge/`、`MLLM-Judge-Insight/` 是旧项目包/实验目录；不要与当前 `mllm_as_a_judge` 新数据目录混淆。
- Git 远端：`xuefarmer/mllm_judge`（本地分支 main 在 `ef87836`）；HF 私有数据集 `xuezilong/mllm-judge-insight` 已上传 4,427 validation set 的 2,801 个文件（不含缓存）。不要把模型、图片和原始生成输出提交 Git。

---

## 7. 当前正在跑的本机重建（勿重复启动）

脚本：`run_local_cuda_serial.sh`（已建，物理 GPU 0/2 串行轮换，每次只跑一个进程，16GB 预算）。日志：`logs/local_pipeline/master.log`、`logs/local_pipeline/*.log`。

截至交接检查时：

- `i1_01_prepare`：完成，`i1_runs/i1_joint100_rebuild/samples.jsonl`（100 条 VLRB）。
- `i1_02_extract_local`：完成，`local4b_extractions.jsonl` 100 行（V2 no-thinking）。
- `i1_03_probe_manifest`：完成，`joint_probe_manifest.jsonl`。
- `i1_04_probe_collect`：完成，`joint_probe/probe_features.jsonl` 344 个 probe。
- `i1_05_joint_judge`：正在运行（已看到 1/100 日志，当前 `i1_joint_judgments.jsonl` 6 行；预计 400 次 thinking 裁决，数小时）。
- 后续自动依次：
  1. `i1_06_logprob_arm`
  2. I1 `historical_joint` 汇总 `judge_runs/i1_local/joint_summary.json`
  3. 4,427 短 QA no-think probe 采集（按数据集分 4 个任务，约 4–8 小时）
  4. 旧 I2 四臂复测 `judge_runs/vlrb_i2_struct100_repro.jsonl`（可设 `SKIP_I2_REPRO=1` 跳过）
  5. 若 `data/i1_tonight_reviewed_facts.jsonl` 与 `data/excluded_pair_ids.txt` 存在，再跑 I1 三臂机制；否则跳过并记录。

**下一个 AI 注意事项**：

- 先看 `grep -E 'START|DONE|FAILED|SKIP' logs/local_pipeline/master.log` 和 `wc -l` 各输出文件，不要重复启动；
- `i1_probe_collect.py` / `i1_joint_eval.py` 会按已存在 `sample_id` 断点续跑；如果改配置（max_pixels/model/prompt）会因 config 不一致报错，必须换新的 run-dir；
- 本机重建结果与远端历史 `i1_joint100` 可能样本/设置不完全一致，不能混报；如果三者一致才可作近似复现；
- 三臂机制不会自动生成，`reviewed_facts` 缺失时脚本会跳过，不会伪造。

---

## 8. 下一步优先级（给下一个 AI）

1. **先盯完正在跑的本机重建**，拿到：
   - I1 VLRB100 的 `baseline / unfiltered / attention_topk / random_matched / logprob_topk` 配对结果和 95% CI；
   - 4,427 短 QA 新 no-think 信号的按数据集/等权 AUROC 与 risk–coverage（`i1_runs/shortqa_probe/summary.json`）。
2. **不要把旧 I2 四臂当新结果**；如果跑完只是在本地复核旧的 negative/null result。
3. **真正推进论文主线的两块机制实验**：
   - I1：在本机 MMRB2 reasoning 1,000 对中筛选“两边最终答案都对”，建立新的 `reviewed_facts`（独立复核 key_fact / irrelevant_fact）+ `excluded_pair_ids`，跑三臂 `key_fact - irrelevant_fact`；
   - I2：构建“两边最终答案都对 + 首错标注”的题池，实现 2×2 原序/显式链接 × 无核验/独立核验；或先用 `insight2_toulmin_1000` 做步骤级代理验证链接格式是否有用。
4. **I3** 需要接入四 benchmark 消融（`Ours / -I1 / -I2 / -I3`）；目前只有原始脚本 `insight3_checklist.py`，未接主实验。
5. 后续如果要训练（probe/selector/adapter/魔改），必须先证明 training-free 信号和机制方向成立；训练必须 image-disjoint train/val/test，使用独立标注或 gold，不要把测试题或已被审计的测试样本用于训练/选阈值。

---

## 9. 容易踩的坑（务必保留）

- **Think 预算/解析**：前几版 Judge 在 1024/1536 token 触顶后没有 `Answer:`，旧代码会从 thinking 文本里回退抽取字母，造成假准确率；现在必须 strict `Answer:` 解析、记录 `think_budget_hit`、触顶强制 `</think>\n\nAnswer:`、统计 unparsed/truncated。
- **配对统计**：同一道题的正反序不是独立样本；按题聚合后用 item-level paired bootstrap 95% CI。不要只报两个顺序中“最好”的一个。
- **证据控制**：证据要有相同 wrapper、控制文本长度、随机/无关对照；HY 输出、同模型自生成事实不能当独立复核/人工金标；不能把 HY 25 题和本地 100 题混比。
- **阈值**：当前不做跨数据集绝对阈值，不做 per-benchmark/per-question-type 阈值；如果将来要二值 gate，只能是单独冻结的全局/风险–覆盖方案，并报告校准来源与 held-out 泛化。
- **数据**：MMRB2 只做 reasoning；不擅自过滤行/组；不要把旧的 8B-Instruct / MLX 流程和新的 4B-Thinking 流程混为一谈；不要提交图片/原始输出/隐状态/密钥。
- **协议版本**：V2/V3 extraction、M1/M2 prompt、`think_i2` 的 `v2..v6` 输出不兼容；比较实验时固定同一 prompt、image max_pixels、dtype、think budget、answer budget 和 parser。
- **HY**：当前 key 不可用（401）；默认不发 HY 请求；不要把 `hy_json` 端点或 key 写进公开文件。
