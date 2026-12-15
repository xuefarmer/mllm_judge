# 实验思想与当前状态（2026-12-16）

## 1. 研究目标

当前工作分成两条线：

- **I1**：判断 judge / reader 的单次前向输出是否可信（confidence、prefill visual attention、hidden-state probe）。
- **I2**：把候选 response 转成 Toulmin 六字段（D/W/C + Qualifier/Rebuttal/Backing），作为下游 judge 的结构化输入。

最终主实验目标是在四个 judge benchmark 上比较：

- `nothink`：强制 `</think>`，直接 judge
- `think`：正常 think judge
- `think_i2`：think judge + I2 六字段
- 以及 I1 训练-free / 线性 probe 的对比（是否纳入主表由实验决定）

## 2. 数据集 scope

四个 judge benchmark：

| benchmark | 本地路径（相对 `mllm_as_a_judge/data/`） | 说明 |
|---|---|---|
| MLLM-as-a-Judge | `MLLM-as-a-Judge/Benchmark/{pair,score,batch}.jsonl` + `image/` | pair 7756、score 5719、batch 1469；pair 标签有 A/B/C/None |
| VL-RewardBench | `VL-RewardBench/data/test-00000-of-00001.parquet` | 1247，单图 pairwise |
| MMRB2 | `MMRB2/{edit,interleaved,reasoning,t2i}/test-*.parquet` | 每 config 1000 |
| Multi-Crit | `Multi-Crit/files/multi-crit-{openEnded,reasoning}-flatten.jsonl` + `images.zip` | open 1000、reasoning 425 |

**I1 scope**（文本事实可核验的 QA/推理任务）：

- 保留：VL-RewardBench、MLLM-as-a-Judge pair/score/batch、MMRB2 **reasoning only**、Multi-Crit；
- 不做：MMRB2 edit / interleaved / t2i，纯图像生成/编辑、美学/开放式审美判断。

已生成的 scope manifest：

- `judge_runs/subset_v0.jsonl`：1600 条分层子集（含 MMRB2 四个 config）
- `judge_runs/subset_i1_scope.jsonl`：1300 条，MMRB2 只保留 reasoning
- `judge_runs/subset_i1_scope_smoke.jsonl`：14 条 scope smoke
- `i1_runs/scope100/`：346 条 I1 pairwise run dir（VLRB 100、MLLM pair 46、MMRB2 reasoning 100、Multi-Crit 100；MLLM pair 有 54 条无 A/B gold 被跳过并记录）

短 QA / probe 数据（5,000 条量级）：

- `mllm_as_a_judge/validation/set/manifest.jsonl`：4,427 条短 VQA 验证集
- `mllm_as_a_judge/validation/set/fresh_holdout_manifest.jsonl`：600 条 fresh holdout
- 合计约 5,027 条独立短问题，用于 reader 正确性标签和 probe 训练/验证

## 3. 目前结论与已知问题

### I1 手工信号

- 4,427 验证集：equal-weight AUROC ≈ **0.599**；
- 高置信组 low vs high visual selectivity 错误率差 **6.4pp**（CI 3.7–9.2）；
- 但数据集异质：CountBench 3.9pp、CVBench 4.8pp、DAQUAR 22.0pp（high visual n=15）、DocVQA 2.9pp；
- 绝对 margin 阈值不能跨 benchmark：验证集全局阈值 conf=16.84，而 VLRB judge margin 只有 3.9–13.9；
- 统一 z-score 的 leave-one-dataset-out：CountBench/CVBench/DAQUAR 有正向，DocVQA 约 0；
- **不采用按题型/benchmark 分别定阈值**；如果设阈值，只能一个全局 calibration threshold，或直接报告 risk–coverage。

### I2 `think_i2`

- I2 实现：每个 response 先提取最多 3 个最重要的 Toulmin triples（no-think），再填 Q/R/B（no-think）；最终 judge 看原始 Response A/B 全文 + 六字段 units，只有最终 judge 开 think；
- 10 条 VLRB probe（v5，3 units / 1024 think）：8/10 正确；但 6/10 仍 hit 1024 budget；
- v6（prompt 收紧，120 words 约束）：7/10，hit 3/10；
- `think` baseline 同 10 条（v5）：8/10，与 `think_i2` **10/10 预测相同**、文本不同；
- 当前不能证明 I2 提升准确率；已知风险：
  - judge 可能把“Toulmin 分析写得好”误当成“该 response 好”；
  - 长 prompt 导致 think budget 被吃满，需记录 `think_budget_hit`；
  - I2 输出 schema：`toulmin` 为 A/B 六字段 units，`toulmin_triples` 为 A/B 三元组。

### I1 之前的 VL-RewardBench pilot（`i1_vlrb_pilot.py`）

- 原流程：
  - `prepare` / `read`：VL-RewardBench 原始问题 reader；输出 confidence / prefill selectivity；
  - `extract-local`：V2 / V3 prompt 从 Response A/B 提取中性疑问句；
  - `e2e`：reader 回答中性问题 → 生成 reader readings → judge 证据对比（baseline / unfiltered / logprob_gate / random_matched / attention_cascade …）；
  - `equal-budget`：比较 logprob / attention / fusion 选 evidence 的 top-k 效果。
- 该 pilot 已做过 attention vs logits 的筛选对比和 V2/V3 prompt 迭代；但运行输出不在仓库中。
- V2/V3 当前倾向：**后续 I1 先用 V2 top2**；V3 过于严格，20 个 response 里 7 个空抽取；V2 平均 3.65 问/response、0 空抽取。
- 没有 HY4 API key：`hy-audit` / `e2e_threshold` 不能依赖 HY4；`item-e2e` 使用 `--e2e-threshold` 固定全局值（当前 smoke 用 -0.1）。这只能用于链路验证，不能作为最终校准阈值。

## 4. 之前跑过的 I1 item-e2e 结果（说明）

`i1_runs/smoke14/local4b_item_e2e_thinking.jsonl`（10 条 pairwise）：

- baseline / v2_top2 / v3_top4 的 verdict **10/10 相同**，均 4/10 正确；
- judge 文本 9/10 有差异，但最终字母未变；
- V2 抽取平均 3.65 问/response、0 空；V3 平均 1.15 问/response、7/20 空；
- 当前 `item-e2e` 里还加了 `unfiltered / logits_topk / attention_topk / fusion_topk` 等 arm，但这是 **I1 对 judge 的证据筛选实验**，不是 probe 实验，不能用于判断是否训练线性 probe。

## 5. 当前真正要做的实验：线性 probe 决策实验

目标：判断**是否值得训练一个线性 probe** 来预测 reader 短答是否正确。

### 数据

- 5,027 条独立短 QA（4,427 validation + 600 fresh holdout）或 V2 中性问题；
- reader no-think 短答，用 exact/F1 对比 gold，得到 `y=1(正确)/0(错误)`；
- 输出 abstain/truncated 的样本单独标记，不混入 probe 训练；
- 严格 image-disjoint train / val / test，禁止同一图片跨 split。

### 特征对比

至少跑以下几组：

1. `logits_only`：`first_answer_top2_margin`、`answer_mean_logprob`
2. `attention_only`：`prefill_selectivity`、`prefill_image_share`
3. `logits + attention`：小逻辑回归（2–4 维）
4. `linear probe(hidden)`：最后一个 pre-answer token 的 residual stream（中间层 12–24 扫描）
5. `linear probe(hidden) + logits/attention`
6. 对照：`question_only` hidden state vs `question+image` hidden state，验证 probe 是否真的用到视觉信息

### 模型与损失

- 线性 probe（1 层 linear + sigmoid）；
- loss：Brier score 或 BCE（先两者都看，最终以校准指标决定）；
- 强 L2 / weight decay，避免 hidden dim 高维过拟合；
- 不训练 LLM，只训练 probe。

### 评估指标

- AUROC
- ECE / Brier
- risk–coverage 曲线
- leave-one-dataset-out / leave-one-benchmark-out
- 与 logits-only、attention-only、简单 fusion 的增量对比

### 决策门槛

- 只有当 held-out 上 probe 明显超过 logits-only / attention-only，并且 ECE/risk–coverage 改善，才引入线性 probe；
- 如果 probe 没有稳定增量，就放弃训练 probe，I1 只保留连续 score/risk–coverage 分析，或完全从主实验移除 I1。

## 6. 代码状态

- `insight2_eval/direct_judge_eval.py`
  - 四 benchmark adapter；
  - `--modes nothink,think,think_i2`；
  - strict parser、`--think-budget` / `--answer-max-new-tokens`、`think_budget_hit`；
  - `think_i2`：per-response 最多 3 个 Toulmin triples → Q/R/B（no-think）→ 最终 judge 看原始 response + 六字段；
  - I1 legacy modes 保留但主实验不用。
- `insight2_eval/i1_vlrb_pilot.py`
  - 原 I1 pilot；`extract-local` + `e2e` 流程；
  - 已补多图读取（MMRB2 reasoning）与 `item-e2e`；
  - `item-e2e` 目前是 I1 证据筛选实验，不是 probe 实验。
- `insight2_eval/prepare_i1_benchmarks.py`
  - 把四个 pairwise benchmark 转成 `i1_vlrb_pilot` 的 run_dir 格式。
- `insight2_eval/sample_judge_subset.py`
  - 分层抽样；`--mmrb2-configs` 可限定 MMRB2 config。
- `insight2_eval/check_i2_probe.py`
  - 检查 I2 triples/units/原始 response 是否进入 prompt。

## 7. 明天优先事项

1. **停掉/不跑** `scope100` 的 `item-e2e` top-k arm；它不是 probe 实验；
2. 先写 `probe` 数据采集脚本：
   - 读 5,027 条短 QA；
   - reader no-think 短答 + 记录 `first_answer_top2_margin`、`answer_mean_logprob`、`prefill_selectivity`；
   - 记录 hidden state（最后 pre-answer token，层 12–24）；
   - 保存 correctness 标签和 train/val/test 索引；
3. 训练/评估 `logits_only`、`attention_only`、`logits+attention`、`linear probe`、`probe+signals`；
4. 根据 held-out AUROC/ECE/risk–coverage 决定是否训练/引入 probe；
5. I2 侧继续在四个 benchmark 上做 V2 版比较，最终 judge budget 仍需盯 `think_budget_hit`；
6. 无 HY4 API：不要依赖 `hy-audit`/`ee2e_threshold`；使用 benchmark gold / 短 QA gold 的标签，阈值只能全局校准或 threshold-free。

## 8. 仍需注意

- 不要按题型/benchmark 分别设阈值；
- 不要把 I1 evidence 选择和 probe 实验混在一起；
- MMRB2 只做 reasoning；
- I2/MLLM 任务类型要覆盖 pair/score/batch，MMRB2 reasoning，Multi-Crit open/reasoning；
- 旧输出（v2–v6）只作历史记录，不要在不同 prompt/units 版本之间直接比较准确率。
