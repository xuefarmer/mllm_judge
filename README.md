---
license: other
viewer: false
---

> **I1 新服务器请先读 [START_HERE.md](START_HERE.md)。** 下方是历史材料，旧启动命令和实验目标已更新。

# MLLM-as-a-Judge + Insight 实验打包

文件（两个包解到同一目录即可，路径互不重叠）：

- `judge_insight_package_20261201.tar.gz`（2.4G）：主包，内容见下方清单
- `judge_insight_supplement_20261201.tar.gz`（349M）：补充包——机制层逐题注意力张量 `results/formal/mech/replay_judge/`、`replay_gen/`（analyze_mech.py / build_mech_page.py 需要），开发集与 Agent 实验图片 `data/case_pool_images/`、`data/agent_pool_images/`、`results/agent_self_crops/`
- 校验值：`checksums.sha256`

```bash
sha256sum -c checksums.sha256
tar -xzf judge_insight_package_20261201.tar.gz
tar -xzf judge_insight_supplement_20261201.tar.gz
```

包内含第三方基准数据（MLLM-as-a-Judge、MMRB2、Multimodal-RewardBench），请遵守各自许可，仓库保持私有。

```
judge_insight_package_20261201
================================
解包后有两个顶层目录，与本机 /Users/junexue/ 下的相对路径一致：
脚本里写死的 /Users/junexue/... 在服务器上需要替换成解包位置。

一、Mllm-as-a-judge/  —— 数据
  MLLM-as-a-Judge 基准
    Benchmark/            原始 pair / score / batch（jsonl）
    Benchmark_clean_v2/   清洗后的当前版本（含 README、隔离清单、指标）
    clean_v2_root/        符号链接，指向 Benchmark_clean_v2 + image，评测脚本以它为根目录
    image/                4118 张题图
    Hard & HQ/、raw_data/、analysis/、scripts/eval_hyjev.py
    hyjev_eval/results/   正式评测结果：wemm_jev_full、wemm_jev_n100、wemm_jev_adapted_n100
  MMRB2/reasoning/        Insight 实验用到的 MMRB2 子集（parquet）
  Multimodal-RewardBench/ Insight 实验用到的 MathVista 子集来源（parquet）

二、MLLM-Judge-Insight/  —— 自生成 + 自评裁判实验
  HANDOVER.md             交接文档
  formal/                 冻结协议 v1 及修订 1–5、FREEZE 哈希、deviations.jsonl 变更记录
  scripts/                全部脚本（formal/ 为正式实验，formal/mech/ 为机制与后续实验）
  data/formal/            正式题池 547 题、图片、灰图、开发集 uid
  data/*.jsonl            开发 / 案例题池（只作开发集，不进正式数字）
  results/formal/         正式生成与裁判记录（gen / judge / *_with_supp / judge_tasks）、
                          mech/（机制分析汇总、人工复核区段、因果屏蔽结果）、
                          followup/（E1 先验结果）、readout/dryrun_report.json
  results/formal/explore_20261130/   六题探索试验、同图换数字试验（报告、原始输出、脚本）
  results/*.jsonl 等      早期开发集结果（只作开发集）
  annotation/             人工 / 预标标签与可视化页面
  server_bundle/followup_v1/  服务器任务包：批一（E1/E2/E3）的完整提示与图片，run_followup_hf.py 直接可跑

三、刻意不包含
  模型权重 models/（16G，本地为 MLX 格式；服务器请用 HF 的 Qwen/Qwen3-VL-8B-Instruct）
  本地虚拟环境 env/、archive/、临时文件与 __pycache__
  MLLM-as-a-Judge 的 *_data.tsv（图片 base64 重复存储，与 Benchmark + image 内容相同）、Benchmark_clean_v1（已被 v2 取代）
  MMRB2 的 edit / t2i / interleaved（实验未用）
  hyjev 冒烟与探针运行、开发集图片目录
  （机制层注意力张量与开发集图片已移入补充包）
  预标备份、冒烟备份、本地中止的部分读数、运行日志
```

---

# 当前项目复现说明（代码、数据、探针）

> 说明：上面的 2026-12-01 打包说明保留。当前实验状态与下一轮决策以[远程续跑](#2026-12-16-远程续跑)为准；更早的环境、输出与计划保留作历史参考。

## 2026-12-16 远程续跑

本轮结论见 [`EXPERIMENT_PLAN.md`](EXPERIMENT_PLAN.md#最新远程交接2026-12-16-晚)。I1 的本地证据对照、25 题 HY 对照与 I2 的旧四臂均已完成。I1 不用校准集；I2 的下一轮推理关系 × 核验对照尚未上线。

**I1：** 通过有权限的方式迁移本地 I1 产物，不要把模型、图片、含题目或回答正文的原始输出、隐状态或凭据提交到 Git。运行入口读 `i1_joint100/` 的 `samples.jsonl`（及其引用的图片）、`local4b_extractions.jsonl`、`i1_joint_judgments.jsonl`、`i1_joint_judgments_logprob.jsonl`、`joint_probe/probe_features.jsonl`，可选 `joint_probe/` 下的 hidden 文件、`hy_evidence.jsonl` 和 `hy_probe_labels.jsonl`。可用 `--i2-results` 指向另行迁移的 I2 四臂原始输出，或直接读本文链接的汇总。若要精确续跑既有未完成的任务，还需迁移该任务的 `plan.json` 和 `judgments.jsonl`，并保持脚本、配置及冻结模型路径不变；环境或模型路径变化时使用新的输出目录。

```bash
bash insight2_eval/run_i1_tonight.sh \
  --run-dir /path/to/i1_joint100 \
  --vlrb-parquet /path/to/data/VL-RewardBench/data/test-00000-of-00001.parquet \
  --model /path/to/Qwen3-VL-4B-Thinking --device npu:2 --dry-run
```

预检通过后去掉 `--dry-run` 启动；只汇总可改成 `--report-only`。用 `--out-dir` 指定输出，默认 `judge_runs/i1_tonight/`；报告是 `report.json`。NPU 使用匹配版本的 `torch_npu` 与 Ascend 驱动，若系统未加入驱动库目录，按机器配置补 `LD_LIBRARY_PATH`；CUDA 可用 `--device cuda:0`。默认不发 HY 请求；只有显式传 `--refresh-hy-evidence N` 或 `--refresh-hy-labels N` 才尝试补采，密钥仅通过 `HY4_API_KEY` 环境变量提供。使用一键入口处理历史缓存问题，不用旧的独立 HY Judge 臂汇总代替审计报告。

I1 三臂机制实验另需 `--mmrb2-reasoning`（原始 parquet）、`--reviewed-facts`（独立复核的关键与无关事实）、`--excluded-pair-ids`（已见题清单）。加 `--require-mechanism` 使数据未齐时直接停止，不把 HY 诊断当作机制实验。复核文件格式见 `--help`。

**I2：** `judge_runs/vlrb_i2_struct100_manifest.jsonl` 是旧四臂的公开基准 ID 题单，不含题目正文和图片。`direct_judge_eval.py --help` 支持 `--ids-file`、`--data-root`、`--model`、`--device`，以及 `--modes think,i2_toulmin_struct,i2_flat_ctrl,i2_shuffled_ctrl`。复测旧设置：`--benchmark vlrb --think-budget 1536 --swap-half`，用新的 `--output`。下一轮首错定位仍需另行恢复推理题池和既有首错标注。

## 环境

- Python：`/media/data2/xuejj/anaconda3/envs/qwen3/bin/python`
  - transformers 4.57.6，torch 2.6.0+cu124
- 模型：`/media/data6/xuejj/Qwen3-VL-4B-Thinking`（HF / ModelScope 权重，不在仓库中）
- 单卡显存按 16GB 预算；脚本用 `--gpu` 指定卡号。
- 运行前如在别的机器：修改 `insight2_eval/direct_judge_eval.py` 里的
  `DATA_ROOT = Path("/media/data6/xuejj/mllm_as_a_judge/data")`
  或建立同名目录/软链接。

## 仓库内容

- `insight2_eval/`：当前评测脚本
  - `direct_judge_eval.py`：四个 judge benchmark 的 direct judge（`nothink` / `think` / `think_i2`）
  - `sample_judge_subset.py`：按题型/来源分层抽样，生成 `judge_runs/subset_v0.jsonl`
  - `check_i2_probe.py`：检查 `think_i2` 探针的 triples / units / 原始 response 是否正确进入 prompt
  - `eval_toulmin_4b.py`、`analyze_toulmin_predictions.py`、`run_toulmin_full.sh`：Toulmin 1000 六字段补齐
  - `i1_global_calibration.json`：历史 I1 全局校准文件；当前主实验不用 I1，可不加载
- `judge_runs/`：当前分层子集 manifest 和 `vlrb` 探针输出/历史输出
- `handoff-20261212-233009/`：handoff 脚本与说明（含 2026-12-12 的 pipeline 代码）
- `insight2_toulmin_1000/delivery_en_1000/`：`full.jsonl`、`blind.jsonl`、`six_field_4b.jsonl` 等 JSONL；图片目录不入库
- `MLLM-Judge-Insight/scripts/`、`Mllm-as-a-judge/scripts/`：已有 insight/评测脚本（对应第三方数据仍不入库）

## Benchmark 数据准备（不在 Git 中）

`direct_judge_eval.py` 默认从：

```text
/media/data6/xuejj/mllm_as_a_judge/data/
```

读取以下四个 benchmark：

| benchmark | 本地文件 | 规模 | 说明 |
|---|---|---:|---|
| MLLM-as-a-Judge | `MLLM-as-a-Judge/Benchmark/{pair,score,batch}.jsonl` + `MLLM-as-a-Judge/image/` | pair 7,756；score 5,719；batch 1,469 | pair 标签含 `A/B/C/None`；score 为 1–5；batch 为 `human` 排序串（如 `CDAB`） |
| VL-RewardBench | `VL-RewardBench/data/test-00000-of-00001.parquet` | 1,247 | 单图 pairwise，`human_ranking`；项目页 https://vl-rewardbench.github.io |
| MMRB2 | `MMRB2/{edit,interleaved,reasoning,t2i}/test-*.parquet` | 每个 config 1,000 | 多图/interleaved；图片已嵌入 parquet；论文 https://arxiv.org/abs/2512.16899 ，代码 https://github.com/facebookresearch/MMRB2 |
| Multi-Crit | `Multi-Crit/files/multi-crit-{openEnded,reasoning}-flatten.jsonl` + `images.zip` | open_ended 1,000；reasoning 425 | 脚本直接读 `images.zip` 中的 `image_path`；带 `criterion` 和 pairwise `preference` |

第三方 benchmark 数据遵守各自许可；仓库不重新分发数据和图片，建议保持私有。

### 分层抽样背景

`sample_judge_subset.py` 默认生成 `judge_runs/subset_v0.jsonl`（1,600 条）：

| 数据集/任务 | 抽样数 | 分层 |
|---|---:|---|
| VL-RewardBench | 300 | `query_source` 合并类别 |
| MLLM-as-a-Judge pair | 300 | `original_dataset` top-10 + other |
| MLLM-as-a-Judge score | 200 | 同上 |
| MLLM-as-a-Judge batch | 100 | 同上 |
| MMRB2 | 400 | 4 个 config 各 100，config 内按 `prompt_source` |
| Multi-Crit | 300 | open_ended 200 + reasoning 100，按 `criterion` |

复现抽样：

```bash
cd /media/data6/xuejj/mllm-judge-insight/insight2_eval
PY=/media/data2/xuejj/anaconda3/envs/qwen3/bin/python
$PY sample_judge_subset.py --out ../judge_runs/subset_v0.jsonl --seed 42
```

## 当前主实验配置

当前只跑三种配置（不含 no-think 之外的 I1）：

```text
nothink    : forced </think>，直接 judge
think      : 正常 think judge，受 --think-budget 控制
think_i2   : I2 两步（per-response triples -> Q/R/B，no-think）+ 最终 judge（看原始 response + 六字段）
```

I2 当前实现（`direct_judge_eval.py`）：

1. 每个 Response 单独提取最多 **3 个最重要**的 Toulmin triples（D/W/C），no-think JSON；
2. 每个 Response 单独填 Qualifier/Rebuttal/Backing，no-think JSON；
3. 最终 judge 的输入包含：Question/Image、**原始 Response A/B 全文**、每个 Response 的六字段 units；
4. 只有最终 judge 开 think，受 `--think-budget` 和 `--answer-max-new-tokens` 控制；
   如果 think 到预算仍无显式 `Answer:`，会追加 `</think>\n\nAnswer:` 强制收尾，并记录 `think_budget_hit`。

运行探针示例（`vlrb_smoke10.jsonl` 是分层抽出的 10 条 VLRB）：

```bash
cd /media/data6/xuejj/mllm-judge-insight/insight2_eval
PY=/media/data2/xuejj/anaconda3/envs/qwen3/bin/python

$PY direct_judge_eval.py \
  --benchmark vlrb \
  --modes nothink,think,think_i2 \
  --gpu 6 \
  --max-new-tokens 1024 \
  --think-budget 1024 \
  --answer-max-new-tokens 96 \
  --nothink-max-new-tokens 96 \
  --ids-file ../judge_runs/vlrb_smoke10.jsonl \
  --output ../judge_runs/vlrb_modes3.jsonl
```

只跑 `think_i2` 探针并检查：

```bash
$PY direct_judge_eval.py --benchmark vlrb --modes think_i2 --gpu 6 \
  --max-new-tokens 1024 --think-budget 1024 --answer-max-new-tokens 96 \
  --ids-file ../judge_runs/vlrb_smoke10.jsonl \
  --output ../judge_runs/vlrb_think_i2_probe10.jsonl

$PY check_i2_probe.py --pred ../judge_runs/vlrb_think_i2_probe10.jsonl
```

探针输出中重点字段：

- `toulmin_triples`：step1 提取/重写出的 A/B 三元组（最多 3）；
- `toulmin`：step2 填好的 A/B 六字段 units；
- `i2_triples_count`、`i2_units_count`；
- `i2_original_in_prompt`、`i2_prompt_chars`；
- `think_budget_hit`、`n_gen_tokens`、`truncated`；
- `pred` / `gold` / `correct`。

## Toulmin 1000 数据

- 数据文件：`insight2_toulmin_1000/delivery_en_1000/full.jsonl`（1,000 条）、`blind.jsonl`
- 图片未入库，需要时从本地原始 zip `Insight2_最终英文版_1000条.zip` 解压到
  `insight2_toulmin_1000/delivery_en_1000/images/`
- 六字段补齐：

```bash
cd /media/data6/xuejj/mllm-judge-insight/insight2_eval
bash run_toulmin_full.sh          # 默认 JSON_ONLY=1，no-think 填三字段
# 或
$PY eval_toulmin_4b.py --data ../insight2_toulmin_1000/delivery_en_1000/full.jsonl \
  --model /media/data6/xuejj/Qwen3-VL-4B-Thinking --gpu 6 \
  --output ../insight2_toulmin_1000/delivery_en_1000/six_field_4b.jsonl

$PY analyze_toulmin_predictions.py \
  --pred ../insight2_toulmin_1000/delivery_en_1000/six_field_4b.jsonl
```

## I1 验证集（不随本仓库提交）

此前 4,427 条短问答验证集位于：

```text
/media/data6/xuejj/mllm_as_a_judge/validation/set/manifest.jsonl
/media/data6/xuejj/mllm_as_a_judge/validation/set/images/
```

由 `mllm_as_a_judge` 侧的 `scripts/reader_signals/` 与 `scripts/build_validation/` 生成/使用：
CountBench 488、CV-Bench 1,197、DocVQA 1,746、DAQUAR 996。当前主实验不使用 I1，
`direct_judge_eval.py` 的 `think_i1` / `think_i1i2` 仅保留为历史模式，主实验只跑
`nothink` / `think` / `think_i2`。

## 历史输出提示

`judge_runs/` 下的 `vlrb_think_i2_probe10_v2.jsonl`、`v3`、`v4` 包含历史版本输出：

- `v2` 的 `pred=None` 是旧 `Answer:` 收尾 bug；
- `v3` 只有 1 条有效 seed 记录；
- `v4` 是旧 prompt / 500-char caps / 4 units 的历史探针；
- `v5` 为后续版本，请以带 `think_budget_hit` 和最新 `toulmin_triples` 字段的输出为准。

---

# 明天实验计划（2026-12-16 更新）

详细背景见 `EXPERIMENT_PLAN.md`，这里只列明天优先要跑的实验和决策点。

## Insight 2：先跑 judge 主实验

### 1. 10 条 matched smoke

同一批 10 条 VLRB，跑：

```text
think
think_i2
```

当前 `think_i2` 设置：每 response 最多 3 个 Toulmin triples、no-think 填 Q/R/B、最终 judge 看原始 Response A/B + 六字段、think budget 1024。检查 `parse_fail`、`truncated`、`think_budget_hit`、`think` vs `think_i2` 的 flip。

### 2. 四个 benchmark 的 task adapter smoke

每种任务先跑 5–10 条：

- MLLM pair / score / batch
- VL-RewardBench
- MMRB2 **reasoning only**
- Multi-Crit open / reasoning

重点检查 score 的 1–5 parser、batch 的排序 parser、MMRB2 多图、Multi-Crit criterion、以及 `toulmin_triples` / `toulmin` / `i2_original_in_prompt`。

### 3. 四 benchmark 中等规模对比

adapter 全部通过后，跑 `think` vs `think_i2`，每个任务约 100 条，同一批 items、同一 prompt、同一 budget。统计 accuracy、flip、rescued/harmed、`think_budget_hit`、`i2_units_count`。如果 100+ 条没有稳定提升，先调整 I2 输入，不要直接扩全量。

## Insight 1：做线性 probe 决策实验

`item-e2e` 的 top-k/evidence selection 是 I1 给 judge 选证据的实验，不是 probe 实验，明天先不跑。

### 4. 构建 probe 数据

用 5,027 条短 QA（4,427 validation + 600 fresh holdout）：

- reader no-think 短答；
- exact/F1 对 gold，得到 `y=1/0`；
- 保存 `first_answer_top2_margin`、`answer_mean_logprob`、`prefill_selectivity`、`prefill_image_share`；
- 提取最后一个 pre-answer token 的 hidden state，层 12–24；
- 记录/排除 abstain、truncated；
- 先 100 条 pilot 验证 hidden state 提取和内存，再跑全量。

### 5. 对比是否值得训练 linear probe

在 image-disjoint train/val/test 上比较：

1. `logits_only`
2. `attention_only`
3. `logits + attention` 逻辑回归
4. `linear probe(hidden state)`（Brier loss）
5. `linear probe(hidden) + logits/attention`
6. `question_only hidden` vs `question+image hidden` 对照

指标：AUROC、ECE/Brier、risk–coverage、leave-one-dataset-out。

决策点：

- probe 只在训练域好、跨数据集不涨：不训练 probe；
- probe 在 held-out 明显超过 logits-only / attention-only：才进入正式训练；
- 否则 I1 只保留 continuous score / risk–coverage，不设硬阈值。

## 明天明确不做

- 不跑 `scope100` 的 top-k evidence 实验；
- 不按题型/benchmark 分别定阈值；
- 不用 HY4 API（当前没有 key）：probe 标签用短 QA gold，judge 标签用 benchmark gold；
- MMRB2 只做 reasoning，不做 edit / interleaved / t2i。

## 明天结束要回答

1. Insight 2：`think_i2` 相比 `think` 在四 benchmark 上是否有稳定 flip/提升？
2. Insight 1：linear probe 是否值得训练，还是 logits/attention 的连续信号已经够用？
