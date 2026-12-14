---
license: other
viewer: false
---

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
