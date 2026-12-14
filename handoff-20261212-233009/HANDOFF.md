# MLLM-Judge-Insight 实验交接

**当前阶段：只诊断 I1 的视觉核验链路。先离线查看已有记录，再按需单题回放；不启动训练、不批量跑四个榜。** 交接包只含文档、脚本和空密钥配置模板，不含模型、数据、人工标注、历史输出或真实 `.env`。数据和模型在服务器单独准备。

## 1. 研究问题与当前证据

I1 针对多模态 Judge 漏判视觉幻觉：对每个候选回答独立抽取中性视觉问句；盲读模型只看原图和问句，不看候选回答或参考答案；核验器比较候选原句与盲读事实；最终 Judge 看到原问题、图、原回答和核验记录，自行决定 A/B。I2 是逐步推理核验（Toulmin 与计算器），I3 是由题面生成的最小要求清单；现阶段保留入口但不混入 I1 实验。

要分开回答三个问题：**关键事实能否独立读对 → 读对后能否检出真实矛盾 → 有真实矛盾时 Judge 是否改变且改善最终判决。** 中间证据可信不等于最终净收益；这里验证的是流程的作用，不把注意力或相关性当成模型内部因果证明。

### 已有实验记录（未纳入打包）

| 记录 | 已确认内容 | 不能推出什么 |
|---|---|---|
| `results/pipeline/validate_insights_local8b.json` | 本地 Qwen3-VL-8B-Instruct MLX 8-bit；seed=0，原计划 I1/I2 各 12 题，中途停止。I1 两侧均完成 12 题；按脚本原句 token 重叠启发式，10/12 覆盖首错，3/12 生成首错记录。I2 两侧都完成 5 题，另有 1 题仅完成错侧；5 个完整样本中，5 个定位到首错，2 个在该步报告问题。 | 验证脚本没有调用最终 A/B Judge；不能把记录数当成真实视觉正确数或救回数。 |
| `results/pipeline/insight1_neutral_qa_view.txt` | 可读版，逐问展示原句、问句、盲读、置信度和矛盾标签。 | 仅是历史轨迹，不是新跑或独立标注。 |
| `results/pipeline/insight1_threshold_calibration.json` | 历史标定输出；代码记录 `qwen3-vl-plus` 阈值 `-0.038`，在该次可用标注样本中保留约 80.3% 的正确读数、拒绝约 44.4% 的错误读数。 | 不可迁移到新服务器后端、不同量化、不同 prompt 或不同模型。 |

重点样例：`vlrb_mathverse_3794/Q1` 原句称 y° 出现三次，盲读“两次”，被 `missing_confidence` 拦截；Q4 把错误方程写进问句，说明问题存在前提泄漏。`vlrb_mathverse_2634` 有中性问题但盲读跟错回答一起选了第四象限，说明只修置信度不会修复视觉能力。`vlrb_mathverse_3749-2` 报出了 16 vs 10 cm 的矛盾，但最终判决未验证。`Music_1` 可作为漏问关键对象（选项 A）的例子。以上样例是开发诊断材料，不是独立测试集。

## 2. 服务器需要单独准备的数据

下面路径均相对于解包根目录。已有项目标注、筛选结果和历史轨迹并不包含在公开 benchmark 里；只下载官方数据不会得到相同题池。如需精确复现，请由有权限的人员单独恢复这些文件并记录数据版本或校验值。

| 用途 | 数据与位置 | 当前用法 |
|---|---|---|
| I1 开发题池 | `data/insight2_vlrb/pool.jsonl`，152 条项目内筛选的 VL-RewardBench 偏好对；与最终标注联查，其中 98 条为 `perception` | 先回放一题；随后才按错误类型分层选小开发集。每题两个候选都看，偏好侧 `gold` 不自动等于每个细节正确。 |
| 首错标注 | `data/insight2_vlrb/error_annotations.jsonl`，214 条，含 `uid/error_type/first_error/diagnosis` | 抽问覆盖和首错定位；不要把诊断文本喂给自动实验。`borderline/output_slip` 单列或预先排除。 |
| 图像 | `data/insight2_vlrb/images/` 下的原图；含 `mathverse_614.png`（视觉探针）、`mathverse_3794.png` | 保留图像次序、裁剪前原图及关联路径。`--dry` 会检查文件存在。缺探针时旧代码只会告警并跳过，不能当成通过。 |
| I1 已保存的盲读 | `results/pipeline/validate_insights_local8b.json` | 单题回放必需（也接受 `run_pipeline.py` 输出格式）。若没恢复，不要把重新盲读说成同一次历史回放。 |
| I1 阈值标定 | `results/formal/auto_questions_20/visual_answer_gold/annotations.json` 和它引用的原图（原项目主要在 `data/formal/images/`）；20 道题的问答级人工参考 | `items[].images` 和 `items[].entries`，条目含 `question/status/gold_answer/acceptable_answers/numeric_tolerance`。标定脚本会调用模型给答案贴标签，最终定阈值前人工复核。 |
| I2/I3 后续开发 | `data/insight2_vlrb/reasoning_pool.jsonl`（63 道）；`reasoning_probe4.json`、`reasoning_all63.json`、`random_math30_seed42.json`、`random_math30_holdout_seed42.json`、`reasoning_baseline_hard.json` | 先保留以备后续。文件名叫 holdout 不代表它未被看过；hard manifest 是基于模型输赢筛选的诊断集，不用于报告无偏榜单分数。 |

题池 JSONL 运行时至少需要 `uid`、`prompt_text`、`image_paths`（按原输入顺序排列）、`gold_response`、`other_wrong_response`；另建议保留 `benchmark/sub_source/orig_id/image_sha1` 以查重。manifest 是 `{"items":[{"uid":"vlrb_mathverse_3794"}]}` 这种 JSON，UID 必须来自所选 pool；不要传错成 `reasoning_pool.jsonl`。路径优先保存成 `data/...` 相对根目录的形式；当前客户端也能在旧绝对路径不存在时，把旧项目的 `MLLM-Judge-Insight/data/...` 映射到新根目录同一子路径。不覆盖源数据，不自动猜测任意外部绝对路径。

### 后续四个基准（不在当前调参阶段运行）

| 正式基准 | 取数入口 | 采用口径与待适配项 |
|---|---|---|
| [VL-RewardBench](https://vl-rewardbench.github.io/) | [HF `MMInstruction/VL-RewardBench`](https://huggingface.co/datasets/MMInstruction/VL-RewardBench)；本地原始 parquet 快照路径 `data/vl_rewardbench/data/test-00000-of-00001.parquet`，数据卡的 `test` 为 1,247 条 | 报 Overall、Macro 以及 General/Hallucination/Reasoning。统一官方脚本、样本版本、顺序聚合和失败处理。当前 152 题不是全量。 |
| [MLLM-as-a-Judge](https://mllm-judge.github.io/) | [官方代码](https://github.com/Dongping-Chen/MLLM-Judge)，从项目页取官方数据 | 先做 pairwise；目前的两候选 parser 只接受 `[[A]]/[[B]]`，要报含 tie 必须接入官方平局协议；做全 benchmark 还要独立实现评分 Pearson 和批量排序归一化编辑距离。 |
| [MMRB2](https://arxiv.org/abs/2512.16899) | [Meta 官方仓库](https://github.com/facebookresearch/MMRB2)；不是 MMRB1 | 优先 Reasoning。文本回答子集与全量推理分开，前者是现有文本候选流程最直接的适用范围。全量需要保留候选自身图片和图文交错顺序；现有流程只有共享题图，不能直接宣称支持全量。官方双顺序分别与人类标注匹配计分，不等于只统计两个顺序都对。 |
| [Multi-Crit](https://multi-crit.github.io/) | [官方代码和数据入口](https://github.com/tyxiong23/Multi-Crit) | 需要每个官方准则单独判断、保留冲突；不能把整体 A/B 复制到所有准则。两 split 分别报 PAcc、CMR、TOS 和准则准确率。 |

**分割约束：** 12 个历史样例及其同源/同图对即为已见开发数据。新开发集以题目原始 ID、来源和图像哈希分组去重，含自然错判、基线原本判对、不同视觉属性与不可回答问句；校准、开发和最终评估分开。开发样例源于公开 VL-RewardBench 测试部分；最终可按官方完整集透明报告可比成绩，同时单报排除已见样例及同源组后的结果，并记录重合数。不能把完整集或事后决定的子集称为严格未见测试。正式测试不得用于选 prompt、阈值、微调触发条件或模型。

## 3. 模型和运行环境

| 角色 | 首选 | 用法 |
|---|---|---|
| 抽问、盲读、矛盾核验、最终 Judge | [Qwen/Qwen3-VL-8B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct) | 第一轮用同一个 8B Instruct 模型；不是 Thinking。Linux/NVIDIA 可独立部署到支持视觉及 OpenAI 兼容接口的 vLLM，优先 BF16；锁定模型 revision、推理引擎版本、精度、图片处理配置。现有编排只有一个 `--model`，各阶段不同模型需另做适配。 |
| 历史对照 | `Qwen3-VL-8B-Instruct-mlx-8bit` | 仅对应原 Apple Silicon/MLX 历史结果；BF16/vLLM 是新实验，不当成精确重跑。`run_pipeline.sh` 含本地 `.venv-mlx` 和模型路径，不用于 Linux 初次启动。 |
| 可选诊断参考 | `qwen3-vl-plus` 或人工读图 | API 只做有明确目的的对照，不默认替换主模型。人工事实只用于 oracle，不计入方法准确率。不要用 `qwen-flash` 作为未经视觉验收的默认值。 |
| 近期专用对手 | [DeltaRubric-8B](https://arxiv.org/abs/2605.09269)、[Perception-Judge-Qwen3-8B](https://huggingface.co/sjpark5800/Perception-Judge-Qwen3-8B)、[MJ1](https://huggingface.co/haizelabs/mj1) | DeltaRubric 是同基座动态 checklist，先引用原文或单独标「提示级复刻」；Perception-Judge 先在 MLLM-as-a-Judge 统一复测，8B 不照搬 4B 分数；MJ1 对应 MMRB2，30B 总参/3B 激活，属不限规模组。 |

客户端建议 Python 3.10+，主流水线及回放只用标准库；数据重建的历史脚本 `mine_extra.py` 需要 `pyarrow`。vLLM、CUDA/PyTorch 或 MLX 是独立服务端依赖，不随包分发；按服务器的 GPU 驱动和软件镜像安装并记录实际版本。最低接口验收：`/v1/chat/completions` 支持图片 `image_url`、`response_format.type=json_schema`、`logprobs=true/top_logprobs=1`，并能返回与盲读内容匹配的 `choices[0].logprobs.content` 字节序列。视觉探针通过只说明确实能看图，不代表支持结构化输出和 logprobs。

在已安装 vLLM 的服务器上，以下是可选服务启动示例（可使用本地已下载权重目录替换模型 ID；先查具体版本的参数）。

```bash
vllm serve Qwen/Qwen3-VL-8B-Instruct \
  --served-model-name Qwen3-VL-8B-Instruct \
  --dtype bfloat16 --host 127.0.0.1 --port 8081
```

从解包根目录运行客户端：

```bash
export PYTHONPATH=scripts/pipeline:scripts/insight2
export PIPELINE_IMAGE_MODE=base64
export MODEL=Qwen3-VL-8B-Instruct
export ENDPOINT=http://127.0.0.1:8081/v1/chat/completions
```

`PIPELINE_IMAGE_MODE=base64` 适合 HTTP 服务（即使没有 API key）；`path` 仅用于同文件系统且接受路径的后端；`auto` 为兼容旧行为，有认证 key 时用 base64。使用远程 API 时自行设置密钥；客户端优先读 `DASHSCOPE_API_KEY`，其次 `OPENAI_API_KEY`。调用不同服务时避免同时设置两个 key，也不要把凭据或私有样本发给不受信的 endpoint。`--endpoint` 传完整 `/chat/completions` 路径；`DASHSCOPE_BASE_URL` / `OPENAI_BASE_URL` 则只给到 `/v1`。DashScope 专用 wrapper `scripts/pipeline/run_pipeline_api.sh` 要求 `DASHSCOPE_API_KEY`、`MANIFEST`、`OUT`；默认 I1、1 题、1 item worker。Linux 本地服务用 Python 入口，不用这个 wrapper。

## 4. 实验执行顺序及改什么

### A. 单题回放：先绕开已知断点排查下游，不改生产过滤策略

以下预览不会调用模型、不会生成文件。需单独恢复第 2 节的池、轨迹和该题原图。

```bash
python3 -B scripts/pipeline/replay_insight1_case.py \
  --pool data/insight2_vlrb/pool.jsonl \
  --trace results/pipeline/validate_insights_local8b.json \
  --uid vlrb_mathverse_3794 --side wrong --qid Q1
```

先人工看图，确认事实和候选原句的对应。同意使用服务后，才执行下列命令。

```bash
python3 -B scripts/pipeline/replay_insight1_case.py \
  --pool data/insight2_vlrb/pool.jsonl \
  --trace results/pipeline/validate_insights_local8b.json \
  --uid vlrb_mathverse_3794 --side wrong --qid Q1 \
  --model "$MODEL" --endpoint "$ENDPOINT" --run \
  --out results/pipeline/replay_3794_v1.json
```

脚本只取这一条历史读数，先跑两个顺序的 baseline，再调一次矛盾核验。仅当结果为 `contradictory` 时给 Judge 添加该读数并重复同一顺序；不重新抽问/盲读，不改现有 gate，不会把同题 Q4 的泄漏证据附上。默认无 oracle，最多 5 次调用；可用 `--order gold_first` 只查一个顺序。若矛盾没报出，再新建结果文件，加 `--oracle-answer '标有 y° 的角出现了两次。'`（**必须已人工核实**），直接送入同样格式的证据，测试 Judge 是否采纳。两顺序有 oracle 最多 7 次。oracle 只验证这个问句与原句的冲突，应在阅图和原句后使用；不得输入偏好标签或「应该选谁」。若原 baseline 已判对，这题可看采纳或误伤，不能算救回。随后选一条基线原本判对的题作控制，保留 `gold`/`wrong` 两侧审计记录。

### B. 小开发集：一次只改一个因素

| 环节 | 当前实现（记录作基线） | 计划对照 / 检查点（尚未实施） |
|---|---|---|
| 抽问 | `extract_instruction_v2.py` 要求图上可判、开放式；I1 最多取最重要的 4 问，抽取不看图 | 先核对题目中的对象指代，过滤公式/计算/概念题；一问一事实、去掉候选给出的值、按结论重要性排序。对照原版与 stricter 版本，必要时用人工中性问句作为上限。记录首错覆盖与前提泄漏率，别为了覆盖堆问句。 |
| 盲读 | `BATCH_BLIND_PROMPT`，一批中文问句，同步使用所有题图；不把候选或金标发给 reader | 同图同问对照批量 vs 单问，优先比较图上数字、计数、颜色、空间关系；看图中哪些事实根本不可读。若试裁剪/局部定位，要单独记录兼顾原图、裁剪坐标与新增成本。 |
| 置信度 | 只对 JSON `answer` 对应 token 做均值；历史 MLX `-0.1`、API `-0.038`，未知模型代码回退 `-0.1`；显式弃答与缺置信度最终都拦截，但 trace 原因不同 | 旧 trace 只保存对齐状态，不含原始 token 字节；先做一次经确认的单题服务端响应抓取，检查 token bytes 与原始 UTF-8 文本，分开记录缺返回、对齐失败、答复截断和显式弃答。不要用假 0 或伪匹配补齐。开发集同时比较保留原门控、仅排除显式弃答的诊断对照、重新校准阈值。若分数不能区分对错，不把调阈值当成提升。 |
| 矛盾核验 | 同对象、同属性才比；`contradictory/consistent/undetermined`；当前 8-token 输出上限 | 对照自动读数与人工真值，保留 `undetermined`。特别审计一个不同但也错的读数，会不会被误计成有效冲突。若出现输出截断，先记录 `finish_reason` 再改预算。 |
| 最终 A/B | `run_pipeline.py` 固定 MRB pairwise prompt，添加记录；无记录复用 baseline；默认温度 0、Judge 上限 12000 token | 比较无证据、自动证据、人工真证据；有需要再比较固定 checklist 与 DeltaRubric 式动态 checklist。固定模型、候选顺序、图片和判决 prompt，对比预算相当的多次判断，不把多调用带来的收益归给设计。 |

顺序上先 A，后 B。保存每个条件的运行 ID、样本 manifest、图片/题池版本、prompt/模块版本、模型/精度/服务版本、条件、阈值、随机种子或采样配置、正反顺序结果及开始/结束状态。**在做小批实验前先确认样本清单，只做已选的开发样本。** `--item-workers 1` 控制跨样本并发，单题内部仍可能同时调用两侧或多条核验；要严格逐次调用用单题回放。

### C. 指标与进入训练的决策

- **阶段指标**：人工确认的首错覆盖率、问句前提泄漏率；盲读正确/部分正确/错误/弃答/缺失比例（分别记分母）；真实冲突检出率和误报率；最终 Judge 判决准确率以及原本判对侧被误伤情况。读错也产生矛盾时不能按真阳性计。先报告不确定和缺置信度的数，再谈筛选。
- **配对指标**：只在相同 UID × 顺序、两条件都完成的样本上计算 `fixed`（错→对）、`broken`（对→错）、净增益 `(fixed - broken) / N`。分开报告双向平均及两顺序都对比例、解析失败率、样本/调用数；如果服务返回 usage，再报输入/输出 token，并附延迟。当前回放和主流水线未完整聚合每阶段计费和延迟，不能拿缺报当作 0。正式做区间时按题聚类，不把两顺序当独立样本。
- **停止条件**：明显流程/记账问题有复核；关键设计有对照；能解释主要错例在哪一步。在开发集看不到稳定净收益，不因为正式分数不够就训练。正确证据到不了最终 Judge：先修流程。问句合理但仍读错：考虑读图核验监督。事实与冲突正确但 Judge 不采纳：考虑证据使用监督或针对性微调。若流程有净收益但成本/波动过高：可考虑蒸馏。任何训练用专门训练集、独立开发集；不直接使用正式测试或已审计测试样本作训练数据。

## 5. 可用脚本、运行命令及范围

| 入口 | 用途 / 注意事项 |
|---|---|
| `scripts/pipeline/replay_insight1_case.py` | 新增；默认只预览，`--run` 才调用。需明确指定一条 UID、side 和 qid；历史轨迹/输出不覆盖。 |
| `scripts/pipeline/run_pipeline.py` | 现有开发用 A/B 联合编排。`--insights none` 跑纯基线，`--insights 1` 跑 I1 和基线，`--insights 1,2,3` 以后才用；`--dry` 不连接服务。 |
| `scripts/pipeline/validate_insights.py` | 带首错标注的候选级检查，无最终 A/B；它每题会额外生成 I3 checklist，`--n-i1 1 --n-i2 0 --workers 1` 也含该调用，随机抽样，不适合定向回放。 |
| `scripts/pipeline/calibrate_insight1_threshold.py` | 读专用人工答案参考，调用模型读取并标注，扫描阈值；按至少保留 80% 正确读数选最严格阈值。只在接口通过且开发字段核实后运行。 |
| `scripts/pipeline/screen_baseline.py` | 基线筛选 hard set，可能整池调用；现阶段不运行。 |
| `scripts/pipeline/diagnose_ceiling.py` | 旧 I2 oracle/reference 脚本，可保留但不是本轮 I1 回放；默认 `oracle_noisy` 依赖历史正式结果 JSON。 |
| `scripts/insight2/{build_pool,screen,mine_extra,build_reasoning_set}.py` | 旧题池构建/筛选溯源脚本，不是新四榜 adapter。依赖源 parquet、工作表、筛选记录或人工复核批次；部分脚本会覆盖旧产物，必须在副本运行、先备份，默认不重建。 |
| `scripts/pipeline/package_handoff.sh` | 迁移白名单。含 I1–I3 必需的 Python import 链与哈希依赖，即便只开 I1 也不要手工拿掉 I2/I3 核心文件。`neutral_q_common.py` 在主入口仅作历史哈希依赖，不当成独立入口。 |

准备单题 manifest（恢复数据后，如同名已有文件请改名，勿覆盖），然后离线预检：

```bash
MANIFEST=data/insight2_vlrb/i1_smoke_3794.json
python3 -c 'import json,sys; open(sys.argv[1], "x", encoding="utf-8").write(json.dumps({"items": [{"uid": "vlrb_mathverse_3794"}]}) + "\n")' "$MANIFEST"
python3 -B scripts/pipeline/run_pipeline.py \
  --pool data/insight2_vlrb/pool.jsonl --manifest "$MANIFEST" --insights 1 --dry
```

仅在希望**重新跑该单题的完整 I1 流程**而不是回放时：

```bash
python3 -B scripts/pipeline/run_pipeline.py \
  --pool data/insight2_vlrb/pool.jsonl --manifest "$MANIFEST" \
  --insights 1 --limit 1 --item-workers 1 \
  --model "$MODEL" --endpoint "$ENDPOINT" \
  --out results/pipeline/i1_server_smoke_v1.json
```

最后一个命令会调用模型；它输出 JSON 和同名 `.txt`，其中 JSON 记录双侧 `candidates.*.insight1`、`judges.gold_first/wrong_first` 和模块摘要。相同 `--out` 会续跑，配置变动（含 endpoint/backend/图像模式）务必用新 `--out`；现有 meta 不完整覆盖这些服务差异。部分样本失败可能只在日志里出现，大表计分前要核对计划 UID、两组条件和两个顺序是否全齐，不能只看 `DONE` 或脚本汇总。`validate_insights` 续跑也不要复用旧 `--out` 来改变模型、seed 或样本数。

## 6. 正文对比计划（锁定方法后执行）

主表建议分成 **同底座**（8B 直接判、CoT、同预算投票、动态 checklist、Ours）、**总参低于 10B 的专用 Judge**、**不限规模 / API**；引用自报和统一复测要在表注中分开。列用 `VL-RewardBench Overall / Macro`、`MLLM-as-a-Judge Pair（含/不含 tie，未适配时只报已验证口径）`、`MMRB2 Reasoning（写清全量还是纯文本候选）`、`Multi-Crit PAcc（开放/可验证推理）`。无可比数据填横线，不计算四榜混合平均。

| 基准 | 关键参考 | 补充说明 |
|---|---|---|
| VL-RewardBench | [DeltaRubric-8B](https://arxiv.org/abs/2605.09269) 80.1 Overall / 73.5 Macro；[DT2IT-MRM-8B](https://arxiv.org/abs/2604.19544) 83.5 / 77.0；[You Only Judge Once](https://arxiv.org/abs/2604.10966) Molmo2-4B 82.2 Macro（仅该项）；[ARM-Thinker](https://arxiv.org/abs/2512.05111) 工具 Judge；Skywork-VL-Reward-7B 作为可选常用 RM | [Seen but Overruled](https://arxiv.org/abs/2612.03224) 做了 VL-RewardBench 外部迁移，作为相关工作与诊断参考，增量不是可直接填入的 Overall。 |
| MLLM-as-a-Judge | Perception-Judge-Qwen3-4B/8B、LLaVA-Critic-7B、Flex-VL-7B、GPT-4V（历史） | 若同时做打分及排序，增加 Perception-Judge-Flex-7B；4B 与 8B 不能共用数字。 |
| MMRB2 | 全量推理：MJ1 76.4、Gemini 3 Pro 79.5、GPT-5 70.2；纯文本候选：UnifiedReward 55.1、Qwen3-VL-32B 69.9、GPT-5 83.8（原论文受限子集） | 两列不能混；若只做 Reasoning 不报四任务平均，也不要把 DeltaRubric 的 MMRB1 报成 MMRB2。 |
| Multi-Crit | MiMo-VL-7B、R1-Reward-7B、o4-mini；有需要加 InternVL3.5-38B | 除 PAcc 外附 CMR/TOS、准则准确率；保留逐准则输出。 |

消融单列 `Ours / −I1 / −I2 / −I3`（三者接通后再做）。到目前为止，正式四榜 adapter、跨模型批量复测、I1 的默认算法修改及训练都没有在这次交接中实施。

## 7. 如何打包和迁移

从仓库根目录运行，输出文件名选一个不存在的：

```bash
bash scripts/pipeline/package_handoff.sh --list
bash scripts/pipeline/package_handoff.sh ./mllm-judge-insight-handoff.tar.gz
tar -tzf ./mllm-judge-insight-handoff.tar.gz
```

将压缩包带到服务器，解到新目录：

```bash
mkdir -p mllm-judge-insight
tar -xzf mllm-judge-insight-handoff.tar.gz -C mllm-judge-insight
cd mllm-judge-insight
export PYTHONPATH=scripts/pipeline:scripts/insight2
python3 -B scripts/pipeline/replay_insight1_case.py --help
python3 -B scripts/pipeline/run_pipeline.py --help
```

确认代码导入后，单独准备数据、图片、所需历史 JSON 和模型服务；如果只做 `3794`，不必先恢复整套 benchmark。用 `--dry` 和单题预览做离线验收，然后才决定是否跑单题联调。**不要**把 `.env`、`.venv-mlx`、`models/`、`data/`、`results/`、`.codebuddy/`、缓存或本地绝对路径软链接放进此代码包。历史轨迹含候选与人工标注，也作为数据单独处理。
