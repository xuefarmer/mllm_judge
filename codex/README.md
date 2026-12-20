> **I1 新服务器请先读 [START_HERE.md](../START_HERE.md)。** 下方是历史材料，旧启动命令和实验目标已更新。

# I1: 独立视觉核验与幻觉拦截

本目录定义一条可证伪的 I1 实验线。中心假设是：**从候选回答提出的视觉断言，经候选盲化的图像核验并按事实级可靠性筛选后，能比等量但无关的图像事实更有效地帮助最终 Judge 识别错误回答。**

这里区分三个问题，避免把 reader 准确率、信号排序和最终 Judge 效果混成一个结论：

1. `提取`：中性问题是否忠实表达候选里的客观视觉断言？
2. `核验/门控`：只看图的 reader 是否答对；置信信号能否在相同覆盖率下优先保留正确事实？
3. `裁决`：这些事实是否改变最终选择，并且 key fact 是否优于同图真但不相关的事实？

## 样本策略：机制深描 + 广度验证

VLRB100 适合作为**工具链/标注协议 pilot**，不能代表完整研究证据，也不应单独承载论文主结论。要同时做到“能观察机制”与“能说明泛化”，采用两层样本：

1. **均衡主评测（固定 200 个 item）**：四个 benchmark 各 50 题：VL-RewardBench、MLLM-as-a-Judge pair、MMRB2 reasoning、Multi-Crit。每个 benchmark 内按原测试池分布随机抽样，不按是否有幻觉或 Judge 是否出错筛题；MMRB2 只取 reasoning。四个来源分别报结果，并给 benchmark 等权汇总。若某来源因数据/图片/标签问题不足 50，记录缺失原因，不从其他来源静默补齐。
2. **现象富集诊断集（另计，不混入主准确率）**：从更大的候选池寻找明确的图像实体/属性/OCR/数量/空间关系/动作等客观断言；覆盖断言真、断言假、视觉模糊、信息与偏好无关等情形。此集用于检验“提取→盲读→门控→拦截”每环节和案例分析，不能把富集比例当自然发生率，也不能拿它和 benchmark gold accuracy 混报。

每个 benchmark 同时报告：完整 200 题 roster 的结果、可审计视觉断言子集结果、断言类型切片及全部排除/无法复核数量。是否有可用视觉事实是结果字段，不能作为事后静默过滤条件。主要效果按题配对统计；跨 benchmark 总结用 benchmark 等权平均并附逐 benchmark 数字，避免来源差异被掩盖。

现有 `i1_joint100_rebuild` 是旧 VLRB100 的**开发材料**，且其 Judge 阶段不完整。它可用来调通 review schema 和脚本，不进入新主评测。先从 `i1_runs/scope100/`（已有 346 条跨来源 pairwise run-dir）及 `judge_runs/subset_i1_scope.jsonl` 的 ID 交叉核对，再从各原始 benchmark 的测试池补齐预注册 roster。不得把已有抽样 ID 错当完整 benchmark 覆盖，也不得重用已查看的开发题作为主测试题。

主裁决采用四臂（所有自然样本固定同一 roster；事实缺失/uncertain 仍记录，事实机制主效应另在满足预注册条件的可审计子集报告）：

| Arm | Judge 可见输入 | 识别的问题 |
|---|---|---|
| `baseline` | 原题、图、原始 A/B | 原始表现 |
| `key_fact` | baseline + 经独立核验且与胜负相关的事实 | 事实内容的效用 |
| `irrelevant_fact` | baseline + 同图真实但与候选优劣无关的事实 | 额外文字/视觉提醒控制 |
| `candidate_claim` | baseline + 候选原始断言，未核验 | 检查未经核验的候选叙述是否误导 Judge |

同一题各臂固定 wrapper、事实条数、长度尽量匹配、Judge checkpoint、生成预算和图像处理。每臂跑 A/B 正反顺序；按题先合并两个顺序，再做 item-level paired bootstrap。主效应 `key_fact - irrelevant_fact`；同时报 baseline 差、rescued/harmed、flip、strict Answer 解析失败、truncated、think budget hit。不能只报最有利的顺序。

**门控不设跨题阈值。** 先用人工标签绘制每个连续信号（首答 top-2 margin、平均 logprob、prefill selectivity）的 risk–coverage 曲线，并在相同覆盖率与随机选择比较。若要部署单题内排序，预先固定 within-item rank 规则并与同数量随机事实比较；不在测试集选阈值。confidence 的校准与下游裁决效用分别报告。

## 人工复核准则

- 复核者先看图片与中性问题，不看候选身份、gold preference、模型信号；标注盲读答案是否被图像支持。
- 随后看原始候选文本，标注问题是否忠实覆盖一个可观察断言、断言真值、是否能区分 A/B 的质量。
- 无法从图中确定、依赖外部常识、主观审美、图像缺失/损坏的事实记 `uncertain` 并保留在审计分母，不静默删除。
- `key_fact` 必须是视觉可验证且确实影响候选质量判断的事实；`irrelevant_fact` 必须同图可验证、和质量判断无关，长度尽量匹配，不能暗示 A/B 或偏好。
- 至少两位独立复核者；分歧交由第三位裁决。记录原始标签、裁决标签、理由和 reviewer ID。不能用同一个生成模型自证其输出。
- 冻结开发/试跑题与主分析题；开发题及其近重复图像 ID 不能进入主分析。写入 manifest hash。

## 目录里的脚本

- `make_review_queue.py`：只读现有 VLRB100 run-dir 和原 parquet，生成去掉 gold/偏好字段的事实复核队列、候选复核队列及 manifest。输出目录必须不存在，避免覆盖。
- `analyze_paired.py`：将每题每臂正反序先聚合，再输出准确率、配对差、救回/伤害、按题 bootstrap 区间；严格检查重复/缺失记录。输入只需脱敏后的裁决结果 JSONL。

原有推理组件可复用 `insight2_eval/i1_tonight.py` 中的机制验证逻辑，但其 schema/输入应先通过 `--help` 和只读 dry-run 核实；本目录脚本不启动模型，也不改写旧实验产物。Judge 执行仍串行使用 Qwen3-VL-4B-Thinking。

## 推荐执行门槛

1. VLRB100 只做开发和标注指南试标，不报告为最终主实验。
2. 从四个 benchmark 各抽 50 题并冻结 200 题 roster；完整 roster 要先跑基线和候选事实提取，形成每个 benchmark 的事实可用率与失败账本。
3. 双人复核并仲裁分层抽出的事实；记录每步总数、uncertain、排除原因、一致性。若人工复核预算有限，先对全部候选做轻量筛查，再对预先随机选定的事实做双人深标；避免只挑成功案例。
4. 用独立开发题验证 prompt/解析/正反序/续跑，再冻结配置和主对比；测试题上不调 prompt、阈值或样本规则。
5. 主实验只运行冻结 roster；每个 arm/顺序落一条追加式 JSONL，配置 hash 不匹配即停止。
6. 只有 key fact 优于 irrelevant fact、门控优于等覆盖随机、且自然分布验证不只靠富集子集时，才支持完整机制主张。若只有 key fact 对 baseline 有效，结论限于“外部视觉信息有用”；若候选 claim 有害而独立事实有效，才支持幻觉拦截解释。

## 当前阻塞

已有的 VLRB100 本地重建停在 `i1_05_joint_judge`，输出只有少数行；不能覆盖或把部分输出当完整结果。`reviewed_facts` 和可靠的旧题排除清单均缺失。先诊断旧阶段是否可安全续跑，并以新的目录名写新复核资产。MMRB2 reasoning 可作为后续外部验证集；它不是启动主实验的前置条件。
