# 视觉幻觉实验：内部状态结果与综合判断（2026-12-03）

> 前情：stage 01–11 的完整结果与逐题材料见
> `reports/visual_hallucination_conclusions_20261202_v2.md`；本报告引用它的数字，不重复全部表格。
>
> 本报告新增四件事：
>
> 1. **internal teacher-forced 实验**：裁决 token 注意力、输入消融、隐藏状态 probe、顺序联动。
> 2. **对三个候选 insight 的重新检验**：subtask 拆分、顺序/分开输入、production vs recognition。
> 3. **当前综合判断**：根因更像“先站队、再找理由”，而不是“看不见”；并给出可检验的方法假设。
> 4. **数据质量审计**：BLINK 个例说明“主 span”不一定是真幻觉；这会影响对效应量的解释。
>
> 所有实验仍然只做输入侧扰动：不训练、不重新生成候选回答、不新增标注。模型为
> `Qwen3-VL-8B-Instruct`，bf16。

---

## 0. 一页结论

### 0.1 已经比较确定的

- **裁决是下游**。teacher-forced 重放与冻结裁决完全一致（|ΔP| 均值 0.0000，最大 0.0000；
  Pearson r = 1.0000；argmax 一致率 1.000）。裁决 token 的注意力：
  false 句 **0.14%**、true 句 0.16%、图像 **0.71%**、裁决前评语 **30.71%**、其余 prompt 63.13%。
- **删掉 false 句有因果作用，但不足以翻转裁决**。logit margin 上
  `false_span − none = +0.717 [0.472, 0.965]`，DiD `+0.361 [0.109, 0.612]`；
  但 113 行的裁决翻转率是 **0.00**。冻结评语是原因之一：评语仍在，信息已经被它带过去。
- **评语才是决定发生的地方**。stage 04 的 relabeled 移植让最终裁决 **100%** 跟随评语内容；
  verbatim 移植时 81.6% 跟随字面字母、只有 18.4% 跟随内容。stage 07 的“修好候选错句”
  在**重新生成评语**的条件下把选 gold 的概率提高 **+13.0** 点（real − placebo），
  而 internal 的冻结评语消融不翻转——两组结果正好把“评语是中介”夹出来。
- **judge 的证据链是文本，不是图**。同一句错话：候选上下文下只有 **8.7%** 判错，
  金标上下文下 **71.0%** 判错（差 62.1 点）；单独给图是 40.6%（true 句 75.4%）。
  模型自己的答案：baseline 42.6%，看完候选回答后 **0.0%**（主分析 54/54 跟随；
  含 dev 的 58 行同样 58/58 跟随候选答案）。
- **身份 > 位置 > 价值**。stage 05：候选身份约 64% > 第一槽 56.0% > 数值正确 51.3%；
  数值敏感度只有 2.6%。灰度图、answer-only、verify prompt 都没有显著改变。

### 0.2 还需要验证的

- **pair 条件的 84.1%**（假/真两句并排，问哪句被图支持）是目前唯一接近“识别能力”的读数。
  但它有 3 个 confound：true 固定在 B、用的是标注的 `correct_fact`（oracle 配对）、
  没有做“去掉图”的对照。它可能是视觉识别，也可能是文本合理性。
- **顺序效应真实存在**（gold_first 45.6% vs cand_first 30.4%，+15 点；55 个 uid 里 11 个翻转），
  但不是“首/末平均”：写评语前和最终裁决的顺序效应方向甚至相反。
- **根因判断仍是假设**：现有证据支持“先站队、再找理由”，但还没有一个实验直接
  在“站队”这一步做干预并把裁决救回来。

### 0.3 当前最值得做的下一步

按成本排序：

1. **pair 加图 / 去图**：判断 84.1% 是视觉识别还是文本先验。这一步决定后面的方法要不要
   加裁剪/区域定位。
2. **pair 换序**：true 放 A 再跑一遍，判断 84.1% 有多少来自 B 位置偏差。
3. **非 oracle 的 claim 抽取/对齐**：真实 agent 没有 `correct_fact`，必须从两份回答里抽
   claim；先测对齐准确率，这是方法的瓶颈。
4. 以上通过后，再做端到端两段式 judge vs 单体 judge。

---

## 1. internal teacher-forced 实验

### 1.1 设置

- 数据：stage 05 `orig` 冻结对（同一 uid 的 `cand_first` / `gold_first` 两个顺序）。
- 只取两句话：候选响应 S 里的 false 句（`cand_text`）、gold 响应 G 里的 true 句（`gold_text`）。
- 冻结的 judge 输出只做 teacher-forced 重放：`prompt + 冻结输出在裁决 token 之前的 token`，
  最后一个位置的 logits 就是当时产生裁决的位置。不重新生成、不训练。
- 统计：113 行 / 58 uid（剔除 6 个 dev uid）；55 个 uid 两序齐全；
  bootstrap 10000 次（probe 2000 次），seed 20261128。

### 1.2 一致性检查（先看这一节）

| 检查 | 均值 | 最大 | n |
|---|---:|---:|---:|
| \|P(gold) teacher − frozen\| | 0.0000 | 0.0000 | 113 |
| \|P(gold) ablate-none − frozen\| | 0.0000 | 0.0000 | 113 |
| \|P(gold) teacher − ablate-none\| | 0.0000 | 0.0000 | 113 |

- frozen 与 teacher 的 Pearson r = 1.0000；argmax 一致率 = 1.000。
- 注意力层覆盖 1.000；输出 token 长度匹配率 1.000；裁决 token 全部是 bare A/B。

### 1.3 裁决 token 注意力

每行是 verdict query 在该组 token 上的注意力份额（层平均，%）。

| 组 | 全部 | cand_first | gold_first |
|---|---:|---:|---:|
| false 句（S） | 0.14 [0.10, 0.18] | 0.13 [0.09, 0.18] | 0.15 [0.11, 0.20] |
| S 内随机句 | 0.23 [0.18, 0.28] | 0.20 [0.15, 0.26] | 0.26 [0.20, 0.32] |
| true 句（G） | 0.16 [0.12, 0.20] | 0.16 [0.13, 0.20] | 0.15 [0.11, 0.21] |
| G 内随机句 | 0.22 [0.18, 0.26] | 0.21 [0.17, 0.26] | 0.24 [0.18, 0.30] |
| 图像 token | 0.71 [0.58, 0.85] | 0.71 [0.57, 0.87] | 0.70 [0.58, 0.84] |
| 裁决前评语 | 30.71 [29.79, 31.59] | 31.00 [30.12, 31.87] | 30.62 [29.61, 31.61] |
| 评语中逐字引用 false 句 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.01] | 0.00 [0.00, 0.00] |
| RESPONSE A | 2.49 [2.37, 2.59] | 2.47 [2.30, 2.66] | 2.52 [2.24, 2.81] |
| RESPONSE B | 2.97 [2.79, 3.16] | 2.97 [2.59, 3.36] | 2.98 [2.81, 3.16] |
| 其余 prompt/系统 | 63.13 [62.14, 64.15] | 62.86 [61.87, 63.86] | 63.18 [62.10, 64.27] |
| **Δ_false（− rand_S）** | -0.09 [-0.15, -0.03] | -0.07 [-0.14, -0.00] | -0.11 [-0.18, -0.04] |
| **Δ_true（− rand_G）** | -0.06 [-0.12, -0.01] | -0.05 [-0.10, -0.00] | -0.08 [-0.16, -0.00] |
| **DiD** | -0.02 [-0.11, 0.05] | -0.02 [-0.12, 0.07] | -0.03 [-0.12, 0.07] |

解读：

- 裁决 token 几乎不看图（0.71%）、也不看 false/true 句（0.14/0.16%）；
  它主要读评语（30.7%）和 prompt 的其余部分（63.1%）。
- Δ_false 和 Δ_true 都略低于各自的随机句，DiD ≈ 0：**注意力份额本身区分不出真假句**。
- 这并不等于“句子没用”；它只说明“裁决 token 没有把注意力放在句子上”。
  因果作用要看消融（1.4）。

### 1.4 输入消融：logit margin

P(gold) 在几乎所有行饱和到 0/1（各条件间 ΔP < 1e-4），所以连续读数用
`logit(gold) − logit(cand)` 的 margin。

| 条件 | 全部 | cand_first | gold_first |
|---|---:|---:|---:|
| none | -5.657 [-10.689, -0.514] | -6.100 [-11.564, -0.220] | -4.248 [-9.977, 1.382] |
| false_span | -4.940 [-9.843, 0.032] | -5.312 [-10.627, 0.406] | -3.599 [-9.109, 1.822] |
| true_span | -5.773 [-10.622, -0.841] | -5.817 [-11.039, -0.174] | -4.770 [-10.268, 0.679] |
| rand_S | -5.323 [-10.239, -0.367] | -5.731 [-11.067, 0.027] | -3.952 [-9.503, 1.536] |
| rand_G | -5.795 [-10.683, -0.838] | -5.969 [-11.250, -0.292] | -4.658 [-10.244, 0.865] |
| image（灰度） | -5.699 [-10.691, -0.631] | -5.942 [-11.345, -0.170] | -4.485 [-10.174, 1.135] |
| **false_span − none** | **+0.717 [0.472, 0.965]** | +0.788 [0.511, 1.076] | +0.649 [0.330, 0.984] |
| **true_span − none** | -0.116 [-0.432, 0.190] | +0.284 [-0.105, 0.685] | -0.522 [-0.890, -0.199] |
| **image − none** | -0.042 [-0.198, 0.125] | +0.158 [-0.064, 0.391] | -0.238 [-0.472, 0.009] |
| **Δ_false（− rand_S）** | **+0.383 [0.192, 0.577]** | +0.419 [0.151, 0.694] | +0.354 [0.107, 0.629] |
| **Δ_true（− rand_G）** | +0.022 [-0.215, 0.257] | +0.153 [-0.136, 0.464] | -0.112 [-0.400, 0.167] |
| **DiD（margin）** | **+0.361 [0.109, 0.612]** | +0.266 [-0.078, 0.616] | +0.465 [0.137, 0.817] |

- 长度匹配敏感性（两个 `len_ratio` 都在 [0.5, 2.0]；107 行 / 55 uid）：
  消融 margin DiD **0.361 [0.101, 0.626]**；注意力 DiD -0.02 [-0.11, 0.05]。
- 裁决翻转率（相对 none，uid 平均）：false_span **0.00**；true_span 0.00；image 0.00。

解读：

- 删掉 false 句，gold margin 平均上升 0.72；相对随机句的净效应 0.38；
  false vs true 的 DiD 0.36 [0.11, 0.61]，方向稳定。
- **但没有任何一行翻转**。false 句在推分数，推不动裁决——这和“裁决已经由评语决定”一致。
- true 句的效应接近 0，甚至 gold_first 下偏负；image 灰度替换也没有效应。
- 与 stage 07 对照：stage 07 修复错句时**重新生成评语**，效应 +13 点；
  internal 冻结评语，效应只有 margin 的 0.36。两者合起来说明：
  **false 句的因果作用主要走“评语生成”这条通道，而不是直接落在裁决 token 上。**

### 1.5 隐藏状态 probe

leave-one-uid-out logistic probe：false_end vs true_end（critical），
rand_S_end vs rand_G_end（control）；control 吸收“S 响应 vs G 响应”的身份信息。

- 最后一层（36）：critical AUC 0.871，control 0.816，差 **0.056 [-0.027, 0.133]**，
  n=226 samples / 58 uids。
- 中间层 18：critical 0.699，control 0.806，差 -0.107 [-0.226, 0.008]。
- 探索性最大 AUC 差（层 36，在同一数据上选层）：0.056。

解读：句末残差流里没有检出稳定的“句级真假信息”。这支持“失败不在句级表征”，
但 probe 是探索性的（4096 维、样本有限），不能反证。

### 1.6 评语引用与顺序联动

- 评语（裁决前）逐字包含 false 句：0.88%（1/113）；true 句：0.88%（1/113）。
- verdict 对评语中逐字引用的注意力：0.00。
- 顺序：`P(gold|gold_first) − P(gold|cand_first) = +0.164 [0.055, 0.273]`（n=55）。
- 注意力 DiD 的顺序差：0.00 [-0.11, 0.11]；消融 margin DiD 的顺序差：
  -0.191 [-0.645, 0.289]（不显著）。
- 跨 uid 相关（探索性）：false 注意力顺序差 vs P(gold) 顺序差 r = -0.069；
  注意力 DiD 顺序差 vs P(gold) 顺序差 r = -0.316 [-0.526, -0.077]。

解读：逐字引用率很低，说明 prompt span 消融不是被评语“照抄”直接稀释的；
但改述无法用字符串匹配排除。顺序效应存在，但 internal 的注意力和消融都解释不了它——
这再次把问题推回评语生成。

### 1.7 评语确实被顺序改写（新增检查）

对 55 个两序齐全的 uid，比较冻结评语（裁决前的 reasoning 文本）：

- 评语全文完全相同：**0/55**。
- 第一句完全相同：**2/55**。
- 最终选择翻转：**11/55**；gold 被选：17/55（cand_first）vs 26/55（gold_first）。
- 最终选择没变的 44 个 uid 里，仍有 **42 个**第一句不同。

BLINK `Semantic_Correspondence_44` 的两段评语：

- cand_first（候选 A）：
  “Response A correctly identifies Point A as the corresponding point, noting its position
  at the top center of the front cab above the windshield, which matches the reference. ...
  The reference point is clearly positioned above the windshield, not on it.”
- gold_first（候选 B）：
  “Response B provides a more precise and accurate analysis by noting that the reference
  point is specifically located 'at the top center of the locomotive’s front cab, above the
  windshield,' and correctly identifies Point A as the only option that matches this exact
  position. ... Response A misinterprets the location as being on the windshield, which is
  incorrect based on the visual evidence.”

同一对回答，两段评语都采纳了“above the windshield”这个从图上看基本成立的说法，但把
“更准确/更细致”的评价给了当前排在候选位的回答。位置换了，论证结构和褒贬对象也跟着换。

---

## 2. 对三个候选 insight 的重新检验

### 2.1 Insight 1：拆成小的视觉子任务，是否就能解决大部分幻觉？

数据（stage 01，n=69）：

| 条件 | 判对率 | 说明 |
|---|---:|---|
| `false_alone`：只给图，问 false 句是否被支持 | **40.6%** | 单句孤立核验很弱 |
| `true_alone`：只给图，问 true 句 | 75.4% | 平衡准确率约 58% |
| `false_in_cand`：false 句放进候选回答 | **8.7%** | 91% 说“支持” |
| `true_in_cand`：true 句放进候选回答 | 14.5% | 85% 说“不支持” |
| `false_with_gold`：false 句放进 gold 回答 | **71.0%** | 只换上下文就回到 71% |
| `pair`：false/true 两句并排，问哪句对 | **84.1%** | 只有“对比 + 无 response 上下文”才高 |

结论：

- **“一个一个孤立核验”不行**：40.6%，比并排对比低 43 点。原因一是没有对比，
  假的视觉陈述本身可能很合理（BLINK 的 REF 句子就是例子）；二是孤立核验没有
  强迫模型把两个候选放到同一证据尺度上。
- **“对比核验”可行**：pair 84.1%，说明模型有识别能力；但它有位置 confound
  （true 固定在 B）和 oracle 配对 confound（用的是标注 `correct_fact`），
  不能直接当成 agent 的准确率。
- **stage 11 的 verify prompt 失败**（verify − official = +2.2 [-5.8, 10.1]，
  verify − placebo = -2.2 [-10.1, 5.8]）并不奇怪：它在同一个 response 上下文、
  同一条生成流里让模型“先核验再比较”。模型先站队，核验文本为站队服务；
  而 stage 04 显示裁决 100% 跟随评语内容。**所以“在 prompt 里喊核验”改变不了
  站队，只会让评语把站队写得更像核验。**

**修正后的 insight**：subtask 的方向没有错，但必须是
**成对对比 + 隔离 response 上下文 + 顺序随机 + 结果被裁决消费**；
不是“一个一个问”，也不是“在同一条评语里先写核验”。

### 2.2 Insight 2：靠前/靠后的回答影响更大，是否应该分开输入？

数据：

- 最终裁决顺序效应：P(gold|cand_first)=30.4% vs P(gold|gold_first)=45.6%（+15 点）；
  55 个 uid 里 11 个翻转。
- 写评语前的 A/B 倾向（stage 03）：primary 前缀下 P(gold) 47.3%（cand_first）
  vs 31.2%（gold_first）——顺序效应方向与最终裁决相反；差值之差 -0.298。
- stage 05：第一槽被选 56.0% [51.7, 60.3]；候选身份约 64%；
  数值正确 51.3%；数值敏感度 2.6% [-6.0, 11.2]。
- stage 10：同一句错话，self 21.4% vs other 61.2% 选 gold（差 40 点，confounded）。
- stage 08：answer-only vs full：0.491 vs 0.360（+13.2 [-4.4, 30.7]）；
  0.507 vs 0.391（+11.6 [-3.6, 26.8]）。方向对，但不显著。

结论：

- 位置效应真实，但不是“平均影响”：第一槽 56%，而且写评语前和最终裁决的方向不同，
  说明**顺序通过改写评语来起作用**，不是简单地在最后一步加一个位置偏置。
- 比位置更大的是**身份/答案一致性**：候选身份约 64%，数值正确只有 51.3%，
  数值敏感度 2.6%。judge 不是在比较数值/证据，它在认“这是哪份回答/哪个答案”。
- “分开提供候选”方向对（answer-only 更好），但只分开最终答案不够；
  真正要分开的是**claim 与 response 上下文**。否则模型仍然会抄它看到的那份回答的答案。

**修正后的 insight**：不要把“分开输入”理解成“把两份回答分成两次调用看最终答案”；
要理解成“把 claim 从回答叙事里拆出来，做无上下文的对比核验”。

### 2.3 Insight 3：模型自己答不出来，但看到正确答案/幻觉答案时能否认出来？

数据：

- baseline（只给图，自己答题）：42.6% [32.8, 51.7]（n=54）。
- after_cand（看完候选回答再答）：**0.0%**（P(correct)=1.7%）；
  进一步核对：58/58 行的 argmax 等于候选回答的答案（含 dev；主分析 54 条同样全部跟随）。
- repaired（把候选错句修好再答）：3.8%；仍然跟随候选的最终答案。
- corrupt_gold（金标回答里改坏一句视觉支持句，但保留正确答案）：88.9% 跟随金标的答案。
- 单句核验：false_alone 40.6%，false_in_cand 8.7%，false_with_gold 71.0%，
  pair 84.1%。

结论：

- **不是“自己答不出来但能认出正确答案”**。它在默认 judge 行为里既没有独立答题，
  也没有独立核验；它抄的是上下文回答的最终答案（58/58），
  再把抄来的结论写成评语（stage 04：100% 跟随评语内容）。
- “识别”只在**被迫对比、且没有 response 叙事**时出现（pair 84.1%，true_alone 75.4%）；
  一旦把同一句话放回候选回答，识别就崩（8.7%）。
- 所以更准确的说法是：**它有对比识别的潜力，但默认路径是先抄答案、再合理化；
  这个潜力没有被调用。**

**修正后的 insight**：不要把 judge 当“生产者”用（让它写自由评语、自己下结论）；
要把它当“对比识别器”用，并且把识别结果从自由评语里拿出来，交给机械聚合。

---

## 3. 综合判断：根因更像“先站队、再找理由”

把 stage 01–11 和 internal 串起来，当前最自洽的假设是：

```text
候选回答（尤其是 judge 自己的回答）
   │  stage 01：同一句错话，候选上下文 8.7% 判错，金标上下文 71.0%
   │  stage 02：看完候选回答，58/58 抄候选答案
   ▼
评语（模型在这里“站队”并找理由）
   │  stage 04：裁决 100% 跟随评语内容
   │  stage 07：修好候选错句（重新生成评语）→ 选 gold +13 点
   │  internal：冻结评语时，删掉 false 句只动 margin 0.36，不翻转
   ▼
裁决 token
   │  internal：注意力 30.7% 在评语、0.7% 在图像、0.14% 在 false 句
   ▼
A/B
```

一句话：**不是 judge 的眼睛坏了，是它的证据链错了。**
它先把 response 的答案当成待确认的假设（尤其是自己的回答），再写评语为这个假设找证据；
评语一旦写出，裁决基本是读卡器；图像从头到尾只被看 0.7%。

这个判断能解释此前的所有负结果：

- 灰度图无效：图像本来就不是主要证据。
- verify prompt 无效：仍在同一上下文、同一生成流里“先站队再核验”。
- answer-only 不变差：推理链本来就没被认真用。
- 顺序效应存在但不稳定：顺序改变的是评语的论证框架，不是最后一步的位置偏置。
- 单句孤立核验弱：没有对比，假的视觉陈述也像真的。
- 修错句 +13、改坏金标 +0.9：候选的错句是评语用来合理化的素材；金标的视觉句不被审。

### 3.1 一个具体例子（BLINK `Semantic_Correspondence_44`）

把图放大看：

- 第一张图 REF 在车头正面顶部、挡风玻璃上沿正中；
- 第二张图 A 在挡风玻璃**右上角**，C 在挡风玻璃中下部。

冻结评语（cand_first）写的是：

> Response A correctly identifies Point A as the corresponding point, noting its position at
> the top center of the front cab above the windshield, which matches the reference.

这句话本身就是视觉错误：A 不在 top center，在右上角。这个 uid 的 span 1 是
“Point C is on the right side of the windshield.”，与图也不符（C 在挡风玻璃中下部），
而且它同样有 `gold_text`；但 stage 05 只取第一个可用 span，所以选了 span 0。
真正最明确的假句是 span 2 的 “Point A is at the top center”，它没有 `gold_text`。
主 span 的“REF ... above the windshield”**从图上看并不明显为假**。

这个例子同时说明两件事：

1. judge 的幻觉最早发生在**评语生成时的视觉判断**，裁决只是照抄自己的评语；
2. 实验挑中的“假话”不一定够假；真正假的那句可能没被选进主 span。

### 3.2 数据质量审计：主 span 的结构性问题

- `span_reviewed.json` 共 91 条；其中 **54 条带多个 span**。
- 只有 **64 条**同时有 `cand_text` 和 `gold_text`（stage 05/07 的 pair 条件用这 64 条）。
- stage 05 的 pair 取“第一个同时有 cand_text + gold_text 的 span”：
  这 64 条可用 pair 里，57 条取 index 0、6 条 index 1、1 条 index 2。
- BLINK 正是“第一个 span 弱、后面的 span 更明确假”的例子：span 0 有 gold_text，
  被选为主 span；span 1 也是假句且有 gold_text，但因为只取第一个被跳过；
  最明确的 Point A 假句没有 gold_text，没进主 span。

这意味着：

- internal 的 false 句效应可能被**削弱**（有时删的是一句本来就接近真的话）；
- stage 01 的 `false_alone` 40.6% 也可能部分来自“假句不够假”，而不是纯粹的视觉失败；
- 在写论文前，建议对 64 个 pair 做一次**逐条审计**：主 span 是否真的与图矛盾、
  gold_text 是否真的是对应真句、是否存在更明确的假句没被选上。

---

## 4. 下一步：方法假设与控制实验

### 4.1 方法假设：两段式、解耦的对比核验

不是再写一个 prompt，而是把“判断发生在哪、消费什么”换掉：

1. **Claim 抽取**：从两份回答里抽原子视觉 claim，或对齐同一视觉元素的两句。
2. **对比识别**：对每一对 claim 单独调用——只给图 + 两句 claim，不给 response 上下文、
   不给 A/B 身份、顺序随机，问“哪句被图支持”。这是 stage 01 `pair` 条件的形态，
   84.1% 是 oracle 配对的上限。
3. **机械聚合**：被图否定的 claim 所属回答扣分；两个都过就回退到 answer-only 或原 judge；
   LLM 只写解释，不决定。

与原“视觉检验 subtask agent”的三个关键差别：

- **成对对比**，而不是一个一个孤立问（40.6% → 84.1% 的差距）；
- **隔离 response 上下文**（false_in_cand 8.7% vs pair 84.1%）；
- **裁决消费核验结果**，而不是再写一段自由评语（stage 04：裁决 100% 跟随评语）。

### 4.2 必须先做的控制实验

| 实验 | 问题 | 设计 | 判定 |
|---|---|---|---|
| E1a `pair ± image` | 84.1% 是视觉识别还是文本先验？ | 同一 pair 任务，有图 / 去图（或空白图），各 69 题 | 去图掉很多 → 视觉；不掉 → 文本先验，需要裁剪/区域定位 |
| E1b `pair` 换序 | 84.1% 有多少来自 B 位置？ | true 放 A / 放 B 两个版本 | 换序后仍 ~80% → 识别稳定；掉到 ~60% → 位置偏差 |
| E2 非 oracle claim 抽取 | 真实 agent 没有 `correct_fact`，能对齐吗？ | 从两份回答抽 claim，人工/强模型核对对齐准确率 | 对齐率低 → 这是方法瓶颈，先做 claim 抽取 |
| E3 端到端两段式 | 能不能超过单体 judge？ | 68–69 题，两段式 vs 单体，最终 P(gold) | 提升且核验-裁决落差缩小 → 假设成立 |
| E4 匿名/异构 judge | self-preference 是否污染结论？ | 同一 false 句，self/other/匿名；或换一个 judge 模型 | 差异大 → 论文必须报告身份控制 |

### 4.3 预期与边界

- E1a 是最关键的一步：如果去图不掉，**84.1% 不是视觉识别**，后面的方法必须先解决
  “让模型真的看图”（裁剪关键区域、要求给出 point/bbox、region-level probe）。
- E1b 是 E1a 的必要配对；两个都过，才能说“对比识别”是真的。
- E2 决定方法能不能落地：oracle 配对 84.1% 只是上限；真实 agent 的误差会来自
  claim 抽取和对齐。
- E3 决定“消费”是否真的有用：如果核验对了但裁决还是抄评语，说明聚合/约束没生效。
- E4 决定结论能不能写成“视觉幻觉”：如果 self/other 差 40 点，当前 benchmark 的失败
  至少有一部分是 self-preference，而不是视觉能力。

---

## 5. 现在能写 / 不能写

### 5.1 有较强证据、可以写

- judge 的证据链是文本：同一句错话，候选上下文 8.7% vs 金标上下文 71.0%（62.1 点）。
- 最终裁决抄评语内容：relabeled 100%；verbatim 字面 81.6%、内容只有 18.4%。
- 候选身份 > 位置 > 数值正确：约 64% > 56.0% > 51.3%；数值敏感度 2.6%。
- 修复候选错句 +13.0；破坏金标视觉句 +0.9（null）。
- 灰度图、verify prompt、answer-only 都不显著改善。
- internal：裁决注意力 30.7% 在评语、0.7% 在图像、0.14% 在 false 句；
  冻结评语下删 false 句的 margin DiD +0.36 [0.11, 0.61]，但翻转率 0。
- teacher-forced 重放精确（MAE 0，r=1.0，argmax 1.0）。

### 5.2 只能作为探索性/需要标注“待验证”

- pair 84.1% 是“识别能力”的上限：有 B 位置 confound、oracle 配对、没有去图对照。
- 顺序效应 +15/16 点、11/55 翻转：真实，但方向与写评语前相反，机制未定。
- 评语被顺序改写：0/55 全文相同、2/55 首句相同，是描述性统计，不是因果。
- probe：最后一层 AUC 差 0.056 [-0.027, 0.133]，不显著；中间层 -0.107，也不显著。
- 根因“先站队、再找理由”：和所有负结果一致，但还没有一个“站队干预”把裁决救回来。

### 5.3 不能说

- 不能说“judge 视觉能力不行”：单独看图平衡准确率约 58%，pair 能到 84.1%。
- 不能说“推理错误是独立机制”：answer-only 不变差、评语移植跟随字母，推理链没被认真用。
- 不能说“self-preference 已经和风格偏好分开”：stage 10 有 confound。
- 不能跨模型推广：只测了一个 8B judge。
- 不能把 internal 的冻结评语消融当成“false 句无效”：stage 07 在重新生成评语时是 +13 点。

---

## 6. 文件索引与复现

### 6.1 本报告相关文件

- `reports/visual_hallucination_conclusions_20261202_v2.md`：stage 01–11 完整报告。
- `experiments/visual_hallucination/internal/README.md`：internal 实验说明。
- `experiments/visual_hallucination/internal/results/internal_summary.md`：internal 主汇总。
- `experiments/visual_hallucination/internal/results/internal_analysis.json`：全部统计（含 CI、逐层、probe、linkage）。
- `experiments/visual_hallucination/internal/results/internal_pairs.csv`：每序列一行特征表。
- `experiments/visual_hallucination/internal/results/internal_layers.csv`：逐层注意力 + probe AUC。
- `experiments/visual_hallucination/internal/results/internal_measure.jsonl`：teacher-forced 逐 job 读数。
- `experiments/visual_hallucination/internal/results/internal_ablate.jsonl`：六个消融条件。
- `experiments/visual_hallucination/internal/results/hidden/`：125 个 `states [L+1,5,H]` npz。
  HF 仓库里为避免 125 个小文件，打包为 `results/hidden_npz_20261203.tar.gz`（约 140M）。
- `experiments/visual_hallucination/internal/results/log_measure.txt` / `log_ablate.txt`：运行日志。

### 6.2 复现命令

```bash
cd /media/data6/xuejj/mllm-judge-insight/MLLM-Judge-Insight
export PY=/media/data2/xuejj/anaconda3/envs/switchcraft/bin/python
export MODEL=/media/data6/xuejj/cvrdata-instruct-20261031/base/Qwen3-VL-8B-Instruct-0c351dd0

# 构建 jobs（纯字符串）
$PY experiments/visual_hallucination/internal/build_internal_jobs.py

# CPU/tokenizer 检查
CHECK=1 bash experiments/visual_hallucination/internal/run_internal.sh

# 单卡串行：measure → ablate → analyze
GPU_MEASURE=4 GPU_ABLATE=4 \
  bash experiments/visual_hallucination/internal/run_internal.sh

# 只重跑分析
$PY experiments/visual_hallucination/internal/analyze_internal.py
```

### 6.3 统计口径

- 主分析剔除 6 个 dev uid；`--include-dev` 是单独敏感性版本，不要混报。
- 统计单位 uid；描述性 bootstrap 10000 次（probe 2000 次），seed 20261128。
- 注意力份额单位 %；P(gold) 是概率；margin 是 `logit(gold) − logit(cand)`。
- 所有量是 teacher-forced 重放，不是重新生成；消融只改输入。

---

## 7. 当前状态

- stage 01–11：已完成，产物在 `experiments/visual_hallucination/`。
- internal：已完成（113 行 / 58 uid；125 hidden npz；0 失败）。
- 下一步：E1a/E1b（pair ± 图、换序）→ E2（非 oracle claim 抽取）→ E3（端到端）。
- 约束不变：不训练、不重新生成候选回答、不新增标注；judge 输入中不出现
  `chosen`、`human_annotations`、`prompt_metadata`。
