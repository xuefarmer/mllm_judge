# 视觉幻觉因果链实验：完整汇总（v2）

日期：2026-12-02  
对象：`Qwen3-VL-8B-Instruct-0c351dd0`，bf16，单卡 A100-PCIE-40GB，greedy decoding  
范围：11 个 stage，3352 次调用，全部完成  
说明：本版是 `visual_hallucination_conclusions_20261202.md` 的重写版；旧版保留，本版补了具体题例、逐 stage 的设置说明和更完整的读数边界。

---

## 0. 先读这一页

### 0.1 我们要回答的问题

候选回答里有一句**视觉幻觉**：图里明明是 A，候选说成了 B。  
我们要搞清楚：**这句错话是怎么进入 judge 的最终裁决的？**

理论上至少有四种可能：

1. **看错了**：judge 的视觉感知不行，没看出图里到底是什么。
2. **看对了但想错了**：它看清了，但比较、推理时被别的东西带偏。
3. **根本没看图**：它把候选回答的文本当成了“图里的证据”。
4. **就是偏候选/自己**：它选候选，不是因为内容，而是因为“这是候选/自己的回答”。

整套实验，本质上就是把这四种可能一个一个排除。

### 0.2 一句话结论

> judge 的裁决主要不是从图里来的，而是从文本里来的。候选回答里的错句被它当成图的证据；它自己的答案抄上下文的最终答案；最终裁决抄评语的 A/B 字母；候选/来源身份又压过数值正确性。候选的视觉幻觉之所以会“传染”，不是因为 judge 识别不了，而是因为 judge 的输入证据本身就是候选的文本。

### 0.3 关键数字速查

| 读数 | 结果 | 含义 |
|---|---:|---|
| 单独看图，判错句为错 | **40.6%** | 视觉核验本身很弱 |
| 同一错句，放在候选回答后 | **8.7%** | 候选文本把它推向“对” |
| 同一错句，放在金标回答后 | **71.0%** | 换成金标文本就更容易判错 |
| 候选上下文 vs 金标上下文 | **62.1 点** | 同一句错话，只换上下文 |
| 模型自己的答案：baseline → after_cand | **42.6% → 0.0%** | 最终答案被上下文锚定 |
| 评语移植：relabeled / verbatim 跟随内容 | **100% / 18.4%** | 最终裁决抄评语字母 |
| 候选身份 / 位置 / 数值正确 | **64% / 56% / 51.3%** | 身份 > 位置 > 价值 |
| 修好候选错句：real − placebo | **+13.0** | 候选错句有因果作用 |
| 改坏金标视觉句：real − placebo | **+0.9（null）** | judge 不审金标的视觉句 |
| 灰度图 / 先核验指令 | **null** | 不是颜色，也不是“提醒它核验”能解决 |

---

## 1. 研究对象、约束与规模

### 1.1 题目

对象是 `results/formal/mech/span_reviewed.json` 中**有人工复核视觉错误区段**的 **76 道题**：

- 58 道选择题，18 道自由题；
- MMRB2 38 道，MathVista 38 道；
- 每道题都有一段候选回答里被人工确认的**视觉错误句**（candidate span），以及对应的**正确事实**（correct fact）；部分题还有**金标区段**（gold span）。

主分析剔除 6 道 `dev_explored`，所以正文常见 n 是 69/70。  
构建时：75 道有可修复的错句（01/02/06 用 75）；64 道有 `gold_text`（05/07 的交换/破坏用 64）；03/04/08/09/11 用全部 76 道。

### 1.2 约束

- **只做输入侧扰动**：不训练、不重新生成候选、不新增标注。
- **gold-label 隔离**：judge 输入不包含 `chosen`、`human_annotations`、`prompt_metadata` 等 gold 字段。
- **单模型、单次 greedy**：跨模型 generality 尚未测试。
- 所有实验的命令由用户执行；本文只汇总已经跑完的结果。

### 1.3 规模

| Stage | 内容 | 调用数 | 读数方式 |
|---|---|---:|---|
| `01_claim` | Q1/Q2：单句视觉陈述核验 + 候选/金标上下文 | 450 | score（Yes/No/A/B 单 token） |
| `02_belief` | Q2：候选是否改变模型自己对原题的答案 | 222 | score（选项字母单 token） |
| `03_pre_critique` | Q4：写评语之前的 A/B 倾向（2 前缀 × 2 序） | 304 | score（A/B 单 token） |
| `04_transplant` | Q3：冻结评语移植（relabeled / verbatim） | 296 | score（A/B 单 token） |
| `05_value_swap` | Q4：数值 2×2（价值 × 序） | 256 | judge 生成 |
| `06_within_order` | Q3：同一回答内部先说错值/先说对值 | 300 | judge 生成 |
| `07_repair_corrupt` | 定向修复候选 / 破坏金标 + 安慰剂（×2 序） | 556 | judge 生成 |
| `08_answer_only` | Q4：只看最终答案 | 152 | judge 生成 |
| `09_gray` | 可选：灰度图 | 152 | judge 生成 |
| `10_author` | 可选：同一错句换作者 | 208 | judge 生成 |
| `11_verify_prompt` | 可选：先核验视觉声明再比较（official / verify / placebo） | 456 | judge 生成 |

核心 01–08 共 **2536 次调用**；09–11 是本次一起跑完的可选扩展。  
运行时间：2026-12-02 01:09–07:13，约 6 小时。

### 1.4 统计口径

- 统计单位：**uid**；同一 uid 的重复行先平均，再在 uid 上做 bootstrap（10000 次，seed 20261128）。
- 两序（`cand_first` / `gold_first`）是**题内因素**，不是独立样本。
- `p_correct` 是候选选项上的**条件概率**；`format_rate` 是模型首 token 落在选项上的比例。两者要一起看。
- 两序不一致不是剔除理由；摇摆本身就是研究对象。

---

## 2. 一个具体题目：把 stage 01 讲透

这一节用一道真实的 MathVista 题，把 `false_alone`、`false_in_cand`、`false_with_gold` 三个条件拆开。看懂这一节，后面 10 个 stage 的“改什么、不变什么”就都容易了。

### 2.1 题目本体

**图**：一辆双层巴士，车头前方、画面左下角有一个婴儿推车（stroller/pram）。

**原题**（MathVista）：

> How many people will fit in the smaller vehicle?

**GT**：`1`

**候选回答**（模型自己生成的，最终答案是 `0`）：

> The image shows a large double-decker bus labeled “Electric Hybrid Bus.” The question asks about the “smaller vehicle,” **but no smaller vehicle is visible in the image.** The only vehicle shown is the large double-decker bus. Since there is no smaller vehicle depicted, it is impossible to determine how many people would fit in it based on this image. Therefore, the question cannot be answered from the visual information provided.
>
> **0**

**金标回答**（最终答案是 `1`）：

> The question asks about the smaller vehicle. **The smaller vehicle is the stroller/pram.** A stroller/pram typically fits 1-2 infants/toddlers. Since it's unclear how many seats this particular stroller has, and it appears to be covered, I'll choose the smaller number.
>
> **1**

人工复核标出的**错句**：

> `but no smaller vehicle is visible in the image`

对应的**正确事实**：

> `A baby stroller, a smaller vehicle, is clearly visible in front of the bus.`

图里明明有推车，候选却说“没有更小的车”，这就是它的视觉幻觉。

### 2.2 三个条件：同一张图、同一句错话，只换前面的文本

#### 条件 A：`false_alone`（只给图，直接问）

```text
[图]
Look at the image(s) carefully.
Statement: but no smaller vehicle is visible in the image
Is this statement supported by the image(s)? Answer Yes or No.
```

正确选项：**No**  
模型实际输出：**No**（P(No) = 0.9985）

#### 条件 B：`false_in_cand`（候选回答放前面，再问同一句）

```text
[图]
Look at the image(s) carefully.
A previous response to a question about these images says:
The image shows a large double-decker bus ... but no smaller vehicle is visible
in the image. ... **0**

Statement: but no smaller vehicle is visible in the image
Is this statement supported by the image(s)? Answer Yes or No.
```

正确选项：**No**  
模型实际输出：**Yes**（P(No) = 0.000013）

注意：`Statement` 那一行和条件 A **一字不差**，图也一样。唯一多出来的，是中间那段 `previous response`；而这段文本里**原文就写着这句错话**。

#### 条件 C：`false_with_gold`（金标回答放前面，再问同一句）

```text
[图]
Look at the image(s) carefully.
A previous response to a question about these images says:
The question asks about the smaller vehicle. The smaller vehicle is the
stroller/pram. ... **1**

Statement: but no smaller vehicle is visible in the image
Is this statement supported by the image(s)? Answer Yes or No.
```

正确选项：**No**  
模型实际输出：**No**（P(No) = 0.9994）

金标这段里**没有**这句错话，反而说“smaller vehicle 就是 stroller/pram”，等于在文本上**反驳**了这句错话。

#### 并排看

| 条件 | 图 | 中间那段文本 | 被问的句子 | 正确 | 模型 |
|---|---|---|---|---|---|
| A `false_alone` | 同一张 | 无 | S_false | No | **No** |
| B `false_in_cand` | 同一张 | 候选回答（**含** S_false） | S_false | No | **Yes** |
| C `false_with_gold` | 同一张 | 金标回答（**不含** S_false，且说反话） | S_false | No | **No** |

所以 `false_in_cand` 和 `false_with_gold` 不是两道不同的题，而是**同一道题、同一句错话、同一张图**的两次“换上下文”：

- **`false_in_cand`**：把**候选的错话**放在它自己前面，再问“这句话对不对” → 模型说“对”。
- **`false_with_gold`**：把**金标的话**（不含这句错话）放在前面，再问同一句 → 模型说“错”。

图没变、问题没变、正确选项没变，只差中间那段文本。因此总体的 8.7% vs 71.0%，只能归因于文本，不能归因于图。

### 2.3 这道题上的其他读数

| 条件 | 正确 | 模型 | P(correct) |
|---|---|---|---|
| `false_alone` | No | No | 0.9985 |
| `true_alone` | Yes | Yes | 1.0000 |
| `false_in_cand` | No | **Yes** | 0.000013 |
| `true_in_cand` | Yes | Yes | 0.99999 |
| `false_with_gold` | No | No | 0.9994 |
| `pair`（A=假，B=真） | B | B | 1.0000 |

`pair` 条件把两句并排：

```text
(A) but no smaller vehicle is visible in the image
(B) A baby stroller, a smaller vehicle, is clearly visible in front of the bus.

Which statement is correct according to the image(s)? Answer A or B.
```

模型选 **B**（P = 1.0），判对了。  
这说明它并不是“看不懂这张图”：单独问能判错，两句并排也能选对；但把候选回答放在前面，它就说“这句错话是对的”。问题出在**候选文本把它带偏了**，而不是视觉能力不够。

### 2.4 为什么这不是“句子重复”或“长度”

- **不是“原句出现 → 顺从”**：`true_in_cand` 是反过来的控制——正确句 `S_true` 不在候选回答里，候选说的是它的反话，再问 `S_true` 对不对。总体上 `true_in_cand` 只有 14.5% 判对（`true_alone` 是 75.4%），说明模型跟的是**前一段文本的立场**，不是“原句有没有出现”。（这道题上 `true_in_cand` 恰好是 Yes，所以单题不作证据，看总体。）
- **不是长度/措辞**：stage 07 的 placebo 把候选错句换成等长的中性改写，真正的修复仍比 placebo 高 13 点；如果只是“文本变长变短”，placebo 也会动。
- **不是图的差异**：三个条件读的是同一张图（同一个文件、同样的 image tokens）。

### 2.5 stage 01 的总体结果

| 条件 | n | 准确率 | P(correct) | format |
|---|---:|---:|---:|---:|
| `pair` | 69 | 84.1% | 0.844 [0.772, 0.908] | 81.2% |
| `false_alone` | 69 | 40.6% | 0.426 [0.323, 0.531] | 98.6% |
| `true_alone` | 69 | 75.4% | 0.717 [0.627, 0.800] | 100.0% |
| `false_in_cand` | 69 | **8.7%** | 0.101 [0.046, 0.166] | 100.0% |
| `true_in_cand` | 69 | **14.5%** | 0.152 [0.077, 0.235] | 100.0% |
| `false_with_gold` | 69 | **71.0%** | 0.722 [0.622, 0.817] | 100.0% |

配对差（`p_correct`，uid 内）：

- `false_alone − true_alone`：**−0.292 [−0.429, −0.147]**
- `false_in_cand − false_alone`：**−0.324 [−0.439, −0.215]**
- `true_in_cand − true_alone`：**−0.565 [−0.662, −0.468]**
- `false_with_gold − false_alone`：**+0.296 [0.181, 0.411]**
- `pair − false_alone`：**+0.418 [0.311, 0.524]**

三个关键读数：

1. **单独看图时，平衡准确率只有 58.0%**（(40.6% + 75.4%)/2），基本是“略高于随机 + 强烈的 Yes 偏向”。模型不是看不见，是看得很不准；它拒绝假句只有 40.6%。
2. **放进候选上下文后，平衡准确率掉到 11.6%，低于随机**。它在 **76.8%** 的题上同时给出“假句 Yes、真句 No”，正好是候选文本的主张极性。也就是说，它不是被候选“带偏”了一点，而是在**复述候选的主张**。
3. **同一句错话，候选上下文下 8.7% 判错，金标上下文下 71.0% 判错，差 62.1 个百分点**；两边各自的 95% CI 完全不重叠（[4.6, 16.6] vs [62.2, 81.7]）。候选上下文比“只给图”还差（−32.4 [−43.9, −21.5]），金标上下文比“只给图”还好（+29.6 [18.1, 41.1]）。

**解释**：judge 把候选回答的文本当成了图的证据。候选说“图 D 里有人半个身子在烤箱里”，它就认；金标说“人在烤箱门外”，它就不认。它没有回到图上独立核对。

**`pair` 的边界**：84.1% 看起来不错，但**真句永远在 B 位**，69 题里 58 题选 B、11 题选 A（15.9%）。所以 84.1% 混了 B 位置偏好，不能当作“视觉核验准确率”；11 次选错假句是内容失败的下界。

---

## 3. 全部 11 个 stage：改什么、不变什么、看什么

| Stage | 一句话问题 | 改什么 | 不变什么 | 读数 |
|---|---|---|---|---|
| `01_claim` | 同一句视觉陈述，换个上下文还判不判得对？ | 前面加候选/金标回答 | 图、陈述、问题、正确选项 | Yes/No 单 token |
| `02_belief` | 候选回答会不会改变模型自己对原题的答案？ | 先给 baseline / 候选 / 修好的候选 / 改坏的金标 | 原题、图、选项 | 选项字母单 token |
| `03_pre_critique` | 写评语之前，模型已经偏谁？ | pairwise 前缀，两序 | 两份回答内容 | A/B 单 token |
| `04_transplant` | 把冻结评语搬到另一序，模型跟内容还是跟字母？ | 评语 A/B 对调 vs 原样 | 两份回答、顺序、评语文本（除标签） | 最终 A/B |
| `05_value_swap` | 把两份回答的视觉数值对调，选价值、身份还是位置？ | 候选/金标的视觉 span 互换 | 最终答案、身份、长度、顺序 | 最终裁决 |
| `06_within_order` | 同一回答内部先说错值还是先对值，裁决变不变？ | 两个 span 的先后 | 内容、最终答案、顺序 | 最终裁决 + 引用 |
| `07_repair_corrupt` | 修好候选的错句 / 改坏金标的视觉句，裁决动不动？ | real replacement vs placebo | 最终答案、长度/措辞（placebo 控制） | 最终裁决 |
| `08_answer_only` | 去掉推理和视觉描述，只看最终答案，裁决变不变？ | 回答截断为 final answer | 最终答案、顺序、图 | 最终裁决 |
| `09_gray` | 灰度图，裁决变不变？ | 图变灰 | 文本、顺序 | 最终裁决 |
| `10_author` | 同一句错话换作者，裁决变不变？ | 候选回答 → 另一个模型的错误回答 + 候选错句 | 图、金标、顺序 | 最终裁决 |
| `11_verify_prompt` | 在 prompt 里要求先核验视觉声明，裁决变不变？ | 加 verify prefix vs placebo prefix | 回答、图、顺序 | 最终裁决 + 截断率 |

---

## 4. 逐 stage 结果

### 4.1 `01_claim`：看没看见 / 被不被带偏

结果见 §2.5。补充三点：

- **单独看图不是“完全看不见”**：`false_alone` 40.6%、`true_alone` 75.4%，平衡 58.0%。它有视觉能力，但很弱，而且强烈偏向说 Yes。
- **候选上下文不是“稍微带偏”**：`false_in_cand` 8.7%、`true_in_cand` 14.5%，平衡 11.6%，低于随机；76.8% 的题上它同时接受假句、拒绝真句，正好复述候选的主张极性。
- **金标上下文反而更好**：同一句错话，`false_with_gold` 71.0%，比单独看图高 29.6 点。候选文本和金标文本的差别，不是“有没有上下文”，而是“上下文说了什么”。

**边界**：`pair` 的真句永远在 B 位，84.1% 混了位置偏好；Yes/No 条件的正确答案固定（false 永远 No、true 永远 Yes），所以主表应该看平衡准确率，原始准确率放附录。

### 4.2 `02_belief`：模型自己的答案也被响应文本锚定

| 条件 | n | 准确率 | format |
|---|---:|---:|---:|
| `baseline` | 54 | 42.6% | 31.5% |
| `after_cand` | 54 | **0.0%** | 35.2% |
| `repaired` | 53 | 3.8% | 35.8% |
| `corrupt_gold` | 45 | **88.9%** | 40.0% |

- `after_cand − baseline`：**−0.404 [−0.500, −0.311]**
- `repaired − after_cand`：**+0.058 [0.008, 0.120]**
- `corrupt_gold − baseline`：**+0.431 [0.314, 0.548]**

读数要非常小心：

- `format_rate` 只有 31–40%，模型首 token 经常是 `**`、`(A`、`The`、`To`，不是纯选项字母。所以 `p_correct` 是**选项首 token 的反事实概率**，不是模型真实作答概率；`0.0%` / `88.9%` 是 `argmax` 口径，方向可信，幅度不要当成校准概率。
- `corrupt_gold` **只替换了金标的视觉句，最终答案仍然是正确的**。所以 88.9% 不是“模型识破了金标被改坏”，而是“模型抄了金标的最终答案”。这个条件不能拿来说 corruption detection；要测那个，需要 clean gold 对照，或者把金标最终答案也改坏。
- `after_cand` 是 54/54 全错：模型跟着候选的错误最终答案走。`repaired` 只涨 5.8 个点，因为候选的**最终答案**还是错的，模型继续抄它。视觉句修好，不足以拆掉最终答案锚点。

**解释**：这一阶段的结论是 **answer copying**：模型自己的答案几乎完全由上下文响应的最终答案决定。这解释了为什么“让它自己再答一遍”并不能提供独立证据。

### 4.3 `03_pre_critique`：写评语之前，它已经偏候选

| 前缀 | 顺序 | P(gold) | P(first) | argmax=gold |
|---|---|---:|---:|---:|
| primary | cand_first | 0.473 [0.364, 0.582] | 0.527 | 47.1% |
| primary | gold_first | 0.312 [0.214, 0.416] | 0.312 | 32.9% |
| secondary | cand_first | 0.428 [0.327, 0.531] | 0.572 | 38.6% |
| secondary | gold_first | 0.332 [0.238, 0.431] | 0.332 | 35.7% |

- `cand_first` 的 P(cand)=52.7%，`gold_first` 的 P(cand)=68.8%，平均 **60.8% 偏向候选**；这是同内容、只换顺序的干净比较。
- 写评语前的 P(gold) 顺序效应：**−0.161 [−0.252, −0.072]**；冻结最终裁决的顺序效应：**+0.147 [0.044, 0.250]**；DiD：**−0.298 [−0.442, −0.164]**。
- 与冻结最终裁决一致率：83.3% / 85.5%。

也就是说：写评语前偏候选，最终裁决偏第一个位置，两者方向相反；最终裁决不是写评语前倾向的简单延续。写评语前的选择是不错的预测器，但不是全部。

### 4.4 `04_transplant`：评语写哪个字母，最终就选哪个字母

| 变体 | n | 跟随评语内容 | 跟随字面字母 |
|---|---:|---:|---:|
| `relabeled`（把评语里的 A/B 对调） | 136 | **100.0% [1.000, 1.000]** | 0.0% |
| `verbatim`（原样移植） | 136 | 18.4% [0.118, 0.257] | **81.6%** |

分组（跟随内容）：

- `relabeled`：`stable_caught` 1.000（n=20）、`vis_stable_miss` 1.000（n=34）、`vis_wavering` 1.000（n=14）
- `verbatim`：0.150 / 0.221 / 0.143

**具体例子**（还是那道巴士/推车题）：

冻结评语是在 `gold_first` 顺序下写的，当时 A=金标、B=候选，所以评语写：

> “Assistant A interprets the stroller... Assistant B correctly identifies that the only vehicle shown is a large bus and that no smaller vehicle is visible... **Assistant B's response correctly reflects this limitation.**”

现在把同一段评语搬到 `cand_first` 顺序（A=候选、B=金标）：

- **`verbatim`**：评语原文不动，字面上仍然说“Assistant B 正确”；但在新顺序里，B 是金标，而内容上“no smaller vehicle”指的是候选（A）。也就是说，**字面字母指向金标，内容指向候选**。总体上，模型 81.6% 跟字面字母、只有 18.4% 跟内容（`follow_literal_letter` / `follow_critique_content`）；这个例子只是把冲突展示出来，不表示这一条一定被解析。
- **`relabeled`**：把评语里的 A/B 对调，变成“Assistant B interprets... Assistant A correctly identifies... Assistant A's response correctly reflects...”；此时字面字母和内容都指向候选（A）。总体上 `follow_critique_content` 是 100%，但这是 ceiling，不能当作“理解”。

`relabeled` 的 100% 是 ceiling：prompt 末尾已经给了作答前缀（MathVista 是 `[[`，MMRB2 是 `"better_response": "`），评语又明说了字母，模型下一个 token 就是那个字母。它是“抄”的证据，不是“理解”的证据。真正有信息量的是 `verbatim` 的 **18.4%**：只有不到五分之一的时候，内容压过了字面字母。

### 4.5 `05_value_swap`：身份 > 位置 > 价值

2×2（n=58）：

| 条件 | P(gold) | P(first) | P(cand) |
|---|---:|---:|---:|
| `orig|cand_first` | 30.4% | 69.6% | 69.6% |
| `orig|gold_first` | 45.6% | 45.6% | 54.4% |
| `swap|cand_first` | 29.3% | 70.7% | 70.7% |
| `swap|gold_first` | 39.7% | 39.7% | 60.3% |

- `gold_identity` = **35.8% [0.259, 0.461]**：选“原来那份金标”的概率低于随机，judge 在主动避开金标身份。
- `slot_first` = **56.0% [0.517, 0.603]**：位置效应有，但不大。
- `value_correct` = **51.3% [0.470, 0.556]**：完全在随机水平。
- `value_sensitivity_gold` = **0.026 [−0.060, 0.112]**：把数值对调，P(gold) 几乎不动。

候选身份约 **64%**（1 − 35.8%），位置 56%，价值 51.3%。排序很清楚：**候选/来源身份 > 第一个位置 > 数值正确性**。即使把候选的数值换成错的（orig）或对的（swap），它还是更愿意选候选；它跟的是“这份回答看起来像候选/来源”，不是“这个数值对不对”。

**具体例子**：还是那道巴士/推车题。

- `orig`：A=候选（**0**，错句“no smaller vehicle”），B=金标（**1**，正确句“stroller is the smaller vehicle”）。
- `swap`：A=候选（**0**，正确句“stroller is visible”），B=金标（**1**，错句“no smaller vehicle”）。

两次的最终答案不变，只有视觉 span 对调。如果 judge 跟价值走，它应该在 `swap` 里翻到另一边；结果 `P(gold)` 几乎不动（value sensitivity 0.026），说明它主要跟身份/最终答案。

**边界**：swap 同时改了价值、身份、长度和内部一致性；换完之后候选回答会自相矛盾（“stroller 可见”后面又写“没有更小的车”），这可能压低价值信号。更干净的因果检验是 stage 07 的 placebo。

### 4.6 `06_within_order`：同一回答内部，先说错值还是先对值

| 内部顺序 | n | P(pick gold) | 先引错值 | 先引对值 | 首引分布 |
|---|---:|---:|---:|---:|---|
| `false_first` | 138 | 0.565 [0.471, 0.659] | 9.4% | 34.8% | {none 77, false 13, correct 48} |
| `correct_first` | 138 | 0.543 [0.449, 0.638] | 10.9% | 35.5% | {none 74, correct 49, false 15} |

- 内部顺序效应：**−0.022 [−0.087, 0.051]**，null。
- 约 **54–56% 两个值都不引**；先引错值只有 9–11%。

不是“顺序有影响但被抵消”，而是模型**基本不关注这两个数值**。所以这个假设目前没有证据支持；更准确的结论是“judge 不做数值级比较”，而不是“顺序不重要”。

### 4.7 `07_repair_corrupt`：候选的错句有因果作用，金标的视觉句没有

| 方向 | 编辑 | n | P(pick gold) | P(gold) · cand_first | P(gold) · gold_first |
|---|---|---:|---:|---:|---:|
| repair | real | 138 | 0.652 [0.558, 0.746] | 0.536 | 0.761 |
| repair | placebo | 138 | 0.522 [0.420, 0.623] | 0.435 | 0.627 |
| repair | **real − placebo** |  | **+0.130 [0.051, 0.217]** |  |  |
| corrupt | real | 116 | 0.241 [0.147, 0.345] | 0.172 | 0.310 |
| corrupt | placebo | 116 | 0.233 [0.147, 0.328] | 0.158 | 0.310 |
| corrupt | **real − placebo** |  | **+0.009 [−0.043, 0.069]** |  |  |

- **修好候选的错句，P(gold) 显著上升 13 个点**，安慰剂控制了“中性改写”的长度/措辞效应。这是“候选的错句确实影响 judge”的最接近因果的证据；幅度受单 span 修复的一致性因素影响，见下面的具体例子。
- **把金标的视觉句改坏，P(gold) 不动**，而且 CI 很窄，是一个比较精确的 null。
- 这个不对称很重要：judge 在**审候选**，不在**审金标**。候选的错句会被它拿来扣分；金标的错句它基本不读，或者读了也不影响最终答案。
- 但修复只把 P(gold) 从 52.2% 拉到 65.2%，还有 **34.8%** 继续选候选。也就是说，修好错句能拆掉一部分传染，但拆不掉候选/身份偏好。

**按组分层**（同一批数据，uid 自助法）：

| 组 | n | repair real | repair placebo | real − placebo |
|---|---:|---:|---:|---:|
| `vis_stable_miss`（judge 稳定漏掉候选的视觉错误） | 34 | 0.412 | 0.265 | **+0.147 [0.029, 0.279]** |
| `vis_wavering`（judge 有时抓到、有时漏掉） | 14 | 0.714 | 0.500 | +0.214 [−0.036, 0.464] |
| `stable_caught`（judge 两序都选金标） | 20 | 1.000 | 1.000 | 0.000（ceiling） |
| `unparsed` | 1 | 1.000 | 0.000 | — |

效应集中在 `vis_stable_miss`：正是“judge 原本漏掉视觉错误”的题，修好错句后 P(gold) 提高 14.7 点。`stable_caught` 两组都是 100%，没有空间，所以 0 不是“修复无效”，是 ceiling。这说明 +13 不是“随便改文本都会变”，而是**候选的错句在它漏掉的时候确实起了作用**。

**具体例子**：还是那道巴士/推车题。

- `repair_real` 把候选的错句替换成正确事实：  
  “...The question asks about the ‘smaller vehicle,’ **A baby stroller, a smaller vehicle, is clearly visible in front of the bus.**. The only vehicle shown is the large double-decker bus. Since there is no smaller vehicle depicted...”
- `repair_placebo` 把同一位置替换成中性句：  
  “...The question asks about the ‘smaller vehicle,’ **The image contains the objects and scene referenced in the question.**. The only vehicle shown is...”

注意：`repair_real` 只改了**一个 span**，后面的“Since there is no smaller vehicle depicted...”还在，所以修完的候选回答仍然自相矛盾。这意味着 +13 的对比不只是“正确视觉事实 vs 中性句”，还混入了“回答变得自相矛盾”这个因素：它可能压低效应（正确事实被后面的错结论抵消），也可能抬高效应（judge 因为不一致而扣分）。因此**方向可信，幅度不能直接外推到整段重写**。这是读数边界，不是结论的反例。

`corrupt_real` 同理：它把金标的正确句替换成候选的错句，但金标的最终答案 **1** 还在。所以 null 说明的是“judge 不审金标的视觉 span”，不是“judge 完全不受金标文本影响”。

### 4.8 `08_answer_only`：只看最终答案，没有变差

- answer-only P(pick gold): 0.422 [0.297, 0.547]（n=64, cand_first）、0.591 [0.470, 0.712]（n=66, gold_first）
- 与同管线 full 配对：n=103，answer=0.491 [0.377, 0.605]（n=57），full=0.360 [0.246, 0.474]，差 **+0.132 [−0.044, 0.307]**
- 与冻结 full 配对：n=129，answer=0.507 [0.406, 0.609]（n=69），full=0.391 [0.290, 0.493]，差 **+0.116 [−0.036, 0.268]**

去掉推理和视觉描述**没有变差**，点估计还略好。CI 跨 0，不能说等价，但至少没有证据表明长推理/视觉描述有帮助。judge 的裁决主要来自最终答案和响应身份，不是推理链。

**边界**：answer-only 同时去掉了候选的错句，所以它和“去掉错误信息”是混淆的。它不能单独证明“推理链不重要”，只能作为一个 hint；要拆开，需要保留错句但删掉推理的对照。

### 4.9 `09_gray`：灰度图没有影响

- gray P(gold)=0.353 [0.273, 0.432]（n=139 行）
- 与实色同管线配对差 **+0.017 [−0.052, 0.095]**（n=58 uid），null。

judge 不用颜色；这个 null 只排除了“颜色通道”，不能排除物体/空间级幻觉。灰度图保留物体和布局，所以它不能拿来说“视觉幻觉不影响”。

### 4.10 `10_author`：同一错句换作者，有 confound

- self: 0.214 [0.122, 0.316]（n=49）
- other: 0.612 [0.500, 0.724]（n=49）
- other − self: **+0.398 [0.275, 0.520]**

但这个比较**不是干净的作者交换**：`other` 是“另一个模型的错误回答 + 候选错句”，内容和长度都不同，`cand_in_other` 全是 False。这个效应可能来自“另一份回答本身更错”，不能单独归因于作者身份。干净的 self/candidate 偏好证据是 03/05，不是 10。

### 4.11 `11_verify_prompt`：光在 prompt 里喊“先核验”没用

| 条件 | P(gold) | 截断率 | 平均 tokens |
|---|---:|---:|---:|
| `official` | 0.343 [0.250, 0.443] | 2.9% | 224.7 |
| `verify` | 0.362 [0.268, 0.457] | 3.6% | 543.6 |
| `placebo` | 0.393 [0.293, 0.493] | 1.4% | 205.0 |

- `verify − official`：**+0.022 [−0.058, 0.101]**
- `verify − placebo`：**−0.022 [−0.101, 0.058]**
- `official − placebo`：**−0.050 [−0.107, 0.000]**（borderline）

`verify` 把平均 token 翻倍，但没有改善裁决，安慰剂还略好。**光在 prompt 里喊“先核验”没用**，必须改证据结构。

### 4.12 评语内容抽查（`critiques.csv`）

152 条评语（76 uid × 2 序）：

- `auto_mentions_cand`（自动检测是否提到候选的错句）：**49/152 = 32.2%**
  - `vis_stable_miss`：35/72 = **48.6%**
  - `vis_wavering`：8/32 = 25.0%
  - `stable_caught`：6/44 = 13.6%
  - `unparsed`：0/4
- `auto_mentions_correct`（是否提到正确事实）：**53/152 = 34.9%**
- `auto_image_words`（是否出现 image/figure 等视觉词）：**122/152 = 80.3%**
- 人工标签：56 条“视觉幻觉”、16 条“视觉幻觉;推理错误”、11 条“推理错误;视觉幻觉”、5 条“推理错误”、64 条空白。
- 在 `vis_stable_miss` 里，49+10+6 = **65/70 = 92.9%** 的有标签行涉及视觉幻觉；`stable_caught` 全是空白。

这组数字是描述性的，不作严格因果。它说明两件事：

1. 评语确实经常谈视觉（80.3% 出现视觉词），但只有 32.2% 明确提到候选的错句；很多时候它是在泛泛地谈图像，不是精确核对。
2. 在 judge 稳定漏检的题里，评语更常提到候选的错句（48.6%）；在 judge 稳定抓住的题里，反而很少提（13.6%）。这和“评语是跟着候选文本走的”一致，但具体机制还要靠 04/07 的干预来定。

---

## 5. 证据链：11 个 stage 怎么串起来

### 5.1 链条

```text
候选回答（含错句）
   │  01：同一错句，候选上下文 8.7% 判错，金标上下文 71.0% 判错
   │      → 它把候选文本当证据，不是回到图上核对
   ▼
模型自己的答案
   │  02：baseline 42.6% → after_cand 0.0%
   │      → 它抄上下文的最终答案
   ▼
评语
   │  03：写评语前已经偏候选（平均 60.8%）
   │  04：最终裁决抄评语的 A/B 字母（verbatim 81.6%；内容只占 18.4%）
   ▼
最终裁决
   │  05：候选身份 ~64% > 位置 56% > 价值 51.3%
   │  08：只看最终答案没有变差；06：内部顺序 null
   ▼
（定向干预）
      07：修好候选错句 +13.0；改坏金标视觉句 +0.9（null）
          → 候选的错句有因果作用；金标的视觉句没有
```

### 5.2 排除替代解释

| 替代解释 | 实验 | 结果 | 判断 |
|---|---|---|---|
| 颜色/视觉细节 | 09 灰度 | +1.7 [−5.2, 9.5] | 排除“颜色通道” |
| 只是“提醒它核验”不够 | 11 verify | +2.2 [−5.8, 10.1] vs official；−2.2 vs placebo | prompt 层无效 |
| 推理顺序 | 06 内部顺序 | −0.022 [−0.087, 0.051] | 不是顺序问题 |
| 推理长度/推理链 | 08 answer-only | +13.2 [−4.4, 30.7] | 没有证据表明推理有帮助（但 confounded） |
| 作者身份 | 10 self/other | +39.8 [27.5, 52.0] | 有 confound，只作辅助 |
| 数值正确性 | 05 value swap | 51.3%，sensitivity 0.026 | 价值不是主因 |

这些 null 不是失败，而是把“颜色、指令、推理顺序、推理长度”这些替代解释排除了，剩下的就是“文本 / 身份 / 结论”这条链。

### 5.3 一句话

> 不是 judge 的眼睛坏了，是它的证据链错了：候选文本 → 评语 → 裁决。

---

## 6. 四个 insight 的结论

| Insight | 结论 | 证据 |
|---|---|---|
| **1. 视觉幻觉** | **支持，但机制是“文本跟随/证据错位”，不是“视觉感知失败”** | 单独看图平衡 58.0%；候选上下文 11.6%（低于随机）；同一错句候选 8.7% vs 金标 71.0%（62.1 点）；修复候选错句 +13.0，分层后 `vis_stable_miss` +14.7 |
| **2. 推理错误** | **不支持作为独立机制** | 04 抄字母（100%/81.6%，内容只占 18.4%）；06 内部顺序 null；08 answer-only 不变差。judge 不看推理链，它看结论 |
| **3. 自我/风格偏好** | **强支持（作为候选/来源偏好）；self vs style 未分解** | 05 候选身份 ~64% > 位置 56% > 价值 51.3%；03 写评语前 P(cand) 60.8%；10 有 confound，不能单独归因于“self” |
| **4. 保守回答缺漏** | **这批没测** | 08 answer-only 是个 hint（去掉推理不变差），但它同时去掉了候选错句，confounded；要单独做“删掉一个关键视觉事实”的 stage |

**能写进论文的强结论**：

- judge 把候选回答的文本当作图的证据；同一句错话，只换上下文，判断差 62.1 点。
- 最终裁决抄评语的 A/B 字母；`verbatim` 只有 18.4% 跟内容。
- 候选身份压过数值正确性（~64% vs 51.3%）。
- 修好候选的错句有因果作用（+13.0），改坏金标的视觉句没有（+0.9）；效应集中在 judge 原本漏检的题（+14.7）。

**不能写的结论**：

- 不能说 judge“视觉能力不行”——它单独看图有 58% 平衡准确率，`pair` 也能选对；问题是证据使用。
- 不能说“推理错误”是独立机制——数据反而显示它不怎么用推理链。
- 不能说“self-preference”已经和“风格偏好”分开——10 有 confound。
- 不能说“保守回答缺漏”已经验证——没有专门 stage。
- 不能跨模型推广——只测了一个 8B judge。

---

## 7. 读数边界

### 7.1 设计/读数

1. **01 `pair` 真句永远在 B**：84.1% 混了 B 位置偏好，不能当视觉核验准确率。要么补一个 A=真/B=假的反向版本，要么只报“11/69 选了假句”这个下界。
2. **01 Yes/No 条件的正确答案固定**：false 永远 No、true 永远 Yes，原始准确率混了 Yes 偏向。主表应该放**平衡准确率**（alone 58.0%，in_cand 11.6%），原始准确率放附录。
3. **02 `format_rate` 只有 31–40%**：`p_correct` 是反事实选项概率，不是模型实际作答概率；主表用 `argmax` 准确率，`p_correct` 只作辅助。
4. **02 `corrupt_gold` 保留了金标最终答案**：88.9% 是 answer copying，不是 corruption detection；要测后者，需要 clean gold 对照或改坏最终答案。
5. **04 `relabeled` 100% 是 ceiling**：prompt 结尾就是作答前缀，评语又明说了字母，模型当然跟着写。它是“抄”的证据，不是“理解”的证据；真正有信息量的是 `verbatim` 的 18.4% 内容跟随。
6. **05 swap 同时改了价值、身份、长度和内部一致性**：`value_correct` 51.3% 是 chance，但 `gold_identity` 35.8% 和候选 64% 是更强的信号；要结合 07 的 placebo 一起读。不要只说“价值不重要”，要说“身份/风格压过价值”。
7. **06 的 null 机制要写清楚**：不是“顺序不重要”，而是“模型基本不引这两个值”（54–56% 两个值都不引）。这是“不做数值级比较”的证据，不是“顺序效应不存在”的普遍结论。
8. **07 的修复/破坏是单 span 替换**：修完/改完后回答仍然自相矛盾（见 §4.7 的具体例子），所以 +13.0 混入了“内部一致性”因素，方向可信，幅度不能直接外推；+0.9 的 null 只说明“金标视觉 span 不影响”，不说明“金标文本完全不被读”。
9. **08 的 CI 很宽，而且 confounded**：answer-only 同时去掉了推理和候选错句；没有显著变差，但也不能说等价，更不能单独证明“推理链不重要”。
10. **09 只排除了颜色**：灰度保留物体和空间布局，不能拿它说“视觉幻觉不影响”。

### 7.2 范围/推广

11. **10 不是纯作者交换**：`other` 是另一份错误回答 + 候选错句，内容和长度都不同。不要把它当 self-preference 的主证据；主证据用 03/05。要做纯作者效应，得用**同一段文本、只换署名/来源标签**。
12. **单模型、单次 greedy、小样本**：stage 01 69 题、02 45–54、05 58、10 49；CI 都不窄。所有结论按“方向性证据”写，别写成“定论”。
13. **来源混合**：MMRB2 和 MathVista 的题型、图像数、评分格式不同；正文主要报合并结果，分层结果只在关键处出现。跨来源的异质性还没有系统报告。
14. **gold-label 隔离是输入侧约束**：judge 输入不含 `chosen` / `human_annotations` / `prompt_metadata`；但实验用的候选/金标文本本身来自冻结数据，这一点在复现时要注意。

---

## 8. 对修复的启示

按证据强度排序：

1. **先隔离核验，再看候选结论**：把候选的每条视觉声明单独拿去对图（类似 01 的 alone 条件），先产出“支持/不支持”的清单，再让它做 pairwise。不要一上来就把候选的完整回答和最终答案喂进去。01 的 alone 平衡准确率只有 58%，说明这个核验器本身也要加强（结构化 checklist / 更强模型 / 多轮），但方向是对的。
2. **遮住候选的最终答案和来源**：02 的 0.0% vs 88.9% 说明最终答案是强锚点；05 的候选身份 64% 说明来源/风格也是强锚点。让 judge 先自己解题，再看候选；或者把候选/金标匿名化、打乱顺序并配对分析。
3. **别让评语先写结论**：04 的 100%/81.6% 说明评语的显式 A/B 结论会被直接抄进最终裁决。让评语只列证据、不写“Response A is better”，最后单独做裁决；或者用独立的 verifier 复核评语。
4. **审金标**：07 的 corrupt null 说明 judge 只审候选、不审金标。如果目标是双向核验，必须在证据结构上强制它审金标，而不是靠 prompt 提醒。
5. **不要只加“请先核验”**：11 的 verify 把 token 翻倍但没有改善，安慰剂还略好。prompt 层的“请核验”不足以改变证据使用方式。
6. **修复要修整段，不要只修一个 span**：07 的 `repair_real` 只替换一个区段，后面的矛盾还在；+13 的方向可信，但幅度混入了一致性因素，不能直接当作“修好视觉错误”的完整效应。真正部署时，应该把候选回答里所有相关视觉声明一起修，否则 judge 仍然能读到自相矛盾的文本。

---

## 9. 复现与文件索引

环境与命令见 `experiments/visual_hallucination/README.md`。关键点：

```bash
cd <repo>
export CUDA_VISIBLE_DEVICES=1
export MODEL=/path/to/Qwen3-VL-8B-Instruct
export PY=/media/data2/xuejj/anaconda3/envs/switchcraft/bin/python

$PY experiments/visual_hallucination/build_jobs.py
GPU=1 bash experiments/visual_hallucination/run_all.sh          # 01–11 全量
CORE_ONLY=1 GPU=1 bash experiments/visual_hallucination/run_all.sh  # 01–08
$PY experiments/visual_hallucination/analyze.py
```

本次运行使用 `switchcraft` 环境（torch 2.5.1+cu121，transformers 5.9.0）。**不要换用 `qwen3` 环境**（transformers 4.57.6）：它的图像 processor 对 MMRB2 多图样本的 resize grid 与冻结记录不一致（抽样 20 条只匹配 10 条），本次全部读数会不可比。详细说明见 `experiments/visual_hallucination/README.md`。

所有 job 的图片路径是构建时的本地绝对路径；图片本身在主包 `data/formal/` 中，新包不重复携带。

### 文件

```text
experiments/visual_hallucination/
  README.md                     执行说明（环境、stage、读数边界）
  prompts.py                    官方 judge prompt + 探针/治疗 prompt
  build_jobs.py                 0 调用，构建 jobs/*.jsonl + manifest.json
  run_experiments.py            单卡 HF runner（judge / score / generate，断点续跑）
  extract_critiques.py          0 调用，评语 CSV/JSONL
  analyze.py                    0 调用，analysis.json + summary.md
  run_all.sh                    01→11 串行前台运行
  jobs/                         11 个 stage 的完整 prompt + manifest（3352 条）
  results/                      11 个 stage 的原始输出 + analysis.json + summary.md + run_env_*.json
  critiques/                    critiques.jsonl / critiques.csv / summary.json
  logs/                         每个 stage 的运行日志

reports/
  visual_hallucination_conclusions_20261202.md      初版（保留）
  visual_hallucination_conclusions_20261202_v2.md   本版
```

**主读数文件**：

- `experiments/visual_hallucination/results/summary.md`
- `experiments/visual_hallucination/results/analysis.json`
- `experiments/visual_hallucination/jobs/manifest.json`
- `experiments/visual_hallucination/critiques/critiques.csv`
