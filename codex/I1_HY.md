# I1 的 HY 与本地配对实验

|版本|直接裁决|I1 证据|I1 最终裁决|
|---|---|---|---|
|api|HY4|HY4|HY4|
|hybrid|本地 Qwen3-VL Thinking|同一份 HY4 证据|与本行基线相同的 8B 或 4B|

两版共用 i1_hy.py。默认数据为 runs/target_v1/items.jsonl。可用 --items 指定同结构文件，每行含 id、source、gold、prompt、criterion、responses 和 images。images 按题图、A 附图、B 附图分三组，路径应为本机绝对路径。只用原序，题号按文件从 0 开始。题序按来源内 ID 散列排序后轮转，不查看历史判决。默认取前 8 题做工程检查。这批 200 题已用于 H1，只能开发。

## 先用 debug8 调试

这 8 题按已有 8B 实验结果手选，保留原始题号、随机种子及图片顺序。结果仅用于定位失败，不能估计总体提升。以下检查点只供审阅者使用，模型输入中不包含检查答案。

|原题号|历史 8B 基线|调试时观察什么|
|---|---|---|
|82|错|REF 相对瓶身轴线和颈肩的位置，能否避免只答 neck|
|5|对，旧 I1 伤害|手握弓还是按弦，问题是否预设手在指板上|
|87|错|可见分格数，黑色留空不能算帧|
|176|错|钟面两根指针的方向和长短，避免把参考模型的读数当真值|
|46|错|图 2 耳尖标记与眼部标记，区分画面左右和动物左右|
|41|对|女性占比，区分关键数字与图表类型|
|179|对|道路连接关系，避免预设有直角或误把数字当直角标记|
|124|对，旧 I1 伤害|罐子是否可辨，不能先假设存在再问放在哪里|

在 codex 下配置 HY4_API_KEY。下列命令只发 8 个文本提取请求，已缓存的会跳过。去掉 --run 可离线检查。

```bash
PY=/media/data2/xuejj/anaconda3/envs/qwen3/bin/python
"$PY" i1_hy.py --panel debug8 --version extract --out runs/hy_debug8_v1 --run
```

先查 extract.8.json，逐题标记选对、偏题、预设错误、合理放弃或漏选。无判别价值时允许空提取。确认选点后，同目录将 extract 换成 evidence，只补改写和读图，查 evidence.8.json。最后使用 api、hybrid 或 both 补裁决。所有步骤保留 --panel debug8。更改提示后换输出目录，并用 --reuse-from 指向上版相同题单的目录。固定少量题调试后，另用未经调参的题组检查泛化。

## 运行

在 codex 目录下使用项目的 qwen3 环境。以下命令默认只检查数据和构造输入，不付费、不加载模型。

```bash
PY=/media/data2/xuejj/anaconda3/envs/qwen3/bin/python
"$PY" i1_hy.py --version api --out runs/hy_v1
"$PY" i1_hy.py --version hybrid --local 8B --out runs/hy_v1
"$PY" -m unittest test_i1_hy
```

实际执行需在环境中配置 HY4_API_KEY 并显式加 --run。HY 请求发送至仓库原有的 tokenlink HY4 接口。混合版也会将题面、标准、候选文字和原始题图发给 HY，候选附图仅在纯 API Judge 请求中外发。金标和历史裁决不进入模型消息。日志含输入输出，请保存在本地。

```bash
# 纯 API
"$PY" i1_hy.py --version api --count 8 --out runs/hy_v1 --run
# 同目录复用已生成的证据。将 FREE_GPU 设为实际空闲卡编号，避开 1
CUDA_VISIBLE_DEVICES="${FREE_GPU:?}" "$PY" i1_hy.py --version hybrid --local 8B --count 8 --out runs/hy_v1 --run
```

也可用 --version both 顺序执行两版，或指定 --local 4B。检查后可在同目录扩大 --count，复用已有题目。新 Prompt 文件使用新目录，例如只改 read 字段后运行以下命令。

```bash
CUDA_VISIBLE_DEVICES="${FREE_GPU:?}" "$PY" i1_hy.py --version both --local 8B --prompts prompts_v2.json --reuse-from runs/hy_v1 --out runs/hy_v2 --count 8 --run
```

## 输入和记录

1. 直接 Judge 使用 i1_200_single.system 和原始 prompt 的 AB 输入，候选标题、末行与 i1_8b40 一致。两臂仅相差候选后的独立读图记录。
2. HY extract 看题面、评价标准、两侧候选文本和题图数，选一个可核查分歧。HY rewrite 看提取结果与题图数，生成中性属性和独立问句。HY read 只收到题图和问句。每步全新请求。程序检查结构和部分泄漏模式，语义中立性仍需抽查。
3. 程序将属性与单行读数用长横线拼接，沿用原记录区。保留两份候选原文。空提取、空改写或 UNKNOWN 复用基线并记录状态。无人工参考、置信度过滤或强制补写。
4. HY Judge 两臂同配温度 0，申请开启思考。辅助步骤关闭思考。API 不保证固定随机流或暴露内部 EOS，只能核验 finish_reason 和返回内容。混合版沿用 i1_oracle8b 的原生 generate，BF16、SDPA、每图 262144 像素预算、温度 0.85、top-k 20、top-p 0.95、32768 生成上限，相同题号共用种子。与此前 CUDA Graph 批解码不同，不能直接复用 base200 的结果。
5. 每题每阶段单独保存请求文字、图像摘要、输出、耗时和用量，组装记录单列。接口失败中断，原命令可续跑未落盘请求。截断或非法阶段输出保留并停止，不自动重采。自然结束的判决解析失败计错。报告只在所选前缀完整时写出。单一目录不可并发写入。
6. hy.N.json 与 8B.N.json 或 4B.N.json 报告各自配对的准确率、宏平均差、救回、伤害、格式和成本。stages 是逻辑开销，含命中缓存记录的历史耗时。两版共享辅助调用，实际付费不可相加重复计费。代码或数据变动应启用新目录；同名远端模型版本漂移、同路径本地权重替换时应关闭复用。

## 研究决策

先固定证据，只改变最终 Judge。后续每次改一个辅助阶段，查看两版逐题翻转。旧开发集上反复选出的最优提升不能作为显著性证据。进入蒸馏前锁定版本，在未参与调整的题组上分别做配对验证，按来源分层、共享题组聚类，报告宏平均提升和置信区间。建议将 +3 个百分点作为值得继续的效果量，另行检验提升是否大于零。两条路线都通过后再投入 LoRA。
