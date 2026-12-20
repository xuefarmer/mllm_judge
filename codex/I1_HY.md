# I1 运行手册

请先看 [新服务器交接](../START_HERE.md)。当前任务用已有输出完成，不需要以下付费操作。

## 运行环境

从解压目录 i1 开始。审计只用标准库。若需运行代码，建议在干净虚拟环境安装依赖。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r codex/requirements-i1.txt
cd codex
python -m unittest test_i1_hy
python i1_hy.py --panel transfer16 --version extract --out runs/check
```

默认只检查，未提供 --run 不会请求 API 或加载本地模型。新入口只依赖本目录的 i1_judge_core.py 和两个 Python 包。数据路径相对 items.jsonl 所在目录解析，保留候选附图与原顺序。默认 V4 Prompt，历史 V1–V3 仅用于溯源。

## 选择入口

|参数|实际工作|
|---|---|
|--panel debug8|固定 8 道已调过的题，仅调试|
|--panel transfer16|固定 16 道四来源开发题，保留 200 池原 i|
|--version extract|每题一次纯文本请求，只见题面、标准、两候选和原题图数量|
|--version evidence|提取、改写、独立看题图，程序拼接，未调用 Judge|
|--version api|同一 API 模型完成直接裁决和带证据裁决|
|--version hybrid --local 8B|API 只产生证据，原题含候选附图交本地 8B 两次裁决|
|--version both|依次跑两版，共享同一份证据|

私有题池位于 runs/target_v1/items.jsonl。四来源是 mllm_pair、mmrb2 reasoning、multicrit、vlrb，各 50 题。默认不指定 panel 时按来源散列轮转取 8 题。正式测试需要另备未使用的数据。评估时相同输入共用缓存，无证据直接复用基线。自然结束但解析无效计错，截断会停，禁止补写或删题。提取预览保留不合规项并以非零状态退出。

## 仅在需要新实验并获授权后

使用获准的 API 端点和对应密钥。不要把 token 写进脚本或粘贴到日志。原 HY 地址仅在有权限的网络可用。非 HY 端点只读 I1_API_KEY。确认供应商允许接收这些数据。默认 HY4，以下示例设置 Flash。

```bash
export I1_ENDPOINT=https://api.deepseek.com/v1/chat/completions
export I1_MODEL=deepseek-flash
read -rsp "API key: " I1_API_KEY
export I1_API_KEY
export I1_AUX_THINK=1 I1_EXTRACT_MAX_TOKENS=16384
python i1_hy.py --panel transfer16 --version extract --out runs/experiment_new
```

核对参数后才追加 --run。上述 16384 是新示例预算，原思考版上限未知。I1_AUX_THINK 取 0 或 1，I1_EXTRACT_MAX_TOKENS 默认 4096。这两项影响提取、改写、读图，不影响最终 Judge。做严格对照时两臂固定相同上限，仅改变思考开关，分目录保存。模型实际返回的 usage 需单独核实。纯文本端点不能用于读图。运行记录中的 hy 是历史文件前缀，实际模型看 manifest。

本地裁决另需 NVIDIA GPU、匹配驱动的 CUDA PyTorch、Accelerate、transformers 4.57.6 和获准的 Qwen/Qwen3-VL-8B-Thinking 权重目录。模型权重不在包里。将 I1_MODEL_DIR 设为本地实际路径，CUDA_VISIBLE_DEVICES 设为一张空闲卡，现有保护会排除卡号 1。--local 4B 时提供相应 4B 目录。采用原生 generate，不能直接把旧 CUDA Graph 解码结果当相同基线。

```bash
python i1_hy.py --panel debug8 --version both --local 8B --out runs/pair_new
```

同目录续跑要求配置一致。改变提示时新建输出目录，--reuse-from 指向兼容目录，只复用完全相同的输入。迁移前的原运行目录不作为缓存。每阶段输出含私有数据，仅保存在 runs/。结果查看 extract.N.json、evidence.N.json、hy.N.json、8B.N.json。按题核对救回和伤害、非格式收益、成本和四来源宏平均。端点模型更新或权重改变时不用旧缓存。
