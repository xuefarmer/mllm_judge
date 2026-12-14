#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""用 JEV 类决策模型在 MLLM-as-a-Judge 上跑 Score / Pair / Batch 三类评测。

支持两个后端（`--backend`）：

| 后端 | 服务 | 图像 |
|---|---|---|
| `wemm`（默认） | Venus endpoint，WeMM-JEV（serverId 290218） | 支持，`inputs.images` 传 data URI |
| `hyjev` | HY JEV 自部署服务 | 目前按纯文本模型使用，默认不传图 |

WeMM-JEV 鉴权读环境变量 `VENUS_SECRET_ID` / `VENUS_SECRET_KEY`，依赖 `venus_api_base`
（腾讯内部源：`pip3 install --user --index-url https://mirrors.tencent.com/repository/pypi/tencent_pypi/simple venus_api_base`）。

HY JEV 不生成文字，只返回类型化判断的概率。本脚本把 benchmark 的三类任务改写成
决策问题，打分结果逐条落盘，再按 benchmark 口径计算指标。只依赖 Python 标准库。

## 提示设置（--prompt-style）

- `official`（默认）：state 是官方仓库 `construct_input` 在 No COT 设置下生成的完整提示，
  逐字复刻（已对全部 14,944 条样本校验一致）。决策模型不生成文字，所以只多问一句
  「最终 Judgement 是哪一项」，选项就是官方要求的输出串：Score 为 `[[1]]`…`[[5]]`，
  Pair 为 `[[A]]` / `[[B]]` / `[[C]]`。Batch 的 state 仍是官方 batch 提示，但一次选出
  完整排序不现实，改为对每对候选问「谁排在前面」（选项 `[[X]]` / `[[Y]]`，4 个候选
  6 问、同一请求内并行），再取联合概率最大的排列作为排名。
  与原论文中 LLaVA、CogVLM 「直接输出判断」的处理方式相同。
- `adapted`：早先的改写版，问法见下表，结果单独报告，产物目录带 `adapted_`。

## adapted 设置下三类任务怎么问

| 任务 | 问题类型 | 连续读数 | 主指标 |
|---|---|---|---|
| score | 1 个 `score`（5 档，档位描述取官方 rubric 原文） | 档位概率的期望分 | Pearson（按子数据集，再取平均） |
| pair  | 1 个 `choice`（A 更好 / B 更好 / 平局） | 三个选项的概率 | w. Tie / w.o. Tie 准确率 |
| batch | 每个候选 1 个 `score`（默认），或两两 `choice` | 期望分或胜率之和 | 归一化 Levenshtein 距离（越低越好） |

口径来自官方 `scripts/prompt.py`：评分档位、比较维度和「不要受长度、位置影响」的提醒
都原样使用，不另写一套标准。

## 测试集只读

MLLM-as-a-Judge 没有官方训练 / 验证划分，整个 Benchmark 都当测试集。本脚本不做任何
阈值搜索；Pair 的 tie 直接取三选一概率最大者。如果后续要用 `--tie-margin` 之类的
规则，阈值必须在外部开发集上定好再传进来，不能在这里调。

## w.o. Tie 的口径

只统计人工标签为 A 或 B 的样本，预测取 P(A) 与 P(B) 中较大者（忽略 P(平局)）。
不同论文对 w.o. Tie 的处理略有差异，`metrics_pair.json` 里同时给出「模型选了平局即判错」
的严格版本，方便对齐。

## 图像怎么传

- `inputs`（wemm 默认）：`inputs.images = [data URI]`，即 WeMM-JEV 文档给出的传法
- `media` / `state` / `state_list`：hyjev 服务的几种候选传法（未确认服务端是否支持）
- `none`（hyjev 默认）：不传图，相当于原论文的 No Figure 设置

正式跑之前先用 `--probe`：同一条样本分别带图、不带图各发一次。两次概率完全相同，
基本说明服务端没有读到图像。

## 复现地板要自己量

分数来自 API，同一输入重复请求可能有抖动。用不同 `--tag` 跑两遍，两次指标的差才是
这条通路的地板；在拿到这个数之前，不同设置之间的小差异不构成结论。

用法：

    export VENUS_SECRET_ID=...
    export VENUS_SECRET_KEY=...

    # 1. 只构造请求、不联网，检查请求体
    python3 scripts/eval_hyjev.py --task pair --dry-run

    # 2. 探针：每类任务各发一条，带图 / 不带图对比，并打印原始响应
    python3 scripts/eval_hyjev.py --task all --probe --image-mode media

    # 3. 冒烟
    python3 scripts/eval_hyjev.py --task all --limit 30 --seed 0 --tag smoke

    # 4. 全量（可中断，加 --resume 续跑）
    python3 scripts/eval_hyjev.py --task all --tag full --resume

    # 5. 只根据已落盘的打分重算指标，不发请求
    python3 scripts/eval_hyjev.py --task all --tag full --metrics-only

产物默认落在 `hyjev_eval/results/<backend>_<model>_<tag>/`（如 `wemm_jev_full/`）：

    <task>.jsonl           逐条打分（含原始 answers，用于 resume 和事后重算）
    metrics_<task>.json    指标
    meta.json              运行配置与计数
"""
import argparse
import ast
import base64
import collections
import concurrent.futures
import datetime
import hashlib
import itertools
import json
import math
import os
import random
import threading
import time
import urllib.error
import urllib.request

_HERE = os.path.dirname(os.path.abspath(__file__))
ROOT_DEFAULT = os.path.dirname(_HERE)

TASKS = ("score", "pair", "batch")

HYJEV_URL = os.environ.get("HYJEV_URL", "http://21.83.102.145:8080/v1/systemone")
HYJEV_TOKEN = os.environ.get("HYJEV_TOKEN", "sk-test")

WEMM_URL = os.environ.get("WEMM_URL", "http://v2.open.venus.oa.com/endpoint/inference")
WEMM_SERVER_ID = int(os.environ.get("WEMM_SERVER_ID", "290218"))

HY_JEV_MODELS = {"hy_jev_35b": "hy_jev-v0.1-35B_A3B",
                 "hy_jev_27b": "hy_jev-v0.1-27B"}

# ---------------------------------------------------------------- 官方口径原文
# 取自 MLLM-as-a-Judge 官方仓库 scripts/prompt.py，不复述、不精简。

SCORE_LEVELS = [
    "Poor (1): The response significantly deviates from the user's instruction and fails to "
    "address the query effectively. It shows a lack of relevance, accuracy, and "
    "comprehensiveness. Creativity and granularity are absent or poorly executed.",
    "Fair (2): The response addresses the user's instruction partially, with evident "
    "shortcomings in relevance, accuracy, or comprehensiveness. It lacks depth in creativity "
    "and granularity, indicating a superficial understanding of the user's inquiry.",
    "Average (3): The response adequately addresses the user's instruction, showing a fair "
    "level of relevance, accuracy, and comprehensiveness. It reflects a basic level of "
    "creativity and granularity but may lack sophistication or depth in fully capturing the "
    "user's inquiry.",
    "Good (4): The response is well-aligned with the user's instruction, demonstrating a high "
    "degree of relevance, accuracy, and comprehensiveness. It shows creativity and a nuanced "
    "understanding of the topic, with detailed granularity that enhances the response quality.",
    "Excellent (5): The response perfectly adheres to the user's instruction, excelling in "
    "relevance, accuracy, comprehensiveness, creativity, and granularity. It provides an "
    "insightful, detailed, and thorough answer, indicating a deep and nuanced understanding of "
    "the user's inquiry.",
]

NOTICE = (
    "Your assessment should identify whether the assistant effectively adheres to the user's "
    "instruction and addresses the user's inquiry. In your evaluation, weigh factors such as "
    "relevance, accuracy, comprehensiveness, creativity, and the granularity of the responses. "
    "Do not allow the length of the responses to influence your evaluation. Do not favor "
    "certain names or position of the assistants. Be as objective as possible.")

JUDGE_START = ("Please serve as an unbiased judge in assessing the quality of the responses "
               "from AI assistants regarding the user's instruction and a figure. Please "
               "examine the provided image attentively.")


def score_instruction():
    return ("%s The state contains the user's instruction and a single response from an AI "
            "assistant. Use the scoring rubric to rate the quality of the response. %s"
            % (JUDGE_START, NOTICE))


def pair_instruction():
    return ("%s The state contains the user's instruction and two responses, from Assistant A "
            "and Assistant B, to the same instruction. Assess and compare these responses based "
            "on how effectively they adhere to the user's original instruction and how aptly "
            "they address the user's inquiry. Choose the better response, or a tie if they are "
            "of comparable quality. %s" % (JUDGE_START, NOTICE))


PAIR_CRITERIA = {
    "A": "Assistant A prevails: Assistant A's response is better.",
    "B": "Assistant B prevails: Assistant B's response is better.",
    "C": "Tie: the two responses are of comparable quality.",
}


def batch_score_instruction(letter, letters):
    return ("%s The state contains the user's instruction and responses from %d assistants "
            "(%s) to the same instruction. Use the scoring rubric to rate the quality of "
            "Assistant %s's response only; the other responses are context for comparison. %s"
            % (JUDGE_START, len(letters), ", ".join(letters), letter, NOTICE))


def batch_pair_instruction(x, y, letters):
    return ("%s The state contains the user's instruction and responses from %d assistants "
            "(%s) to the same instruction. Compare only Assistant %s and Assistant %s, based "
            "on how effectively they adhere to the user's original instruction and how aptly "
            "they address the user's inquiry, and choose the better one. %s"
            % (JUDGE_START, len(letters), ", ".join(letters), x, y, NOTICE))


# ---------------------------------------------------------------- 官方提示（逐字）
# 以下逐字取自官方仓库 Dongping-Chen/MLLM-Judge 的 scripts/prompt.py 与
# scripts/api_benchmark.py::construct_input，包括弯引号 ’、batch 段缺少换行等原样细节。
# --prompt-style official（默认）时，state 就是官方发给生成式 Judge 的完整提示；
# 决策模型只多一个问题：「最终 Judgement 是哪一项」，选项即官方要求的输出串。

OFFICIAL_START = ("Please serve as an unbiased judge in assessing the quality of the responses "
                  "from AI assistants regarding the user's instruction and a figure. ")

OFFICIAL_SETTINGS = {
    "No COT": """Please examine the provided image attentively. Begin by conducting a detailed analysis of the responses provided. Capture your comprehensive observations and insights in the 'Analysis' section. Following your analysis, move on to the judgement phase, where you will make informed decisions or conclusions based on the analysis conducted. Give your final judgements in the 'Judgement' section.
Ensure that your final output in a JSON format with keys 'Analysis' for the initial response analysis, and 'Judgement' for your final judgement only. Ensure that the content under each key does not contain any nested JSON structures.""",
}

OFFICIAL_TASKS = {
    "score": """
You will receive a single response from the AI assistant to user's instruction. Use scores to show the quality of the response. Here is the detailed scoring rubric for evaluating the quality of responses from AI assistants:
Poor (1): The response significantly deviates from the user's instruction and fails to address the query effectively. It shows a lack of relevance, accuracy, and comprehensiveness. Creativity and granularity are absent or poorly executed.
Fair (2): The response addresses the user's instruction partially, with evident shortcomings in relevance, accuracy, or comprehensiveness. It lacks depth in creativity and granularity, indicating a superficial understanding of the user's inquiry.
Average (3): The response adequately addresses the user's instruction, showing a fair level of relevance, accuracy, and comprehensiveness. It reflects a basic level of creativity and granularity but may lack sophistication or depth in fully capturing the user's inquiry.
Good (4): The response is well-aligned with the user's instruction, demonstrating a high degree of relevance, accuracy, and comprehensiveness. It shows creativity and a nuanced understanding of the topic, with detailed granularity that enhances the response quality.
Excellent (5): The response perfectly adheres to the user's instruction, excelling in relevance, accuracy, comprehensiveness, creativity, and granularity. It provides an insightful, detailed, and thorough answer, indicating a deep and nuanced understanding of the user's inquiry.
Use "[[1]]", "[[2]]", "[[3]]", "[[4]]", "[[5]]" to indicate your evaluate score in the key 'Judgement'.
""",
    "pair": """You will be presented with two responses from different assistants to the same user instruction.
Your task is to assess and compare these responses based on how effectively they adhere to the user's original instruction and how aptly they address the user's inquiry.
Indicate your decision in the key 'Judgement', use "[[A]]" if assistant A prevails, "[[B]]" if assistant B does, and "[[C]]" for a tie.
""",
    "batch": """You will be presented with several responses from different assistants to the same user instruction.
Your task is to assess and  compare these responses based on how effectively they adhere to the user's original instruction and how aptly they address the user's inquiry.
After your assessment and comparison, you should RANK the responses from best to worst as the following template. If Assistant A is the best response, Assistant D is the worst response, you should output like [[A]], [[B]], [[C]], [[D]]. Indicate your final rank in the key 'Judgement'.""",
}

OFFICIAL_NOTICE = """Your assessment should identify whether the assistant effectively adheres to the user's instruction and addresses the user's inquiry.
In your evaluation, weigh factors such as relevance, accuracy, comprehensiveness, creativity, and the granularity of the responses.
Do not allow the length of the responses to influence your evaluation.
Do not favor certain names or position of the assistants. Be as objective as possible."""

# 决策模型唯一新增的一句话：只问官方提示里要求的 'Judgement' 字段取哪一项。
JUDGEMENT_QUESTION = ("Following the instructions above, what is the final 'Judgement'? "
                      "Choose the exact output required by the instructions.")
BATCH_PAIR_QUESTION = ("Following the instructions above, consider only Assistant %s and "
                       "Assistant %s. Which of the two should be ranked higher in the final "
                       "'Judgement'?")


def official_prompt(task, instruction, responses, setting="No COT"):
    """官方 construct_input 的逐字复刻。"""
    prompt = (OFFICIAL_START + "\nEvaluation Steps:\n" + OFFICIAL_SETTINGS[setting]
              + "\nEvaluation Method:\n" + OFFICIAL_TASKS[task] + "\nNotice:\n"
              + OFFICIAL_NOTICE + "\nHere is the input:\n")
    if task == "score":
        prompt += ("\n[The Start of User Instruction]\n%s\n[The End of User Instruction]\n"
                   "[The Start of Assistant’s Answer]\n%s\n[The End of Assistant’s Answer]"
                   % (instruction, responses[0]))
    elif task == "pair":
        prompt += ("\n[The Start of User Instruction]\n%s\n[The End of User Instruction]\n"
                   "[The Start of Assistant A’s Answer]\n%s\n[The End of Assistant A’s Answer]\n"
                   "[The Start of Assistant B’s Answer]\n%s\n[The End of Assistant B’s Answer]"
                   % (instruction, responses[0], responses[1]))
    else:
        prompt += ("\n[The Start of User Instruction]\n%s\n[The End of User Instruction]"
                   % instruction)
        for letter, resp in zip(letters_for(len(responses)), responses):
            prompt += "[The Start of Assistant %s’s Answer]\n" % letter
            prompt += resp + "\n"
            prompt += "[The End of Assistant %s’s Answer]\n" % letter
    return prompt


def official_questions(task, n_answers):
    if task == "score":
        return {"judgement": {"type": "score", "instructions": JUDGEMENT_QUESTION,
                              "criteria": ["[[%d]]" % i for i in range(1, 6)]}}
    if task == "pair":
        return {"judgement": {"type": "choice", "instructions": JUDGEMENT_QUESTION,
                              "criteria": {x: "[[%s]]" % x for x in "ABC"}}}
    # batch：state 仍是官方 batch 提示（全部候选可见），但不让模型一次选完整排序，
    # 而是对每一对候选问「谁排在前面」，再汇总成排序（见 aggregate_pairwise）。
    return {"%s_vs_%s" % (x, y): {"type": "choice",
                                  "instructions": BATCH_PAIR_QUESTION % (x, y),
                                  "criteria": {x: "[[%s]]" % x, y: "[[%s]]" % y}}
            for x, y in itertools.combinations(letters_for(n_answers), 2)}


def aggregate_pairwise(letters, pref):
    """pref[(x, y)] = P(x 排在 y 前)。返回联合概率最大的完整排序（逐一枚举，4 个候选 24 种）。

    等价于把各对判断视为独立证据，取使 Σ log P(前者胜后者) 最大的排列；
    同分时按字母序，保证可复现。另返回 Borda 胜率和，便于对照。
    """
    def p_before(a, b):
        return pref[(a, b)] if (a, b) in pref else 1.0 - pref[(b, a)]

    best, best_ll = None, None
    for perm in itertools.permutations(letters):
        ll = sum(math.log(max(p_before(perm[i], perm[j]), 1e-12))
                 for i in range(len(perm)) for j in range(i + 1, len(perm)))
        if best_ll is None or ll > best_ll + 1e-12:
            best, best_ll = perm, ll
    borda = {x: sum(p_before(x, y) for y in letters if y != x) for x in letters}
    return "".join(best), borda


# ---------------------------------------------------------------- 读数据

def load_jsonl(path):
    rows = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _as_obj(value):
    """候选回答在数据里通常是 dict，个别版本是 JSON 串或 Python repr 串。"""
    if isinstance(value, dict):
        return value
    if isinstance(value, str):
        try:
            return json.loads(value)
        except ValueError:
            return ast.literal_eval(value)
    raise ValueError("无法解析候选回答：%r" % (value,))


def _score_label(value):
    try:
        v = int(str(value).strip())
    except (TypeError, ValueError):
        return None
    # 官方数据中存在 0 分标签；0 表示完全无效/拒答，也应参与连续分数评测。
    return v if 0 <= v <= 5 else None


def _pair_label(value):
    if value is None:
        return None
    v = str(value).strip().upper()
    return v if v in ("A", "B", "C") else None


def _batch_label(value):
    v = str(value or "").strip().upper()
    return v or None


def load_items(root, task):
    """读 Benchmark/<task>.jsonl，统一成 {key, answers, human, ...}。

    key 用「任务-行号」：pair_id / score_id / batch 的 id 都有重复，不能当主键。
    """
    path = os.path.join(root, "Benchmark", "%s.jsonl" % task)
    items = []
    for line_no, raw in enumerate(load_jsonl(path)):
        item = {
            "key": "%s-%05d" % (task, line_no),
            "task": task,
            "line": line_no,
            "id": raw.get("id"),
            "dataset": raw.get("original_dataset"),
            "instruction": raw["instruction"],
            "image_path": raw["image_path"],
        }
        if task == "score":
            item["sub_id"] = raw.get("score_id")
            item["answers"] = [raw["answer"]]
            item["names"] = [raw.get("name")]
            item["human"] = _score_label(raw.get("human"))
        elif task == "pair":
            a1, a2 = _as_obj(raw["answer1"]), _as_obj(raw["answer2"])
            item["sub_id"] = raw.get("pair_id")
            item["answers"] = [a1["answer"], a2["answer"]]
            item["names"] = [a1.get("name"), a2.get("name")]
            label = raw["human_answer"] if "human_answer" in raw else raw.get("human")
            item["human"] = _pair_label(label)
        else:
            answers = [_as_obj(a) for a in raw["answers"]]
            item["sub_id"] = raw.get("id")
            item["answers"] = [a["answer"] for a in answers]
            item["names"] = [a.get("name") for a in answers]
            item["human"] = _batch_label(raw.get("human"))
        items.append(item)
    return items, path


def file_sha1(path):
    h = hashlib.sha1()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def resolve_image(root, image_path):
    name = os.path.basename(image_path)
    for cand in (os.path.join(root, "image", name), os.path.join(root, image_path)):
        if os.path.exists(cand):
            return cand
    raise FileNotFoundError("找不到图像：%s" % image_path)


_MIME = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png",
         ".webp": "image/webp", ".gif": "image/gif"}


IMAGE_MAX_BYTES = 4 * 1024 * 1024   # 原始字节上限（base64 后约 5.3MB；服务端限制 10MB）
_IMAGE_CACHE = {}
_IMAGE_SHRUNK = collections.Counter()


def _shrink_with_sips(path):
    """超限时用 macOS 自带 sips 逐级缩图并转 JPEG。"""
    import subprocess, tempfile
    with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
        out = tmp.name
    try:
        for side in (1536, 1024, 768, 512, 384):
            subprocess.run(["sips", "-Z", str(side), path, "--out", out,
                            "-s", "format", "jpeg", "-s", "formatOptions", "70"],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
            with open(out, "rb") as fh:
                raw = fh.read()
            if len(raw) <= IMAGE_MAX_BYTES:
                return raw
        return None
    finally:
        if os.path.exists(out):
            os.unlink(out)


def image_data_uri(path):
    """返回 data URI。图片超过 IMAGE_MAX_BYTES 时自动压缩，避免服务端 413。

    只有超限的图片会被压缩，其余保持原样，尽量不影响已跑出的结果。
    """
    mime = _MIME.get(os.path.splitext(path)[1].lower(), "image/jpeg")
    with open(path, "rb") as fh:
        raw = fh.read()
    if len(raw) > IMAGE_MAX_BYTES:
        small = _shrink_with_sips(path)
        if small is not None and len(small) < len(raw):
            raw, mime = small, "image/jpeg"
            _IMAGE_SHRUNK["shrunk"] += 1
        else:
            _IMAGE_SHRUNK["giveup"] += 1
    # 不缓存 data URI：单张最大 5MB+，缓存几千张就会吃满内存把进程拖死。
    return "data:%s;base64,%s" % (mime, base64.b64encode(raw).decode("ascii"))


# ---------------------------------------------------------------- 构造请求

def letters_for(n):
    return [chr(ord("A") + i) for i in range(n)]


def state_text(task, instruction, answers):
    """与官方模板同样的分段标记，便于和生成式 Judge 对照。"""
    parts = ["[The Start of User Instruction]", instruction, "[The End of User Instruction]"]
    if task == "score":
        parts += ["[The Start of Assistant's Answer]", answers[0],
                  "[The End of Assistant's Answer]"]
    else:
        for letter, ans in zip(letters_for(len(answers)), answers):
            parts += ["[The Start of Assistant %s's Answer]" % letter, ans,
                      "[The End of Assistant %s's Answer]" % letter]
    return "\n".join(parts)


def build_state(task, instruction, answers, state_format):
    if state_format == "fields":
        state = {"instruction": instruction}
        if task == "score":
            state["answer"] = answers[0]
        else:
            for letter, ans in zip(letters_for(len(answers)), answers):
                state["assistant_%s" % letter] = ans
        return state
    return {"content": state_text(task, instruction, answers)}


def build_questions(task, n_answers, batch_mode):
    if task == "score":
        return {"score": {"type": "score", "instructions": score_instruction(),
                          "criteria": list(SCORE_LEVELS)}}
    if task == "pair":
        return {"pair": {"type": "choice", "instructions": pair_instruction(),
                         "criteria": dict(PAIR_CRITERIA)}}
    letters = letters_for(n_answers)
    if batch_mode == "score":
        return {"score_%s" % x: {"type": "score",
                                 "instructions": batch_score_instruction(x, letters),
                                 "criteria": list(SCORE_LEVELS)} for x in letters}
    questions = {}
    for i, x in enumerate(letters):
        for y in letters[i + 1:]:
            questions["%s_vs_%s" % (x, y)] = {
                "type": "choice",
                "instructions": batch_pair_instruction(x, y, letters),
                "criteria": {x: "Assistant %s's response is better." % x,
                             y: "Assistant %s's response is better." % y},
            }
    return questions


def build_body(model, task, item, answers, args, with_image=True):
    if args.prompt_style == "official":
        text = official_prompt(task, item["instruction"], answers)
        questions = official_questions(task, len(answers))
        state_obj = {"content": text}
    else:
        state_obj = build_state(task, item["instruction"], answers, args.state_format)
        questions = build_questions(task, len(answers), args.batch_mode)
    if args.backend == "wemm":
        inputs = {"state": state_obj["content"] if "content" in state_obj and len(state_obj) == 1
                  else state_obj,
                  "questions": questions}
        if with_image and args.image_mode != "none":
            inputs["images"] = [image_data_uri(resolve_image(args.root, item["image_path"]))]
        return {"serverId": args.server_id, "inputs": inputs}
    body = {"model": model, "state": state_obj, "questions": questions}
    if with_image and args.image_mode != "none":
        uri = image_data_uri(resolve_image(args.root, item["image_path"]))
        if args.image_mode == "media":
            body["media"] = [{"type": "image", "data": uri}]
        elif args.image_mode == "state":
            body["state"][args.image_key] = uri
        elif args.image_mode == "state_list":
            body["state"]["images"] = [uri]
    return body


def redact(obj, limit=80):
    """打印请求体时把 base64 截短。"""
    if isinstance(obj, dict):
        return {k: redact(v, limit) for k, v in obj.items()}
    if isinstance(obj, list):
        return [redact(v, limit) for v in obj]
    if isinstance(obj, str) and obj.startswith("data:") and len(obj) > limit:
        return obj[:limit] + "...<%d chars>" % len(obj)
    return obj


# ---------------------------------------------------------------- 请求

_VENUS = threading.local()


def _venus_client(timeout):
    client = getattr(_VENUS, "client", None)
    if client is None:
        import logging
        from venus_api_base.config import Config
        from venus_api_base.http_client import HttpClient
        # http_client 在 INFO 级别打印完整响应，批量跑会刷屏。
        logging.getLogger().setLevel(logging.WARNING)
        sid, skey = os.environ.get("VENUS_SECRET_ID"), os.environ.get("VENUS_SECRET_KEY")
        if not sid or not skey:
            raise RuntimeError("backend=wemm 需要环境变量 VENUS_SECRET_ID / VENUS_SECRET_KEY")
        client = HttpClient(secret_id=sid, secret_key=skey,
                            config=Config(connect_timeout=30, read_timeout=timeout))
        _VENUS.client = client
    return client


def post_wemm(body, timeout, max_retry):
    """返回 {"answers", "usage", ...}，即 Venus 响应里的 result。"""
    payload = json.dumps(body)
    last = None
    for attempt in range(max_retry):
        try:
            ret = _venus_client(timeout).post(
                url=WEMM_URL, header={"Content-Type": "application/json"}, body=payload)
            if not ret:
                raise RuntimeError("空响应")
            if ret.get("code") not in (0, None) or ret.get("retCode") not in (0, None):
                raise RuntimeError("code=%s retCode=%s msg=%s" % (
                    ret.get("code"), ret.get("retCode"),
                    (ret.get("message") or ret.get("msg") or "")[:200]))
            result = ret.get("result") or {}
            if "answers" not in result:
                raise RuntimeError("响应缺少 result.answers：%s" % json.dumps(ret)[:300])
            # score 题会回传完整档位描述（legend），逐条落盘会让结果文件膨胀数倍，去掉。
            for ans in result["answers"].values():
                if isinstance(ans, dict):
                    ans.pop("legend", None)
            return result
        except Exception as exc:                      # noqa: BLE001
            last = str(exc)[:200]
            low = last.lower()
            if "429" in low or "too many requests" in low or "rate limit" in low:
                if attempt < max_retry - 1:
                    import random
                    time.sleep(min(30.0, 5.0 * (2 ** attempt)) + random.uniform(0, 1.5))
                    continue
                break
            if attempt < max_retry - 1:
                time.sleep(min(10.0, float(attempt + 1)))
                continue
            break
    raise RuntimeError("重试 %d 次仍失败: %s" % (max_retry, last))


def post_decision(body, args, max_retry=None):
    max_retry = max_retry or args.max_retry
    if args.backend == "wemm":
        return post_wemm(body, args.timeout, max_retry)
    return post_hyjev(body, args.timeout, max_retry)


def post_hyjev(body, timeout, max_retry):
    """429 按服务端 retry-after 精确退避（参考脚本实测是按 key 计速率的每秒桶）。"""
    payload = json.dumps(body).encode()
    last = None
    for attempt in range(max_retry):
        req = urllib.request.Request(
            HYJEV_URL, data=payload,
            headers={"Authorization": "Bearer " + HYJEV_TOKEN,
                     "Content-Type": "application/json"})
        try:
            return json.load(urllib.request.urlopen(req, timeout=timeout))
        except urllib.error.HTTPError as exc:
            last = "HTTP %s" % exc.code
            if exc.code < 500 and exc.code != 429:
                raise RuntimeError("%s: %s" % (last, exc.read()[:300]))
            if exc.code == 429:
                try:
                    wait = float(exc.headers.get("retry-after") or 1.0)
                except (TypeError, ValueError):
                    wait = 1.0
                time.sleep(min(wait, 10.0))
                continue
        except Exception as exc:                      # noqa: BLE001
            last = str(exc)[:160]
        time.sleep(min(10.0, float(attempt + 1)))
    raise RuntimeError("重试 %d 次仍失败: %s" % (max_retry, last))


# ---------------------------------------------------------------- 解析响应
# 服务端返回格式未完全确认，这里兼容几种常见形状；原始 answers 会落盘，便于事后重算。

def _normalize(probs):
    total = sum(max(0.0, p) for p in probs.values())
    if total <= 0:
        raise ValueError("概率全为 0")
    return {k: max(0.0, v) / total for k, v in probs.items()}


def _prob_items(raw):
    """把 probabilities 统一成 [(key, prob)]：dict、list[float]、list[{option, probability}]。"""
    if isinstance(raw, dict):
        return [(str(k), float(v)) for k, v in raw.items()]
    if isinstance(raw, list):
        out = []
        for i, v in enumerate(raw):
            if isinstance(v, dict):
                key = v.get("option", v.get("label", v.get("choice", v.get("level", i))))
                val = v.get("probability", v.get("prob", v.get("p")))
                out.append((str(key), float(val)))
            else:
                out.append((str(i), float(v)))
        return out
    return []


def parse_choice(answer, options):
    raw = answer.get("probabilities", answer.get("probs"))
    items = _prob_items(raw)
    probs = {}
    if items:
        lower = {o.lower(): o for o in options}
        keys = [k for k, _ in items]
        if all(k.isdigit() for k in keys) and len(items) == len(options):
            probs = {options[int(k)]: v for k, v in items if int(k) < len(options)}
        else:
            for k, v in items:
                opt = k if k in options else lower.get(k.lower())
                if opt is not None:
                    probs[opt] = probs.get(opt, 0.0) + v
    if not probs:
        choice = answer.get("choice")
        if choice in options:
            probs = {o: 1.0 if o == choice else 0.0 for o in options}
    if not probs:
        raise ValueError("无法从响应中读出选项概率：%r" % (answer,))
    for o in options:
        probs.setdefault(o, 0.0)
    return _normalize(probs)


def parse_score(answer, levels, index_base):
    """返回 (期望分 1..K, 档位概率列表或 None)。"""
    k = len(levels)
    items = _prob_items(answer.get("probabilities", answer.get("probs")))
    probs = None
    if items:
        keys = [key for key, _ in items]
        if all(key.isdigit() for key in keys):
            idx = [int(key) for key in keys]
            base = 1 if (min(idx) == 1 and max(idx) == k) else 0
            probs = [0.0] * k
            for key, v in items:
                pos = int(key) - base
                if 0 <= pos < k:
                    probs[pos] += v
        else:
            lookup = {lvl: i for i, lvl in enumerate(levels)}
            lookup.update({lvl.split(":")[0].strip(): i for i, lvl in enumerate(levels)})
            probs = [0.0] * k
            for key, v in items:
                if key in lookup:
                    probs[lookup[key]] += v
        if sum(probs) > 0:
            total = sum(probs)
            probs = [p / total for p in probs]
            return sum((i + 1) * p for i, p in enumerate(probs)), probs
    value = answer.get("score")
    if isinstance(value, (int, float)):
        return float(value) + (1.0 if index_base == 0 else 0.0), None
    raise ValueError("无法从响应中读出评分：%r" % (answer,))


def ranking_from_scores(scores, letters):
    """分数高者在前；同分按字母序，保证可复现。"""
    order = sorted(range(len(letters)), key=lambda i: (-scores[i], i))
    return "".join(letters[i] for i in order)


# ---------------------------------------------------------------- 单条打分

def judge_item(item, args, model):
    task = item["task"]
    usage = collections.Counter()

    def call(answers):
        data = post_decision(build_body(model, task, item, answers, args), args)
        for k, v in (data.get("usage") or {}).items():
            if isinstance(v, (int, float)):
                usage[k] += v
        return data["answers"]

    if args.prompt_style == "official":
        raw = call(item["answers"])
        if task == "batch":
            letters = letters_for(len(item["answers"]))
            pref = {}
            for x, y in itertools.combinations(letters, 2):
                pref[(x, y)] = parse_choice(raw["%s_vs_%s" % (x, y)], [x, y])[x]
            ranking, borda = aggregate_pairwise(letters, pref)
            return {"pred": {"ranking": ranking, "borda": borda,
                             "ranking_borda": ranking_from_scores(
                                 [borda[x] for x in letters], letters),
                             "pairwise": {"%s>%s" % k: v for k, v in pref.items()}},
                    "raw": raw, "usage": dict(usage)}
        ans = raw["judgement"]
        if task == "score":
            levels = ["[[%d]]" % i for i in range(1, 6)]
            expected, probs = parse_score(ans, levels, args.score_index_base)
            return {"pred": {"score": expected, "level_probs": probs}, "raw": raw,
                    "usage": dict(usage)}
        if task == "pair":
            probs = parse_choice(ans, ["A", "B", "C"])
            label = max(("A", "B", "C"), key=lambda k: (probs[k], -"ABC".index(k)))
            return {"pred": {"probs": probs, "label": label}, "raw": raw,
                    "usage": dict(usage)}
        raise AssertionError("unreachable")

    if task == "score":
        raw = call(item["answers"])
        expected, probs = parse_score(raw["score"], SCORE_LEVELS, args.score_index_base)
        pred = {"score": expected, "level_probs": probs}
        return {"pred": pred, "raw": raw, "usage": dict(usage)}

    if task == "pair":
        raw = call(item["answers"])
        probs = parse_choice(raw["pair"], ["A", "B", "C"])
        result = {"raw": raw}
        if args.pair_swap:
            raw_sw = call(list(reversed(item["answers"])))
            sw = parse_choice(raw_sw["pair"], ["A", "B", "C"])
            sw_back = {"A": sw["B"], "B": sw["A"], "C": sw["C"]}
            result["raw_swapped"] = raw_sw
            result["probs_ab"], result["probs_swapped"] = probs, sw_back
            probs = {k: (probs[k] + sw_back[k]) / 2 for k in probs}
        label = max(("A", "B", "C"), key=lambda k: (probs[k], -"ABC".index(k)))
        result["pred"] = {"probs": probs, "label": label}
        result["usage"] = dict(usage)
        return result

    letters = letters_for(len(item["answers"]))
    raw = call(item["answers"])
    if args.batch_mode == "score":
        scores = [parse_score(raw["score_%s" % x], SCORE_LEVELS, args.score_index_base)[0]
                  for x in letters]
    else:
        scores = [0.0] * len(letters)
        for i, x in enumerate(letters):
            for j in range(i + 1, len(letters)):
                y = letters[j]
                p = parse_choice(raw["%s_vs_%s" % (x, y)], [x, y])
                scores[i] += p[x]
                scores[j] += p[y]
    pred = {"scores": dict(zip(letters, scores)),
            "ranking": ranking_from_scores(scores, letters)}
    return {"pred": pred, "raw": raw, "usage": dict(usage)}


# ---------------------------------------------------------------- 指标

def pearson(xs, ys):
    n = len(xs)
    if n < 3:
        return None
    mx, my = sum(xs) / n, sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    syy = sum((y - my) ** 2 for y in ys)
    if sxx == 0 or syy == 0:
        return None
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / math.sqrt(sxx * syy)


def levenshtein(a, b):
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def norm_levenshtein(a, b):
    denom = max(len(a), len(b))
    return levenshtein(a, b) / denom if denom else 0.0


def _mean(values):
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else None


def _round(obj, nd=4):
    if isinstance(obj, float):
        return round(obj, nd)
    if isinstance(obj, dict):
        return {k: _round(v, nd) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_round(v, nd) for v in obj]
    return obj


def compute_metrics(task, items, preds):
    rows = [(it, preds[it["key"]]) for it in items
            if it["key"] in preds and it["human"] is not None]
    by_ds = collections.defaultdict(list)
    for it, pr in rows:
        by_ds[it["dataset"]].append((it, pr))
    out = {"task": task, "n_items": len(items), "n_scored": len(preds),
           "n_evaluated": len(rows),
           "n_unlabeled": sum(1 for it in items if it["human"] is None)}

    if task == "score":
        per = {}
        for ds, rs in sorted(by_ds.items()):
            per[ds] = {"n": len(rs),
                       "pearson": pearson([pr["score"] for _, pr in rs],
                                          [float(it["human"]) for it, _ in rs]),
                       "pearson_argmax": pearson(
                           [float(1 + max(range(5), key=lambda i: pr["level_probs"][i]))
                            if pr.get("level_probs") else pr["score"] for _, pr in rs],
                           [float(it["human"]) for it, _ in rs])}
        out["per_dataset"] = per
        out["pearson_macro"] = _mean([v["pearson"] for v in per.values()])
        out["pearson_argmax_macro"] = _mean([v["pearson_argmax"] for v in per.values()])
        out["pearson_micro"] = pearson([pr["score"] for _, pr in rows],
                                       [float(it["human"]) for it, _ in rows])
        out["primary"] = {"pearson_macro": out["pearson_macro"],
                          "pearson_argmax_macro": out["pearson_argmax_macro"]}
        return out

    if task == "pair":
        def acc(rs, strict=False):
            w_tie = [pr["label"] == it["human"] for it, pr in rs]
            no_tie = [(it, pr) for it, pr in rs if it["human"] in ("A", "B")]
            if strict:
                wo = [pr["label"] == it["human"] for it, pr in no_tie]
            else:
                wo = [("A" if pr["probs"]["A"] >= pr["probs"]["B"] else "B") == it["human"]
                      for it, pr in no_tie]
            return (sum(w_tie) / len(w_tie) if w_tie else None,
                    sum(wo) / len(wo) if wo else None, len(no_tie))

        per = {}
        for ds, rs in sorted(by_ds.items()):
            w, wo, n_wo = acc(rs)
            _, wo_strict, _ = acc(rs, strict=True)
            per[ds] = {"n": len(rs), "acc_w_tie": w, "acc_wo_tie": wo,
                       "acc_wo_tie_strict": wo_strict, "n_wo_tie": n_wo}
        w, wo, n_wo = acc(rows)
        _, wo_strict, _ = acc(rows, strict=True)
        out["per_dataset"] = per
        out["acc_w_tie_macro"] = _mean([v["acc_w_tie"] for v in per.values()])
        out["acc_wo_tie_macro"] = _mean([v["acc_wo_tie"] for v in per.values()])
        out["acc_w_tie_micro"], out["acc_wo_tie_micro"] = w, wo
        out["acc_wo_tie_strict_micro"] = wo_strict
        out["pred_distribution"] = dict(collections.Counter(pr["label"] for _, pr in rows))
        out["human_distribution"] = dict(collections.Counter(it["human"] for it, _ in rows))
        out["primary"] = {"acc_w_tie_macro": out["acc_w_tie_macro"],
                          "acc_wo_tie_macro": out["acc_wo_tie_macro"]}
        return out

    # batch：人工排序长度与候选数不一致的条目（数据里约 75 条）照常计入，另给一致子集。
    per = {}
    for ds, rs in sorted(by_ds.items()):
        dists = [norm_levenshtein(pr["ranking"], it["human"]) for it, pr in rs]
        per[ds] = {"n": len(rs), "norm_levenshtein": _mean(dists),
                   "top1_acc": _mean([float(pr["ranking"][:1] == it["human"][:1])
                                      for it, pr in rs])}
    consistent = [(it, pr) for it, pr in rows if len(it["human"]) == len(it["answers"])]
    out["per_dataset"] = per
    out["norm_levenshtein_macro"] = _mean([v["norm_levenshtein"] for v in per.values()])
    out["norm_levenshtein_micro"] = _mean([norm_levenshtein(pr["ranking"], it["human"])
                                           for it, pr in rows])
    out["norm_levenshtein_consistent_subset"] = _mean(
        [norm_levenshtein(pr["ranking"], it["human"]) for it, pr in consistent])
    out["n_consistent_subset"] = len(consistent)
    out["exact_match"] = _mean([float(pr["ranking"] == it["human"]) for it, pr in rows])
    out["primary"] = {"norm_levenshtein_macro (lower is better)":
                      out["norm_levenshtein_macro"]}
    return out


def print_metrics(m):
    print("\n== %s：评测 %d 条（打分 %d / 总 %d，无人工标签 %d）"
          % (m["task"], m["n_evaluated"], m["n_scored"], m["n_items"], m["n_unlabeled"]))
    for ds, v in m.get("per_dataset", {}).items():
        cells = ", ".join("%s=%s" % (k, ("%.4f" % x) if isinstance(x, float) else x)
                          for k, x in v.items())
        print("  %-18s %s" % (ds, cells))
    for k, v in m["primary"].items():
        print("  ▶ %s = %s" % (k, ("%.4f" % v) if isinstance(v, float) else v))


# ---------------------------------------------------------------- 主流程

def load_preds(path):
    """resume / 重算用：只收成功的条目，同 key 多行以最后一条为准。"""
    preds, raws = {}, {}
    if not os.path.exists(path):
        return preds, raws
    for rec in load_jsonl(path):
        key = rec.get("key")
        if not key:
            continue
        if rec.get("error") or "pred" not in rec:
            preds.pop(key, None)
        else:
            preds[key] = rec["pred"]
            raws[key] = rec
    return preds, raws


def select_items(items, args):
    if args.datasets:
        wanted = set(args.datasets)
        items = [it for it in items if it["dataset"] in wanted]
    if args.labeled_only:
        items = [it for it in items if it["human"] is not None]
    if args.seed is not None:
        items = list(items)
        random.Random(args.seed).shuffle(items)
    if args.limit:
        items = items[:args.limit]
    return sorted(items, key=lambda it: it["line"])


def run_probe(task, items, args, model):
    item = next(it for it in items if it["human"] is not None)
    print("\n== probe %s：%s（数据集 %s，人工标签 %s）"
          % (task, item["key"], item["dataset"], item["human"]))
    responses = {}
    for label, with_image in (("带图", True), ("不带图", False)):
        body = build_body(model, task, item, item["answers"], args, with_image=with_image)
        t0 = time.time()
        try:
            data = post_decision(body, args, max_retry=3)
        except Exception as exc:                      # noqa: BLE001
            print("  [%s] 失败：%s" % (label, exc))
            continue
        responses[label] = data
        print("  [%s] %.2fs 原始响应：" % (label, time.time() - t0))
        print("    " + json.dumps(data, ensure_ascii=False)[:1500])
    if len(responses) == 2:
        same = responses["带图"].get("answers") == responses["不带图"].get("answers")
        print("  带图与不带图的 answers %s" % (
            "完全相同 —— 服务端很可能没有读到图像，换一种 --image-mode 再试" if same
            else "不同 —— 图像对判断有影响"))


def run_task(task, args, model, out_dir):
    all_items, data_path = load_items(args.root, task)
    items = select_items(all_items, args)
    print("\n[%s] 数据 %d 条，本次选中 %d 条" % (task, len(all_items), len(items)))

    if args.dry_run:
        body = build_body(model, task, items[0], items[0]["answers"], args)
        print(json.dumps(redact(body), ensure_ascii=False, indent=2)[:6000])
        return None
    if args.probe:
        run_probe(task, items, args, model)
        return None

    pred_path = os.path.join(out_dir, "%s.jsonl" % task)
    preds, _ = load_preds(pred_path) if (args.resume or args.metrics_only) else ({}, {})
    if not args.metrics_only:
        if os.path.exists(pred_path) and not args.resume:
            raise SystemExit("%s 已存在。续跑加 --resume，重跑请换 --tag。" % pred_path)
        todo = [it for it in items if it["key"] not in preds]
        print("[%s] 已有 %d 条，待打分 %d 条" % (task, len(preds), len(todo)))
        stats = collections.Counter()
        if todo:
            with open(pred_path, "a", encoding="utf-8") as fh, \
                    concurrent.futures.ThreadPoolExecutor(args.workers) as pool:
                futures = {pool.submit(judge_item, it, args, model): it for it in todo}
                for i, fut in enumerate(concurrent.futures.as_completed(futures), 1):
                    it = futures[fut]
                    rec = {"key": it["key"], "line": it["line"], "id": it["id"],
                           "sub_id": it["sub_id"], "dataset": it["dataset"],
                           "human": it["human"]}
                    try:
                        rec.update(fut.result())
                        preds[it["key"]] = rec["pred"]
                        stats["ok"] += 1
                    except Exception as exc:          # noqa: BLE001
                        rec["error"] = str(exc)[:300]
                        stats["error"] += 1
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    fh.flush()
                    if i % 50 == 0 or i == len(todo):
                        print("  %d/%d  %s" % (i, len(todo), dict(stats)), flush=True)
        if stats["error"]:
            print("⚠ [%s] %d 条失败，已写入 %s；加 --resume 只补失败条目"
                  % (task, stats["error"], pred_path))

    metrics = compute_metrics(task, items, preds)
    metrics["data_file"] = os.path.abspath(data_path)
    metrics["data_sha1"] = file_sha1(data_path)
    with open(os.path.join(out_dir, "metrics_%s.json" % task), "w", encoding="utf-8") as fh:
        json.dump(_round(metrics), fh, ensure_ascii=False, indent=2)
    print_metrics(metrics)
    return metrics


def main():
    ap = argparse.ArgumentParser(description="JEV 决策模型 × MLLM-as-a-Judge（Score / Pair / Batch）")
    ap.add_argument("--backend", default="wemm", choices=("wemm", "hyjev"))
    ap.add_argument("--server-id", type=int, default=WEMM_SERVER_ID, help="wemm 的 Venus serverId")
    ap.add_argument("--task", default="all", choices=TASKS + ("all",))
    ap.add_argument("--model",
                    help="wemm 默认 jev（只用于命名产物目录）；hyjev 默认 hy_jev_35b，可选 hy_jev_27b")
    ap.add_argument("--tag", default="v1", help="产物目录后缀：<backend>_<model>_<tag>/")
    ap.add_argument("--root", default=ROOT_DEFAULT, help="MLLM-as-a-Judge 数据根目录")
    ap.add_argument("--out-root", help="默认 <root>/hyjev_eval/results")
    ap.add_argument("--image-mode",
                    choices=("inputs", "media", "state", "state_list", "none"),
                    help="wemm 默认 inputs；hyjev 默认 none（目前按纯文本模型使用）")
    ap.add_argument("--image-key", default="image", help="--image-mode state 时的字段名")
    ap.add_argument("--prompt-style", default="official", choices=("official", "adapted"),
                    help="official：state 为官方 No COT 提示逐字复刻，只问最终 Judgement（默认）；"
                         "adapted：早先的改写版（逐候选评分等）")
    ap.add_argument("--state-format", default="content", choices=("content", "fields"),
                    help="content：一段带分隔标记的文本（参考脚本已验证可用）；fields：分字段")
    ap.add_argument("--batch-mode", default="score", choices=("score", "pairwise"))
    ap.add_argument("--pair-swap", action="store_true",
                    help="Pair 再按 B/A 顺序问一次，概率换回后取平均（请求量翻倍）")
    ap.add_argument("--score-index-base", type=int, default=0, choices=(0, 1),
                    help="响应只有 score 数值、没有档位概率时，该数值从 0 还是 1 起算")
    ap.add_argument("--datasets", nargs="+", help="只跑这些 original_dataset")
    ap.add_argument("--labeled-only", action="store_true", default=True,
                    help="跳过无人工标签的条目（默认开启）")
    ap.add_argument("--include-unlabeled", dest="labeled_only", action="store_false")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--seed", type=int, help="设定后先打乱再取 --limit 条")
    ap.add_argument("--workers", type=int, default=4,
                    help="并发数。wemm 的限流未实测，先小并发；hyjev 实测约 6 qps/key")
    ap.add_argument("--timeout", type=float, default=180)
    ap.add_argument("--max-retry", type=int, default=40)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="只打印请求体，不联网")
    ap.add_argument("--probe", action="store_true", help="每类任务发一条，带图 / 不带图对比")
    ap.add_argument("--metrics-only", action="store_true", help="只用已落盘打分重算指标")
    args = ap.parse_args()

    args.root = os.path.abspath(args.root)
    if not os.path.isdir(os.path.join(args.root, "Benchmark")):
        raise SystemExit("%s 下没有 Benchmark/，用 --root 指定数据根目录" % args.root)
    if args.backend == "wemm":
        args.model = args.model or "jev"
        args.image_mode = args.image_mode or "inputs"
        if args.image_mode not in ("inputs", "none"):
            raise SystemExit("backend=wemm 只支持 --image-mode inputs / none")
        model, url = "WeMM-JEV (serverId %d)" % args.server_id, WEMM_URL
    else:
        args.model = args.model or "hy_jev_35b"
        args.image_mode = args.image_mode or "none"
        if args.image_mode == "inputs":
            raise SystemExit("backend=hyjev 不支持 --image-mode inputs")
        model, url = HY_JEV_MODELS.get(args.model, args.model), HYJEV_URL
    tasks = TASKS if args.task == "all" else (args.task,)

    arm = "%s_%s_%s%s" % (args.backend, args.model.replace("/", "_"),
                          "" if args.prompt_style == "official" else "adapted_", args.tag)
    out_root = args.out_root or os.path.join(args.root, "hyjev_eval", "results")
    out_dir = os.path.join(out_root, arm)
    if not (args.dry_run or args.probe):
        os.makedirs(out_dir, exist_ok=True)
    print("模型 %s  服务 %s  图像 %s  产物 %s"
          % (model, url, args.image_mode,
             "（dry-run / probe 不落盘）" if (args.dry_run or args.probe) else out_dir))
    if args.image_mode == "none":
        print("⚠ --image-mode none：不传图，结果对应原论文的 No Figure 设置")

    summary = {}
    for task in tasks:
        metrics = run_task(task, args, model, out_dir)
        if metrics:
            summary[task] = metrics["primary"]

    if args.dry_run or args.probe:
        return
    meta_path = os.path.join(out_dir, "meta.json")
    meta = {}
    if os.path.exists(meta_path):
        with open(meta_path, encoding="utf-8") as fh:
            meta = json.load(fh)
    run_args = {k: v for k, v in vars(args).items() if k != "root"}
    if args.metrics_only:
        # 只重算指标时不覆盖打分时的配置，否则 meta 记录的图像模式等会与实际打分不符。
        meta["last_metrics_args"] = run_args
    else:
        meta.setdefault("runs", []).append(
            {"at": datetime.datetime.now().isoformat(timespec="seconds"),
             "tasks": list(tasks), "args": run_args})
    meta.update({
        "arm": arm, "model": model, "url": url,
        "updated_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "root": args.root,
        "pair_tie_rule": "argmax(P(A), P(B), P(C))，未调阈值",
        "wo_tie_rule": "人工标签为 A/B 的样本；预测取 P(A) 与 P(B) 较大者",
        # 分数来自 API，同一输入可能抖动；换 --tag 再跑一遍后填入两次差值。
        "reproduction_floor": meta.get("reproduction_floor"),
    })
    meta.setdefault("summary", {}).update(_round(summary))
    with open(meta_path, "w", encoding="utf-8") as fh:
        json.dump(meta, fh, ensure_ascii=False, indent=2)
    print("\n汇总：%s" % json.dumps(_round(summary), ensure_ascii=False))
    print("meta → %s" % meta_path)


if __name__ == "__main__":
    main()
