#!/usr/bin/env python3
"""Insight 3: list the minimum-bar checklist from the question text only.

The checklist is attached to the judge as written. No alignment, no per-answer status:
the judge reads the checklist and the answers itself. The only program step drops an
item that carries a number absent from the question text (614 once invented AC=3, BC=4).
"""

import json
import re

from schema import call_chat, squash

CHECKLIST_PROMPT = """你正在为一道题目列出“最低下限 Checklist”。只看题目文字，不看图片和任何候选回答。

列出 2 到 4 条必备的基础要求。候选回答漏掉其中任意一条，就不算把题目答完整：
1. 题目最终要回答的目标（求哪个量、选出选项、比较哪两个对象）；
2. 题干文字里明确写出的约束（单位、取整或保留位数、指定对象、输出形式）。

不要写出答案、正确选项、解题公式或中间结果，不要写题干里没有的数值。
不要写“推理要严谨、过程要详细”这类空泛要求。每条用一句简短中文。只返回 JSON。"""

CHECKLIST_SCHEMA = {
    "type": "object",
    "properties": {"checklist": {"type": "array", "items": {"type": "string"}}},
    "required": ["checklist"],
    "additionalProperties": False,
}

NUMBER_RE = re.compile(r"\d+(?:\.\d+)?")


def numbers_outside_question(item, question):
    allowed = set(NUMBER_RE.findall(question or ""))
    return [n for n in NUMBER_RE.findall(item) if n not in allowed]


def build_checklist(endpoint, model, question):
    resp = call_chat(
        endpoint,
        model,
        [{"role": "user", "content": CHECKLIST_PROMPT + f"\n\n[题目]\n{question}"}],
        schema=CHECKLIST_SCHEMA,
        schema_name="insight3_checklist",
        max_tokens=512,
    )
    raw = [squash(s) for s in json.loads(resp["text"]).get("checklist", []) if squash(s)]
    kept, dropped = [], []
    for item in raw:
        extra = numbers_outside_question(item, question)
        if extra:
            dropped.append({"item": item, "numbers": extra})
        else:
            kept.append(item)
    return {"checklist": kept[:4], "dropped": dropped, "finish_reason": resp.get("finish_reason")}
