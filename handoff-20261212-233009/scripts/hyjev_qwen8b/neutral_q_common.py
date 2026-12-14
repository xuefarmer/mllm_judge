#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""中性疑问单句小样本实验：提示常量、解析、冻结校验。

复用已冻结的 common.py（只读）；官方提示正文一个字不改。
"""
import hashlib
import json
import os
import re
import sys

from common import (BASE, OFFICIAL, PROTOCOL_PATH, TASK_DIR, sha256_file, sha256_text)

NQ_PROTOCOL_PATH = os.path.join(BASE, "formal", "hyjev_qwen8b_n1000", "protocol_neutral_q_v1.json")
NQ_FREEZE_PATH = os.path.join(BASE, "formal", "hyjev_qwen8b_n1000", "FREEZE_neutral_q.json")
NQ_SAMPLE_PATH = os.path.join(TASK_DIR, "neutral_q_sample.jsonl")
NQ_RESULT_DIR = os.path.join(BASE, "results", "hyjev_qwen8b_n1000", "neutral_q")

SEED = 20261206
TASK_QUOTA = {"score": 20, "pair": 30, "batch": 10}
MAX_PER_CANDIDATE = 4

# ---------------- 阶段 A：抽取视觉事实陈述 + 改写成中性疑问单句
EXTRACT_INSTRUCTION = """You are extracting checkable visual facts from one candidate answer.

The input has the original user instruction and ONE candidate answer. Do NOT see the image. Do NOT answer the original question. Do NOT judge answer quality.

Find at most 4 concrete statements in the candidate answer that assert something directly observable in the image. Choose the most important statements for verifying the answer, not every checkable detail; order them from most important to least important. Descriptive visual claims about objects, clothing, colors, people, scene elements, count, position/direction, visible text, shape, or presence/absence are exactly what we want - do NOT skip a candidate just because its claims are descriptive rather than numeric. Do NOT pick reasoning conclusions, arithmetic results, or subjective quality judgements ("more comprehensive", "well written").

For each statement, rewrite it into ONE short neutral question that can be answered from the image alone. The question must NOT contain the candidate's claimed value or any hint of the answer, must NOT embed whether the statement is true or false, and must NOT ask which answer is better.

Examples (format only, not answers to use):
claim "The swimmers are wearing one-piece swimsuits with high-waisted bottoms." -> question "What kind of swimsuits are the people in the image wearing?"
claim "There are three flowers near the stone wall." -> question "How many flowers are near the stone wall in the image?"

If the candidate contains at least one concrete visual description, produce at least one question.

Return ONLY JSON:
{"questions":[{"claim":"<the candidate's exact or near-exact visual-fact statement>","question":"<one neutral question>"}]}
If there is no qualifying statement, return {"questions":[]}."""

# ---------------- 阶段 C：独立带图回答单句
ANSWER_INSTRUCTION = """Answer the question using ONLY the image. Give one short direct answer. Do not explain, do not solve any other task, do not compare any answers. If the image does not allow a definite answer, output exactly UNDETERMINED."""

# ---------------- 阶段 D：矛盾判定
CONTRA_INSTRUCTION = """Two short pieces of text are given: a visual-fact claim from a candidate answer, and an independent answer obtained by looking at the image.

Decide whether the independent answer contradicts the claim.
Output exactly one word:
contradictory  - the independent answer gives a definite, incompatible value
consistent     - the independent answer agrees with the claim
undetermined   - the independent answer is UNDETERMINED, vague, or does not address the claim

Do not use outside knowledge. Do not judge which answer is better. Output only that word."""

REPORT_HEADER = "[Visual fact check report - observations only, no conclusions]"

PROMPT_CONSTANTS = {
    "EXTRACT_INSTRUCTION": EXTRACT_INSTRUCTION,
    "ANSWER_INSTRUCTION": ANSWER_INSTRUCTION,
    "CONTRA_INSTRUCTION": CONTRA_INSTRUCTION,
    "REPORT_HEADER": REPORT_HEADER,
}


def load_json(path):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def dump_json(path, obj):
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, ensure_ascii=False, indent=2)
        fh.write("\n")


def current_hashes(protocol):
    out = {"official_eval_hyjev.py": sha256_file(OFFICIAL.__file__ if hasattr(OFFICIAL, "__file__") and OFFICIAL.__file__ else os.path.join("/Users/junexue/Mllm-as-a-judge", "scripts", "eval_hyjev.py"))[:16],
           "prompt_constants": {k: sha256_text(v)[:16] for k, v in PROMPT_CONSTANTS.items()}}
    for rel in protocol["frozen_files"]:
        path = os.path.join(BASE, rel)
        if os.path.exists(path):
            out[rel] = sha256_file(path)[:16]
    return out


def require_freeze(protocol=None):
    protocol = protocol or load_json(NQ_PROTOCOL_PATH)
    if not os.path.exists(NQ_FREEZE_PATH):
        sys.exit("[拦截] 未找到 FREEZE_neutral_q.json，先用 build_neutral_q_tasks.py --freeze")
    f = load_json(NQ_FREEZE_PATH)
    now = current_hashes(protocol)
    changed = [k for k, v in now.items() if k in f["hashes"] and f["hashes"][k] != v]
    missing = [k for k in f["hashes"] if k not in now]
    if changed or missing:
        sys.exit("[拦截] 冻结后被改动：" + ", ".join(changed + ["缺失:" + k for k in missing]))
    return f


def text_messages(text, image=False, trailing=None):
    """mlx 后端输入：文本块 + 可选 image 占位 + 可选尾随文本块。"""
    content = [{"type": "text", "text": text}]
    if image:
        content.append({"type": "image"})
    if trailing:
        content.append({"type": "text", "text": trailing})
    return [{"role": "user", "content": content}]


def extract_messages(instruction, answer):
    body = ("%s\n\n[The Start of User Instruction]\n%s\n[The End of User Instruction]\n"
            "[The Start of Candidate Answer]\n%s\n[The End of Candidate Answer]"
            % (EXTRACT_INSTRUCTION, instruction, answer))
    return text_messages(body)


def answer_messages(question):
    return text_messages(ANSWER_INSTRUCTION, image=True, trailing="\n[Question]\n" + question + "\n[Short answer]")


def contra_messages(claim, independent):
    body = ("%s\n\n[Candidate claim]\n%s\n[Independent image answer]\n%s\n[One-word decision]"
            % (CONTRA_INSTRUCTION, claim, independent))
    return text_messages(body)


def judge_messages(official_prompt_text, report):
    """官方提示正文逐字不变，核验报告作为独立尾随文本块。"""
    return text_messages(official_prompt_text, image=True, trailing="\n\n" + report)


def parse_questions(raw):
    """阶段 A 解析，返回 [(claim, question)]，最多 MAX_PER_CANDIDATE 条。"""
    if not raw:
        return None
    obj = None
    try:
        obj = json.loads(raw)
    except (ValueError, TypeError):
        m = re.search(r"\{.*\}", raw, re.S)
        if m:
            try:
                obj = json.loads(m.group(0))
            except ValueError:
                return None
    if not isinstance(obj, dict) or not isinstance(obj.get("questions"), list):
        return None
    out = []
    for q in obj["questions"][:MAX_PER_CANDIDATE]:
        if isinstance(q, dict) and q.get("claim") and q.get("question"):
            out.append((str(q["claim"]).strip(), str(q["question"]).strip()))
    return out


def parse_answer(raw):
    if not raw:
        return None
    s = raw.strip()
    if not s:
        return None
    return s.splitlines()[0].strip()[:300]


def parse_contra(raw):
    if not raw:
        return None
    s = raw.strip().lower()
    for k in ("contradictory", "consistent", "undetermined"):
        if re.search(r"\b" + k + r"\b", s):
            return k
    return None


def build_report(entries):
    """entries: [{cand, claim, answer}]; 只收 contradictory，输出核验报告文本。"""
    if not entries:
        return REPORT_HEADER + "\nNo visual-fact contradiction detected.\n", 0
    lines = [REPORT_HEADER]
    for i, e in enumerate(entries, 1):
        lines.append("%d) Candidate %s claims: %s" % (i, e["cand"], e["claim"]))
        lines.append("   Independent image answer: %s" % e["answer"])
        lines.append("   These two are inconsistent.")
    lines.append("[End of visual fact check report]")
    return "\n".join(lines) + "\n", len(entries)
