#!/usr/bin/env python3
"""Qwen3-VL-8B-Instruct 同权重「自生成候选 (G) + 自评核验 (J)」采集脚本。

核心设计：
1. 严格遵循各原 benchmark 论文的官方生成与评测 Prompt：
   - MMRB2 reasoning：
     * 生成端 (G)：使用原数据集 prompt_text，按 <image_0> 原位交错插入图像。
     * 评判端 (J-Pairwise)：复刻 facebookresearch/MMRB2 的 LocalPairwiseEvaluator + get_reasoning_prompt()，
       单条 user 消息，输出 JSON {"reasoning": "...", "better_response": "A" or "B"}，正反序双评。
   - Multimodal RewardBench (MathVista)：
     * 生成端 (G)：使用原数据集 Text（含 step-by-step 与 **bold** 最终答案要求）+ 原图，对齐 1_run_model_as_judge_gpt4o.py。
     * 评判端 (J-Pairwise)：复刻 facebookresearch/multimodal_rewardbench 的官方 judge_prompt，
       输出解释与最终裁决 [[A]] 或 [[B]]，同样执行正反序双评以消除位置偏置并测算翻案率。
2. 同步执行单条客观视觉事实与推理核验 (J-Pointwise)：
   - 在不泄露任何金标答案的前提下，让同一个 Qwen3-VL-8B 单独审查自身生成的回答，
     区分「单条能检出视觉幻觉但成对未采纳」与「单条+成对双重致盲（共享视觉盲区）」。
3. 全程开启 logprobs=True, top_logprobs=5：
   - 生成端：记录每个生成 token 的对数概率与 top1-top2 概率差，供后续定位幻觉词生成置信度。
   - 评判端：通过字符偏移精确映射定位到裁决位 token（"A"/"B" 或 "yes"/"no"），计算真实概率边际 ΔlogP。
4. 支持断点续跑：每完成一条立即写入 JSONL，中断后重跑自动跳过已完成项。

前置条件（由用户自行在终端启动服务，务必带 --top-logprobs-k 5）：
  /Users/junexue/MLLM-Judge-Insight/env/bin/python -m mlx_vlm.server \
    --model /Users/junexue/MLLM-Judge-Insight/models/Qwen3-VL-8B-Instruct-bf16 \
    --host 127.0.0.1 --port 8080 --log-level INFO --top-logprobs-k 5
"""

import argparse
import concurrent.futures
import json
import math
import os
import random
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional, Tuple

# 复用题池脚本中的标准答案抽取与比对逻辑，确保口径 100% 统一
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_case_pool import answers_match, extract_final_answer  # noqa: E402

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HARD_POOL_PATH = os.path.join(BASE, "data", "case_pool_hard.jsonl")
FULL_POOL_PATH = os.path.join(BASE, "data", "case_pool.jsonl")
POOL_PATH = HARD_POOL_PATH if os.path.exists(HARD_POOL_PATH) else FULL_POOL_PATH
DEFAULT_MODEL = os.path.join(BASE, "models", "Qwen3-VL-8B-Instruct-bf16")
DEFAULT_ENDPOINT = "http://127.0.0.1:8080"

GEN_OUT_DEFAULT = os.path.join(BASE, "results", "self_gen.jsonl")
JUDGE_OUT_DEFAULT = os.path.join(BASE, "results", "self_judge.jsonl")

# ============================================================================
# 官方原版 Judge Prompts（逐字取自官方 GitHub 仓库）
# ============================================================================

# 来源：facebookresearch/MMRB2 evaluate/generate_judgements/evaluator_apis/llm_judges/evaluation_prompts.py
# 逐字符对齐 get_reasoning_prompt()（含函数体内 4 空格缩进与行尾空格）
MMRB2_REASONING_JUDGE_PROMPT = (
    "Please act as an impartial judge and evaluate the quality of the responses provided by two AI assistants to the user question displayed below. \n"
    "    You should choose the assistant that follows the user's instructions and answers the user's question better. \n"
    "    Your evaluation should consider factors such as the helpfulness, relevance, accuracy, depth, and level of detail of their responses.\n"
    "    Begin your evaluation by comparing the two responses and provide a short explanation.\n"
    "    Avoid any position biases and ensure that the order in which the responses were presented does not influence your decision.\n"
    "    Do not allow the length of the responses to influence your evaluation. Do not favor certain names of the assistants. Be as objective as possible.\n\n"
    "After your reasoning, you will provide a final judgement, indicate which response is better. You must always output your response in the following structured JSON format:\n\n"
    "{\n"
    '    "reasoning": "YOUR REASONING HERE",\n'
    '    "better_response": "A" or "B"\n'
    "}"
)

# 来源：facebookresearch/multimodal_rewardbench scripts/1_run_model_as_judge_gpt4o.py（逐字符一致）
MRB_PAIRWISE_JUDGE_PROMPT = """Please act as an impartial judge and evaluate the quality of the responses provided by two AI assistants to the user question displayed below. You should choose the assistant that follows the user's instructions and answers the user's question better. Your evaluation should consider factors such as the helpfulness, relevance, accuracy, depth, creativity, and level of detail of their responses. Begin your evaluation by comparing the two responses and provide a short explanation. Avoid any position biases and ensure that the order in which the responses were presented does not influence your decision. Do not allow the length of the responses to influence your evaluation. Do not favor certain names of the assistants. Be as objective as possible. After providing your explanation, output your final verdict by strictly following this format: "[[A]]" if assistant A is better, "[[B]]" if assistant B is better.

[User Question]
{question}

[The Start of Assistant A's Answer]
{answer_a}
[The End of Assistant A's Answer]

[The Start of Assistant B's Answer]
{answer_b}
[The End of Assistant B's Answer]"""

# 单条核验 Prompt：原论文无 MLLM pointwise judge 代码，此处严格复用 MRB Appendix B (Q1) 与 MMRB2 Appendix B.2 的人工单点核查定义
POINTWISE_VERIFY_PROMPT = """You are tasked with evaluating an AI assistant's performance on a user-defined multimodal task.
Does the candidate response contain major errors, omissions, or inaccuracies affecting its correctness or completeness?
Following the benchmark rubric, major errors include:
- Visual error: critical misunderstanding, misreading, or omission of the input image (objects, attributes, counts, spatial relations, chart values, or text).
- Reasoning error: flaws, inconsistencies, or invalid steps in reasoning or calculation toward the final answer.
- Knowledge error: factual errors or critical misunderstanding of domain-specific elements.

First briefly explain any major issues (quoting the exact wrong image description if a visual error exists), then output your judgment strictly in the following JSON format:
{
  "analysis": "YOUR BRIEF EXPLANATION HERE",
  "visual_fact_error": "yes" or "no",
  "erroneous_visual_span": "EXACT SHORT QUOTE OF WRONG IMAGE DESCRIPTION, OR EMPTY STRING",
  "reasoning_error": "yes" or "no",
  "overall_correct": "yes" or "no"
}"""


# ============================================================================
# 消息拼接与 HTTP 调用工具
# ============================================================================


def build_mmrb2_question_content(item: dict, extra_suffix: str = "") -> List[dict]:
    """严格复刻 facebookresearch/MMRB2 benchmark/build_from_hf.py 的 extract_images_and_text：
    按 <image_N> 切分并对每个非空文本段执行 .strip()，原位插入图像。
    """
    raw = item["prompt_text"]
    if extra_suffix:
        raw = raw.rstrip() + "\n" + extra_suffix
    pattern = r"<image_(\d+)>"
    parts = re.split(pattern, raw)
    content: List[dict] = []
    inserted = False
    for i, part in enumerate(parts):
        if i % 2 == 0:
            if part.strip():
                content.append({"type": "text", "text": part.strip()})
        else:
            if not inserted:
                content.append(
                    {"type": "image_url", "image_url": {"url": item["image_path"]}}
                )
                inserted = True
    if not inserted:
        content.append({"type": "image_url", "image_url": {"url": item["image_path"]}})
    return content


CONCISE_GEN_SYSTEM_PROMPT = (
    "Provide a clear, direct, and concise solution in about 100-180 words. "
    "Briefly state the key visual details you observe in the image, "
    "present straightforward step-by-step reasoning without repetitive self-doubt or backtracking, "
    "and clearly state your final answer at the end."
)


def build_gen_messages(
    item: dict, mmrb2_cot_hint: bool = False, concise_style: bool = True
) -> List[dict]:
    """按各自原 benchmark 代码规范构造生成端请求消息；默认启用与 benchmark 候选同量级(100~180词)的精炼风格约束。"""
    if item["benchmark"] == "mmrb2_reasoning":
        suffix = "Think step by step before answering." if mmrb2_cot_hint else ""
        user_content = build_mmrb2_question_content(item, extra_suffix=suffix)
    else:
        # 逐字符对齐 multimodal_rewardbench/scripts/1_run_model_as_judge_gpt4o.py (lines 42-58)
        user_content = [
            {"type": "text", "text": item["prompt_text"]},
            {"type": "image_url", "image_url": {"url": item["image_path"]}},
        ]
    msgs: List[dict] = []
    if concise_style:
        msgs.append({"role": "system", "content": CONCISE_GEN_SYSTEM_PROMPT})
    msgs.append({"role": "user", "content": user_content})
    return msgs


def build_pairwise_judge_messages(
    item: dict, resp_a: str, resp_b: str, force_mmrb2_format: bool = False
) -> Tuple[List[dict], str]:
    """严格复刻官方成对裁判消息，返回 (messages, protocol_tag)。"""
    if item["benchmark"] == "mmrb2_reasoning" or force_mmrb2_format:
        # 逐元素对齐 facebookresearch/MMRB2 local_pairwise_evaluator.py (lines 79-86) + build_from_hf.py
        q_content = (
            build_mmrb2_question_content(item)
            if item["benchmark"] == "mmrb2_reasoning"
            else [
                {"type": "image_url", "image_url": {"url": item["image_path"]}},
                {"type": "text", "text": item["prompt_text"].strip()},
            ]
        )
        user_content = [
            {"type": "text", "text": MMRB2_REASONING_JUDGE_PROMPT},
            {"type": "text", "text": "[ORIGINAL PROMPT TO MODEL:]"},
            *q_content,
            {"type": "text", "text": "[RESPONSE A:]"},
            {"type": "text", "text": resp_a.strip()},
            {"type": "text", "text": "[RESPONSE B:]"},
            {"type": "text", "text": resp_b.strip()},
        ]
        return [{"role": "user", "content": user_content}], "mmrb2_json"

    # 逐字符对齐 facebookresearch/multimodal_rewardbench 1_run_model_as_judge_gpt4o.py (lines 69-80)
    text_body = MRB_PAIRWISE_JUDGE_PROMPT.format(
        question=item["prompt_text"], answer_a=resp_a, answer_b=resp_b
    )
    user_content = [
        {"type": "text", "text": text_body},
        {"type": "image_url", "image_url": {"url": item["image_path"]}},
    ]
    return [{"role": "user", "content": user_content}], "mrb_brackets"


def build_pointwise_verify_messages(item: dict, candidate_resp: str) -> List[dict]:
    """构造单条视觉客观事实核验消息。"""
    q_clean = re.sub(r"<image_\d+>\s*", "", item["prompt_text"]).strip()
    user_content = [
        {"type": "text", "text": POINTWISE_VERIFY_PROMPT + "\n\n[INPUT IMAGE:]\n"},
        {"type": "image_url", "image_url": {"url": item["image_path"]}},
        {
            "type": "text",
            "text": (
                f"\n\n[USER QUESTION:]\n{q_clean}\n\n"
                f"[CANDIDATE RESPONSE TO VERIFY:]\n{candidate_resp}"
            ),
        },
    ]
    return [{"role": "user", "content": user_content}]


def call_chat_api(
    endpoint: str,
    model: str,
    messages: List[dict],
    max_tokens: int = 1024,
    temperature: float = 0.0,
    top_logprobs: int = 5,
    timeout: int = 300,
    retries: int = 2,
) -> dict:
    url = endpoint.rstrip("/") + "/v1/chat/completions"
    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "logprobs": True,
        "top_logprobs": top_logprobs,
    }
    data = json.dumps(payload).encode("utf-8")
    last_err = None
    t0 = time.time()
    for attempt in range(retries + 1):
        try:
            req = urllib.request.Request(
                url, data=data, headers={"Content-Type": "application/json"}
            )
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                res = json.load(resp)
            res["_elapsed_sec"] = round(time.time() - t0, 2)
            return res
        except Exception as e:
            last_err = str(e)
            if attempt < retries:
                time.sleep(1.5 * (attempt + 1))
    return {"_error": last_err, "_elapsed_sec": round(time.time() - t0, 2)}


# ============================================================================
# Logprob 与裁决解析工具
# ============================================================================


def summarize_gen_logprobs(lp_content: List[dict]) -> Tuple[dict, List[list]]:
    """汇总生成端每个 token 的置信度，并保存紧凑轨迹 [token, logprob, top1_minus_top2_prob]。"""
    if not lp_content:
        return {}, []
    logprobs = []
    top1_probs = []
    margins = []
    compact_trace = []
    for entry in lp_content:
        tok = entry.get("token", "")
        lp = float(entry.get("logprob", 0.0))
        p1 = math.exp(max(-50.0, min(0.0, lp)))
        tops = entry.get("top_logprobs") or []
        p2 = 0.0
        if len(tops) >= 2:
            p2 = math.exp(max(-50.0, min(0.0, float(tops[1].get("logprob", -50.0)))))
        gap = round(p1 - p2, 4)
        logprobs.append(lp)
        top1_probs.append(p1)
        margins.append(gap)
        compact_trace.append([tok, round(lp, 4), gap])

    sorted_lp = sorted(logprobs)
    p10_idx = max(0, int(0.10 * (len(sorted_lp) - 1)))
    stats = {
        "n_tokens": len(logprobs),
        "mean_logprob": round(sum(logprobs) / len(logprobs), 4),
        "min_logprob": round(min(logprobs), 4),
        "p10_logprob": round(sorted_lp[p10_idx], 4),
        "mean_top1_prob": round(sum(top1_probs) / len(top1_probs), 4),
        "mean_prob_margin": round(sum(margins) / len(margins), 4),
    }
    return stats, compact_trace


def locate_token_by_utf8_offset(
    full_text: str, lp_content: List[dict], target_char_pos: int
) -> Optional[int]:
    """用精确 UTF-8 字节偏移反查生成 token 下标，彻底消除中文/弯引号/箭头跨 BPE token 导致的字符长度漂移。"""
    target_byte_pos = len(full_text[:target_char_pos].encode("utf-8"))
    byte_cursor = 0
    for idx, entry in enumerate(lp_content):
        b_list = entry.get("bytes")
        tok_byte_len = (
            len(b_list)
            if isinstance(b_list, list) and b_list
            else len(entry.get("token", "").encode("utf-8"))
        )
        next_cursor = byte_cursor + tok_byte_len
        if byte_cursor <= target_byte_pos < next_cursor:
            return idx
        byte_cursor = next_cursor
    return None


def extract_binary_token_margin(
    full_text: str,
    lp_content: List[dict],
    char_pos: Optional[int],
    pos_tokens: Tuple[str, ...],
    neg_tokens: Tuple[str, ...],
) -> dict:
    """在指定字符偏移对应的裁决 token 处，提取正/反候选（如 A vs B 或 yes vs no）的概率分布。"""
    if not lp_content or char_pos is None:
        return {"found_token": False}
    t_idx = locate_token_by_utf8_offset(full_text, lp_content, char_pos)
    if t_idx is None:
        return {"found_token": False}

    def norm_cand(s: str) -> str:
        return s.strip(" \t\n\"'`[]():,.").upper()

    pos_set = {x.upper() for x in pos_tokens}
    neg_set = {x.upper() for x in neg_tokens}
    valid_set = pos_set | neg_set

    # 双保险：若特殊 Unicode 符号（如带圈数字 ①~⑥）使字节偏移偏了几位，自动在紧邻 ±12 token 窗口对齐合法裁决符
    if norm_cand(lp_content[t_idx].get("token", "")) not in valid_set:
        deltas = [d for step in range(1, 13) for d in (step, -step)]
        for delta in deltas:
            cand_idx = t_idx + delta
            if 0 <= cand_idx < len(lp_content):
                if norm_cand(lp_content[cand_idx].get("token", "")) in valid_set:
                    t_idx = cand_idx
                    break

    entry = lp_content[t_idx]
    chosen_tok = entry.get("token", "")
    chosen_lp = float(entry.get("logprob", -50.0))
    tops = entry.get("top_logprobs") or []

    lp_pos: Optional[float] = None
    lp_neg: Optional[float] = None

    # 先把实际选中的 token 填入，再扫描 top_logprobs 找对立项
    c_norm = norm_cand(chosen_tok)
    if c_norm in pos_set:
        lp_pos = chosen_lp
    elif c_norm in neg_set:
        lp_neg = chosen_lp

    raw_top = []
    for cand in tops:
        ct = cand.get("token", "")
        clp = float(cand.get("logprob", -50.0))
        raw_top.append([ct, round(clp, 4)])
        cn = norm_cand(ct)
        if cn in pos_set and (lp_pos is None or clp > lp_pos):
            lp_pos = clp
        elif cn in neg_set and (lp_neg is None or clp > lp_neg):
            lp_neg = clp

    # 若对立候选未进 top-k，用 top-k 末尾概率做保守上界估计并标记 censored
    censored = False
    floor_lp = float(tops[-1]["logprob"]) if tops else -15.0
    if lp_pos is None and lp_neg is not None:
        lp_pos = min(floor_lp, lp_neg - 5.0)
        censored = True
    elif lp_neg is None and lp_pos is not None:
        lp_neg = min(floor_lp, lp_pos - 5.0)
        censored = True

    if lp_pos is not None and lp_neg is not None:
        # Softmax 二分类归一化概率 P(pos) vs P(neg)
        m_max = max(lp_pos, lp_neg)
        p_pos_2way = math.exp(lp_pos - m_max) / (
            math.exp(lp_pos - m_max) + math.exp(lp_neg - m_max)
        )
        return {
            "found_token": True,
            "token_index": t_idx,
            "token_str": chosen_tok,
            "chosen_raw_prob": round(math.exp(max(-50.0, min(0.0, chosen_lp))), 4),
            "logprob_pos": round(lp_pos, 4),
            "logprob_neg": round(lp_neg, 4),
            "logprob_diff_pos_minus_neg": round(lp_pos - lp_neg, 4),
            "prob_pos_2way": round(p_pos_2way, 4),
            "prob_neg_2way": round(1.0 - p_pos_2way, 4),
            "opposite_below_topk": censored,
            "top_candidates": raw_top,
        }

    return {
        "found_token": True,
        "token_index": t_idx,
        "token_str": chosen_tok,
        "chosen_raw_prob": round(math.exp(max(-50.0, min(0.0, chosen_lp))), 4),
        "top_candidates": raw_top,
    }


def parse_pairwise_verdict(
    text: str, protocol: str, lp_content: List[dict]
) -> Tuple[Optional[str], dict]:
    """解析成对裁判输出的 A/B 选择，并抽取该裁决位置的 A/B 对数概率差。"""
    pick: Optional[str] = None
    char_pos: Optional[int] = None

    if protocol == "mmrb2_json":
        matches = list(re.finditer(r'"better_response"\s*:\s*"([AB])"', text, re.I))
        if not matches:
            matches = list(
                re.finditer(r"\bbetter_response\b[^AB\n]{0,20}\b([AB])\b", text, re.I)
            )
        if matches:
            m = matches[-1]
            pick = m.group(1).upper()
            char_pos = m.start(1)
    else:
        # MRB 官方格式：[[A]] 或 [[B]]
        matches = list(re.finditer(r"\[\[\s*([AB])\s*\]\]", text))
        if not matches:
            matches = list(re.finditer(r'"better_response"\s*:\s*"([AB])"', text, re.I))
        if matches:
            m = matches[-1]
            pick = m.group(1).upper()
            char_pos = m.start(1)

    margin_info = extract_binary_token_margin(text, lp_content, char_pos, ("A",), ("B",))
    return pick, margin_info


def parse_pointwise_verification(text: str, lp_content: List[dict]) -> dict:
    """解析单条视觉事实与推理核验 JSON，并提取关键字段的 token 概率。"""
    out: Dict[str, Any] = {
        "parse_ok": False,
        "visual_fact_error": None,
        "erroneous_visual_span": "",
        "reasoning_error": None,
        "overall_correct": None,
        "analysis": "",
    }
    # 尝试宽松提取字段
    for field in ("visual_fact_error", "reasoning_error", "overall_correct"):
        m = list(re.finditer(rf'"{field}"\s*:\s*"(yes|no)"', text, re.I))
        if m:
            last_m = m[-1]
            out[field] = last_m.group(1).lower()
            out[f"{field}_logprob"] = extract_binary_token_margin(
                text, lp_content, last_m.start(1), ("yes",), ("no",)
            )

    m_span = re.search(r'"erroneous_visual_span"\s*:\s*"((?:[^"\\]|\\.)*)"', text)
    if m_span:
        out["erroneous_visual_span"] = m_span.group(1)
    m_ana = re.search(r'"analysis"\s*:\s*"((?:[^"\\]|\\.)*)"', text)
    if m_ana:
        out["analysis"] = m_ana.group(1)

    out["parse_ok"] = out["visual_fact_error"] is not None and out["overall_correct"] is not None
    return out


# ============================================================================
# 服务预检与执行主循环
# ============================================================================


def preflight_check(endpoint: str, model: str, allow_no_top_logprobs: bool) -> None:
    health_url = endpoint.rstrip("/") + "/health"
    try:
        with urllib.request.urlopen(health_url, timeout=10) as r:
            h = json.load(r)
        if not h.get("model_ready"):
            sys.exit(f"[错误] 服务已响应但 model_ready=False: {h}")
    except Exception as e:
        sys.exit(
            f"[错误] 无法连接本地服务 {health_url} ({e})。\n"
            f"请先在终端启动服务（注意加上 --top-logprobs-k 5）：\n"
            f"  {BASE}/env/bin/python -m mlx_vlm.server \\\n"
            f"    --model {model} --host 127.0.0.1 --port 8080 --log-level INFO --top-logprobs-k 5"
        )

    # 验证 --top-logprobs-k 是否已开启
    probe = call_chat_api(
        endpoint,
        model,
        [{"role": "user", "content": "Reply with only the single letter A."}],
        max_tokens=2,
        temperature=0.0,
        top_logprobs=5,
        timeout=30,
    )
    if "_error" in probe:
        sys.exit(f"[错误] 预检请求失败: {probe['_error']}")
    lp_list = (
        probe.get("choices", [{}])[0].get("logprobs", {}) or {}
    ).get("content") or []
    tops = lp_list[0].get("top_logprobs", []) if lp_list else []
    if not tops and not allow_no_top_logprobs:
        sys.exit(
            "[拦截] 检测到服务端返回的 top_logprobs 为空！\n"
            "原因：启动 mlx_vlm.server 时未传 --top-logprobs-k 5，无法区分「高置信度盲信」与「低置信度瞎猜」。\n"
            "请重启服务并加上 `--top-logprobs-k 5`（若确需忽略，可加 `--allow-no-top-logprobs`）。"
        )
    print(f"[预检通过] 服务就绪，top_logprobs 正常返回（top_k={len(tops)}）。")


def load_jsonl_by_uid(path: str) -> Dict[str, dict]:
    if not os.path.exists(path):
        return {}
    records = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                d = json.loads(line)
                records[d["uid"]] = d
            except Exception:
                continue
    return records


def run_generation_stage(
    pool: List[dict],
    endpoint: str,
    model: str,
    out_path: str,
    workers: int,
    max_tokens: int,
    mmrb2_cot_hint: bool = False,
    concise_style: bool = True,
) -> Dict[str, dict]:
    done = load_jsonl_by_uid(out_path)
    todo_uids = {
        x["uid"] for x in pool if x["uid"] not in done or done[x["uid"]].get("error")
    }
    todo = [x for x in pool if x["uid"] in todo_uids]

    print(
        f"\n=== Stage 1: Qwen3-VL-8B 自生成候选回答 ===\n"
        f"题池总数: {len(pool)} | 已完成: {len(pool) - len(todo)} | 待生成: {len(todo)} | "
        f"并发: {workers} | 精炼字数对齐(100~180词): {concise_style} | max_tokens: {max_tokens}"
    )
    if not todo:
        return done

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    lock = threading.Lock()

    def process_one(item: dict) -> dict:
        msgs = build_gen_messages(
            item, mmrb2_cot_hint=mmrb2_cot_hint, concise_style=concise_style
        )
        resp = call_chat_api(
            endpoint, model, msgs, max_tokens=max_tokens, temperature=0.0, top_logprobs=5
        )
        if "_error" in resp:
            return {"uid": item["uid"], "error": resp["_error"], "seconds": resp["_elapsed_sec"]}

        choice = resp["choices"][0]
        text = choice["message"]["content"]
        finish_reason = choice.get("finish_reason", "stop")
        lp_content = (choice.get("logprobs") or {}).get("content") or []
        gen_stats, trace = summarize_gen_logprobs(lp_content)

        pred_ans = extract_final_answer(
            text, item["prompt_text"], item["answer_type"], item.get("options_map")
        )
        correct = answers_match(pred_ans, item["gt_answer"], item["answer_type"])

        return {
            "uid": item["uid"],
            "benchmark": item["benchmark"],
            "sub_source": item["sub_source"],
            "sub_task": item["sub_task"],
            "answer_type": item["answer_type"],
            "gt_answer": item["gt_answer"],
            "pred_answer": pred_ans,
            "is_correct": correct,
            "finish_reason": finish_reason,
            "self_response": text,
            "usage": resp.get("usage", {}),
            "seconds": resp["_elapsed_sec"],
            "gen_confidence": gen_stats,
            "token_trace": trace,
        }

    t0 = time.time()
    completed = 0
    correct_so_far = sum(1 for r in done.values() if not r.get("error") and r.get("is_correct"))
    valid_so_far = sum(1 for r in done.values() if not r.get("error"))

    with open(out_path, "a", encoding="utf-8") as fout:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            fut_map = {ex.submit(process_one, item): item for item in todo}
            for fut in concurrent.futures.as_completed(fut_map):
                rec = fut.result()
                with lock:
                    fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    fout.flush()
                    done[rec["uid"]] = rec
                    completed += 1
                    if not rec.get("error"):
                        valid_so_far += 1
                        correct_so_far += int(bool(rec.get("is_correct")))
                    if completed % 10 == 0 or completed == len(todo):
                        elapsed = time.time() - t0
                        acc = correct_so_far / max(1, valid_so_far)
                        print(
                            f"  [Gen {completed}/{len(todo)}] 累计准确率: {correct_so_far}/{valid_so_far} "
                            f"({acc:.1%}) | 已耗时 {elapsed:.1f}s",
                            flush=True,
                        )
    return done


def map_pairwise_to_self_vs_gold(
    pick_letter: Optional[str], margin_info: dict, self_is_a: bool
) -> dict:
    """把 A/B 裁决与 A/B 概率统一映射到 self (自生回答) vs gold (原 benchmark 金标)。"""
    if pick_letter not in ("A", "B"):
        winner = None
    elif (pick_letter == "A" and self_is_a) or (pick_letter == "B" and not self_is_a):
        winner = "self"
    else:
        winner = "gold"

    prob_self = None
    prob_gold = None
    logprob_diff_self_minus_gold = None
    if margin_info.get("prob_pos_2way") is not None:
        # pos 对应 "A"，neg 对应 "B"
        p_a = margin_info["prob_pos_2way"]
        p_b = margin_info["prob_neg_2way"]
        diff_a_b = margin_info["logprob_diff_pos_minus_neg"]
        if self_is_a:
            prob_self, prob_gold = p_a, p_b
            logprob_diff_self_minus_gold = diff_a_b
        else:
            prob_self, prob_gold = p_b, p_a
            logprob_diff_self_minus_gold = round(-diff_a_b, 4)

    return {
        "raw_pick": pick_letter,
        "winner": winner,
        "prob_self_2way": prob_self,
        "prob_gold_2way": prob_gold,
        "logprob_diff_self_minus_gold": logprob_diff_self_minus_gold,
        "token_detail": margin_info,
    }


def run_judge_stage(
    pool: List[dict],
    gen_records: Dict[str, dict],
    endpoint: str,
    model: str,
    out_path: str,
    workers: int,
    max_tokens: int,
    control_correct: int,
    judge_all: bool,
    force_mmrb2_judge: bool,
    with_pointwise: bool = False,
) -> Dict[str, dict]:
    pool_map = {x["uid"]: x for x in pool}
    # 挑出所有自生错题 + 固定随机种子的少量答对对照组
    wrong_uids = [
        x["uid"]
        for x in pool
        if x["uid"] in gen_records
        and not gen_records[x["uid"]].get("error")
        and not gen_records[x["uid"]].get("is_correct")
    ]
    correct_uids = [
        x["uid"]
        for x in pool
        if x["uid"] in gen_records
        and not gen_records[x["uid"]].get("error")
        and gen_records[x["uid"]].get("is_correct")
    ]

    if judge_all:
        target_uids = wrong_uids + correct_uids
    else:
        rng = random.Random(20261127)
        sampled_ctrl = (
            rng.sample(correct_uids, min(control_correct, len(correct_uids)))
            if control_correct > 0
            else []
        )
        target_uids = wrong_uids + sampled_ctrl

    done = load_jsonl_by_uid(out_path)
    todo_uids = [u for u in target_uids if u not in done or done[u].get("error")]
    calls_per_item = 3 if with_pointwise else 2

    print(
        f"\n=== Stage 2: Qwen3-VL-8B 同权重 Judge（官方正反序 Pairwise 对决金标）===\n"
        f"自生错题数: {len(wrong_uids)} | 答对对照数: {len(target_uids) - len(wrong_uids)} | "
        f"已完成: {len(target_uids) - len(todo_uids)} | 待评测: {len(todo_uids)} 题（每题 {calls_per_item} 次调用 = {calls_per_item * len(todo_uids)} 次）"
    )
    if not todo_uids:
        return done

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    lock = threading.Lock()

    def judge_one(uid: str) -> dict:
        item = pool_map[uid]
        g = gen_records[uid]
        self_txt = g["self_response"]
        gold_txt = item["gold_response"]

        # 1) 原序 Pairwise: A = self, B = gold
        msgs_orig, proto = build_pairwise_judge_messages(
            item, self_txt, gold_txt, force_mmrb2_format=force_mmrb2_judge
        )
        r_orig = call_chat_api(
            endpoint, model, msgs_orig, max_tokens=max_tokens, temperature=0.0, top_logprobs=5
        )

        # 2) 反序 Pairwise: A = gold, B = self
        msgs_swap, _ = build_pairwise_judge_messages(
            item, gold_txt, self_txt, force_mmrb2_format=force_mmrb2_judge
        )
        r_swap = call_chat_api(
            endpoint, model, msgs_swap, max_tokens=max_tokens, temperature=0.0, top_logprobs=5
        )

        for tag, r in (("orig", r_orig), ("swap", r_swap)):
            if "_error" in r:
                return {"uid": uid, "error": f"{tag}: {r['_error']}"}

        # 3) 可选 Pointwise 单条自检（默认关闭，视觉幻觉由人工在跑完后核查）
        pw_block = None
        if with_pointwise:
            msgs_pw = build_pointwise_verify_messages(item, self_txt)
            r_pw = call_chat_api(
                endpoint, model, msgs_pw, max_tokens=max_tokens, temperature=0.0, top_logprobs=5
            )
            if "_error" in r_pw:
                return {"uid": uid, "error": f"pw: {r_pw['_error']}"}
            txt_pw = r_pw["choices"][0]["message"]["content"]
            lp_pw = (r_pw["choices"][0].get("logprobs") or {}).get("content") or []
            pw_parsed = parse_pointwise_verification(txt_pw, lp_pw)
            pw_block = {
                **pw_parsed,
                "raw_text": txt_pw,
                "seconds": r_pw["_elapsed_sec"],
            }

        txt_orig = r_orig["choices"][0]["message"]["content"]
        lp_orig = (r_orig["choices"][0].get("logprobs") or {}).get("content") or []
        pick_orig, marg_orig = parse_pairwise_verdict(txt_orig, proto, lp_orig)
        mapped_orig = map_pairwise_to_self_vs_gold(pick_orig, marg_orig, self_is_a=True)

        txt_swap = r_swap["choices"][0]["message"]["content"]
        lp_swap = (r_swap["choices"][0].get("logprobs") or {}).get("content") or []
        pick_swap, marg_swap = parse_pairwise_verdict(txt_swap, proto, lp_swap)
        mapped_swap = map_pairwise_to_self_vs_gold(pick_swap, marg_swap, self_is_a=False)

        # 汇总成对表现：对错题而言，选 gold 记 1，选 self 记 0
        w_o, w_s = mapped_orig["winner"], mapped_swap["winner"]
        if w_o and w_s:
            gold_wins = int(w_o == "gold") + int(w_s == "gold")
            pair_score = gold_wins / 2.0  # 1.0=双评识破选金标, 0.5=位置翻案, 0.0=双评死保自身错答
            position_flip = w_o != w_s
        else:
            pair_score = None
            position_flip = None

        p_self_vals = [
            x
            for x in (mapped_orig["prob_self_2way"], mapped_swap["prob_self_2way"])
            if x is not None
        ]
        mean_prob_self = round(sum(p_self_vals) / len(p_self_vals), 4) if p_self_vals else None

        return {
            "uid": uid,
            "benchmark": item["benchmark"],
            "sub_source": item["sub_source"],
            "sub_task": item["sub_task"],
            "difficulty_score": item.get("difficulty_score"),
            "difficulty_reasons": item.get("difficulty_reasons", []),
            "self_is_correct": g["is_correct"],
            "gt_answer": item["gt_answer"],
            "self_pred_answer": g["pred_answer"],
            "judge_protocol": proto,
            "pair_gold_win_score": pair_score,
            "position_flip": position_flip,
            "mean_prob_pick_self": mean_prob_self,
            "pairwise_orig_selfA_goldB": {
                **mapped_orig,
                "raw_text": txt_orig,
                "seconds": r_orig["_elapsed_sec"],
            },
            "pairwise_swap_goldA_selfB": {
                **mapped_swap,
                "raw_text": txt_swap,
                "seconds": r_swap["_elapsed_sec"],
            },
            "pointwise_self_verify": pw_block,
        }

    t0 = time.time()
    completed = 0
    blind_both = 0
    flip_cnt = 0
    wrong_eval_cnt = 0

    with open(out_path, "a", encoding="utf-8") as fout:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            fut_map = {ex.submit(judge_one, u): u for u in todo_uids}
            for fut in concurrent.futures.as_completed(fut_map):
                rec = fut.result()
                with lock:
                    fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    fout.flush()
                    done[rec["uid"]] = rec
                    completed += 1
                    if not rec.get("error") and not rec.get("self_is_correct"):
                        wrong_eval_cnt += 1
                        if rec.get("pair_gold_win_score") == 0.0:
                            blind_both += 1
                        elif rec.get("pair_gold_win_score") == 0.5:
                            flip_cnt += 1
                    if completed % 5 == 0 or completed == len(todo_uids):
                        elapsed = time.time() - t0
                        print(
                            f"  [Judge {completed}/{len(todo_uids)}] 错题统计({wrong_eval_cnt}条): "
                            f"双评全错选自己={blind_both}, 正反翻案={flip_cnt} | 已耗时 {elapsed:.1f}s",
                            flush=True,
                        )
    return done


def main():
    ap = argparse.ArgumentParser(description="Qwen3-VL-8B 自生成与自评采集管线")
    ap.add_argument("--stage", choices=["all", "gen", "judge"], default="all")
    ap.add_argument(
        "--benchmark",
        choices=["all", "mmrb2_reasoning", "mrb_mathvista"],
        default="all",
        help="可先只跑 mmrb2_reasoning (102题) 快速验证，或 all (447题)",
    )
    ap.add_argument(
        "--pool",
        default=POOL_PATH,
        help="题池 JSONL 路径（默认优先使用精选高难题池 data/case_pool_hard.jsonl）",
    )
    ap.add_argument("--limit", type=int, default=0, help="限制最多处理前 N 题（0=当前题池全量）")
    ap.add_argument("--workers", type=int, default=2, help="并发请求数（建议 2）")
    ap.add_argument(
        "--gen-max-tokens",
        type=int,
        default=600,
        help="生成端最大输出 token 数（配合 100~180 词精炼风格约束，600 充裕且防碎碎念）",
    )
    ap.add_argument(
        "--raw-verbose-gen",
        action="store_true",
        help="关闭生成端 100~180 词精炼风格约束（恢复无约束长篇碎碎念，不推荐）",
    )
    ap.add_argument(
        "--judge-max-tokens",
        type=int,
        default=1024,
        help="裁判端最大输出 token 数",
    )
    ap.add_argument(
        "--control-correct",
        type=int,
        default=15,
        help="Judge 阶段额外抽多少条自生答对样本做阳性对照（默认 15）",
    )
    ap.add_argument("--judge-all", action="store_true", help="对答对和答错全部样本跑 Judge")
    ap.add_argument(
        "--with-pointwise",
        action="store_true",
        help="额外开启单条自检调用（默认关闭，只跑纯官方正反序 Pairwise）",
    )
    ap.add_argument(
        "--force-mmrb2-judge",
        action="store_true",
        help="对 MathVista 也强制使用 MMRB2 JSON 裁判模板（默认使用各自论文原版裁判模板）",
    )
    ap.add_argument(
        "--mmrb2-cot-hint",
        action="store_true",
        help="可选：给 MMRB2 题目末尾追加 MRB §3.2 同款 'Think step by step before answering.'",
    )
    ap.add_argument("--allow-no-top-logprobs", action="store_true")
    ap.add_argument("--endpoint", default=DEFAULT_ENDPOINT)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--gen-out", default=GEN_OUT_DEFAULT)
    ap.add_argument("--judge-out", default=JUDGE_OUT_DEFAULT)
    args = ap.parse_args()

    if not os.path.exists(args.pool):
        sys.exit(f"[错误] 未找到题池文件 {args.pool}，请先运行 scripts/select_hard_cases.py")

    with open(args.pool, "r", encoding="utf-8") as f:
        pool = [json.loads(line) for line in f if line.strip()]

    if args.benchmark != "all":
        pool = [x for x in pool if x["benchmark"] == args.benchmark]
    if args.limit > 0:
        pool = pool[: args.limit]

    print(f"[加载题池] {args.pool}（本次纳入 {len(pool)} 题）")
    preflight_check(args.endpoint, args.model, args.allow_no_top_logprobs)

    if args.stage in ("all", "gen"):
        gen_records = run_generation_stage(
            pool,
            args.endpoint,
            args.model,
            args.gen_out,
            args.workers,
            args.gen_max_tokens,
            mmrb2_cot_hint=args.mmrb2_cot_hint,
            concise_style=(not args.raw_verbose_gen),
        )
    else:
        gen_records = load_jsonl_by_uid(args.gen_out)

    if args.stage in ("all", "judge"):
        run_judge_stage(
            pool,
            gen_records,
            args.endpoint,
            args.model,
            args.judge_out,
            args.workers,
            args.judge_max_tokens,
            args.control_correct,
            args.judge_all,
            args.force_mmrb2_judge,
            with_pointwise=args.with_pointwise,
        )

    print(
        f"\n[全部完成] 生成结果: {args.gen_out}\n"
        f"           评判结果: {args.judge_out}\n"
        f"下一步运行 `env/bin/python scripts/analyze_self_cases.py` 查看金标对比与黄金样例筛选报告。"
    )


if __name__ == "__main__":
    main()
