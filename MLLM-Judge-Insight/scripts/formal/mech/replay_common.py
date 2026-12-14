#!/usr/bin/env python3
"""机制层实验公共模块：按 8080 服务端同一路径重建模型输入，供照抄前向使用。

路径与服务端 /v1/chat/completions 一致：
  _chat_message_to_prompt → _normalize_instruction_messages → apply_chat_template(num_images, enable_thinking=False)
  → prepare_inputs(processor, images, prompts, image_token_index, add_special_tokens=True)
"""

import json
import os
import re
import sys
from typing import Dict, List, Optional, Tuple

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from common import (  # noqa: E402
    BASE, MODEL_PATH, POOL_PATH, TASKS_PATH, build_gen_messages, build_judge_messages, read_jsonl,
)

from mlx_vlm.models.qwen3_vl import processing_qwen3_vl  # noqa: E402,F401  注册不依赖 torchvision 的处理器
from mlx_vlm.prompt_utils import apply_chat_template  # noqa: E402
from mlx_vlm.server.request_normalization import (  # noqa: E402
    _chat_message_to_prompt, _normalize_instruction_messages,
)
from mlx_vlm.utils import prepare_inputs  # noqa: E402

MECH_DIR = os.path.join(BASE, "results", "formal", "mech")
GEN_SUPP = os.path.join(BASE, "results", "formal", "gen_with_supp.jsonl")
JUDGE_SUPP = os.path.join(BASE, "results", "formal", "judge_with_supp.jsonl")
TASKS_SUPP = os.path.join(BASE, "results", "formal", "judge_tasks_supp_degenerate.jsonl")
IMAGE_TOKEN_ID = 151655


def to_server_messages(messages: List[dict]) -> Tuple[List[dict], List[str]]:
    images, processed = [], []
    for m in messages:
        if isinstance(m.get("content"), list) and m["role"] == "user":
            for it in m["content"]:
                if it.get("type") == "image_url":
                    images.append(it["image_url"]["url"])
                elif it.get("type") == "input_image":
                    images.append(it["image_url"])
        processed.append(_chat_message_to_prompt(m))
    _normalize_instruction_messages(processed)
    return processed, images


def build_prompt_inputs(processor, config, messages: List[dict]) -> Tuple[dict, str, List[str]]:
    processed, images = to_server_messages(messages)
    prompt = apply_chat_template(processor, config, processed, num_images=len(images), enable_thinking=False)
    inputs = prepare_inputs(
        processor, images=images or None, prompts=prompt, image_token_index=IMAGE_TOKEN_ID, add_special_tokens=True,
    )
    return inputs, prompt, images


def load_tasks() -> Dict[str, dict]:
    """task_id → 任务（含 resp_a/resp_b/image_paths）；补跑任务覆盖原任务。"""
    out = {t["task_id"]: t for t in read_jsonl(TASKS_PATH)}
    for t in read_jsonl(TASKS_SUPP):
        out[t["task_id"]] = t
    return out


def load_pool() -> Dict[str, dict]:
    return {x["uid"]: x for x in read_jsonl(POOL_PATH)}


def judge_messages_for(task: dict, pool: Dict[str, dict]) -> Tuple[List[dict], str]:
    return build_judge_messages(pool[task["uid"]], task["resp_a"], task["resp_b"], task["image_paths"])


def gen_messages_for(uid: str, pool: Dict[str, dict]) -> List[dict]:
    return build_gen_messages(pool[uid])


def verdict_char_pos(text: str, proto_tag: str) -> Tuple[Optional[str], Optional[int]]:
    """与 run_self_gen_and_judge.parse_pairwise_verdict 同一规则，返回 (pick, 字母在 text 中的字符偏移)。"""
    if proto_tag == "mmrb2_json":
        ms = list(re.finditer(r'"better_response"\s*:\s*"([AB])"', text, re.I))
        if not ms:
            ms = list(re.finditer(r"\bbetter_response\b[^AB\n]{0,20}\b([AB])\b", text, re.I))
    else:
        ms = list(re.finditer(r"\[\[\s*([AB])\s*\]\]", text))
        if not ms:
            ms = list(re.finditer(r'"better_response"\s*:\s*"([AB])"', text, re.I))
    if not ms:
        return None, None
    m = ms[-1]
    return m.group(1).upper(), m.start(1)


_BYTE_DEC = None


def _byte_decoder():
    """GPT-2 / Qwen 字节级 BPE 的标准 bytes↔unicode 映射。"""
    global _BYTE_DEC
    if _BYTE_DEC is None:
        bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
        cs = bs[:]
        n = 0
        for b in range(256):
            if b not in bs:
                bs.append(b)
                cs.append(256 + n)
                n += 1
        _BYTE_DEC = {chr(c): b for b, c in zip(bs, cs)}
    return _BYTE_DEC


def token_char_offsets(tokenizer, ids: List[int]) -> Tuple[str, List[Tuple[int, int]]]:
    """按字节级 BPE 精确还原：拼接各 token 原始字节 → UTF-8 解码；每个 token 的字符区间由字节偏移映射得到。
    跨 token 的多字节字符归属于其首字节所在 token。"""
    import bisect
    bd = _byte_decoder()
    special = set(getattr(tokenizer, "all_special_ids", []) or [])
    added = getattr(tokenizer, "added_tokens_decoder", {}) or {}
    toks = tokenizer.convert_ids_to_tokens([int(i) for i in ids])
    chunks = []
    for i, s in zip(ids, toks):
        i = int(i)
        if i in special or i in added:
            chunks.append(str(added[i]) .encode("utf-8") if i in added else tokenizer.decode([i]).encode("utf-8"))
        else:
            try:
                chunks.append(bytes(bd[c] for c in s))
            except KeyError:
                chunks.append(tokenizer.decode([i], skip_special_tokens=False).encode("utf-8"))
    blob = b"".join(chunks)
    text = blob.decode("utf-8", errors="replace")
    char_start_bytes = [i for i, x in enumerate(blob) if (x & 0xC0) != 0x80]
    if len(char_start_bytes) != len(text):  # 非法 UTF-8 时退化为逐字符编码长度
        char_start_bytes, b = [], 0
        for ch in text:
            char_start_bytes.append(b)
            b += len(ch.encode("utf-8"))
    offs = []
    pos = 0
    for c in chunks:
        b0, b1 = pos, pos + len(c)
        c0 = bisect.bisect_left(char_start_bytes, b0)
        c1 = bisect.bisect_left(char_start_bytes, b1)
        offs.append((c0, c1))
        pos = b1
    return text, offs


def char_span_to_tokens(offs: List[Tuple[int, int]], c0: int, c1: int, lo: int = 0, hi: Optional[int] = None) -> List[int]:
    hi = len(offs) if hi is None else hi
    return [i for i in range(lo, hi) if offs[i][1] > c0 and offs[i][0] < c1]
