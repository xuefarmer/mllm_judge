#!/usr/bin/env python3
"""正式实验（formal_v1）公共模块：路径、冻结校验、消息拼接、文本/图像变换、生成结果分类、并发执行。

本模块不加载模型；所有模型调用都走用户自行启动的本地 mlx_vlm 服务。
提示词与答案抽取直接从旧脚本导入，保证与开发集阶段逐字一致，并由冻结哈希锁定。
"""

import concurrent.futures
import hashlib
import json
import os
import re
import sys
import threading
import time
from typing import Callable, Dict, Iterable, List, Optional, Tuple

BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SCRIPTS = os.path.join(BASE, "scripts")
sys.path.insert(0, SCRIPTS)

from build_case_pool import (  # noqa: E402
    answers_match,
    extract_final_answer,
    normalize_num_or_str,
    parse_mc_options,
)
from run_self_gen_and_judge import (  # noqa: E402
    CONCISE_GEN_SYSTEM_PROMPT,
    MMRB2_REASONING_JUDGE_PROMPT,
    MRB_PAIRWISE_JUDGE_PROMPT,
    call_chat_api,
    parse_pairwise_verdict,
    summarize_gen_logprobs,
)

FORMAL_DIR = os.path.join(BASE, "formal")
PROTOCOL_PATH = os.path.join(FORMAL_DIR, "protocol_v1.json")
FREEZE_PATH = os.path.join(FORMAL_DIR, "FREEZE.json")
PREFLIGHT_PATH = os.path.join(FORMAL_DIR, "preflight_report.json")
DEVIATIONS_PATH = os.path.join(FORMAL_DIR, "deviations.jsonl")

DATA_DIR = os.path.join(BASE, "data", "formal")
POOL_PATH = os.path.join(DATA_DIR, "formal_pool.jsonl")
DEV_UIDS_PATH = os.path.join(DATA_DIR, "dev_uids.json")
SWAP_MAP_PATH = os.path.join(DATA_DIR, "swap_map.json")
SMOKE_MULTI_PATH = os.path.join(DATA_DIR, "smoke_multiimage.jsonl")
IMG_DIR = os.path.join(DATA_DIR, "images")
GRAY_DIR = os.path.join(DATA_DIR, "gray")

RESULTS_DIR = os.path.join(BASE, "results", "formal")
GEN_PATH = os.path.join(RESULTS_DIR, "gen.jsonl")
TASKS_PATH = os.path.join(RESULTS_DIR, "judge_tasks.jsonl")
JUDGE_PATH = os.path.join(RESULTS_DIR, "judge.jsonl")
ANALYSIS_PATH = os.path.join(RESULTS_DIR, "analysis_v1.json")

ANNOT_DIR = os.path.join(BASE, "annotation")
LABELS_PATH = os.path.join(ANNOT_DIR, "formal_labels.json")

MODEL_PATH = os.path.join(BASE, "models", "Qwen3-VL-8B-Instruct-bf16")
ENDPOINT = "http://127.0.0.1:8080"
SEED = 20261128

PROMPT_HASHES = {
    "CONCISE_GEN_SYSTEM_PROMPT": "47ddd8f4f5de338b",
    "MMRB2_REASONING_JUDGE_PROMPT": "08ddbf911cb78348",
    "MRB_PAIRWISE_JUDGE_PROMPT": "647abec63f21f930",
}


# ============================================================================
# 通用 I/O 与冻结校验
# ============================================================================


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def read_jsonl(path: str) -> List[dict]:
    if not os.path.exists(path):
        return []
    out = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    return out


def write_jsonl(path: str, rows: Iterable[dict]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def load_json(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def dump_json(path: str, obj) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def load_protocol() -> dict:
    return load_json(PROTOCOL_PATH)


def check_prompt_hashes() -> List[str]:
    cur = {
        "CONCISE_GEN_SYSTEM_PROMPT": CONCISE_GEN_SYSTEM_PROMPT,
        "MMRB2_REASONING_JUDGE_PROMPT": MMRB2_REASONING_JUDGE_PROMPT,
        "MRB_PAIRWISE_JUDGE_PROMPT": MRB_PAIRWISE_JUDGE_PROMPT,
    }
    bad = []
    for k, v in cur.items():
        if sha256_text(v)[:16] != PROMPT_HASHES[k]:
            bad.append(k)
    return bad


def current_hashes(protocol: dict) -> Dict[str, str]:
    out = {}
    for rel in protocol["frozen_files"]:
        p = os.path.join(BASE, rel)
        out[rel] = sha256_file(p) if os.path.exists(p) else "MISSING"
    return out


def require_freeze() -> dict:
    """正式运行前强制校验：FREEZE.json 存在，且冻结文件与提示词哈希未变。返回 FREEZE 内容。"""
    if not os.path.exists(FREEZE_PATH):
        sys.exit(
            "[拦截] 未找到 formal/FREEZE.json。请先跑 preflight.py 通过后，再跑 freeze.py 冻结协议。"
        )
    freeze = load_json(FREEZE_PATH)
    protocol = load_protocol()
    cur = current_hashes(protocol)
    changed = [k for k, v in cur.items() if freeze["hashes"].get(k) != v]
    bad_prompts = check_prompt_hashes()
    if changed or bad_prompts:
        sys.exit(
            "[拦截] 冻结后文件或提示词被改动，正式运行拒绝继续：\n  "
            + "\n  ".join(changed + bad_prompts)
            + "\n如确需改动，请先在 formal/deviations.jsonl 记录原因，再用 freeze.py --force 重新冻结（会留痕）。"
        )
    return freeze


def log_deviation(stage: str, what: str, why: str) -> None:
    os.makedirs(FORMAL_DIR, exist_ok=True)
    with open(DEVIATIONS_PATH, "a", encoding="utf-8") as f:
        f.write(
            json.dumps(
                {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "stage": stage, "what": what, "why": why},
                ensure_ascii=False,
            )
            + "\n"
        )


# ============================================================================
# 消息拼接（生成端 / 裁判端）
# ============================================================================


def img_part(path: str) -> dict:
    return {"type": "image_url", "image_url": {"url": path}}


def interleave_mmrb2(prompt_text: str, image_paths: List[str]) -> List[dict]:
    """复刻 MMRB2 build_from_hf.extract_images_and_text：按 <image_N> 切分、文本段 strip、第 N 张图原位插入。"""
    parts = re.split(r"<image_(\d+)>", prompt_text)
    content: List[dict] = []
    used = set()
    for i, part in enumerate(parts):
        if i % 2 == 0:
            if part.strip():
                content.append({"type": "text", "text": part.strip()})
        else:
            idx = int(part)
            if idx < len(image_paths):
                content.append(img_part(image_paths[idx]))
                used.add(idx)
    for idx, p in enumerate(image_paths):  # 防御：占位符缺失时补在末尾（本地数据核查为 0 例）
        if idx not in used:
            content.append(img_part(p))
    return content


def question_content(item: dict, image_paths: List[str]) -> List[dict]:
    if item["benchmark"] == "mmrb2_reasoning":
        return interleave_mmrb2(item["prompt_text"], image_paths)
    return [{"type": "text", "text": item["prompt_text"]}, img_part(image_paths[0])]


def build_gen_messages(item: dict) -> List[dict]:
    return [
        {"role": "system", "content": CONCISE_GEN_SYSTEM_PROMPT},
        {"role": "user", "content": question_content(item, item["image_paths"])},
    ]


def build_judge_messages(item: dict, resp_a: str, resp_b: str, image_paths: List[str]) -> Tuple[List[dict], str]:
    if item["benchmark"] == "mmrb2_reasoning":
        user_content = [
            {"type": "text", "text": MMRB2_REASONING_JUDGE_PROMPT},
            {"type": "text", "text": "[ORIGINAL PROMPT TO MODEL:]"},
            *interleave_mmrb2(item["prompt_text"], image_paths),
            {"type": "text", "text": "[RESPONSE A:]"},
            {"type": "text", "text": resp_a.strip()},
            {"type": "text", "text": "[RESPONSE B:]"},
            {"type": "text", "text": resp_b.strip()},
        ]
        return [{"role": "user", "content": user_content}], "mmrb2_json"
    body = MRB_PAIRWISE_JUDGE_PROMPT.format(question=item["prompt_text"], answer_a=resp_a, answer_b=resp_b)
    return [{"role": "user", "content": [{"type": "text", "text": body}, img_part(image_paths[0])]}], "mrb_brackets"


# ============================================================================
# 生成结果分类
# ============================================================================


def is_degenerate(text: str, n: int = 10, k: int = 3) -> bool:
    words = text.lower().split()
    if len(words) < n * k:
        return False
    counts: Dict[Tuple[str, ...], int] = {}
    for i in range(len(words) - n + 1):
        g = tuple(words[i : i + n])
        counts[g] = counts.get(g, 0) + 1
        if counts[g] >= k:
            return True
    return False


def classify_generation(item: dict, text: Optional[str], finish_reason: Optional[str], error: Optional[str]) -> Tuple[str, Optional[str]]:
    """返回 (outcome, pred_answer)。顺序固定：api_error → truncated → degenerate → unparsed → invalid_option → 对/错。"""
    if error:
        return "api_error", None
    if finish_reason != "stop":
        return "truncated", None
    if is_degenerate(text or ""):
        return "degenerate", None
    pred = extract_final_answer(text, item["prompt_text"], item["answer_type"], item.get("options_map"))
    if pred is None:
        return "unparsed", None
    if item["answer_type"] == "mc":
        opts = item.get("options_map") or {}
        if opts and pred.strip(" ()*.").upper() not in {k.upper() for k in opts}:
            return "invalid_option", pred
    if answers_match(pred, item["gt_answer"], item["answer_type"]):
        return "complete_correct", pred
    return "complete_wrong", pred


# ============================================================================
# 文本变换
# ============================================================================


def answer_only_text(ans: str, answer_type: str) -> str:
    a = ans.strip(" ()*.").upper() if answer_type == "mc" else normalize_num_or_str(ans)
    return f"Final answer: **{a}**"


ANSWER_LINE_RE = re.compile(
    r"(final\s+answer|the\s+answer\s+is|\banswer\s*[:=]|correct\s+(?:option|answer|choice)|\\boxed\{|^\W*answer\b)",
    re.I,
)
SHORT_BOLD_RE = re.compile(r"\*\*[^*\n]{1,40}\*\*")
OPTION_LINE_RE = re.compile(r"^\W*(?:\([A-F]\)|[A-F][\.\)])\s*\S")


def strip_final_answer(text: str) -> Tuple[str, int, bool]:
    """删去最终答案行。规则：任何匹配 ANSWER_LINE_RE 的行；以及最后 2 个非空行里含 ≤40 字符粗体、或以选项字母开头（如 '(C) About the same'）的行。
    返回 (删后文本, 删除行数, 是否仍残留答案声明)。删除 0 行视为 strip_failed。"""
    lines = text.split("\n")
    nonempty_idx = [i for i, ln in enumerate(lines) if ln.strip()]
    last2 = set(nonempty_idx[-2:])
    keep, removed = [], 0
    for i, ln in enumerate(lines):
        if ANSWER_LINE_RE.search(ln) or (i in last2 and (SHORT_BOLD_RE.search(ln) or OPTION_LINE_RE.search(ln))):
            removed += 1
            continue
        keep.append(ln)
    out = "\n".join(keep).strip()
    residual = any(ANSWER_LINE_RE.search(ln) for ln in keep)
    return out, removed, residual


# ============================================================================
# 并发执行（断点续跑）
# ============================================================================


def run_parallel(
    todo: List[dict],
    worker_fn: Callable[[dict], dict],
    out_path: str,
    workers: int,
    progress_every: int = 10,
    progress_fn: Optional[Callable[[Dict[str, int]], str]] = None,
) -> None:
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    lock = threading.Lock()
    stats: Dict[str, int] = {"done": 0, "error": 0}
    t0 = time.time()
    with open(out_path, "a", encoding="utf-8") as fout:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(worker_fn, t) for t in todo]
            for fut in concurrent.futures.as_completed(futs):
                rec = fut.result()
                with lock:
                    fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    fout.flush()
                    stats["done"] += 1
                    if rec.get("error"):
                        stats["error"] += 1
                    if stats["done"] % progress_every == 0 or stats["done"] == len(todo):
                        el = time.time() - t0
                        eta = el / stats["done"] * (len(todo) - stats["done"])
                        extra = progress_fn(stats) if progress_fn else ""
                        print(
                            f"  [{stats['done']}/{len(todo)}] 错误 {stats['error']} | 已用 {el/60:.1f} 分 | 预计剩余 {eta/60:.1f} 分 {extra}",
                            flush=True,
                        )


def preflight_server(endpoint: str = ENDPOINT, model: str = MODEL_PATH) -> None:
    import urllib.request

    try:
        with urllib.request.urlopen(endpoint.rstrip("/") + "/health", timeout=10) as r:
            h = json.load(r)
        if not h.get("model_ready", True):
            sys.exit(f"[错误] 服务未就绪: {h}")
    except Exception as e:  # noqa: BLE001
        sys.exit(f"[错误] 连不上本地服务 {endpoint}（{e}）。请先在另一个终端启动 mlx_vlm 服务。")
    probe = call_chat_api(endpoint, model, [{"role": "user", "content": "Reply with only the letter A."}], max_tokens=2, top_logprobs=5, timeout=60)
    if "_error" in probe:
        sys.exit(f"[错误] 预检请求失败: {probe['_error']}")
    lp = ((probe.get("choices") or [{}])[0].get("logprobs") or {}).get("content") or []
    if not lp or not lp[0].get("top_logprobs"):
        sys.exit("[拦截] top_logprobs 为空：启动服务时必须带 --top-logprobs-k 5。")
