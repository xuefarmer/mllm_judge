#!/usr/bin/env python3
"""第一版「逆向按需核验」公共模块：切步、提示词、解析、路径与 I/O。

不加载模型、不调用模型。提示词常量在这里写死，由 formal/insight2_backward/protocol_v1.json
里的 sha256_16 锁定。所有模型调用只使用返回的文本 response，不要求 logprobs、隐状态或注意力。
"""
import hashlib
import json
import os
import re
import sys

BASE = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
D = os.path.join(BASE, "data", "insight2_vlrb")
PROTOCOL_DIR = os.path.join(BASE, "formal", "insight2_backward")
PROTOCOL_PATH = os.path.join(PROTOCOL_DIR, "protocol_v1.json")
RESULTS = os.path.join(BASE, "results", "insight2_backward")
TASKS_DIR = os.path.join(BASE, "tasks", "insight2_backward")

POOL_PATH = os.path.join(D, "reasoning_pool.jsonl")
ANNOT_PATH = os.path.join(D, "error_annotations.jsonl")
TASKS_PATH = os.path.join(TASKS_DIR, "backward_tasks.jsonl")
VERDICTS_PATH = os.path.join(RESULTS, "verdicts.jsonl")
ANALYSIS_PATH = os.path.join(RESULTS, "analysis_v1.json")

SEED = 20261205
MAX_LEVEL = 3          # 最多往前披露 3 步；仍 need_more 记 unresolved，不报 conflict
DISCLOSURE_LEVELS = (1, 2, 3)
CHAINS = ("wrong", "gold")
CONDITIONS = ("逆向按需核验", "正向逐句挑错")

# ---------------------------------------------------------------------------
# 提示词（写死，逐字不改）
# ---------------------------------------------------------------------------

BACKWARD_SYSTEM = (
    "You are checking one local step of a proposed solution by reasoning backwards. "
    "You see only the original task, the step itself, and a short window of immediately preceding steps. "
    "Do not solve the original task. Do not continue the solution. "
    "Answer only about what the immediately preceding reasoning must have provided."
)

BACKWARD_USER = """[Original task]
{question}

[Step being checked]
{step}

[Immediately preceding steps made available]
{disclosed}

For the step being checked to be valid, what must the immediately preceding reasoning provide?
Use ONLY the original task, the step above, and the preceding steps shown.
Choose exactly one verdict:
- sufficient: the immediately preceding step shown supplies what is needed, and nothing in it contradicts the step.
- need_more: you cannot decide without seeing one more earlier step.
- conflict: no reasonable preceding step could license this step, or the shown preceding text contradicts it. State the required predecessor and why the shown text fails.

Reply with exactly one JSON object:
{{"verdict": "sufficient|need_more|conflict", "required": "short phrase", "reason": "one sentence"}}"""

FORWARD_SYSTEM = (
    "You are checking a proposed solution for reasoning errors. "
    "Read the whole solution, then report the index of the first step that is wrong, or -1 if none is wrong."
)

FORWARD_USER = """[Original task]
{question}

[Proposed solution, steps indexed from 0]
{steps}

Reply with exactly one JSON object:
{{"first_error": <integer index or -1>, "reason": "one sentence"}}"""

PROMPT_CONSTANTS = {
    "BACKWARD_SYSTEM": BACKWARD_SYSTEM,
    "BACKWARD_USER": BACKWARD_USER,
    "FORWARD_SYSTEM": FORWARD_SYSTEM,
    "FORWARD_USER": FORWARD_USER,
}


def sha256_text(s):
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def check_prompt_hashes(protocol):
    want = protocol.get("prompt_hashes") or protocol["prompts"]["prompt_hashes"]
    return [k for k, v in PROMPT_CONSTANTS.items() if sha256_text(v)[:16] != want.get(k)]


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


FREEZE_PATH = os.path.join(PROTOCOL_DIR, "FREEZE.json")


def current_hashes(protocol):
    return {rel: sha256_file(os.path.join(BASE, rel)) if os.path.exists(os.path.join(BASE, rel)) else "MISSING"
            for rel in protocol["frozen_files"]}


def require_freeze(protocol):
    if not os.path.exists(FREEZE_PATH):
        sys.exit("[拦截] 未找到 FREEZE.json，先用 build_backward_tasks.py --freeze 写死协议")
    f = load_json(FREEZE_PATH)
    changed = [k for k, v in current_hashes(protocol).items() if f["hashes"].get(k) != v]
    bad = check_prompt_hashes(protocol)
    if changed or bad:
        sys.exit("[拦截] 冻结后被改动：" + ", ".join(changed + bad))


# ---------------------------------------------------------------------------
# 切步：粗粒度，按空行 + 编号行，不做语义切分
# ---------------------------------------------------------------------------

NUM_PREFIX = re.compile(r"^\s*(?:step\s*)?\(?(\d{1,2})[\)\.:]\s+|^\s*[-*]\s+", re.I)
IMG_TAG = re.compile(r"<image_\d+>")
MIN_CHARS = 12


def clean_question(prompt_text):
    """纯文本输入：去掉图像占位符，其余题干逐字保留。"""
    return IMG_TAG.sub("", prompt_text or "").strip()


LONG_STEP_CHARS = 320
SENT_BOUND = re.compile(r"(?<=[.;:])\s+|\n+")


def pack_sentences(text, target=180):
    """机械兜底：连续长段落按句读切成约 target 字符的块，不做语义切分。"""
    units = [u.strip() for u in SENT_BOUND.split(text) if u.strip()]
    out, cur = [], ""
    for u in units:
        if cur and len(cur) + len(u) > target:
            out.append(cur)
            cur = u
        else:
            cur = (cur + " " + u).strip()
    if cur:
        out.append(cur)
    return out


def split_steps(text):
    """返回非空步骤文本列表。先按空行分段，段内按编号行再切，过短段并入相邻段；
    对没有编号/空行的连续长段落，按句读机械分块兜底。"""
    text = (text or "").replace("\r\n", "\n").strip()
    blocks = [b.strip() for b in re.split(r"\n\s*\n+", text) if b.strip()]
    chunks = []
    for b in blocks:
        lines = b.split("\n")
        cur = []
        for ln in lines:
            if NUM_PREFIX.match(ln) and ln.strip():
                if cur:
                    chunks.append("\n".join(cur).strip())
                cur = [ln]
            else:
                cur.append(ln)
        if cur:
            chunks.append("\n".join(cur).strip())
    expanded = []
    for c in chunks:
        expanded.extend(pack_sentences(c) if len(c) > LONG_STEP_CHARS else [c])
    out = []
    for c in expanded:
        if len(c) < MIN_CHARS and out:
            out[-1] = out[-1] + "\n" + c
        elif len(c) < MIN_CHARS:
            continue
        else:
            out.append(c)
    return out


def disclosed_window(steps, idx, level):
    """紧邻 idx 之前的 level 步，按原顺序拼接；不足则给已有的全部。"""
    lo = max(0, idx - level)
    parts = steps[lo:idx]
    if not parts:
        return "(none)"
    return "\n\n".join(f"[step {j}] {s}" for j, s in enumerate(parts, start=lo))


# ---------------------------------------------------------------------------
# 消息与解析
# ---------------------------------------------------------------------------


def backward_messages(question, step, disclosed):
    return [
        {"role": "system", "content": BACKWARD_SYSTEM},
        {"role": "user", "content": BACKWARD_USER.format(
            question=question, step=step, disclosed=disclosed)},
    ]


def forward_messages(question, steps):
    body = "\n\n".join(f"[step {i}] {s}" for i, s in enumerate(steps))
    return [
        {"role": "system", "content": FORWARD_SYSTEM},
        {"role": "user", "content": FORWARD_USER.format(question=question, steps=body)},
    ]


LAST_JSON = re.compile(r"\{[^{}]*\}")
# 模型常把 LaTeX（\angle、\( 等）直接塞进 JSON 字符串，形成非法转义
_INVALID_JSON_ESC = re.compile(r'\\(?!["\\/bfnrtu])')


def parse_json_object(text):
    """取最后一个 JSON 对象；解析失败返回 None，不换提示重跑。"""
    if not text:
        return None
    for m in reversed(list(LAST_JSON.finditer(text))):
        s = m.group(0)
        try:
            return json.loads(s)
        except (ValueError, TypeError):
            pass
        try:
            return json.loads(_INVALID_JSON_ESC.sub(r"\\\\", s))
        except (ValueError, TypeError):
            continue
    return None


def parse_backward(text):
    o = parse_json_object(text)
    if not o or o.get("verdict") not in ("sufficient", "need_more", "conflict"):
        return {"verdict": "parse_fail", "required": None, "reason": None}
    return {"verdict": o["verdict"], "required": o.get("required"), "reason": o.get("reason")}


def parse_forward(text):
    o = parse_json_object(text)
    if not o or not isinstance(o.get("first_error"), int):
        return {"first_error": None, "reason": None}
    return {"first_error": o["first_error"], "reason": o.get("reason")}


# ---------------------------------------------------------------------------
# I/O 与错步定位
# ---------------------------------------------------------------------------


def read_jsonl(path):
    if not os.path.exists(path):
        return []
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def write_jsonl(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def dump_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def norm_words(s):
    return set(re.findall(r"[a-z0-9]+", (s or "").lower()))


def locate_first_error(steps, first_error):
    """把人工标注的 first_error 原句映射到切步后的索引，取词集合重叠最大的一步。"""
    if not steps or not first_error:
        return None
    target = norm_words(first_error)
    if not target:
        return None
    best, best_score = None, 0.0
    for i, s in enumerate(steps):
        w = norm_words(s)
        score = len(target & w) / max(1, len(target))
        if score > best_score:
            best, best_score = i, score
    return best if best_score >= 0.5 else None


if __name__ == "__main__":
    p = load_json(PROTOCOL_PATH)
    bad = check_prompt_hashes(p)
    print("提示词哈希不一致：" + (", ".join(bad) if bad else "无"))
    for k, v in PROMPT_CONSTANTS.items():
        print(f"  {k:<20} {sha256_text(v)[:16]}")
    sys.exit(1 if bad else 0)
