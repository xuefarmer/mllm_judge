#!/usr/bin/env python3
"""Shared evidence schema, OpenAI-compatible client, and prompt helpers for the 3-insight pipeline."""

import base64
import json
import math
import mimetypes
import os
import re
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
UNCERTAIN_MARKERS = ("不确定", "无法判断", "未获得完整回答")

# Optional: load repo-root .env for DASHSCOPE_* without requiring python-dotenv.
_ENV_PATH = ROOT / ".env"
if _ENV_PATH.is_file():
    for _line in _ENV_PATH.read_text(encoding="utf-8").splitlines():
        _line = _line.strip()
        if not _line or _line.startswith("#") or "=" not in _line:
            continue
        _k, _v = _line.split("=", 1)
        os.environ.setdefault(_k.strip(), _v.strip().strip('"').strip("'"))


def clean_question(prompt_text):
    return re.sub(r"<image_\d+>\s*", "", prompt_text or "").strip()


def image_file(path):
    """Locate a relative path or a migrated, repo-owned data image."""
    candidate = Path(path)
    if not candidate.is_absolute():
        candidates = (ROOT / candidate, candidate)
    else:
        candidates = (candidate,)
        parts = candidate.parts
        for i in range(len(parts) - 1):
            if parts[i:i + 2] == (ROOT.name, "data") or parts[i:i + 2] == ("MLLM-Judge-Insight", "data"):
                suffix = parts[i + 1:]
                if ".." not in suffix:
                    candidates += (ROOT.joinpath(*suffix),)
                break
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    raise FileNotFoundError(f"Image not found: {path}")


def resolve_image(path):
    """Return a local path or base64 data URL for the configured backend."""
    candidate = image_file(path)
    mode = os.environ.get("PIPELINE_IMAGE_MODE", "auto")
    if mode not in ("auto", "path", "base64"):
        raise ValueError("PIPELINE_IMAGE_MODE must be auto, path or base64")
    has_key = os.environ.get("DASHSCOPE_API_KEY") or os.environ.get("OPENAI_API_KEY")
    if mode == "base64" or (mode == "auto" and has_key):
        mime = mimetypes.guess_type(str(candidate))[0] or "image/png"
        encoded = base64.b64encode(candidate.read_bytes()).decode("ascii")
        return f"data:{mime};base64,{encoded}"
    return str(candidate)


def save_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def squash(text):
    return " ".join(str(text or "").split())


def verbatim_in(span, answer):
    """True when span occurs in the answer, ignoring whitespace differences only."""
    span = squash(span)
    return bool(span) and span in squash(answer)


def clip(text, limit=220):
    text = squash(text)
    return text if len(text) <= limit else text[: limit - 1] + "…"


def render_record(record, label):
    """One mismatch line. Quotes the answer; never restates it as 观点/依据."""
    kind = record["kind"]
    if kind == "visual_conflict":
        quote = f"原文「{clip(record['claim'])}」；" if record.get("claim_verbatim") else ""
        return f"- {label}｜读图：{quote}只看图回答「{record['question']}」得到：{record['reading']}"
    if kind == "step_eval":
        parts = [f"- {label}｜第 {record['step']} 句 Claim「{clip(record['claim'])}」"]
        eq = record.get("equality")
        if eq:
            parts.append(
                f"计算：{eq['left']} = {eq['left_value']:.6g}，回答写作 {eq['right']}（{eq['right_value']:.6g}）"
            )
        if "qualifier" in record:
            parts.append(f"Qualifier: {record['qualifier'] or '-'}")
            parts.append(f"Rebuttal: {record.get('rebuttal') or '-'}")
            parts.append(f"Backing: {record.get('backing') or '-'}")
        return "｜".join(parts)
    raise ValueError(f"Unknown record kind: {kind}")


def render_records(records_a, records_b):
    """Single attached block; each line names the answer it quotes."""
    lines = [render_record(r, "Assistant A") for r in records_a]
    lines += [render_record(r, "Assistant B") for r in records_b]
    return "\n".join(lines)


def _auth_headers():
    headers = {"Content-Type": "application/json"}
    key = os.environ.get("DASHSCOPE_API_KEY") or os.environ.get("OPENAI_API_KEY")
    if key:
        headers["Authorization"] = f"Bearer {key}"
    return headers


def default_api_endpoint():
    base = os.environ.get("DASHSCOPE_BASE_URL") or os.environ.get("OPENAI_BASE_URL")
    if base:
        return base.rstrip("/") + "/chat/completions"
    return "http://127.0.0.1:8081/v1/chat/completions"


def default_api_model():
    # qwen-flash accepts image_url but cannot see the image; qwen3-vl-plus can.
    return os.environ.get("QWEN_API_MODEL") or "qwen3-vl-plus"


VISION_PROBE_IMAGE = "data/insight2_vlrb/images/mathverse_614.png"
VISION_PROBE_EXPECTED = ("3", "4")


def require_vision(endpoint, model):
    """Abort unless the model reads both edge labels (3 and 4) off a known image."""
    if not (ROOT / VISION_PROBE_IMAGE).is_file():
        print(f"[vision check skipped] missing {VISION_PROBE_IMAGE}", flush=True)
        return
    content = [
        {"type": "image_url", "image_url": {"url": resolve_image(VISION_PROBE_IMAGE)}},
        {"type": "text", "text": "图中三角形两条边旁边标注的数字分别是多少？只回答数字。"},
    ]
    text = call_chat(endpoint, model, [{"role": "user", "content": content}], max_tokens=32)["text"]
    if not all(d in text for d in VISION_PROBE_EXPECTED):
        raise SystemExit(f"[vision check failed] model={model} cannot read the probe image: {text[:80]!r}")


def call_chat(endpoint, model, messages, *, schema=None, schema_name="response",
              max_tokens=2048, temperature=0.0, logprobs=False, top_logprobs=None, timeout=300):
    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if schema is not None:
        payload["response_format"] = {
            "type": "json_schema",
            "json_schema": {"name": schema_name, "strict": True, "schema": schema},
        }
    if logprobs:
        payload["logprobs"] = True
        if top_logprobs is not None:
            payload["top_logprobs"] = top_logprobs

    req = urllib.request.Request(
        endpoint,
        json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        _auth_headers(),
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as response:
            body = json.load(response)
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"chat completion failed ({exc.code}): {detail[:800]}") from exc

    choice = body["choices"][0]
    message = choice.get("message") or {}
    text = message.get("content")
    # Some thinking models put the final answer in a separate field.
    if text is None:
        text = message.get("reasoning_content") or ""
    if isinstance(text, list):
        text = "".join(
            part.get("text", "") if isinstance(part, dict) else str(part) for part in text
        )
    lp_content = (choice.get("logprobs") or {}).get("content") or []
    return {
        "text": text or "",
        "finish_reason": choice.get("finish_reason"),
        "logprobs": lp_content,
        "raw": body,
    }


def mean_token_logprob(lp_content):
    vals = [
        float(tok["logprob"])
        for tok in (lp_content or [])
        if isinstance(tok, dict) and tok.get("logprob") is not None and math.isfinite(float(tok["logprob"]))
    ]
    return (sum(vals) / len(vals)) if vals else None
