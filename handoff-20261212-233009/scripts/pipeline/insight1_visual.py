#!/usr/bin/env python3
"""Insight 1: neutral visual questions, blind batched reading, confidence filter.

Original pieces reused: EXTRACT_INSTRUCTION_V2 (question extraction), the batched
blind read with per-answer confidence measured on the JSON answer-string span only
(reading_confidence_batch5.answer_spans / confidence_for_span), and the mean_logprob
gate with explicit-abstain drop (judge_filtered_readings.keep_answer). The threshold
is set per model by calibrate_insight1_threshold.py; -0.1 was calibrated on local
Qwen3-VL-8B. The contradiction check is neutral_q_common.CONTRA_INSTRUCTION extended
with the question, so a statement that does not answer the question (a formula, say)
is never paired with a reading. Visual attention is local-MLX only and is not used.
"""

import json
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor

from schema import ROOT, UNCERTAIN_MARKERS, call_chat, resolve_image, squash, verbatim_in

sys.path.insert(0, str(ROOT / "scripts/hyjev_qwen8b"))
from extract_instruction_v2 import EXTRACT_INSTRUCTION_V2  # noqa: E402

# Calibrated thresholds per model (see calibrate_insight1_threshold.py).
# qwen3-vl-plus: 94 answerable readings (61 correct, 18 wrong); -0.038 keeps 80.3% of
# correct and rejects 44.4% of wrong (results/pipeline/insight1_threshold_calibration.json).
CALIBRATED_THRESHOLDS = {"Qwen3-VL-8B-Instruct-mlx-8bit": -0.1, "qwen3-vl-plus": -0.038}
MEAN_LOGPROB_THRESHOLD = -0.1


def threshold_for(model):
    override = os.environ.get("INSIGHT1_MEAN_LOGPROB_THRESHOLD")
    if override:
        return float(override)
    return CALIBRATED_THRESHOLDS.get(model, MEAN_LOGPROB_THRESHOLD)

CONTRA_WITH_QUESTION = """Three short texts are given: a neutral question about the image, a statement from a candidate answer, and an independent answer to that question obtained by looking only at the image.

First decide whether the candidate statement itself gives an answer to this same question (the same object and the same attribute, value, count or relation). If it does not, output undetermined.

Otherwise output exactly one word:
contradictory  - the independent answer gives a definite value incompatible with the statement's answer to this question
consistent     - the independent answer agrees with the statement
undetermined   - the independent answer is UNDETERMINED or vague

Do not use outside knowledge. Do not judge which answer is better. Output only that word."""

EXTRACT_SCHEMA = {
    "type": "object",
    "properties": {
        "questions": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "claim": {"type": "string"},
                    "question": {"type": "string"},
                    "question_zh": {"type": "string"},
                    "importance": {"type": "integer", "minimum": 1,
                                   "maximum": 4},
                },
                "required": ["claim", "question", "question_zh", "importance"],
                "additionalProperties": False,
            },
        },
        "empty_reason": {"type": "string"},
    },
    "required": ["questions", "empty_reason"],
    "additionalProperties": False,
}

BATCH_BLIND_PROMPT = (
    "只根据给出的原图回答下列全部问题。每一题用中文一句话给出客观观察结果。"
    "不要猜测，不要推理题目的最终答案。看不清或图中无法确定时，回答“不确定”。"
    "必须覆盖每一个 qid，只返回 JSON。"
)

BATCH_BLIND_SCHEMA = {
    "type": "object",
    "properties": {
        "answers": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"qid": {"type": "string"}, "answer": {"type": "string"}},
                "required": ["qid", "answer"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["answers"],
    "additionalProperties": False,
}

ENTRY_RE = re.compile(r"\{[^{}]*\}")
ANSWER_FIELD_RE = re.compile(r'"answer"\s*:\s*"(?P<answer>(?:[^"\\]|\\.)*)"')
QID_FIELD_RE = re.compile(r'"qid"\s*:\s*"(?P<qid>(?:[^"\\]|\\.)*)"')


def explicit_abstain(text):
    return any(marker in (text or "") for marker in UNCERTAIN_MARKERS)


def keep_reading(answer, mean_logprob, threshold=MEAN_LOGPROB_THRESHOLD):
    if explicit_abstain(answer):
        return False, "explicit_abstain"
    if mean_logprob is None:
        return False, "missing_confidence"
    if mean_logprob < threshold:
        return False, f"mean_logprob_below_{threshold}"
    return True, "kept"


def answer_byte_spans(raw):
    """qid -> (byte_start, byte_end) of the answer string content inside the raw JSON."""
    spans = {}
    for entry in ENTRY_RE.finditer(raw or ""):
        body = entry.group(0)
        qid_m, ans_m = QID_FIELD_RE.search(body), ANSWER_FIELD_RE.search(body)
        if not qid_m or not ans_m or qid_m.group("qid") in spans:
            continue
        lo = entry.start() + ans_m.start("answer")
        hi = entry.start() + ans_m.end("answer")
        spans[qid_m.group("qid")] = (len(raw[:lo].encode("utf-8")), len(raw[:hi].encode("utf-8")))
    return spans


def span_mean_logprob(token_rows, span):
    """Mean logprob of generated tokens overlapping the answer bytes only."""
    if not span:
        return None, 0
    cursor, vals = 0, []
    for tok in token_rows:
        size = len(tok.get("bytes") or tok.get("token", "").encode("utf-8"))
        lo, hi = cursor, cursor + size
        cursor = hi
        if min(hi, span[1]) - max(lo, span[0]) > 0 and tok.get("logprob") is not None:
            vals.append(float(tok["logprob"]))
    return ((sum(vals) / len(vals)) if vals else None), len(vals)


def token_bytes_match(token_rows, text):
    joined = b"".join(bytes(t.get("bytes") or t.get("token", "").encode("utf-8")) for t in token_rows)
    return joined == (text or "").encode("utf-8")


def extract_neutral_questions(endpoint, model, question, candidate_answer):
    resp = call_chat(
        endpoint,
        model,
        [
            {"role": "system", "content": EXTRACT_INSTRUCTION_V2},
            {"role": "user", "content": f"[Original User Instruction]\n{question}\n\n[Candidate Answer]\n{candidate_answer}"},
        ],
        schema=EXTRACT_SCHEMA,
        schema_name="insight1_questions",
        max_tokens=1536,
    )
    parsed = json.loads(resp["text"])
    return parsed.get("questions", []), parsed.get("empty_reason", ""), resp.get("finish_reason")


def blind_read_batch(endpoint, model, image_paths, questions_zh):
    payload = [{"qid": f"Q{i}", "question_zh": q} for i, q in enumerate(questions_zh, start=1)]
    content = [{"type": "text", "text": BATCH_BLIND_PROMPT}]
    for idx, path in enumerate(image_paths, start=1):
        content.append({"type": "text", "text": f"原图 {idx}："})
        content.append({"type": "image_url", "image_url": {"url": resolve_image(path)}})
    content.append({"type": "text", "text": json.dumps({"questions": payload}, ensure_ascii=False)})
    resp = call_chat(
        endpoint,
        model,
        [{"role": "user", "content": content}],
        schema=BATCH_BLIND_SCHEMA,
        schema_name="insight1_batch_blind",
        max_tokens=96 * max(1, len(payload)) + 64,
        logprobs=True,
        top_logprobs=1,
    )
    raw = resp["text"]
    aligned = token_bytes_match(resp["logprobs"], raw)
    spans = answer_byte_spans(raw) if aligned else {}
    try:
        by_qid = {row["qid"]: squash(row.get("answer", "")) for row in json.loads(raw).get("answers", [])}
    except (json.JSONDecodeError, AttributeError):
        by_qid = {}
    rows = []
    for item in payload:
        mean_lp, n_tok = span_mean_logprob(resp["logprobs"], spans.get(item["qid"]))
        rows.append({
            "qid": item["qid"],
            "answer": by_qid.get(item["qid"], "未获得完整回答"),
            "mean_logprob": mean_lp,
            "n_answer_tokens": n_tok,
            "visual_token_share": None,
        })
    return rows, {"finish_reason": resp.get("finish_reason"), "token_alignment": aligned}


def contradiction(endpoint, model, question_zh, claim, reading):
    resp = call_chat(
        endpoint,
        model,
        [
            {"role": "system", "content": CONTRA_WITH_QUESTION},
            {"role": "user", "content": (
                f"Question: {question_zh}\nCandidate statement: {claim}\nIndependent answer: {reading}"
            )},
        ],
        max_tokens=8,
    )
    word = (resp["text"] or "").strip().lower().split()
    label = word[0].strip(".,") if word else ""
    return label if label in ("contradictory", "consistent", "undetermined") else "undetermined"


def _importance(q):
    try:
        return int(q.get("importance", 99))
    except (TypeError, ValueError):
        return 99


def run_insight1(endpoint, model, question, candidate_answer, image_paths, *, max_questions=4,
                 threshold=None):
    threshold = threshold_for(model) if threshold is None else threshold
    questions, empty_reason, extract_finish = extract_neutral_questions(
        endpoint, model, question, candidate_answer
    )
    eligible = [q for q in questions
                if squash(q.get("question_zh") or q.get("question"))]
    eligible.sort(key=_importance)
    selected = eligible[:min(max_questions, 4)]
    trace = {
        "questions": questions,
        "empty_reason": empty_reason,
        "extract_finish_reason": extract_finish,
        "readings": [],
        "records": [],
    }
    if not selected:
        return trace

    rows, batch_meta = blind_read_batch(
        endpoint, model, image_paths, [squash(q.get("question_zh") or q.get("question")) for q in selected]
    )
    trace["blind"] = {**batch_meta, "threshold": threshold}
    readings = []
    for q, row in zip(selected, rows):
        keep, reason = keep_reading(row["answer"], row["mean_logprob"], threshold)
        readings.append({
            **row,
            "question_zh": squash(q.get("question_zh") or q.get("question")),
            "claim": squash(q.get("claim")),
            "keep": keep,
            "filter_reason": reason,
        })

    to_check = [r for r in readings if r["keep"] and r["claim"]]
    if to_check:
        with ThreadPoolExecutor(max_workers=min(4, len(to_check))) as pool:
            labels = list(pool.map(
                lambda r: contradiction(endpoint, model, r["question_zh"], r["claim"], r["answer"]), to_check
            ))
        for r, label in zip(to_check, labels):
            r["contradiction"] = label

    for r in readings:
        if r.get("contradiction") == "contradictory":
            trace["records"].append({
                "source": "insight1",
                "kind": "visual_conflict",
                "qid": r["qid"],
                "question": r["question_zh"],
                "claim": r["claim"],
                "claim_verbatim": verbatim_in(r["claim"], candidate_answer),
                "reading": r["answer"],
                "mean_logprob": r["mean_logprob"],
            })
    trace["readings"] = readings
    return trace
