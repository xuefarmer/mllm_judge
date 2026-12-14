#!/usr/bin/env python3
"""Small pointwise pilot: extract once, review the same triples in two orders."""

import argparse
import hashlib
import json
import random
import urllib.request
from pathlib import Path

from backward_common import clean_question, read_jsonl

ROOT = Path(__file__).resolve().parents[2]
POOL = ROOT / "data/insight2_vlrb/reasoning_pool.jsonl"
MODEL = ROOT / "models/Qwen3-VL-8B-Instruct-mlx-8bit"
OUT = ROOT / "results/insight2_triplet/pilot_qwen3vl8b.json"

EXTRACT = """Transcribe at most 4 of the MOST IMPORTANT inferential moves from a candidate's reasoning into ordered logical triples.
You are a transcriber, not a solver or a judge. Keep the candidate's actual argument,
including wrong equations, wrong rule applications, unsupported claims, and the final
answer. Do not repair, rederive, or add facts or rule names the candidate did not state.
Keep the original order. Select at most 4 moves whose correctness matters most for the
final answer; do NOT transcribe every step. Omit minor algebra, headings, and bare
repetitions. Include an unargued assertion only if later reasoning relies on it.
For each move output:
- conditions: stated inputs or assumptions used in this move; use an empty string if unstated.
- rule: the stated rule, operation, or link as presented, even if wrong. Use an empty
  string if the link is not stated; do not infer a better justification.
- result: the candidate's actual conclusion, preserving numbers, entities, and scope.
- quote: one short, contiguous, verbatim excerpt from the candidate containing the
  conclusion of this move. Preserve math notation and escape it as needed for JSON.
Return a JSON object with a steps array of at most 4 items."""

REVIEW = """Review ONE candidate's reasoning in the exact order the triples are listed.
IDs are fixed original positions, not the inspection order. Return one check per triple,
in the listed order. Keep the candidate's result visible; do not solve the whole problem
or use the final answer as a shortcut. Ask for each triple:
Given the stated conditions, does this particular inference justify this result?
Use the question and original-earlier triples (smaller IDs) to resolve references,
but do not use a larger ID as a premise, even if it is listed earlier here.
Judge the move itself: treat earlier derived claims as provisional inputs. Do not
re-flag a valid calculation just because its input was wrong. A new unsupported
assertion in the current move is not a given. Check the calculation or rule application
when it is clear. A blank rule alone is not an error: a routine link can be valid.
Use valid for a justified move, error for an identifiable incorrect calculation,
misapplied rule, or invalid link, and uncertain when the available evidence does not
let you decide (for example a necessary fact is only in an unavailable image).
Give one short concrete reason per check. Return a JSON object with a checks array."""


def array_schema(key, props):
    row = {"type": "object", "properties": props, "required": list(props),
           "additionalProperties": False}
    array = {"type": "array", "items": row, "minItems": 1, "maxItems": 4}
    return {"type": "object", "properties": {key: array}, "required": [key],
            "additionalProperties": False}


FIELDS = ("conditions", "rule", "result", "quote")
EXTRACT_SCHEMA = array_schema("steps", {key: {"type": "string"} for key in FIELDS})
VERDICTS = ("valid", "error", "uncertain")
REVIEW_SCHEMA = array_schema("checks", {
    "id": {"type": "integer"},
    "verdict": {"type": "string", "enum": list(VERDICTS)},
    "reason": {"type": "string"},
})


def request(endpoint, model, system, user, schema):
    payload = {
        "model": model,
        "messages": [{"role": "system", "content": system},
                     {"role": "user", "content": user}],
        "temperature": 0.0, "max_tokens": 4096,
        "response_format": {"type": "json_schema", "json_schema": {
            "name": "triplet_pilot", "strict": True, "schema": schema}},
    }
    req = urllib.request.Request(endpoint, json.dumps(payload).encode(),
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=180) as response:
        body = json.load(response)
    if body.get("model") != model:
        raise ValueError(f"Expected {model}, server returned {body.get('model')}")
    choice = body["choices"][0]
    return {"text": choice["message"]["content"], "finish_reason": choice["finish_reason"]}


def normalize(text):
    return " ".join(text.split())


def extract_steps(result, candidate):
    steps = result["steps"]
    if not isinstance(steps, list) or not steps:
        raise ValueError("No triples")
    if len(steps) > 4:
        raise ValueError("Too many triples (max 4)")
    candidate = normalize(candidate)
    previous = -1
    issues = []
    for i, step in enumerate(steps, start=1):
        if set(step) != set(FIELDS) or not all(isinstance(step[k], str) for k in FIELDS):
            raise ValueError(f"Invalid fields in triple {i}")
        quote = normalize(step["quote"])
        if not step["result"].strip() or not quote:
            raise ValueError(f"Missing conclusion or quote in triple {i}")
        pos = candidate.find(quote, max(previous, 0))
        if pos < 0:
            kind = "out_of_order" if quote in candidate else "not_verbatim"
            issues.append({"id": i, "issue": kind})
        else:
            previous = pos
    return steps, issues


def review_messages(question, steps, direction):
    triples = [{"id": i, **{k: row[k] for k in FIELDS if k != "quote"}}
               for i, row in enumerate(steps, start=1)]
    if direction == "reverse":
        triples.reverse()
    text = f"Question:\n{question}\n\nTriples:\n" + json.dumps(triples, ensure_ascii=False)
    return text, [row["id"] for row in triples]


def review_checks(result, expected):
    checks = result["checks"]
    if not isinstance(checks, list) or not all(isinstance(row, dict) for row in checks):
        raise ValueError("Invalid checks")
    if any(type(r.get("id")) is not int or r.get("verdict") not in VERDICTS
           or not isinstance(r.get("reason"), str) or not r["reason"].strip() for r in checks):
        raise ValueError("Invalid review row")
    if [r["id"] for r in checks] != expected:
        raise ValueError("Missing, repeated or out-of-order review IDs")
    return checks


def save(path, report):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def evaluate(endpoint, model, system, user, schema, parse):
    response = request(endpoint, model, system, user, schema)
    try:
        if response["finish_reason"] != "stop":
            raise ValueError(f"Generation ended with {response['finish_reason']}")
        return {**response, "parsed": parse(json.loads(response["text"]))}
    except (TypeError, KeyError, ValueError) as exc:
        return {**response, "invalid": str(exc)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("summarize", "review", "all"), default="all")
    parser.add_argument("--endpoint", default="http://127.0.0.1:8081/v1/chat/completions")
    parser.add_argument("--model", default=str(MODEL))
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--dry", action="store_true")
    args = parser.parse_args()

    pool = read_jsonl(POOL)
    samples = [
        row for source, n in (("mathverse", 2), ("mmmu_pro", 4))
        for row in random.Random(42).sample(
            sorted((r for r in pool if r["sub_source"] == source), key=lambda r: r["uid"]), n)
    ]
    if args.dry:
        for row in samples:
            print(row["uid"])
        print(f"{2 * len(samples)} extractions + {4 * len(samples)} reviews maximum")
        return

    meta = {"model": args.model, "uids": [row["uid"] for row in samples],
            "temperature": 0.0, "max_tokens": 4096,
            "prompts": {"extract": EXTRACT, "review": REVIEW},
            "input_sha256": hashlib.sha256(POOL.read_bytes()).hexdigest()}
    report = json.loads(args.out.read_text(encoding="utf-8")) if args.out.exists() else {
        "meta": meta, "cases": {}}
    if report["meta"] != meta:
        parser.error("Existing output uses different inputs, prompts or model; use another --out.")
    if args.stage == "review" and not args.out.exists():
        parser.error("No extractions; run --stage summarize first.")

    for i, item in enumerate(samples):
        uid, question = item["uid"], clean_question(item["prompt_text"])
        for chain, field in (("wrong", "other_wrong_response"), ("gold", "gold_response")):
            case = report["cases"].setdefault(f"{uid}|{chain}", {})
            if args.stage != "review" and "summary" not in case:
                candidate = item[field]
                user = f"Question:\n{question}\n\nCandidate reasoning:\n{candidate}"
                case["summary"] = evaluate(args.endpoint, args.model, EXTRACT, user, EXTRACT_SCHEMA,
                                           lambda result: extract_steps(result, candidate))
                save(args.out, report)
                print(uid, chain, "summary", case["summary"].get("invalid", "OK"), flush=True)
            if args.stage == "summarize" or "parsed" not in case.get("summary", {}):
                continue
            steps, _ = case["summary"]["parsed"]
            order = ("forward", "reverse") if i % 2 == 0 else ("reverse", "forward")
            for direction in order:
                if direction in case:
                    continue
                user, ids = review_messages(question, steps, direction)
                case[direction] = evaluate(args.endpoint, args.model, REVIEW, user, REVIEW_SCHEMA,
                                           lambda result: review_checks(result, ids))
                save(args.out, report)
                print(uid, chain, direction, case[direction].get("invalid", "OK"), flush=True)


if __name__ == "__main__":
    main()
