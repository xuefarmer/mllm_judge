#!/usr/bin/env python3
"""Insight 2: Toulmin evaluation per unit, calculator on equality forms.

Step 1 (run_anchored_summary.py, unchanged): split the answer at source boundaries and
annotate Data and Warrant by ID; the program copies the unit as Claim. Transcription only.
Step 2: given Data/Warrant/Claim, plus the question and image, the model writes the other
three Toulmin fields for every non-context unit: Qualifier, Rebuttal, Backing. This is
run_order_review10.REVIEW_PROMPT_V3 with the verdict and reason fields removed: the
review evaluates, it does not decide valid/error/uncertain.
Equality forms are compared by calc_tool; the model never evaluates them.

Sent to the judge: every non-context unit's Claim with its Qualifier / Rebuttal / Backing,
plus the calculator value when that unit's written equality clearly differs. Nothing is
filtered by a conclusion; the judge reads the evaluations and decides.
"""

import json
import sys

from schema import ROOT, call_chat, resolve_image, squash

sys.path.insert(0, str(ROOT / "scripts/insight2"))
from calc_tool import CalcError, compare  # noqa: E402
from run_anchored_summary import (  # noqa: E402
    PROMPT as STRUCTURE_PROMPT,
    materialize,
    schema_for,
    source_units,
)
from run_order_review10 import review_user  # noqa: E402

# A calculator difference is reported only when it exceeds the display tolerance AND this
# relative gap. Keeps 128.82 vs 127.82 (7.8e-3) and 432.9761% vs 7.93%; drops rounding
# such as 0.4578 vs 0.457852 (1.1e-4) or 285.07 vs 285.036 (1.2e-4).
MIN_RELATIVE_GAP = 1e-3

TOULMIN_FIELDS = ("qualifiers", "rebuttals", "backings")

EVALUATION_PROMPT = """Evaluate ONE candidate's reasoning unit by unit, in the order given by review_order.
IDs are fixed original positions, not the inspection order. Cover every non-context unit.
Evaluate the move itself; do not solve the whole problem or use the final answer as a
shortcut. Use a cited data or warrant ID only if it was originally stated before the unit
being evaluated (its ID is smaller). Never use a larger ID as support.

Each unit already has the evolved triple, and you must not rewrite it:
- data: the premises this move uses
- warrant: the reasoning link the candidate wrote
- claim: the conclusion text of this unit

You supply the other three Toulmin fields. They are your evaluation, not annotations copied
from the candidate and not facts you add into the triple. Do not give a verdict such as
correct, wrong, valid, error or uncertain; describe the support instead.
- qualifier: how strongly the data and warrant support this claim. Use a short assessment
  such as certain, approximate, only possible, or unsupported.
- rebuttal: the concrete exception or failing condition you can see for this move. Use an
  empty string when you see none.
- backing: whether the warrant itself is supported by the material shown, or what support
  is missing. Use an empty string when the move states no warrant and needs none.

Be skeptical of the candidate's text: nothing is trustworthy just because it is written
confidently. But write a rebuttal only when you can name the concrete failing condition.
- Numbers: if a claim contains a computed value, recompute that exact operation yourself.
  If it differs at the displayed precision, put your own value in the rebuttal.
- Formulas: if a warrant states or applies a formula, check that it is the correct one for
  the setup described so far.
- Claims: check that the cited data actually support that claim at the strength you assign.

The original question text and image are also given. Use them only to check whether a
formula, a role assignment (which side, which angle, which quantity) or the described setup
fits this problem. Do not solve the problem yourself, and do not evaluate a unit by whether
its answer matches what you would get.

Do not over-pick. A correct move with terse wording is certain with an empty rebuttal.
Routine algebra needs no cited warrant. Treat an earlier claim as a provisional input: do
not repeat an earlier problem in a later unit that uses it correctly.

Return JSON with qualifiers, rebuttals, and backings. Each maps every non-context unit ID
(as a string) to one short value. Do not echo data, warrant, or claim. Return JSON only."""


def _call_with_retry(endpoint, model, messages, schema, schema_name, max_tokens, parse, retries=1):
    """Retry once on a malformed reply; a reply cut at the token limit is not retried
    because greedy decoding would repeat it."""
    attempts = []
    for _ in range(retries + 1):
        resp = call_chat(endpoint, model, messages, schema=schema, schema_name=schema_name,
                         max_tokens=max_tokens)
        attempts.append({"finish_reason": resp.get("finish_reason")})
        try:
            return parse(json.loads(resp["text"])), attempts
        except (json.JSONDecodeError, ValueError, KeyError, TypeError) as exc:
            attempts[-1]["error"] = str(exc)[:200]
            if resp.get("finish_reason") == "length":
                break
    return None, attempts


def structure(endpoint, model, candidate_answer):
    units = source_units(candidate_answer)
    if not units:
        return {"units": [], "steps": [], "issues": [{"issue": "empty_units"}], "attempts": []}
    user = json.dumps({str(u["id"]): u["text"] for u in units}, ensure_ascii=False)
    parsed, attempts = _call_with_retry(
        endpoint, model,
        [{"role": "system", "content": STRUCTURE_PROMPT}, {"role": "user", "content": user}],
        schema_for(units), "insight2_structure", 8192 if len(units) >= 12 else 4096,
        lambda obj: materialize(obj, units),
    )
    if parsed is None:
        return {"units": units, "steps": [], "issues": [{"issue": "structure_failed"}], "attempts": attempts}
    return {"units": units, **parsed, "attempts": attempts}


def check_equality(left, right):
    try:
        result = compare(left, right)
    except CalcError as exc:
        return {"status": "uncomputable", "error": str(exc)}
    lv, rv = result["left_value"], result["right_value"]
    rel = abs(lv - rv) / max(abs(lv), abs(rv), 1e-12)
    clear = (not result["match"]) and rel > MIN_RELATIVE_GAP
    return {
        "status": "differs" if clear else ("same" if result["match"] else "rounding"),
        "left_value": lv,
        "right_value": rv,
        "tolerance": result["tolerance"],
        "relative_gap": rel,
    }


def evaluation_schema(ids):
    string_map = {"type": "object", "properties": {i: {"type": "string"} for i in ids},
                  "required": ids, "additionalProperties": False}
    return {"type": "object", "properties": {f: string_map for f in TOULMIN_FIELDS},
            "required": list(TOULMIN_FIELDS), "additionalProperties": False}


def materialize_evaluation(obj, ids):
    if set(obj) != set(TOULMIN_FIELDS) or any(set(obj[f]) != set(ids) for f in TOULMIN_FIELDS):
        raise ValueError("Evaluation must cover every non-context unit in all three fields")
    return {
        int(i): {"qualifier": squash(obj["qualifiers"][i]), "rebuttal": squash(obj["rebuttals"][i]),
                 "backing": squash(obj["backings"][i])}
        for i in ids
    }


def toulmin_evaluation(endpoint, model, question, image_paths, steps):
    """Qualifier / Rebuttal / Backing for every non-context unit (forward order)."""
    units_json, order = review_user({"parsed": {"steps": steps}}, "forward")
    ids = [str(i) for i in order]
    if not ids:
        return {"fields": {}, "attempts": []}
    content = []
    for idx, path in enumerate(image_paths, start=1):
        content.append({"type": "text", "text": f"[Image {idx}]"})
        content.append({"type": "image_url", "image_url": {"url": resolve_image(path)}})
    content.append({"type": "text", "text": f"[Question]\n{question}\n\n[Units]\n{units_json}"})
    fields, attempts = _call_with_retry(
        endpoint, model,
        [{"role": "system", "content": EVALUATION_PROMPT}, {"role": "user", "content": content}],
        evaluation_schema(ids), "insight2_toulmin_evaluation",
        8192 if len(ids) >= 12 else 4096,
        lambda obj: materialize_evaluation(obj, ids),
    )
    if fields is None:
        return {"fields": {}, "attempts": attempts, "failed": True}
    return {"fields": fields, "attempts": attempts}


def equality_checks(steps):
    rows = []
    for step in steps:
        if step.get("kind") == "context":
            continue
        for form in step.get("forms") or []:
            if form.get("kind") == "equality" and form.get("left") and form.get("right"):
                rows.append({"step": step["id"], "left": form["left"], "right": form["right"],
                             **check_equality(form["left"], form["right"])})
    return rows


def run_insight2(endpoint, model, question, candidate_answer, image_paths):
    summary = structure(endpoint, model, candidate_answer)
    steps = summary.get("steps", [])
    evaluation = toulmin_evaluation(endpoint, model, question, image_paths, steps)
    checks = equality_checks(steps)
    differs = {}
    for row in checks:
        if row["status"] == "differs":
            differs.setdefault(row["step"], row)

    records = []
    for step in steps:
        sid = step["id"]
        if step.get("kind") == "context" or (sid not in evaluation["fields"] and sid not in differs):
            continue
        rec = {"source": "insight2", "kind": "step_eval", "step": sid, "claim": step["text"],
               **evaluation["fields"].get(sid, {})}
        if sid in differs:
            d = differs[sid]
            rec["equality"] = {"left": d["left"], "right": d["right"],
                               "left_value": d["left_value"], "right_value": d["right_value"]}
        records.append(rec)
    return {"records": records, "checks": checks, "evaluation": evaluation, "summary": summary}
