#!/usr/bin/env python3
"""Review the shared source-backed summaries in both orders (forward / reverse).

The summary (kind + condition/rule refs + verbatim result text) is produced ONCE per
chain and shared by both review directions. Review asks the model to also return the
same kinds/labels so we can verify it did not alter the shared material; only the
per-unit verdict and reason are new answers.
"""

import argparse
import hashlib
import json
from pathlib import Path

from run_anchored_summary import KIND, ROOT
from run_triplet_pilot import MODEL, evaluate, save

OUT = ROOT / "results/insight2_triplet/order_review10_qwen3vl8b.json"
UIDS = [
    "vlrb_mathverse_1713",
    "vlrb_mathverse_1039",
    "vlrb_mmmu_pro_validation_Physics_11",
    "vlrb_mmmu_pro_test_Diagnostics_and_Laboratory_Medicine_101",
    "vlrb_mmmu_pro_test_Accounting_170",
    "vlrb_mmmu_pro_test_History_157",
    "vlrb_mmmu_pro_test_Finance_163",
    "vlrb_mmmu_pro_validation_Accounting_3",
    "vlrb_mmmu_pro_test_Economics_108",
    "vlrb_mmmu_pro_test_Physics_307",
]

REVIEW_PROMPT = """Review ONE candidate's reasoning in the exact order given by review_order.
IDs are fixed original positions, not the inspection order. Answer every non-context unit
in the review_order sequence. Judge the move itself; do not solve the whole problem or use
the final answer as a shortcut. Use a cited condition or rule only if it was originally
stated before the unit being checked (its ID is smaller). Never use a larger ID as support.

A reasoning unit's own text may include both what it uses and what it concludes; evaluate
whether its cited conditions and any stated rule support its whole result as written. Treat
an earlier derived result as a provisional input: do not repeat an earlier error in a later
unit that uses it correctly. The candidate's final answer and later explanation remain at
their own IDs; do not silently move them earlier.

Use valid for a justified move, error for an identifiable incorrect calculation, misapplied
rule, unsupported assertion, or invalid link, and uncertain when the shown source text does
not let you decide. Do not call a unit uncertain only because it has no separate rule: a
routine algebraic rewrite can still be checked. Keep approximate values at their shown
precision. Give one short concrete reason per check.

Return JSON with exactly two fields: verdicts and reasons. Each maps every non-context unit
ID (as a string) to your verdict / one short reason. Do not echo kinds, conditions or rules;
those shared summaries are fixed and trusted. Return JSON only."""

REVIEW_PROMPT_V2 = """Review ONE candidate's reasoning in the exact order given by review_order.
IDs are fixed original positions, not the inspection order. Answer every non-context unit
in the review_order sequence. Judge the move itself; do not solve the whole problem or use
the final answer as a shortcut. Use a cited condition or rule only if it was originally
stated before the unit being checked (its ID is smaller). Never use a larger ID as support.

Be skeptical of the candidate's text: nothing is trustworthy just because it is written
confidently. But flag an error only when you can name the concrete mistake.
- Numbers: if a unit's result contains a computed value, recompute that exact operation
  yourself before judging. In your reason show your own value first (e.g. "8300/1.15^2 =
  6277.78, candidate says 6320.93"). Compare only at the displayed precision.
- Formulas: if a unit states or applies a formula or rule, check that it is the correct
  one for the setup described so far and that every symbol keeps its stated meaning.
- Claims: if a unit asserts a fact or conclusion, check that the cited conditions actually
  support that exact claim at its stated strength; watch for logical jumps dressed up as
  "therefore".

Do not over-pick. A correct move with terse wording is valid. Routine algebra needs no
cited rule. Correct rounding at the displayed precision is valid. If the shown material
does not let you check, use uncertain and name what is missing; never flag error on a
hunch.

Treat an earlier derived result as a provisional input: do not repeat an earlier error in
a later unit that uses it correctly. The candidate's final answer and later explanation
remain at their own IDs; do not silently move them earlier.

Use valid for a justified move, error for an identified concrete mistake, uncertain when
you cannot decide from what is shown. Give one short concrete reason per check.

Return JSON with exactly two fields: verdicts and reasons. Each maps every non-context unit
ID (as a string) to your verdict / one short reason. Do not echo kinds, conditions or rules;
those shared summaries are fixed and trusted. Return JSON only."""

REVIEW_PROMPT_V3 = """Review ONE candidate's reasoning in the exact order given by review_order.
IDs are fixed original positions, not the inspection order. Answer every non-context unit
in the review_order sequence. Judge the move itself; do not solve the whole problem or use
the final answer as a shortcut. Use a cited data or warrant ID only if it was originally
stated before the unit being checked (its ID is smaller). Never use a larger ID as support.

Each unit already has the evolved triple, and you must not rewrite it:
- data: the premises this move uses
- warrant: the reasoning link the candidate wrote
- claim: the conclusion text of this unit

You supply the other three Toulmin fields. They are your judgment, not annotations copied
from the candidate and not facts you add into the triple.
- qualifier: how strongly the data and warrant support this claim. Use a short assessment
  such as certain, approximate, only possible, or unsupported.
- rebuttal: the concrete exception or failing condition you can see for this move. Use an
  empty string when you see none.
- backing: whether the warrant itself is supported by the material shown, or what support
  is missing. Use an empty string when the move states no warrant and needs none.

Be skeptical of the candidate's text: nothing is trustworthy just because it is written
confidently. But flag an error only when you can name the concrete mistake.
- Numbers: if a claim contains a computed value, recompute that exact operation yourself
  before judging. In your reason show your own value first. Compare only at the displayed
  precision.
- Formulas: if a warrant states or applies a formula, check that it is the correct one for
  the setup described so far.
- Claims: check that the cited data actually support that claim at the strength you assign.

Do not over-pick. A correct move with terse wording is valid. Routine algebra needs no
cited warrant. Treat an earlier claim as a provisional input: do not repeat an earlier
error in a later unit that uses it correctly.

Use valid for a justified move, error for an identified concrete mistake, uncertain when
you cannot decide from what is shown. Give one short concrete reason per check.

Return JSON with verdicts, reasons, qualifiers, rebuttals, and backings. Each maps every
non-context unit ID (as a string) to one short value. Do not echo data, warrant, or claim.
Return JSON only."""

PROMPTS = {"v1": REVIEW_PROMPT, "v2": REVIEW_PROMPT_V2, "v3": REVIEW_PROMPT_V3}

VERDICTS = ("valid", "error", "uncertain")


JUDGMENT_FIELDS = ("qualifiers", "rebuttals", "backings")


def string_map(idx):
    return {"type": "object",
            "properties": {i: {"type": "string"} for i in idx},
            "required": idx, "additionalProperties": False}


def review_schema(units, judgment=False):
    idx = [str(u["id"]) for u in units if u["kind"] != "context"]
    verdicts = {"type": "object",
                "properties": {i: {"type": "string", "enum": list(VERDICTS)} for i in idx},
                "required": idx, "additionalProperties": False}
    properties = {"verdicts": verdicts, "reasons": string_map(idx)}
    required = ["verdicts", "reasons"]
    if judgment:
        for field in JUDGMENT_FIELDS:
            properties[field] = string_map(idx)
            required.append(field)
    return {"type": "object", "properties": properties, "required": required,
            "additionalProperties": False}


def materialize_review(obj, steps, expected_order):
    expected = {"verdicts", "reasons"}
    judgment = set(JUDGMENT_FIELDS) <= set(obj)
    if judgment:
        expected |= set(JUDGMENT_FIELDS)
    if set(obj) != expected:
        raise ValueError("Invalid review fields")
    by_id = {str(s["id"]): s for s in steps}
    idx = [str(s["id"]) for s in steps if s["kind"] != "context"]
    for field in expected:
        if set(obj[field]) != set(idx):
            raise ValueError(f"Missing or extra unit in {field}")
    checks = []
    for uid in expected_order:
        key = str(uid)
        step = by_id[key]
        verdict = obj["verdicts"][key]
        if verdict not in VERDICTS:
            raise ValueError(f"Invalid verdict at {uid}")
        data = step.get("data", step.get("conditions", []))
        warrant = step.get("warrant", step.get("rule", []))
        check = {"id": uid, "kind": step["kind"], "verdict": verdict,
                 "data": [r["id"] for r in data], "warrant": [r["id"] for r in warrant],
                 "conditions": [r["id"] for r in data], "rule": [r["id"] for r in warrant],
                 "reason": obj["reasons"][key]}
        if judgment:
            check.update({
                "qualifier": " ".join(obj["qualifiers"][key].split()),
                "rebuttal": " ".join(obj["rebuttals"][key].split()),
                "backing": " ".join(obj["backings"][key].split()),
            })
        checks.append(check)
    return checks


def build_cases(summary_cases, uids):
    cases = {k: v for k, v in summary_cases.items() if k.split("|", 1)[0] in uids}
    if {k.split("|", 1)[0] for k in cases} != set(uids):
        raise ValueError("Expected summarized items: " + ", ".join(uids))
    return cases


def review_user(case, direction):
    steps = []
    for step in case["parsed"]["steps"]:
        data = step.get("data", step.get("conditions", []))
        warrant = step.get("warrant", step.get("rule", []))
        claim = step["claim"] if "claim" in step else step["result"]
        steps.append({"id": step["id"], "kind": step["kind"],
                      "data": [r["id"] for r in data],
                      "warrant": [r["id"] for r in warrant],
                      "claim": claim if claim is not None else step["text"]})
    order = [s["id"] for s in steps if s["kind"] != "context"]
    if direction == "reverse":
        order.reverse()
    user = json.dumps({"units": steps, "review_order": order}, ensure_ascii=False)
    return user, order


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--endpoint", default="http://127.0.0.1:8081/v1/chat/completions")
    parser.add_argument("--model", default=str(MODEL))
    parser.add_argument("--prompt-name", choices=sorted(PROMPTS), default="v1")
    parser.add_argument("--uids", nargs="*", default=UIDS)
    parser.add_argument("--dry", action="store_true")
    args = parser.parse_args()
    prompt = PROMPTS[args.prompt_name]
    judgment = args.prompt_name == "v3"
    source = args.summary.read_bytes()
    summary_cases = build_cases(json.loads(source)["cases"], args.uids)
    if args.dry:
        for key, case in summary_cases.items():
            user, order = review_user(case, "forward")
            print(key, "non-context:", len(order), "chars:", len(user))
        print(f"chains: {len(summary_cases)}, calls: {2 * len(summary_cases)} reviews")
        return
    meta = {"model": args.model, "uids": list(args.uids), "review_prompt": prompt,
            "summary_sha256": hashlib.sha256(source).hexdigest(),
            "implementation_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    report = json.loads(args.out.read_text(encoding="utf-8")) if args.out.exists() else {
        "meta": meta, "cases": {}}
    if report["meta"] != meta:
        parser.error("Existing output uses different inputs, prompt or model; use another --out.")
    for pos, (key, summary_case) in enumerate(summary_cases.items()):
        case = report["cases"].setdefault(key, {})
        # Alternate which direction runs first to spread any warm-up bias.
        directions = ("reverse", "forward") if pos % 2 else ("forward", "reverse")
        for direction in directions:
            if direction in case:
                continue
            steps = summary_case["parsed"]["steps"]
            user, order = review_user(summary_case, direction)
            case[direction] = evaluate(
                args.endpoint, args.model, prompt, user, review_schema(steps, judgment),
                lambda obj: materialize_review(obj, steps, order))
            save(args.out, report)
            status = case[direction].get("invalid", "OK")
            print(key, direction, status, flush=True)


if __name__ == "__main__":
    main()
