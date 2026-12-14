#!/usr/bin/env python3
"""Select at most 4 most important source units and annotate them with Data, Warrant, Claim.

Data, Warrant, and Claim are the previous premise, reasoning link, and conclusion.
Qualifier, Rebuttal, and Backing are not extracted here; a later judgment fills them."""

import argparse
import hashlib
import json
import random
import re
from pathlib import Path

from backward_common import read_jsonl
from run_triplet_pilot import MODEL, POOL, ROOT, evaluate, save

OUT = ROOT / "results/insight2_triplet/toulmin_pilot_qwen3vl8b.json"
RELATION = re.compile(r"[=≈≃≤≥<>≅]|\\(?:approx|equiv|implies|leq|geq)\b")
OPTION = re.compile(r"^[A-J](?:[.):]\s+\S|\.?$)")
MATH = re.compile(r"\\\[.*?\\\]|\\\(.*?\\\)|(?<!\\)\$\$.*?(?<!\\)\$\$"
                  r"|(?<![\\$])\$(?!\$)[^\n$]*?(?<!\\)\$", re.S)
BOUNDARY = re.compile(r"\r\n|\r|\n|(?<=[.!?])\s+(?=[A-Z][a-z])|(?<=,)\s+(?=and since\b)")
ABBREVIATION = re.compile(r"\b(?:e\.g|i\.e|vs|etc|fig|eq|dr|mr|mrs|prof|no|st)\.$", re.I)
OPTION_PREFIX = re.compile(r"[A-J]\.")
KIND = ("premise", "reasoning", "context")
FORM_KIND = ("equality", "relation", "binding")
REF_FIELDS = ("data", "warrant")
# Older readers still look up the triple names. They mirror Data, Warrant, and Claim.
ALIASES = {"data": "conditions", "warrant": "rule"}

PROMPT = """Organize the most important parts of a candidate's reasoning by selecting at most
4 source IDs, not by rewriting it.
This is the previous triple under Toulmin names: data is the premise, warrant is the
reasoning link, and the program copies the current unit as the claim. Select the AT MOST
4 source units whose correctness matters most for the final answer; do NOT annotate every
ID. Prefer premise/reasoning moves; do not select headings or context units. Annotate
each selected ID independently of whether it is correct. Do not output claim text, and do
not output qualifier, rebuttal, or backing. Those three are filled later by a judgment,
not here.

- kind: premise = a new given, observation, assumption or general rule as stated by the
  candidate; reasoning = an actual calculation, inference, conclusion, or selected answer;
  context = a plain heading or a planned operation, not a claim. A formula or explicit
  answer is never context. "Given:", "Using a calculator:" and "Rounding:" are context.
- data: the premises used by this move. Cite the IDs that actually contain the inputs.
  Prefer the specific stated values or claims, not a heading or the nearest ID. If this
  unit states its own input alongside the claim, you may cite this ID. For a substitution,
  check each stated value the candidate plugged in, including an explicit choice of index.
  For an arithmetical rewrite, cite the expression being rewritten, not its heading.
- warrant: the reasoning link the candidate actually wrote. Cite IDs with the justification,
  operation, or transition. If a previous equation is the general formula used in a
  substitution, cite it here. A lead-in can be a warrant reference if it names the operation.
  Cite this ID only if it explicitly contains that link. If unstated, use [].
- forms: every checkable statement in this unit, transcribed once. Later stages use
  these forms and do not reinterpret the wording. Each item has kind, left, and right.
  Do not evaluate and do not correct the claim.
  equality: a numeric calculation. left is the unsimplified expression, right is the
  claimed value. Python only: pi, **, sin/cos/sqrt/atan, rad(n) for a degree angle,
  decimals for percents (12% is 0.12). No LaTeX and no variables. Drop a leading name,
  so "k = 1.2 + 3.4 = 4.7" is left "1.2 + 3.4" and right "4.7".
  relation: a formula or identity that still contains symbols. left and right are the
  two sides in the same plain notation. Do not turn it into a corrected formula.
  binding: the candidate assigns a symbol or a role. left is that symbol or role,
  right is what they assign to it, as they wrote it.
  Use [] when the unit states none of these.

Use unique IDs in ascending order in each list. Never cite a later ID. For context IDs
both lists are empty and forms is []. Do not supply missing premises, guess the
intended answer, or fix an error. Keep later explanations at their own IDs; never insert
them into an earlier step.

Example: 1 "x = 2", 2 "Double x:", 3 "2x = 5".
1 is premise with forms [{kind: binding, left: "x", right: "2"}]; 2 is context with
forms []; 3 is reasoning with data [1], warrant [2], and forms
[{kind: relation, left: "2*x", right: "5"}]. The original wrong claim at 3 is retained.
Return a JSON object with `selected` (the selected IDs in original ascending order, at
most 4) and `units` (one annotation for each selected ID only)."""


def source_units(text):
    """Split at newlines or prose sentence boundaries outside delimited math."""
    math = iter(MATH.finditer(text))
    protected = next(math, None)
    units, start = [], 0

    def add(end):
        raw = text[start:end]
        if raw.strip():
            lo, hi = start + len(raw) - len(raw.lstrip()), start + len(raw.rstrip())
            units.append({"id": len(units) + 1, "start": lo, "end": hi, "text": text[lo:hi]})

    for boundary in BOUNDARY.finditer(text):
        p = boundary.start()
        while protected and protected.end() <= p:
            protected = next(math, None)
        if protected and protected.start() <= p < protected.end():
            continue
        if "\n" not in boundary[0] and "\r" not in boundary[0]:
            left = text[start:p]
            if ABBREVIATION.search(left) or OPTION_PREFIX.fullmatch(left.strip()):
                continue
        add(p)
        start = boundary.end()
    add(len(text))
    if " ".join(" ".join(u["text"].split()) for u in units) != " ".join(text.split()):
        raise ValueError("Source segmentation lost content")
    return units


def object_schema(props):
    return {"type": "object", "properties": props, "required": list(props),
            "additionalProperties": False}


def schema_for(units):
    row = object_schema({
        "kind": {"type": "string", "enum": list(KIND)},
        **{field: {"type": "array", "items": {"type": "integer"}} for field in REF_FIELDS},
        "forms": {
            "type": "array",
            "items": object_schema({
                "kind": {"type": "string", "enum": list(FORM_KIND)},
                "left": {"type": "string"},
                "right": {"type": "string"},
            }),
        },
    })
    schema = {
        "type": "object",
        "properties": {
            "selected": {
                "type": "array", "items": {"type": "integer"},
                "minItems": 1, "maxItems": 4, "uniqueItems": True,
            },
            "units": {
                "type": "object",
                "properties": {
                    str(u["id"]): {"$ref": "#/$defs/label"} for u in units
                },
                "additionalProperties": False,
            },
        },
        "required": ["selected", "units"],
        "additionalProperties": False,
        "$defs": {"label": row},
    }
    return schema


def materialize(obj, units):
    labels = obj.get("units")
    selected = obj.get("selected")
    if (not isinstance(selected, list) or not selected
            or len(selected) > 4
            or any(type(i) is not int for i in selected)
            or len(set(selected)) != len(selected)):
        raise ValueError("selected must contain 1-4 unique integer IDs")
    valid_ids = {u["id"] for u in units}
    if any(i not in valid_ids for i in selected):
        raise ValueError("selected contains an unknown ID")
    if set(labels) != {str(i) for i in selected}:
        raise ValueError("Units must cover exactly the selected IDs")
    by_id = {u["id"]: u for u in units}
    selected_sorted = sorted(selected)
    steps, issues = [], []
    for idx in selected_sorted:
        unit = by_id[idx]
        raw = unit["text"]
        row = labels[str(idx)]
        forms = row.get("forms")
        expected = {"kind", *REF_FIELDS, "forms"}
        form_ok = isinstance(forms, list) and all(
            isinstance(item, dict) and set(item) == {"kind", "left", "right"}
            and item["kind"] in FORM_KIND
            and all(isinstance(item[k], str) for k in ("left", "right"))
            for item in forms)
        if (not isinstance(row, dict) or set(row) != expected
                or row["kind"] not in KIND
                or not all(isinstance(row[k], list) for k in REF_FIELDS)
                or not form_ok):
            raise ValueError(f"Invalid annotation at {idx}")
        context = row["kind"] == "context"
        claim = None if context else raw
        cleaned = [
            {"kind": item["kind"], "left": item["left"].strip(), "right": item["right"].strip()}
            for item in forms if item["left"].strip() or item["right"].strip()
        ]
        step = {**unit, "kind": row["kind"], "claim": claim, "result": claim, "forms": cleaned}
        for field in REF_FIELDS:
            ids = sorted({i for i in row[field] if type(i) is int and 0 < i <= idx})
            if len(ids) != len(row[field]):
                issues.append({"id": idx, "issue": f"invalid_{field}_ids"})
            if context and ids:
                issues.append({"id": idx, "issue": f"context_has_{field}"})
            if field == "data" and any(labels.get(str(i), {}).get("kind") == "context"
                                       for i in ids):
                issues.append({"id": idx, "issue": "context_used_as_data"})
            step[field] = [{"id": i, "text": by_id[i]["text"]} for i in ids
                           if i in by_id]
        if context and step["forms"]:
            issues.append({"id": idx, "issue": "context_has_forms"})
        for source, alias in ALIASES.items():
            step[alias] = step[source]
        if context and (RELATION.search(raw) or OPTION.search(raw)):
            issues.append({"id": idx, "issue": "claim_marked_context"})
        steps.append(step)
    return {"steps": steps, "issues": issues, "selected": selected_sorted}

def summarize(units, endpoint, model):
    # The question is deliberately omitted: the task is transcription, not solving.
    user = json.dumps({str(u["id"]): u["text"] for u in units}, ensure_ascii=False)
    return evaluate(endpoint, model, PROMPT, user, schema_for(units),
                    lambda result: materialize(result, units))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--endpoint", default="http://127.0.0.1:8081/v1/chat/completions")
    parser.add_argument("--model", default=str(MODEL))
    parser.add_argument("--uids", nargs="*", help="Explicit pilot uids; default is the original six-item sample")
    parser.add_argument("--dry", action="store_true")
    args = parser.parse_args()
    pool = read_jsonl(POOL)
    if args.uids:
        by_uid = {row["uid"]: row for row in pool}
        samples = [by_uid[uid] for uid in args.uids]
    else:
        samples = [
            row for source, n in (("mathverse", 2), ("mmmu_pro", 4))
            for row in random.Random(42).sample(
                sorted((r for r in pool if r["sub_source"] == source), key=lambda r: r["uid"]), n)
        ]
    chains = {
        f"{item['uid']}|{label}": item[field]
        for item in samples
        for label, field in (("wrong", "other_wrong_response"), ("gold", "gold_response"))
    }
    if args.dry:
        for uid, text in chains.items():
            print(uid, len(source_units(text)))
        return
    meta = {"format": "toulmin_v1", "model": args.model, "prompt": PROMPT,
            "input_sha256": hashlib.sha256(POOL.read_bytes()).hexdigest(),
            "implementation_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    report = json.loads(args.out.read_text(encoding="utf-8")) if args.out.exists() else {
        "meta": meta, "cases": {}}
    if report["meta"] != meta:
        parser.error("Existing output uses different inputs, implementation or model; use another --out.")
    for key, text in chains.items():
        if key in report["cases"]:
            continue
        units = source_units(text)
        if not units:
            raise ValueError(f"No source units for {key}")
        result = summarize(units, args.endpoint, args.model)
        report["cases"][key] = {"original": text, "source_units": units, **result}
        save(args.out, report)
        print(key, result.get("invalid") or f"{len(result['parsed']['issues'])} alerts",
              f"({len(units)} source units)", flush=True)


if __name__ == "__main__":
    main()
