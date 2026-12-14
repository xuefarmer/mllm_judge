#!/usr/bin/env python3
"""Insight-level validation against human first-error annotations (no judge).

- I1 on perception items (data/insight2_vlrb/pool.jsonl): for the wrong answer, was the
  annotated first error turned into a question, what did the blind reading say, and was a
  visual record produced for it.
- I2 on reasoning items (reasoning_pool.jsonl): for the wrong answer, which unit holds the
  annotated first error, and did that unit get a concrete Rebuttal or a calculator difference.
- I3: checklist per question, dumped for manual reading.
Both answers are run; everything found on the correct answer is kept for manual checking.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from insight1_visual import run_insight1
from insight2_reasoning import run_insight2
from insight3_checklist import build_checklist
from schema import ROOT, clean_question, require_vision, save_json, squash

LOCK = threading.Lock()
DATA = ROOT / "data/insight2_vlrb"


def toks(s):
    return set(re.findall(r"[a-z]+|\d+(?:\.\d+)?|[^\sa-z\d\\{}()\[\],.:;$]", squash(s).lower()))


def overlap(text, first_error):
    """Share of first_error tokens found in text (1.0 when one contains the other)."""
    a, b = squash(text).lower(), squash(first_error).lower()
    if not a or not b:
        return 0.0
    if b in a or a in b:
        return 1.0
    tb = toks(b)
    return len(toks(a) & tb) / max(1, len(tb))


def load(path):
    return [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]


def score_i1(trace, fe):
    readings = trace.get("readings") or []
    best = max(readings, key=lambda r: overlap(r.get("claim"), fe), default=None)
    covered = best is not None and overlap(best.get("claim"), fe) >= 0.5
    rec_hit = any(overlap(r.get("claim"), fe) >= 0.5 for r in trace.get("records") or [])
    return {"n_questions": len(trace.get("questions") or []), "n_records": len(trace.get("records") or []),
            "covered": covered, "reported": rec_hit,
            "match": {k: best.get(k) for k in ("claim", "question_zh", "answer", "keep", "filter_reason",
                                                "contradiction", "mean_logprob")} if covered else None}


def score_i2(trace, fe):
    steps = [s for s in (trace.get("summary") or {}).get("steps", []) if s.get("kind") != "context"]
    recs = {r["step"]: r for r in trace.get("records") or []}
    best = max(steps, key=lambda s: overlap(s.get("text"), fe), default=None)
    located = best is not None and overlap(best.get("text"), fe) >= 0.5
    flagged = [sid for sid, r in recs.items() if r.get("rebuttal") or r.get("equality")]
    out = {"n_units": len(steps), "n_flagged": len(flagged), "located": located,
           "eval_failed": bool((trace.get("evaluation") or {}).get("failed"))}
    if located:
        r = recs.get(best["id"], {})
        out.update(first_error_step=best["id"], detected=bool(r.get("rebuttal") or r.get("equality")),
                   flagged_before=[s for s in flagged if s < best["id"]], record=r)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--n-i1", type=int, default=12)
    p.add_argument("--n-i2", type=int, default=12)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--endpoint", default="http://127.0.0.1:8081/v1/chat/completions")
    p.add_argument("--model", default=str(ROOT / "models/Qwen3-VL-8B-Instruct-mlx-8bit"))
    p.add_argument("--out", type=Path, default=ROOT / "results/pipeline/validate_insights_local8b.json")
    p.add_argument("--workers", type=int, default=2)
    args = p.parse_args()

    ann = {r["uid"]: r for r in load(DATA / "error_annotations.jsonl")}
    rng = random.Random(args.seed)
    perc = sorted(r["uid"] for r in load(DATA / "pool.jsonl") if ann.get(r["uid"], {}).get("error_type") == "perception")
    reas = sorted(r["uid"] for r in load(DATA / "reasoning_pool.jsonl"))
    pool = {r["uid"]: r for r in load(DATA / "pool.jsonl") + load(DATA / "reasoning_pool.jsonl")}
    plan = [(u, "1") for u in rng.sample(perc, args.n_i1)] + [(u, "2") for u in rng.sample(reas, args.n_i2)]

    require_vision(args.endpoint, args.model)
    report = json.loads(args.out.read_text()) if args.out.exists() else {"meta": vars(args) | {"out": str(args.out)}, "cases": {}}

    def work(uid, ins):
        it, fe = pool[uid], ann[uid]["first_error"]
        q, imgs = clean_question(it["prompt_text"]), it["image_paths"]
        with LOCK:
            case = report["cases"].setdefault(uid, {"insight": ins, "error_type": ann[uid]["error_type"],
                                                    "first_error": fe, "diagnosis": ann[uid]["diagnosis"]})
        if "checklist" not in case:
            case["checklist"] = build_checklist(args.endpoint, args.model, q)
        for side, field in (("wrong", "other_wrong_response"), ("gold", "gold_response")):
            if side in case:
                continue
            run = run_insight1 if ins == "1" else run_insight2
            trace = run(args.endpoint, args.model, q, it[field], imgs)
            case[side] = {"trace": trace}
            if side == "wrong":
                case[side]["score"] = (score_i1 if ins == "1" else score_i2)(trace, fe)
            with LOCK:
                save_json(args.out, report)
        return case

    t0 = time.time()
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(work, u, i): u for u, i in plan}
        for f in as_completed(futs):
            try:
                c = f.result()
                print(f"[{time.time()-t0:.0f}s] {futs[f]} I{c['insight']} {json.dumps(c['wrong']['score'], ensure_ascii=False)[:160]}", flush=True)
            except Exception as exc:  # noqa: BLE001
                print(futs[f], "ERROR", repr(exc), flush=True)
    with LOCK:
        save_json(args.out, report)


if __name__ == "__main__":
    main()
