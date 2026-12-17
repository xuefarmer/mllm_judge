#!/usr/bin/env python3
"""Check a think_i2 probe output before scaling."""
import argparse
import json
from collections import Counter, defaultdict


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True)
    args = ap.parse_args()
    rows = [json.loads(l) for l in open(args.pred, encoding="utf-8")
            if l.strip()]
    by_item = defaultdict(dict)
    for r in rows:
        by_item[r.get("item_id")][r.get("mode")] = r
    print("rows", len(rows), "items", len(by_item),
          "modes", Counter(r.get("mode") for r in rows))
    ok_units = ok_triples = ok_orig = ok_pred = ok_trunc = 0
    qual = Counter()
    for iid, modes in by_item.items():
        r = modes.get("think_i2")
        if not r:
            print("MISSING think_i2", iid)
            continue
        tou = r.get("toulmin") or {}
        tri = r.get("toulmin_triples") or {}
        counts = r.get("i2_units_count") or {}
        tcounts = r.get("i2_triples_count") or {}
        keys = sorted(set(counts) | set(tcounts))
        units_ok = (
            isinstance(tou, dict) and bool(keys)
            and all(0 < (counts.get(k, 0) or 0) <= 3
                    and isinstance(tou.get(k), list)
                    for k in keys))
        triples_ok = (
            isinstance(tri, dict) and bool(keys)
            and all(0 < (tcounts.get(k, 0) or 0) <= 3
                    and isinstance(tri.get(k), list)
                    for k in keys))
        orig_ok = bool(r.get("i2_original_in_prompt"))
        pred_ok = r.get("pred") is not None
        trunc_ok = not r.get("truncated")
        ok_units += units_ok
        ok_triples += triples_ok
        ok_orig += orig_ok
        ok_pred += pred_ok
        ok_trunc += trunc_ok
        for k in keys:
            for u in (tou.get(k) or []):
                qual[u.get("Qualifier")] += 1
        print(
            iid,
            "pred", r.get("pred"), "gold", r.get("gold"),
            "correct", r.get("correct"),
            "tok", r.get("n_gen_tokens"),
            "trunc", r.get("truncated"),
            "triples", tcounts,
            "units", counts,
            "chars", r.get("i2_prompt_chars"),
            "stage_tok", r.get("i2_stage_tokens"),
            "orig_in_prompt", orig_ok,
            "triples_ok", triples_ok,
            "units_ok", units_ok,
        )
        for lab in keys:
            for j, tr in enumerate((tri.get(lab) or [])[:2], 1):
                print("   %s triple%d D=%s | W=%s | C=%s" % (
                    lab, j, (tr.get("D") or "")[:80],
                    (tr.get("W") or "")[:80], (tr.get("C") or "")[:80]))
    n = max(1, len(by_item))
    print("\nPROBE SUMMARY items=%d triples_ok=%d/%d units_ok=%d/%d "
          "orig_in_prompt=%d/%d pred=%d/%d non_trunc=%d/%d" % (
              len(by_item), ok_triples, n, ok_units, n, ok_orig, n,
              ok_pred, n, ok_trunc, n))
    print("qualifiers", dict(qual))


if __name__ == "__main__":
    main()
