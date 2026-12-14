#!/usr/bin/env python3
"""Check generated Toulmin six-field records: format completeness and field use."""
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path


def field_stats(rows):
    n = len(rows)
    if not n:
        return None
    qual = Counter((r.get("qualifier") or "missing") for r in rows)
    return {
        "n": n,
        "json_ok": sum(bool(r.get("json_ok")) for r in rows) / n,
        "complete": sum(bool(r.get("complete")) for r in rows) / n,
        "qualifier_valid": sum((r.get("qualifier") or "") in
                               ("certain", "approximate", "possible", "unsupported")
                               for r in rows) / n,
        "qualifier_dist": dict(qual),
        "rebuttal_nonempty": sum(bool((r.get("rebuttal") or "").strip())
                                 for r in rows) / n,
        "backing_nonempty": sum(bool((r.get("backing") or "").strip())
                                for r in rows) / n,
        "truncated": sum(bool(r.get("truncated")) for r in rows) / n,
        "mean_gen_tokens": sum(int(r.get("n_gen_tokens") or 0)
                               for r in rows) / n,
        "mean_primary_tokens": sum(int(r.get("primary_n_gen_tokens")
                                       or r.get("n_gen_tokens") or 0)
                                   for r in rows) / n,
        "fallback_json": sum(bool(r.get("fallback_json")) for r in rows) / n,
        "json_only": sum(bool(r.get("json_only")) for r in rows) / n,
        "complete_n": sum(bool(r.get("complete")) for r in rows),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pred", required=True)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    rows = [json.loads(l) for l in open(args.pred, encoding="utf-8") if l.strip()]
    report = {"overall": field_stats(rows), "by_category": {}, "by_modality": {}}
    for name, key in (("by_category", "category"), ("by_modality", "modality")):
        g = defaultdict(list)
        for r in rows:
            g[r.get(key, "unknown")].append(r)
        for k, rs in sorted(g.items()):
            report[name][k] = field_stats(rs)

    print("## Overall")
    print(json.dumps(report["overall"], ensure_ascii=False, indent=2))
    for name in ("by_category", "by_modality"):
        print("\n##", name)
        print("| slice | n | json_ok | complete | qualifier_valid | rebuttal_nonempty | backing_nonempty |")
        print("|---|---:|---:|---:|---:|---:|---:|")
        for k, s in report[name].items():
            print("| %s | %d | %.3f | %.3f | %.3f | %.3f | %.3f |" % (
                k, s["n"], s["json_ok"], s["complete"],
                s["qualifier_valid"], s["rebuttal_nonempty"], s["backing_nonempty"]))

    print("\n## examples")
    for r in rows[:5]:
        print("-", r["id"], r["category"], "|", r.get("qualifier"),
              "| R:", (r.get("rebuttal") or "")[:100],
              "| B:", (r.get("backing") or "")[:100])

    if args.out:
        Path(args.out).write_text(json.dumps(report, ensure_ascii=False, indent=2),
                                  encoding="utf-8")
        print("\nwrote", args.out)


if __name__ == "__main__":
    main()
