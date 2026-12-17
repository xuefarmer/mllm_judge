#!/usr/bin/env python3
"""Prepare a run directory in i1_vlrb_pilot's exact extract-local + e2e format.

The generated run_dir contains:
  samples.jsonl
  benchmark.parquet  (id, query, response=[A,B], human_ranking)
  images/

Supported pairwise benchmarks: vlrb, mllm_pair, mmrb2 (reasoning only), multicrit.
This changes only the data layer; i1_vlrb_pilot.py's extract-local/e2e flow is
kept unchanged.
"""
import argparse
import hashlib
import io
import json
from pathlib import Path

from PIL import Image
from direct_judge_eval import load_image, load_items


def save_png(img, out_dir):
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    data = buf.getvalue()
    h = hashlib.sha256(data).hexdigest()
    path = out_dir / (h + ".png")
    if not path.exists():
        with open(path, "xb") as f:
            f.write(data)
    return path, h


def item_images(row):
    imgs = []
    if row.get("user_content"):
        for part in row["user_content"]:
            if part.get("type") == "image":
                imgs.append(load_image(part["image"]))
    elif row.get("image_obj") is not None:
        imgs.append(load_image(row["image_obj"]))
    return imgs


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--benchmarks",
                    default="vlrb,mllm_pair,mmrb2,multicrit",
                    help="comma-separated: vlrb,mllm_pair,mmrb2,multicrit")
    ap.add_argument("--ids-file", default="")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    img_dir = out_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    wanted = None
    if args.ids_file:
        wanted = set()
        for line in open(args.ids_file, encoding="utf-8"):
            if line.strip():
                d = json.loads(line)
                wanted.add(d.get("item_id") or d.get("id"))

    samples, bench_rows = [], []
    skipped = {}
    for benchmark in [x.strip() for x in args.benchmarks.split(",") if x.strip()]:
        rows = load_items(benchmark, 0, 0, wanted=wanted)
        if benchmark == "mmrb2":
            rows = [r for r in rows
                    if r["item_id"].split(":")[1] == "reasoning"]
        if wanted is not None:
            order = {}
            for line in open(args.ids_file, encoding="utf-8"):
                if line.strip():
                    d = json.loads(line)
                    order.setdefault(d.get("item_id") or d.get("id"), len(order))
            rows.sort(key=lambda r: order.get(r["item_id"], 1e9))
        if args.limit:
            rows = rows[:args.limit]
        for r in rows:
            gold = r.get("gold")
            if gold not in ("A", "B"):
                skipped[r["item_id"]] = "no_AB_gold"
                continue
            imgs = item_images(r)
            if not imgs:
                skipped[r["item_id"]] = "no_image"
                continue
            rels, hashes = [], []
            for im in imgs:
                p, h = save_png(im, img_dir)
                rels.append(str(p.relative_to(out_dir)))
                hashes.append(h)
            digest = hashlib.sha256(
                "".join(hashes).encode("utf-8")).hexdigest()
            row_idx = len(bench_rows)
            item_id = r["item_id"]
            question = str(r["question"])
            resp_a = str(r["resp_a"])
            resp_b = str(r["resp_b"])
            samples.append({
                "sample_id": item_id,
                "dataset_id": item_id,
                "row_index": row_idx,
                "source": benchmark,
                "source_group": benchmark,
                "question": question,
                "image": rels[0],
                "images": rels,
                "image_sha256": digest,
                "gold": gold,
            })
            bench_rows.append({
                "id": item_id,
                "query": question,
                "response": [resp_a, resp_b],
                "human_ranking": [0, 1] if gold == "A" else [1, 0],
            })
    with open(out_dir / "samples.jsonl", "w", encoding="utf-8") as f:
        for row in samples:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    import pyarrow as pa
    import pyarrow.parquet as pq
    pq.write_table(pa.Table.from_pylist(bench_rows),
                   out_dir / "benchmark.parquet")
    print(json.dumps({
        "run_dir": str(out_dir),
        "samples": len(samples),
        "benchmarks": {b: sum(1 for s in samples
                              if s["source"] == b)
                       for b in sorted({s["source"] for s in samples})},
        "skipped": len(skipped),
        "skipped_reasons": {k: sum(1 for v in skipped.values() if v == k)
                            for k in sorted(set(skipped.values()))},
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
