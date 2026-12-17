#!/usr/bin/env python3
"""Create blinded, immutable review queues from an existing VLRB I1 run."""
import argparse
import hashlib
import json
from pathlib import Path

import pyarrow.parquet as pq


def rows(path):
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--parquet", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    a = p.parse_args()
    if a.out_dir.exists():
        p.error(f"Output already exists; choose a fresh directory: {a.out_dir}")
    samples = {r["sample_id"]: r for r in rows(a.run_dir / "samples.jsonl")}
    extracted = {r["sample_id"]: r for r in rows(a.run_dir / "local4b_extractions.jsonl")}
    features_path = a.run_dir / "joint_probe/probe_features.jsonl"
    features = {r["sample_id"]: r for r in rows(features_path)}
    table = pq.read_table(a.parquet, columns=["id", "query", "response", "human_ranking"]).to_pylist()
    a.out_dir.mkdir(parents=True)
    fact_rows, claim_rows, key_map = [], [], []
    for sid, sample in sorted(samples.items()):
        idx = sample["row_index"]
        item = table[idx]
        if str(item["id"]) != str(sample["dataset_id"]):
            raise ValueError(f"Parquet/run identity mismatch: {sid}")
        rank = item["human_ranking"]
        gold = "A" if int(rank[0]) < int(rank[1]) else "B"
        responses = item["response"]
        claims = []
        for side, response in zip(("A", "B"), responses):
            claims.append({"text": response})
            claim_rows.append({"item_id": sid, "side": side, "response_text": response,
                               "review_claim_faithful": None, "visual_claims": [],
                               "reviewer_id": None})
        ext = extracted[sid]["results"]["v2"]
        for side in ("A", "B"):
            for qi, question in enumerate(ext[side]["parsed"]["questions"][:2]):
                q = question["question"].strip()
                pid = hashlib.sha256((sample["image_sha256"] + "\n" + q).encode()).hexdigest()
                feature = features.get("probe:" + pid)
                fid = hashlib.sha256(f"{sid}:{side}:{qi}".encode()).hexdigest()[:20]
                key_map.append({"fact_id": fid, "item_id": sid, "side": side, "question_index": qi})
                fact_rows.append({"fact_id": fid,
                    "image": sample["image"], "image_sha256": sample["image_sha256"],
                    "neutral_question": q, "blind_reader_answer": question.get("answer"),
                    "reader_signals": ({k: feature.get(k) for k in (
                        "first_answer_top2_margin", "answer_mean_logprob", "prefill_selectivity")}
                        if feature else None),
                    "review_reader_supported": None, "review_visual_answer": None,
                    "review_answer_confidence": None, "review_relevant_to_quality": None,
                    "review_candidate_claim_faithful": None, "reviewer_id": None})
    # Gold and preference are stored separately so blinders can score facts without seeing them.
    labels = [{"item_id": sid, "gold": "A" if int(table[s["row_index"]]["human_ranking"][0]) <
               int(table[s["row_index"]]["human_ranking"][1]) else "B"}
              for sid, s in sorted(samples.items())]
    (a.out_dir / "fact_review.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False)+"\n" for x in fact_rows), encoding="utf-8")
    (a.out_dir / "claim_review.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False)+"\n" for x in claim_rows), encoding="utf-8")
    (a.out_dir / "labels_sealed.jsonl").write_text("".join(json.dumps(x)+"\n" for x in labels), encoding="utf-8")
    (a.out_dir / "fact_key_sealed.jsonl").write_text("".join(json.dumps(x)+"\n" for x in key_map), encoding="utf-8")
    manifest = {"items": len(samples), "facts": len(fact_rows), "claims": len(claim_rows),
        "run_dir": str(a.run_dir.resolve()), "parquet_sha256": sha(a.parquet),
        "samples_sha256": sha(a.run_dir / "samples.jsonl"),
        "extractions_sha256": sha(a.run_dir / "local4b_extractions.jsonl"),
        "features_sha256": sha(features_path)}
    (a.out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
