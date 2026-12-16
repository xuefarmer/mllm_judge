"""Analysis for the overnight I1 experiments. No model, thresholds or training."""

import math
import random
from collections import Counter, defaultdict
from itertools import combinations

from i1_joint_eval import plans_and_probes
from i1_vlrb_pilot import ABSTENTIONS, normalize

SIGNALS = ("answer_mean_logprob", "first_answer_top2_margin", "prefill_selectivity",
           "prefill_image_share")
CHOICES = {"A", "B"}


def mean(values):
    values = list(values)
    return sum(values) / len(values) if values else None


def effect(values, seed, draws=4000):
    if not values:
        return {"items": 0, "delta": None, "ci95": None}
    rng = random.Random(seed)
    n = len(values)
    boot = sorted(sum(rng.choices(values, k=n)) / n for _ in range(draws)) if n >= 2 else []
    return {"items": n, "delta": mean(values),
            "ci95": [boot[int(0.025 * draws)], boot[int(0.975 * draws) - 1]] if boot else None,
            "nonzero_item_differences": sum(x != 0 for x in values)}


def paired(items, arms, orders, records, comparisons, seed):
    complete = [i for i in items if all((i, o, a) in records for a in arms for o in orders[i])]
    out = {"planned_items": len(items), "complete_items": len(complete), "arms": {}, "comparisons": {}}
    for arm in arms:
        by_item = [[records[i, o, arm] for o in orders[i]] for i in complete]
        rows = [r for rr in by_item for r in rr]
        dual_valid = [rr for rr in by_item if len(rr) == 2 and all(r["prediction"] in CHOICES for r in rr)]
        out["arms"][arm] = {
            "outputs": len(rows), "correct": sum(r["prediction"] == r["gold"] for r in rows),
            "accuracy": mean(mean(r["prediction"] == r["gold"] for r in rr) for rr in by_item),
            "unparsed": sum(r["prediction"] not in CHOICES for r in rows),
            "budget_hits": sum(r.get("think_budget_hit", False) for r in rows),
            "mean_input_tokens": mean(r["judge_input_tokens"] for r in rows if r.get("judge_input_tokens") is not None),
            "two_order_valid_items": len(dual_valid),
            "identity_order_flips": sum((rr[0]["prediction"] == rr[0]["gold"]) !=
                                        (rr[1]["prediction"] == rr[1]["gold"]) for rr in dual_valid),
        }
    for left, right in comparisons:
        item_diffs, transitions = [], Counter()
        for i in complete:
            diffs = []
            for o in orders[i]:
                a, b = records[i, o, left], records[i, o, right]
                if a["gold"] != b["gold"]:
                    raise ValueError(f"Mismatched paired gold: {i}, {o}")
                x, y, gold = a["prediction"], b["prediction"], a["gold"]
                diffs.append(int(y == gold) - int(x == gold))
                transitions["rescued"] += x in CHOICES and x != gold and y == gold
                transitions["recovered_unparsed"] += x not in CHOICES and y == gold
                transitions["harmed"] += x == gold and y != gold
                transitions["harmed_to_unparsed"] += x == gold and y not in CHOICES
                transitions["verdict_flips"] += x in CHOICES and y in CHOICES and x != y
            item_diffs.append(mean(diffs))
        out["comparisons"][f"{right}_minus_{left}"] = {**effect(item_diffs, seed), **transitions}
    return out


def historical_joint(joint, logprob, seed):
    items = sorted(joint.keys() & logprob.keys())
    records, corrections = {}, Counter()
    arms = ("baseline", "unfiltered", "attention_topk", "random_matched", "logprob_topk")
    for sid in items:
        a, b = joint[sid], logprob[sid]
        if ((a["gold"], a["swapped"]) != (b["gold"], b["swapped"])
                or b["config"] != {**a["config"], "score": "answer_mean_logprob"}):
            raise ValueError(f"Historical logprob pairing/config mismatch: {sid}")
        for arm, row in a["arms"].items():
            records[sid, False, arm] = {**row, "gold": a["gold"]}
        raw = b["arm"]
        base = a["arms"]["baseline"]
        fixed = base if not raw["evidence"] else raw
        if not raw["evidence"]:
            corrections["empty_replaced_with_same_item_baseline"] += 1
            corrections["changed_prediction"] += raw["prediction"] != fixed["prediction"]
        records[sid, False, "logprob_topk"] = {**fixed, "gold": a["gold"]}
    out = paired(items, arms, dict.fromkeys(items, (False,)), records,
                 [("baseline", "unfiltered"), ("random_matched", "attention_topk"),
                  ("random_matched", "logprob_topk"), ("attention_topk", "logprob_topk")], seed)
    return {**out, "joint_rows": len(joint), "logprob_rows": len(logprob), "audit": corrections}


def historical_i2(rows, seed):
    arms = ("think", "i2_toulmin_struct", "i2_flat_ctrl", "i2_shuffled_ctrl")
    records = {(r["item_id"], r["swapped"], r["mode"]): {**r, "prediction": r["pred"]} for r in rows}
    if len(records) != len(rows):
        raise ValueError("Duplicate historical I2 results")
    orders = {}
    for sid, order, arm in records:
        if arm == "think":
            if sid in orders:
                raise ValueError(f"Duplicate I2 baseline: {sid}")
            orders[sid] = (order,)
    out = paired(sorted(orders), arms, orders, records,
                 [(a, "i2_toulmin_struct") for a in arms if a != "i2_toulmin_struct"], seed)
    return {**out, "raw_rows_by_arm": Counter(r["mode"] for r in rows)}


def signal_report(run_dir, features, labels, seed, budget):
    samples, plans, probes = plans_and_probes(run_dir)
    values, dropped = {}, Counter()
    hidden = {}
    for pid, feature in features.items():
        label = labels.get(pid)
        if feature["reader_status"] != "answered":
            dropped["reader_" + feature["reader_status"]] += 1
            continue
        if not label:
            dropped["unlabeled"] += 1
            continue
        if (pid not in probes or feature["question"] != probes[pid]["question"]
                or feature["image_sha256"] != probes[pid]["image_sha256"]):
            raise ValueError(f"Probe identity mismatch: {pid}")
        ref = normalize(label["reference"])
        if not ref or ref in ABSTENTIONS:
            dropped["unscorable_reference"] += 1
            continue
        scores = {key: feature.get(key) for key in SIGNALS}
        if any(not isinstance(x, (int, float)) or not math.isfinite(x) for x in scores.values()):
            dropped["missing_signal"] += 1
            continue
        accepted = {ref, *(normalize(x) for x in label.get("accepted_answers", []))}
        values[pid] = (int(normalize(feature["answer"]) in accepted), scores)
        if feature.get("hidden_path"):
            try:
                import numpy as np
                x = np.load(run_dir / "joint_probe" / feature["hidden_path"], allow_pickle=False).astype(float)
                if x.ndim == 2 and len(x) >= 2:
                    x /= np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)
                    score = float(np.mean(np.sum(x[:-1] * x[1:], axis=1)))
                    if math.isfinite(score):
                        hidden[pid] = score
            except (ImportError, OSError, ValueError):
                pass

    def summarize(ids):
        ranking, errors, kept, all_ids = defaultdict(list), defaultdict(list), [], set()
        coverable, mixed = 0, 0
        for sid in ids:
            available = [pid for pid in plans[sid] if pid in values]
            all_ids.update(available)
            pos = [pid for pid in available if values[pid][0]]
            neg = [pid for pid in available if not values[pid][0]]
            if pos and neg:
                mixed += 1
                for key in SIGNALS:
                    ranking[key].append(mean((0.5 if values[p][1][key] == values[n][1][key] else
                                              int(values[p][1][key] > values[n][1][key]))
                                             for p in pos for n in neg))
            if not available:
                continue
            answered = [pid for pid in plans[sid] if pid in features and features[pid]["reader_status"] == "answered"]
            if len(available) != len(answered):
                continue
            n = len(available)
            k = min(n, max(1, round(budget * n)))
            coverable += k < n
            kept.append((k, n))
            errors["random_expected"].append((k * len(neg) / n, k))
            for key in SIGNALS:
                # Fractionally average ties at the margin instead of favoring extraction order.
                threshold = sorted((values[p][1][key] for p in available), reverse=True)[k - 1]
                above = [p for p in available if values[p][1][key] > threshold]
                tied = [p for p in available if values[p][1][key] == threshold]
                err = sum(not values[p][0] for p in above)
                err += (k - len(above)) * sum(not values[p][0] for p in tied) / len(tied)
                errors[key].append((err, k))
        pooled = {}
        for key in (*SIGNALS, "hidden_consistency"):
            data = [(values[p][0], hidden[p] if key == "hidden_consistency" else values[p][1][key])
                    for p in sorted(all_ids) if key != "hidden_consistency" or p in hidden]
            pos, neg = [s for y, s in data if y], [s for y, s in data if not y]
            auc = mean(0.5 if x == y else int(x > y) for x in pos for y in neg)
            pooled[key] = {"probes": len(data), "positive": len(pos), "auroc": auc}
        return {"planned_items": len(ids), "unique_labeled_probes": len(all_ids), "mixed_items": mixed,
                "within_item_concordance_minus_chance": {k: effect([x - 0.5 for x in ranking[k]], seed)
                                                         for k in SIGNALS},
                "within_item_concordance": {k: mean(ranking[k]) for k in SIGNALS},
                "signal_contrasts": {f"{b}_minus_{a}": effect([y - x for x, y in zip(ranking[a], ranking[b])], seed)
                                     for a, b in combinations(SIGNALS, 2)},
                "fixed_budget_fully_labeled_items": len(kept), "fixed_budget_can_filter_items": coverable,
                "realized_coverage": sum(k for k, _ in kept) / sum(n for _, n in kept) if kept else None,
                "fixed_budget_micro_error_rate": {key: (sum(x for x, _ in errors[key]) /
                                                         sum(n for _, n in errors[key])) if kept else None
                                                  for key in (*SIGNALS, "random_expected")},
                "pooled_auroc_descriptive": pooled}

    by_source = defaultdict(list)
    for sid in plans:
        by_source[samples[sid]["source_group"]].append(sid)
    return {"reference": "Agreement with HY references, not human-verified correctness", "requested_budget": budget,
            "features": len(features), "references": len(labels), "usable_probes": len(values), "dropped": dropped,
            "overall": summarize(list(plans)), "by_source": {s: summarize(ids) for s, ids in sorted(by_source.items())}}
