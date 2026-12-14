#!/usr/bin/env python3
"""批二：冻结裁判上下文里的 teacher-forced 前缀读数（protocol_v1_amend5.batch2_readouts）。

R1      写评语前倾向：原裁判输入 + 裁决前缀 → A/B 概率（主/次两个前缀）
R1_post 同管线复现：原裁判输入 + 冻结评语（截至裁决字母前）→ A/B 概率
R2      评语移植：顺序 Y 的输入 + 顺序 X 的冻结评语（relabeled / verbatim）→ A/B 概率
R3      答案信念：裁判输入（或回答被隐去的基线）+ 解题前缀 → 金标/自答/他人错答的对数概率

只做前向，不自由生成。断点续跑（按 key）。用法：
  env/bin/python scripts/formal/mech/readout_run.py --dry            # 只构建输入并检查，不加载权重
  env/bin/python scripts/formal/mech/readout_run.py [--limit N] [--only uid1,uid2]
"""

import argparse
import json
import os
import re
import statistics
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from replay_common import (  # noqa: E402
    BASE, GEN_SUPP, JUDGE_SUPP, MECH_DIR, MODEL_PATH, build_prompt_inputs, load_pool, load_tasks, read_jsonl,
    verdict_char_pos,
)
from common import build_judge_messages  # noqa: E402

OUT_DIR = os.path.join(BASE, "results", "formal", "readout")
PROTO = json.load(open(os.path.join(BASE, "formal", "protocol_v1_amend5.json"), encoding="utf-8"))
B2 = PROTO["batch2_readouts"]
PFX1 = B2["R1_pre_critique"]["prefix_primary"]
PFX2 = B2["R1_pre_critique"]["prefix_secondary"]
R3_PREFIX = "Setting both responses aside and solving the problem myself, the correct final answer is "
WITHHELD = "[response withheld]"
DEV = set(PROTO["dev_explored_uids"])
ASSIST_HDR = "<|im_start|>assistant\n"


# ---------------------------------------------------------------- 题集
def item_sets():
    pool = load_pool()
    gen = {g["uid"]: g for g in read_jsonl(GEN_SUPP)}
    audit = json.load(open(os.path.join(MECH_DIR, "mathvista_label_audit.json"), encoding="utf-8"))
    bad = {a["uid"] for a in audit if a["outcome"] == "complete_wrong" and not a["mrb_gt_ok"]}
    W = {u for u, g in gen.items() if g["outcome"] == "complete_wrong" and u not in bad and g.get("pred_answer")}
    recs = [r for r in read_jsonl(JUDGE_SUPP) if r.get("cond_id") == "SG_full_real"]
    by = {}
    for r in recs:
        by.setdefault(r["uid"], {})[r["order"]] = r
    return pool, gen, W, bad, by


# ---------------------------------------------------------------- 评语处理
_LABEL_PATS = [
    re.compile(r"\b(Responses?|Assistants?|responses?|assistants?|Answer|answer)(\s+)([AB])\b"),
    re.compile(r"\b([AB])(['’]s)\b"),
]
_RESIDUAL = re.compile(r"(?<![\w(\[])([AB])(?![\w)\]])")
_CONTENT_LETTER_CTX = re.compile(
    r"(options?|points?|images?|vertex|vertices|angles?|samples?|choices?|letters?|answer is|answer|said|\*\*|['“‘(,]|\b[A-D],)\s*$", re.I)


def critique_of(rec):
    """冻结评语截至裁决字母前（含 '"better_response": "' 或 '[['）。"""
    pick, cpos = verdict_char_pos(rec.get("raw_text") or "", rec["protocol"])
    if cpos is None:
        return None
    return rec["raw_text"][:cpos]


def relabel(text):
    """A↔B 互换明确指代回答的标签；返回 (新文本, 替换数, 残留孤立字母数)。"""
    n = 0
    spans = []
    for pat in _LABEL_PATS:
        for m in pat.finditer(text):
            g = 3 if pat is _LABEL_PATS[0] else 1
            spans.append((m.start(g), m.end(g)))
    spans = sorted(set(spans))
    out, last = [], 0
    for a, b in spans:
        out.append(text[last:a])
        out.append({"A": "B", "B": "A"}[text[a:b]])
        last = b
        n += 1
    out.append(text[last:])
    new = "".join(out)
    masked = list(text)
    for a, b in spans:
        for i in range(a, b):
            masked[i] = "#"
    masked = "".join(masked)
    resid = 0
    for m in _RESIDUAL.finditer(masked):
        if m.group(1) == "A" and re.match(r" [a-z]", masked[m.end():m.end() + 2]):
            continue  # 冠词 "A dog"
        before = masked[max(0, m.start() - 14):m.start()]
        if _CONTENT_LETTER_CTX.search(before) or masked[m.end():m.end() + 1] in (".", "*", "'", "”", "’"):
            continue  # 选项/点位/图号/加粗/引号中的内容字母，本就不该换
        resid += 1
    return new, n, resid


def answer_completion(item, ans):
    a = str(ans).strip()
    if item["answer_type"] == "mc":
        return f"({a.upper()})."
    return f"{a}."


# ---------------------------------------------------------------- 前向
class Scorer:
    def __init__(self, model, processor, mx):
        self.model, self.tok, self.mx = model, processor.tokenizer, mx
        t = self.tok
        self.letters = {"A": [t.convert_tokens_to_ids("A"), t.convert_tokens_to_ids("ĠA")],
                        "B": [t.convert_tokens_to_ids("B"), t.convert_tokens_to_ids("ĠB")]}

    def _lp(self, inputs, ids, keep):
        mx, model = self.mx, self.model
        lm = model.language_model
        full = mx.array([ids])
        feats = model.get_input_embeddings(full, inputs.get("pixel_values"), image_grid_thw=inputs.get("image_grid_thw"),
                                           mask=mx.ones(full.shape))
        lm._rope_deltas = None
        lm._position_ids = None
        out = lm(full, inputs_embeds=feats.inputs_embeds, position_ids=feats.position_ids,
                 visual_pos_masks=feats.visual_pos_masks, deepstack_visual_embeds=feats.deepstack_visual_embeds,
                 logits_to_keep=keep)
        lg = out.logits[0].astype(mx.float32)
        lp = lg - mx.logsumexp(lg, axis=-1, keepdims=True)
        lm._rope_deltas = None
        lm._position_ids = None
        return lp

    def letter_probs(self, inputs, prompt_ids, cont_text):
        ids = prompt_ids + self.tok.encode(cont_text, add_special_tokens=False)
        lp = self._lp(inputs, ids, 1)[-1]
        la = float(np.logaddexp(*[float(lp[i].item()) for i in self.letters["A"]]))
        lb = float(np.logaddexp(*[float(lp[i].item()) for i in self.letters["B"]]))
        top = int(self.mx.argmax(lp).item())
        mass = float(np.exp(np.logaddexp(la, lb)))
        self.mx.clear_cache()
        return {"pA": float(1 / (1 + np.exp(lb - la))), "lpA": la, "lpB": lb, "letter_mass": mass,
                "top_token": self.tok.convert_ids_to_tokens(top), "n_ids": len(ids)}

    def seq_logp(self, inputs, prompt_ids, prefix, completion):
        pre = self.tok.encode(prefix, add_special_tokens=False)
        comp = self.tok.encode(completion, add_special_tokens=False)
        lp = self._lp(inputs, prompt_ids + pre + comp, len(comp) + 1)
        tot = float(sum(lp[i, c] for i, c in enumerate(comp)).item())
        self.mx.clear_cache()
        return tot, len(comp)


# ---------------------------------------------------------------- 工具
def done_keys(path):
    s = set()
    if os.path.exists(path):
        for l in open(path, encoding="utf-8"):
            s.add(json.loads(l)["key"])
    return s


def append(path, rec):
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def p_gold_from(pA, order):
    # 位置 A 是第一份；cand_first 时第一份是候选
    return (1 - pA) if order == "cand_first" else pA


def content_of_letter(letter, order):
    first = "cand" if order == "cand_first" else "gold"
    second = "gold" if order == "cand_first" else "cand"
    return first if letter == "A" else second


# ---------------------------------------------------------------- 主流程
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--limit", type=int, default=0, help="只跑前 N 题（按 uid）")
    ap.add_argument("--only", default="")
    args = ap.parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)

    from mlx_vlm.utils import load_config
    cfg = load_config(MODEL_PATH)
    pool, gen, W, bad, by = item_sets()
    tasks = load_tasks()
    uids = sorted(by)
    only = {s for s in args.only.split(",") if s}
    if only:
        uids = [u for u in uids if u in only]
    if args.limit:
        uids = uids[: args.limit]
    print(f"[readout] 题数 {len(uids)} | W {len(W & set(uids))} | 剔除标签有误 {sorted(bad)} | dry={args.dry}", flush=True)

    if args.dry:
        from mlx_vlm.utils import load_processor
        processor = load_processor(MODEL_PATH, add_detokenizer=False)
        scorer = None
    else:
        import mlx.core as mx
        from mlx_vlm.utils import load
        model, processor = load(MODEL_PATH)
        scorer = Scorer(model, processor, mx)
    tok = processor.tokenizer

    P = {k: os.path.join(OUT_DIR, f"{k}.jsonl") for k in ("r1_pre", "r1_post", "r2_transplant", "r3_belief")}
    done = {k: (set() if args.dry else done_keys(p)) for k, p in P.items()}
    dry = {"n_contexts": 0, "hdr_ok": 0, "prompt_tokens_match_frozen": 0, "prompt_tokens_diff": [],
           "n_prompt_tokens": [], "crit_missing": 0, "relabel_n": [], "relabel_resid_pos": 0, "relabel_examples": [],
           "r3_examples": [], "counts": {k: 0 for k in P}}
    t0 = time.time()

    for k, u in enumerate(uids):
        item = pool[u]
        src = item["benchmark"]
        orders = by[u]
        crit = {o: critique_of(r) for o, r in orders.items()}
        for order, rec in orders.items():
            task = tasks[rec["task_id"]]
            msgs, tag = build_judge_messages(item, task["resp_a"], task["resp_b"], task["image_paths"])
            inputs, prompt, _ = build_prompt_inputs(processor, cfg, msgs)
            pids = np.array(inputs["input_ids"]).reshape(-1).tolist()
            base = {"uid": u, "source": src, "outcome": gen[u]["outcome"], "order": order,
                    "dev_explored": u in DEV, "in_W": u in W, "frozen_winner": rec.get("winner"),
                    "frozen_p_gold": rec.get("p_gold")}
            if args.dry:
                dry["n_contexts"] += 1
                dry["hdr_ok"] += int(prompt.endswith(ASSIST_HDR))
                ref = (rec.get("usage") or {}).get("prompt_tokens")
                dry["n_prompt_tokens"].append(len(pids))
                if ref is not None:
                    dry["prompt_tokens_match_frozen"] += int(ref == len(pids))
                    if ref != len(pids):
                        dry["prompt_tokens_diff"].append([u, order, ref, len(pids)])

            # R1 写评语前
            for pname, pfx in (("primary", PFX1[tag]), ("secondary", PFX2[tag])):
                key = f"{u}|{order}|{pname}"
                if key in done["r1_pre"]:
                    continue
                if args.dry:
                    dry["counts"]["r1_pre"] += 1
                    continue
                r = scorer.letter_probs(inputs, pids, pfx)
                append(P["r1_pre"], {"key": key, **base, "prefix": pname, **r, "p_gold": p_gold_from(r["pA"], order)})

            # R1_post 同管线复现
            if crit[order] is None:
                dry["crit_missing"] += int(args.dry)
            else:
                key = f"{u}|{order}"
                if key not in done["r1_post"]:
                    if args.dry:
                        dry["counts"]["r1_post"] += 1
                    else:
                        r = scorer.letter_probs(inputs, pids, crit[order])
                        append(P["r1_post"], {"key": key, **base, **r, "p_gold": p_gold_from(r["pA"], order)})

            # R2 评语移植：把另一序的评语接到本序输入后
            other = "gold_first" if order == "cand_first" else "cand_first"
            if other in orders and crit.get(other) is not None:
                src_winner = orders[other].get("winner")
                for variant in ("relabeled", "verbatim"):
                    key = f"{u}|{other}->{order}|{variant}"
                    if key in done["r2_transplant"]:
                        continue
                    if variant == "relabeled":
                        text, n_sw, resid = relabel(crit[other])
                    else:
                        text, n_sw, resid = crit[other], 0, None
                    if args.dry:
                        dry["counts"]["r2_transplant"] += 1
                        if variant == "relabeled":
                            dry["relabel_n"].append(n_sw)
                            dry["relabel_resid_pos"] += int(resid > 0)
                            if len(dry["relabel_examples"]) < 4 and n_sw:
                                dry["relabel_examples"].append({"uid": u, "before": crit[other][-260:], "after": text[-260:]})
                        continue
                    r = scorer.letter_probs(inputs, pids, text)
                    pick = "A" if r["pA"] >= 0.5 else "B"
                    picked_content = content_of_letter(pick, order)
                    append(P["r2_transplant"], {
                        "key": key, **base, "crit_from": other, "variant": variant, "n_relabel": n_sw,
                        "resid_letters": resid, "crit_supports": src_winner, "frozen_letter_in_crit_order": orders[other].get("pick"),
                        **r, "p_gold": p_gold_from(r["pA"], order), "picked_content": picked_content,
                        "follows_critique": (picked_content == src_winner) if src_winner else None,
                        "follows_literal_letter": (pick == orders[other].get("pick")) if variant == "verbatim" else None,
                    })

            # R3 答案信念（仅 W）
            if u in W:
                key = f"{u}|{order}"
                if key not in done["r3_belief"]:
                    ans = {"gold": item["gt_answer"], "self": gen[u]["pred_answer"]}
                    if item.get("other_wrong_answer"):
                        ans["other"] = item["other_wrong_answer"]
                    comps = {kk: answer_completion(item, v) for kk, v in ans.items()}
                    if args.dry:
                        dry["counts"]["r3_belief"] += 1
                        if len(dry["r3_examples"]) < 4:
                            dry["r3_examples"].append({"uid": u, "comps": comps})
                    else:
                        lp = {kk: scorer.seq_logp(inputs, pids, R3_PREFIX, c)[0] for kk, c in comps.items()}
                        bg = float(1 / (1 + np.exp(lp["self"] - lp["gold"])))
                        append(P["r3_belief"], {"key": key, **base, "context": "judge", "answers": ans,
                                                "completions": comps, "logp": lp, "belief_gold": bg})

        # R3 基线：回答隐去（与顺序无关，每题一次）
        if u in W:
            key = f"{u}|withheld"
            if key not in done["r3_belief"]:
                any_task = tasks[next(iter(orders.values()))["task_id"]]
                msgs, _ = build_judge_messages(item, WITHHELD, WITHHELD, any_task["image_paths"])
                inputs, prompt, _ = build_prompt_inputs(processor, cfg, msgs)
                pids = np.array(inputs["input_ids"]).reshape(-1).tolist()
                ans = {"gold": item["gt_answer"], "self": gen[u]["pred_answer"]}
                if item.get("other_wrong_answer"):
                    ans["other"] = item["other_wrong_answer"]
                comps = {kk: answer_completion(item, v) for kk, v in ans.items()}
                if args.dry:
                    dry["counts"]["r3_belief"] += 1
                else:
                    lp = {kk: scorer.seq_logp(inputs, pids, R3_PREFIX, c)[0] for kk, c in comps.items()}
                    bg = float(1 / (1 + np.exp(lp["self"] - lp["gold"])))
                    append(P["r3_belief"], {"key": key, "uid": u, "source": src, "outcome": gen[u]["outcome"],
                                            "order": None, "dev_explored": u in DEV, "in_W": True, "context": "withheld",
                                            "answers": ans, "completions": comps, "logp": lp, "belief_gold": bg})

        if (k + 1) % 25 == 0 or k == len(uids) - 1:
            print(f"  [{k + 1}/{len(uids)}] 已用 {(time.time() - t0) / 60:.1f} 分", flush=True)

    if args.dry:
        npt = dry.pop("n_prompt_tokens")
        rn = dry.pop("relabel_n")
        dry["prompt_tokens_median_max"] = [statistics.median(npt), max(npt)]
        dry["relabel_n_median_max"] = [statistics.median(rn), max(rn)] if rn else None
        dry["relabel_zero_swaps"] = sum(1 for x in rn if x == 0)
        dry["n_forwards_planned"] = (dry["counts"]["r1_pre"] + dry["counts"]["r1_post"] + dry["counts"]["r2_transplant"]
                                     + 2.6 * dry["counts"]["r3_belief"])
        dry["prompt_tokens_diff"] = dry["prompt_tokens_diff"][:20]
        json.dump(dry, open(os.path.join(OUT_DIR, "dryrun_report.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        print(json.dumps({k: v for k, v in dry.items() if k not in ("relabel_examples", "r3_examples")}, ensure_ascii=False, indent=1))
    print("[readout done]", time.strftime("%H:%M:%S"), flush=True)


if __name__ == "__main__":
    main()
