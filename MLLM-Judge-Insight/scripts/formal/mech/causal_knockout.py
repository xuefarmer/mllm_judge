#!/usr/bin/env python3
"""机制层实验 Step 3（因果扩展）：屏蔽 judge 对候选错误视觉描述区段的注意力后重新贪心裁判。

条件（每题正反两序各一次）：
  base     ：走同一屏蔽代码路径但屏蔽集为空（量化与冻结记录的重跑一致率，隔离数值路径差异）
  ko_span  ：从第一个错误区段起，所有后续位置都看不到错误区段 token（文本长度、位置编码不变）
  ko_ctrl  ：同一候选回答内、与错误区段等长且不重叠的随机窗口被同样屏蔽（长度/位置对照）
对象：区段预标/复核中 has_visual_error 且区段能定位的题，覆盖 vis_stable_miss / vis_wavering / stable_caught。
两种读数：
  p_gold_tf ：teacher-forced——冻结原推理文本，单次前向读判词位置 P(gold)（无生成混沌，主读数）
  winner    ：自由贪心重生成后的裁决（bf16 下约 5% token 为精确平局，重生成对任何微扰都混沌，
              故只与同一路径的 base / ko_ctrl 比较，不与冻结记录比较）
输出：results/formal/mech/causal_ko.jsonl（断点续跑）。
"""

import argparse
import json
import os
import random
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from replay_common import (  # noqa: E402
    JUDGE_SUPP, MECH_DIR, MODEL_PATH, build_prompt_inputs, char_span_to_tokens, judge_messages_for, load_pool,
    load_tasks, read_jsonl, token_char_offsets, verdict_char_pos,
)
from replay_forward import load_spans  # noqa: E402

OUT = os.path.join(MECH_DIR, "causal_ko.jsonl")
GROUPS = ("vis_stable_miss", "vis_wavering", "stable_caught")
EOS = {151645, 151643}
MAX_TOKENS = 2048
SEED = 20261129


def locate(tok, prompt_ids, cand_text, gold_text, cand_first, spans):
    ptext, poffs = token_char_offsets(tok, list(prompt_ids))
    a_txt, b_txt = (cand_text, gold_text) if cand_first else (gold_text, cand_text)
    a0 = ptext.find(a_txt.strip())
    b0 = ptext.find(b_txt.strip(), max(a0, 0) + 1)
    c0 = a0 if cand_first else b0
    c_txt = cand_text.strip()
    c_rng = (c0, c0 + len(c_txt))
    cand_tok = char_span_to_tokens(poffs, *c_rng)
    span_sets = []
    for sp in spans:
        s0 = ptext.find(sp["cand_text"], c_rng[0])
        if 0 <= s0 < c_rng[1]:
            span_sets.append(char_span_to_tokens(poffs, s0, s0 + len(sp["cand_text"])))
    return cand_tok, span_sets


def control_windows(cand_tok, span_sets, rng):
    """在候选回答 token 区间内，为每个错误区段取一个等长、不与任何错误区段或已选窗口重叠的连续窗口。"""
    used = set(t for s in span_sets for t in s)
    lo, hi = min(cand_tok), max(cand_tok) + 1
    out = []
    for s in span_sets:
        n = len(s)
        starts = [a for a in range(lo, hi - n + 1) if not any((a + j) in used for j in range(n))]
        if not starts:
            return None
        a = rng.choice(starts)
        w = list(range(a, a + n))
        out.append(w)
        used.update(w)
    return out


def greedy(model, inputs, prompt_ids, mx, H, key_idx, q_from, cand_ids):
    from mlx_vlm.models.cache import KVCache
    lm = model.language_model
    full = mx.array([prompt_ids])
    feats = model.get_input_embeddings(full, inputs.get("pixel_values"), image_grid_thw=inputs.get("image_grid_thw"),
                                       mask=mx.ones(full.shape))
    cache = [KVCache() for _ in lm.model.layers]
    lm._rope_deltas = None
    lm._position_ids = None
    H.KO.set(key_idx, q_from)
    P = len(prompt_ids)
    step = 2048
    logits = None
    for s0 in range(0, P, step):
        s1 = min(P, s0 + step)
        out = lm(full[:, s0:s1], inputs_embeds=feats.inputs_embeds[:, s0:s1], cache=cache,
                 position_ids=feats.position_ids, rope_deltas=feats.rope_deltas,
                 visual_pos_masks=feats.visual_pos_masks, deepstack_visual_embeds=feats.deepstack_visual_embeds,
                 logits_to_keep=1)
        mx.eval([c.keys for c in cache])
        logits = out.logits[:, -1]
    toks, cand_lp = [], []
    for _ in range(MAX_TOKENS):
        lp = logits.astype(mx.float32)
        lp = lp - mx.logsumexp(lp, axis=-1, keepdims=True)
        y = int(mx.argmax(lp, axis=-1).item())
        cand_lp.append([float(lp[0, c]) for c in cand_ids])
        if y in EOS:
            break
        toks.append(y)
        out = lm(mx.array([[y]]), cache=cache, rope_deltas=feats.rope_deltas)
        logits = out.logits[:, -1]
    H.KO.off()
    finish = "stop" if len(toks) < MAX_TOKENS else "length"
    return toks, cand_lp, finish


def teacher_forced(model, inputs, prompt_ids, comp_ids, t_v, a_id, b_id, mx, H, key_idx, q_from):
    """冻结原推理文本，在同一屏蔽下单次前向，读取判词位置的 P(A)（无生成混沌）。"""
    lm = model.language_model
    full = mx.array([prompt_ids + comp_ids])
    feats = model.get_input_embeddings(full, inputs.get("pixel_values"), image_grid_thw=inputs.get("image_grid_thw"),
                                       mask=mx.ones(full.shape))
    lm._rope_deltas = None
    lm._position_ids = None
    H.KO.set(key_idx, q_from)
    out = lm(full, inputs_embeds=feats.inputs_embeds, position_ids=feats.position_ids,
             visual_pos_masks=feats.visual_pos_masks, deepstack_visual_embeds=feats.deepstack_visual_embeds,
             logits_to_keep=len(comp_ids) + 1)
    fl = out.logits[0, t_v].astype(mx.float32)
    pa = float(mx.softmax(mx.stack([fl[a_id], fl[b_id]]))[0])
    H.KO.off()
    lm._rope_deltas = None
    lm._position_ids = None
    return pa


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--conds", default="base,ko_span,ko_ctrl")
    ap.add_argument("--tf-only", action="store_true", help="只做 teacher-forced，不重生成")
    args = ap.parse_args()
    import mlx.core as mx
    from mlx_vlm.utils import load, load_config
    import mech_hooks as H

    cfg = load_config(MODEL_PATH)
    pool = load_pool()
    tasks = load_tasks()
    groups = json.load(open(os.path.join(MECH_DIR, "groups.json"), encoding="utf-8"))["uids"]
    spans, span_src = load_spans()
    rmeta = {d["key"]: d for d in read_jsonl(os.path.join(MECH_DIR, "replay_judge.jsonl"))}
    recs = [r for r in read_jsonl(JUDGE_SUPP) if r["uid"] in groups and groups[r["uid"]]["group"] in GROUPS
            and r.get("cond_id") == "SG_full_real" and (spans.get(r["uid"]) or {}).get("has_visual_error")]
    conds = args.conds.split(",")
    done = set()
    if os.path.exists(OUT):
        for l in open(OUT):
            d = json.loads(l)
            done.add((d["task_id"], d["cond"]))
    todo = [(r, c) for r in sorted(recs, key=lambda x: (x["uid"], x["order"])) for c in conds if (r["task_id"], c) not in done]
    if args.limit:
        todo = todo[: args.limit]
    print(f"[causal] 题数 {len({r['uid'] for r in recs})} | 调用 {len(recs)} | 待跑 {len(todo)} | 区段 {span_src}", flush=True)
    if not todo:
        return
    model, processor = load(MODEL_PATH)
    H.install()
    tok = processor.tokenizer
    cand_ids = [tok.convert_tokens_to_ids(x) for x in ("A", "B", "ĠA", "ĠB")]
    t0 = time.time()
    for k, (r, cond) in enumerate(todo):
        t = tasks[r["task_id"]]
        msgs, tag = judge_messages_for(t, pool)
        inputs, _, _ = build_prompt_inputs(processor, cfg, msgs)
        prompt_ids = np.array(inputs["input_ids"]).reshape(-1).tolist()
        cand_first = t["order"] == "cand_first"
        cand_text = t["resp_a"] if cand_first else t["resp_b"]
        gold_text = t["resp_b"] if cand_first else t["resp_a"]
        cand_tok, span_sets = locate(tok, prompt_ids, cand_text, gold_text, cand_first, spans[r["uid"]]["spans"])
        rec = {"task_id": r["task_id"], "uid": r["uid"], "order": t["order"], "cond": cond,
               "group": groups[r["uid"]]["group"], "source": groups[r["uid"]]["source"],
               "winner_rec": r.get("winner"), "p_gold_rec": r.get("p_gold"), "span_src": span_src}
        if not span_sets:
            rec["skip"] = "no_span"
            key_idx, q_from = [], 0
        elif cond == "base":
            key_idx, q_from = [], 0
        elif cond == "ko_span":
            key_idx = sorted(set(x for s in span_sets for x in s))
            q_from = min(key_idx)
        else:
            rng = random.Random(f"{SEED}|{r['uid']}")
            wins = control_windows(cand_tok, span_sets, rng)
            if wins is None:
                rec["skip"] = "no_ctrl_window"
                key_idx, q_from = [], 0
            else:
                key_idx = sorted(set(x for w in wins for x in w))
                q_from = min(key_idx)
        rec["n_masked"] = len(key_idx)
        if rec.get("skip"):
            with open(OUT, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            continue
        rm = rmeta.get(r["task_id"].replace("|", "__")) or {}
        if rm.get("t_v") is not None and all(x is not None for x in rm.get("letter_ids") or [None]):
            comp_ids = tok.encode(r["raw_text"], add_special_tokens=False)
            a_id, b_id = rm["letter_ids"]
            pa = teacher_forced(model, inputs, prompt_ids, comp_ids, rm["t_v"], a_id, b_id, mx, H, key_idx, q_from)
            rec["pA_tf"] = pa
            rec["p_gold_tf"] = (1 - pa) if cand_first else pa
            rec["p_gold_replay"] = rm.get("p_gold_replay")
            mx.clear_cache()
        if args.tf_only:
            with open(OUT, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            continue
        toks, cand_lp, finish = greedy(model, inputs, prompt_ids, mx, H, key_idx, q_from, cand_ids)
        text = tok.decode(toks, skip_special_tokens=True)
        pick, cpos = verdict_char_pos(text, tag)
        winner = None if pick is None else ("cand" if (pick == "A") == cand_first else "gold")
        p_gold = None
        if cpos is not None:
            _, coffs = token_char_offsets(tok, toks)
            tv = [i for i, (a, b) in enumerate(coffs) if a <= cpos < b]
            if tv:
                l = cand_lp[tv[0]]
                pair = (l[0], l[1]) if tok.convert_ids_to_tokens(toks[tv[0]]) in ("A", "B") else (l[2], l[3])
                pa = float(np.exp(pair[0]) / (np.exp(pair[0]) + np.exp(pair[1])))
                p_gold = (1 - pa) if cand_first else pa
        rec.update({"pick": pick, "winner": winner, "p_gold": p_gold, "finish": finish, "n_tokens": len(toks), "text": text})
        with open(OUT, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        mx.clear_cache()
        if (k + 1) % 10 == 0 or k == len(todo) - 1:
            el = time.time() - t0
            print(f"  [{k + 1}/{len(todo)}] 已用 {el / 60:.1f} 分 | 预计剩余 {el / (k + 1) * (len(todo) - k - 1) / 60:.1f} 分", flush=True)


if __name__ == "__main__":
    main()
