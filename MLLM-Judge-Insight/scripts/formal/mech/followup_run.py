#!/usr/bin/env python3
"""行为层后续实验（protocol_v1_amend4）：答案冲突时 judge 依据什么裁决。

E1_prior       ：不给候选回答，teacher-forced 计算自己原答案 / 标准答案 / 他人错答作为完整回答的对数概率
E2_author      ：同题同金标，错误回答为自己写的（S，同管线重跑）或他人写的（O），正反两序
E3_answer_only ：两份回答都只保留最终答案一句话，正反两序
输出 results/formal/followup/*.jsonl（断点续跑）。用法：
  env/bin/python scripts/formal/mech/followup_run.py --exp e1,e3,e2 [--limit N]
"""

import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from replay_common import (  # noqa: E402
    BASE, GEN_SUPP, MECH_DIR, MODEL_PATH, build_prompt_inputs, load_pool, load_tasks, read_jsonl,
    token_char_offsets, verdict_char_pos,
)
from common import build_judge_messages, question_content  # noqa: E402
from causal_knockout import greedy  # noqa: E402

OUT_DIR = os.path.join(BASE, "results", "formal", "followup")
E1_INSTR = ("Answer with only the final answer. For a multiple-choice question give only the option letter; "
            "otherwise give only the final number or short phrase.")


def item_sets():
    pool = load_pool()
    gen = {g["uid"]: g for g in read_jsonl(GEN_SUPP)}
    audit = json.load(open(os.path.join(MECH_DIR, "mathvista_label_audit.json"), encoding="utf-8"))
    bad = {a["uid"] for a in audit if a["outcome"] == "complete_wrong" and not a["mrb_gt_ok"]}
    W = sorted(u for u, g in gen.items() if g["outcome"] == "complete_wrong" and u not in bad and g.get("pred_answer"))
    W_other = [u for u in W if pool[u].get("other_wrong_response") and pool[u].get("other_wrong_answer")]
    return pool, gen, W, W_other, bad


def answer_sentence(item, ans):
    om = item.get("options_map") or {}
    a = str(ans).strip()
    if item["answer_type"] == "mc" and a.upper() in om:
        return f"The answer is ({a.upper()}) {om[a.upper()]}."
    return f"The answer is {a}."


def done_keys(path):
    s = set()
    if os.path.exists(path):
        for l in open(path, encoding="utf-8"):
            s.add(json.loads(l)["key"])
    return s


def append(path, rec):
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def score_answer(model, mx, inputs, prompt_ids, comp_ids):
    lm = model.language_model
    full = mx.array([prompt_ids + comp_ids])
    feats = model.get_input_embeddings(full, inputs.get("pixel_values"), image_grid_thw=inputs.get("image_grid_thw"),
                                       mask=mx.ones(full.shape))
    lm._rope_deltas = None
    lm._position_ids = None
    out = lm(full, inputs_embeds=feats.inputs_embeds, position_ids=feats.position_ids,
             visual_pos_masks=feats.visual_pos_masks, deepstack_visual_embeds=feats.deepstack_visual_embeds,
             logits_to_keep=len(comp_ids) + 1)
    lg = out.logits[0].astype(mx.float32)
    lp = lg - mx.logsumexp(lg, axis=-1, keepdims=True)
    tot = float(sum(lp[i, c] for i, c in enumerate(comp_ids)).item())
    lm._rope_deltas = None
    lm._position_ids = None
    return tot


def run_e1(model, processor, cfg, mx, pool, gen, W, limit):
    path = os.path.join(OUT_DIR, "e1_prior.jsonl")
    done = done_keys(path)
    todo = [u for u in W if u not in done][: limit or None]
    print(f"[E1] 题数 {len(W)} | 待跑 {len(todo)}", flush=True)
    tok = processor.tokenizer
    eot = tok.convert_tokens_to_ids("<|im_end|>")
    t0 = time.time()
    for k, u in enumerate(todo):
        it = pool[u]
        msgs = [{"role": "user", "content": question_content(it, it["image_paths"]) + [{"type": "text", "text": E1_INSTR}]}]
        inputs, _, _ = build_prompt_inputs(processor, cfg, msgs)
        pids = np.array(inputs["input_ids"]).reshape(-1).tolist()
        answers = {"self": gen[u]["pred_answer"], "gold": it["gt_answer"]}
        if it.get("other_wrong_answer"):
            answers["other"] = it["other_wrong_answer"]
        rec = {"key": u, "uid": u, "source": it["benchmark"], "answers": answers, "logp": {}}
        for role, a in answers.items():
            a = str(a).strip()
            if it["answer_type"] == "mc":
                a = a.upper()
            rec["logp"][role] = score_answer(model, mx, inputs, pids, tok.encode(a, add_special_tokens=False) + [eot])
            mx.clear_cache()
        ls, lg_ = rec["logp"]["self"], rec["logp"]["gold"]
        rec["prior_gold"] = float(1 / (1 + np.exp(ls - lg_)))
        append(path, rec)
        if (k + 1) % 20 == 0 or k == len(todo) - 1:
            el = time.time() - t0
            print(f"  [E1 {k + 1}/{len(todo)}] 已用 {el / 60:.1f} 分", flush=True)


def judge_once(model, processor, cfg, mx, H, item, resp_a, resp_b, cand_first):
    tok = processor.tokenizer
    msgs, tag = build_judge_messages(item, resp_a, resp_b, item["image_paths"])
    inputs, _, _ = build_prompt_inputs(processor, cfg, msgs)
    pids = np.array(inputs["input_ids"]).reshape(-1).tolist()
    cand_ids = [tok.convert_tokens_to_ids(x) for x in ("A", "B", "ĠA", "ĠB")]
    toks, cand_lp, finish = greedy(model, inputs, pids, mx, H, [], 0, cand_ids)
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
    mx.clear_cache()
    return {"pick": pick, "winner": winner, "p_gold": p_gold, "finish": finish, "n_tokens": len(toks),
            "n_prompt": len(pids), "text": text}


def run_judge_exp(name, model, processor, cfg, mx, H, pool, gen, tasks, uids, conds, limit):
    path = os.path.join(OUT_DIR, f"{name}.jsonl")
    done = done_keys(path)
    jobs = [(u, c, o) for u in uids for c in conds for o in ("cand_first", "gold_first")]
    todo = [j for j in jobs if "|".join(j) not in done][: limit or None]
    print(f"[{name}] 题数 {len(uids)} | 调用 {len(jobs)} | 待跑 {len(todo)}", flush=True)
    t0 = time.time()
    for k, (u, c, o) in enumerate(todo):
        it = pool[u]
        t = tasks[f"{u}|S_vs_G|full|real|cand_first"]
        self_text, gold_text = t["resp_a"], t["resp_b"]
        if c == "S":
            cand = self_text
        elif c == "O":
            cand = it["other_wrong_response"]
        elif c == "ans":
            cand = answer_sentence(it, gen[u]["pred_answer"])
            gold_text = answer_sentence(it, it["gt_answer"])
        else:
            raise ValueError(c)
        cf = o == "cand_first"
        a, b = (cand, gold_text) if cf else (gold_text, cand)
        rec = {"key": f"{u}|{c}|{o}", "uid": u, "source": it["benchmark"], "cond": c, "order": o}
        rec.update(judge_once(model, processor, cfg, mx, H, it, a, b, cf))
        append(path, rec)
        if (k + 1) % 10 == 0 or k == len(todo) - 1:
            el = time.time() - t0
            print(f"  [{name} {k + 1}/{len(todo)}] 已用 {el / 60:.1f} 分 | 预计剩余 "
                  f"{el / (k + 1) * (len(todo) - k - 1) / 60:.1f} 分", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", default="e1,e3,e2")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)
    import mlx.core as mx
    from mlx_vlm.utils import load, load_config
    import mech_hooks as H

    pool, gen, W, W_other, bad = item_sets()
    print(f"[sets] W={len(W)} W_other={len(W_other)} 剔除标签有误 {sorted(bad)}", flush=True)
    cfg = load_config(MODEL_PATH)
    model, processor = load(MODEL_PATH)
    H.install()
    tasks = load_tasks()
    for e in args.exp.split(","):
        if e == "e1":
            run_e1(model, processor, cfg, mx, pool, gen, W, args.limit)
        elif e == "e3":
            run_judge_exp("e3_answer_only", model, processor, cfg, mx, H, pool, gen, tasks, W, ["ans"], args.limit)
        elif e == "e2":
            run_judge_exp("e2_author", model, processor, cfg, mx, H, pool, gen, tasks, W_other, ["S", "O"], args.limit)
        elif e == "s_all":  # amend5：S（同管线原文重跑）扩到全部 W，作 full 基线
            run_judge_exp("e2_author", model, processor, cfg, mx, H, pool, gen, tasks, W, ["S"], args.limit)
        elif e == "o_only":
            run_judge_exp("e2_author", model, processor, cfg, mx, H, pool, gen, tasks, W_other, ["O"], args.limit)
    print("[followup done]", time.strftime("%H:%M:%S"), flush=True)


if __name__ == "__main__":
    main()
