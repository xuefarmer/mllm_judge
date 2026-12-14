#!/usr/bin/env python3
"""机制层实验 Step 1：照抄前向抽取内部信号（不生成任何新文本）。

judge 侧：182 道错答 × 正反两序 = 364 条裁判调用。输入 = 冻结任务里的原 prompt（原图 + 原 A/B）+ 冻结记录 raw_text。
gen 侧  ：182 道错答的生成过程。输入 = 原生成 prompt + 冻结记录 self_response。

每条输出 results/formal/mech/replay_{side}/<key>.npz 与 results/formal/mech/replay_{side}.jsonl（元信息与一致性检查）。

key 区段（S=9）：0 汇聚点(首 token) 1 模板/指令 2 题目文本 3 图像 token 4 候选其余 5 候选错误区段 6 金标其余 7 金标对应正确描述 8 已生成输出
（gen 侧：4/5 指自生回答本身的其余/错误区段，8 不用）

用法：
  env/bin/python scripts/formal/mech/replay_forward.py --side judge --dry      # 只用处理器检查对齐与区段定位，不加载权重
  env/bin/python scripts/formal/mech/replay_forward.py --side judge            # 正式前向（断点续跑）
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
    GEN_SUPP, IMAGE_TOKEN_ID, JUDGE_SUPP, MECH_DIR, MODEL_PATH, build_prompt_inputs, char_span_to_tokens,
    gen_messages_for, judge_messages_for, load_pool, load_tasks, read_jsonl, token_char_offsets, verdict_char_pos,
)

SEG_NAMES = ["sink", "template", "question", "image", "cand_other", "cand_span", "gold_other", "gold_span", "output"]
S = len(SEG_NAMES)


def find_after(hay: str, needle: str, start: int = 0):
    if not needle:
        return -1
    return hay.find(needle, start)


def question_parts(prompt_text: str):
    import re
    return [p.strip() for i, p in enumerate(re.split(r"<image_(\d+)>", prompt_text)) if i % 2 == 0 and p.strip()]


def build_segments(tokenizer, prompt_ids, comp_ids, item, cand_text, gold_text, cand_first, spans, side):
    """返回 seg (Ltot,) int8、诊断信息、各区段 token 位置。"""
    P = len(prompt_ids)
    full = list(prompt_ids) + list(comp_ids)
    ptext, poffs = token_char_offsets(tokenizer, list(prompt_ids))
    seg = np.full(len(full), 1, dtype=np.int8)
    seg[0] = 0
    ids = np.asarray(full)
    seg[:P][ids[:P] == IMAGE_TOKEN_ID] = 3
    diag = {}
    # 题目文本
    q_lo = 0
    for part in question_parts(item["prompt_text"]):
        c0 = find_after(ptext, part, q_lo)
        if c0 < 0:
            c0 = find_after(ptext, part[:200], q_lo)
            part = part[:200]
        if c0 >= 0:
            for t in char_span_to_tokens(poffs, c0, c0 + len(part)):
                if seg[t] == 1:
                    seg[t] = 2
            q_lo = c0 + len(part)
    diag["question_found"] = bool((seg == 2).any())
    span_tok = {"cand_span": [], "gold_span": []}
    if side == "judge":
        a_txt, b_txt = (cand_text, gold_text) if cand_first else (gold_text, cand_text)
        a0 = find_after(ptext, a_txt.strip(), 0)
        b0 = find_after(ptext, b_txt.strip(), max(a0, 0) + 1)
        diag["resp_found"] = a0 >= 0 and b0 >= 0
        if not diag["resp_found"]:
            return seg, diag, span_tok
        rng = {"A": (a0, a0 + len(a_txt.strip())), "B": (b0, b0 + len(b_txt.strip()))}
        c_rng = rng["A"] if cand_first else rng["B"]
        g_rng = rng["B"] if cand_first else rng["A"]
        ct = char_span_to_tokens(poffs, *c_rng)
        gt = char_span_to_tokens(poffs, *g_rng)
        seg[ct] = 4
        seg[gt] = 6
        n_c = n_g = 0
        for sp in spans:
            s0 = find_after(ptext, sp["cand_text"], c_rng[0])
            if 0 <= s0 < c_rng[1]:
                tt = char_span_to_tokens(poffs, s0, s0 + len(sp["cand_text"]))
                seg[tt] = 5
                span_tok["cand_span"] += tt
                n_c += 1
            gtx = (sp.get("gold_text") or "").strip()
            if gtx:
                g0 = find_after(ptext, gtx, g_rng[0])
                if 0 <= g0 < g_rng[1]:
                    tt = char_span_to_tokens(poffs, g0, g0 + len(gtx))
                    seg[tt] = 7
                    span_tok["gold_span"] += tt
                    n_g += 1
        diag["n_cand_span_found"] = n_c
        diag["n_gold_span_found"] = n_g
        seg[P:] = 8
    else:
        ctext, coffs = token_char_offsets(tokenizer, list(comp_ids))
        diag["comp_decode_match"] = ctext == cand_text
        seg[P:] = 4
        n_c = 0
        for sp in spans:
            s0 = ctext.find(sp["cand_text"])
            if s0 >= 0:
                tt = [P + t for t in char_span_to_tokens(coffs, s0, s0 + len(sp["cand_text"]))]
                seg[tt] = 5
                span_tok["cand_span"] += tt
                n_c += 1
        diag["n_cand_span_found"] = n_c
        diag["resp_found"] = True
    diag["seg_counts"] = {SEG_NAMES[i]: int((seg == i).sum()) for i in range(S)}
    return seg, diag, span_tok


def load_spans():
    p = os.path.join(MECH_DIR, "span_reviewed.json")
    src = "reviewed"
    if not os.path.exists(p):
        p = os.path.join(MECH_DIR, "span_prelabel.json")
        src = "prelabel"
    data = json.load(open(p, encoding="utf-8"))
    return {d["uid"]: d for d in data}, src


def letter_ids(tokenizer, tok_id):
    s = tokenizer.convert_ids_to_tokens(int(tok_id))
    if "A" in s:
        other = s.replace("A", "B")
        a_id, b_id = int(tok_id), tokenizer.convert_tokens_to_ids(other)
    elif "B" in s:
        other = s.replace("B", "A")
        a_id, b_id = tokenizer.convert_tokens_to_ids(other), int(tok_id)
    else:
        return None, None
    return a_id, b_id


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--side", choices=["judge", "gen"], required=True)
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--only", default="", help="逗号分隔 uid")
    args = ap.parse_args()

    from mlx_vlm.utils import load_config
    cfg = load_config(MODEL_PATH)
    pool = load_pool()
    gen = {r["uid"]: r for r in read_jsonl(GEN_SUPP)}
    wrong = {u for u, r in gen.items() if r["outcome"] == "complete_wrong"}
    spans, span_src = load_spans()
    out_dir = os.path.join(MECH_DIR, f"replay_{args.side}")
    meta_path = os.path.join(MECH_DIR, f"replay_{args.side}.jsonl")
    os.makedirs(out_dir, exist_ok=True)

    if args.side == "judge":
        tasks = load_tasks()
        recs = [r for r in read_jsonl(JUDGE_SUPP) if r["uid"] in wrong and r.get("cond_id") == "SG_full_real"]
        todo = [{"key": r["task_id"].replace("|", "__"), "rec": r, "task": tasks[r["task_id"]]} for r in recs]
    else:
        todo = [{"key": u, "rec": gen[u]} for u in sorted(wrong)]
    only = {s for s in args.only.split(",") if s}
    if only:
        todo = [t for t in todo if t["rec"]["uid"] in only]
    done = {json.loads(l)["key"] for l in open(meta_path)} if (os.path.exists(meta_path) and not args.dry) else set()
    todo = [t for t in todo if t["key"] not in done]
    if args.limit:
        todo = todo[: args.limit]
    print(f"[replay {args.side}] 待跑 {len(todo)} | 已完成 {len(done)} | 区段来源 {span_src} | dry={args.dry}", flush=True)

    if args.dry:
        from mlx_vlm.utils import load_processor
        processor = load_processor(MODEL_PATH, add_detokenizer=False)
        model = None
    else:
        import mlx.core as mx
        from mlx_vlm.utils import load
        import mech_hooks as H
        model, processor = load(MODEL_PATH)
        H.install()
        lm = model.language_model
        proj_w = lm.model.embed_tokens.weight if lm.args.tie_word_embeddings else lm.lm_head.weight
    tok = processor.tokenizer

    t0 = time.time()
    stats = {"n": 0, "prompt_mismatch": 0, "resp_not_found": 0}
    for k, it in enumerate(todo):
        r = it["rec"]
        uid = r["uid"]
        item = pool[uid]
        sp = (spans.get(uid) or {}).get("spans", [])
        if args.side == "judge":
            t = it["task"]
            msgs, tag = judge_messages_for(t, pool)
            cand_first = t["order"] == "cand_first"
            cand_text = t["resp_a"] if cand_first else t["resp_b"]
            gold_text = t["resp_b"] if cand_first else t["resp_a"]
            comp_text = r["raw_text"]
        else:
            msgs = gen_messages_for(uid, pool)
            tag, cand_first = None, None
            cand_text, gold_text = r["self_response"], ""
            comp_text = r["self_response"]
        inputs, _, imgs = build_prompt_inputs(processor, cfg, msgs)
        prompt_ids = np.array(inputs["input_ids"]).reshape(-1).tolist()
        comp_ids = tok.encode(comp_text, add_special_tokens=False)
        P = len(prompt_ids)
        meta = {"key": it["key"], "uid": uid, "side": args.side, "order": r.get("order"), "P": P,
                "n_comp": len(comp_ids), "n_images": len(imgs), "span_src": span_src,
                "prompt_tokens_rec": r["usage"]["prompt_tokens"], "prompt_match": P == r["usage"]["prompt_tokens"]}
        seg, diag, span_tok = build_segments(tok, prompt_ids, comp_ids, item, cand_text, gold_text, cand_first, sp, args.side)
        meta.update(diag)
        stats["n"] += 1
        stats["prompt_mismatch"] += int(not meta["prompt_match"])
        stats["resp_not_found"] += int(not diag.get("resp_found", True))

        # 裁决 token
        ctext, coffs = token_char_offsets(tok, comp_ids)
        t_v = None
        if args.side == "judge":
            pick, cpos = verdict_char_pos(comp_text, tag)
            meta["pick_rec"] = r.get("pick")
            meta["comp_decode_match"] = ctext == comp_text
            if cpos is not None:
                cand_t = [i for i, (a, b) in enumerate(coffs) if a <= cpos < b]
                if cand_t:
                    t_v = cand_t[0]
                    meta["verdict_tok"] = tok.convert_ids_to_tokens(int(comp_ids[t_v]))
            meta["t_v"] = t_v
        if args.dry:
            stats["comp_decode_mismatch"] = stats.get("comp_decode_mismatch", 0) + int(args.side == "judge" and not meta.get("comp_decode_match"))
            vt = (meta.get("verdict_tok") or "").strip("Ġ\"[] ")
            stats["verdict_bad"] = stats.get("verdict_bad", 0) + int(args.side == "judge" and t_v is not None and vt not in ("A", "B"))
            stats["no_verdict"] = stats.get("no_verdict", 0) + int(args.side == "judge" and t_v is None)
            if args.side == "judge" and t_v is not None and vt not in ("A", "B"):
                print("  verdict_bad", it["key"], meta.get("verdict_tok"))
            if k < 2 or not diag.get("resp_found", True) or not meta["prompt_match"]:
                print(json.dumps({x: meta.get(x) for x in ("key", "P", "prompt_match", "resp_found", "n_cand_span_found",
                                                          "n_gold_span_found", "t_v", "verdict_tok", "comp_decode_match",
                                                          "seg_counts")}, ensure_ascii=False))
            continue

        # ---------- 正式前向 ----------
        full = mx.array([prompt_ids + comp_ids])
        Ltot = full.shape[1]
        feats = model.get_input_embeddings(full, inputs.get("pixel_values"), image_grid_thw=inputs.get("image_grid_thw"),
                                           mask=mx.ones(full.shape))
        onehot = np.zeros((Ltot, S), dtype=np.float32)
        onehot[np.arange(Ltot), seg.astype(np.int64)] = 1.0
        groups, full_rows, perq = {}, [], []
        if args.side == "judge":
            n_reason = t_v if t_v is not None else len(comp_ids)
            groups["reason"] = [P - 1 + i for i in range(n_reason)]
            full_rows.append("reason")
            perq.append("reason")
            if t_v is not None:
                groups["verdict"] = [P - 1 + t_v]
                full_rows.append("verdict")
        else:
            groups["resp"] = [P - 1 + i for i in range(len(comp_ids))]
            perq.append("resp")
            span_steps = sorted({a - 1 for a in span_tok["cand_span"]})
            if span_steps:
                groups["span"] = span_steps
                full_rows.append("span")
        H.CAP.reset(groups, mx.array(onehot), full_rows, perq)
        hid_pos = [P - 1 + t_v] if t_v is not None else []
        if hid_pos:
            H.HID.reset(hid_pos)
        lm._rope_deltas = None
        lm._position_ids = None
        out = lm(full, inputs_embeds=feats.inputs_embeds, position_ids=feats.position_ids,
                 visual_pos_masks=feats.visual_pos_masks, deepstack_visual_embeds=feats.deepstack_visual_embeds,
                 logits_to_keep=len(comp_ids) + 1)
        logits = out.logits[0, : len(comp_ids)].astype(mx.float32)  # 第 i 行预测 comp[i]
        H.CAP.off()
        H.HID.off()
        lp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
        cid = mx.array(comp_ids)
        tok_lp = mx.take_along_axis(lp, cid[:, None], axis=-1)[:, 0]
        top2 = mx.topk(lp, 2, axis=-1)
        pr = mx.exp(top2)
        margin = mx.abs(pr[:, 0] - pr[:, 1])
        arrays = {"seg": seg, "tok_logprob": np.array(tok_lp), "tok_margin": np.array(margin),
                  "image_grid_thw": np.array(inputs["image_grid_thw"]) if inputs.get("image_grid_thw") is not None else np.zeros((0, 3)),
                  "comp_offsets": np.array(coffs, dtype=np.int32), "span_tok": np.array(span_tok["cand_span"], dtype=np.int32),
                  "gold_span_tok": np.array(span_tok["gold_span"], dtype=np.int32)}
        for g, lst in H.CAP.out.items():
            arrays[f"seg_head_{g}"] = np.stack([np.array(x["seg_head"]) for x in lst]).astype(np.float32)  # (36,H,S)
            if "seg_perq" in lst[0]:
                arrays[f"seg_perq_{g}"] = np.stack([np.array(x["seg_perq"]) for x in lst]).astype(np.float16)  # (36,n,S)
            if "row" in lst[0]:
                arrays[f"row_{g}"] = np.stack([np.array(x["row"]) for x in lst]).astype(np.float16)  # (36,Ltot)
        if t_v is not None:
            a_id, b_id = letter_ids(tok, comp_ids[t_v])
            meta["letter_ids"] = [a_id, b_id]
            if a_id is not None and b_id is not None:
                fl = logits[t_v]
                pa = float(mx.softmax(mx.stack([fl[a_id], fl[b_id]]))[0])
                meta["pA_replay"] = pa
                meta["p_gold_replay"] = (1 - pa) if cand_first else pa
                meta["p_gold_rec"] = r.get("p_gold")
                hs = mx.stack(H.HID.states)[:, 0, :]  # (36, D)
                hn = lm.model.norm(hs)
                w2 = proj_w[mx.array([a_id, b_id])]
                l2 = (hn.astype(mx.float32) @ w2.astype(mx.float32).T)  # (36,2)
                p2 = mx.softmax(l2, axis=-1)[:, 0]
                full_l = (hn.astype(mx.float32) @ proj_w.astype(mx.float32).T)
                full_lp = full_l - mx.logsumexp(full_l, axis=-1, keepdims=True)
                arrays["ll_pA"] = np.array(p2)
                arrays["ll_mass_AB"] = np.array(mx.exp(full_lp[:, a_id]) + mx.exp(full_lp[:, b_id]))
                arrays["hid_verdict"] = np.array(hs.astype(mx.float16))
        np.savez_compressed(os.path.join(out_dir, it["key"] + ".npz"), **arrays)
        meta["seconds"] = round(time.time() - t0, 1)
        with open(meta_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(meta, ensure_ascii=False) + "\n")
        del out, logits, lp, feats
        mx.clear_cache()
        if (k + 1) % 10 == 0 or k == len(todo) - 1:
            el = time.time() - t0
            print(f"  [{k + 1}/{len(todo)}] 已用 {el / 60:.1f} 分 | 预计剩余 {el / (k + 1) * (len(todo) - k - 1) / 60:.1f} 分", flush=True)
    print("[完成]", stats)


if __name__ == "__main__":
    main()
