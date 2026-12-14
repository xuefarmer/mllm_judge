#!/usr/bin/env python3
"""导出 protocol_v1_amend4 后续实验的服务器任务包（本地运行，只用处理器，不加载模型）。

每条任务记录最终提示词串（与本地 mlx 服务端同一路径拼出）、图片相对路径、以及本地处理器给出的
期望 token 数与图像网格，供服务器端逐条核对输入一致。
输出：server_bundle/followup_v1/{jobs.jsonl, meta.json, images/, run_followup_hf.py}
"""

import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from replay_common import BASE, MODEL_PATH, build_prompt_inputs, load_tasks  # noqa: E402
from common import build_judge_messages, question_content  # noqa: E402
from followup_run import E1_INSTR, answer_sentence, item_sets  # noqa: E402

OUT = os.path.join(BASE, "server_bundle", "followup_v1")


def main():
    from mlx_vlm.utils import load_config, load_processor
    cfg = load_config(MODEL_PATH)
    proc = load_processor(Path(MODEL_PATH))
    tok = proc.tokenizer
    eot = tok.convert_tokens_to_ids("<|im_end|>")
    pool, gen, W, W_other, bad = item_sets()
    tasks = load_tasks()
    os.makedirs(os.path.join(OUT, "images"), exist_ok=True)
    img_map = {}

    def rel(p):
        if p not in img_map:
            name = os.path.basename(p)
            shutil.copy2(p, os.path.join(OUT, "images", name))
            img_map[p] = "images/" + name
        return img_map[p]

    def pack(msgs):
        inputs, prompt, imgs = build_prompt_inputs(proc, cfg, msgs)
        ids = np.array(inputs["input_ids"]).reshape(-1)
        grid = np.array(inputs["image_grid_thw"]).tolist() if inputs.get("image_grid_thw") is not None else []
        return {"prompt": prompt, "images": [rel(p) for p in imgs], "n_prompt_expected": int(len(ids)),
                "grid_expected": grid}

    jobs = []
    for u in W:
        it = pool[u]
        msgs = [{"role": "user", "content": question_content(it, it["image_paths"]) + [{"type": "text", "text": E1_INSTR}]}]
        answers = {"self": gen[u]["pred_answer"], "gold": it["gt_answer"]}
        if it.get("other_wrong_answer"):
            answers["other"] = it["other_wrong_answer"]
        comp = {}
        for role, a in answers.items():
            a = str(a).strip()
            if it["answer_type"] == "mc":
                a = a.upper()
            comp[role] = tok.encode(a, add_special_tokens=False) + [eot]
        jobs.append({"key": f"e1|{u}", "exp": "e1", "uid": u, "source": it["benchmark"], "answers": answers,
                     "comp_ids": comp, **pack(msgs)})
    for u in W:
        it = pool[u]
        t = tasks[f"{u}|S_vs_G|full|real|cand_first"]
        conds = [("full", t["resp_a"], t["resp_b"]),
                 ("ans", answer_sentence(it, gen[u]["pred_answer"]), answer_sentence(it, it["gt_answer"]))]
        if u in W_other:
            conds.append(("O", it["other_wrong_response"], t["resp_b"]))
        for c, cand, gold in conds:
            for o in ("cand_first", "gold_first"):
                cf = o == "cand_first"
                a, b = (cand, gold) if cf else (gold, cand)
                msgs, tag = build_judge_messages(it, a, b, it["image_paths"])
                jobs.append({"key": f"judge|{u}|{c}|{o}", "exp": "judge", "uid": u, "source": it["benchmark"],
                             "cond": c, "order": o, "cand_first": cf, "tag": tag, **pack(msgs)})
    with open(os.path.join(OUT, "jobs.jsonl"), "w", encoding="utf-8") as f:
        for j in jobs:
            f.write(json.dumps(j, ensure_ascii=False) + "\n")
    ip = proc.image_processor
    meta = {"protocol": "formal/protocol_v1_amend4.json", "n_jobs": len(jobs),
            "n_e1": sum(j["exp"] == "e1" for j in jobs), "n_judge": sum(j["exp"] == "judge" for j in jobs),
            "W": len(W), "W_other": len(W_other), "excluded_label_errors": sorted(bad),
            "image_processor_size": dict(ip.size), "patch_size": ip.patch_size, "merge_size": ip.merge_size,
            "max_new_tokens": 2048, "decoding": "greedy",
            "verdict_token_ids": {x: tok.convert_tokens_to_ids(x) for x in ("A", "B", "ĠA", "ĠB")}, "eot_id": eot}
    json.dump(meta, open(os.path.join(OUT, "meta.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    shutil.copy2(os.path.join(HERE, "run_followup_hf.py"), os.path.join(OUT, "run_followup_hf.py"))
    print(json.dumps({k: meta[k] for k in ("n_jobs", "n_e1", "n_judge", "W", "W_other")}, ensure_ascii=False),
          "| 图片", len(img_map))


if __name__ == "__main__":
    main()
