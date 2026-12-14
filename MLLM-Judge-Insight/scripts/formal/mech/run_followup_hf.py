#!/usr/bin/env python3
"""服务器端（transformers + CUDA）运行 protocol_v1_amend4 后续实验任务包。

依赖：torch、torchvision、transformers>=4.57（需支持 Qwen3-VL）、pillow、accelerate。权重：Qwen3-VL-8B-Instruct（bf16）。
用法（在任务包目录内）：
  python run_followup_hf.py --model /path/to/Qwen3-VL-8B-Instruct --check      # 只核对输入 token 数与图像网格
  python run_followup_hf.py --model /path/to/Qwen3-VL-8B-Instruct --limit 6    # 冒烟
  nohup python run_followup_hf.py --model /path/to/Qwen3-VL-8B-Instruct > run_hf.log 2>&1 &
断点续跑：重复执行同一命令即可。输出：results/{e1_hf.jsonl, judge_hf.jsonl, run_env.json}
"""

import argparse
import json
import os
import re
import time

import torch
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")


def read_jsonl(p):
    if not os.path.exists(p):
        return []
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def append(p, rec):
    with open(p, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def verdict_char_pos(text, tag):
    """与冻结裁判解析同一规则，返回 (pick, 字母字符偏移)。"""
    if tag == "mmrb2_json":
        ms = list(re.finditer(r'"better_response"\s*:\s*"([AB])"', text, re.I))
        if not ms:
            ms = list(re.finditer(r"\bbetter_response\b[^AB\n]{0,20}\b([AB])\b", text, re.I))
    else:
        ms = list(re.finditer(r"\[\[\s*([AB])\s*\]\]", text))
        if not ms:
            ms = list(re.finditer(r'"better_response"\s*:\s*"([AB])"', text, re.I))
    if not ms:
        return None, None
    m = ms[-1]
    return m.group(1).upper(), m.start(1)


def load_model(path):
    from transformers import AutoModelForImageTextToText, AutoProcessor
    kw = dict(attn_implementation="sdpa", device_map="cuda")
    try:
        model = AutoModelForImageTextToText.from_pretrained(path, dtype=torch.bfloat16, **kw)
    except TypeError:
        model = AutoModelForImageTextToText.from_pretrained(path, torch_dtype=torch.bfloat16, **kw)
    model.eval()
    proc = AutoProcessor.from_pretrained(path, use_fast=False)
    return model, proc


def set_image_size(proc, meta):
    ip = proc.image_processor
    size = meta["image_processor_size"]
    ip.size = dict(size)
    if hasattr(ip, "min_pixels"):
        ip.min_pixels = size["shortest_edge"]
    if hasattr(ip, "max_pixels"):
        ip.max_pixels = size["longest_edge"]


def encode(proc, jobs):
    imgs = [Image.open(os.path.join(HERE, p)).convert("RGB") for j in jobs for p in j["images"]]
    return proc(text=[j["prompt"] for j in jobs], images=imgs or None, padding=True, return_tensors="pt")


def check_inputs(proc, job, enc, b=0):
    n = int(enc["attention_mask"][b].sum())
    ok = n == job["n_prompt_expected"]
    return ok, n


class RecordAB:
    """每步记录 A/B/ĠA/ĠB 四个 token 的对数概率（不改变 scores）。"""

    def __init__(self, ids):
        self.ids = ids
        self.steps = []

    def __call__(self, input_ids, scores):
        lp = torch.log_softmax(scores.float(), dim=-1)[:, self.ids]
        self.steps.append(lp.cpu())
        return scores


def tok_index_at_char(tok, ids, cpos):
    lo, hi = 0, len(ids) - 1
    while lo < hi:
        mid = (lo + hi) // 2
        if len(tok.decode(ids[: mid + 1], skip_special_tokens=True)) > cpos:
            hi = mid
        else:
            lo = mid + 1
    return lo


def run_judge_batch(model, proc, meta, batch, out_path, max_new):
    from transformers import LogitsProcessorList
    tok = proc.tokenizer
    enc = encode(proc, batch).to(model.device)
    vid = meta["verdict_token_ids"]
    ab = [vid["A"], vid["B"], vid["ĠA"], vid["ĠB"]]
    rec = RecordAB(torch.tensor(ab, device=model.device))
    eos = [151645, 151643]
    with torch.inference_mode():
        out = model.generate(**enc, max_new_tokens=max_new, do_sample=False, temperature=None, top_p=None, top_k=None,
                             repetition_penalty=1.0, eos_token_id=eos, pad_token_id=151643,
                             logits_processor=LogitsProcessorList([rec]))
    P = enc["input_ids"].shape[1]
    for b, job in enumerate(batch):
        ok, n = check_inputs(proc, job, enc, b)
        g = out[b, P:].tolist()
        cut = next((i for i, t in enumerate(g) if t in eos), None)
        toks = g if cut is None else g[:cut]
        finish = "stop" if cut is not None else "length"
        text = tok.decode(toks, skip_special_tokens=True)
        pick, cpos = verdict_char_pos(text, job["tag"])
        cf = job["cand_first"]
        winner = None if pick is None else ("cand" if (pick == "A") == cf else "gold")
        p_gold = None
        if cpos is not None and toks:
            i = tok_index_at_char(tok, toks, cpos)
            t_str = tok.convert_ids_to_tokens(toks[i])
            l = rec.steps[i][b].tolist()
            pair = (l[0], l[1]) if t_str in ("A", "B") else ((l[2], l[3]) if t_str in ("ĠA", "ĠB") else None)
            if pair is not None:
                pa = float(torch.softmax(torch.tensor(pair), 0)[0])
                p_gold = (1 - pa) if cf else pa
        append(out_path, {"key": job["key"], "uid": job["uid"], "source": job["source"], "cond": job["cond"],
                          "order": job["order"], "pick": pick, "winner": winner, "p_gold": p_gold, "finish": finish,
                          "n_tokens": len(toks), "n_prompt": n, "n_prompt_expected": job["n_prompt_expected"],
                          "input_match": ok, "text": text})


def run_e1(model, proc, job, out_path):
    enc = encode(proc, [job]).to(model.device)
    ok, n = check_inputs(proc, job, enc)
    logp = {}
    for role, comp in job["comp_ids"].items():
        c = torch.tensor([comp], device=model.device)
        ids = torch.cat([enc["input_ids"], c], 1)
        am = torch.ones_like(ids)
        with torch.inference_mode():
            lg = model(input_ids=ids, attention_mask=am, pixel_values=enc.get("pixel_values"),
                       image_grid_thw=enc.get("image_grid_thw")).logits[0].float()
        P = enc["input_ids"].shape[1]
        lp = torch.log_softmax(lg[P - 1: P - 1 + len(comp)], -1)
        logp[role] = float(lp[torch.arange(len(comp)), c[0]].sum())
        del lg
    pg = float(torch.sigmoid(torch.tensor(logp["gold"] - logp["self"])))
    append(out_path, {"key": job["key"], "uid": job["uid"], "source": job["source"], "answers": job["answers"],
                      "logp": logp, "prior_gold": pg, "n_prompt": n, "n_prompt_expected": job["n_prompt_expected"],
                      "input_match": ok})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--bs", type=int, default=8, help="裁判生成批大小（按提示词长度排序后分批）")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--max-new", type=int, default=0)
    args = ap.parse_args()
    os.makedirs(RES, exist_ok=True)
    meta = json.load(open(os.path.join(HERE, "meta.json"), encoding="utf-8"))
    jobs = read_jsonl(os.path.join(HERE, "jobs.jsonl"))
    import transformers
    from transformers import AutoProcessor
    env = {"torch": torch.__version__, "transformers": transformers.__version__,
           "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
           "bs": args.bs, "model": args.model}
    print("[env]", env, flush=True)

    if args.check:
        proc = AutoProcessor.from_pretrained(args.model, use_fast=False)
        set_image_size(proc, meta)
        bad = 0
        for j in jobs:
            enc = encode(proc, [j])
            ok, n = check_inputs(proc, j, enc)
            grid = enc["image_grid_thw"].tolist() if "image_grid_thw" in enc else []
            if not ok or grid != j["grid_expected"]:
                bad += 1
                if bad <= 5:
                    print("  不一致", j["key"], n, j["n_prompt_expected"], grid, j["grid_expected"])
        print(f"[check] 任务 {len(jobs)} | 输入不一致 {bad}", flush=True)
        return

    json.dump(env, open(os.path.join(RES, "run_env.json"), "w"), ensure_ascii=False, indent=1)
    model, proc = load_model(args.model)
    set_image_size(proc, meta)
    proc.tokenizer.padding_side = "left"
    max_new = args.max_new or meta["max_new_tokens"]
    e1_path, j_path = os.path.join(RES, "e1_hf.jsonl"), os.path.join(RES, "judge_hf.jsonl")
    done = {r["key"] for r in read_jsonl(e1_path) + read_jsonl(j_path)}
    todo = [j for j in jobs if j["key"] not in done]
    if args.limit:
        todo = todo[: args.limit // 2] + [j for j in todo if j["exp"] == "judge"][: args.limit - args.limit // 2]
    e1 = [j for j in todo if j["exp"] == "e1"]
    jd = sorted([j for j in todo if j["exp"] == "judge"], key=lambda j: j["n_prompt_expected"])
    print(f"[run] E1 待跑 {len(e1)} | 裁判待跑 {len(jd)}", flush=True)
    t0 = time.time()
    for k, j in enumerate(e1):
        run_e1(model, proc, j, e1_path)
        if (k + 1) % 20 == 0 or k == len(e1) - 1:
            print(f"  [E1 {k + 1}/{len(e1)}] {(time.time() - t0) / 60:.1f} 分", flush=True)
    t0 = time.time()
    k = 0
    while k < len(jd):
        batch = jd[k: k + args.bs]
        try:
            run_judge_batch(model, proc, meta, batch, j_path, max_new)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            print(f"  [OOM] 批 {k} 改为逐条", flush=True)
            for one in batch:
                run_judge_batch(model, proc, meta, [one], j_path, max_new)
        k += len(batch)
        torch.cuda.empty_cache()
        el = time.time() - t0
        print(f"  [裁判 {k}/{len(jd)}] {el / 60:.1f} 分 | 预计剩余 {el / k * (len(jd) - k) / 60:.1f} 分", flush=True)
    print("[done]", time.strftime("%H:%M:%S"), flush=True)


if __name__ == "__main__":
    main()
