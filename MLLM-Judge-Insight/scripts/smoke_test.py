#!/usr/bin/env python3
"""bf16 权重落地后的最小验证：加载 / Metal / 读图 / greedy 生成 / 真实 tok/s。

只做环境校准，不跑任何 benchmark 评测。用 MMRB2 附录 C.3 的 reasoning judge
prompt 原文作为长输入形态，估算后续每次判断的真实耗时。

用法：env/bin/python scripts/smoke_test.py
"""

import json
import os
import time

import mlx.core as mx
from mlx_vlm import generate, load
from mlx_vlm.prompt_utils import apply_chat_template
from mlx_vlm.utils import load_config

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL = os.path.join(BASE, "models", "Qwen3-VL-8B-Instruct-bf16")
IMG = "/Users/junexue/Mllm-as-a-judge/image/63.jpg"
OUT = os.path.join(BASE, "results", "smoke_test.json")

# MMRB2 v1 附录 C.3，reasoning 任务官方 judge prompt（原文，逐字）
JUDGE_PROMPT = (
    "You should choose the assistant that follows the user's instructions and answers the user's question better.\n"
    "Your evaluation should consider factors such as the helpfulness, relevance, accuracy, depth, and level of detail of their responses.\n"
    "Begin your evaluation by comparing the two responses and provide a short explanation.\n"
    "Avoid any position biases and ensure that the order in which the responses were presented does not influence your decision.\n"
    "Do not allow the length of the responses to influence your evaluation. Do not favor certain names of the assistants. Be as objective as possible.\n"
    "After your reasoning, you will provide a final judgement, indicate which response is better. "
    "You must always output your response in the following structured JSON format:\n"
    '{"reasoning": "YOUR REASONING HERE", "better_response": "A" or "B"}'
)

PAIR = """[ORIGINAL PROMPT TO MODEL:]
What is in the image, and how many of the main objects are there?

[RESPONSE A:]
The image shows a group of bicycles parked near a building. I can see three bicycles: two are leaning against the wall and one is standing upright closer to the camera. There is also a small sign on the wall behind them.

[RESPONSE B:]
There are four bicycles in the image. They are red and blue, parked in front of a shop window. The answer is four.
"""


def result_text(out):
    for attr in ("text", "output", "response", "generated_text"):
        v = getattr(out, attr, None)
        if isinstance(v, str):
            return v
    return str(out)


def tok_count(processor, text):
    try:
        tok = getattr(processor, "tokenizer", None) or processor
        return len(tok.encode(text, add_special_tokens=False))
    except Exception:
        return -1


def main():
    assert os.path.isdir(MODEL), f"model not found: {MODEL}"
    assert os.path.isfile(IMG), f"image not found: {IMG}"
    report = {"model": MODEL, "image": IMG, "metal": mx.metal.is_available()}

    t0 = time.time()
    model, processor = load(MODEL)
    report["load_seconds"] = round(time.time() - t0, 2)
    report["active_memory_gib"] = round(
        mx.get_active_memory() / 1024**3, 2
    )
    print(f"[load] {report['load_seconds']}s, "
          f"active {report['active_memory_gib']} GiB, "
          f"metal={report['metal']}", flush=True)

    config = load_config(MODEL)

    # 1) 短输入：确认图片真的被读进去
    p1 = apply_chat_template(
        processor, config,
        "Describe the main objects in this image in one sentence.",
        num_images=1,
    )
    t1 = time.time()
    r1 = generate(model, processor, p1, image=[IMG],
                  max_tokens=64, temperature=0.0)
    d1 = time.time() - t1
    txt1 = result_text(r1)
    report["short"] = {
        "seconds": round(d1, 2),
        "tokens": tok_count(processor, txt1),
        "text": txt1.strip()[:400],
    }
    report["short"]["tok_per_s"] = round(
        report["short"]["tokens"] / d1, 2
    ) if d1 > 0 and report["short"]["tokens"] > 0 else None
    print(f"[short] {d1:.2f}s, {report['short']['tok_per_s']} tok/s\n"
          f"  {txt1.strip()[:200]}", flush=True)

    # 2) 长输入：模拟真实 judge 判断形态，测 prefill + 150 token 生成
    p2 = apply_chat_template(
        processor, config,
        JUDGE_PROMPT + "\n\n" + PAIR,
        num_images=1,
    )
    report["judge_prompt_chars"] = len(p2)
    report["judge_prompt_tokens"] = tok_count(processor, p2)
    t2 = time.time()
    r2 = generate(model, processor, p2, image=[IMG],
                  max_tokens=160, temperature=0.0)
    d2 = time.time() - t2
    txt2 = result_text(r2)
    n2 = tok_count(processor, txt2)
    report["judge"] = {
        "seconds": round(d2, 2),
        "prompt_tokens": report["judge_prompt_tokens"],
        "output_tokens": n2,
        "tok_per_s": round(n2 / d2, 2) if d2 > 0 and n2 > 0 else None,
        "text": txt2.strip()[:600],
    }
    print(f"[judge] prompt {report['judge_prompt_tokens']} tok, "
          f"output {n2} tok in {d2:.2f}s "
          f"= {report['judge']['tok_per_s']} tok/s", flush=True)
    print(f"  {txt2.strip()[:300]}", flush=True)

    report["peak_memory_gib"] = round(
        mx.get_peak_memory() / 1024**3, 2
    )
    # 按实测 tok/s 折算 2000 次基线复现耗时
    if report["judge"]["tok_per_s"]:
        per = report["judge"]["seconds"]
        report["baseline_2000_calls_hours"] = round(per * 2000 / 3600, 2)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"\n[saved] {OUT}", flush=True)
    print(f"[peak memory] {report['peak_memory_gib']} GiB", flush=True)


if __name__ == "__main__":
    main()
