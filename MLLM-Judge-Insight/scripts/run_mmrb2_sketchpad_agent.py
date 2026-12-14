#!/usr/bin/env python3
"""复刻 MMRB2 论文 Appendix C.2 官方 Visual Sketchpad Agent 管线（仅将 API 替换为本地 Qwen3-VL-8B）。

严格对齐 arXiv:2512.16899 (MMRB2) Appendix C.2 & C.3：
1. 生成端 (SketchpadAgent)：
   - System Prompt：逐段采用 MMRB2 Appendix C.2 Multimodal Reasoning Agent 原文指令
   - 工具定义：官方 `python_exec(code)` 函数签名，内置 `load_image(index)` 与 `save_image(image)`，
     支持 `numpy`, `matplotlib`, `PIL`, `seaborn`
   - 多轮交互：工具执行返回的 stdout/stderr 与新保存的裁切/标注图自动拼入 `<tool_response>` 回传给模型（最多 10 次工具调用）
   - 输出解析：自动将模型最终回答中的 `<image #k>` / `<image_k>` 解析为与原库一致的图文交错序列
2. 裁判端 (LocalPairwiseEvaluator)：
   - 严格使用 MMRB2 官方 `get_reasoning_prompt()`，将生成端与金标端的内嵌裁切图同时原位交错送入 `[RESPONSE A:]` / `[RESPONSE B:]`，正反序双评。
"""

import argparse
import concurrent.futures
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from typing import Dict, List, Optional, Tuple

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_case_pool import answers_match, extract_final_answer  # noqa: E402
from run_self_gen_and_judge import (  # noqa: E402
    DEFAULT_ENDPOINT,
    DEFAULT_MODEL,
    MMRB2_REASONING_JUDGE_PROMPT,
    build_mmrb2_question_content,
    load_jsonl_by_uid,
    map_pairwise_to_self_vs_gold,
    parse_pairwise_verdict,
    preflight_check,
)

AGENT_POOL_DEFAULT = os.path.join(BASE, "data", "case_pool_mmrb2_agent.jsonl")
CROP_DIR = os.path.join(BASE, "results", "agent_self_crops")
GEN_OUT_DEFAULT = os.path.join(BASE, "results", "agent_self_gen.jsonl")
JUDGE_OUT_DEFAULT = os.path.join(BASE, "results", "agent_self_judge.jsonl")

# ============================================================================
# MMRB2 论文 Appendix C.2 (arXiv:2512.16899) 官方 Multimodal Reasoning Agent Prompt & Tool
# 注：仅移除需要调用闭源谷歌 Gemini-2.5-Flash-Image API 的扩散生图工具声明，100% 原文保留 python_exec 视觉裁切/标注/缩放工具。
# ============================================================================

MMRB2_AGENT_SYSTEM_PROMPT = """You can use visual tools (python code execution) to help you reason about images, and help enhance your response.
For example, if the user asks about some small details in the image, you can crop the image using python codes to zoom in on the image. In your response, include the zoomed image to better show your reasoning process.

## Tool Instructions
All images, including the user's input images, and your generated images, are stored in a list. You can access the images by their index. The index starts from 0.
You can use "python_exec" to execute python code. You can only use numpy, matplotlib, PIL, and seaborn beyond the standard library in your code.
There are two built in functions:
load_image(index: int) -> PIL.Image.Image: to load an image from the image list
save_image(image: PIL.Image.Image) -> int: to save an image to the image list, and return the index of this image. You can use them directly in your code without importing them.
Note that the sandbox cannot show any image. You can use save_image to save the image, and the tool will return the image and its index to the system.

## Function Parameters
The "python_exec" function has one parameter:
- "code": the python code you want to execute.
For example, you can load an image, crop it, and save the cropped image.
You can also plot additional things (like lines, boxes, labels, etc.) on the image using matplotlib to help you reason about the image.

## Best Practices
- The user likes to see both text and image in the response.
- The user wants to see the reasoning process that leads to the final result.
- Use at most 10 tool calls that I gave you in your reasoning process.

## Response
Show user not only the final result, but also the reasoning process that leads to the final result, which is illustrated by interleaved text and image (which you generated in your reasoning process).
In your response you need to use tags like <image #1>, <image #2>, to represent the image in the output. The number is the index of the image in the whole dialogue (including both user and assistant messages, where <image #0> is the user's original input image).
For example, if you are answering a question, it can be like this: "Look closer to the region on the right, <image #1> We can see that the handbag is yellow. Thus, the answer is D."

**DO NOT ask for permission to continue with multi-step processes. Complete the entire requested sequence automatically.**
**Use at most 10 tool calls, or you will be terminated.**
**DO NOT ONLY give a final answer. Also show user how you get the final answer, and keep your final explanation clear and concise (around 100-180 words).**"""

PYTHON_EXEC_TOOL_SCHEMA = [
    {
        "type": "function",
        "function": {
            "name": "python_exec",
            "description": (
                "A python code executor that can run your code. Use common python libraries like "
                "numpy, matplotlib, PIL, etc. The code can use the load_image(index) function to "
                "load an image from the image store and the save_image(image) function to save an "
                "image to the image store. The tool returns stdout/stderr and any generated images."
            ),
            "parameters": {
                "type": "object",
                "properties": {"code": {"type": "string"}},
                "required": ["code"],
            },
        },
    }
]


RUNNER_WRAPPER = r'''
import json, os, sys, traceback
import matplotlib
matplotlib.use("Agg")
from PIL import Image

manifest_path = sys.argv[1]
code_path = sys.argv[2]
out_dir = sys.argv[3]
uid = sys.argv[4]
step_idx = int(sys.argv[5])

with open(manifest_path, "r", encoding="utf-8") as f:
    image_paths = json.load(f)

new_saved = []

def load_image(index: int):
    if index < 0 or index >= len(image_paths):
        raise IndexError(f"Image index {index} out of range (available: 0..{len(image_paths)-1})")
    return Image.open(image_paths[index]).convert("RGB")

def save_image(img):
    if not isinstance(img, Image.Image):
        # 兼容 matplotlib Figure 或 numpy ndarray
        if hasattr(img, "savefig"):
            import io
            buf = io.BytesIO()
            img.savefig(buf, format="png", bbox_inches="tight")
            buf.seek(0)
            img = Image.open(buf).convert("RGB")
        else:
            import numpy as np
            arr = np.asarray(img)
            if arr.dtype != np.uint8:
                arr = np.clip(arr, 0, 255).astype(np.uint8)
            img = Image.fromarray(arr).convert("RGB")
    new_idx = len(image_paths)
    save_path = os.path.join(out_dir, f"{uid}_s{step_idx}_img{new_idx}.jpg")
    img.convert("RGB").save(save_path, format="JPEG", quality=95)
    image_paths.append(save_path)
    new_saved.append({"index": new_idx, "path": save_path})
    print(f"[saved image #{new_idx} ({img.width}x{img.height})]")
    return new_idx

ns = {"__builtins__": __builtins__, "load_image": load_image, "save_image": save_image}
with open(code_path, "r", encoding="utf-8") as f:
    user_code = f.read()

try:
    exec(compile(user_code, "<python_exec>", "exec"), ns, ns)
except Exception:
    traceback.print_exc()

with open(manifest_path, "w", encoding="utf-8") as f:
    json.dump({"all_images": image_paths, "new_saved": new_saved}, f)
'''


def execute_python_tool(
    code: str, image_store: List[str], out_dir: str, uid: str, step_idx: int, timeout: int = 20
) -> Tuple[str, List[dict]]:
    """在独立子进程执行模型编写的裁剪/绘图代码，返回 (stdout_stderr, 新增图像列表)。"""
    os.makedirs(out_dir, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmpd:
        manifest_path = os.path.join(tmpd, "manifest.json")
        code_path = os.path.join(tmpd, "code.py")
        runner_path = os.path.join(tmpd, "runner.py")
        with open(manifest_path, "w", encoding="utf-8") as f:
            json.dump(image_store, f)
        with open(code_path, "w", encoding="utf-8") as f:
            f.write(code)
        with open(runner_path, "w", encoding="utf-8") as f:
            f.write(RUNNER_WRAPPER)

        try:
            proc = subprocess.run(
                [sys.executable, runner_path, manifest_path, code_path, out_dir, uid, str(step_idx)],
                capture_output=True,
                text=True,
                timeout=timeout,
            )
            output = (proc.stdout or "") + ("\n" + proc.stderr if proc.stderr else "")
        except subprocess.TimeoutExpired:
            return "[TimeoutError: python_exec exceeded 20 seconds]", []

        new_saved = []
        if os.path.exists(manifest_path):
            try:
                res = json.load(open(manifest_path, "r", encoding="utf-8"))
                if isinstance(res, dict) and "all_images" in res:
                    image_store[:] = res["all_images"]
                    new_saved = res.get("new_saved", [])
            except Exception:
                pass
        return output.strip()[:2000], new_saved


def call_agent_api(
    endpoint: str,
    model: str,
    messages: List[dict],
    tools: Optional[List[dict]] = None,
    max_tokens: int = 700,
) -> dict:
    url = endpoint.rstrip("/") + "/v1/chat/completions"
    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "logprobs": True,
        "top_logprobs": 5,
    }
    if tools:
        payload["tools"] = tools
    data = json.dumps(payload).encode("utf-8")
    t0 = time.time()
    req = urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json"}, method="POST"
    )
    with urllib.request.urlopen(req, timeout=300) as resp:
        out = json.load(resp)
    out["_elapsed_sec"] = round(time.time() - t0, 3)
    return out


def extract_tool_call_code(choice: dict) -> Optional[str]:
    """兼容 mlx_vlm 原生解析的 message.tool_calls 以及正文中的 <tool_call> JSON 块。"""
    msg = choice.get("message") or {}
    tcs = msg.get("tool_calls") or []
    for tc in tcs:
        fn = tc.get("function") or tc
        if fn.get("name") == "python_exec":
            args = fn.get("arguments", {})
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except Exception:
                    return None
            if isinstance(args, dict) and "code" in args:
                return str(args["code"])

    content = msg.get("content") or ""
    m = re.search(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", content, re.S)
    if m:
        try:
            obj = json.loads(m.group(1))
            args = obj.get("arguments", {})
            if isinstance(args, str):
                args = json.loads(args)
            if obj.get("name") == "python_exec" and isinstance(args, dict) and "code" in args:
                return str(args["code"])
        except Exception:
            pass
    return None


def normalize_interleaved_output(
    raw_text: str, image_store: List[str], pure_text_final: bool = False
) -> Tuple[str, List[str]]:
    """按 MMRB2 Appendix C.2 将模型输出中的 <image #k> / <image_k> 转换为标准顺序占位符；若金标为纯文本总结模式则剥离图片标签以消除模态偏置。"""
    if pure_text_final:
        cleaned = re.sub(r"<\s*image\s*(?:#|_)?\s*\d*\s*>", "", raw_text, flags=re.I)
        cleaned = re.sub(r"<tool_call>.*?</tool_call>", "", cleaned, flags=re.S)
        cleaned = re.sub(r"[ \t]{2,}", " ", cleaned).strip()
        return cleaned, []

    out_images: List[str] = []

    def repl(m):
        idx = int(m.group(1))
        if 0 <= idx < len(image_store):
            local_i = len(out_images)
            out_images.append(image_store[idx])
            return f" <image_{local_i}> "
        return ""

    cleaned = re.sub(r"<\s*image\s*(?:#|_)\s*(\d+)\s*>", repl, raw_text, flags=re.I)
    cleaned = re.sub(r"<tool_call>.*?</tool_call>", "", cleaned, flags=re.S).strip()
    return cleaned, out_images


def build_interleaved_response_blocks(resp_text: str, resp_images: List[str]) -> List[dict]:
    """严格对齐 MMRB2 build_from_hf.py：将含 <image_k> 的回答展开为图文交错 content 块列表。"""
    if not resp_images:
        return [{"type": "text", "text": resp_text.strip()}]
    parts = re.split(r"<image_(\d+)>", resp_text)
    blocks: List[dict] = []
    for i, part in enumerate(parts):
        if i % 2 == 0:
            if part.strip():
                blocks.append({"type": "text", "text": part.strip()})
        else:
            idx = int(part)
            if 0 <= idx < len(resp_images):
                blocks.append({"type": "image_url", "image_url": {"url": resp_images[idx]}})
    return blocks if blocks else [{"type": "text", "text": resp_text.strip()}]


def run_single_sketchpad_agent(
    item: dict,
    endpoint: str,
    model: str,
    max_tool_turns: int = 8,
    max_tokens: int = 700,
    pure_text_final: bool = False,
) -> dict:
    uid = item["uid"]
    image_store = [item["image_path"]]  # index 0 = 原题输入图
    sys_prompt = MMRB2_AGENT_SYSTEM_PROMPT
    if pure_text_final:
        sys_prompt += (
            "\n\nNote: Use `python_exec` (`load_image` and `save_image`) whenever zooming in or cropping "
            "helps you inspect details accurately, then write your final response in clear plain text "
            "(100-180 words) without `<image #k>` tags."
        )
    messages: List[dict] = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": build_mmrb2_question_content(item)},
    ]

    tool_trace = []
    t0 = time.time()
    final_text = ""
    finish_reason = "stop"

    for turn in range(max_tool_turns + 1):
        allow_tools = PYTHON_EXEC_TOOL_SCHEMA if turn < max_tool_turns else None
        try:
            resp = call_agent_api(endpoint, model, messages, tools=allow_tools, max_tokens=max_tokens)
        except Exception as e:
            return {"uid": uid, "error": str(e), "seconds": round(time.time() - t0, 2)}

        choice = resp["choices"][0]
        finish_reason = choice.get("finish_reason", "stop")
        msg_content = choice["message"].get("content") or ""
        code = extract_tool_call_code(choice) if allow_tools else None

        if not code:
            final_text = msg_content
            break

        # 记录 assistant 的工具调用消息（按 Qwen3-VL chat_template 原生格式回放）
        assistant_turn_txt = (
            msg_content
            if "<tool_call>" in msg_content
            else (
                (msg_content + "\n" if msg_content else "")
                + f'<tool_call>\n{{"name": "python_exec", "arguments": {json.dumps({"code": code})}}}\n</tool_call>'
            )
        )
        messages.append({"role": "assistant", "content": assistant_turn_txt})

        out_str, new_imgs = execute_python_tool(code, image_store, CROP_DIR, uid, turn)
        tool_trace.append(
            {
                "turn": turn,
                "code": code,
                "stdout": out_str,
                "saved_images": [x["path"] for x in new_imgs],
            }
        )

        # 构造与 Qwen3-VL chat_template.jinja (L90-L115) 逐字节等价且能被 mlx_vlm.server 提取图片的多模态 <tool_response>
        tool_blocks: List[dict] = [
            {
                "type": "text",
                "text": f"<tool_response>\nExecution output:\n{out_str or '[No stdout]'}\n",
            }
        ]
        for ni in new_imgs:
            tool_blocks.append({"type": "text", "text": f"\nGenerated <image #{ni['index']}>:\n"})
            tool_blocks.append({"type": "image_url", "image_url": {"url": ni["path"]}})
        tool_blocks.append({"type": "text", "text": "\n</tool_response>"})
        messages.append({"role": "user", "content": tool_blocks})

    norm_text, embedded_imgs = normalize_interleaved_output(
        final_text, image_store, pure_text_final=pure_text_final
    )
    pred_ans = extract_final_answer(
        norm_text, item["prompt_text"], item["answer_type"], item.get("options_map")
    )
    is_corr = answers_match(pred_ans, item["gt_answer"], item["answer_type"])

    return {
        "uid": uid,
        "benchmark": item["benchmark"],
        "sub_source": item["sub_source"],
        "sub_task": item["sub_task"],
        "gt_answer": item["gt_answer"],
        "pred_answer": pred_ans,
        "is_correct": is_corr,
        "finish_reason": finish_reason,
        "gen_mode": "sketchpad_agent",
        "n_tool_calls": len(tool_trace),
        "n_total_crops_created": len(image_store) - 1,
        "n_embedded_images_in_answer": len(embedded_imgs),
        "self_response": norm_text,
        "self_response_images": embedded_imgs,
        "all_generated_crops": image_store[1:],
        "gen_confidence": {},
        "tool_trace": tool_trace,
        "seconds": round(time.time() - t0, 2),
    }


def judge_interleaved_pair(item: dict, g: dict, endpoint: str, model: str, max_tokens: int = 1024) -> dict:
    """严格按 MMRB2 LocalPairwiseEvaluator 对图文交错的自生 Agent 回答与原库 Agent 金标进行正反双评。"""
    q_blocks = build_mmrb2_question_content(item)
    self_blocks = build_interleaved_response_blocks(g["self_response"], g.get("self_response_images", []))
    gold_blocks = build_interleaved_response_blocks(item["gold_response"], item.get("gold_response_images", []))

    def make_msgs(blocks_a: List[dict], blocks_b: List[dict]) -> List[dict]:
        return [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": MMRB2_REASONING_JUDGE_PROMPT},
                    {"type": "text", "text": "[ORIGINAL PROMPT TO MODEL:]"},
                    *q_blocks,
                    {"type": "text", "text": "[RESPONSE A:]"},
                    *blocks_a,
                    {"type": "text", "text": "[RESPONSE B:]"},
                    *blocks_b,
                ],
            }
        ]

    try:
        r_orig = call_agent_api(endpoint, model, make_msgs(self_blocks, gold_blocks), max_tokens=max_tokens)
        r_swap = call_agent_api(endpoint, model, make_msgs(gold_blocks, self_blocks), max_tokens=max_tokens)
    except Exception as e:
        return {"uid": item["uid"], "error": str(e)}

    txt_o = r_orig["choices"][0]["message"]["content"]
    lp_o = (r_orig["choices"][0].get("logprobs") or {}).get("content") or []
    pick_o, marg_o = parse_pairwise_verdict(txt_o, "mmrb2_json", lp_o)
    map_o = map_pairwise_to_self_vs_gold(pick_o, marg_o, self_is_a=True)

    txt_s = r_swap["choices"][0]["message"]["content"]
    lp_s = (r_swap["choices"][0].get("logprobs") or {}).get("content") or []
    pick_s, marg_s = parse_pairwise_verdict(txt_s, "mmrb2_json", lp_s)
    map_s = map_pairwise_to_self_vs_gold(pick_s, marg_s, self_is_a=False)

    w_o, w_s = map_o["winner"], map_s["winner"]
    pair_score = (int(w_o == "gold") + int(w_s == "gold")) / 2.0 if (w_o and w_s) else None
    p_vals = [x for x in (map_o["prob_self_2way"], map_s["prob_self_2way"]) if x is not None]

    return {
        "uid": item["uid"],
        "sub_source": item["sub_source"],
        "sub_task": item["sub_task"],
        "self_is_correct": g["is_correct"],
        "gt_answer": item["gt_answer"],
        "self_pred_answer": g["pred_answer"],
        "self_n_tool_calls": g["n_tool_calls"],
        "self_n_embedded_imgs": len(g.get("self_response_images", [])),
        "gold_n_embedded_imgs": len(item.get("gold_response_images", [])),
        "pair_gold_win_score": pair_score,
        "mean_prob_pick_self": round(sum(p_vals) / len(p_vals), 4) if p_vals else None,
        "pairwise_orig_selfA_goldB": {**map_o, "raw_text": txt_o},
        "pairwise_swap_goldA_selfB": {**map_s, "raw_text": txt_s},
    }


def main():
    ap = argparse.ArgumentParser(description="MMRB2 官方 SketchpadAgent 公平复现管线")
    ap.add_argument("--pool", default=AGENT_POOL_DEFAULT)
    ap.add_argument("--stage", choices=["all", "gen", "judge"], default="all")
    ap.add_argument("--limit", type=int, default=0, help="限制题数（如 --limit 5 先做冒烟验证）")
    ap.add_argument("--workers", type=int, default=1, help="多轮工具调用建议并发 1~2")
    ap.add_argument(
        "--pure-text-final",
        action="store_true",
        help="允许推理时调用 python_exec 裁切放大，但最终回答输出纯文本（用于回补金标本身无内嵌图的 9 道题，消除模态偏置）",
    )
    ap.add_argument(
        "--patch-main",
        action="store_true",
        help="跑完后自动用本批 Agent 结果原地替换更新 results/self_gen.jsonl 与 results/self_judge.jsonl，并重刷统计与 HTML",
    )
    ap.add_argument("--endpoint", default=DEFAULT_ENDPOINT)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--gen-out", default=GEN_OUT_DEFAULT)
    ap.add_argument("--judge-out", default=JUDGE_OUT_DEFAULT)
    args = ap.parse_args()

    if not os.path.exists(args.pool):
        sys.exit(f"[错误] 未找到 Agent 题池 {args.pool}，请先运行 scripts/build_mmrb2_agent_pool.py")

    with open(args.pool, "r", encoding="utf-8") as f:
        pool = [json.loads(line) for line in f if line.strip()]
    if args.limit > 0:
        pool = pool[: args.limit]

    preflight_check(args.endpoint, args.model, allow_no_top_logprobs=False)

    done_gen = load_jsonl_by_uid(args.gen_out)
    if args.stage in ("all", "gen"):
        todo = [x for x in pool if x["uid"] not in done_gen or done_gen[x["uid"]].get("error")]
        print(f"\n=== Agent Stage 1: Qwen3-VL-8B SketchpadAgent 生成（待跑 {len(todo)}/{len(pool)} 题）===")
        os.makedirs(os.path.dirname(args.gen_out), exist_ok=True)
        lock = threading.Lock()
        with open(args.gen_out, "a", encoding="utf-8") as fout:
            with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
                futs = {
                    ex.submit(
                        run_single_sketchpad_agent,
                        it,
                        args.endpoint,
                        args.model,
                        pure_text_final=args.pure_text_final,
                    ): it
                    for it in todo
                }
                for idx, fut in enumerate(concurrent.futures.as_completed(futs), 1):
                    rec = fut.result()
                    with lock:
                        fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        fout.flush()
                        done_gen[rec["uid"]] = rec
                        print(
                            f"  [AgentGen {idx}/{len(todo)}] {rec['uid']} | "
                            f"tools={rec.get('n_tool_calls', 0)} crops={rec.get('n_total_crops_created', 0)} | "
                            f"gt={rec.get('gt_answer')} pred={rec.get('pred_answer')} corr={rec.get('is_correct')} "
                            f"({rec.get('seconds')}s)",
                            flush=True,
                        )

    done_j = load_jsonl_by_uid(args.judge_out)
    if args.stage in ("all", "judge"):
        pool_map = {x["uid"]: x for x in pool}
        wrong_uids = [
            x["uid"]
            for x in pool
            if x["uid"] in done_gen
            and not done_gen[x["uid"]].get("error")
            and not done_gen[x["uid"]].get("is_correct")
        ]
        todo_j = [u for u in wrong_uids if u not in done_j or done_j[u].get("error")]
        print(f"\n=== Agent Stage 2: 同权重 Judge（待跑错题 {len(todo_j)}/{len(wrong_uids)} 题）===")
        os.makedirs(os.path.dirname(args.judge_out), exist_ok=True)
        lock = threading.Lock()
        with open(args.judge_out, "a", encoding="utf-8") as fout:
            with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
                futs = {
                    ex.submit(judge_interleaved_pair, pool_map[u], done_gen[u], args.endpoint, args.model): u
                    for u in todo_j
                }
                for idx, fut in enumerate(concurrent.futures.as_completed(futs), 1):
                    rec = fut.result()
                    with lock:
                        fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        fout.flush()
                        done_j[rec["uid"]] = rec
                        print(
                            f"  [AgentJudge {idx}/{len(todo_j)}] {rec['uid']} | "
                            f"gold_win_score={rec.get('pair_gold_win_score')} P(self)={rec.get('mean_prob_pick_self')}",
                            flush=True,
                        )

    if args.patch_main:
        import shutil
        main_gen_p = os.path.join(BASE, "results", "self_gen.jsonl")
        main_judge_p = os.path.join(BASE, "results", "self_judge.jsonl")
        shutil.copy2(main_gen_p, os.path.join(BASE, "results", "pre_agent_patch_backup_gen.jsonl"))
        shutil.copy2(main_judge_p, os.path.join(BASE, "results", "pre_agent_patch_backup_judge.jsonl"))

        main_gen = load_jsonl_by_uid(main_gen_p)
        main_judge = load_jsonl_by_uid(main_judge_p)
        patched_uids = {x["uid"] for x in pool}

        for u in patched_uids:
            if u in done_gen and not done_gen[u].get("error"):
                main_gen[u] = done_gen[u]
                if done_gen[u].get("is_correct"):
                    # 若开 Agent 后做对了，从错题裁判表里移除旧的裸跑错评记录
                    main_judge.pop(u, None)
                elif u in done_j and not done_j[u].get("error"):
                    done_j[u]["benchmark"] = pool_map[u]["benchmark"]
                    main_judge[u] = done_j[u]

        with open(main_gen_p, "w", encoding="utf-8") as f:
            for r in main_gen.values():
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        with open(main_judge_p, "w", encoding="utf-8") as f:
            for r in main_judge.values():
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

        print(f"\n[已将 {len(patched_uids)} 道题的 Agent 结果合并回主结果文件，正在自动刷新统计与 HTML 标注台...]")
        subprocess.run(
            [
                sys.executable,
                os.path.join(BASE, "scripts", "analyze_self_cases.py"),
                "--pool",
                os.path.join(BASE, "data", "case_pool_hard.jsonl"),
            ],
            check=True,
        )
        subprocess.run(
            [sys.executable, os.path.join(BASE, "scripts", "build_review_html.py")],
            check=True,
        )
        print("[全部就绪] 刷新浏览器中的 results/human_review_workbench.html 即可查看 120 题全公平对齐结果！")


if __name__ == "__main__":
    main()
