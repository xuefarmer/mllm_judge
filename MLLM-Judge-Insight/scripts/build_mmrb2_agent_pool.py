#!/usr/bin/env python3
"""构建 MMRB2 单图「官方 SketchpadAgent 金标」公平对比题池。

数据源：/Users/junexue/Mllm-as-a-judge/MMRB2/reasoning/*.parquet
筛选标准：
1. 题目输入图像恰好为 1 张原图（prompt_images 长度为 1）
2. 存在由官方工具 Agent（GPT5_Gemini_SketchpadAgent 或 O3_Gemini_SketchpadAgent）生成的 chosen 金标回答
3. 完整落盘原题图像 + 金标回答中内嵌的所有裁切/标注辅助图（<image_0>, <image_1>...），
   使本地 Qwen3-VL-8B SketchpadAgent 生成的图文交错回答能与原库 Agent 金标在 100% 对等条件下交由裁判评测。

按原库顶尖模型失败次数（答案组错答次数 + 多模型对数 + 实景感知优先）从难到易排序输出至：
- data/case_pool_mmrb2_agent.jsonl（共 89 道唯一图题）
- data/agent_pool_images/
"""

import collections
import glob
import io
import json
import os
import sys

import pyarrow.parquet as pq
from PIL import Image

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_case_pool import (  # noqa: E402
    answers_match,
    extract_final_answer,
    normalize_num_or_str,
    parse_mc_options,
)

MMRB2_GLOB = "/Users/junexue/Mllm-as-a-judge/MMRB2/reasoning/*.parquet"
IMG_DIR = os.path.join(BASE, "data", "agent_pool_images")
OUT_JSONL = os.path.join(BASE, "data", "case_pool_mmrb2_agent.jsonl")


def save_rgb_jpeg(raw_bytes: bytes, out_path: str):
    im = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
    im.save(out_path, format="JPEG", quality=95)
    return [im.width, im.height]


def main():
    os.makedirs(IMG_DIR, exist_ok=True)
    t = pq.read_table(sorted(glob.glob(MMRB2_GLOB)))

    # 统计每道单图题的顶尖模型失败信号，并挑选最佳 SketchpadAgent chosen 金标
    q_candidates = collections.defaultdict(list)
    q_fail_info = collections.defaultdict(lambda: {"n_pairs": 0, "n_wrong_ans": 0})

    for i in range(t.num_rows):
        p_imgs = t["prompt_images"][i].as_py()
        if len(p_imgs) != 1:
            continue
        src = t["prompt_source"][i].as_py()
        meta = json.loads(t["prompt_metadata"][i].as_py())
        qid = str(meta.get("id"))
        uid = f"mmrb2_agent_{src}_{qid}"

        ch = t["chosen"][i].as_py()
        rej = "b" if ch == "a" else "a"
        ann = json.loads(t["human_annotations"][i].as_py())
        ch_ratings = ann.get(f"response_{ch}_ratings", [])
        rej_ratings = ann.get(f"response_{rej}_ratings", [])

        q_fail_info[uid]["n_pairs"] += 1
        if not rej_ratings:
            q_fail_info[uid]["n_wrong_ans"] += 1

        ch_model = t[f"response_{ch}_model"][i].as_py()
        if "Agent" not in ch_model:
            continue

        a_cnt = sum(1 for r in ch_ratings if r == "A")
        q_candidates[uid].append((a_cnt, len(t[f"response_{ch}_images"][i].as_py()) > 0, i, ch))

    records = []
    for uid, cand_list in q_candidates.items():
        # 优先选 3 票 A 评级且带内嵌工具裁切图的 Agent 金标
        cand_list.sort(key=lambda x: (x[0], x[1]), reverse=True)
        _, _, row_idx, ch = cand_list[0]

        src = t["prompt_source"][row_idx].as_py()
        meta = json.loads(t["prompt_metadata"][row_idx].as_py())
        sub_task = meta.get("sub_task", "")
        prompt_text = t["prompt_text"][row_idx].as_py()
        opts = parse_mc_options(prompt_text)

        raw_gt = str(meta.get("gt_answer") or meta.get("answer") or "").strip()
        gt_ans = raw_gt.strip("() ").upper() if len(raw_gt.strip("() ")) == 1 else normalize_num_or_str(raw_gt)
        ans_type = "mc" if (gt_ans in ("A", "B", "C", "D", "E", "F") or len(opts) >= 2) else "free"

        # 保存原题图
        p_img_obj = t["prompt_images"][row_idx].as_py()[0]
        p_bytes = p_img_obj["bytes"] if isinstance(p_img_obj, dict) else p_img_obj
        q_img_path = os.path.join(IMG_DIR, f"{uid}_q0.jpg")
        img_size = save_rgb_jpeg(p_bytes, q_img_path)

        # 保存金标回答中的所有内嵌裁切图
        gold_txt = t[f"response_{ch}_text"][row_idx].as_py()
        gold_imgs_raw = t[f"response_{ch}_images"][row_idx].as_py()
        gold_img_paths = []
        for k, g_obj in enumerate(gold_imgs_raw):
            g_bytes = g_obj["bytes"] if isinstance(g_obj, dict) else g_obj
            gp = os.path.join(IMG_DIR, f"{uid}_gold_{k}.jpg")
            save_rgb_jpeg(g_bytes, gp)
            gold_img_paths.append(gp)

        gold_model = t[f"response_{ch}_model"][row_idx].as_py()
        gold_extracted = extract_final_answer(gold_txt, prompt_text, ans_type, opts)

        # 计算难度优先级分
        inf = q_fail_info[uid]
        diff_score = inf["n_wrong_ans"] * 20.0 + inf["n_pairs"] * 5.0
        if src == "vstar":
            diff_score += 35.0
        elif src == "blink" and sub_task in ("Relative Depth", "Relative Reflectance"):
            diff_score += 25.0
        elif src == "realunify":
            diff_score += 20.0
        elif src == "blink" and sub_task == "IQ Test":
            diff_score -= 10.0

        records.append(
            {
                "uid": uid,
                "benchmark": "mmrb2_agent_reasoning",
                "sub_source": src,
                "sub_task": sub_task,
                "orig_pair_id": t["pair_id"][row_idx].as_py(),
                "prompt_text": prompt_text,
                "answer_type": ans_type,
                "options_map": opts,
                "gt_answer": gt_ans,
                "image_path": q_img_path,
                "image_size": img_size,
                "gold_model": gold_model,
                "gold_response": gold_txt,
                "gold_response_images": gold_img_paths,
                "gold_ans_matches_gt": answers_match(gold_extracted, gt_ans, ans_type),
                "difficulty_score": round(diff_score, 1),
                "n_frontier_wrong_ans": inf["n_wrong_ans"],
                "n_benchmark_pairs": inf["n_pairs"],
            }
        )

    records.sort(key=lambda x: (x["difficulty_score"], x["uid"]), reverse=True)
    with open(OUT_JSONL, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    by_src = collections.Counter(f"{r['sub_source']}::{r['sub_task']}" for r in records)
    print(f"[构建完成] {OUT_JSONL}（共 {len(records)} 道官方 SketchpadAgent 单图题）")
    print("子任务分布:", json.dumps(dict(sorted(by_src.items())), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
