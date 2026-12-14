#!/usr/bin/env python3
"""基于原 Benchmark 客观失败信号筛选「高难度 + 强视觉事实依赖」优先测试题池。

不调用任何模型，完全利用本地已有 Benchmark 元数据与前期试跑记录打分排序：
1. 前期本地试跑信号 (results/trial_small.json)：
   - Qwen3-VL-8B 当裁判在该题上已经出现「正反双向全判错 (0/2)」或「位置翻案 (1/2)」
2. MMRB2 原库顶尖模型失败信号 (MMRB2/reasoning/*.parquet)：
   - 连 GPT-5 / O3 / Gemini-2.5-Pro / GPT-4.1 都把最终答案做错的次数 (n_frontier_wrong_ans)
   - 被多组模型反复做错 (n_benchmark_pairs >= 2)
   - 人类标注员 3 票一致判定存在重大推理/视觉错误 C 的次数
3. Multimodal RewardBench (MathVista) 原库信号：
   - 同一道图题在 MRB 中出现 >= 2 对多模型错误记录 (mrb_pair_count >= 2)
   - 题干明确依赖看图读数/视觉属性 (bar/chart/graph/table/plot/diagram/figure/color/shaded/count/left/right 等)
4. 任务类型权重：
   - 优先实景细粒度感知与图表读数 (vstar, blink Relative Depth/Reflectance, realunify, MathVista 图表几何)
   - 压后纯抽象黑白找规律 (blink IQ Test) — 除非先前已证实裁判失误或顶尖模型多次做错

输出：
- data/case_pool_hard.jsonl：精选高难视觉题池（默认 Top 120，兼顾 MMRB2 高难单图题与 MathVista 多模型高频错题）
- data/case_pool_ranked.jsonl：全量 447 题按难度分从高到低重排版本
"""

import argparse
import collections
import glob
import hashlib
import json
import os
import re

import pyarrow.parquet as pq

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
POOL_PATH = os.path.join(BASE, "data", "case_pool.jsonl")
HARD_OUT = os.path.join(BASE, "data", "case_pool_hard.jsonl")
RANKED_OUT = os.path.join(BASE, "data", "case_pool_ranked.jsonl")
STATS_OUT = os.path.join(BASE, "data", "case_pool_hard_stats.json")

MMRB2_GLOB = "/Users/junexue/Mllm-as-a-judge/MMRB2/reasoning/*.parquet"
MRB_GLOB = "/Users/junexue/Mllm-as-a-judge/Multimodal-RewardBench/data/*.parquet"
TRIAL_SMALL_PATH = os.path.join(BASE, "results", "trial_small.json")

VISUAL_READ_KW = re.compile(
    r"\b(chart|graph|bar|pie|plot|table|diagram|scatter|line|histogram|"
    r"color|colour|red|blue|green|yellow|shaded|dark|bright|left|right|top|bottom|"
    r"how many|count|number of|object|photo|picture|arrow|circle|triangle|angle|length)\b",
    re.I,
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hard-size", type=int, default=120, help="精选高难题池总题数")
    args = ap.parse_args()

    with open(POOL_PATH, "r", encoding="utf-8") as f:
        pool = [json.loads(line) for line in f if line.strip()]
    pool_by_uid = {x["uid"]: x for x in pool}

    # 1. 提取 MMRB2 每道题的顶尖模型答错次数与对数
    t_m2 = pq.read_table(sorted(glob.glob(MMRB2_GLOB)))
    m2_info = collections.defaultdict(
        lambda: {
            "n_pairs": 0,
            "n_frontier_wrong_ans": 0,
            "n_c_major_err": 0,
            "failed_models": [],
        }
    )
    pid_to_uid = {}
    for i in range(t_m2.num_rows):
        pid = t_m2["pair_id"][i].as_py()
        meta = json.loads(t_m2["prompt_metadata"][i].as_py())
        src = t_m2["prompt_source"][i].as_py()
        uid = f"mmrb2_{src}_{meta.get('id')}"
        pid_to_uid[pid] = uid
        if uid not in pool_by_uid:
            continue
        ch = t_m2["chosen"][i].as_py()
        rej_side = "b" if ch == "a" else "a"
        rej_model = t_m2[f"response_{rej_side}_model"][i].as_py()
        ann = json.loads(t_m2["human_annotations"][i].as_py())
        rej_r = ann.get(f"response_{rej_side}_ratings", [])
        m2_info[uid]["n_pairs"] += 1
        m2_info[uid]["failed_models"].append(rej_model)
        if not rej_r:
            # 空评级 = 被拒方最终答案直接做错（答案组难题）
            m2_info[uid]["n_frontier_wrong_ans"] += 1
        elif "C" in rej_r:
            m2_info[uid]["n_c_major_err"] += 1

    # 2. 提取前期 trial_small.json 中 Qwen3-VL-8B 当裁判已失误的题
    prior_judge_wins = {}
    if os.path.exists(TRIAL_SMALL_PATH):
        with open(TRIAL_SMALL_PATH, "r", encoding="utf-8") as f:
            ts = json.load(f)
        samp_map = {s["pair_id"]: s for s in ts.get("samples", [])}
        by_pair = collections.defaultdict(list)
        for c in ts.get("calls", []):
            by_pair[c["pair_id"]].append(c)
        for pid, cs in by_pair.items():
            uid = pid_to_uid.get(pid)
            if uid not in pool_by_uid or pid not in samp_map:
                continue
            gold = samp_map[pid]["chosen"].upper()
            wins = sum(
                1
                for c in cs
                if c.get("pick")
                == (gold if not c.get("swapped") else ("B" if gold == "A" else "A"))
            )
            prior_judge_wins[uid] = min(prior_judge_wins.get(uid, 2), wins)

    # 3. 提取 MRB MathVista 每道图题在原库出现的失败对数（按精确 ID -> (sha1, text) 映射）
    t_mrb = pq.read_table(sorted(glob.glob(MRB_GLOB)))
    mrb_pair_counts = collections.Counter()
    id_to_qkey = {}
    for i in range(t_mrb.num_rows):
        idv = str(t_mrb["ID"][i].as_py())
        if not idv.startswith("mathvista"):
            continue
        img_dict = t_mrb["Image"][i].as_py()
        raw_bytes = img_dict["bytes"] if isinstance(img_dict, dict) else img_dict
        sha = hashlib.sha1(raw_bytes).hexdigest()[:12]
        txt = t_mrb["Text"][i].as_py().strip()
        qkey = (sha, txt)
        mrb_pair_counts[qkey] += 1
        id_to_qkey[idv] = qkey

    # 将 sha+txt 对数映射回 pool 中的 mrb_mathvista 条目
    for item in pool:
        uid = item["uid"]
        reasons = []
        score = 0.0

        if item["benchmark"] == "mmrb2_reasoning":
            inf = m2_info[uid]
            sub_src = item["sub_source"]
            sub_task = item["sub_task"]

            # (a) 先前试跑已证实 Qwen3-VL-8B 裁判失误
            if uid in prior_judge_wins:
                w = prior_judge_wins[uid]
                if w == 0:
                    score += 50.0
                    reasons.append("prior_qwen_judge_double_fail(0/2)")
                elif w == 1:
                    score += 30.0
                    reasons.append("prior_qwen_judge_flip(1/2)")

            # (b) GPT-5 / O3 / Gemini-2.5 等前沿模型直接答错最终答案
            if inf["n_frontier_wrong_ans"] > 0:
                score += 25.0 + 8.0 * inf["n_frontier_wrong_ans"]
                reasons.append(f"frontier_wrong_final_ans(x{inf['n_frontier_wrong_ans']})")

            # (c) 多组模型在该题反复出错
            if inf["n_pairs"] >= 2:
                score += 6.0 * (inf["n_pairs"] - 1)
                reasons.append(f"multi_model_pairs({inf['n_pairs']})")

            # (d) 视觉实景/细节感知任务加分，纯抽象黑白找规律降权
            if sub_src == "vstar":
                score += 32.0
                reasons.append(f"real_world_fine_grained({sub_task})")
            elif sub_src == "blink" and sub_task in ("Relative Depth", "Relative Reflectance"):
                score += 20.0
                reasons.append(f"physical_visual_perception({sub_task})")
            elif sub_src == "realunify":
                score += 15.0
                reasons.append(f"visual_tracking_focus({sub_task})")
            elif sub_src == "visulogic":
                score += 6.0
            elif sub_src == "blink" and sub_task == "IQ Test":
                score -= 12.0
                reasons.append("abstract_iq_pattern(deprioritized)")

        else:
            # mrb_mathvista：通过 orig_id 精确反查该图题在 MRB 中出现的失败对数
            txt = item["prompt_text"].strip()
            qkey = id_to_qkey.get(str(item["orig_id"]))
            p_cnt = mrb_pair_counts.get(qkey, 1) if qkey else 1

            reasons.append("orig_benchmark_rejected_wrong_ans")
            score += 15.0
            if p_cnt >= 2:
                score += 20.0
                reasons.append(f"mrb_multi_pair_hard(x{p_cnt})")

            kw_hits = len(set(m.lower() for m in VISUAL_READ_KW.findall(txt)))
            if kw_hits > 0:
                score += min(18.0, kw_hits * 4.0)
                reasons.append(f"visual_chart_geom_cues({kw_hits})")

            # 多选题 vs 数值读数题：数值题在看错刻度/读数时极易精确暴露幻觉且无法蒙对(25%)
            if item["answer_type"] == "free":
                score += 8.0
                reasons.append("free_numeric_no_lucky_guess")

        item["difficulty_score"] = round(score, 1)
        item["difficulty_reasons"] = reasons

    # 全量按难度分从高到低排序
    ranked = sorted(pool, key=lambda x: (x["difficulty_score"], x["uid"]), reverse=True)

    # 构建平衡的高难精选池（默认 120 题：65 道高难 MMRB2 视觉感知题 + 55 道高难 MathVista 读图/几何题）
    mmrb2_ranked = [x for x in ranked if x["benchmark"] == "mmrb2_reasoning"]
    mv_ranked = [x for x in ranked if x["benchmark"] == "mrb_mathvista"]

    n_m2 = min(len(mmrb2_ranked), max(60, int(args.hard_size * 0.55)))
    n_mv = max(0, args.hard_size - n_m2)
    hard_pool = mmrb2_ranked[:n_m2] + mv_ranked[:n_mv]
    hard_pool.sort(key=lambda x: (x["difficulty_score"], x["uid"]), reverse=True)

    with open(RANKED_OUT, "w", encoding="utf-8") as f:
        for row in ranked:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    with open(HARD_OUT, "w", encoding="utf-8") as f:
        for row in hard_pool:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    sub_dist = collections.Counter(f"{x['benchmark']}::{x['sub_source']}::{x['sub_task']}" for x in hard_pool)
    stats = {
        "hard_pool_size": len(hard_pool),
        "mmrb2_in_hard": sum(1 for x in hard_pool if x["benchmark"] == "mmrb2_reasoning"),
        "mathvista_in_hard": sum(1 for x in hard_pool if x["benchmark"] == "mrb_mathvista"),
        "prior_judge_fail_included": sum(
            1 for x in hard_pool if any("prior_qwen_judge" in r for r in x["difficulty_reasons"])
        ),
        "frontier_wrong_ans_included": sum(
            1 for x in hard_pool if any("frontier_wrong_final_ans" in r for r in x["difficulty_reasons"])
        ),
        "mrb_multi_pair_included": sum(
            1 for x in hard_pool if any("mrb_multi_pair_hard" in r for r in x["difficulty_reasons"])
        ),
        "sub_task_breakdown": dict(sorted(sub_dist.items())),
        "top10_preview": [
            {
                "uid": x["uid"],
                "sub_task": x["sub_task"],
                "score": x["difficulty_score"],
                "reasons": x["difficulty_reasons"],
            }
            for x in hard_pool[:10]
        ],
    }
    with open(STATS_OUT, "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)

    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
