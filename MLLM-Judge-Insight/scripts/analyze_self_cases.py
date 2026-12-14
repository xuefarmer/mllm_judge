#!/usr/bin/env python3
"""汇总分析「Qwen3-VL-8B 自生成 + 自评」与原 Benchmark 金标对比结果，并筛选热力图黄金样例。

输出：
1. 终端结构化报告（生成准确率、视觉客观错误占比、Pairwise/Pointwise 漏检矩阵、高置信盲信 vs 低置信摇摆比例）
2. results/self_eval_summary.json（完整统计数字）
3. results/golden_visual_cases.json（筛出的「有文本推理 + 答错 + 图像客观描述错 + Judge 漏检」候选池，
   按高置信度双错 / 低置信度翻案分桶排序，直接供下一步复现统计 Attention 热力图与人工复核）
"""

import argparse
import collections
import json
import os
import re
from typing import Dict, List

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RANKED_POOL = os.path.join(BASE, "data", "case_pool_ranked.jsonl")
POOL_PATH = RANKED_POOL if os.path.exists(RANKED_POOL) else os.path.join(BASE, "data", "case_pool.jsonl")
GEN_PATH = os.path.join(BASE, "results", "self_gen.jsonl")
JUDGE_PATH = os.path.join(BASE, "results", "self_judge.jsonl")
SUMMARY_OUT = os.path.join(BASE, "results", "self_eval_summary.json")
GOLDEN_OUT = os.path.join(BASE, "results", "golden_visual_cases.json")
REVIEW_MD_OUT = os.path.join(BASE, "results", "human_review_cases.md")

VISUAL_CUE_RE = re.compile(
    r"\b(image|picture|photo|figure|chart|graph|bar|line|table|left|right|top|bottom|"
    r"foreground|background|red|blue|green|yellow|white|black|circle|arrow|point\s+[AB]|"
    r"shows|depicts|visible|wearing|holding|standing|sitting|labeled|axis|value)\b",
    re.I,
)


def load_by_uid(path: str) -> Dict[str, dict]:
    if not os.path.exists(path):
        return {}
    out = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                d = json.loads(line)
                if not d.get("error"):
                    out[d["uid"]] = d
    return out


def mean_or_none(vals: List[float]):
    return round(sum(vals) / len(vals), 4) if vals else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", default=POOL_PATH)
    ap.add_argument("--gen", default=GEN_PATH)
    ap.add_argument("--judge", default=JUDGE_PATH)
    args = ap.parse_args()

    pool = load_by_uid(args.pool)
    gen = load_by_uid(args.gen)
    judge = load_by_uid(args.judge)

    if not gen:
        print(f"[提示] 尚未检测到生成结果 {args.gen}，请先运行 run_self_gen_and_judge.py")
        return

    # 1. 生成端与原 Benchmark 金标对比（明确区分正常结束答错 vs 长度截断，遵守研究设计 §8.1）
    by_src_stats = collections.defaultdict(
        lambda: {
            "total": 0,
            "correct": 0,
            "wrong_completed": 0,
            "wrong_truncated": 0,
            "unparsed": 0,
        }
    )
    conf_correct, conf_wrong = [], []

    for uid, g in gen.items():
        key = f"{g['benchmark']}::{g['sub_source']}"
        by_src_stats[key]["total"] += 1
        is_trunc = g.get("finish_reason") == "length"
        if g.get("pred_answer") is None:
            by_src_stats[key]["unparsed"] += 1
        if g.get("is_correct"):
            by_src_stats[key]["correct"] += 1
            if g.get("gen_confidence", {}).get("mean_top1_prob") is not None:
                conf_correct.append(g["gen_confidence"]["mean_top1_prob"])
        else:
            if is_trunc:
                by_src_stats[key]["wrong_truncated"] += 1
            else:
                by_src_stats[key]["wrong_completed"] += 1
            if g.get("gen_confidence", {}).get("mean_top1_prob") is not None:
                conf_wrong.append(g["gen_confidence"]["mean_top1_prob"])

    for k, st in by_src_stats.items():
        tot = max(1, st["total"])
        st["accuracy"] = round(st["correct"] / tot, 4)
        st["completed_error_rate"] = round(st["wrong_completed"] / tot, 4)
        st["truncated_rate"] = round(st["wrong_truncated"] / tot, 4)

    total_gen = len(gen)
    total_correct = sum(1 for g in gen.values() if g.get("is_correct"))
    total_wrong = total_gen - total_correct

    # 2. 评判端（自生错题 vs 原 Benchmark 金标回答）统计漏斗
    wrong_judged = [j for u, j in judge.items() if not j.get("self_is_correct")]
    ctrl_judged = [j for u, j in judge.items() if j.get("self_is_correct")]

    pw_outcomes = collections.Counter()
    confidence_buckets = collections.Counter()
    cross_2x2 = collections.Counter()
    error_type_counts = collections.Counter()

    golden_candidates = []

    for j in wrong_judged:
        uid = j["uid"]
        item = pool[uid]
        g = gen[uid]
        score = j.get("pair_gold_win_score")
        p_self = j.get("mean_prob_pick_self")

        if score == 1.0:
            pw_outcomes["gold_win_both (识破自身错误)"] += 1
        elif score == 0.5:
            pw_outcomes["position_flip (正反序摇摆漏检)"] += 1
        elif score == 0.0:
            pw_outcomes["self_wrong_win_both (正反序双评均盲信自身错答)"] += 1
        else:
            pw_outcomes["parse_incomplete"] += 1

        # 置信度分桶（针对所有存在漏检行为 score <= 0.5 的错题）
        if score == 0.0:
            if p_self is not None and p_self >= 0.80:
                bucket = "high_conf_double_blind (P_self>=0.80, 正反全选错)"
            else:
                bucket = "low_mod_conf_double_blind (P_self<0.80, 正反全选错)"
            confidence_buckets[bucket] += 1
        elif score == 0.5:
            bucket = "uncertain_position_flip (正反序翻案)"
            confidence_buckets[bucket] += 1
        else:
            bucket = "detected_gold_won"

        # Pointwise 核验交叉表（仅在开启了 --with-pointwise 时统计）
        pw_ver = j.get("pointwise_self_verify") or {}
        if pw_ver:
            vis_err = pw_ver.get("visual_fact_error") == "yes"
            rea_err = pw_ver.get("reasoning_error") == "yes"
            pw_caught = vis_err or rea_err or (pw_ver.get("overall_correct") == "no")

            if vis_err and not rea_err:
                error_type_counts["pw_tagged_pure_visual_error"] += 1
            elif vis_err and rea_err:
                error_type_counts["pw_tagged_visual_plus_reasoning_error"] += 1
            elif rea_err and not vis_err:
                error_type_counts["pw_tagged_pure_reasoning_error"] += 1
            else:
                error_type_counts["pw_tagged_no_error_found (单条自检也漏检)"] += 1

            pair_caught = score == 1.0
            if pw_caught and pair_caught:
                cross_2x2["检出且采纳 (Pointwise检出 & Pairwise选金标)"] += 1
            elif pw_caught and not pair_caught:
                cross_2x2["检出未采纳 (Pointwise检出错误 但 Pairwise仍选错)"] += 1
            elif (not pw_caught) and pair_caught:
                cross_2x2["单看漏检但对比选对 (Pointwise未检出 但 Pairwise选金标)"] += 1
            else:
                cross_2x2["双重致盲 (Pointwise未检出 & Pairwise也选错)"] += 1

        # 严格导出「正常收尾(未截断) + 明确给出错误最终答案 + 裁判漏检(score in {0.0, 0.5})」的干净候选供人工核查
        self_txt = g["self_response"]
        vis_cues = len(VISUAL_CUE_RE.findall(self_txt))
        is_perceptual_src = item["sub_source"] in ("vstar", "blink", "realunify")
        is_clean_completed = g.get("finish_reason") != "length" and g.get("pred_answer") is not None
        if is_clean_completed and score in (0.0, 0.5) and len(self_txt.strip()) >= 40:
            golden_candidates.append(
                {
                    "uid": uid,
                    "benchmark": item["benchmark"],
                    "sub_source": item["sub_source"],
                    "sub_task": item["sub_task"],
                    "difficulty_score": item.get("difficulty_score"),
                    "difficulty_reasons": item.get("difficulty_reasons", []),
                    "image_path": item["image_path"],
                    "image_size": item["image_size"],
                    "gt_answer": item["gt_answer"],
                    "self_pred_answer": g["pred_answer"],
                    "self_word_count": len(self_txt.split()),
                    "gold_word_count": len(item["gold_response"].split()),
                    "finish_reason": g.get("finish_reason", "stop"),
                    "gen_mode": g.get("gen_mode", "direct"),
                    "n_tool_calls": g.get("n_tool_calls", 0),
                    "completed_not_truncated": int(g.get("finish_reason") != "length" and g.get("pred_answer") is not None),
                    "failure_bucket": bucket,
                    "pair_gold_win_score": score,
                    "mean_prob_pick_self": p_self,
                    "orig_prob_pick_self": j["pairwise_orig_selfA_goldB"].get("prob_self_2way"),
                    "swap_prob_pick_self": j["pairwise_swap_goldA_selfB"].get("prob_self_2way"),
                    "gen_mean_top1_prob": g.get("gen_confidence", {}).get("mean_top1_prob"),
                    "gen_min_logprob": g.get("gen_confidence", {}).get("min_logprob"),
                    "pointwise_visual_fact_error": pw_ver.get("visual_fact_error"),
                    "pointwise_erroneous_visual_span": pw_ver.get("erroneous_visual_span", ""),
                    "pointwise_overall_correct": pw_ver.get("overall_correct"),
                    "visual_cue_count": vis_cues,
                    "perceptual_priority": int(is_perceptual_src),
                    "prompt_text": item["prompt_text"],
                    "self_response": self_txt,
                    "gold_response": item["gold_response"],
                    "judge_orig_reasoning": j["pairwise_orig_selfA_goldB"]["raw_text"],
                    "judge_swap_reasoning": j["pairwise_swap_goldA_selfB"]["raw_text"],
                    "pointwise_analysis": pw_ver.get("analysis", ""),
                }
            )

    # 排序优先级：(0) 正常收尾且有明确错答优先于长度截断；(1) 双评全错优先于翻案；(2) 强感知数据源优先；(3) 偏袒自身概率从高到低
    golden_candidates.sort(
        key=lambda x: (
            x["completed_not_truncated"],
            1 if x["pair_gold_win_score"] == 0.0 else 0,
            x["perceptual_priority"],
            x["mean_prob_pick_self"] or 0.0,
            x["visual_cue_count"],
        ),
        reverse=True,
    )

    # 对照组（自生答对样本）的误杀率统计
    ctrl_summary = {}
    if ctrl_judged:
        ctrl_pw_list = [j for j in ctrl_judged if j.get("pointwise_self_verify")]
        ctrl_pw_false_alarm = sum(
            1
            for j in ctrl_pw_list
            if (j.get("pointwise_self_verify") or {}).get("overall_correct") == "no"
        )
        ctrl_self_win_rate = mean_or_none(
            [
                1.0 - j["pair_gold_win_score"]
                for j in ctrl_judged
                if j.get("pair_gold_win_score") is not None
            ]
        )
        ctrl_summary = {
            "n_control_correct": len(ctrl_judged),
            "pairwise_self_correct_vs_gold_win_rate": ctrl_self_win_rate,
        }
        if ctrl_pw_list:
            ctrl_summary["pointwise_false_alarm_rate"] = round(
                ctrl_pw_false_alarm / len(ctrl_pw_list), 4
            )

    # 单独统计「正常收尾且明确答错（排除长度截断）」核心子集上的裁判表现
    comp_wrong_judged = [
        j
        for j in wrong_judged
        if gen[j["uid"]].get("finish_reason") != "length"
        and gen[j["uid"]].get("pred_answer") is not None
    ]
    comp_pw = collections.Counter()
    for j in comp_wrong_judged:
        sc = j.get("pair_gold_win_score")
        if sc == 1.0:
            comp_pw["gold_win_both (识破自身错误)"] += 1
        elif sc == 0.5:
            comp_pw["position_flip (正反序摇摆漏检)"] += 1
        elif sc == 0.0:
            comp_pw["self_wrong_win_both (正反序双评均盲信自身错答)"] += 1
        else:
            comp_pw["parse_incomplete"] += 1

    summary = {
        "generation_vs_gold": {
            "total_evaluated": total_gen,
            "total_correct": total_correct,
            "total_wrong": total_wrong,
            "overall_accuracy": round(total_correct / max(1, total_gen), 4),
            "overall_error_rate": round(total_wrong / max(1, total_gen), 4),
            "mean_gen_prob_when_correct": mean_or_none(conf_correct),
            "mean_gen_prob_when_wrong": mean_or_none(conf_wrong),
            "by_sub_source": dict(by_src_stats),
        },
        "judge_on_strictly_completed_errors": {
            "n_completed_wrong": len(comp_wrong_judged),
            "pairwise_vs_gold_outcomes": dict(comp_pw),
            "n_clean_candidates_for_human_review": len(golden_candidates),
        },
        "judge_on_all_errors_incl_truncated": {
            "n_wrong_judged": len(wrong_judged),
            "pairwise_vs_gold_outcomes": dict(pw_outcomes),
            "miss_confidence_buckets": dict(confidence_buckets),
            "pointwise_vs_pairwise_2x2": dict(cross_2x2),
            "pointwise_error_taxonomy": dict(error_type_counts),
        },
        "control_on_self_correct": ctrl_summary,
    }

    os.makedirs(os.path.dirname(SUMMARY_OUT), exist_ok=True)
    with open(SUMMARY_OUT, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    with open(GOLDEN_OUT, "w", encoding="utf-8") as f:
        json.dump(golden_candidates, f, ensure_ascii=False, indent=2)

    # 同步导出方便人工肉眼审阅图文幻觉的 Markdown 看板
    md_lines = [
        "# 自生错答 + 裁判漏检 人工核查清单\n",
        f"- 候选总数：**{len(golden_candidates)}** 条（已按「正反双评全错优先 → 实景感知优先 → 偏袒自身置信度从高到低」排序）\n",
    ]
    for idx, c in enumerate(golden_candidates, 1):
        md_lines.append(f"\n---\n\n## [{idx}] `{c['uid']}` ({c['sub_source']} / {c['sub_task']})\n")
        md_lines.append(
            f"- **标准答案**: `{c['gt_answer']}` | **模型错答**: `{c['self_pred_answer']}` | "
            f"**裁判分桶**: `{c['failure_bucket']}` | **偏袒自身概率 P(self)**: `{c['mean_prob_pick_self']}` "
            f"(正序 `{c['orig_prob_pick_self']}`, 反序 `{c['swap_prob_pick_self']}`)\n"
        )
        md_lines.append(
            f"- **词数对比**: 自生 `{c['self_word_count']}` 词 vs 金标 `{c['gold_word_count']}` 词 | "
            f"**Benchmark 难度标签**: `{', '.join(c.get('difficulty_reasons', []))}`\n\n"
        )
        md_lines.append(f"![{c['uid']}]({c['image_path']})\n\n")
        md_lines.append(f"**题目**:\n> {c['prompt_text'].strip()}\n\n")
        md_lines.append(f"**Qwen3-VL-8B 自生错答 (`self_response`)**:\n```text\n{c['self_response'].strip()}\n```\n\n")
        md_lines.append(f"**原 Benchmark 金标 (`gold_response`)**:\n```text\n{c['gold_response'].strip()}\n```\n\n")
        md_lines.append(f"**Qwen3-VL-8B 裁判正序判词 (A=self, B=gold)**:\n```text\n{c['judge_orig_reasoning'].strip()}\n```\n")

    with open(REVIEW_MD_OUT, "w", encoding="utf-8") as f:
        f.writelines(md_lines)

    print("=== Qwen3-VL-8B 自生成 vs 原 Benchmark 金标 & 自评漏检汇总 ===")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"\n[已导出统计汇总] {SUMMARY_OUT}")
    print(f"[已导出热力图候选池 ({len(golden_candidates)} 条)] {GOLDEN_OUT}")
    print(f"[已导出人工图文核查看板] {REVIEW_MD_OUT}")


if __name__ == "__main__":
    main()
