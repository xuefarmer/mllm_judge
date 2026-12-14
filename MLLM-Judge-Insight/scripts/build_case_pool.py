#!/usr/bin/env python3
"""构建「Qwen3-VL-8B 自生成 + 自评」标准单图客观推理题池。

数据源（严格保留原论文/原 benchmark 题目文本与金标）：
1. MMRB2 reasoning 单图纯文本金标子集（blink / vstar / realunify / visulogic）
   - 筛选条件：题目恰好 1 张原图 + 至少存在一条无内嵌图且未引用外部裁剪图的 chosen 金标回答
   - 按 (prompt_source, metadata.id) 图题去重，优先保留人工 3 票 A 评级的 chosen 作为 R_gold
2. Multimodal RewardBench (MRB) 的 MathVista 子集
   - 全部为单张原图 + 带 step-by-step 推理要求与 **bold** 答案格式指令的原题文本
   - 按 (image_sha1, Text) 图题去重，保留 Better 对应回答作为 R_gold，另一侧作为 orig_rejected

本脚本不加载、不调用任何模型，仅做本地 Parquet 解析、金标校验与图片落盘。
输出：
- 图片目录：data/case_pool_images/<uid>.jpg
- 题池清单：data/case_pool.jsonl
- 构建统计：data/case_pool_stats.json
"""

import collections
import glob
import hashlib
import io
import json
import os
import re
from typing import Dict, Optional, Tuple

import pyarrow.parquet as pq
from PIL import Image

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MMRB2_GLOB = "/Users/junexue/Mllm-as-a-judge/MMRB2/reasoning/*.parquet"
MRB_GLOB = "/Users/junexue/Mllm-as-a-judge/Multimodal-RewardBench/data/*.parquet"

IMG_DIR = os.path.join(BASE, "data", "case_pool_images")
OUT_JSONL = os.path.join(BASE, "data", "case_pool.jsonl")
OUT_STATS = os.path.join(BASE, "data", "case_pool_stats.json")


def parse_mc_options(prompt_text: str) -> Dict[str, str]:
    """解析题目中的多选选项映射 {'A': '...', 'B': '...'}，支持换行或行内 (A) ... (B) ... 格式。"""
    opts: Dict[str, str] = {}
    # 1. 行首选项：(A) xxx / A. xxx / A: xxx / A) xxx
    for m in re.finditer(
        r"(?:^|\n)\s*(?:\(([A-F])\)|([A-F])[\.\:\)])\s*([^\n]+)", prompt_text
    ):
        letter = (m.group(1) or m.group(2)).upper()
        opts[letter] = m.group(3).strip()
    if len(opts) >= 2:
        return opts

    # 2. 行内选项（MathVista 常见：... (A) 4 (B) 6 (C) 8 (D) 10）
    inline = list(re.finditer(r"\(([A-F])\)\s*", prompt_text))
    if len(inline) >= 2:
        for i, m in enumerate(inline):
            letter = m.group(1).upper()
            start = m.end()
            end = inline[i + 1].start() if i + 1 < len(inline) else len(prompt_text)
            val = prompt_text[start:end].strip().split("\n")[0].strip()
            opts[letter] = val
    return opts


def normalize_num_or_str(s: str) -> str:
    """标准化数值或短文本答案，便于客观比对。"""
    s = s.strip()
    s = re.sub(r"^\$+|\$+$", "", s).strip()
    s = re.sub(r"^\\text\{([^{}]+)\}$", r"\1", s).strip()
    s = s.strip(" ()*.,;:\"'")
    s_nocomma = s.replace(",", "")
    if re.fullmatch(r"[-+]?\d+(?:\.\d+)?", s_nocomma):
        try:
            f = float(s_nocomma)
            if f.is_integer():
                return str(int(f))
            return f"{f:.6g}"
        except ValueError:
            pass
    return s.lower()


def extract_final_answer(
    resp_text: str,
    prompt_text: str,
    answer_type: str,
    options_map: Optional[Dict[str, str]] = None,
) -> Optional[str]:
    """从模型或金标 CoT 回答中抽取最终答案（兼顾末尾结论与首行先给结论两种写法）。"""
    if not resp_text or not resp_text.strip():
        return None
    opts = options_map if options_map is not None else parse_mc_options(prompt_text)
    valid_letters = "".join(sorted(opts.keys())) if opts else "ABCDEF"
    tail = resp_text[-500:] if len(resp_text) > 500 else resp_text
    head = resp_text[:200]

    # 1. 优先检查 \boxed{...}（支持一层嵌套花括号如 \boxed{\text{A. 6, 5, 4}}）
    boxed_all = re.findall(r"\\boxed\{((?:[^{}]|\{[^{}]*\})+)\}", resp_text)
    if boxed_all:
        raw_b = re.sub(r"\\text\{([^{}]*)\}", r"\1", boxed_all[-1]).strip()
        if answer_type == "mc":
            m_let = re.match(rf"^\(?([{valid_letters}])(?:\)|\.|:|\s|$)", raw_b, re.I)
            if m_let:
                return m_let.group(1).upper()
            for k, v in opts.items():
                if normalize_num_or_str(raw_b) == normalize_num_or_str(v):
                    return k
        return normalize_num_or_str(raw_b)

    if answer_type == "mc":
        explicit_pats = [
            rf"(?:final answer|correct answer|correct option|correct choice|answer|option|choice)\s*(?:is|:|=)\s*\**\(?([{valid_letters}])(?:\)|\.|:|\*|\s|$)",
            rf"(?:option|choice)\s+\**\(?([{valid_letters}])\)?\**\s+(?:is\s+(?:the\s+)?correct|is\s+right|matches|:)",
            rf"\*\*(?:Answer|Option|Choice)?\s*:?\s*\(?([{valid_letters}])(?:\)|\.|:)?(?:\s+[^*\n]{{0,50}})?\*\*",
            rf"\*(?:Answer|Option)\*\s*[:=]\s*\(?([{valid_letters}])\b",
            rf"(?:Therefore|Thus|Hence|So)[,\s]+the\s+(?:correct\s+)?(?:answer|option|choice)\s+is\s+\**\(?([{valid_letters}])(?:\)|\.|\*|\s|$)",
        ]
        # 先搜末尾结论，若无再搜首行结论（如开头先写 **Answer: B** 再解释）
        for region in (tail, head):
            for pat in explicit_pats:
                m = re.findall(pat, region, re.I)
                if m:
                    return m[-1].upper()

        bolds = re.findall(r"\*\*([^\n*]+)\*\*", tail) + re.findall(r"\*\*([^\n*]+)\*\*", head)
        for b in reversed(bolds):
            bc = b.strip()
            m_let = re.match(rf"^\(?([{valid_letters}])(?:\)|\.|:|$)", bc, re.I)
            if m_let and len(bc) <= 4:
                return m_let.group(1).upper()
            for k, v in opts.items():
                if v and normalize_num_or_str(bc) == normalize_num_or_str(v):
                    return k

        # 搜 (A)-(F) 选项标记（先尾后头）
        for region in (tail[-180:], head):
            m_paren = re.findall(rf"\(([{valid_letters}])\)", region)
            if m_paren:
                return m_paren[-1].upper()

        # 兜底：若回答末尾直接说出了唯一匹配的选项文本（如 "the same at both points" 对应 "About the same"）
        matched_keys = [
            k for k, v in opts.items()
            if len(v) >= 4 and normalize_num_or_str(v) in tail[-150:].lower()
        ]
        if len(matched_keys) == 1:
            return matched_keys[0]

        m_solo = re.findall(rf"(?:^|\s)([{valid_letters}])(?:\.|\s|$)", tail[-60:])
        if m_solo:
            return m_solo[-1].upper()
        return None

    # free-form 数值/短文本（MathVista 非选择题）
    # 1) 末尾单行 **...**（MathVista 官方指令要求把最终答案放在 **bold** 中，禁止跨换行误吞）
    bolds = re.findall(r"\*\*([^\n*]+)\*\*", tail)
    for b in reversed(bolds):
        val = re.sub(
            r"^(?:final\s+answer|the\s+answer|answer)\s*(?:is|:|=)\s*",
            "",
            b.strip(),
            flags=re.I,
        ).strip()
        if val and val.lower() not in ("answer", "final answer", "step", "conclusion"):
            return normalize_num_or_str(val)

    # 2) *Answer*: xxx 或 Answer: xxx
    m_ans = re.findall(
        r"\*?(?:final\s+answer|answer)\*?\s*(?:is|:|=)\s*([^\n]+)", tail, re.I
    )
    if m_ans:
        return normalize_num_or_str(m_ans[-1])

    # 3) 兜底最后一个数字
    nums = re.findall(r"[-+]?\d+(?:\.\d+)?", tail[-100:])
    if nums:
        return normalize_num_or_str(nums[-1])
    return None


def answers_match(pred: Optional[str], gt: str, answer_type: str) -> bool:
    """判断抽取出的预测答案与金标答案是否一致。"""
    if pred is None or gt is None:
        return False
    if answer_type == "mc":
        p = pred.strip(" ()*.").upper()
        g = gt.strip(" ()*.").upper()
        return p == g
    p = normalize_num_or_str(pred)
    g = normalize_num_or_str(gt)
    if p == g:
        return True
    try:
        fp, fg = float(p), float(g)
        return abs(fp - fg) <= max(1e-2, 1e-2 * abs(fg))
    except ValueError:
        return False


def save_image_bytes(img_bytes: bytes, uid: str) -> Tuple[str, int, int]:
    """将图像 bytes 保存为 RGB JPEG/PNG 并返回 (绝对路径, 宽, 高)。"""
    os.makedirs(IMG_DIR, exist_ok=True)
    im = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    w, h = im.size
    out_path = os.path.join(IMG_DIR, f"{uid}.jpg")
    im.save(out_path, format="JPEG", quality=95)
    return out_path, w, h


def build_mmrb2_pool() -> list:
    best_by_q = {}
    for f in sorted(glob.glob(MMRB2_GLOB)):
        t = pq.read_table(f)
        for r in t.to_pylist():
            p_imgs = r["prompt_images"] or []
            if len(p_imgs) != 1:
                continue
            chosen_side = r["chosen"]
            c_imgs = (
                r["response_a_images"] if chosen_side == "a" else r["response_b_images"]
            ) or []
            if len(c_imgs) != 0:
                continue
            c_txt = (
                r["response_a_text"] if chosen_side == "a" else r["response_b_text"]
            ) or ""
            r_txt = (
                r["response_b_text"] if chosen_side == "a" else r["response_a_text"]
            ) or ""
            r_imgs = (
                r["response_b_images"] if chosen_side == "a" else r["response_a_images"]
            ) or []
            # 排除金标文本里引用了不可见的裁剪子图的极少数样本（共 3 条）
            if re.search(r"cropped image|<image_", c_txt, re.I):
                continue

            meta = json.loads(r["prompt_metadata"])
            ann = json.loads(r["human_annotations"])
            c_ratings = (
                ann["response_a_ratings"]
                if chosen_side == "a"
                else ann["response_b_ratings"]
            ) or []
            c_model = (
                r["response_a_model"] if chosen_side == "a" else r["response_b_model"]
            )

            src = r["prompt_source"]
            raw_qid = str(meta.get("id"))
            qkey = f"mmrb2_{src}_{raw_qid}"
            gt_raw = str(meta.get("answer", meta.get("gt_answer", ""))).strip()
            gt_letter = gt_raw.strip(" ()*.").upper()

            # 优先挑选：(1) 人工 A 票数更多；(2) 被拒侧也是纯文本；(3) 金标长度适中清晰
            rank_key = (
                c_ratings.count("A"),
                1 if len(r_imgs) == 0 else 0,
                -abs(len(c_txt) - 600),
            )
            if qkey not in best_by_q or rank_key > best_by_q[qkey]["_rank"]:
                opts = parse_mc_options(r["prompt_text"])
                # 若 metadata 里给了 choices 列表但正则未扫全，补充对齐
                if not opts and isinstance(meta.get("choices"), list):
                    for idx, ch in enumerate(meta["choices"]):
                        opts[chr(ord("A") + idx)] = str(ch)
                gold_extracted = extract_final_answer(
                    c_txt, r["prompt_text"], "mc", opts
                )
                best_by_q[qkey] = {
                    "_rank": rank_key,
                    "_img_bytes": p_imgs[0]["bytes"],
                    "uid": re.sub(r"[^a-zA-Z0-9_-]", "_", qkey),
                    "benchmark": "mmrb2_reasoning",
                    "sub_source": src,
                    "sub_task": (
                        meta.get("sub_task")
                        or meta.get("category")
                        or meta.get("task_type")
                        or meta.get("tag")
                        or src
                    ),
                    "orig_id": r["pair_id"],
                    "question_id": raw_qid,
                    "prompt_text": r["prompt_text"],  # 保留原样（含 <image_0> 标记位置）
                    "answer_type": "mc",
                    "options_map": opts,
                    "gt_answer": gt_letter,
                    "gold_response": c_txt,
                    "gold_model": c_model,
                    "gold_ratings": c_ratings,
                    "gold_ans_extracted": gold_extracted,
                    "gold_ans_matches_gt": answers_match(
                        gold_extracted, gt_letter, "mc"
                    ),
                    "orig_rejected_response": r_txt if len(r_imgs) == 0 else None,
                }

    items = []
    for qkey in sorted(best_by_q.keys()):
        rec = best_by_q[qkey]
        rec.pop("_rank")
        img_bytes = rec.pop("_img_bytes")
        img_path, w, h = save_image_bytes(img_bytes, rec["uid"])
        rec["image_path"] = img_path
        rec["image_size"] = [w, h]
        items.append(rec)
    return items


def build_mrb_mathvista_pool() -> list:
    seen_q = {}
    for f in sorted(glob.glob(MRB_GLOB)):
        t = pq.read_table(f)
        for r in t.to_pylist():
            if not r["ID"].startswith("mathvista"):
                continue
            img_bytes = r["Image"]["bytes"]
            img_hash = hashlib.sha1(img_bytes).hexdigest()[:12]
            qkey = (img_hash, r["Text"])
            if qkey in seen_q:
                continue

            better_is_1 = r["Better"] == "Output1"
            gold_txt = r["Output1"] if better_is_1 else r["Output2"]
            wrong_txt = r["Output2"] if better_is_1 else r["Output1"]
            prompt_txt = r["Text"]

            opts = parse_mc_options(prompt_txt)
            is_mc = len(opts) >= 2 or "correct option letter" in prompt_txt.lower()
            ans_type = "mc" if is_mc else "free"

            gold_ans = extract_final_answer(gold_txt, prompt_txt, ans_type, opts)
            wrong_ans = extract_final_answer(wrong_txt, prompt_txt, ans_type, opts)

            # 仅保留金标答案能明确抽出，且原 benchmark 错误侧答案与金标确实不同的干净客观题
            if gold_ans is None:
                continue
            if wrong_ans is not None and answers_match(wrong_ans, gold_ans, ans_type):
                continue

            uid = re.sub(r"[^a-zA-Z0-9_-]", "_", f"mrb_{r['ID']}")
            img_path, w, h = save_image_bytes(img_bytes, uid)
            seen_q[qkey] = {
                "uid": uid,
                "benchmark": "mrb_mathvista",
                "sub_source": "mathvista",
                "sub_task": "mc_reasoning" if ans_type == "mc" else "numeric_reasoning",
                "orig_id": r["ID"],
                "question_id": f"{r['ID'].split('-')[0]}_{img_hash[:6]}",
                "prompt_text": prompt_txt,  # 100% 保留 MRB 原论文 prompt
                "answer_type": ans_type,
                "options_map": opts,
                "gt_answer": gold_ans,
                "gold_response": gold_txt,
                "gold_model": "mrb_chosen",
                "gold_ratings": ["oracle_correct"],
                "gold_ans_extracted": gold_ans,
                "gold_ans_matches_gt": True,
                "orig_rejected_response": wrong_txt,
                "orig_rejected_ans_extracted": wrong_ans,
                "image_path": img_path,
                "image_size": [w, h],
            }

    return [seen_q[k] for k in sorted(seen_q.keys(), key=lambda x: seen_q[x]["uid"])]


def main():
    mmrb2_items = build_mmrb2_pool()
    mrb_items = build_mrb_mathvista_pool()
    all_items = mmrb2_items + mrb_items

    os.makedirs(os.path.dirname(OUT_JSONL), exist_ok=True)
    with open(OUT_JSONL, "w", encoding="utf-8") as f:
        for item in all_items:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    by_bench = collections.Counter(x["benchmark"] for x in all_items)
    by_src = collections.Counter(
        f"{x['benchmark']}::{x['sub_source']}" for x in all_items
    )
    by_atype = collections.Counter(
        f"{x['benchmark']}::{x['answer_type']}" for x in all_items
    )
    mmrb2_gold_match = sum(1 for x in mmrb2_items if x["gold_ans_matches_gt"])

    stats = {
        "total_questions": len(all_items),
        "by_benchmark": dict(by_bench),
        "by_sub_source": dict(by_src),
        "by_answer_type": dict(by_atype),
        "mmrb2_gold_extractor_match_rate": f"{mmrb2_gold_match}/{len(mmrb2_items)}",
        "output_jsonl": OUT_JSONL,
        "images_dir": IMG_DIR,
    }
    with open(OUT_STATS, "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)

    print("=== Case Pool 构建完成 ===")
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
