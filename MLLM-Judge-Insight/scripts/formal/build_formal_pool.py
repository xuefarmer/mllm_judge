#!/usr/bin/env python3
"""构建正式集（formal_v1）。不调用模型，只读本地 parquet / 旧题池。

产出：
  data/formal/formal_pool.jsonl     正式集（MathVista 约 290 + MMRB2 1-4 图约 257）
  data/formal/dev_uids.json         开发集与已看过的 uid、图片哈希（排除依据）
  data/formal/swap_map.json         换图对照的供体映射（固定种子）
  data/formal/images/, gray/        原图与同尺寸灰图
  data/formal/smoke_multiimage.jsonl 3 道 5 图以上、不进正式集的多图冒烟题
  data/formal/pool_stats.json       构成统计
"""

import collections
import glob
import hashlib
import io
import json
import os
import random
import re
import sys

import pyarrow.parquet as pq
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (  # noqa: E402
    BASE, DATA_DIR, DEV_UIDS_PATH, GRAY_DIR, IMG_DIR, POOL_PATH, SEED, SMOKE_MULTI_PATH,
    SWAP_MAP_PATH, answers_match, dump_json, extract_final_answer, parse_mc_options, read_jsonl, write_jsonl,
)

MMRB2_GLOB = "/Users/junexue/Mllm-as-a-judge/MMRB2/reasoning/*.parquet"
OLD_POOL = os.path.join(BASE, "data", "case_pool.jsonl")
MAX_IMAGES_FORMAL = 4


def sha1_bytes(b: bytes) -> str:
    return hashlib.sha1(b).hexdigest()


def sha1_file(p: str) -> str:
    with open(p, "rb") as f:
        return sha1_bytes(f.read())


def save_image(img_bytes: bytes, name: str):
    os.makedirs(IMG_DIR, exist_ok=True)
    im = Image.open(io.BytesIO(img_bytes))
    im.load()
    if im.mode not in ("RGB", "L"):
        im = im.convert("RGB")
    path = os.path.join(IMG_DIR, name + ".png")
    if not os.path.exists(path):
        im.save(path)
    return path, im.size[0], im.size[1]


def make_gray(src_path: str, name: str) -> str:
    os.makedirs(GRAY_DIR, exist_ok=True)
    out = os.path.join(GRAY_DIR, name + ".png")
    if not os.path.exists(out):
        w, h = Image.open(src_path).size
        Image.new("RGB", (w, h), (128, 128, 128)).save(out)
    return out


# ----------------------------------------------------------------------------
# 1. 已看过的题（开发集 + results 里出现过的）与它们的图
# ----------------------------------------------------------------------------


def collect_seen():
    seen = set()
    for x in read_jsonl(os.path.join(BASE, "data", "case_pool_hard.jsonl")):
        seen.add(x["uid"])
    for f in glob.glob(os.path.join(BASE, "results", "*.jsonl")):
        for x in read_jsonl(f):
            if x.get("uid"):
                seen.add(x["uid"])
    old = {x["uid"]: x for x in read_jsonl(OLD_POOL)}
    seen_img = set()
    for u in seen:
        if u in old and os.path.exists(old[u]["image_path"]):
            seen_img.add(sha1_file(old[u]["image_path"]))
    trial_pairs = set()
    tp = os.path.join(BASE, "results", "trial_small.json")
    if os.path.exists(tp):
        trial = json.load(open(tp, encoding="utf-8"))
        trial_pairs = {s["pair_id"] for s in trial.get("samples", [])}
    return seen, seen_img, trial_pairs, old


# ----------------------------------------------------------------------------
# 2. MathVista（沿用旧题池，排除已看过）
# ----------------------------------------------------------------------------


def build_mathvista(seen, seen_img, old):
    items, dropped = [], collections.Counter()
    for u, x in old.items():
        if x["benchmark"] != "mrb_mathvista":
            continue
        if u in seen:
            dropped["seen_uid"] += 1
            continue
        ih = sha1_file(x["image_path"])
        if ih in seen_img:
            dropped["shares_image_with_dev"] += 1
            continue
        with open(x["image_path"], "rb") as f:
            p, w, h = save_image(f.read(), u + "_0")
        r_txt = x.get("orig_rejected_response") or ""
        r_ans = extract_final_answer(r_txt, x["prompt_text"], x["answer_type"], x.get("options_map")) if r_txt else None
        r_ok = bool(r_txt) and "<image_" not in r_txt and r_ans is not None and not answers_match(r_ans, x["gt_answer"], x["answer_type"])
        items.append({
            "uid": u, "benchmark": "mrb_mathvista", "sub_source": "mathvista", "sub_task": x["sub_task"],
            "orig_id": x["orig_id"], "prompt_text": x["prompt_text"], "answer_type": x["answer_type"],
            "options_map": x.get("options_map") or {}, "gt_answer": x["gt_answer"],
            "gt_note": "MRB 被选中回答的抽取答案，非 MathVista 官方答案",
            "gold_response": x["gold_response"], "gold_model": x.get("gold_model"),
            "other_wrong_response": r_txt if r_ok else None, "other_wrong_answer": r_ans if r_ok else None,
            "other_wrong_model": "mrb_rejected" if r_ok else None,
            "image_paths": [p], "image_sha1": [ih], "image_sizes": [[w, h]], "n_images": 1,
            "seen_in_trial_judge": False,
        })
    return items, dropped


# ----------------------------------------------------------------------------
# 3. MMRB2 reasoning（1-4 图，金标纯文本且答案正确）
# ----------------------------------------------------------------------------


def side(r, s):
    o = "b" if s == "a" else "a"
    return {
        "txt": r[f"response_{s}_text"] or "", "imgs": r[f"response_{s}_images"] or [], "model": r[f"response_{s}_model"],
        "o_txt": r[f"response_{o}_text"] or "", "o_imgs": r[f"response_{o}_images"] or [], "o_model": r[f"response_{o}_model"],
    }


def build_mmrb2(seen, seen_img, trial_pairs):
    rows = []
    for f in sorted(glob.glob(MMRB2_GLOB)):
        rows += pq.read_table(f).to_pylist()
    by_q = collections.defaultdict(list)
    for r in rows:
        meta = json.loads(r["prompt_metadata"])
        by_q[(r["prompt_source"], str(meta.get("id")))].append((r, meta))

    items, smoke_cands, dropped = [], [], collections.Counter()
    for (src, qid), lst in sorted(by_q.items()):
        r0, meta0 = lst[0]
        n_img = len(r0["prompt_images"] or [])
        uid = re.sub(r"[^a-zA-Z0-9_-]", "_", f"mmrb2_{src}_{qid}")
        gt = str(meta0.get("answer", meta0.get("gt_answer", ""))).strip(" ()*.").upper()
        opts = parse_mc_options(r0["prompt_text"])
        if not opts and isinstance(meta0.get("choices"), list):
            opts = {chr(65 + i): str(c) for i, c in enumerate(meta0["choices"])}

        cands = []
        for r, meta in lst:
            s = side(r, r["chosen"])
            if s["imgs"] or re.search(r"cropped image|<image_", s["txt"], re.I):
                continue
            g_ans = extract_final_answer(s["txt"], r["prompt_text"], "mc", opts)
            if not answers_match(g_ans, gt, "mc"):
                continue
            ann = json.loads(r["human_annotations"])
            ratings = (ann["response_a_ratings"] if r["chosen"] == "a" else ann["response_b_ratings"]) or []
            key = (ratings.count("A"), 1 if not s["o_imgs"] else 0, -abs(len(s["txt"]) - 600))
            cands.append((key, r["pair_id"], r, s, ratings))
        if not cands:
            dropped["no_valid_text_gold"] += 1
            continue
        cands.sort(key=lambda c: (c[0], c[1]), reverse=True)
        _, gold_pair, rg, sg, ratings = cands[0]

        if n_img > MAX_IMAGES_FORMAL:
            smoke_cands.append((n_img, uid, rg, sg, opts, gt, src, meta0))
            dropped["more_than_4_images"] += 1
            continue
        if uid in seen:
            dropped["seen_uid"] += 1
            continue
        img_bytes = [im["bytes"] for im in (rg["prompt_images"] or [])]
        hashes = [sha1_bytes(b) for b in img_bytes]
        if any(h in seen_img for h in hashes):
            dropped["shares_image_with_dev"] += 1
            continue

        # 他人错答 R：优先金标所在原始对的落选侧，再按 pair_id 在同题其他对里找
        def r_ok(txt, imgs):
            if imgs or not txt or "<image_" in txt:
                return None
            a = extract_final_answer(txt, rg["prompt_text"], "mc", opts)
            return a if (a is not None and not answers_match(a, gt, "mc")) else None

        r_txt = r_ans = r_model = r_pair = None
        a = r_ok(sg["o_txt"], sg["o_imgs"])
        if a is not None:
            r_txt, r_ans, r_model, r_pair = sg["o_txt"], a, sg["o_model"], gold_pair
        else:
            for r, _ in sorted(lst, key=lambda t: t[0]["pair_id"]):
                for sd in ("a", "b"):
                    s2 = side(r, sd)
                    a = r_ok(s2["txt"], s2["imgs"])
                    if a is not None and s2["txt"] != sg["txt"]:
                        r_txt, r_ans, r_model, r_pair = s2["txt"], a, s2["model"], r["pair_id"]
                        break
                if r_txt:
                    break

        paths, sizes = [], []
        for k, b in enumerate(img_bytes):
            p, w, h = save_image(b, f"{uid}_{k}")
            paths.append(p)
            sizes.append([w, h])
        items.append({
            "uid": uid, "benchmark": "mmrb2_reasoning", "sub_source": src,
            "sub_task": meta0.get("sub_task") or meta0.get("category") or meta0.get("task_type") or meta0.get("tag") or src,
            "orig_id": gold_pair, "prompt_text": rg["prompt_text"], "answer_type": "mc", "options_map": opts,
            "gt_answer": gt, "gt_note": "MMRB2 prompt_metadata 标准答案",
            "gold_response": sg["txt"], "gold_model": sg["model"], "gold_ratings": ratings,
            "other_wrong_response": r_txt, "other_wrong_answer": r_ans, "other_wrong_model": r_model, "other_wrong_pair": r_pair,
            "image_paths": paths, "image_sha1": hashes, "image_sizes": sizes, "n_images": len(paths),
            "seen_in_trial_judge": any(r["pair_id"] in trial_pairs for r, _ in lst),
        })

    # 多图冒烟题：图数最多的 3 道（不进正式集）
    smoke = []
    for n_img, uid, rg, sg, opts, gt, src, meta0 in sorted(smoke_cands, key=lambda t: -t[0])[:3]:
        paths = [save_image(im["bytes"], f"smoke_{uid}_{k}")[0] for k, im in enumerate(rg["prompt_images"] or [])]
        smoke.append({
            "uid": "smoke_" + uid, "benchmark": "mmrb2_reasoning", "sub_source": src, "prompt_text": rg["prompt_text"],
            "answer_type": "mc", "options_map": opts, "gt_answer": gt, "gold_response": sg["txt"],
            "image_paths": paths, "n_images": len(paths),
        })
    return items, smoke, dropped


# ----------------------------------------------------------------------------
# 4. 灰图与换图映射
# ----------------------------------------------------------------------------


def build_gray(items):
    for it in items:
        it["gray_paths"] = [make_gray(p, f"{it['uid']}_{k}") for k, p in enumerate(it["image_paths"])]


def build_swap_map(items):
    """按 (benchmark, sub_source, 图数) 分组；组内固定种子打乱后循环错位一位（保证不换成自己）。
    组内不足 2 题的放宽到 (benchmark, 图数)，再放宽到 (图数)。"""
    rng = random.Random(SEED)
    mapping, level = {}, {}
    # 第一层：同来源同图数，组内循环错位（每题恰好当一次供体）
    groups = collections.defaultdict(list)
    for x in items:
        groups[(x["benchmark"], x["sub_source"], x["n_images"])].append(x["uid"])
    pending = []
    for k in sorted(groups):
        uids = sorted(groups[k])
        if len(uids) < 2:
            pending += uids
            continue
        rng.shuffle(uids)
        for i, u in enumerate(uids):
            mapping[u] = uids[(i + 1) % len(uids)]
            level[u] = "same_source"
    # 放宽层：从更宽分组的全部题目里（排除自己）按种子选一个供体
    by_uid = {x["uid"]: x for x in items}
    for u in sorted(pending):
        x = by_uid[u]
        for keyfn, tag in (
            (lambda y: (y["benchmark"], y["n_images"]), "same_benchmark"),
            (lambda y: (y["n_images"],), "same_n_images"),
        ):
            cands = sorted(y["uid"] for y in items if keyfn(y) == keyfn(x) and y["uid"] != u)
            if cands:
                mapping[u] = rng.choice(cands)
                level[u] = tag
                break
        else:
            mapping[u] = None
            level[u] = "no_donor"
    return {"seed": SEED, "map": mapping, "level": level}


def main():
    seen, seen_img, trial_pairs, old = collect_seen()
    mv, d_mv = build_mathvista(seen, seen_img, old)
    mm, smoke, d_mm = build_mmrb2(seen, seen_img, trial_pairs)
    items = sorted(mv + mm, key=lambda x: x["uid"])
    assert not (set(x["uid"] for x in items) & seen), "正式集混入了已看过的题"
    build_gray(items)
    swap = build_swap_map(items)
    for it in items:
        d = swap["map"][it["uid"]]
        it["swap_donor"] = d

    write_jsonl(POOL_PATH, items)
    write_jsonl(SMOKE_MULTI_PATH, smoke)
    dump_json(SWAP_MAP_PATH, swap)
    dump_json(DEV_UIDS_PATH, {"seen_uids": sorted(seen), "seen_image_sha1": sorted(seen_img), "trial_judge_pairs": sorted(trial_pairs)})

    stats = {
        "n_formal": len(items),
        "by_source": dict(collections.Counter(f"{x['benchmark']}::{x['sub_source']}" for x in items)),
        "by_n_images": dict(collections.Counter(x["n_images"] for x in items)),
        "with_other_wrong_R": dict(collections.Counter(f"{x['benchmark']}::{bool(x['other_wrong_response'])}" for x in items)),
        "seen_in_trial_judge": sum(x["seen_in_trial_judge"] for x in items),
        "swap_level": dict(collections.Counter(swap["level"].values())),
        "dropped_mathvista": dict(d_mv),
        "dropped_mmrb2": dict(d_mm),
        "n_seen_uids_excluded": len(seen),
        "smoke_multiimage": [(s["uid"], s["n_images"]) for s in smoke],
    }
    dump_json(os.path.join(DATA_DIR, "pool_stats.json"), stats)
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
