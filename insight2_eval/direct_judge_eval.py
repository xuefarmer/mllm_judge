#!/usr/bin/env python3
"""Direct pairwise judge baseline for the four judge benchmarks (v0).

Supported benchmarks:
  vlrb        VL-RewardBench (single image, binary human_ranking)
  mllm_pair   MLLM-as-a-Judge pair (single image; A/B/C/None)
  mllm_score  MLLM-as-a-Judge score (1-5)
  mllm_batch  MLLM-as-a-Judge batch (ranking labels A-D)
  mmrb2       MMRB2 edit/interleaved/reasoning/t2i (multi-image)
  multicrit   Multi-Crit open_ended/reasoning (criterion-aware)

Modes:
  think    normal Qwen3-VL-Thinking generation
  nothink  close the <think> block before generation (same weights)

This script is only the direct judge baseline; no I1/I2 signals yet.
"""
import argparse
import copy
import gc
import glob
import io
import json
import math
import os
import random
import re
import time
import zipfile
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "garbage_collection_threshold:0.8")

from PIL import Image

SYSTEM_PROMPT = (
    "You are a careful multimodal judge. Compare two candidate responses to "
    "the user's question, using the image. Decide which response is better. "
    "You may reason first. End with exactly one line: Answer: A or Answer: B."
)
SYSTEM_PROMPT_SCORE = (
    "You are a careful multimodal judge. Score the candidate response to the "
    "user's question on a 1-5 scale, using the image. You may reason first. "
    "End with exactly one line: Answer: N."
)
SYSTEM_PROMPT_BATCH = (
    "You are a careful multimodal judge. Rank all candidate responses to the "
    "user's question from best to worst, using the image. You may reason "
    "first. End with exactly one line: Answer: <labels separated by spaces>."
)
SYSTEM_PROMPT_I2 = (
    "You are a careful multimodal judge. Compare the ORIGINAL candidate "
    "responses using the question, image, and their Toulmin analyses "
    "(D/W/C plus Qualifier/Rebuttal/Backing). The Toulmin analyses are "
    "auxiliary evidence; the original responses are authoritative. You may "
    "reason first. End with exactly one line: Answer: A or Answer: B."
)
I2_JUDGE_GUIDANCE = (
    " Reason briefly about the decisive difference between the responses; "
    "do not restate the analyses, and do not discuss the task of judging."
)

DATA_ROOT = Path("/media/data6/xuejj/mllm_as_a_judge/data")

TOULMIN_SYSTEM = (
    "You fill the last three Toulmin fields for ONE judging step. Given D "
    "(question/context), W (the warrant/reasoning), and C (the verdict), "
    "output one JSON object with qualifier (certain/approximate/possible/"
    "unsupported), rebuttal (a failing condition or empty), and backing "
    "(what support W needs or what is missing). Do not solve the original "
    "problem. Output exactly one JSON object on one line."
)


TOULMIN_TRIPLE_SYSTEM = (
    "You extract at most 3 MOST IMPORTANT logical Toulmin triples from ONE "
    "candidate response.\n"
    "A triple is one complete inference move, NOT a sentence split into "
    "grammar pieces:\n"
    "- D: the premise/observation the move relies on, as a complete "
    "proposition.\n"
    "- W: the rule, relation, or operation that links D to C. It must be a "
    "complete rule/relation, not a single verb, pronoun, or ellipsis. If the "
    "response states only a description/claim with no explicit warrant, set "
    "W to an empty string.\n"
    "- C: the conclusion/claim of the move, as a complete proposition.\n"
    "HARD RULES:\n"
    "1. Never output fragments such as 'captures', 'describes', 'depicts', "
    "'notes', 'identifies', '...', '.', 'This image', 'the scene', "
    "'in the hall', 'the table', 'in the room'.\n"
    "2. Do not split one descriptive sentence into D/W/C by grammar. Keep "
    "the candidate's actual wording and errors; do not solve or judge.\n"
    "3. For a purely descriptive response with no explicit reasoning, emit "
    "ONE triple: D = the observable facts, W = '', C = the main claim. Do "
    "not split it into several fragments.\n"
    "4. Select at most 3 moves most important for the final answer; do not "
    "extract every sentence.\n"
    "Return ONLY JSON: "
    '{"triples":[{"D":"...","W":"...","C":"..."}]}'
)

TOULMIN_FILL_SYSTEM = (
    "You fill the last three Toulmin fields for each triple. For each unit "
    "return D, W, C unchanged plus:\n"
    "- Qualifier: certain if W alone entails C; approximate if W supports C "
    "with a routine assumption; possible if plausible but a required "
    "condition is unstated; unsupported if W is the wrong rule/operation.\n"
    "- Rebuttal: one concrete failing condition/exception, or empty.\n"
    "- Backing: what support W needs or what is missing, or empty.\n"
    "Do not solve the original problem. Return ONLY JSON: "
    '{"units":[{"D":"...","W":"...","C":"...","Qualifier":"...",'
    '"Rebuttal":"...","Backing":"..."}]}'
)


TOULMIN_FILL_INDEX_SYSTEM = (
    "You fill the last three Toulmin fields for each numbered triple given in the "
    "user message. Do NOT repeat D, W or C. Emit exactly one object per triple, "
    "in the same order, with its 1-based index.\n"
    "- Q (Qualifier): certain if W alone entails C; approximate if W supports C "
    "with a routine assumption; possible if plausible but a required condition "
    "is unstated; unsupported if W is the wrong rule/operation; empty if unclear.\n"
    "- R (Rebuttal): one concrete failing condition or exception, or empty.\n"
    "- B (Backing): what support W needs or what is missing, or empty.\n"
    "R and B may both be nonempty. Do not solve the original problem. "
    "Return ONLY JSON: {\"fields\":[{\"i\":1,\"Q\":\"...\",\"R\":\"...\",\"B\":\"...\"}]}"
)
TOULMIN_NO_VISUAL_RULE = (
    " Do not introduce new visual facts, do not assert what the image shows, "
    "and do not state which candidate is better. R and B must describe the "
    "inference's conditions or missing support, not add a verdict."
)

# Recommended: think_i2_fillindex. The other modes are paired ablations.
I2_MODES = {
    "think_i2": {},
    "think_i2_compact": {"compact": True},
    "think_i2_fillindex": {"fill_index": True},
    "think_i2_guided": {"guided": True},
    "think_i2_best": {"fill_index": True, "guided": True},
    "i2_toulmin_struct": {"fill_index": True, "no_visual_fill": True, "material": "full"},
    "i2_flat_ctrl": {"fill_index": True, "no_visual_fill": True, "material": "flat"},
    "i2_shuffled_ctrl": {"fill_index": True, "no_visual_fill": True, "material": "shuffled"},
}


TOULMIN_COMPACT_FIELDS = {
    "D": "D", "W": "W", "C": "C", "Q": "Qualifier", "R": "Rebuttal", "B": "Backing",
}
TOULMIN_COMPACT_LEGEND = (
    " Toulmin units use D (data), W (warrant), C (claim), Q (qualifier), "
    "R (rebuttal), and B (backing). Omitted fields are empty."
)


def parse_json_object(text):
    if not text:
        return None
    text = text.split("</think>")[-1] if "</think>" in text else text
    dec = json.JSONDecoder()
    objs = []
    for m in re.finditer(r"\{", text):
        try:
            obj, _ = dec.raw_decode(text[m.start():])
        except Exception:  # noqa: BLE001
            continue
        if isinstance(obj, dict):
            objs.append(obj)
    for key in ("triples", "units"):
        for obj in objs:
            if key in obj:
                return obj
    if not objs:
        return None
    return max(objs, key=lambda o: len(json.dumps(o)))


def _field(x, *names):
    for n in names:
        if n in x:
            return str(x[n]).strip()
    lower = {str(k).lower(): v for k, v in x.items()}
    for n in names:
        if n.lower() in lower:
            return str(lower[n.lower()]).strip()
    return ""


_BAD_FRAGMENTS = {
    "...", ".", "captures", "describes", "depicts", "notes",
    "identifies", "this image", "the scene", "in the hall",
    "the table", "in the room", "is present", "are around",
    "are furnished",
}


def _bad_text(s):
    return (not s) or s.strip().lower() in _BAD_FRAGMENTS or len(s.strip()) < 4


def normalize_triple(x):
    if not isinstance(x, dict):
        return None
    d = _field(x, "D", "d", "data")
    w = _field(x, "W", "w", "warrant")
    c = _field(x, "C", "c", "claim")
    if len(c.strip()) < 12 or c.strip().lower() in _BAD_FRAGMENTS:
        return None
    if _bad_text(d):
        return None
    if w and (w.strip().lower() in _BAD_FRAGMENTS
              or w.strip() in ("...", ".")):
        w = ""
    return {"D": d[:300], "W": w[:300], "C": c[:300]}


def normalize_unit(x):
    if not isinstance(x, dict):
        return None
    d = _field(x, "D", "d", "data")
    w = _field(x, "W", "w", "warrant")
    c = _field(x, "C", "c", "claim")
    if not c:
        return None
    q = _field(x, "Qualifier", "qualifier").lower()
    if q not in ("certain", "approximate", "possible", "unsupported"):
        q = ""
    return {
        "D": d[:300], "W": w[:300], "C": c[:300],
        "Qualifier": q,
        "Rebuttal": _field(x, "Rebuttal", "rebuttal")[:150],
        "Backing": _field(x, "Backing", "backing")[:150],
    }


def parse_index_fields(text, triples):
    obj = parse_json_object(text)
    rows = obj.get("fields") if isinstance(obj, dict) else None
    if not isinstance(rows, list) or len(rows) != len(triples):
        return None, "invalid_fields"
    out = []
    for i, (x, t) in enumerate(zip(rows, triples), 1):
        if not isinstance(x, dict) or x.get("i") != i:
            return None, "invalid_index"
        if any(not isinstance(x.get(k, ""), str) for k in ("Q", "R", "B")):
            return None, "invalid_fields"
        q = x.get("Q", "").strip().lower()
        out.append({"D": t["D"], "W": t["W"], "C": t["C"],
                    "Qualifier": q if q in ("certain", "approximate", "possible", "unsupported") else "",
                    "Rebuttal": " ".join(x.get("R", "").split())[:150],
                    "Backing": " ".join(x.get("B", "").split())[:150]})
    return out, "ok"


def format_compact_units(units):
    packed = [{short: unit[full] for short, full in TOULMIN_COMPACT_FIELDS.items()
               if unit.get(full, "") != ""} for unit in units]
    return json.dumps(packed, ensure_ascii=False, separators=(",", ":"))


UNIT_FIELD_ORDER = ("D", "W", "C", "Qualifier", "Rebuttal", "Backing")
NEUTRAL_PADDING = (
    "The original responses are authoritative. Auxiliary notes are supplied for "
    "context only, and neither note decides which response is better. "
)


def format_flat_units(units):
    lines = [" | ".join(unit[k] for k in UNIT_FIELD_ORDER if unit.get(k))
             for unit in units]
    return "\n".join(lines) if lines else "(no Toulmin units)"


def format_shuffled_units(units, seed):
    pool = [unit[k] for unit in units for k in UNIT_FIELD_ORDER if unit.get(k)]
    if len(pool) < 2:
        return format_units(units)
    rng = random.Random(seed)
    shuffled = pool[:]
    rng.shuffle(shuffled)
    if len(pool) > 2 and shuffled == pool:
        shuffled = shuffled[1:] + shuffled[:1]
    it = iter(shuffled)
    replica = [{k: (next(it) if unit.get(k) else "") for k in UNIT_FIELD_ORDER}
               for unit in units]
    return format_units(replica)


def pad_to_text_tokens(text, target, tokenizer):
    count = lambda s: len(tokenizer.encode(s, add_special_tokens=False))
    if count(text) >= target:
        return text
    words = (NEUTRAL_PADDING * 12).split()
    extra = []
    while words and count(text + "\n" + " ".join(extra)) < target:
        extra.append(words.pop(0))
    return text + ("\n" + " ".join(extra) if extra else "")


def format_units(units):
    lines = []
    for i, u in enumerate(units, 1):
        lines.append(
            "%d) D: %s | W: %s | C: %s | Qualifier: %s | Rebuttal: %s | "
            "Backing: %s" % (
                i, u.get("D", ""), u.get("W", ""), u.get("C", ""),
                u.get("Qualifier", ""), u.get("Rebuttal", ""),
                u.get("Backing", "")))
    return "\n".join(lines) if lines else "(no Toulmin units)"


def parse_json_fields(text):
    if not text:
        return {}
    text = text.split("</think>")[-1] if "</think>" in text else text
    for m in reversed(list(re.finditer(r"\{[^{}]*\}", text, re.S))):
        try:
            d = json.loads(m.group(0))
        except Exception:  # noqa: BLE001
            continue
        if any(k in d for k in ("qualifier", "rebuttal", "backing")):
            return {k: str(d.get(k, "")).strip() for k in
                    ("qualifier", "rebuttal", "backing")}
    return {}


def find_subsequence(seq, sub):
    if not sub or len(sub) > len(seq):
        return []
    for i in range(len(seq) - len(sub) + 1):
        if seq[i:i + len(sub)] == sub:
            return list(range(i, i + len(sub)))
    return []


def locate_question_positions(input_ids, question, tokenizer):
    variants = [question, " " + question, question.strip(),
                question.rstrip("?.! ")]
    for q in variants:
        try:
            sub = tokenizer(q, add_special_tokens=False)["input_ids"]
        except Exception:  # noqa: BLE001
            continue
        if not sub:
            continue
        for skip in (0, 1):
            base = sub[skip:]
            for cut in range(0, min(4, max(0, len(base) - 1)) + 1):
                part = base[:len(base) - cut] if cut else base
                if len(part) < 2:
                    continue
                pos = find_subsequence(input_ids, part)
                if pos:
                    return pos
    return []


class AttnCapture:
    def __init__(self, model, layer_idx):
        m = getattr(model, "model", model)
        lm = getattr(m, "language_model", m)
        layers = lm.layers
        if layer_idx < 0 or layer_idx >= len(layers):
            layer_idx = len(layers) // 2
        self.module = layers[layer_idx].self_attn
        self.orig = self.module.forward
        self.enabled = False
        self.weights = None
        outer = self

        def wrapped(*args, **kwargs):
            out = outer.orig(*args, **kwargs)
            if outer.enabled and isinstance(out, tuple) and len(out) > 1:
                outer.weights = out[1].detach()
            return out

        self.module.forward = wrapped


class MarginCapture:
    """LogitsProcessor that records top-2 margin per generated token.

    Avoids keeping the full [n_steps, vocab] scores tensor in memory.
    """
    def __init__(self):
        self.margins = []

    def __call__(self, input_ids, scores):
        import torch
        logp = torch.log_softmax(scores[0].float(), dim=-1)
        top2 = torch.topk(logp, 2).values
        self.margins.append(float((top2[0] - top2[1]).item()))
        return scores


def compute_i1_signals(model, tokenizer, inputs, capture, question,
                       gen_ids, scores, threshold_conf, threshold_vis,
                       calibration=None):
    input_ids = inputs["input_ids"][0].tolist()
    img_tid = tokenizer.convert_tokens_to_ids("<|image_pad|>")
    img_idx = [i for i, t in enumerate(input_ids) if t == img_tid]
    q_idx = locate_question_positions(input_ids, question, tokenizer)
    if not q_idx:
        q_idx = [i for i, t in enumerate(input_ids) if t != img_tid]
    out = {"n_q": len(q_idx), "n_img": len(img_idx),
           "top2_margin": None, "prefill_selectivity": None,
           "prefill_match": None, "prefill_image_share": None,
           "conf_norm": None, "vis_norm": None,
           "unified_score": None, "z_conf": None, "z_vis": None,
           "unified_score_z": None, "gate": None}
    if scores is not None and len(gen_ids):
        cand = set()
        for tok in (" A", "A", " B", "B", " 1", " 2", " 3", " 4", " 5",
                    "1", "2", "3", "4", "5", " C", "C", " D", "D"):
            ids = tokenizer.encode(tok, add_special_tokens=False)
            if len(ids) == 1:
                cand.add(ids[0])
        pos = None
        for t in range(len(gen_ids) - 1, -1, -1):
            if gen_ids[t] in cand:
                pos = t
                break
        if pos is None:
            pos = len(scores) - 1
        if 0 <= pos < len(scores):
            out["top2_margin"] = float(scores[pos])
    if img_idx and q_idx:
        import torch
        module = capture.module
        orig_cfg = module.config
        eager_cfg = copy.copy(orig_cfg)
        eager_cfg._attn_implementation = "eager"
        module.config = eager_cfg
        capture.weights = None
        capture.enabled = True
        try:
            with torch.no_grad():
                model(**inputs, use_cache=False)
        finally:
            capture.enabled = False
            module.config = orig_cfg
        a = capture.weights
        if a is not None:
            a0 = a[0].float()
            sel = a0[:, q_idx, :][:, :, img_idx]
            k = max(1, int(round(0.05 * sel.shape[-1])))
            top = torch.topk(sel, k, dim=-1).values
            match = float(top.mean().item())
            all_q = a0[:, q_idx, :]
            share = float((sel.sum() / (all_q.sum() + 1e-12)).item())
            sel_score = match * len(img_idx) / (share + 1e-12)
            out.update({
                "prefill_match": match,
                "prefill_image_share": share,
                "prefill_selectivity": sel_score,
            })
    if out["top2_margin"] is not None:
        out["conf_norm"] = math.tanh(
            max(0.0, out["top2_margin"]) / 2.0)
    if out["prefill_selectivity"] is not None \
            and out["prefill_selectivity"] > 0:
        out["vis_norm"] = max(
            0.0, 1.0 - 1.0 / out["prefill_selectivity"])
    if out["conf_norm"] is not None and out["vis_norm"] is not None:
        out["unified_score"] = out["conf_norm"] * out["vis_norm"]
    if (calibration and out["top2_margin"] is not None
            and out["prefill_selectivity"] is not None
            and out["prefill_selectivity"] > 0):
        zc = ((out["top2_margin"] - calibration["conf_mean"])
              / calibration["conf_std"])
        zv = ((math.log(out["prefill_selectivity"])
               - calibration["log_vis_mean"])
              / calibration["log_vis_std"])
        out["z_conf"] = zc
        out["z_vis"] = zv
        out["unified_score_z"] = zc + zv
        thr = calibration.get("threshold")
        if thr is not None:
            out["gate"] = bool(out["unified_score_z"] >= thr)
    return out


def _as_list(v):
    if v is None:
        return []
    if isinstance(v, (list, tuple)):
        return list(v)
    try:
        return list(v)
    except TypeError:
        return [v]


def _image_bytes(obj):
    if isinstance(obj, dict):
        return obj.get("bytes", obj)
    return obj


def _interleave_content(text, images):
    """Turn '<image_i>' placeholders into Qwen3-VL content items."""
    content = []
    used = set()
    for part in re.split(r"(<image_\d+>)", str(text or "")):
        m = re.match(r"<image_(\d+)>", part)
        if m:
            i = int(m.group(1))
            if i < len(images):
                content.append({"type": "image",
                                "image": _image_bytes(images[i])})
                used.add(i)
            else:
                content.append({"type": "text", "text": part})
        elif part:
            content.append({"type": "text", "text": part})
    for i, img in enumerate(images):
        if i not in used:
            content.append({"type": "text",
                            "text": "\n[image_%d]\n" % i})
            content.append({"type": "image",
                            "image": _image_bytes(img)})
    return content


def load_items(benchmark, limit=0, offset=0, wanted=None):
    if benchmark == "vlrb":
        import pandas as pd
        p = DATA_ROOT / "VL-RewardBench/data/test-00000-of-00001.parquet"
        df = pd.read_parquet(p)
        rows = []
        for row_idx, (_, r) in enumerate(df.iterrows()):
            iid = "vlrb:%s:%d" % (r["id"], row_idx)
            if wanted is not None and iid not in wanted:
                continue
            rank = list(r["human_ranking"])
            if len(rank) >= 2 and int(rank[0]) < int(rank[1]):
                gold = "A"
            elif len(rank) >= 2:
                gold = "B"
            else:
                gold = None
            resps = list(r["response"])
            img_bytes = r["image"]["bytes"]
            rows.append({
                "item_id": iid,
                "benchmark": "vlrb",
                "image_obj": img_bytes,
                "question": str(r["query"]),
                "resp_a": str(resps[0]) if len(resps) > 0 else "",
                "resp_b": str(resps[1]) if len(resps) > 1 else "",
                "gold": gold,
                "gold_raw": gold,
                "criterion": None,
            })
    elif benchmark == "mllm_pair":
        p = DATA_ROOT / "MLLM-as-a-Judge/Benchmark/pair.jsonl"
        rows = []
        for line_idx, line in enumerate(open(p, encoding="utf-8")):
            if not line.strip():
                continue
            r = json.loads(line)
            iid = "mllm_pair:%s:%d" % (r.get("pair_id", r["id"]), line_idx)
            if wanted is not None and iid not in wanted:
                continue
            raw = r.get("human_answer")
            raw_s = None if raw is None else str(raw).strip().upper()
            gold = raw_s if raw_s in ("A", "B") else None
            rows.append({
                "item_id": iid,
                "benchmark": "mllm_pair",
                "image_obj": str(DATA_ROOT / "MLLM-as-a-Judge/image"
                                  / r["image_path"]),
                "question": str(r.get("instruction", "")),
                "resp_a": str((r.get("answer1") or {}).get("answer", "")),
                "resp_b": str((r.get("answer2") or {}).get("answer", "")),
                "gold": gold,
                "gold_raw": raw_s,
                "criterion": None,
            })
    elif benchmark == "multicrit":
        zpath = DATA_ROOT / "Multi-Crit/files/images.zip"
        rows = []
        with zipfile.ZipFile(zpath) as zf:
            for split, fn in (
                ("open_ended", "multi-crit-openEnded-flatten.jsonl"),
                ("reasoning", "multi-crit-reasoning-flatten.jsonl"),
            ):
                p = DATA_ROOT / "Multi-Crit/files" / fn
                for line in open(p, encoding="utf-8"):
                    if not line.strip():
                        continue
                    r = json.loads(line)
                    iid = "multicrit:%s:%s" % (split, r["question_id"])
                    if wanted is not None and iid not in wanted:
                        continue
                    pref = str(r.get("preference", "")).lower()
                    gold = "A" if pref.endswith("model_a") else (
                        "B" if pref.endswith("model_b") else None)
                    rows.append({
                        "item_id": iid,
                        "benchmark": "multicrit",
                        "image_obj": zf.read(r["image_path"]),
                        "question": str(r.get("question", "")),
                        "resp_a": str(r.get("pred_a", "")),
                        "resp_b": str(r.get("pred_b", "")),
                        "gold": gold,
                        "gold_raw": pref,
                        "criterion": r.get("criterion"),
                    })
    elif benchmark == "mmrb2":
        import pandas as pd
        rows = []
        for cfg in ("edit", "interleaved", "reasoning", "t2i"):
            for fp in sorted(glob.glob(str(
                    DATA_ROOT / "MMRB2" / cfg / "test-*.parquet"))):
                df = pd.read_parquet(fp)
                for _, r in df.iterrows():
                    iid = "mmrb2:%s:%s" % (cfg, r["pair_id"])
                    if wanted is not None and iid not in wanted:
                        continue
                    chosen = str(r.get("chosen", "")).lower()
                    gold = "A" if chosen == "a" else (
                        "B" if chosen == "b" else None)
                    p_imgs = _as_list(r.get("prompt_images"))
                    a_imgs = _as_list(r.get("response_a_images"))
                    b_imgs = _as_list(r.get("response_b_images"))
                    content = [{"type": "text",
                                "text": "Question/Instruction:\n"}]
                    content += _interleave_content(
                        r.get("prompt_text", ""), p_imgs)
                    content.append({"type": "text",
                                    "text": "\n\nResponse A:\n"})
                    content += _interleave_content(
                        r.get("response_a_text", ""), a_imgs)
                    content.append({"type": "text",
                                    "text": "\n\nResponse B:\n"})
                    content += _interleave_content(
                        r.get("response_b_text", ""), b_imgs)
                    content.append({
                        "type": "text",
                        "text": "\n\nWhich response is better? "
                                "Answer with A or B."})
                    rows.append({
                        "item_id": iid,
                        "benchmark": "mmrb2",
                        "image_obj": None,
                        "user_content": content,
                        "question": str(r.get("prompt_text", "")),
                        "resp_a": str(r.get("response_a_text", "")),
                        "resp_b": str(r.get("response_b_text", "")),
                        "gold": gold,
                        "gold_raw": chosen,
                        "criterion": None,
                    })
    elif benchmark == "mllm_score":
        p = DATA_ROOT / "MLLM-as-a-Judge/Benchmark/score.jsonl"
        rows = []
        for line_idx, line in enumerate(open(p, encoding="utf-8")):
            if not line.strip():
                continue
            r = json.loads(line)
            iid = "mllm_score:%s:%d" % (
                r.get("score_id", r.get("id", line_idx)), line_idx)
            if wanted is not None and iid not in wanted:
                continue
            try:
                gold = int(r.get("human"))
            except Exception:  # noqa: BLE001
                gold = None
            rows.append({
                "item_id": iid,
                "benchmark": "mllm_score",
                "task": "score",
                "image_obj": str(DATA_ROOT / "MLLM-as-a-Judge/image"
                                  / r["image_path"]),
                "question": str(r.get("instruction", "")),
                "resp_a": str(r.get("answer", "")),
                "resp_b": "",
                "gold": gold,
                "gold_raw": r.get("human"),
                "criterion": None,
            })
    elif benchmark == "mllm_batch":
        p = DATA_ROOT / "MLLM-as-a-Judge/Benchmark/batch.jsonl"
        rows = []
        for line_idx, line in enumerate(open(p, encoding="utf-8")):
            if not line.strip():
                continue
            r = json.loads(line)
            iid = "mllm_batch:%s:%d" % (r.get("id", line_idx), line_idx)
            if wanted is not None and iid not in wanted:
                continue
            answers = r.get("answers") or []
            gold = str(r.get("human", "")).strip().upper() or None
            rows.append({
                "item_id": iid,
                "benchmark": "mllm_batch",
                "task": "batch",
                "image_obj": str(DATA_ROOT / "MLLM-as-a-Judge/image"
                                  / r["image_path"]),
                "question": str(r.get("instruction", "")),
                "answers": [
                    {"name": str(a.get("name", "")),
                     "answer": str(a.get("answer", ""))}
                    for a in answers],
                "resp_a": "",
                "resp_b": "",
                "gold": gold,
                "gold_raw": gold,
                "criterion": None,
            })
    else:
        raise SystemExit("unknown benchmark: %s" % benchmark)

    if offset:
        rows = rows[offset:]
    if limit:
        rows = rows[:limit]
    return rows


def load_image(obj):
    if isinstance(obj, (bytes, bytearray)):
        return Image.open(io.BytesIO(obj)).convert("RGB")
    return Image.open(str(obj)).convert("RGB")


def parse_choice(text):
    if not text:
        return None
    s = text.split("</think>")[-1] if "</think>" in text else text
    patterns = [
        r"Answer\s*[:\-]?\s*\**\s*([AB])\b",
        r"^\s*([AB])\s*$",
    ]
    for pat in patterns:
        ms = re.findall(pat, s, flags=re.I | re.M)
        if ms:
            return ms[-1].upper()
    return None


def parse_score(text):
    if not text:
        return None
    s = text.split("</think>")[-1] if "</think>" in text else text
    for pat in (
        r"Answer\s*[:\-]?\s*\**\s*([0-5])\b",
        r"^\s*([0-5])\s*$",
    ):
        ms = re.findall(pat, s, flags=re.I | re.M)
        if ms:
            return int(ms[-1])
    return None


def parse_ranking(text, n_answers):
    if not text:
        return None
    s = text.split("</think>")[-1] if "</think>" in text else text
    labels = [chr(65 + i) for i in range(n_answers)]
    cand = None
    ms = re.findall(
        r"Answer\s*[:\-]?\s*\**\s*([A-D](?:\s*[, ]\s*[A-D]){0,3})",
        s, flags=re.I)
    if ms:
        cand = ms[-1]
    else:
        lines = [x.strip() for x in s.splitlines() if x.strip()]
        for line in reversed(lines):
            if re.fullmatch(r"[A-D](?:\s*[, ]\s*[A-D]){1,3}", line, re.I):
                cand = line
                break
    if not cand:
        return None
    letters = re.findall(r"[A-D]", cand.upper())
    if len(letters) != n_answers:
        return None
    if sorted(letters) != labels:
        return None
    return "".join(letters)


def kendall_tau(pred, gold):
    n = len(gold)
    if n < 2 or not pred or len(pred) != n:
        return None
    gp = {c: i for i, c in enumerate(gold)}
    pp = {c: i for i, c in enumerate(pred)}
    con = dis = 0
    for i in range(n):
        for j in range(i + 1, n):
            a, b = gold[i], gold[j]
            if a not in pp or b not in pp:
                continue
            sg = 1 if gp[a] < gp[b] else -1
            sp = 1 if pp[a] < pp[b] else -1
            if sg == sp:
                con += 1
            else:
                dis += 1
    tot = con + dis
    return (con - dis) / tot if tot else None


def build_content(r, task, extra_text=""):
    if r.get("user_content"):
        content = []
        for part in r["user_content"]:
            if part.get("type") == "image":
                content.append({"type": "image",
                                "image": load_image(part["image"])})
            else:
                content.append(part)
        if extra_text:
            content.append({"type": "text", "text": extra_text})
        return content, SYSTEM_PROMPT
    image = load_image(r["image_obj"])
    crit = r.get("criterion")
    prefix = ("Criterion: %s\n\n" % crit) if crit else ""
    if task == "score":
        user_text = (
            "%sQuestion/Instruction:\n%s\n\n"
            "Response A:\n%s\n\n"
            "Score Response A from 1 (worst) to 5 (best). "
            "End with Answer: N.%s" % (
                prefix, r["question"], r["resp_a"], extra_text))
        system_prompt = SYSTEM_PROMPT_SCORE
    elif task == "batch":
        labels = [chr(65 + i) for i in range(len(r["answers"]))]
        body = "\n\n".join(
            "Response %s:\n%s" % (lab, a["answer"])
            for lab, a in zip(labels, r["answers"]))
        user_text = (
            "%sQuestion/Instruction:\n%s\n\n%s\n\n"
            "Rank these responses from best to worst. "
            "End with Answer: %s.%s" % (
                prefix, r["question"], body, " ".join(labels), extra_text))
        system_prompt = SYSTEM_PROMPT_BATCH
    else:
        user_text = (
            "%sQuestion/Instruction:\n%s\n\n"
            "Response A:\n%s\n\n"
            "Response B:\n%s\n\n"
            "Which response is better? Answer with A or B.%s" % (
                prefix, r["question"], r["resp_a"], r["resp_b"],
                extra_text))
        system_prompt = SYSTEM_PROMPT
    return [{"type": "image", "image": image},
            {"type": "text", "text": user_text}], system_prompt


def build_toulmin_content(r, text):
    if r.get("user_content"):
        content = []
        for part in r["user_content"]:
            if part.get("type") == "image":
                content.append({"type": "image",
                                "image": load_image(part["image"])})
        content.append({"type": "text", "text": text})
        return content
    image = load_image(r["image_obj"])
    return [{"type": "image", "image": image},
            {"type": "text", "text": text}]


def build_i2_judge_content(r, task, units_text, compact=False, guided=False):
    legend = (TOULMIN_COMPACT_LEGEND if compact else "") + (I2_JUDGE_GUIDANCE if guided else "")
    if r.get("user_content"):
        content = []
        for part in r["user_content"]:
            if part.get("type") == "image":
                content.append({"type": "image",
                                "image": load_image(part["image"])})
            else:
                content.append(part)
        extra = ("Toulmin analyses for the candidate responses:\n" +
                 "\n\n".join(
                     "Response %s Toulmin analysis:\n%s" % (k, v)
                     for k, v in units_text.items()) +
                 "\n\nUse the original responses and these Toulmin "
                 "analyses to decide.")
        content.append({"type": "text", "text": extra})
        return content, (SYSTEM_PROMPT_I2 if task == "pair"
                         else SYSTEM_PROMPT) + legend
    image = load_image(r["image_obj"])
    crit = r.get("criterion")
    prefix = ("Criterion: %s\n\n" % crit) if crit else ""
    if task == "score":
        body = ("%sQuestion/Instruction:\n%s\n\n"
                "Response A:\n%s\n\n"
                "Response A Toulmin analysis:\n%s\n\n"
                "Score Response A from 1 (worst) to 5 (best). "
                "End with Answer: N.") % (
            prefix, r["question"], r["resp_a"],
            units_text.get("A", ""))
        system_prompt = SYSTEM_PROMPT_SCORE
    elif task == "batch":
        labels = [chr(65 + i) for i in range(len(r["answers"]))]
        orig = "\n\n".join(
            "Response %s:\n%s" % (lab, a["answer"])
            for lab, a in zip(labels, r["answers"]))
        analyses = "\n\n".join(
            "Response %s Toulmin analysis:\n%s" % (lab, units_text.get(lab, ""))
            for lab in labels)
        body = ("%sQuestion/Instruction:\n%s\n\n%s\n\n%s\n\n"
                "Rank these responses from best to worst using the original "
                "responses and Toulmin analyses. "
                "End with Answer: %s.") % (
            prefix, r["question"], orig, analyses, " ".join(labels))
        system_prompt = SYSTEM_PROMPT_BATCH
    else:
        body = ("%sQuestion/Instruction:\n%s\n\n"
                "Response A:\n%s\n\n"
                "Response B:\n%s\n\n"
                "Response A Toulmin analysis:\n%s\n\n"
                "Response B Toulmin analysis:\n%s\n\n"
                "Use the original responses and the Toulmin analyses. "
                "Which response is better? Answer with A or B.") % (
            prefix, r["question"], r["resp_a"], r["resp_b"],
            units_text.get("A", ""), units_text.get("B", ""))
        system_prompt = SYSTEM_PROMPT_I2
    return [{"type": "image", "image": image},
            {"type": "text", "text": body}], system_prompt + legend

def extract_think(text):
    if not text:
        return ""
    if "</think>" in text:
        part = text.split("</think>")[0]
        if "<think>" in part:
            part = part.split("<think>")[-1]
        return part.strip()
    return text.strip()


def main():
    global DATA_ROOT
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--benchmark", required=True,
                    choices=["vlrb", "mllm_pair", "mllm_score",
                             "mllm_batch", "mmrb2", "multicrit"])
    ap.add_argument("--ids-file", default="",
                    help="JSONL manifest with item_id; run only those ids")
    ap.add_argument("--mode", default="",
                    choices=["", "think", "nothink"],
                    help="single mode (legacy); prefer --modes")
    ap.add_argument("--modes", default="think",
                    help="comma-separated modes, e.g. nothink,think")
    ap.add_argument("--model", default="/media/data6/xuejj/Qwen3-VL-4B-Thinking")
    ap.add_argument("--data-root", type=Path, default=DATA_ROOT)
    ap.add_argument("--output", required=True)
    ap.add_argument("--gpu", type=int, default=6)
    ap.add_argument("--device", help="Explicit PyTorch device (e.g. npu:3); overrides --gpu")
    ap.add_argument("--dtype", default="float16",
                    choices=["float16", "bfloat16", "float32"])
    ap.add_argument("--max-new-tokens", type=int, default=512)
    ap.add_argument("--max-pixels", type=int, default=1000000)
    ap.add_argument("--min-pixels", type=int, default=3136)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--i1-layer", type=int, default=18)
    ap.add_argument("--i1-calibration", default="",
                    help="Optional global calibration JSON; empty disables "
                         "dataset-derived z-score normalization")
    ap.add_argument("--conf-threshold", type=float, default=None)
    ap.add_argument("--vis-threshold", type=float, default=None)
    ap.add_argument("--i2-max-new-tokens", type=int, default=192)
    ap.add_argument("--i2-triple-max-new-tokens", type=int, default=512)
    ap.add_argument("--i2-fill-max-new-tokens", type=int, default=512)
    ap.add_argument("--think-budget", type=int, default=512,
                    help="Max generated tokens for judge thinking; 0 disables")
    ap.add_argument("--answer-max-new-tokens", type=int, default=96,
                    help="Tokens for forced final verdict after think budget")
    ap.add_argument("--nothink-max-new-tokens", type=int, default=96)
    ap.add_argument("--swap-half", action="store_true",
                    help="Swap resp_a/resp_b and gold for half the pair items")
    ap.add_argument("--swap-seed", type=int, default=9109)
    args = ap.parse_args()
    DATA_ROOT = args.data_root

    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    if args.mode:
        modes = [args.mode]
    for m in modes:
        if m not in {"think", "nothink", "think_i1", "think_i1i2", *I2_MODES}:
            raise SystemExit("unknown mode: %s" % m)

    if args.ids_file:
        wanted = []
        for line in open(args.ids_file, encoding="utf-8"):
            if not line.strip():
                continue
            d = json.loads(line)
            wanted.append(d.get("item_id") or d.get("id"))
        order = {iid: i for i, iid in enumerate(wanted)}
        rows = load_items(args.benchmark, 0, 0, wanted=set(order))
        rows.sort(key=lambda r: order.get(r["item_id"], 1e9))
        if args.limit:
            rows = rows[:args.limit]
    else:
        rows = load_items(args.benchmark, args.limit, args.offset)
    if args.swap_half:
        if args.benchmark != "vlrb":
            ap.error("--swap-half currently supports the vlrb pair task only")
        rng = random.Random(args.swap_seed)
        swap_idx = set(rng.sample(range(len(rows)), len(rows) // 2))
        for i, r in enumerate(rows):
            r["_swapped"] = i in swap_idx
            if r["_swapped"]:
                r["resp_a"], r["resp_b"] = r["resp_b"], r["resp_a"]
                r["gold"] = "B" if r["gold"] == "A" else "A"
    print("items", len(rows), "modes", modes, flush=True)

    import torch
    from transformers import (AutoProcessor, LogitsProcessorList,
                              Qwen3VLForConditionalGeneration)

    def append_text_suffix(inputs, tokenizer, device, text):
        ids = tokenizer.encode(text, add_special_tokens=False)
        old_len = int(inputs["input_ids"].shape[1])
        suffix = torch.tensor(
            [ids], device=device, dtype=inputs["input_ids"].dtype)
        out = dict(inputs)
        out["input_ids"] = torch.cat([inputs["input_ids"], suffix], dim=1)
        out["attention_mask"] = torch.cat(
            [inputs["attention_mask"],
             torch.ones((1, len(ids)),
                        dtype=inputs["attention_mask"].dtype,
                        device=device)], dim=1)
        for k in ("mm_token_type_ids", "token_type_ids"):
            v = out.get(k)
            if (torch.is_tensor(v) and v.dim() == 2
                    and v.shape[1] == old_len):
                out[k] = torch.cat(
                    [v, torch.zeros((v.shape[0], len(ids)),
                                    dtype=v.dtype, device=v.device)], dim=1)
        return out

    use_npu = bool(args.device and args.device.split(":")[0] == "npu")
    if use_npu:
        import torch_npu  # noqa: F401

        torch.npu.set_device(args.device)
    if not args.device and args.gpu >= 0 and args.gpu >= torch.cuda.device_count():
        raise SystemExit("--gpu %d invalid; %d visible device(s)" % (
            args.gpu, torch.cuda.device_count()))
    dtype = {"float16": torch.float16, "bfloat16": torch.bfloat16,
             "float32": torch.float32}[args.dtype]
    need_i1 = any(m in ("think_i1", "think_i1i2") for m in modes)
    device_map = args.device if args.device else ({"": args.gpu} if args.gpu >= 0 else "auto")
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        args.model, dtype=dtype, attn_implementation="eager" if use_npu else "sdpa",
        device_map=device_map)
    model.eval()
    try:
        model.generation_config.top_p = None
        model.generation_config.top_k = None
    except Exception:  # noqa: BLE001
        pass
    processor = AutoProcessor.from_pretrained(args.model)
    tokenizer = processor.tokenizer
    capture = AttnCapture(model, args.i1_layer) if need_i1 else None

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done_by_item = {}
    if out_path.exists():
        for line in open(out_path, encoding="utf-8"):
            try:
                rec = json.loads(line)
                done_by_item.setdefault(rec["item_id"], set()).add(
                    rec.get("mode", ""))
            except Exception:  # noqa: BLE001
                pass
    print("already done items", len(done_by_item), flush=True)
    i1_cal = None
    if args.i1_calibration and Path(args.i1_calibration).exists():
        try:
            i1_cal = json.loads(Path(args.i1_calibration).read_text(
                encoding="utf-8"))
            print("i1 calibration", i1_cal.get("conf_mean"),
                  i1_cal.get("conf_std"), i1_cal.get("log_vis_mean"),
                  i1_cal.get("log_vis_std"), i1_cal.get("threshold"),
                  flush=True)
        except Exception as exc:  # noqa: BLE001
            print("i1 calibration load failed:", repr(exc), flush=True)

    t0 = time.time()
    processed = 0
    with open(out_path, "a", encoding="utf-8") as f:
        for idx, r in enumerate(rows, 1):
            existing = done_by_item.get(r["item_id"], set())
            todo_modes = [m for m in modes if m not in existing]
            if not todo_modes:
                continue
            processed += 1
            print("[%d/%d] start %s modes=%s" % (
                idx, len(rows), r["item_id"], ",".join(todo_modes)),
                flush=True)
            try:
                try:
                    processor.image_processor.max_pixels = args.max_pixels
                    processor.image_processor.min_pixels = args.min_pixels
                except Exception:  # noqa: BLE001
                    pass
                task = r.get("task", "pair")
                content, system_prompt = build_content(r, task)
                messages = [
                    {"role": "system", "content": [
                        {"type": "text", "text": system_prompt}]},
                    {"role": "user", "content": content},
                ]
                inputs = processor.apply_chat_template(
                    messages, tokenize=True, add_generation_prompt=True,
                    return_dict=True, return_tensors="pt")
                device = next(model.parameters()).device
                inputs = {k: (v.to(device) if torch.is_tensor(v) else v)
                          for k, v in inputs.items()}
                need_scores = any(
                    m in ("think_i1", "think_i1i2") for m in todo_modes)
                def run_gen(gen_inputs, max_new_tokens, want_scores):
                    plen = int(gen_inputs["input_ids"].shape[1])
                    mc = MarginCapture() if want_scores else None
                    gen_kwargs = dict(
                        max_new_tokens=max_new_tokens,
                        do_sample=False,
                        pad_token_id=tokenizer.pad_token_id,
                        eos_token_id=tokenizer.eos_token_id,
                        repetition_penalty=1.0,
                        no_repeat_ngram_size=0)
                    if mc is not None:
                        gen_kwargs["logits_processor"] = LogitsProcessorList([mc])
                    with torch.no_grad():
                        seq = model.generate(**gen_inputs, **gen_kwargs)
                    ids = seq[0, plen:].tolist()
                    return ids, tokenizer.decode(
                        ids, skip_special_tokens=True), (
                            mc.margins if mc is not None else None)

                def extend_inputs_with_ids(base, ids, text):
                    ids = list(ids)
                    while ids and ids[-1] == tokenizer.eos_token_id:
                        ids.pop()
                    extra = tokenizer.encode(text, add_special_tokens=False)
                    add = ids + extra
                    if not add:
                        return dict(base)
                    old_len = int(base["input_ids"].shape[1])
                    suffix = torch.tensor(
                        [add], dtype=base["input_ids"].dtype,
                        device=base["input_ids"].device)
                    out = dict(base)
                    out["input_ids"] = torch.cat(
                        [base["input_ids"], suffix], dim=1)
                    out["attention_mask"] = torch.cat(
                        [base["attention_mask"],
                         torch.ones((1, len(add)),
                                    dtype=base["attention_mask"].dtype,
                                    device=base["attention_mask"].device)],
                        dim=1)
                    for k in ("mm_token_type_ids", "token_type_ids"):
                        v = out.get(k)
                        if (torch.is_tensor(v) and v.dim() == 2
                                and v.shape[1] == old_len):
                            out[k] = torch.cat(
                                [v, torch.zeros((v.shape[0], len(add)),
                                                dtype=v.dtype,
                                                device=v.device)], dim=1)
                    return out

                def parse_pred(text):
                    if task == "score":
                        return parse_score(text)
                    if task == "batch":
                        return parse_ranking(
                            text, len(r.get("answers", [])))
                    return parse_choice(text)

                def eval_pred(pred, gold):
                    abs_err = None
                    tau = None
                    if task == "score":
                        correct = None if (gold is None or pred is None) \
                            else (pred == gold)
                        if gold is not None and pred is not None:
                            abs_err = abs(pred - gold)
                    elif task == "batch":
                        correct = None if (not gold or pred is None) \
                            else (pred == gold)
                        tau = kendall_tau(pred, gold) if pred and gold else None
                    else:
                        correct = None if (
                            gold not in ("A", "B") or pred is None) \
                            else (pred == gold)
                    return correct, abs_err, tau

                def run_judge_gen(gen_inputs, want_scores):
                    if args.think_budget <= 0:
                        ids, text, margins = run_gen(
                            gen_inputs, args.max_new_tokens, want_scores)
                        return (ids, text, margins, len(ids),
                                bool(ids) and ids[-1] != tokenizer.eos_token_id,
                                text, False)
                    budget = min(args.think_budget, args.max_new_tokens)
                    ids1, text1, margins1 = run_gen(
                        gen_inputs, budget, want_scores)
                    if parse_pred(text1) is not None:
                        return (ids1, text1, margins1, len(ids1),
                                bool(ids1)
                                and ids1[-1] != tokenizer.eos_token_id,
                                text1, False)
                    suffix_text = (
                        "\n\nAnswer:" if "</think>" in text1
                        else "</think>\n\nAnswer:")
                    ext = extend_inputs_with_ids(
                        gen_inputs, ids1, suffix_text)
                    ids2, text2, margins2 = run_gen(
                        ext, args.answer_max_new_tokens, want_scores)
                    full_text = text1 + suffix_text + text2
                    return (ids2, text2, margins2,
                            len(ids1) + len(ids2),
                            bool(ids2)
                            and ids2[-1] != tokenizer.eos_token_id,
                            full_text, True)

                def get_think():
                    ids, text, margins, n_tok, trunc, full_text, hit = \
                        run_judge_gen(inputs, need_scores)
                    pred = parse_pred(full_text)
                    gold = r.get("gold")
                    correct, abs_err, tau = eval_pred(pred, gold)
                    return {
                        "ids": ids, "text": full_text, "margins": margins,
                        "pred": pred, "correct": correct,
                        "abs_err": abs_err, "tau": tau,
                        "truncated": trunc,
                        "n_gen_tokens": n_tok,
                        "think_budget_hit": hit,
                    }

                def get_nothink():
                    no_inputs = append_text_suffix(
                        inputs, tokenizer, device, "</think>\n\n")
                    ids, text, margins = run_gen(
                        no_inputs, args.nothink_max_new_tokens, False)
                    pred = parse_pred(text)
                    gold = r.get("gold")
                    correct, abs_err, tau = eval_pred(pred, gold)
                    return {
                        "ids": ids, "text": text, "margins": margins,
                        "pred": pred, "correct": correct,
                        "abs_err": abs_err, "tau": tau,
                        "truncated": bool(ids)
                            and ids[-1] != tokenizer.eos_token_id,
                        "n_gen_tokens": len(ids),
                    }

                def get_i1(th):
                    return compute_i1_signals(
                        model, tokenizer, inputs, capture, r["question"],
                        th["ids"], th["margins"], args.conf_threshold,
                        args.vis_threshold, calibration=i1_cal)

                i2_sources = {}

                def get_i2(mode):
                    options = I2_MODES[mode]
                    compact, fill_index, guided = (options.get("compact", False),
                                                  options.get("fill_index", False),
                                                  options.get("guided", False))
                    no_visual_fill = options.get("no_visual_fill", False)
                    material = options.get("material", "full")
                    prep = {"calls": 0, "input_tokens": 0, "generated_tokens": 0}
                    statuses = {}

                    def run_nothink(messages, max_tokens):
                        inp = processor.apply_chat_template(
                            messages, tokenize=True,
                            add_generation_prompt=True,
                            return_dict=True, return_tensors="pt")
                        inp = {k: (v.to(device) if torch.is_tensor(v) else v)
                               for k, v in inp.items()}
                        inp = append_text_suffix(
                            inp, tokenizer, device, "</think>\n\n")
                        ids, text, _ = run_gen(inp, max_tokens, False)
                        prep["calls"] += 1
                        prep["input_tokens"] += int(inp["input_ids"].shape[1])
                        prep["generated_tokens"] += len(ids)
                        return text

                    def response_units(resp, label):
                        if not (resp or "").strip():
                            return [], []
                        msg1 = [
                            {"role": "system", "content": [
                                {"type": "text",
                                 "text": TOULMIN_TRIPLE_SYSTEM}]},
                            {"role": "user", "content": [
                                {"type": "text", "text": (
                                    "Candidate Response %s:\n%s" % (
                                        label, resp[:3000]))}]},
                        ]
                        t1 = run_nothink(
                            msg1, args.i2_triple_max_new_tokens)
                        obj = parse_json_object(t1) or {}
                        triples = []
                        for x in (obj.get("triples") or [])[:3]:
                            t = normalize_triple(x)
                            if t:
                                triples.append(t)
                        if not triples:
                            return [], []
                        crit = r.get("criterion")
                        crit_prefix = (
                            "Criterion: %s\n\n" % crit) if crit else ""
                        numbered = [{"i": i, **t} for i, t in enumerate(triples, 1)]
                        qtext = (
                            "%sQuestion/Instruction:\n%s\n\n"
                            "Response %s Toulmin triples:\n%s\n\n%s" % (
                                crit_prefix, r["question"], label,
                                json.dumps(numbered if fill_index else triples,
                                           ensure_ascii=False),
                                "Fill only the missing fields for each numbered "
                                "triple. Return only JSON." if fill_index else
                                "Fill Qualifier, Rebuttal, and Backing for each "
                                "triple. Return only JSON."))
                        content = ([] if no_visual_fill else None)
                        if no_visual_fill:
                            content = [{"type": "text", "text": qtext}]
                        else:
                            content = build_toulmin_content(r, qtext)
                        msg2 = [
                            {"role": "system", "content": [
                                {"type": "text",
                                 "text": (TOULMIN_FILL_INDEX_SYSTEM if fill_index
                                          else TOULMIN_FILL_SYSTEM)
                                 + (TOULMIN_NO_VISUAL_RULE if no_visual_fill else "")}]},
                            {"role": "user", "content": content},
                        ]
                        t2 = run_nothink(msg2, args.i2_fill_max_new_tokens)
                        if fill_index:
                            units, status = parse_index_fields(t2, triples)
                        else:
                            obj2 = parse_json_object(t2) or {}
                            units, status = [], "ok"
                            for x in (obj2.get("units") or [])[:3]:
                                u = normalize_unit(x)
                                if u:
                                    units.append(u)
                        statuses[label] = status
                        if not units:
                            units = [{
                                "D": t["D"], "W": t["W"], "C": t["C"],
                                "Qualifier": "", "Rebuttal": "",
                                "Backing": ""} for t in triples]
                        return triples[:3], units[:3]

                    if task == "pair":
                        labels = ["A", "B"]
                        responses = {"A": r["resp_a"],
                                     "B": r["resp_b"]}
                    elif task == "score":
                        labels = ["A"]
                        responses = {"A": r["resp_a"]}
                    else:
                        labels = [chr(65 + i)
                                  for i in range(len(r["answers"]))]
                        responses = {
                            lab: a["answer"]
                            for lab, a in zip(labels, r["answers"])}
                    source_key = (fill_index, no_visual_fill)
                    if source_key not in i2_sources:
                        units_by_label, triples_by_label = {}, {}
                        for lab in labels:
                            tr, un = response_units(responses[lab], lab)
                            triples_by_label[lab] = tr
                            units_by_label[lab] = un
                        i2_sources[source_key] = (units_by_label, triples_by_label,
                                                  prep, dict(statuses))
                    units_by_label, triples_by_label, source_prep, source_statuses = i2_sources[source_key]
                    full_units_text = {lab: format_units(units_by_label[lab]) for lab in labels}
                    six_text = "\n\n".join(
                        "Response %s:\n%s" % (lab, full_units_text[lab]) for lab in labels)
                    if compact:
                        units_text = {lab: format_compact_units(units_by_label[lab])
                                      for lab in labels}
                    elif material == "flat":
                        flat = {lab: format_flat_units(units_by_label[lab]) for lab in labels}
                        count = lambda s: len(tokenizer.encode(s, add_special_tokens=False))
                        units_text = {lab: pad_to_text_tokens(
                            flat[lab], count(full_units_text[lab]), tokenizer) for lab in labels}
                    elif material == "shuffled":
                        units_text = {lab: format_shuffled_units(
                            units_by_label[lab], f"{r['item_id']}:{lab}") for lab in labels}
                    else:
                        units_text = full_units_text
                    fcontent, fsystem = build_i2_judge_content(
                        r, task, units_text, compact=compact, guided=guided)
                    prompt_text = "\n".join(
                        p.get("text", "") for p in fcontent
                        if p.get("type") == "text")
                    unit_counts = {
                        lab: len(units_by_label[lab]) for lab in labels}
                    orig_in_prompt = all(not resp or resp[:80] in prompt_text
                                         for resp in responses.values())
                    fmessages = [
                        {"role": "system", "content": [
                            {"type": "text", "text": fsystem}]},
                        {"role": "user", "content": fcontent},
                    ]
                    finputs = processor.apply_chat_template(
                        fmessages, tokenize=True,
                        add_generation_prompt=True, return_dict=True,
                        return_tensors="pt")
                    finputs = {k: (v.to(device) if torch.is_tensor(v) else v)
                               for k, v in finputs.items()}
                    fids, ftext, fmargins, fn, ftrunc, ffull, fhit = \
                        run_judge_gen(finputs, False)
                    fpred = parse_pred(ffull)
                    gold = r.get("gold")
                    fcorrect, fabs, ftau = eval_pred(fpred, gold)
                    return {
                        "toulmin": units_by_label,
                        "toulmin_triples": triples_by_label,
                        "i2_triples_count": {
                            lab: len(triples_by_label[lab])
                            for lab in labels},
                        "six_field_text": six_text,
                        "pred": fpred,
                        "correct": fcorrect,
                        "abs_err": fabs,
                        "tau": ftau,
                        "truncated": ftrunc,
                        "n_gen_tokens": fn,
                        "think_budget_hit": fhit,
                        "text": ffull,
                        "i2_units_count": unit_counts,
                        "i2_prompt_chars": len(prompt_text),
                        "i2_original_in_prompt": bool(orig_in_prompt),
                        "judge_input_tokens": int(finputs["input_ids"].shape[1]),
                        "i2_prep": dict(source_prep),
                        "i2_extraction_status": dict(source_statuses),
                        "i2_prompt_format": "compact_json" if compact else "full",
                        "i2_fill_index": fill_index,
                        "i2_guided": guided,
                        "i2_no_visual_fill": no_visual_fill,
                        "i2_material": material,
                        "i2_material_text": "\n\n".join(
                            "Response %s:\n%s" % (lab, units_text[lab]) for lab in labels),
                    }

                pending = []
                for mode in todo_modes:
                    try:
                        gold = r.get("gold")
                        if mode in I2_MODES:
                            i2 = get_i2(mode)
                            rec = {
                                "item_id": r["item_id"],
                                "benchmark": r["benchmark"],
                                "task": task,
                                "swapped": r.get("_swapped", False),
                                "mode": mode,
                                "gold": gold,
                                "gold_raw": r.get("gold_raw"),
                                "base_pred": None,
                                "pred": i2["pred"],
                                "correct": i2["correct"],
                                "abs_err": i2["abs_err"],
                                "kendall_tau": i2["tau"],
                                "n_answers": len(r.get("answers", []))
                                    if task == "batch" else None,
                                "truncated": i2["truncated"],
                                "n_gen_tokens": i2["n_gen_tokens"],
                                "think_budget_hit": i2.get(
                                    "think_budget_hit"),
                                "max_new_tokens": args.max_new_tokens,
                                "question": r["question"][:500],
                                "response_a": r["resp_a"][:1000],
                                "response_b": r["resp_b"][:1000],
                                "toulmin": i2["toulmin"],
                                "toulmin_triples": i2.get("toulmin_triples"),
                                "i2_triples_count": i2.get("i2_triples_count"),
                                "six_field_text": i2["six_field_text"],
                                "i2_units_count": i2.get("i2_units_count"),
                                "i2_prompt_chars": i2["i2_prompt_chars"],
                                "i2_original_in_prompt": i2["i2_original_in_prompt"],
                                "judge_input_tokens": i2["judge_input_tokens"],
                                "baseline_input_tokens": int(inputs["input_ids"].shape[1]),
                                "i2_prep": i2["i2_prep"],
                                "i2_extraction_status": i2["i2_extraction_status"],
                                "i2_prompt_format": i2["i2_prompt_format"],
                                "i2_fill_index": i2["i2_fill_index"],
                                "i2_guided": i2["i2_guided"],
                                "i2_no_visual_fill": i2["i2_no_visual_fill"],
                                "i2_material": i2["i2_material"],
                                "i2_material_text": i2["i2_material_text"],
                                "generated_text": i2["text"][-3000:],
                                "final_generated_text": i2["text"][-3000:],
                            }
                            pending.append(rec)
                            continue
                        th = get_nothink() if mode == "nothink" else get_think()
                        rec = {
                            "item_id": r["item_id"],
                            "benchmark": r["benchmark"],
                            "task": task,
                            "swapped": r.get("_swapped", False),
                            "mode": mode,
                            "gold": gold,
                            "gold_raw": r.get("gold_raw"),
                            "pred": th["pred"],
                            "correct": th["correct"],
                            "abs_err": th["abs_err"],
                            "kendall_tau": th["tau"],
                            "n_answers": len(r.get("answers", []))
                                if task == "batch" else None,
                            "truncated": th["truncated"],
                            "n_gen_tokens": th["n_gen_tokens"],
                            "judge_input_tokens": int(inputs["input_ids"].shape[1]),
                            "think_budget_hit": th.get(
                                "think_budget_hit", False),
                            "max_new_tokens": args.max_new_tokens,
                            "question": r["question"][:500],
                            "response_a": r["resp_a"][:1000],
                            "response_b": r["resp_b"][:1000],
                            "generated_text": th["text"][-3000:],
                        }
                        if mode in ("think_i1", "think_i1i2"):
                            rec["i1"] = get_i1(th)
                        if mode == "think_i1i2":
                            base_pred = th["pred"]
                            i2 = get_i2()
                            rec["judge_input_tokens"] = i2["judge_input_tokens"]
                            rec["base_pred"] = base_pred
                            rec["toulmin"] = i2["toulmin"]
                            rec["toulmin_triples"] = i2.get("toulmin_triples")
                            rec["i2_triples_count"] = i2.get("i2_triples_count")
                            rec["six_field_text"] = i2["six_field_text"]
                            rec["pred"] = i2["pred"]
                            rec["correct"] = i2["correct"]
                            rec["abs_err"] = i2["abs_err"]
                            rec["kendall_tau"] = i2["tau"]
                            rec["truncated"] = i2["truncated"]
                            rec["n_gen_tokens"] = i2["n_gen_tokens"]
                            rec["think_budget_hit"] = i2.get(
                                "think_budget_hit")
                            rec["final_generated_text"] = i2["text"][-3000:]
                        pending.append(rec)
                    except torch.cuda.OutOfMemoryError:
                        print("[MODE-OOM]", r["item_id"], mode, flush=True)
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                        gc.collect()
                    except Exception as exc:  # noqa: BLE001
                        print("[MODE-ERROR]", r["item_id"], mode,
                              repr(exc), flush=True)
                        gc.collect()
                for rec in pending:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()
                del inputs, content
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                if True:
                    elapsed = time.time() - t0
                    eta = elapsed / max(1, processed) * (len(rows) - idx)
                    parts = []
                    for x in pending:
                        msg = "%s:%s/%s tok=%d" % (
                            x["mode"], x.get("pred"), x.get("gold"),
                            x.get("n_gen_tokens", 0))
                        if x.get("mode") in I2_MODES:
                            msg += " tri=%s un=%s" % (
                                x.get("i2_triples_count"),
                                x.get("i2_units_count"))
                            tr = (x.get("toulmin_triples") or {}).get("A") or []
                            if tr:
                                msg += " A1(D=%s | W=%s | C=%s)" % (
                                    (tr[0].get("D") or "")[:50],
                                    (tr[0].get("W") or "")[:50],
                                    (tr[0].get("C") or "")[:50])
                        parts.append(msg)
                    desc = "; ".join(parts)
                    print("[%d/%d] %s gold=%s | %s | elapsed=%.0fs "
                          "eta=%.0fs" % (
                              idx, len(rows), r["item_id"], r.get("gold"),
                              desc, elapsed, eta), flush=True)
            except torch.cuda.OutOfMemoryError:
                print("[OOM]", r["item_id"], flush=True)
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                gc.collect()
            except Exception as exc:  # noqa: BLE001
                print("[ERROR]", r["item_id"], repr(exc), flush=True)
                gc.collect()

    # summarize on the current output (including resumed rows)
    recs = []
    for line in open(out_path, encoding="utf-8"):
        try:
            recs.append(json.loads(line))
        except Exception:  # noqa: BLE001
            pass
    modes_seen = sorted({x.get("mode", "") for x in recs})
    for mode in modes_seen:
        sub = [x for x in recs if x.get("mode", "") == mode]
        task = sub[0].get("task", "pair") if sub else "pair"
        if task == "score":
            valid = [x for x in sub if isinstance(x.get("gold"), int)]
            if valid:
                exact = sum(x.get("pred") == x.get("gold")
                            for x in valid) / len(valid)
                pf = sum(x.get("pred") is None for x in valid) / len(valid)
                errs = [x.get("abs_err") for x in valid
                        if x.get("abs_err") is not None]
                print("SUMMARY mode=%s total=%d n=%d exact=%.4f mae=%.4f "
                      "parse_fail=%.4f trunc=%.4f mean_tok=%.1f" % (
                          mode, len(sub), len(valid), exact,
                          (sum(errs) / len(errs)) if errs else -1.0, pf,
                          sum(bool(x.get("truncated")) for x in valid)
                          / len(valid),
                          sum(x.get("n_gen_tokens", 0) for x in valid)
                          / len(valid)), flush=True)
        elif task == "batch":
            valid = [x for x in sub if x.get("gold")]
            if valid:
                exact = sum(x.get("correct") is True
                            for x in valid) / len(valid)
                pf = sum(x.get("pred") is None for x in valid) / len(valid)
                taus = [x.get("kendall_tau") for x in valid
                        if x.get("kendall_tau") is not None]
                print("SUMMARY mode=%s total=%d n=%d exact=%.4f "
                      "mean_tau=%.4f parse_fail=%.4f trunc=%.4f "
                      "mean_tok=%.1f" % (
                          mode, len(sub), len(valid), exact,
                          (sum(taus) / len(taus)) if taus else -1.0, pf,
                          sum(bool(x.get("truncated")) for x in valid)
                          / len(valid),
                          sum(x.get("n_gen_tokens", 0) for x in valid)
                          / len(valid)), flush=True)
        else:
            valid = [x for x in sub if x.get("gold") in ("A", "B")]
            if valid:
                acc = sum(x.get("correct") is True
                          for x in valid) / len(valid)
                parse_fail = sum(x.get("pred") is None
                                 for x in valid) / len(valid)
                trunc = sum(bool(x.get("truncated"))
                            for x in valid) / len(valid)
                print("SUMMARY mode=%s total=%d valid_AB=%d acc=%.4f "
                      "parse_fail=%.4f trunc=%.4f mean_tok=%.1f" % (
                          mode, len(sub), len(valid), acc, parse_fail,
                          trunc, sum(x.get("n_gen_tokens", 0)
                                     for x in valid) / len(valid)),
                      flush=True)

if __name__ == "__main__":
    main()
