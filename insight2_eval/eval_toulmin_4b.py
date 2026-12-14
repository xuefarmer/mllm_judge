#!/usr/bin/env python3
"""Judge one Toulmin step with a local Qwen3-VL model.

For each item in full.jsonl: give the image (if any), D/W/C and the task, ask
whether W supports C, and parse a VALID / INVALID final answer.

No attention weights are requested; SDPA is used for speed.
"""
import argparse
import gc
import json
import os
import re
import sys
import time
from collections import Counter
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "garbage_collection_threshold:0.8")

from PIL import Image

SYSTEM_PROMPT = (
    "You are a Toulmin field annotator, not a solver. Given D, W, C, and, "
    "when available, the figure, fill ONLY the last three fields.\n\n"
    "HARD RULES:\n"
    "1. Do NOT solve the original problem. Do NOT compute, compare, or verify "
    "any numbers. The final answer is irrelevant here.\n"
    "2. Judge only the logical link: is W the right rule or operation to "
    "derive C from D?\n"
    "3. Think in at most TWO short sentences, then stop. Do not restate D, W, "
    "or C.\n\n"
    "qualifier (exactly one):\n"
    "- certain: W alone entails C under D.\n"
    "- approximate: W supports C but needs a routine assumption.\n"
    "- possible: W is plausible but a required condition is unstated.\n"
    "- unsupported: W uses the wrong rule/operation, so C does not follow.\n"
    "rebuttal: the concrete failing condition or exception, or \"\".\n"
    "backing: what support W needs from D/the figure, or what is missing; "
    "use \"\" when none is needed.\n"
    "If you are still unsure after one check, stop and use \"possible\"; "
    "never repeat the same point.\n\n"
    "The only allowed final output is one JSON object on one line:\n"
    '{"qualifier": "...", "rebuttal": "...", "backing": "..."}'
)

JSON_RE = re.compile(r"\{[^{}]*\}", re.S)
QUALIFIERS = ("certain", "approximate", "possible", "unsupported")


def parse_fields(text):
    """Return (fields_dict, json_ok). Last JSON object wins."""
    text = text or ""
    for m in reversed(list(JSON_RE.finditer(text))):
        try:
            d = json.loads(m.group(0))
        except Exception:  # noqa: BLE001
            continue
        if any(k in d for k in ("qualifier", "rebuttal", "backing")):
            return ({k: str(d.get(k, "")).strip() for k in
                     ("qualifier", "rebuttal", "backing")}, True)
    return {}, False


def load_items(path, limit=0):
    rows = [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]
    if limit:
        rows = rows[:limit]
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", required=True, help="full.jsonl")
    ap.add_argument("--model", default="/media/data6/xuejj/Qwen3-VL-4B-Thinking")
    ap.add_argument("--output", required=True)
    ap.add_argument("--gpu", type=int, default=5)
    ap.add_argument("--dtype", default="float16",
                    choices=["float16", "bfloat16", "float32"])
    ap.add_argument("--max-new-tokens", type=int, default=1536)
    ap.add_argument("--max-pixels", type=int, default=1000000)
    ap.add_argument("--min-pixels", type=int, default=3136)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--repetition-penalty", type=float, default=1.05)
    ap.add_argument("--no-repeat-ngram-size", type=int, default=8,
                    help="0 disables the n-gram no-repeat constraint")
    ap.add_argument("--retry-incomplete", action="store_true",
                    help="Drop incomplete rows from an existing output and "
                         "regenerate them")
    ap.add_argument("--json-fallback", action="store_true",
                    help="If normal generation does not yield a complete "
                         "JSON, close thinking and force a JSON prefix, then "
                         "generate only the fields")
    ap.add_argument("--json-only", action="store_true",
                    help="Skip the free-form thinking pass and always use "
                         "the JSON prefix; much faster for field filling")
    ap.add_argument("--fallback-max-new-tokens", type=int, default=192)
    args = ap.parse_args()

    data_path = Path(args.data).resolve()
    rows = load_items(data_path, args.limit)
    print("items", len(rows), dict(Counter(r["category"] for r in rows)), flush=True)

    import torch
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    if args.gpu >= 0:
        try:
            n_dev = torch.cuda.device_count()
        except Exception as exc:  # noqa: BLE001
            raise SystemExit("CUDA init failed: %r; check nvidia-smi" % exc)
        if args.gpu >= n_dev:
            raise SystemExit("--gpu %d invalid: %d visible device(s); "
                             "check CUDA_VISIBLE_DEVICES" % (args.gpu, n_dev))
    dtype = {"float16": torch.float16, "bfloat16": torch.bfloat16,
             "float32": torch.float32}[args.dtype]
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        args.model, dtype=dtype, attn_implementation="sdpa",
        device_map={"": args.gpu} if args.gpu >= 0 else "auto")
    model.eval()
    try:
        model.generation_config.top_p = None
        model.generation_config.top_k = None
    except Exception:  # noqa: BLE001
        pass
    processor = AutoProcessor.from_pretrained(args.model)
    tokenizer = processor.tokenizer

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out_path.exists():
        records = []
        for line in open(out_path, encoding="utf-8"):
            try:
                records.append(json.loads(line))
            except Exception:  # noqa: BLE001
                pass
        if args.retry_incomplete:
            kept = [r for r in records if r.get("complete")]
            dropped = len(records) - len(kept)
            with open(out_path, "w", encoding="utf-8") as f:
                for r in kept:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
            done = {r["id"] for r in kept}
            print("retry-incomplete: kept %d, dropped %d" % (
                len(kept), dropped), flush=True)
        else:
            done = {r["id"] for r in records if "id" in r}
    print("already done", len(done), flush=True)

    t0 = time.time()
    processed = 0
    with open(out_path, "a", encoding="utf-8") as f:
        for idx, r in enumerate(rows, 1):
            if r["id"] in done:
                continue
            processed += 1
            try:
                content = []
                img_rel = r.get("image")
                image = None
                if img_rel:
                    p = data_path.parent / img_rel
                    image = Image.open(p).convert("RGB")
                    try:
                        processor.image_processor.max_pixels = args.max_pixels
                        processor.image_processor.min_pixels = args.min_pixels
                    except Exception:  # noqa: BLE001
                        pass
                    content.append({"type": "image", "image": image})
                t = r["toulmin"]
                content.append({"type": "text", "text": (
                    "%s\n\nD: %s\nW: %s\nC: %s\n\n"
                    "Do not compute anything. Fill the three fields now. "
                    "Output only the JSON object on its own line." % (
                        r["task"], t["D"], t["W"], t["C"]))})
                messages = [
                    {"role": "system", "content": [
                        {"type": "text", "text": SYSTEM_PROMPT}]},
                    {"role": "user", "content": content},
                ]
                inputs = processor.apply_chat_template(
                    messages, tokenize=True, add_generation_prompt=True,
                    return_dict=True, return_tensors="pt")
                device = next(model.parameters()).device
                inputs = {k: (v.to(device) if torch.is_tensor(v) else v)
                          for k, v in inputs.items()}
                prompt_len = int(inputs["input_ids"].shape[1])
                if args.json_only:
                    gen_ids = []
                    text = ""
                    fields, json_ok = {}, False
                    qualifier = None
                    primary_truncated = False
                else:
                    with torch.no_grad():
                        gen = model.generate(
                            **inputs, max_new_tokens=args.max_new_tokens,
                            do_sample=False, pad_token_id=tokenizer.pad_token_id,
                            eos_token_id=tokenizer.eos_token_id,
                            repetition_penalty=args.repetition_penalty,
                            no_repeat_ngram_size=args.no_repeat_ngram_size)
                    gen_ids = gen[0, prompt_len:].tolist()
                    gen = None
                    text = tokenizer.decode(gen_ids, skip_special_tokens=True)
                    fields, json_ok = parse_fields(text)
                    qualifier = (fields.get("qualifier") or "").strip().lower()
                    if qualifier not in QUALIFIERS:
                        qualifier = None
                    primary_truncated = (bool(gen_ids)
                                         and gen_ids[-1] != tokenizer.eos_token_id)
                fallback_used = False
                fallback_text = ""
                fallback_n = 0
                fallback_truncated = False

                # The Thinking model can spend the whole budget debating a
                # step. If it has not produced a valid JSON yet, close the
                # thinking block ourselves and prefill the JSON prefix, so it
                # only has to generate the three field values.
                if ((args.json_fallback or args.json_only)
                        and not (json_ok and qualifier is not None)):
                    try:
                        suffix_ids = tokenizer.encode(
                            "</think>\n\n{\"qualifier\": \"",
                            add_special_tokens=False)
                        old_len = int(inputs["input_ids"].shape[1])
                        suffix = torch.tensor(
                            [suffix_ids], dtype=inputs["input_ids"].dtype,
                            device=device)
                        fb_inputs = dict(inputs)
                        fb_inputs["input_ids"] = torch.cat(
                            [inputs["input_ids"], suffix], dim=1)
                        fb_inputs["attention_mask"] = torch.cat(
                            [inputs["attention_mask"],
                             torch.ones((1, len(suffix_ids)),
                                        dtype=inputs["attention_mask"].dtype,
                                        device=device)], dim=1)
                        for k in ("mm_token_type_ids", "token_type_ids"):
                            v = fb_inputs.get(k)
                            if (torch.is_tensor(v) and v.dim() == 2
                                    and v.shape[1] == old_len):
                                fb_inputs[k] = torch.cat(
                                    [v, torch.zeros((v.shape[0],
                                                     len(suffix_ids)),
                                                    dtype=v.dtype,
                                                    device=v.device)], dim=1)
                        fb_prompt_len = int(fb_inputs["input_ids"].shape[1])
                        with torch.no_grad():
                            fb_gen = model.generate(
                                **fb_inputs,
                                max_new_tokens=args.fallback_max_new_tokens,
                                do_sample=False,
                                pad_token_id=tokenizer.pad_token_id,
                                eos_token_id=tokenizer.eos_token_id,
                                repetition_penalty=args.repetition_penalty,
                                no_repeat_ngram_size=args.no_repeat_ngram_size)
                        fb_ids = fb_gen[0, fb_prompt_len:].tolist()
                        fb_cont = tokenizer.decode(fb_ids,
                                                   skip_special_tokens=True)
                        fallback_text = fb_cont
                        fallback_n = len(fb_ids)
                        fallback_truncated = (
                            bool(fb_ids)
                            and fb_ids[-1] != tokenizer.eos_token_id)
                        fb_fields, fb_ok = parse_fields(
                            '{"qualifier": "' + fb_cont)
                        fb_q = (fb_fields.get("qualifier") or "").strip().lower()
                        if fb_ok and fb_q in QUALIFIERS:
                            fields, json_ok = fb_fields, True
                            qualifier = fb_q
                            fallback_used = True
                        del fb_gen, fb_inputs
                    except Exception as exc:  # noqa: BLE001
                        print("[FALLBACK-ERROR]", r["id"], repr(exc),
                              flush=True)
                        fallback_text = "ERROR: %r" % (exc,)

                rebuttal = (fields.get("rebuttal") or "").strip()
                backing = (fields.get("backing") or "").strip()
                src = r["toulmin"]
                six = {
                    "D": src["D"],
                    "W": src["W"],
                    "C": src["C"],
                    "Qualifier": qualifier or "",
                    "Rebuttal": rebuttal,
                    "Backing": backing,
                }
                six_text = "\n".join("%s: %s" % (k, six[k]) for k in
                                     ("D", "W", "C", "Qualifier", "Rebuttal", "Backing"))
                truncated = (False if fallback_used
                             else (primary_truncated or fallback_truncated))
                total_n = len(gen_ids) + fallback_n
                rec = {
                    "id": r["id"],
                    "category": r["category"],
                    "modality": r["modality"],
                    "toulmin": six,
                    "six_field_text": six_text,
                    "json_ok": json_ok,
                    "qualifier": qualifier,
                    "rebuttal": rebuttal,
                    "backing": backing,
                    "complete": bool(json_ok and qualifier is not None),
                    "truncated": truncated,
                    "n_gen_tokens": total_n,
                    "primary_n_gen_tokens": len(gen_ids),
                    "fallback_json": fallback_used,
                    "json_only": bool(args.json_only),
                    "fallback_n_gen_tokens": fallback_n,
                    "fallback_text": fallback_text[-1000:],
                    "generated_text": text[-2000:],
                    "source": r.get("source", {}),
                }
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()
                del inputs, content
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                if processed % 10 == 0 or idx == len(rows):
                    elapsed = time.time() - t0
                    eta = elapsed / max(1, processed) * (len(rows) - idx)
                    print("[%d/%d] %s json_ok=%s qualifier=%s tok=%d "
                          "fb=%d elapsed=%.0fs eta=%.0fs" % (
                              idx, len(rows), r["id"], json_ok, qualifier,
                              total_n, int(fallback_used), elapsed, eta),
                          flush=True)
            except torch.cuda.OutOfMemoryError:
                print("[OOM]", r["id"], flush=True)
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                gc.collect()
            except Exception as exc:  # noqa: BLE001
                print("[ERROR]", r["id"], repr(exc), flush=True)
                gc.collect()


if __name__ == "__main__":
    main()
