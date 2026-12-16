#!/usr/bin/env python3
"""Collect reader correctness signals and middle-layer hidden states for an I1 probe pilot.

Input manifest rows need: sample_id, question, image (relative to --image-root),
and optionally gold (string or list of accepted strings), source, image_sha256.
Correctness is exact/F1 against gold when available; otherwise y is None and the
row is only usable for checking the extraction pipeline.
"""

import argparse
import hashlib
import json
import math
import re
import statistics
import unicodedata
from pathlib import Path

from i1_vlrb_pilot import DEFAULT_MODEL, locate_question

READER_INSTRUCTION = (
    "Look only at the image. Answer the question with the shortest factual answer, "
    "without explanation or repetition. If you cannot tell, answer UNKNOWN.\n\n"
)
ABSTENTIONS = {"unknown", "uncertain", "not sure", "cannot tell", "can't tell",
               "cannot determine", "unable to determine", "not visible", "unreadable"}


def read_jsonl(path):
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def normalize(text):
    result = unicodedata.normalize("NFKC", str(text)).casefold().strip()
    return re.sub(r"\s+", " ", result).strip(" .!?\"“”")


def f1_tokens(pred, gold):
    a, b = normalize(pred).split(), normalize(gold).split()
    if not a or not b:
        return 0.0
    common = sum((a.count(x) if a.count(x) < b.count(x) else b.count(x))
                 for x in set(a) & set(b))
    return 2 * common / (len(a) + len(b)) if common else 0.0


def correctness(answer, gold):
    values = gold if isinstance(gold, list) else [gold]
    normalized = [normalize(x) for x in values if x is not None and normalize(x)]
    if not normalized:
        return None, None
    exact = float(normalize(answer) in normalized)
    return exact, max(f1_tokens(answer, x) for x in normalized)


def collect(args):
    import numpy as np
    import torch
    from PIL import Image
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    if args.device.startswith("npu"):
        import torch_npu  # noqa: F401

        torch.npu.set_device(args.device)
    model_path = args.model.resolve()
    processor = AutoProcessor.from_pretrained(model_path, local_files_only=True)
    tokenizer = processor.tokenizer
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        model_path, dtype=torch.bfloat16, attn_implementation="eager",
        device_map=args.device, local_files_only=True,
    ).eval()
    layers = model.model.language_model.layers
    hook_layer = layers[args.attention_layer].self_attn
    hidden_layers = sorted(set(range(args.layer_start, args.layer_end + 1)))
    if not hidden_layers or hidden_layers[0] < 0 or hidden_layers[-1] >= len(layers) + 1:
        raise ValueError("Invalid hidden layer range")
    image_id = model.config.image_token_id
    eos = model.generation_config.eos_token_id
    eos_ids = {eos} if isinstance(eos, int) else set(eos or [])
    hidden_dir = args.run_dir / "hidden"
    hidden_dir.mkdir(parents=True, exist_ok=True)
    config = {"model": str(model_path), "backend": args.device.split(":")[0],
              "attention_layer": args.attention_layer, "hidden_layers": hidden_layers,
              "max_pixels": args.max_pixels, "max_new_tokens": args.max_new_tokens,
              "reader": "no-thinking short answer"}
    output = args.run_dir / "probe_features.jsonl"
    previous = read_jsonl(output) if output.exists() else []
    if any(r["config"] != config for r in previous):
        raise ValueError("Existing features use a different configuration")
    done = {r["sample_id"] for r in previous}
    samples = [r for r in read_jsonl(args.manifest) if r["sample_id"] not in done][:args.limit]
    if not samples:
        print(f"No pending samples; {len(done)} already collected")
        return

    def run(sample):
        sid, question = sample["sample_id"], sample["question"]
        messages = [{"role": "user", "content": [
            {"type": "image"}, {"type": "text", "text": READER_INSTRUCTION + question}]}]
        rendered = processor.apply_chat_template(messages, tokenize=False,
                                                 add_generation_prompt=True, enable_thinking=False)
        if rendered.rstrip().endswith("<think>"):
            rendered += "</think>\n\n"
        image_size = {**processor.image_processor.size, "longest_edge": args.max_pixels}
        with Image.open(args.image_root / sample["image"]) as image:
            inputs = processor(text=[rendered], images=[image.convert("RGB")],
                               images_kwargs={"size": image_size}, return_tensors="pt")
        ids = inputs["input_ids"][0].tolist()
        q_indices = locate_question(tokenizer, rendered, question, ids)
        img_indices = [i for i, t in enumerate(ids) if t == image_id]
        if not img_indices or img_indices[-1] >= q_indices[0]:
            raise ValueError("Visual tokens must precede the question")
        inputs = inputs.to(model.device)
        visual = {}

        def capture(_module, _args, out):
            weights = out[1]
            if visual or weights is None or weights.shape[-2:] != (len(ids), len(ids)):
                return
            q = torch.tensor(q_indices, device=weights.device)
            img = torch.tensor(img_indices, device=weights.device)
            query = weights[0].index_select(1, q).float()
            image_part = query.index_select(2, img)
            share = (image_part.sum() / query.sum().clamp_min(1e-12)).item()
            k = max(1, round(0.05 * len(img_indices)))
            top = image_part.topk(k, dim=-1).values.mean().item()
            if share > 0 and math.isfinite(share):
                visual.update(prefill_image_share=share,
                              prefill_selectivity=top * len(img_indices) / share)

        handle = hook_layer.register_forward_hook(capture)
        try:
            with torch.inference_mode():
                generated = model.generate(
                    **inputs, max_new_tokens=args.max_new_tokens, do_sample=False,
                    use_cache=True, return_dict_in_generate=True, output_logits=True,
                    output_hidden_states=True, pad_token_id=tokenizer.pad_token_id)
        finally:
            handle.remove()
        if not visual or not math.isfinite(visual["prefill_selectivity"]):
            raise RuntimeError("Prefill visual attention was not captured")
        prefill_hidden = generated.hidden_states
        if prefill_hidden is None or not prefill_hidden[0]:
            raise RuntimeError("Prefill hidden states were not captured")
        anchor = prefill_hidden[0]
        if len(anchor) <= max(hidden_layers) or anchor[0].shape[1] != len(ids):
            raise RuntimeError("Unexpected hidden-state shape")
        hidden = np.stack([anchor[i][0, -1, :].to(torch.float16).float().cpu().numpy()
                           for i in hidden_layers])
        new_ids = generated.sequences[0, len(ids):].tolist()
        text = tokenizer.decode(new_ids, skip_special_tokens=True,
                                clean_up_tokenization_spaces=False).strip()
        stopped = bool(new_ids and new_ids[-1] in eos_ids)
        if "<think>" in text or "</think>" in text:
            status = "unexpected_reasoning"
        elif not stopped and len(new_ids) == args.max_new_tokens:
            status = "truncated"
        elif not text:
            status = "blank"
        elif normalize(text) in ABSTENTIONS:
            status = "abstain"
        else:
            status = "answered"
        logprobs, first_margin = [], None
        if status == "answered":
            eligible = [i for i, t in enumerate(new_ids) if t not in tokenizer.all_special_ids]
            if eligible:
                first, last = eligible[0], eligible[-1]
                while first < last and not tokenizer.decode(new_ids[:first + 1], skip_special_tokens=True).strip():
                    first += 1
                while last > first and not tokenizer.decode([new_ids[last]]).strip():
                    last -= 1
                for i in eligible:
                    if not first <= i <= last:
                        continue
                    logits = generated.logits[i][0].float()
                    logprobs.append(logits.log_softmax(-1)[new_ids[i]].item())
                    if first_margin is None:
                        top2 = logits.topk(2).values
                        first_margin = (top2[0] - top2[1]).item()
        key = hashlib.sha256(sid.encode()).hexdigest()[:20]
        rel = Path("hidden") / f"{key}.npy"
        np.save(args.run_dir / rel, hidden)
        exact, f1 = correctness(text, sample.get("gold")) if status == "answered" else (None, None)
        return {"sample_id": sid, "source": sample.get("source"),
                "image_sha256": sample.get("image_sha256"), "question": question,
                "answer": text, "reader_status": status,
                "first_answer_top2_margin": first_margin,
                "answer_mean_logprob": statistics.mean(logprobs) if logprobs else None,
                "n_answer_tokens": len(logprobs), "n_vision_tokens": len(img_indices),
                "n_question_tokens": len(q_indices), **visual,
                "y_exact": exact, "y_f1": f1, "hidden_path": str(rel),
                "hidden_shape": list(hidden.shape), "config": config}

    with output.open("a", encoding="utf-8") as f:
        for i, sample in enumerate(samples, 1):
            row = run(sample)
            f.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
            f.flush()
            if i == 1 or i % 10 == 0 or i == len(samples):
                print(f"{i}/{len(samples)} {sample['sample_id']} {row['reader_status']} "
                      f"hidden={row['hidden_shape']}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--image-root", type=Path, required=True)
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    ap.add_argument("--device", default="npu:2")
    ap.add_argument("--attention-layer", type=int, default=18)
    ap.add_argument("--layer-start", type=int, default=12)
    ap.add_argument("--layer-end", type=int, default=24)
    ap.add_argument("--max-pixels", type=int, default=1280 * 32 * 32)
    ap.add_argument("--max-new-tokens", type=int, default=32)
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()
    args.run_dir.mkdir(parents=True, exist_ok=True)
    if args.limit is not None and args.limit < 1:
        ap.error("--limit must be positive")
    if args.layer_start > args.layer_end:
        ap.error("Invalid hidden layer range")
    collect(args)


if __name__ == "__main__":
    main()
