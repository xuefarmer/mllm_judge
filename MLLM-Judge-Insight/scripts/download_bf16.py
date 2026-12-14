#!/usr/bin/env python3
"""下载 mlx-community/Qwen3-VL-8B-Instruct-bf16（无损 bf16，非量化）到项目 models/ 目录。

走 ModelScope 国内镜像（实测单连接 6.2 MiB/s，hf-mirror 仅 0.5 MiB/s）；
仓库文件清单与大小同 HF 原版逐字节一致。4 个大分片并发，支持断点续传与大小校验。
用法：env/bin/python scripts/download_bf16.py
"""

import concurrent.futures
import json
import os
import subprocess
import sys
import time
import urllib.request

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEST = os.path.join(BASE, "models", "Qwen3-VL-8B-Instruct-bf16")
REPO = "mlx-community/Qwen3-VL-8B-Instruct-bf16"
MS_API = f"https://www.modelscope.cn/api/v1/models/{REPO}/repo/files?Revision=master"
RESOLVE = f"https://www.modelscope.cn/models/{REPO}/resolve/master"

# tree API 不可用时的兜底清单（字节）
FALLBACK = {
    ".gitattributes": 0,
    "README.md": 0,
    "added_tokens.json": 0,
    "chat_template.jinja": 0,
    "chat_template.json": 0,
    "config.json": 0,
    "generation_config.json": 0,
    "merges.txt": 1_672_000,
    "model-00001-of-00004.safetensors": 5_283_000_000,
    "model-00002-of-00004.safetensors": 5_301_000_000,
    "model-00003-of-00004.safetensors": 5_360_000_000,
    "model-00004-of-00004.safetensors": 1_588_000_000,
    "model.safetensors.index.json": 60_000,
    "preprocessor_config.json": 0,
    "special_tokens_map.json": 0,
    "tokenizer.json": 11_420_000,
    "tokenizer_config.json": 0,
    "video_preprocessor_config.json": 0,
    "vocab.json": 2_780_000,
}


def get_manifest():
    try:
        req = urllib.request.Request(MS_API, headers={"User-Agent": "curl/8"})
        with urllib.request.urlopen(req, timeout=30) as r:
            data = json.load(r)
        out = {}
        for x in data.get("Data", {}).get("Files", []):
            p = x.get("Path", "")
            s = x.get("Size", 0) or 0
            out[p] = s
        if out:
            print(f"[manifest] ModelScope API: {len(out)} files, "
                  f"{sum(out.values())/1024**3:.2f} GiB", flush=True)
            return out
    except Exception as e:
        print(f"[manifest] ModelScope API failed ({e}), using fallback", flush=True)
    return dict(FALLBACK)


def download(item):
    name, expected = item
    out = os.path.join(DEST, os.path.basename(name))
    url = f"{RESOLVE}/{name}"

    if expected and os.path.exists(out) and os.path.getsize(out) == expected:
        return name, "skipped", os.path.getsize(out), 0.0

    t0 = time.time()
    # 直接写目标路径：不使用临时文件 + rename（沙箱禁止跨路径原子操作）。
    # 已存在且不完整时用 curl -C - 断点续传；curl 自带 --retry 处理抖动。
    resume = os.path.exists(out) and expected and os.path.getsize(out) < expected
    cmd = ["curl", "-sSL", "--retry", "5", "--retry-delay", "2",
           "--connect-timeout", "30", "--max-time", "7200"]
    if resume:
        cmd += ["-C", "-"]
    cmd += ["-o", out, url]
    print(f"[start ] {name} ({expected/1024**2:.1f} MiB)"
          + (" [resume]" if resume else ""), flush=True)

    for attempt in range(3):
        p = subprocess.run(cmd, capture_output=True, text=True)
        if p.returncode == 0:
            break
        print(f"[retry ] {name} attempt {attempt+1}: {p.stderr.strip()[:200]}",
              flush=True)
        time.sleep(3)
    else:
        return name, "FAILED", 0, time.time() - t0

    size = os.path.getsize(out) if os.path.exists(out) else 0
    ok = (expected == 0 or size == expected)
    dt = time.time() - t0
    print(f"[{'ok' if ok else 'BAD'}] {name}: {size/1024**2:.1f} MiB "
          f"in {dt/60:.1f} min", flush=True)
    return name, "ok" if ok else "SIZE_MISMATCH", size, dt


def main():
    os.makedirs(DEST, exist_ok=True)
    manifest = get_manifest()
    large = [(k, v) for k, v in manifest.items() if k.endswith(".safetensors")]
    small = [(k, v) for k, v in manifest.items() if not k.endswith(".safetensors")]
    print(f"[plan  ] dest={DEST}", flush=True)
    print(f"[plan  ] {len(small)} small files, {len(large)} safetensors "
          f"({sum(v for _, v in large)/1024**3:.2f} GiB)", flush=True)

    t0 = time.time()
    results = []
    # 小文件串行，快且避免并发抖动
    for item in small:
        results.append(download(item))
    # 大分片并发 4
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        results.extend(list(ex.map(download, large)))

    print("\n=== 校验 ===", flush=True)
    bad = []
    total = 0
    for name, status, size, _ in sorted(results):
        total += size
        if status not in ("ok", "skipped"):
            bad.append((name, status, size))
        print(f"  {status:14s} {size/1024**2:>9.2f} MiB  {name}", flush=True)
    print(f"  TOTAL {total/1024**3:.2f} GiB, elapsed {(time.time()-t0)/60:.1f} min",
          flush=True)
    if bad:
        print(f"FAILED: {bad}", flush=True)
        sys.exit(1)
    print("ALL FILES OK", flush=True)


if __name__ == "__main__":
    main()
