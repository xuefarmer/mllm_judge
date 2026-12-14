#!/usr/bin/env python3
"""对 mlx-vlm Qwen3-VL 语言模型注意力/解码层打补丁：
  1) CAP：在一次前向中，对选定 query 位置计算完整注意力分布，按 key 区段聚合（逐层 × 逐头），并保存头平均的整行；
  2) HID：记录各层输出在选定位置的隐状态（供 logit lens）；
  3) KO ：注意力屏蔽（因果扩展用）——对 q >= q_from 的 query 屏蔽指定 key 位置。
补丁只在 CAP/HID/KO 激活时生效，未激活时与原实现逐算子一致。
"""

from typing import Dict, List, Optional

import mlx.core as mx
import numpy as np

from mlx_vlm.models.qwen3_vl import language as L

_orig_attn_call = L.Attention.__call__
_orig_layer_call = L.Qwen3VLDecoderLayer.__call__


class _Capture:
    def __init__(self):
        self.active = False
        self.groups: Dict[str, np.ndarray] = {}  # 组名 → 绝对 query 位置
        self.seg_onehot: Optional[mx.array] = None  # (Lk, S) float32
        self.full_row_groups: List[str] = []  # 需要保存头平均整行的组
        self.per_query_groups: List[str] = []  # 需要保存逐 query（头平均）区段质量的组
        self.layer = 0
        self.out: Dict[str, list] = {}

    def reset(self, groups, seg_onehot, full_row_groups=(), per_query_groups=()):
        self.active = True
        self.groups = {k: np.asarray(v, dtype=np.int64) for k, v in groups.items() if len(v)}
        self.seg_onehot = seg_onehot
        self.full_row_groups = list(full_row_groups)
        self.per_query_groups = list(per_query_groups)
        self.layer = 0
        self.out = {}

    def off(self):
        self.active = False
        self.seg_onehot = None


CAP = _Capture()


class _Hidden:
    def __init__(self):
        self.active = False
        self.pos: Optional[mx.array] = None
        self.states: List[mx.array] = []

    def reset(self, pos):
        self.active = True
        self.pos = mx.array(np.asarray(pos, dtype=np.int32))
        self.states = []

    def off(self):
        self.active = False


HID = _Hidden()


class _Knockout:
    def __init__(self):
        self.active = False
        self.key_idx: Optional[np.ndarray] = None
        self.q_from = 0

    def set(self, key_idx, q_from):
        self.active = True
        self.key_idx = np.asarray(key_idx, dtype=np.int64)
        self.q_from = int(q_from)

    def off(self):
        self.active = False
        self.key_idx = None


KO = _Knockout()


def _ko_mask(L_q: int, L_k: int, offset: int, dtype):
    """返回加性掩码 (L_q, L_k)：因果 + 屏蔽。offset 为当前 query 块的绝对起点。"""
    q_abs = np.arange(offset, offset + L_q)[:, None]
    k_abs = np.arange(L_k)[None, :]
    m = np.zeros((L_q, L_k), dtype=np.float32)
    m[k_abs > q_abs] = -np.inf
    if KO.active and KO.key_idx is not None and len(KO.key_idx):
        rows = q_abs[:, 0] >= KO.q_from
        cols = np.zeros(L_k, dtype=bool)
        kk = KO.key_idx[KO.key_idx < L_k]
        cols[kk] = True
        m[np.ix_(rows, cols)] = -np.inf
    return mx.array(m).astype(dtype)


def _capture(queries: mx.array, keys: mx.array, scale: float, n_heads: int, n_kv: int):
    """queries (1,H,Lq,D) 已含 RoPE；keys (1,KV,Lk,D)。仅在单次全序列前向（无 cache）中调用。"""
    _, H, Lq, D = queries.shape
    Lk = keys.shape[2]
    rep = n_heads // n_kv
    k32 = keys[0].astype(mx.float32)  # (KV, Lk, D)
    M = CAP.seg_onehot
    layer_out = {}
    for g, idx in CAP.groups.items():
        seg_sum = None
        row_sum = None
        perq = []
        for c0 in range(0, len(idx), 64):
            sub = idx[c0:c0 + 64]
            qs = queries[0, :, mx.array(sub), :].astype(mx.float32)  # (H, n, D)
            n = len(sub)
            qs = qs.reshape(n_kv, rep, n, D)
            sc = (qs @ k32[:, None].transpose(0, 1, 3, 2)) * scale  # (KV, rep, n, Lk)
            causal = mx.array(np.arange(Lk)[None, :] > sub[:, None])  # (n, Lk)
            sc = mx.where(causal, mx.array(-np.inf, mx.float32), sc)
            if KO.active and KO.key_idx is not None and len(KO.key_idx):
                rows = sub >= KO.q_from
                if rows.any():
                    kom = np.zeros((n, Lk), dtype=bool)
                    kom[np.ix_(rows, KO.key_idx[KO.key_idx < Lk])] = True
                    sc = mx.where(mx.array(kom), mx.array(-np.inf, mx.float32), sc)
            p = mx.softmax(sc, axis=-1).reshape(H, n, Lk)
            seg = p @ M  # (H, n, S)
            s = seg.sum(axis=1)
            seg_sum = s if seg_sum is None else seg_sum + s
            if g in CAP.per_query_groups:
                perq.append(seg.mean(axis=0))  # (n, S)
            if g in CAP.full_row_groups:
                r = p.mean(axis=0).sum(axis=0)  # (Lk,)
                row_sum = r if row_sum is None else row_sum + r
        rec = {"seg_head": seg_sum / len(idx)}  # (H, S) 组内 query 平均
        if perq:
            rec["seg_perq"] = mx.concatenate(perq, axis=0)  # (nq, S)
        if row_sum is not None:
            rec["row"] = (row_sum / len(idx)).astype(mx.float16)
        mx.eval(*rec.values())
        layer_out[g] = rec
    for g, rec in layer_out.items():
        CAP.out.setdefault(g, []).append(rec)


def patched_attn_call(self, x, mask=None, cache=None, position_ids=None, position_embeddings=None):
    if not (CAP.active or KO.active):
        return _orig_attn_call(self, x, mask=mask, cache=cache, position_ids=position_ids,
                               position_embeddings=position_embeddings)
    B, Lq, D = x.shape
    queries, keys, values = self.q_proj(x), self.k_proj(x), self.v_proj(x)
    queries = self.q_norm(queries.reshape(B, Lq, self.n_heads, self.head_dim)).transpose(0, 2, 1, 3)
    keys = self.k_norm(keys.reshape(B, Lq, self.n_kv_heads, self.head_dim)).transpose(0, 2, 1, 3)
    values = values.reshape(B, Lq, self.n_kv_heads, self.head_dim).transpose(0, 2, 1, 3)
    if position_ids is None:
        off = cache.offset if cache is not None else 0
        position_ids = mx.arange(off, off + Lq)
        position_ids = mx.expand_dims(position_ids, axis=0)
        position_ids = mx.tile(position_ids, (3, 1, 1))
    if position_embeddings is None:
        queries, keys = self.rotary_emb.apply_rotary(queries, keys, position_ids, unsqueeze_dim=1)
    else:
        cos, sin = position_embeddings
        queries, keys = L.apply_multimodal_rotary_pos_emb(queries, keys, cos, sin)
    offset = 0
    if cache is not None:
        offset = int(cache.offset) if not isinstance(cache.offset, mx.array) else int(cache.offset.item())
        keys, values = cache.update_and_fetch(keys, values)
    if CAP.active and cache is None:
        _capture(queries, keys, self.scale, self.n_heads, self.n_kv_heads)
    if KO.active:
        m = _ko_mask(Lq, keys.shape[2], offset, queries.dtype)
        output = mx.fast.scaled_dot_product_attention(queries, keys, values, scale=self.scale, mask=m)
    else:
        if isinstance(mask, mx.array):
            mask = mask[..., : L.kv_sequence_length(keys)]
        output = L.scaled_dot_product_attention(queries, keys, values, cache, scale=self.scale, mask=mask)
    output = output.transpose(0, 2, 1, 3).reshape(B, Lq, -1)
    return self.o_proj(output)


def patched_layer_call(self, x, mask=None, cache=None, position_ids=None, position_embeddings=None):
    out = _orig_layer_call(self, x, mask=mask, cache=cache, position_ids=position_ids,
                           position_embeddings=position_embeddings)
    if HID.active and cache is None:
        HID.states.append(out[0, HID.pos, :])
    return out


def install():
    L.Attention.__call__ = patched_attn_call
    L.Qwen3VLDecoderLayer.__call__ = patched_layer_call
