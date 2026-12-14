#!/usr/bin/env python3
"""insight2 / VL-RewardBench: build the round-2 formal pool from screening decisions.

Input : data/insight2_vlrb/screen_worksheet.json
        data/insight2_vlrb/screen_decisions.jsonl  (keep==True rows enter the pool)
Output: data/insight2_vlrb/pool.jsonl
        data/insight2_vlrb/pool_stats.json

Schema mirrors data/formal/formal_pool.jsonl (round 1) where applicable.
Round-2 specifics: candidates are the VL-RewardBench wrong/pref pair (no self
generation); arm = proxy_pos/proxy_zero (n_wrong_only_nums >= 1 / == 0).
"""
import json, re, os, sys, hashlib, struct
from collections import Counter

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
WS = os.path.join(ROOT, 'data/insight2_vlrb/screen_worksheet.json')
DEC = os.path.join(ROOT, 'data/insight2_vlrb/screen_decisions.jsonl')
OUT_POOL = os.path.join(ROOT, 'data/insight2_vlrb/pool.jsonl')
OUT_STATS = os.path.join(ROOT, 'data/insight2_vlrb/pool_stats.json')

sys.path.insert(0, os.path.dirname(__file__))
from screen import parse_choices  # noqa: E402

def png_size(path):
    with open(path, 'rb') as f:
        head = f.read(26)
    if head[:8] == b'\x89PNG\r\n\x1a\n' and head[12:16] == b'IHDR':
        w, h = struct.unpack('>II', head[16:24])
        return [w, h]
    return None

def main():
    ws_list = json.load(open(WS))
    # worksheet contains a few fully-identical duplicate rows (same row_id, same
    # wrong/pref content, from the source benchmark); keep one copy each.
    seen_key, ws = set(), {}
    n_dedup = 0
    for r in ws_list:
        key = (r['row_id'], r['wrong'], r['pref'])
        if key in seen_key:
            n_dedup += 1
            continue
        seen_key.add(key)
        if r['row_id'] not in ws:  # near-identical dup rows: keep first occurrence
            ws[r['row_id']] = r
    kept, seen_rid = [], set()
    for l in open(DEC):
        d = json.loads(l)
        if d['keep'] and d['row_id'] not in seen_rid and d['row_id'] in ws:
            seen_rid.add(d['row_id'])
            kept.append(d)
    pool = []
    for d in kept:
        r = ws[d['row_id']]
        img = os.path.join(ROOT, r['image'])
        with open(img, 'rb') as f:
            sha = hashlib.sha1(f.read()).hexdigest()
        choices = parse_choices(r['query'])
        gt_answer = d['gt_letter'] if d['gt_letter'] else repr(d['gt_value'])
        wrong_ans = d['wrong_ans']['letter'] or (repr(d['wrong_ans']['value']) if d['wrong_ans']['value'] is not None else None)
        pref_ans = d['pref_ans']['letter'] or (repr(d['pref_ans']['value']) if d['pref_ans']['value'] is not None else None)
        pool.append({
            'uid': f"vlrb_{d['row_id']}",
            'benchmark': 'vl_rewardbench',
            'sub_source': d['source'],
            'orig_id': d['qid'],
            'prompt_text': '<image_0> ' + r['query'],
            'answer_type': d['format'],
            'options_map': choices,
            'gt_answer': gt_answer,
            'gt_note': 'VL-RewardBench ground_truth; verified by scripts/insight2/screen.py',
            'gold_response': r['pref'],
            'gold_model': r['pref_model'],
            'gold_answer_extracted': pref_ans,
            'other_wrong_response': r['wrong'],
            'other_wrong_model': r['wrong_model'],
            'other_wrong_answer': wrong_ans,
            'arm': d['arm'],
            'n_wrong_only_nums': d['n_wrong_only_nums'],
            'human_ranking_xcheck': d['xcheck_human_ranking'],
            'image_paths': [img],
            'image_sha1': [sha],
            'image_sizes': [png_size(img)],
            'n_images': 1,
        })
    pool.sort(key=lambda x: x['uid'])
    with open(OUT_POOL, 'w') as f:
        for p in pool:
            f.write(json.dumps(p, ensure_ascii=False) + '\n')

    qc = Counter(p['orig_id'] for p in pool)
    stats = {
        'n_pool': len(pool),
        'n_worksheet_dup_rows_removed': n_dedup,
        'by_source': dict(Counter(p['sub_source'] for p in pool)),
        'by_answer_type': dict(Counter(p['answer_type'] for p in pool)),
        'by_arm': dict(Counter(p['arm'] for p in pool)),
        'xcheck': dict(Counter(str(p['human_ranking_xcheck']) for p in pool)),
        'n_dup_orig_ids': sum(1 for q, c in qc.items() if c > 1),
        'dup_orig_ids': sorted(q for q, c in qc.items() if c > 1),
        'wrong_models': dict(Counter(p['other_wrong_model'] for p in pool)),
        'gold_models': dict(Counter(p['gold_model'] for p in pool)),
    }
    json.dump(stats, open(OUT_STATS, 'w'), ensure_ascii=False, indent=2)
    print(json.dumps(stats, ensure_ascii=False, indent=2))

if __name__ == '__main__':
    main()
