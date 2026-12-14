#!/usr/bin/env python3
"""Mine the remaining mathverse/mmmu_pro rows of VL-RewardBench (not in the
original 187-row worksheet) and run the same validity screening as screen.py.

Output: data/insight2_vlrb/extra_worksheet.json      (all mined rows, worksheet format)
        data/insight2_vlrb/extra_screen_decisions.jsonl
        images written to data/insight2_vlrb/images/
"""
import json, re, os, sys
import pyarrow.parquet as pq

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, os.path.dirname(__file__))
from screen import verify  # noqa: E402

PQ = os.path.join(ROOT, 'data/vl_rewardbench/data/test-00000-of-00001.parquet')
WS = os.path.join(ROOT, 'data/insight2_vlrb/screen_worksheet.json')
OUT_WS = os.path.join(ROOT, 'data/insight2_vlrb/extra_worksheet.json')
OUT_DEC = os.path.join(ROOT, 'data/insight2_vlrb/extra_screen_decisions.jsonl')
IMGDIR = os.path.join(ROOT, 'data/insight2_vlrb/images')

def main():
    used = {r['qid'] for r in json.load(open(WS))}
    t = pq.read_table(PQ, columns=['id', 'query', 'response', 'image', 'human_ranking', 'models', 'ground_truth'])
    rows, seen_base = [], set()
    for i in range(t.num_rows):
        rid = t['id'][i].as_py()
        if not (rid.startswith('mathverse') or rid.startswith('mmmu_pro')):
            continue
        base = re.sub(r'-\d+$', '', rid)
        if base in used or rid in used or base in seen_base:
            continue
        seen_base.add(base)
        models = t['models'][i].as_py()
        ranking = t['human_ranking'][i].as_py()
        resps = t['response'][i].as_py()
        if len(models) != 2 or len(resps) != 2 or len(ranking) != 2:
            continue
        if ranking[0] == ranking[1]:
            continue  # tie -> no clear wrong/pref
        wi, pi = (0, 1) if ranking[0] > ranking[1] else (1, 0)
        img = t['image'][i].as_py()
        ext = '.png'
        path = os.path.join(IMGDIR, rid + ext)
        payload = img['bytes'] if isinstance(img, dict) and 'bytes' in img else img
        with open(path, 'wb') as f:
            f.write(payload)
        rows.append({
            'qid': base, 'row_id': rid,
            'source': 'mathverse' if rid.startswith('mathverse') else 'mmmu_pro',
            'gt': t['ground_truth'][i].as_py(),
            'image': os.path.relpath(path, ROOT),
            'query': t['query'][i].as_py(),
            'wrong': resps[wi], 'pref': resps[pi],
            'wrong_model': models[wi], 'pref_model': models[pi],
        })

    decisions, kept = [], []
    for r in rows:
        keep, reasons, audit = verify(r)
        decisions.append({'row_id': r['row_id'], 'qid': r['qid'], 'source': r['source'],
                          'keep': keep, 'drop_reasons': reasons,
                          'gt_letter': audit['gt_letter'], 'gt_value': audit['gt_value'],
                          'wrong_ans': audit['wrong_ans'], 'pref_ans': audit['pref_ans'],
                          'format': audit['format']})
        if keep:
            kept.append(r['row_id'])
    json.dump(rows, open(OUT_WS, 'w'), ensure_ascii=False, indent=1)
    with open(OUT_DEC, 'w') as f:
        for d in decisions:
            f.write(json.dumps(d, ensure_ascii=False) + '\n')
    from collections import Counter
    print(json.dumps({
        'mined': len(rows),
        'keep': len(kept),
        'drop': len(rows) - len(kept),
        'drop_reasons': dict(Counter(x for d in decisions for x in d['drop_reasons'])),
        'kept_by_source': dict(Counter(d['source'] for d in decisions if d['keep'])),
        'kept_by_format': dict(Counter(d['format'] for d in decisions if d['keep'])),
    }, ensure_ascii=False, indent=2))

if __name__ == '__main__':
    main()
