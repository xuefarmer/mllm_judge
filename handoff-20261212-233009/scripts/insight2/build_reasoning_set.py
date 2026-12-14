#!/usr/bin/env python3
"""Merge the batch annotations with the manual verification and build the
strict reasoning-error set.

A verified verdict (verified_batchN.jsonl) overrides the first-pass label
(ann_N.jsonl). The 15 hand-reviewed pilot items in error_annotations.jsonl are
kept as-is. Output:
  data/insight2_vlrb/error_annotations.jsonl   (all 214 items, final labels)
  data/insight2_vlrb/reasoning_pool.jsonl      (error_type == reasoning only)
  data/insight2_vlrb/reasoning_pool_stats.json
"""
import json, os, glob, sys
from collections import Counter

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, os.path.dirname(__file__))
from screen import parse_choices  # noqa: E402

B = os.path.join(ROOT, 'data/insight2_vlrb/review_batches')
D = os.path.join(ROOT, 'data/insight2_vlrb')


def load(path):
    return [json.loads(l) for l in open(path) if l.strip()]


def main():
    pilot = load(os.path.join(D, 'error_annotations.jsonl'))
    pilot_uids = {r['uid'] for r in pilot}

    final = {}
    for p in sorted(glob.glob(os.path.join(B, 'ann_*.jsonl'))):
        for r in load(p):
            final[r['uid']] = {'uid': r['uid'], 'error_type': r['error_type'],
                               'confidence': r.get('confidence'), 'first_error': r.get('first_error'),
                               'diagnosis': r.get('diagnosis'), 'verified': False}
    for p in sorted(glob.glob(os.path.join(B, 'verified_batch*.jsonl'))):
        for r in load(p):
            rec = final.get(r['uid'], {'uid': r['uid']})
            rec.update({'error_type': r['error_type'], 'diagnosis': r['diagnosis'], 'verified': True})
            final[r['uid']] = rec

    overlap = pilot_uids & set(final)
    if overlap:
        sys.exit(f'pilot 与批次标注重叠: {overlap}')

    merged = pilot + [final[u] for u in sorted(final)]
    with open(os.path.join(D, 'error_annotations.jsonl'), 'w') as f:
        for r in merged:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')

    reasoning = {r['uid'] for r in merged if r['error_type'] == 'reasoning'}

    pool = {p['uid']: p for p in load(os.path.join(D, 'pool.jsonl'))}
    dec = {r['row_id']: r for r in load(os.path.join(D, 'extra_screen_decisions.jsonl'))}
    ws = {r['row_id']: r for r in json.load(open(os.path.join(D, 'extra_worksheet.json')))}

    def astr(a):
        if not a:
            return None
        if a.get('letter'):
            return a['letter']
        return repr(a['value']) if a.get('value') is not None else None

    out = []
    missing = []
    for uid in sorted(reasoning):
        if uid in pool:
            rec = dict(pool[uid])
        else:
            rid = uid[len('vlrb_'):]
            r, d = ws.get(rid), dec.get(rid)
            if not r or not d:
                missing.append(uid)
                continue
            rec = {
                'uid': uid, 'benchmark': 'vl_rewardbench', 'sub_source': d['source'],
                'orig_id': r['qid'], 'prompt_text': '<image_0> ' + r['query'],
                'answer_type': d['format'], 'options_map': parse_choices(r['query']),
                'gt_answer': d['gt_letter'] or repr(d['gt_value']),
                'gold_response': r['pref'], 'gold_model': r['pref_model'],
                'gold_answer_extracted': astr(d['pref_ans']),
                'other_wrong_response': r['wrong'], 'other_wrong_model': r['wrong_model'],
                'other_wrong_answer': astr(d['wrong_ans']),
                'arm': 'na', 'n_wrong_only_nums': None,
                'image_paths': [os.path.abspath(r['image'])], 'n_images': 1,
            }
        rec['error_type'] = 'reasoning'
        out.append(rec)

    with open(os.path.join(D, 'reasoning_pool.jsonl'), 'w') as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')

    stats = {
        'n_annotated': len(merged),
        'label_counts': dict(Counter(r['error_type'] for r in merged)),
        'n_reasoning': len(out),
        'reasoning_by_source': dict(Counter(r['sub_source'] for r in out)),
        'reasoning_by_answer_type': dict(Counter(r['answer_type'] for r in out)),
        'reasoning_missing_source': missing,
    }
    json.dump(stats, open(os.path.join(D, 'reasoning_pool_stats.json'), 'w'),
              ensure_ascii=False, indent=2)
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
