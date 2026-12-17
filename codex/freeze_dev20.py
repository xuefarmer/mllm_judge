#!/usr/bin/env python3
"""Select a separate 20-item, source-diverse extraction development set."""
import argparse, json
from pathlib import Path
import freeze_roster as fr

ROOT = fr.ROOT

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=ROOT/'codex/roster_i1_dev20.jsonl')
    p.add_argument('--seed',type=int,default=20261218)
    p.add_argument('--data-root',type=Path,default=fr.subset.DATA_ROOT)
    a=p.parse_args()
    if a.out.exists(): p.error(f'Refusing to overwrite: {a.out}')
    fr.subset.DATA_ROOT=a.data_root
    excluded=fr.seen_ids() | {r['item_id'] for r in fr.read_jsonl(ROOT/'codex/roster_i1_200.jsonl')}
    def pick(rows,n,seed): return fr.sample(rows,n,seed,excluded)
    chosen=[]
    chosen += pick(fr.subset.load_vlrb_rows(),5,a.seed)
    # Pair benchmark includes C/None labels; this pilot's pairwise Judge parser
    # evaluates only A/B, so require the adapter to expose an A/B gold here.
    import sys
    sys.path.insert(0, str(ROOT / 'insight2_eval'))
    from direct_judge_eval import load_items
    mrows=fr.subset.load_mllm_rows()
    eligible={r['item_id'] for r in load_items('mllm_pair') if r.get('gold') in ('A','B')}
    chosen += pick([r for r in mrows if r['item_id'] in eligible],5,a.seed+1)
    chosen += pick([r for r in fr.subset.load_mmrb2_rows() if r['config']=='reasoning'],5,a.seed+2)
    mc=fr.subset.load_multicrit_rows()
    chosen += pick([r for r in mc if r['split']=='open_ended'],3,a.seed+3)
    chosen += pick([r for r in mc if r['split']=='reasoning'],2,a.seed+4)
    chosen.sort(key=lambda r:(r['benchmark'],r['stratum'],r['item_id']))
    a.out.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in chosen),encoding='utf-8')
    from collections import Counter
    print(json.dumps({'out':str(a.out),'seed':a.seed,'n':len(chosen),
        'by_benchmark':dict(Counter(r['benchmark'] for r in chosen)),
        'by_stratum':dict(Counter(r['stratum'] for r in chosen))},indent=2))
if __name__=='__main__': main()
