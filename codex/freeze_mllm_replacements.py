#!/usr/bin/env python3
"""Select A/B-scorable MLLM pair replacements for unscorable main-roster rows."""
import argparse,json,sys
from pathlib import Path
import freeze_roster as fr
ROOT=fr.ROOT
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,default=ROOT/'codex/roster_mllm_replacements19.jsonl');p.add_argument('--n',type=int,default=19);p.add_argument('--seed',type=int,default=20261219);p.add_argument('--data-root',type=Path,default=fr.subset.DATA_ROOT);a=p.parse_args()
 if a.out.exists():p.error(f'Refusing overwrite: {a.out}')
 fr.subset.DATA_ROOT=a.data_root
 excluded=fr.seen_ids()|{r['item_id'] for r in fr.read_jsonl(ROOT/'codex/roster_i1_200.jsonl')}
 sys.path.insert(0,str(ROOT/'insight2_eval'));from direct_judge_eval import load_items
 eligible={r['item_id'] for r in load_items('mllm_pair') if r.get('gold') in ('A','B')}
 pool=[r for r in fr.subset.load_mllm_rows() if r['item_id'] in eligible and r['item_id'] not in excluded]
 picked=fr.sample(pool,a.n,a.seed,set())
 a.out.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in picked),encoding='utf-8')
 print(json.dumps({'out':str(a.out),'count':len(picked),'strata':{k:sum(r['stratum']==k for r in picked) for k in sorted({r['stratum'] for r in picked})}},indent=2))
if __name__=='__main__':main()
