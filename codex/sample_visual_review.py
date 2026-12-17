#!/usr/bin/env python3
"""Sample one v4 question from 5 unseen source items per benchmark for visual reference labeling."""
import argparse,json,random
from pathlib import Path

def read(p):return [json.loads(x) for x in p.read_text(encoding='utf-8').splitlines() if x.strip()]
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);p.add_argument('--seed',type=int,default=531);a=p.parse_args()
 if a.out.exists():raise SystemExit(f'Refusing overwrite: {a.out}')
 root=Path(__file__).resolve().parent
 packs=[(root/'runs/main200',root/'runs/main200/extractions_hybrid_v4.jsonl'),
        (root/'runs/mllm_replacements19',root/'runs/mllm_replacements19/extractions_hybrid_v4.jsonl')]
 samples={}; facts={}
 for run,ep in packs:
  if not ep.exists():continue
  ss={r['sample_id']:r for r in read(run/'samples.jsonl')}
  samples.update({sid:(run,s) for sid,s in ss.items()})
  for r in read(ep):
   for side in 'AB':
    for qi,q in enumerate((r['results'][side]['parsed'] or {}).get('questions',[])):
     facts.setdefault(r['benchmark'],{}).setdefault(r['sample_id'],[]).append({'question_id':f'{r["sample_id"]}|{side}|{qi}',
       'benchmark':r['benchmark'],'question':q['question'],'image_paths':ss[r['sample_id']].get('images',[ss[r['sample_id']]['image']])})
 rng=random.Random(a.seed);picked=[]
 for b in ('vlrb','mllm_pair','mmrb2','multicrit'):
  pool=[(sid,qs) for sid,qs in facts.get(b,{}).items() if qs]
  if len(pool)<5:raise ValueError(f'insufficient {b} items: {len(pool)}')
  for sid,qs in rng.sample(pool,5):picked.append(rng.choice(qs))
 picked.sort(key=lambda x:(x['benchmark'],x['question_id']))
 a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in picked),encoding='utf-8')
 print(json.dumps({'output':str(a.out),'seed':a.seed,'n':len(picked),'per_benchmark':{b:sum(x['benchmark']==b for x in picked) for b in ('vlrb','mllm_pair','mmrb2','multicrit')}},indent=2))
if __name__=='__main__':main()
