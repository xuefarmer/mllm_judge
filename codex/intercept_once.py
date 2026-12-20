"""Single-pass evidence selection. No model calls. Group both sides by original question."""
import argparse,json,math
from collections import Counter,defaultdict
from pathlib import Path
from score_reader_total import score

def select(readings,budget=.7,preview=False):
    if not 0<budget<=1:raise ValueError('budget must be in (0,1]')
    groups=defaultdict(list)
    audit=[]
    for r in readings:
        a=score(r)
        audit.append(a)
        ans=r['answer'].strip()
        a['decision']='invalid'
        if not ans or ans.upper()=='UNKNOWN' or a['status']!='answered' and not (preview and a['status']=='legacy_unverified'):
            a['decision']=a['status'] if a['status']!='answered' else 'invalid'
            continue
        if not preview and (r.get('truncated') is not False or r.get('stopped_on_eos') is not True):
            a['decision']='unverified_stop'
            continue
        if r.get('stopped_on_eos') is False or r.get('think_budget_hit') or '<think>' in ans or '</think>' in ans:
            continue
        groups[r['question'].strip(),ans].append(a)
    # Count identical question/answer evidence once, independent of A/B order.
    scores={k:min(v['total_logprob'] for v in g) for k,g in groups.items()}
    n=len(scores)
    k=max(1,round(n*budget)) if n else 0
    cutoff=sorted(scores.values(),reverse=True)[k-1] if k else None
    evidence=[]
    for key in sorted(groups):
        keep=scores[key]>=cutoff
        for a in groups[key]:a['decision']='keep' if keep else 'block'
        if keep:evidence.append(dict(question=key[0],answer=key[1]))
    return dict(evidence=evidence,audit=audit,eligible=n,kept=len(evidence),preview=preview)

def read(paths):
    for p in paths:
        with p.open() as f:
            for line in f:
                if line.strip():yield json.loads(line)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--samples',type=Path,nargs='+',required=True)
    p.add_argument('--readings',type=Path,nargs='+',required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--budget',type=float,default=.7)
    p.add_argument('--preview',action='store_true',help='Dry-run only for legacy rows without EOS metadata')
    a=p.parse_args()
    ids=[r['sample_id'] for r in read(a.samples)]
    if len(set(ids))!=len(ids):raise ValueError('Duplicate sample IDs')
    by={i:[] for i in ids};seen=set()
    for r in read(a.readings):
        if r['question_id'] in seen:raise ValueError('Duplicate question ID')
        seen.add(r['question_id']);by[r['sample_id']].append(r)
    out=[dict(sample_id=i,**select(rs,a.budget,a.preview)) for i,rs in by.items()]
    with a.output.open('x') as f:
        for row in out:print(json.dumps(row,ensure_ascii=False,allow_nan=False),file=f)
    print(len(out),len(seen),Counter(t['decision'] for r in out for t in r['audit']))
    print('unique eligible, kept, zero-evidence items',sum(r['eligible'] for r in out),sum(r['kept'] for r in out),sum(not r['kept'] for r in out))
