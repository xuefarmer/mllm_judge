#!/usr/bin/env python3
"""Relate blind-reader correctness to continuous confidence/attention signals."""
import argparse,json,math,random,re
from collections import defaultdict
from pathlib import Path

SIGNALS=('first_answer_top2_margin','answer_mean_logprob','prefill_selectivity','prefill_image_share')
def norm(x): return re.sub(r'[^a-z0-9]+',' ',str(x).casefold()).strip()
def auc(scores,labels):
    pos=[s for s,y in zip(scores,labels) if y==1]; neg=[s for s,y in zip(scores,labels) if y==0]
    if not pos or not neg:return None
    return sum((a>b)+.5*(a==b) for a in pos for b in neg)/(len(pos)*len(neg))

def spearman(scores,labels):
    def ranks(xs):
        order=sorted(range(len(xs)),key=lambda i:xs[i]);out=[0.0]*len(xs);i=0
        while i<len(order):
            j=i+1
            while j<len(order) and xs[order[j]]==xs[order[i]]:j+=1
            rank=(i+1+j)/2
            for k in range(i,j):out[order[k]]=rank
            i=j
        return out
    x,y=ranks(scores),ranks(labels);mx=sum(x)/len(x);my=sum(y)/len(y)
    vx=sum((v-mx)**2 for v in x);vy=sum((v-my)**2 for v in y)
    return sum((u-mx)*(v-my) for u,v in zip(x,y))/math.sqrt(vx*vy) if vx and vy else None

def summarize_signal(rs,sig,rng,nboot):
    valid=[r for r in rs if isinstance(r.get(sig),(int,float)) and math.isfinite(r[sig])]
    if not valid:return {'n':0}
    scores=[float(r[sig]) for r in valid]; ys=[r['correct'] for r in valid]
    order=sorted(range(len(valid)),key=lambda i:scores[i],reverse=True)
    curve=[]; retained=[]; err=0
    for rank,i in enumerate(order,1):
        retained.append(i);err+=1-ys[i]
        if rank==len(order) or rank in {max(1,round(len(order)*f)) for f in (.1,.2,.3,.4,.5,.6,.7,.8,.9)}:
            curve.append({'coverage':rank/len(order),'risk':err/rank})
    itemids=sorted({r['sample_id'] for r in valid}); byid={iid:[r for r in valid if r['sample_id']==iid] for iid in itemids}
    draws=[]
    for _ in range(nboot):
        picked=[rng.choice(itemids) for _ in itemids]
        boot=[r for iid in picked for r in byid[iid]]
        by=[r for r in boot if isinstance(r.get(sig),(int,float)) and math.isfinite(r[sig])]
        if by and len({r['correct'] for r in by})>1:
            draws.append(auc([float(r[sig]) for r in by],[r['correct'] for r in by]))
    draws.sort()
    return {'n':len(valid),'n_items':len(itemids),'auroc_correctness':auc(scores,ys),
      'spearman_correctness':spearman(scores,ys),
      'auroc_item_cluster_bootstrap_95ci':[draws[int(.025*len(draws))],draws[min(len(draws)-1,int(.975*len(draws)))]] if draws else None,
      'risk_coverage_top_score':curve,'random_retention_expected_risk':1-sum(ys)/len(ys)}
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--readings',type=Path,required=True);p.add_argument('--labels',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--seed',type=int,default=417)
    p.add_argument('--bootstrap',type=int,default=4000);p.add_argument('--include-moderate',action='store_true');a=p.parse_args()
    readings=[json.loads(x) for x in a.readings.read_text().splitlines() if x.strip()]
    labels=[json.loads(x) for x in a.labels.read_text().splitlines() if x.strip()]
    idx={r['question_id']:r for r in labels}
    if len(idx)!=len(labels):raise ValueError('duplicate question_id labels')
    merged=[]; excluded_uncertain=0
    for r in readings:
      lab=idx.get(r['question_id'])
      if lab is None: continue
      if lab.get('label_status') not in {'clear','clear_visual_limitation'} and not a.include_moderate:
          excluded_uncertain+=1;continue
      pred=norm(r.get('answer','')); accepted={norm(x) for x in lab.get('accepted_answers',[])}
      if not accepted: raise ValueError(f'no accepted_answers: {r["question_id"]}')
      correct=int(pred in accepted)
      merged.append({**r,'correct':correct,'benchmark':lab['benchmark']})
    if not merged:raise ValueError('no joined labels')
    rng=random.Random(a.seed)
    groups={'all':merged}
    for b in sorted({r['benchmark'] for r in merged}):groups[b]=[r for r in merged if r['benchmark']==b]
    report={'n_labeled_used':len(merged),'n_labeled_uncertain_excluded':excluded_uncertain,
      'gold_source':'assistant-authored visual answers; see label provenance','groups':{}}
    for name,rs in groups.items():
      g={'n':len(rs),'accuracy':sum(r['correct'] for r in rs)/len(rs),'signals':{}}
      for sig in SIGNALS:
        g['signals'][sig]=summarize_signal(rs,sig,rng,a.bootstrap)
      report['groups'][name]=g
    a.output.write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    print(json.dumps({'output':str(a.output),'n':len(merged),'groups':{k:v['n'] for k,v in report['groups'].items()}},indent=2))
if __name__=='__main__':main()
