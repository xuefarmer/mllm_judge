"""Generate a separate score ledger. Higher is better. Does not drop or gate rows."""
import argparse,json,math
from pathlib import Path

def score(r):
    state=r.get('reader_status')
    if r.get('truncated'):state='truncated'
    if not state:
        a=r['answer'].strip()
        state='blank' if not a else 'abstain' if a.upper()=='UNKNOWN' else 'legacy_unverified'
    lp=r.get('answer_mean_logprob');n=r.get('n_answer_tokens')
    value=None
    if state in ('answered','legacy_unverified'):
        if not isinstance(n,int) or n<=0 or lp is None or not math.isfinite(lp) or lp>0:
            raise ValueError('Invalid score inputs for '+r['question_id'])
        value=n*lp
    return dict(question_id=r['question_id'],sample_id=r['sample_id'],status=state,total_logprob=value)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('inputs',nargs='+',type=Path)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    data=[score(json.loads(line)) for path in args.inputs for line in path.read_text().splitlines() if line.strip()]
    assert len(data)==len({a['question_id'] for a in data})
    with args.output.open('x') as f:
        for a in data:print(json.dumps(a,allow_nan=False),file=f)
