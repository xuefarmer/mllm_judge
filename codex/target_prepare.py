from pathlib import Path
import json,hashlib,re,collections
import pyarrow.parquet as pq
import pyarrow.compute as pc
root=Path(__file__).resolve().parent
out=root/'runs/target_v1'
data=root.parent.parent/'mllm_as_a_judge/data'
def read(p):return list(map(json.loads,p.open()))
def digest(t):return hashlib.sha256(t.encode()).hexdigest()
def save(name,r):
    with (out/name).open('x') as f:
        for v in r:print(json.dumps(v,ensure_ascii=False),file=f)
def prepare():
    mm={}
    for p in sorted((data/'MMRB2/reasoning').glob('test-*parquet')):
        for b in pq.ParquetFile(p).iter_batches(batch_size=8,columns=['pair_id','prompt_images','response_a_images','response_b_images']):
            for sid,*counts in zip(b.column(0).to_pylist(),*[pc.list_value_length(b.column(i)).to_pylist() for i in (1,2,3)]):
                mm['mmrb2:reasoning:'+sid]=[n or 0 for n in counts]
    crit={}
    for typ,fn in [('open_ended','openEnded'),('reasoning','reasoning')]:
        for r in read(data/f'Multi-Crit/files/multi-crit-{fn}-flatten.jsonl'):
            crit['multicrit:'+typ+':'+str(r['question_id'])]=r['criterion']
    groups=collections.defaultdict(list);reader=collections.defaultdict(list)
    for sub in ['main200','mllm_replacements19']:
        base=root/'runs'/sub
        bench=pq.read_table(base/'benchmark.parquet').to_pylist()
        for r in read(base/'samples.jsonl'):
            sid=r['sample_id'];b=bench[r['row_index']];assert b['id']==sid
            imgs=[str(base/i) for i in r['images']]
            n,a,c=mm[sid] if r['source']=='mmrb2' else [1,0,0]
            assert n>0 and n+a+c==len(imgs),(sid,n,a,c,len(imgs))
            if r['source']=='mmrb2':
                for txt,num in zip([r['question'],*b['response']],[n,a,c]):
                    refs=list(map(int,re.findall(r'<image_(\d+)>',txt)))
                    assert refs==list(range(num)),(sid,refs,num)
            groups[r['source']].append(dict(id=sid,source=r['source'],gold=r['gold'],prompt=r['question'],responses=b['response'],criterion=crit[sid] if r['source']=='multicrit' else None,images=[imgs[:n],imgs[n:n+a],imgs[n+a:]]))
        for r in read(base/'readings_v4_262144.jsonl'):reader[r['sample_id']].append(r)
    assert len(groups)==4 and all(len(v)==50 for v in groups.values())
    for g in groups.values():g.sort(key=lambda r:digest('pilot-20261217:'+r['id']))
    samples=[g[i] for i in range(50) for g in groups.values()]
    tasks=[]
    for sample in samples:
        ims=sample['images'][0];sid=sample['id']
        for r in reader[sid]:
            tasks.append({**{k:r[k] for k in ['sample_id','question_id','question','side','benchmark']},'images':ims,'image':ims[0],'image_sha256':digest(''.join(Path(i).stem for i in ims))})
    assert len(set(r['question_id'] for r in tasks))==len(tasks)==475
    pilot=samples[:16];ids={r['id'] for r in pilot}
    out.mkdir(exist_ok=False)
    save('items.jsonl',samples);save('tasks.jsonl',tasks);save('pilot.jsonl',pilot);save('pilot_tasks.jsonl',[t for t in tasks if t['sample_id'] in ids])
    print([(r['source'],len(reader[r['id']]),list(map(len,r['images']))) for r in pilot])
if __name__=='__main__':prepare()
