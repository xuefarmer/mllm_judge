"""固定四来源开发集，两序同卡，同题同序共享采样随机数，独立自然结束。"""
from i1_200_qa import *
from target_judge import prompt
import numpy as np
import os
from hashlib import sha256
P=D/'single2'
limit=32768
pilot=[2,11,93,9,90,41,157,0,3,61]
system="""你是一名公正的多模态评审。你的任务是比较两份候选回复。题面中的选项字母只属于原题，和裁判的输出标签无关。请结合原图、用户要求、指定评价标准以及供参考的补充信息，比较准确性、推理、相关性和完整性。若两者都有错误，选择错误较轻的一份。请用中文简短思考，找出一处足以区分优劣的关键差异即可，避免从头解题或重复验算。思考结束后只输出一行。若第一份回复更好，输出 Answer: A，若第二份回复更好，输出 Answer: B。"""
def parse(t):
    lines=t.strip().splitlines()
    if not lines or len(re.findall(r'(?im)^[ \t]*answer[ \t]*:',t))!=1:return None
    return {'Answer: A':'A','Answer: B':'B'}.get(lines[-1])
def jobs():
    ds=read(D/'evidence.jsonl')
    assert len(ds)==200 and [r['i'] for r in ds]==list(range(200))
    ids=pilot+[i for i in range(200) if i not in pilot]
    for i in ids:
        e=ds[i]['evidence']
        for order in ['AB']:
            for arm in (['base','i1'] if e else ['base']):
                yield dict(i=i,order=order,arms=[arm] if e else ['base','i1'],key=f'{i}-{order}-{arm}',seed=442000+i*2+int(order=='BA'),shard=part(i),pilot=i in pilot,e=e if arm=='i1' else [])
def manifest():
    paths=[Path(__file__),Path('i1_decode.py'),Path('target_judge.py'),Path('i1_speedcheck.py'),Path('i1_200_extract.py'),D/'inputs.json',D/'evidence.jsonl']
    return dict(files={str(p):sha(p) for p in paths},model=modelpath,system=system,primary='i1-base',limit=limit,pixels=262144,temperature=.85,top_k=20,top_p=.95,seed=442000,keys=[j['key'] for j in jobs()],pilot=pilot)
def encode(proc,j):
    t=ts[j['i']]
    m,ims=prompt(t,j['order'],[])
    m[0]['content']=system
    parts=m[1]['content']
    if j['e']:
        pos=next(k for k,p in enumerate(parts) if p.get('text','').startswith('\n\nResponse A:'))
        parts.insert(pos,dict(type='text',text='\n\nSupplementary visual information for reference:\n'+'\n'.join('- '+v for v in j['e'])))
    for p in parts:
        if p.get('text','').startswith('\n\nResponse A:'):p['text']='\n\n第一份候选回复\n'
        elif p.get('text','').startswith('\n\nResponse B:'):p['text']='\n\n第二份候选回复\n'
    parts[-1]['text']='\n\n请比较两份回复，第一份对应 Answer: A，第二份对应 Answer: B。'
    text=proc.apply_chat_template(m,tokenize=False,add_generation_prompt=True,enable_thinking=True)
    assert text.rstrip().endswith('<think>')
    x=proc(text=[text],images=ims,images_kwargs={'size':{**proc.image_processor.size,'longest_edge':262144}},return_tensors='pt')
    return x.to('cuda')
def decode(tok,v,eos):
    stopped=v[-1] in eos
    n=len(v)-int(stopped)
    assert n<=limit and not set(v[:n])&eos
    raw=tok.decode(v[:n],skip_special_tokens=False)
    thought,c,final=raw.partition('</think>')
    valid=bool(stopped and c and thought.strip() and '</think>' not in final and '<think>' not in raw)
    p=parse(final) if valid else None
    return dict(eos=stopped,natural_close=bool(c),thought_nonempty=bool(thought.strip()),valid=valid,think_budget_hit=not stopped and not c,truncated=not stopped,continuation=False,final=final.strip(),answer=p,tokens=n)
def run(s,mode):
    import torch
    from i1_speedcheck import setup
    from i1_decode import Decoder
    guard=lock(P.name+str(s))
    check()
    assert not (P/'STOP').exists() and json.loads((P/'manifest.json').read_text())==manifest()
    path=P/f'part{s}.jsonl'
    prev=read(path)
    done={r['key'] for r in prev}
    assert len(done)==len(prev) and all(r['valid'] for r in prev)
    js=[j for j in jobs() if j['shard']==s]
    assert done<={j['key'] for j in js}
    if mode=='full':assert (P/'PILOT_OK').exists() and all(j['key'] in done for j in js if j['pilot'])
    todo=[j for j in js if j['key'] not in done and (mode=='full' or j['pilot'])]
    if not todo:return
    proc,net=setup()
    eos=set(net.generation_config.eos_token_id)
    with torch.inference_mode(),path.open('a') as f:
        dec=Decoder(net,batch=4,capacity=40960)
        B=dec.B
        live=[None]*B
        u=torch.empty(B,limit,device='cuda')
        logits=torch.zeros(B,net.config.text_config.vocab_size,device='cuda')
        # 单输入随机数随原题和顺序冻结，解码槽的变化不改变随机数序列。
        step=0
        while todo or any(live):
            if (P/'STOP').exists():break
            for b in range(B):
                if live[b] is not None or not todo:continue
                j=todo.pop(0)
                x=encode(proc,j)
                n=x.input_ids.size(1)
                assert n+limit<=dec.capacity,(j['key'],n)
                logits[b].copy_(dec.load(x,b).logits[0,-1])
                del x
                u[b].copy_(torch.from_numpy(np.random.default_rng(j['seed']).random(limit,dtype=np.float32)))
                live[b]=dict(j=j,n=n,v=[],start=time.time())
            p,ids=logits.topk(20,dim=-1)
            prob=torch.softmax(p/.85,dim=-1)
            prob.masked_fill_(prob.cumsum(-1)-prob>=.95,0)
            cdf=prob.cumsum(-1)
            rnd=u[dec.idx,torch.tensor([len(r['v']) if r else 0 for r in live],device='cuda')]
            k=(cdf<=rnd[:,None]*cdf[:,-1:]).sum(1).clamp(max=19)
            dec.token.copy_(ids[dec.idx,k])
            for b,w in enumerate(dec.token.tolist()):
                r=live[b]
                if r is None:continue
                r['v'].append(w)
                if w not in eos and len(r['v'])<limit:continue
                j=r['j']
                meta=decode(proc.tokenizer,r['v'],eos)
                a=meta['answer']
                rec=dict(**{k:v for k,v in j.items() if k!='e'},**meta,ids=r['v'],input_tokens=r['n'],seconds=round(time.time()-r['start'],2),slot=b,gold=ts[j['i']]['gold'],pred=j['order']['AB'.index(a)] if a else None)
                print(json.dumps(rec),file=f,flush=True)
                print(time.ctime(),j['key'],'tokens',meta['tokens'],'valid',meta['valid'],'parsed',bool(a),'queued',len(todo),flush=True)
                if not meta['valid']:(P/'STOP').touch()
                live[b]=None
                dec.pos[b]=0
                dec.delta[b]=0
            if not any(live):continue
            maxpos=max(r['n']+len(r['v'])-1 for r in live if r)
            logits.copy_(dec.forward(maxpos))
            dec.pos+=1
            for b,r in enumerate(live):
                if not r:dec.pos[b]=0
            step+=1
            if step%1000==0:print(time.ctime(),'lengths',[len(r['v']) if r else 0 for r in live],flush=True)
if __name__=='__main__':
    if sys.argv[1]=='freeze':
        m=manifest()
        P.mkdir()
        (P/'manifest.json').write_text(json.dumps(m,indent=2))
        print(Counter((j['shard'],j['pilot']) for j in jobs()))
    else:run(int(sys.argv[1]),sys.argv[2])
