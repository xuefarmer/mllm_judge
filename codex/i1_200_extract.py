"""四来源固定开发集，提取结果和旧记录分开保存。"""
from decomposer_tokens import out,modelpath
from pair_extract import items,root
from pathlib import Path
from hashlib import sha256
from collections import Counter
import json,sys,fcntl,time
D=root/'i1_200_rewrite1'
old=root/'mllm_pair_joint442'
ts=items()
def read(p):return list(map(json.loads,p.open())) if p.exists() else []
def sha(p):return sha256(p.read_bytes()).hexdigest()
def part(i):return (i//4+i%4)%2
def freeze():
    assert Counter(t['source'] for t in ts)==dict.fromkeys(['vlrb','multicrit','mmrb2','mllm_pair'],50)
    assert len(set(t['id'] for t in ts))==200
    assert all(t['gold'] in ['A','B'] and t['images'][0] for t in ts)
    paths=[Path(__file__),root/'target_v1/items.jsonl',out/'instructions.json',old/'extractions.jsonl',old/'reader.jsonl',root/'target200_v2/reader.jsonl',*sorted((out/'joint1/step-442').glob('adapter*'))]
    return dict(files={str(p):sha(p) for p in paths},images={p:sha(Path(p)) for t in ts for g in t['images'] for p in g},model=modelpath)
def lock(name):
    f=(D/(name+'.lock')).open('a')
    fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
    return f
def check():
    assert freeze()==json.loads((D/'inputs.json').read_text())
def extract(s):
    guard=lock('extract'+str(s))
    check()
    import torch
    from peft import PeftModel
    from transformers import AutoTokenizer,Qwen3VLForConditionalGeneration
    tok=AutoTokenizer.from_pretrained(modelpath,local_files_only=True,padding_side='left')
    instr=json.loads((out/'instructions.json').read_text())['i1_v2']
    path=D/f'extract{s}.jsonl'
    seen={(r['i'],r['side']) for r in read(path)}
    rows=[]
    for i,t in enumerate(ts):
        if t['source']=='mllm_pair' or part(i)!=s:continue
        for side,r in zip('AB',t['responses']):
            if (i,side) in seen:continue
            u=json.dumps(dict(user_question=t['prompt'],candidate_response=r),ensure_ascii=False,separators=(',',':')).replace('<|','<\\u007c')
            msg=tok.apply_chat_template([dict(role='system',content=instr),dict(role='user',content=u)],tokenize=False,add_generation_prompt=True,enable_thinking=False)
            if msg.rstrip().endswith('<think>'):msg+='</think>\n\n'
            assert msg.rstrip().endswith('</think>')
            rows.append((i,t['id'],side,tok.encode(msg,add_special_tokens=False)))
    rows.sort(key=lambda r:len(r[-1]))
    if not rows:return
    net=Qwen3VLForConditionalGeneration.from_pretrained(modelpath,local_files_only=True,device_map='cuda:0',dtype=torch.bfloat16,attn_implementation='sdpa')
    net=PeftModel.from_pretrained(net,str(out/'joint1/step-442'),is_trainable=False).merge_and_unload().eval()
    with path.open('a') as f,torch.inference_mode():
        while rows:
            n=min(16,len(rows))
            while n>1 and n*(len(rows[n-1][-1])+768)>15500:n-=1
            batch,rows=rows[:n],rows[n:]
            x=tok.pad([dict(input_ids=v) for _,_,_,v in batch],padding=True,return_tensors='pt').to('cuda')
            seq=net.generate(**x,max_new_tokens=768,do_sample=False,pad_token_id=tok.pad_token_id,eos_token_id=tok.eos_token_id,use_cache=True)
            for (i,sid,side,_),v in zip(batch,seq[:,x.input_ids.shape[1]:].tolist()):
                stop=tok.eos_token_id in v
                if stop:v=v[:v.index(tok.eos_token_id)]
                raw=tok.decode(v,skip_special_tokens=False).strip()
                r=dict(i=i,id=sid,side=side,raw=raw,truncated=not stop,tokens=len(v),status='invalid' if stop else 'truncated')
                if stop:
                    try:
                        qs=json.loads(raw)['questions']
                        if isinstance(qs,list) and len(qs)<=4 and all(isinstance(a,dict) and all(isinstance(a.get(k),str) and a[k].strip() for k in ('claim','question')) and a['question'].strip().endswith('?') for a in qs):
                            r.update(qs=qs,status='ok' if qs else 'empty')
                    except (ValueError,KeyError,TypeError):pass
                print(json.dumps(r),file=f,flush=True)
            print(time.ctime(),'remaining',len(rows),flush=True)
if __name__=='__main__':
    if sys.argv[1]=='init':
        m=freeze()
        D.mkdir()
        (D/'inputs.json').write_text(json.dumps(m,indent=2))
        print(len(m['images']),Counter((part(i),t['source']) for i,t in enumerate(ts)))
    else:extract(int(sys.argv[1]))
