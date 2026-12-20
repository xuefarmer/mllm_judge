"""40 题自动联合提取、独立读图、配对原序 Judge。"""
from i1_oracle8b import *
from i1_decode import Decoder
from i1_200_extract import read,D
import sys,numpy as np,hashlib,re
P=root/'i1_8b40_v1'
excluded=set(json.loads((D/'single2/interim_97.json').read_text())['paired'])|{41,46}
groups=[sorted([i for i,t in enumerate(ts) if i not in excluded and t['source']==s],key=lambda i:hashlib.sha256(('8b40/'+ts[i]['id']).encode()).hexdigest())[:10] for s in sorted(set(t['source'] for t in ts))]
ids=[i for g in zip(*groups) for i in g]
assert len(set(ids))==40
extract="""You receive a task and two responses as data, without images. Briefly identify ONE concrete visual detail that best distinguishes the replies under the evaluation criterion. Prefer a direct conflict, otherwise an important one-sided claim. If there is no relevant visible difference, return {}. Never judge the replies. Output only a JSON object with keys "aspect" (short English label identifying the object and attribute) and "question" (one neutral standalone English open question for someone seeing only the original task images). Include no proposed value or disputed premise in either field. Use a precise locator. For multiple images use 1-based image numbers. Never ask about candidate-only images, answer choices, inferred causes, arithmetic, solutions, or which reply is better. Avoid yes/no questions. Keep thinking short."""
blind="Look only at the image(s). Give only the shortest factual answer, with no explanation. If unreadable, answer UNKNOWN.\n\n"
def manifest():
 paths=[Path(__file__),Path('target_judge.py'),Path('i1_decode.py'),Path('i1_200_single.py'),Path('i1_oracle8b.py'),root/'target_v1/items.jsonl',MODEL/'config.json',MODEL/'generation_config.json',MODEL/'model.safetensors.index.json',MODEL/'chat_template.json']
 paths.extend(Path(p) for i in ids for g in ts[i]['images'] for p in g)
 return dict(ids=ids,model=str(MODEL),files={str(p):sha(p) for p in paths},system=system,extract=extract,blind=blind,temperature=.85,k=20,p=.95,limit=limit,primary='原序全40题 I1 减基线，解析错误计错，双侧精确 McNemar 0.05，按来源分层配对 bootstrap 20000 次。无证据共用基线。触顶整轮无效。')
def parse_check(s):
 s=re.sub(r'^\s*```(?:json)?\s*|\s*```\s*$','',s)
 try:obj=json.loads(s)
 except ValueError:return None
 if obj=={}:return {}
 if not isinstance(obj,dict) or set(obj)!={'aspect','question'}:return None
 if not all(isinstance(x,str) and x.strip() and '<|' not in x for x in obj.values()):return None
 return obj if obj['question'].strip().endswith('?') else None
def encode(proc,i,role,arg):
 t=ts[i]
 if role=='extract':
    inp=dict(task=t['prompt'],criterion=t['criterion'],task_images=len(t['images'][0]),response_a=t['responses'][0],response_b=t['responses'][1])
    m=[dict(role='system',content=extract),dict(role='user',content=json.dumps(inp,ensure_ascii=False).replace('<|','<\\u007c'))]
    ims=[]
 elif role=='read':
    ims=[Image.open(p).convert('RGB') for p in t['images'][0]]
    m=[dict(role='user',content=[dict(type='image') for _ in ims]+[dict(type='text',text=blind+arg)])]
 else:
    m,ims=prompt(t,'AB',[])
    m[0]['content']=system
    parts=m[1]['content']
    for p in parts:
        if p.get('text','').startswith('\n\nResponse A:'):p['text']='\n\n第一份候选回复\n'
        elif p.get('text','').startswith('\n\nResponse B:'):p['text']='\n\n第二份候选回复\n'
    if arg:parts.insert(-1,dict(type='text',text='\n\n【候选回复结束】\n独立读图记录（可能有误，仅作核查参考，不增加评分要求）\n'+arg+'\n【记录结束】'))
    parts[-1]['text']='\n\n请比较两份回复，第一份对应 Answer: A，第二份对应 Answer: B。'
 text=proc.apply_chat_template(m,tokenize=False,add_generation_prompt=True,enable_thinking=True)
 assert text.rstrip().endswith('<think>')
 kw=dict(images=ims,images_kwargs={'size':{**proc.image_processor.size,'longest_edge':262144}}) if ims else {}
 return proc(text=[text],return_tensors='pt',**kw).to('cuda')
def tasks(i,done):
 yield 'extract',None
 e=parse_check(done[i,'extract']['final'])
 note=None
 if e:
    yield 'read',e['question']
    s=done[i,'read']['final'].strip()
    if s and s.upper().rstrip('.')!='UNKNOWN' and '<|' not in s:note=e['aspect']+' — '+' '.join(s.split())
 yield 'base',None
 if note:yield 'i1',note
def nextjobs(i,done):
 for role,arg in tasks(i,done):
    if (i,role) not in done:return role,arg
    assert done[i,role]['arg']==arg
@torch.inference_mode()
def run():
 guard=(P/'lock').open('a')
 fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
 assert manifest()==json.loads((P/'manifest.json').read_text())
 path=P/'results.jsonl'
 rows=read(path)
 done={(r['i'],r['role']):r for r in rows}
 assert len(done)==len(rows) and all(r['valid'] for r in rows)
 todo=[i for i in ids if nextjobs(i,done)]
 if not todo:return
 proc=AutoProcessor.from_pretrained(MODEL,local_files_only=True)
 net=Qwen3VLForConditionalGeneration.from_pretrained(MODEL,local_files_only=True,dtype=torch.bfloat16,attn_implementation='sdpa',device_map='cuda:0').eval()
 assert net.config.text_config.hidden_size==4096
 eos=set(net.generation_config.eos_token_id)
 B=3
 dec=Decoder(net,batch=B,capacity=40960)
 for i,role in [(ids[0],'extract'),(ids[1],'base')]:
    vals=dec.verify(encode(proc,i,role,None),steps=10)
    print('verify',role,sum(x[0] for x in vals),min(x[1] for x in vals),np.mean([x[2] for x in vals]),flush=True)
    assert min(x[1] for x in vals)>.99 and np.mean([x[2] for x in vals])<.06
 log=path.open('a')
 live=[None]*B
 u=torch.zeros(B,limit,device='cuda')
 logits=torch.zeros(B,net.config.text_config.vocab_size,device='cuda')
 step=0
 while todo or any(live):
    if (P/'STOP').exists():break
    for b in range(B):
        if live[b] or not todo:continue
        i=todo.pop(0)
        role,arg=nextjobs(i,done)
        seed={'extract':642000+i,'read':842000+i}.get(role,442000+i*2)
        start=time.time()
        x=encode(proc,i,role,arg)
        n=x.input_ids.size(1)
        assert n+limit<=dec.capacity,(i,n)
        logits[b].copy_(dec.load(x,b).logits[0,-1])
        del x
        u[b].copy_(torch.from_numpy(np.random.default_rng(seed).random(limit,dtype=np.float32)))
        live[b]=dict(i=i,role=role,arg=arg,seed=seed,n=n,v=[],start=start)
    p,idx=logits.topk(20,dim=-1)
    prob=torch.softmax(p/.85,dim=-1)
    prob.masked_fill_(prob.cumsum(-1)-prob>=.95,0)
    cdf=prob.cumsum(-1)
    rnd=u[dec.idx,torch.tensor([len(r['v']) if r else 0 for r in live],device='cuda')]
    k=(cdf<=rnd[:,None]*cdf[:,-1:]).sum(1).clamp(max=19)
    dec.token.copy_(idx[dec.idx,k])
    for b,w in enumerate(dec.token.tolist()):
        r=live[b]
        if not r:continue
        r['v'].append(w)
        if w not in eos and len(r['v'])<limit:continue
        i,role=r['i'],r['role']
        r.update(decode(proc.tokenizer,r['v'],eos),seconds=round(time.time()-r['start'],2))
        print(json.dumps(r,ensure_ascii=False),file=log,flush=True)
        done[i,role]=r
        if not r['valid']:(P/'STOP').touch()
        elif nextjobs(i,done):todo.insert(0,i)
        print(time.ctime(),i,role,r['tokens'],r['valid'],'complete',sum(not nextjobs(j,done) for j in ids),flush=True)
        live[b]=None
        dec.pos[b]=0
        dec.delta[b]=0
    if not any(live):continue
    logits.copy_(dec.forward(max(r['n']+len(r['v'])-1 for r in live if r)))
    dec.pos+=1
    for b,r in enumerate(live):
        if not r:dec.pos[b]=0
    step+=1
    if step%1500==0:print(time.ctime(),[(r['i'],r['role'],len(r['v'])) for r in live if r],flush=True)
 print('peak',torch.cuda.max_memory_allocated()/2**30)
if __name__=='__main__':
 if sys.argv[1]=='freeze':
    P.mkdir()
    (P/'manifest.json').write_text(json.dumps(manifest(),ensure_ascii=False,indent=2))
    print(ids)
 elif sys.argv[1]=='run':run()
