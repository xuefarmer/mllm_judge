"""8B 单次原序诊断。仅在 codex 下运行，不使用旧模型输出。"""
import time,json,torch,fcntl
from pathlib import Path
from PIL import Image
from i1_200_single import ts,system,prompt,decode,limit,sha,root
from transformers import AutoProcessor,Qwen3VLForConditionalGeneration
MODEL=Path('/media/data6/xuejj/Qwen3-VL-8B-Thinking')
P=root/'oracle8b_v1'
cases={41:('Female share','What percentage is labeled for females in the pie chart?','53.5%','Chart type — Pie chart'),
       46:('Image 2 viewer-right ear tip label',"Which label is at the tip of the ear on the viewer's right in the second image?",'A','Image 2 cat color — White')}
def main():
 guard=(P/'run.lock').open('a')
 fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
 paths=[Path(__file__),Path('target_judge.py'),Path('i1_200_single.py'),root/'target_v1/items.jsonl',MODEL/'config.json',MODEL/'generation_config.json',MODEL/'model.safetensors.index.json']
 paths.extend(Path(p) for i in cases for imgs in ts[i]['images'] for p in imgs)
 meta=dict(model=str(MODEL),cases=cases,system=system,files={str(p):sha(p) for p in paths},limit=limit,pixels=262144)
 with (P/'manifest.json').open('x') as f:json.dump(meta,f,ensure_ascii=False,indent=2)
 proc=AutoProcessor.from_pretrained(MODEL,local_files_only=True)
 net=Qwen3VLForConditionalGeneration.from_pretrained(MODEL,local_files_only=True,dtype=torch.bfloat16,attn_implementation='sdpa',device_map='cuda:0').eval()
 assert net.config.text_config.hidden_size==4096 and Path(net.config._name_or_path)==MODEL
 eos=set(net.generation_config.eos_token_id)
 log=(P/'results.jsonl').open('x')
 @torch.inference_mode()
 def gen(i,role,msg,ims,seed,note=None):
    text=proc.apply_chat_template(msg,tokenize=False,add_generation_prompt=True,enable_thinking=True)
    assert text.rstrip().endswith('<think>')
    x=proc(text=[text],images=ims,images_kwargs={'size':{**proc.image_processor.size,'longest_edge':262144}},return_tensors='pt').to('cuda')
    n=x.input_ids.size(1)
    torch.manual_seed(seed)
    start=time.monotonic()
    v=net.generate(**x,do_sample=True,temperature=.85,top_k=20,top_p=.95,max_new_tokens=limit,use_cache=True)[0,n:].tolist()
    r=decode(proc.tokenizer,v,eos)
    record=dict(i=i,role=role,note=note,seed=seed,ids=v,input_tokens=n,seconds=round(time.monotonic()-start,2),**r)
    print(json.dumps(record,ensure_ascii=False),file=log,flush=True)
    print(i,role,note,r['tokens'],r['valid'],r['final'][-80:],record['seconds'],flush=True)
    if not r['valid'] or not r['final']:raise RuntimeError('未自然完成，停止')
    return r['final']
 for i,(aspect,q,oracle,control) in cases.items():
    t=ts[i]
    ims=[Image.open(p).convert('RGB') for p in t['images'][0]]
    msg=[dict(role='user',content=[dict(type='image') for im in ims]+[dict(type='text',text='Look only at the image(s). Give only the shortest factual answer, with no explanation. If unreadable, answer UNKNOWN.\n\n'+q)])]
    raw=gen(i,'reader',msg,ims,842000+i)
    assert len(raw)<=120 and '\n' not in raw and '<|' not in raw
    groups={}
    for arm,note in [('base',None),('oracle',aspect+' — '+oracle),('reader_note',None if raw.upper()=='UNKNOWN' else aspect+' — '+raw),('control',control)]:
        groups.setdefault(note,[]).append(arm)
    for note,arms in groups.items():
        msg,ims=prompt(t,'AB',[])
        msg[0]['content']=system
        parts=msg[1]['content']
        if note:
            pos=next(k for k,p in enumerate(parts) if p.get('text','').startswith('\n\nResponse A:'))
            parts.insert(pos,dict(type='text',text='\n\n参考读图，可能有误或遗漏。未提及不代表不存在。\n'+note))
        for p in parts:
            if p.get('text','').startswith('\n\nResponse A:'):p['text']='\n\n第一份候选回复\n'
            elif p.get('text','').startswith('\n\nResponse B:'):p['text']='\n\n第二份候选回复\n'
        parts[-1]['text']='\n\n请比较两份回复，第一份对应 Answer: A，第二份对应 Answer: B。'
        gen(i,arms,msg,ims,442000+i*2,note)
 print('peak GiB',torch.cuda.max_memory_allocated()/2**30)
if __name__=='__main__':main()
