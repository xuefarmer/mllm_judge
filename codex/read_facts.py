#!/usr/bin/env python3
"""Blindly answer extracted questions and record answer log-probability/visual attention."""
import argparse, hashlib, json, math, re, statistics
from pathlib import Path
from PIL import Image

def read(path): return [json.loads(x) for x in path.read_text(encoding='utf-8').splitlines() if x.strip()]

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-dir',type=Path,required=True)
    p.add_argument('--extractions',type=Path,required=True)
    p.add_argument('--model',type=Path,default=Path('/media/data6/xuejj/Qwen3-VL-4B-Thinking'))
    p.add_argument('--device',default='cuda:0')
    p.add_argument('--max-new-tokens',type=int,default=64)
    p.add_argument('--max-pixels',type=int,default=401408)
    p.add_argument('--layer',type=int,default=18)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    samples={r['sample_id']:r for r in read(a.run_dir/'samples.jsonl')}
    tasks=[]
    for row in read(a.extractions):
        sid=row['sample_id']; sample=samples[sid]
        for side in 'AB':
            for j,q in enumerate((row['results'][side]['parsed'] or {}).get('questions',[])):
                tasks.append({'question_id':f'{sid}|{side}|{j}','sample_id':sid,'side':side,'question_index':j,'question':q['question'],
                              'image':sample['image'],'images':sample.get('images',[sample['image']]),
                              'image_sha256':sample['image_sha256'],'benchmark':sample['source']})
    import torch
    from transformers import AutoProcessor,Qwen3VLForConditionalGeneration
    proc=AutoProcessor.from_pretrained(a.model,local_files_only=True); tok=proc.tokenizer
    model=Qwen3VLForConditionalGeneration.from_pretrained(a.model,dtype=torch.bfloat16,
        attn_implementation='eager',device_map=a.device,local_files_only=True).eval()
    if not 0<=a.layer<len(model.model.language_model.layers): raise ValueError('invalid attention layer')
    attn_layer=model.model.language_model.layers[a.layer].self_attn
    image_token_id=model.config.image_token_id
    config={'model':str(a.model.resolve()),'backend':a.device.split(':')[0],'mode':'no-thinking','layer':a.layer,
            'max_pixels':a.max_pixels,'max_new_tokens':a.max_new_tokens,
            'prompt':'v1_short_answer_only_image_english_question'}
    previous=read(a.output) if a.output.exists() else []
    def normalize_config(c):
        c=dict(c); dev=c.pop('device',None)
        if 'backend' not in c and dev:c['backend']=dev.split(':')[0]
        return c
    if any(normalize_config(r.get('config',{}))!=config for r in previous):
        raise ValueError('Existing reading config mismatch; use a fresh output path')
    done={r['question_id'] for r in previous}
    pending=[t for t in tasks if t['question_id'] not in done]
    if len(done)>len(tasks) or not done<= {t['question_id'] for t in tasks}:
        raise ValueError('Existing readings contain unexpected question IDs')
    mode='a' if a.output.exists() else 'x'
    with a.output.open(mode,encoding='utf-8') as f:
      for n,t in enumerate(pending,1):
        msgs=[{'role':'user','content':[ *([{'type':'image'} for _ in t['images']]),
            {'type':'text','text':'Look only at the image(s). Answer with the shortest factual answer. Do not explain. If the image(s) do not show this, answer UNKNOWN.\n\n'+t['question']}]}]
        rendered=proc.apply_chat_template(msgs,tokenize=False,add_generation_prompt=True,enable_thinking=False)
        if rendered.rstrip().endswith('<think>'): rendered+='</think>\n\n'
        ims=[Image.open(a.run_dir/r).convert('RGB') for r in t['images']]
        size={**proc.image_processor.size,'longest_edge':a.max_pixels}
        inputs=proc(text=[rendered],images=ims,images_kwargs={'size':size},return_tensors='pt')
        ids=inputs['input_ids'][0].tolist(); image_idxs=[i for i,x in enumerate(ids) if x==image_token_id]
        if not image_idxs: raise RuntimeError('no image tokens')
        inputs=inputs.to(model.device); captured={}
        def hook(_m,_in,out):
            w=out[1]
            if captured or w is None or w.shape[-1]!=len(ids): return
            qidx=torch.arange(len(ids),device=w.device); qidx=qidx[qidx>image_idxs[-1]]
            v=w[0].index_select(1,qidx).float().index_select(2,torch.tensor(image_idxs,device=w.device))
            share=(v.sum()/w[0].index_select(1,qidx).float().sum().clamp_min(1e-12)).item()
            k=max(1,round(.05*len(image_idxs))); top=v.topk(k,dim=-1).values.mean().item()
            captured.update(prefill_image_share=share,prefill_selectivity=(top*len(image_idxs)/share if share else None))
        h=attn_layer.register_forward_hook(hook)
        try:
            with torch.inference_mode():
                gen=model.generate(**inputs,max_new_tokens=a.max_new_tokens,do_sample=False,use_cache=True,
                    return_dict_in_generate=True,output_logits=True,pad_token_id=tok.pad_token_id)
        finally: h.remove()
        new=gen.sequences[0,len(ids):].tolist(); ans=tok.decode(new,skip_special_tokens=True).strip()
        eligible=[i for i,x in enumerate(new) if x not in tok.all_special_ids]
        lps=[gen.logits[i][0].float().log_softmax(-1)[new[i]].item() for i in eligible]
        first_margin=None
        if eligible:
            vals=gen.logits[eligible[0]][0].float().topk(2).values; first_margin=(vals[0]-vals[1]).item()
        rec={**t,'answer':ans,'first_answer_top2_margin':first_margin,
             'answer_mean_logprob':statistics.mean(lps) if lps else None,'n_answer_tokens':len(lps),
             'n_image_tokens':len(image_idxs),'config':config,**captured}
        f.write(json.dumps(rec,ensure_ascii=False)+'\n'); f.flush()
        for im in ims: im.close()
        if n==1 or n%20==0 or n==len(pending): print(f'{n}/{len(pending)} {t["sample_id"]} {t["side"]} {ans[:80]}',flush=True)
    print(json.dumps({'tasks':len(tasks),'already_done':len(done),'resumed':len(pending),'output':str(a.output),'config':config},indent=2))
if __name__=='__main__': main()
