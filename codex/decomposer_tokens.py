from pathlib import Path
import json,sys
base=Path(__file__).resolve().parent
out=base/'runs/sft_dec18'
modelpath=str(base.parent.parent/'Qwen3-VL-4B-Thinking')
def prepare(task):
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained(modelpath,local_files_only=True)
    sysmsg=json.loads((out/'instructions.json').read_text())[task]
    def js(a):return json.dumps(a,ensure_ascii=False,separators=(',',':'))
    for split in ['train','dev']:
        name=task+'_'+split;rs=list(map(json.loads,(out/(name+'.jsonl')).open()))
        def prompt(r):
            u=js({k:r[k] for k in ['user_question','candidate_response']})
            u=u.replace('<|','<\\u007c')
            s=tok.apply_chat_template([dict(role='system',content=sysmsg),dict(role='user',content=u)],tokenize=False,add_generation_prompt=True,enable_thinking=False)
            if s.rstrip().endswith('<think>'):s+='</think>\n\n'
            assert s.rstrip().endswith('</think>'),s[-100:]
            return s
        lens=[]
        with (out/(name+'.tokens')).open('x') as f:
            for start in range(0,len(rs),128):
                batch=rs[start:start+128]
                a,b=[tok(text,add_special_tokens=False,return_attention_mask=False).input_ids for text in ([prompt(r) for r in batch],[js(r['target']) for r in batch])]
                for r,x,y in zip(batch,a,b):
                    y=y+[tok.eos_token_id];assert tok.eos_token_id==151645
                    print(js([r['id'],len(x),x+y]),file=f);lens.append(len(x)+len(y))
        print(name,len(lens),sum(lens)//len(lens),max(lens),flush=True)
if __name__=='__main__':
    for t in sys.argv[1:]:prepare(t)
