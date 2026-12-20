from i1_200_extract import *
from target_judge import prompt
import torch
from i1_decode import Decoder
from transformers import AutoProcessor,Qwen3VLForConditionalGeneration
def setup():
    proc=AutoProcessor.from_pretrained(modelpath,local_files_only=True)
    net=Qwen3VLForConditionalGeneration.from_pretrained(modelpath,local_files_only=True,device_map='cuda:0',dtype=torch.bfloat16,attn_implementation='sdpa').eval()
    return proc,net
def inputs(proc,i):
    m,ims=prompt(ts[i],'AB',[])
    m[0]['content']='Test image input processing. Name one color.'
    text=proc.apply_chat_template(m,tokenize=False,add_generation_prompt=True,enable_thinking=True)
    return proc(text=[text],images=ims,images_kwargs={'size':{**proc.image_processor.size,'longest_edge':262144}},return_tensors='pt').to('cuda')
@torch.inference_mode()
def test():
    proc,net=setup()
    decoder=Decoder(net)
    for i,slot in [(0,0),(2,2),(90,4)]:
        x=inputs(proc,i)
        print(i,x.input_ids.shape,flush=True)
        vals=decoder.verify(x,slot,steps=16)
        print('match',sum(v[0] for v in vals),'min_cos',min(v[1] for v in vals),'mean_tv',sum(v[2] for v in vals)/len(vals),'peak',torch.cuda.max_memory_allocated()/2**30,flush=True)
        torch.cuda.empty_cache()
    for n in (0,4100,16400):
        decoder.forward(n)
        torch.cuda.synchronize()
        t=time.time()
        for _ in range(150):decoder.forward(n)
        torch.cuda.synchronize()
        print(n,'steps/s',150/(time.time()-t),flush=True)
if __name__=='__main__':test()
