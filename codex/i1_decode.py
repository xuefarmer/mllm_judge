"""Qwen3-VL 单条原生预填充，增量解码使用连续补位和 CUDA Graph。"""
import torch
from transformers.models.qwen3_vl.modeling_qwen3_vl import apply_rotary_pos_emb

class Decoder:
    def __init__(self,net,batch=5,capacity=28672):
        self.net=net
        self.lm=net.model.language_model
        self.B=batch
        self.capacity=capacity
        self.kv=torch.zeros((len(self.lm.layers),2,batch,8,capacity,128),device='cuda',dtype=torch.bfloat16)
        self.pos=torch.zeros(batch,device='cuda',dtype=torch.long)
        self.delta=torch.zeros_like(self.pos)
        self.token=torch.zeros_like(self.pos)
        self.idx=torch.arange(batch,device='cuda')
        self.graphs={}
        self.outputs={}
        self.stream=torch.cuda.Stream()
    def load(self,x,b):
        out=self.net(**x,use_cache=True,logits_to_keep=1)
        n=x.input_ids.shape[1]
        assert n<self.capacity
        for i,l in enumerate(out.past_key_values.layers):
            self.kv[i,0,b,:,:n].copy_(l.keys[0])
            self.kv[i,1,b,:,:n].copy_(l.values[0])
        self.pos[b]=n
        self.delta[b].copy_(out.rope_deltas.reshape(-1)[0])
        return out
    def step(self,n):
        h=self.lm.embed_tokens(self.token[:,None])
        p=(self.pos+self.delta).view(1,-1,1).expand(3,-1,-1)
        cos,sin=self.lm.rotary_emb(h,p)
        mask=(torch.arange(n,device='cuda')[None,:]<=self.pos[:,None])[:,None,None,:]
        for i,l in enumerate(self.lm.layers):
            a=l.self_attn
            z=l.input_layernorm(h)
            q=a.q_norm(a.q_proj(z).view(self.B,1,32,128)).transpose(1,2)
            k=a.k_norm(a.k_proj(z).view(self.B,1,8,128)).transpose(1,2)
            v=a.v_proj(z).view(self.B,8,128)
            q,k=apply_rotary_pos_emb(q,k,cos,sin)
            keys,values=self.kv[i].unbind()
            keys[self.idx,:,self.pos,:]=k.squeeze(2)
            values[self.idx,:,self.pos,:]=v
            # 每组四个查询头共享一个 KV 头
            y=torch.nn.functional.scaled_dot_product_attention(q.reshape(self.B,8,4,128),keys[:,:,:n],values[:,:,:n],attn_mask=mask,scale=a.scaling)
            h=h+a.o_proj(y.reshape(self.B,1,-1))
            h=h+l.mlp(l.post_attention_layernorm(h))
        return self.net.lm_head(self.lm.norm(h))[:,0].float()
    def forward(self,maxpos):
        n=((maxpos//2048)+1)*2048
        assert n<=self.capacity
        if n not in self.graphs:
            self.stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(self.stream):
                for _ in range(2):self.step(n)
            torch.cuda.current_stream().wait_stream(self.stream)
            g=torch.cuda.CUDAGraph()
            with torch.cuda.graph(g,stream=self.stream):self.outputs[n]=self.step(n)
            self.graphs[n]=g
        self.graphs[n].replay()
        return self.outputs[n]
    def verify(self,x,slot=0,steps=12):
        out=self.load(x,slot)
        ids=out.logits[:,-1].argmax(-1)
        n=x.input_ids.size(1)
        vals=[]
        for k in range(steps):
            self.token[slot]=ids[0]
            y=self.forward(n+k)[slot]
            out=self.net(input_ids=ids[:,None],past_key_values=out.past_key_values,cache_position=torch.tensor([n+k],device='cuda'),use_cache=True,logits_to_keep=1)
            z=out.logits[0,-1].float()
            vals.append((int(z.argmax()==y.argmax()),float(torch.nn.functional.cosine_similarity(y,z,dim=0)),float((z.softmax(0)-y.softmax(0)).abs().sum()*.5)))
            ids=z.argmax().reshape(1)
            self.pos[slot]+=1
        self.pos.zero_()
        self.delta.zero_()
        return vals
