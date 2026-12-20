"""Portable subset of the historical AB Judge. No experiment files read on import."""
import re
from PIL import Image

limit=32768
system="""你是一名公正的多模态评审。你的任务是比较两份候选回复。题面中的选项字母只属于原题，和裁判的输出标签无关。请结合原图、用户要求、指定评价标准以及供参考的补充信息，比较准确性、推理、相关性和完整性。若两者都有错误，选择错误较轻的一份。请用中文简短思考，找出一处足以区分优劣的关键差异即可，避免从头解题或重复验算。思考结束后只输出一行。若第一份回复更好，输出 Answer: A，若第二份回复更好，输出 Answer: B。"""
def parse(t):
    lines=t.strip().splitlines()
    if not lines or len(re.findall(r'(?im)^[ \t]*answer[ \t]*:',t))!=1:return None
    return {'Answer: A':'A','Answer: B':'B'}.get(lines[-1])

def decode(tok,v,eos):
    stopped=v[-1] in eos
    n=len(v)-int(stopped)
    assert n<=limit and not set(v[:n])&eos
    raw=tok.decode(v[:n],skip_special_tokens=False)
    thought,c,final=raw.partition('</think>')
    valid=bool(stopped and c and thought.strip() and '</think>' not in final and '<think>' not in raw)
    p=parse(final) if valid else None
    return dict(eos=stopped,natural_close=bool(c),thought_nonempty=bool(thought.strip()),valid=valid,think_budget_hit=not stopped and not c,truncated=not stopped,continuation=False,final=final.strip(),answer=p,tokens=n)

def prompt(item):
    parts=[];imgs=[]
    def text(t):parts.append(dict(type='text',text=t))
    def image(p):
        with Image.open(p) as im:imgs.append(im.convert('RGB'))
        parts.append(dict(type='image'))
    def block(t,paths):
        if item['source']!='mmrb2':
            for p in paths:image(p)
            text(t);return
        for v in re.split(r'(<image_\d+>)',t):
            if re.fullmatch(r'<image_\d+>',v):image(paths[int(v[7:-1])])
            elif v:text(v)
    if item['criterion']:text('Criterion: '+str(item['criterion'])+'\n\n')
    text('Question/Instruction:\n')
    block(item['prompt'],item['images'][0])
    for pos,orig in zip('AB','AB'):
        i='AB'.index(orig)
        text('\n\nResponse '+pos+':\n');block(item['responses'][i],item['images'][1+i])
    text('\n\nWhich response is better? Answer with A or B.')
    return [dict(role='system',content=system),dict(role='user',content=parts)],imgs
