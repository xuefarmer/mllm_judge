from i1_200_extract import *
import re
def rows(key):return [r for s in range(2) for r in read(D/f'v3/{key}{s}.jsonl')]
def digits(t):return set(re.findall(r'\d+(?:\.\d+)?',t.replace(',','')))
def inspect():
    rs=rows('blind')
    print(Counter(r['status'] for r in rs),sum(bool(r['cache']) for r in rs))
    ws=rows('write')
    print('write',len(ws),'invalid',sum(not r['valid'] for r in ws),'flag',sum(len(r['flags']) for r in ws),'empty',sum(not r['qa'] for r in ws))
    for r in ws:
        if not r['valid']:print('INVALID',r['i'],len(r['qa']),r['raw'][:160]);continue
        for (q,a),t in zip(r['qa'],r['sentences']):
            if digits(a)-digits(t) or digits(t)-(digits(q)|digits(a)) or ('%' in a and '%' not in t) or ('no' in a.lower().split() and 'no' not in t.lower().split()) or len(t)>len(q)+len(a)+70:print(r['i'],q[:60],a[:70],'=>',t[:120])
if __name__=='__main__':inspect()
