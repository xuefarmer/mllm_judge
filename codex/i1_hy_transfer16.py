"""Freeze a development-only extractor check. Never read H1 or Judge outcomes for sampling."""
import argparse
from collections import Counter
import json
from pathlib import Path
import i1_hy as hy

ROOT = Path(__file__).resolve().parent
RUNS = ROOT / 'runs'
OUT = RUNS / 'dsflash_v4_transfer16'
V4 = RUNS / 'dsflash_debug8_v4'
PROMPTS = ROOT / 'i1_hy_prompts_v4.json'
RUBRIC = ROOT / 'I1_V4_TRANSFER16.md'


def load(p):
    return json.loads(p.read_text())


def digest(p):
    return hy.sha(p.read_bytes())


def check(condition, reason):
    if not condition:
        raise ValueError(reason)


def grouping(items):
    # Connect repeated task images, identical response pairs and Multi-Crit criteria.
    parent = list(range(len(items)))
    def root(i):
        while i != parent[i]:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    seen = {}
    for i, t in enumerate(items):
        tags = [('image', digest(Path(p))) for p in t['images'][0]]
        pair = sorted(' '.join(s.split()) for s in t['responses'])
        tags.append(('responses', hy.sha(hy.dumps(pair).encode())))
        if t['source']=='multicrit':
            tags.append(('group', t['id'].rsplit('__',1)[0]))
        for tag in tags:
            j = seen.setdefault(tag,i)
            parent[root(i)] = root(j)
    return [root(i) for i in range(len(items))]


def build():
    config = load(V4/'manifest.json')
    items = list(map(json.loads,hy.ITEMS.read_text().splitlines()))
    check(digest(hy.ITEMS)==config['items_sha'] and len(items)==200, 'changed dataset')
    check(load(PROMPTS)==config['prompts'], 'V4 prompt changed')
    for name,h in config['code'].items():
        check(digest(ROOT/name)==h, 'changed runner: '+name)
    debug = hy.panel_order(items,'debug8')
    check(config['order']==debug, 'debug8 changed')
    results = load(V4/'extract.8.json')
    check([r['i'] for r in results]==debug, 'unexpected V4 order')
    for r in results:
        i = r['i']
        raw = load(V4/f'{i:04d}.hy.extract.json')
        selected = hy.grounded_selection(raw['final'],dict(task_images=len(items[i]['images'][0]),
                                                           responses=items[i]['responses']))
        check(raw['valid'] and selected==r['selection'], 'V4 selection mismatch')
    old40 = load(RUNS/'i1_8b40_v1/manifest.json')['ids']
    old50 = load(RUNS/'i1_200_rewrite1/single2/interim_97.json')['paired']
    blocked = set(old40) | set(old50) | set(debug)
    groups = grouping(items)
    used = {groups[i] for i in blocked}
    ids = []
    counts = Counter()
    for i in hy.ordered(items):
        s = items[i]['source']
        if groups[i] in used or counts[s]>=4:
            continue
        ids.append(i)
        counts[s] += 1
        used.add(groups[i])
    check(len(ids)==16 and sorted(counts.values())==[4]*4, 'short panel')
    # Skips can interrupt round-robin order. Align the frozen file to the CLI prefix.
    ids = [ids[n] for n in hy.ordered([items[i] for i in ids])]
    subset = [items[i] for i in ids]
    check(hy.ordered(subset)==list(range(16)), 'unexpected runner order')
    mapping = [dict(local_i=n, original_i=i, id=items[i]['id'], source=items[i]['source'])
               for n,i in enumerate(ids)]
    # Gold stays local for the existing CLI validator. Extract requests are whitelisted by Run.extract.
    requests = [dict(local_i=n,task=t['prompt'],criterion=t['criterion'],
                     task_images=len(t['images'][0]),responses=t['responses'])
                for n,t in enumerate(subset)]
    def lines(rows):
        return ''.join(hy.dumps(t)+'\n' for t in rows)
    files = {'items.jsonl':lines(subset),'mapping.jsonl':lines(mapping),'review_inputs.jsonl':lines(requests),
             'prompts.json':PROMPTS.read_text(),'rubric.md':RUBRIC.read_text()}
    meta = dict(model=config['hy'],endpoint=config['endpoint'],code=config['code'],
                dataset=config['items_sha'],debug8=debug,blocked=sorted(blocked),counts=counts,
                selected=ids,order_rule='i1_hy.ordered hy-v1/',generator=digest(Path(__file__)),
                hashes={k:hy.sha(v.encode()) for k,v in files.items()})
    files['freeze.json']=hy.dumps(meta)+'\n'
    return files, meta


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--freeze', action='store_true')
    args=ap.parse_args()
    files,meta=build()
    if args.freeze:
        OUT.mkdir(exist_ok=False)
        for name,data in files.items():
            (OUT/name).write_text(data)
    for name,data in files.items():
        check((OUT/name).read_bytes()==data.encode(), 'freeze mismatch: '+name)
    print(meta['counts'],meta['selected'])
