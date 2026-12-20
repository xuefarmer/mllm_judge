"""Pack private assets on the source machine, or verify a restored kit offline."""
import argparse
from collections import Counter
from hashlib import sha256
import io
import json
import os
from pathlib import Path
import tarfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DATA = HERE/'runs/target_v1'
TRANSFER = HERE/'runs/dsflash_v4_transfer16'
HISTORY = HERE/'runs/history'
FILES = [
    'START_HERE.md', 'PROJECT.md', 'AGENTS.md', 'codex/i1_handoff.py', 'codex/i1_hy.py',
    'codex/i1_judge_core.py', 'codex/test_i1_hy.py', 'codex/i1_hy_prompts_v4.json',
    'codex/i1_hy_debug8.json', 'codex/i1_hy_transfer16.json', 'codex/requirements-i1.txt',
    'codex/I1_V4_TRANSFER16.md', 'codex/I1_V4_TRANSFER16_REFERENCE.md', 'codex/I1_HY.md',
]
ARMS = [('results','flash'), ('results_pro','pro'), ('results_think','think')]


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def rows(path):
    return list(map(json.loads,path.read_text(encoding='utf-8').splitlines()))


def lines(data):
    return ''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in data).encode()


def digest(data):
    return sha256(data).hexdigest()


def pack(dest):
    # No recursive directory inclusion, credentials, request headers or model reasoning.
    dest.parent.mkdir(parents=True,exist_ok=True)
    manifest = {}
    def add(name, data):
        check(name not in manifest, 'duplicate file '+name)
        manifest[name] = digest(data)
        info = tarfile.TarInfo('i1/'+name)
        info.mode = 0o600
        info.size = len(data)
        tar.addfile(info,io.BytesIO(data))
    with tarfile.open(str(dest),'x:gz',compresslevel=1) as tar:
        for name in FILES:
            add(name,(ROOT/name).read_bytes())
        items = rows(DATA/'items.jsonl')
        for item in items:
            for group in item['images']:
                for n,path in enumerate(group):
                    im = (DATA/path).read_bytes()
                    check(im.startswith(b'\x89PNG\r\n\x1a\n'),'expected PNG')
                    group[n] = 'images/'+digest(im)+'.png'
                    name = 'codex/runs/target_v1/'+group[n]
                    if name not in manifest:
                        add(name,im)
        add('codex/runs/target_v1/items.jsonl',lines(items))
        history = 'codex/runs/history/'
        mapping = rows(TRANSFER/'mapping.jsonl')
        review = rows(TRANSFER/'review_inputs.jsonl')
        add(history+'review_inputs.jsonl',lines(review))
        add(history+'mapping.jsonl',lines(mapping))
        for directory,arm in ARMS:
            folder = TRANSFER/directory
            config = load(folder/'manifest.json')
            check(config['prompts']==load(HERE/'i1_hy_prompts_v4.json'),'prompt mismatch')
            summary = load(folder/'extract.16.json')
            records = []
            for n,record in enumerate(summary):
                raw = load(folder/f'{n:04d}.hy.extract.json')
                messages = raw['inputs']['messages']
                payload = json.loads(messages[1]['content'][0]['text'])
                check(messages[0]['content']==config['prompts']['extract'],'wrong prompt')
                check(dict(payload,local_i=n)==review[n] and record['i']==n,'wrong input')
                check(raw['valid'] and raw['raw']['choices'][0]['finish_reason']=='stop','unfinished')
                records.append(dict(record,original_i=mapping[n]['original_i'],model=config['hy'],
                                    final=raw['final'],usage=raw['usage'],seconds=raw['seconds']))
            add(history+arm+'.jsonl',lines(records))
        for review_file in ('review_v4_transfer16.md','review_v4_transfer16_pro.md'):
            add(history+review_file,(TRANSFER/review_file).read_bytes())
        base = rows(HERE/'runs/base200_8b_v1/results.jsonl')
        add(history+'base200.jsonl',lines([{k:r[k] for k in
            ('i','id','source','gold','valid','answer','tokens','truncated')} for r in base]))
        h1 = HERE/'runs/h1_base200_v1'
        prefix = history+'h1/'
        for name in ('05_cross.jsonl','05_review.md','07_h1_scope.md'):
            add(prefix+name,(h1/name).read_bytes())
        phases = []
        for n in range(1,5):
            name = f'{n:02d}_prompt.txt'
            add(prefix+name,(h1/name).read_bytes())
            results = rows(h1/('01_results_final.jsonl' if n==1 else f'{n:02d}_results.jsonl'))
            phases.append({r['code']:r for r in results})
        audit = []
        for r in rows(h1/'05_cross.jsonl'):
            if r['status'] != 'wrong':
                continue
            code = r['code']
            entry = dict(i=r['i'],code=code,selection=phases[0][code]['parsed'])
            if r['reviewed']:
                entry.update(question=phases[1][code]['question'],reading=phases[1][code]['parsed'],
                             judge_audit=phases[2][code]['parsed'],value=phases[3][code]['parsed'])
            audit.append(entry)
        add(prefix+'audit.jsonl',lines(audit))
        add('inventory.json',json.dumps(manifest,sort_keys=True,indent=2).encode())
    print(dest)


def verify():
    inventory = load(ROOT/'inventory.json')
    check(set(FILES)<=set(inventory),'missing code')
    for name,h in inventory.items():
        check(digest((ROOT/name).read_bytes())==h,'changed file '+name)
    items=rows(DATA/'items.jsonl')
    check(len(set(x['id'] for x in items))==len(items)==200,'wrong item count')
    check(sorted(Counter(x['source'] for x in items).values())==[50]*4,'unbalanced sources')
    images=[p for x in items for group in x['images'] for p in group]
    check(len(images)==510 and len(set(images))==469,'wrong image counts')
    for p in set(images):
        check(inventory.get('codex/runs/target_v1/'+p)==Path(p).stem,'wrong image '+p)
    base=rows(HISTORY/'base200.jsonl')
    check(sorted(r['i'] for r in base)==list(range(200)),'missing baseline')
    check(all((r['id'],r['gold'])==(items[r['i']]['id'],items[r['i']]['gold']) for r in base),'baseline mismatch')
    check([r['i'] for r in base if not r['valid']]==[47] and
          sum(r['answer']==r['gold'] for r in base)==125,'baseline audit mismatch')
    cross=rows(HISTORY/'h1/05_cross.jsonl')
    audit=rows(HISTORY/'h1/audit.jsonl')
    check([r['i'] for r in cross]==list(range(200)), 'H1 index')
    for r in base:
        x=cross[r['i']]
        check((x['gold'],x['source'],x['base'])==(r['gold'],r['source'],r['answer']), 'H1 base mismatch')
    check(len(audit)==74 and {r['i'] for r in audit}=={r['i'] for r in cross if r['status']=='wrong'}, 'H1 wrong set')
    check(sum('reading' in r for r in audit)==71,'H1 reading count')
    for r in audit:
        x=cross[r['i']]
        check(x['code']==r['code'] and x['reviewed']==('reading' in r),'H1 linkage')
        if x['reviewed']:
            check((x['reference'],x['visual'],x['value'])==(r['reading']['status'],r['judge_audit']['status'],r['value']['decision_value']), 'H1 stages')
    mapping=rows(HISTORY/'mapping.jsonl')
    panel=load(HERE/'i1_hy_transfer16.json')
    questions=rows(HISTORY/'review_inputs.jsonl')
    check(len(mapping)==len(questions)==len(panel)==16,'panel length')
    for n,m in enumerate(mapping):
        i=m['original_i']
        x=items[i]
        check(m['local_i']==n and panel[n]==dict(i=i,id=x['id']) and m['id']==x['id'],'wrong index')
        check(questions[n]==dict(local_i=n,task=x['prompt'],responses=x['responses'],
              task_images=len(x['images'][0]),criterion=x['criterion']),'review input mismatch')
    for _,arm in ARMS:
        records=rows(HISTORY/(arm+'.jsonl'))
        check([r['i'] for r in records]==list(range(16)),'missing '+arm)
        check(all(r['original_i']==panel[n]['i'] for n,r in enumerate(records)),'wrong arm order')
        invalid=[r['i'] for r in records if r['selection'] is None]
        print(arm,'invalid local rows',invalid,'completion tokens',
              sum(x['usage']['completion_tokens'] for x in records))
    print('OK: 200 items, 510 image references, 469 PNGs, 48 extractor results, 74 H1 audits')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pack',type=Path,help='source machine only, new .tar.gz path')
    args=parser.parse_args()
    if args.pack:
        os.umask(0o077)
        pack(args.pack)
    else:
        verify()
