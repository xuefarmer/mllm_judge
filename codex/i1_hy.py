"""Paired I1 experiments: HY evidence, then either HY or local Qwen Judge."""
import argparse
import base64
from collections import Counter
import fcntl
import hashlib
import io
import json
import os
from pathlib import Path
import re
import time

import requests
from PIL import Image
from i1_judge_core import decode, limit, parse, prompt, system

ROOT = Path(__file__).resolve().parent
HY_ENDPOINT = 'https://tokenlink.woa.com/openapi/v1/chat/completions'
ENDPOINT = os.environ.get('I1_ENDPOINT', HY_ENDPOINT)
MODEL = os.environ.get('I1_MODEL', 'hy4')
AUX_THINK = os.environ.get('I1_AUX_THINK', '0')
AUX_LIMIT = int(os.environ.get('I1_EXTRACT_MAX_TOKENS', '4096'))
if AUX_THINK not in ('0','1') or AUX_LIMIT <= 0:
    raise ValueError('expected I1_AUX_THINK=0/1 and a positive I1_EXTRACT_MAX_TOKENS')
PROMPTS = ROOT / 'i1_hy_prompts_v4.json'
ITEMS = ROOT / 'runs/target_v1/items.jsonl'
FIELDS = {'extract': {'anchor','attribute','contrast'}, 'rewrite': {'aspect','question'},
          'read': {'answer'}}


def dumps(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def save(path, obj):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(dumps(obj) + '\n', encoding='utf8')
    tmp.replace(path)


def judge_input(item, note=None):
    messages, images = prompt(item)
    messages[0]['content'] = system
    parts = messages[1]['content']
    for part in parts:
        for letter, number in [('A', '一'), ('B', '二')]:
            if part.get('text', '').startswith('\n\nResponse ' + letter + ':'):
                part['text'] = '\n\n第' + number + '份候选回复\n'
    if note:
        parts.insert(-1, dict(type='text', text='\n\n【候选回复结束】\n独立读图记录（可能有误，仅作核查参考，不增加评分要求）\n'
                              + note + '\n【记录结束】'))
    parts[-1]['text'] = '\n\n请比较两份回复，第一份对应 Answer: A，第二份对应 Answer: B。'
    return messages, images


def hy_messages(messages, images):
    parts = []
    index = 0
    for part in messages[1]['content']:
        if part['type'] == 'image':
            buf = io.BytesIO()
            images[index].save(buf, format='PNG')
            index += 1
            url = 'data:image/png;base64,' + base64.b64encode(buf.getvalue()).decode()
            parts.append(dict(type='image_url', image_url={'url': url}))
        else:
            parts.append(part)
    if index != len(images):
        raise ValueError('image count mismatch')
    return [messages[0], dict(role='user', content=parts)]


def api_key():
    # Never forward a fallback HY credential to a different provider.
    return os.environ.get('I1_API_KEY') or (
        os.environ.get('HY4_API_KEY') if ENDPOINT == HY_ENDPOINT else None)


def call_hy(messages, images, judge):
    payload = dict(model=MODEL, stream=False, temperature=0,
                   max_tokens=limit if judge else AUX_LIMIT,
                   messages=hy_messages(messages, images))
    if not judge and AUX_THINK == '0':
        payload.update(enable_thinking=False, reasoning_effort='none')
    else:
        payload.update(enable_thinking=True)
    key = api_key()
    if not key:
        raise RuntimeError('I1_API_KEY / HY4_API_KEY is not set')
    response = requests.post(ENDPOINT, headers={'Authorization':'Bearer '+key},
                             json=payload, timeout=(15, 900), allow_redirects=False)
    if response.status_code != 200:
        raise RuntimeError('HY HTTP %d' % response.status_code)
    data = response.json()
    choice = data['choices'][0]
    text = (choice['message'].get('content') or '').strip()
    return dict(raw=data, final=text, valid=choice.get('finish_reason')=='stop' and bool(text),
                usage=data.get('usage') or {})


class LocalJudge:
    def __init__(self, model):
        import torch
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
        self.torch = torch
        self.proc = AutoProcessor.from_pretrained(model, local_files_only=True)
        self.net = Qwen3VLForConditionalGeneration.from_pretrained(
            model, local_files_only=True, dtype=torch.bfloat16,
            attn_implementation='sdpa', device_map='cuda:0').eval()
        eos = self.net.generation_config.eos_token_id
        self.eos = set(eos if isinstance(eos, list) else [eos])

    def __call__(self, messages, images, seed):
        text = self.proc.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                              enable_thinking=True)
        if not text.rstrip().endswith('<think>'):
            raise ValueError('unexpected local thinking template')
        batch = self.proc(text=[text], images=images, return_tensors='pt',
                          images_kwargs={'size':{**self.proc.image_processor.size,
                                                  'longest_edge':262144}}).to('cuda')
        n = batch.input_ids.size(1)
        with self.torch.inference_mode():
            self.torch.manual_seed(seed)
            ids = self.net.generate(**batch, do_sample=True, temperature=.85, top_p=.95,
                                    top_k=20, max_new_tokens=limit, use_cache=True)[0,n:].tolist()
        result = decode(self.proc.tokenizer, ids, self.eos)
        return dict(**result, ids=ids, seed=seed,
                    usage=dict(prompt_tokens=n, completion_tokens=result['tokens']))


def json_output(text):
    return json.loads(re.sub(r'^\s*```(?:json)?\s*|\s*```\s*$', '', text, flags=re.I))


def grounded_selection(text, data):
    """Validate the extractor's evidence trail before releasing the neutral fields."""
    slot = json_output(text)
    if slot == {}:
        return {}
    fields = {'image_ids', 'anchor', 'attribute', 'kind', 'claim_A', 'claim_B'}
    if not isinstance(slot, dict) or set(slot) != fields:
        raise ValueError('invalid grounded selection schema')
    ids = slot['image_ids']
    if (not isinstance(ids, list) or not ids or
            any(type(i) is not int or not 1 <= i <= data['task_images'] for i in ids)
            or len(set(ids)) != len(ids)):
        raise ValueError('invalid task image numbers')
    for key in ('anchor', 'attribute'):
        value = slot[key]
        if not isinstance(value, str) or not value.strip() or '<|' in value:
            raise ValueError('invalid neutral field: ' + key)
        if re.search(r'(?i)\b(?:response|candidate|option|answer)\s*[:：]?\s*[AB12]\b|'
                     r'<image_\d+>|候选[AB甲乙]|【记录结束】', value):
            raise ValueError('response or attachment reference in neutral field')
        slot[key] = ' '.join(value.split())
    for side, source in zip(('claim_A', 'claim_B'), data['responses']):
        quote = slot[side]
        if quote is None:
            continue
        if not isinstance(quote, str) or not quote.strip() or quote not in source:
            raise ValueError('not a verbatim excerpt: ' + side)
    claims = [slot[k] for k in ('claim_A', 'claim_B') if slot[k] is not None]
    if slot['kind'] == 'conflict' and len(claims) == 2:
        if ' '.join(claims[0].split()) == ' '.join(claims[1].split()):
            raise ValueError('identical excerpts do not establish conflict')
    elif slot['kind'] != 'one_sided' or len(claims) != 1:
        raise ValueError('claim count does not match selection kind')
    return slot


def parse_stage(stage, text):
    data = json_output(text)
    if data == {} and stage != 'read':
        return {}
    if not isinstance(data, dict) or set(data) != FIELDS[stage]:
        raise ValueError('invalid '+stage+' schema')
    for key, value in data.items():
        if not isinstance(value, str) or not value.strip() or '<|' in value:
            raise ValueError('invalid '+stage+' value')
        data[key] = ' '.join(value.split())
    if stage == 'rewrite' and not data['question'].endswith(('?', '？')):
        raise ValueError('expected standalone question')
    if stage != 'extract':
        for value in data.values():
            if re.search(r'(?i)\b(?:response|candidate|option|answer)\s*[:：]?\s*[AB]\b|候选[AB甲乙]|【记录结束】', value):
                raise ValueError('possible candidate or preference leakage')
    return data


class Run:
    def __init__(self, folder, prompts, model, reuse_from=None):
        self.reuse_from = reuse_from
        self.folder, self.prompts, self.model = folder, prompts, model
        self.local = None

    def request(self, i, stage, messages, images, backend='hy'):
        # Evidence stages share files across Judge backends. No text-only cache for images.
        judge = stage in ('base','i1')
        path = self.folder / f'{i:04d}.{backend}.{stage}.json'
        inputs = dict(messages=messages, image_hashes=[
            [im.width, im.height, sha(im.tobytes())] for im in images])
        if backend != 'hy':
            inputs['local_model'] = str(self.model)
        if not path.exists() and self.reuse_from:
            prior = self.reuse_from / path.name
            if prior.is_file():
                old = json.loads(prior.read_text())
                if old['inputs'] == inputs and old['valid']:
                    old['reused_from'] = str(prior.resolve())
                    save(path, old)
        if path.exists():
            result = json.loads(path.read_text())
            if result['inputs'] != inputs:
                raise RuntimeError('cached inputs changed: '+str(path))
        else:
            if backend != 'hy' and self.local is None:
                self.local = LocalJudge(self.model)
            start = time.monotonic()
            result = (call_hy(messages, images, judge) if backend=='hy'
                      else self.local(messages, images, 442000+2*i))
            result.update(inputs=inputs, seconds=time.monotonic()-start, backend=backend, stage=stage)
            save(path, result)
        if not result['valid']:
            raise RuntimeError('incomplete generation: '+str(path))
        return result

    def stage(self, i, name, data, images=()):
        parts = [dict(type='image') for _ in images] + [dict(type='text', text=dumps(data))]
        messages = [dict(role='system', content=self.prompts[name]), dict(role='user', content=parts)]
        result = self.request(i, name, messages, images)
        if name == 'extract' and self.prompts.get('extract_schema') == 'grounded_v3':
            return grounded_selection(result['final'], data)
        return parse_stage(name, result['final'])

    def extract(self, i, item):
        paths = item['images'][0]
        return self.stage(i, 'extract', dict(task=item['prompt'], criterion=item['criterion'],
                               task_images=len(paths), responses=item['responses']))

    def evidence(self, i, item):
        paths = item['images'][0]
        selection = self.extract(i, item)
        if not selection:
            return None, 'no_slot'
        if 'image_ids' in selection:
            # Never pass the two quotes or the hypothesized contrast to the rewriter.
            selection = {key: selection[key] for key in ('image_ids', 'anchor', 'attribute')}
        slot = self.stage(i, 'rewrite', dict(task_images=len(paths), selection=selection))
        if not slot:
            return None, 'no_question'
        images = []
        for p in paths:
            with Image.open(p) as im:
                images.append(im.convert('RGB'))
        answer = self.stage(i, 'read', {'question':slot['question']}, images)['answer']
        if answer.upper().rstrip('.') == 'UNKNOWN':
            return None, 'unknown'
        return slot['aspect'] + ' — ' + answer, 'injected'

    def pair(self, i, item, backend):
        base = self.request(i, 'base', *judge_input(item), backend=backend)
        note, state = self.evidence(i, item)
        save(self.folder / f'{i:04d}.assembly.json', dict(note=note, state=state))
        trial = self.request(i, 'i1', *judge_input(item,note), backend=backend) if note else base
        return dict(i=i, source=item['source'], id=item['id'], gold=item['gold'],
                    base=parse(base['final']), i1=parse(trial['final']), state=state,
                    base_strict=base['final'] in ('Answer: A','Answer: B'),
                    i1_strict=trial['final'] in ('Answer: A','Answer: B'))


def metrics(rows):
    n = len(rows)
    def correct(r, arm):
        return r[arm] == r['gold']
    scores = {arm:sum(correct(r,arm) for r in rows) for arm in ('base','i1')}
    return dict(n=n, correct=scores, accuracy={k:v/n for k,v in scores.items()},
                delta_pp=100*(scores['i1']-scores['base'])/n,
                rescued=sum(not correct(r,'base') and correct(r,'i1') for r in rows),
                harmed=sum(correct(r,'base') and not correct(r,'i1') for r in rows),
                format_rescues=sum(r['base'] is None and correct(r,'i1') for r in rows),
                invalid={arm:sum(r[arm] is None for r in rows) for arm in scores},
                strict={arm:sum(r[arm+'_strict'] for r in rows) for arm in scores},
                coverage=Counter(r['state'] for r in rows))


def summary(rows, folder, backend):
    groups = {s:metrics([r for r in rows if r['source']==s]) for s in sorted({r['source'] for r in rows})}
    costs = {}
    for stage in ('base','extract','rewrite','read','i1'):
        name = backend if stage in ('base','i1') else 'hy'
        paths = [folder / f"{r['i']:04d}.{name}.{stage}.json" for r in rows]
        logs = [json.loads(path.read_text()) for path in paths if path.exists()]
        costs[stage] = dict(backend=name, calls=len(logs), reused=sum('reused_from' in r for r in logs),
                            seconds=sum(r['seconds'] for r in logs))
        for field in ('prompt_tokens','completion_tokens'):
            tokens = [r['usage'].get(field) for r in logs]
            costs[stage][field] = None if None in tokens else sum(tokens)
    return dict(overall=metrics(rows), by_source=groups, stages=costs,
                macro_delta_pp=sum(g['delta_pp'] for g in groups.values())/len(groups))


def ordered(items):
    # Stable round-robin without looking at labels or past outcomes.
    groups = {}
    for i,t in enumerate(items):
        groups.setdefault(t['source'],[]).append(i)
    for ids in groups.values():
        ids.sort(key=lambda i:sha(('hy-v1/'+items[i]['id']).encode()))
    return [groups[s][n] for n in range(max(map(len,groups.values())))
            for s in sorted(groups) if n<len(groups[s])]


def panel_order(items, panel):
    if panel == 'default':
        return ordered(items)
    if panel not in ('debug8', 'transfer16'):
        raise ValueError('unknown panel')
    size = 8 if panel == 'debug8' else 16
    entries = json.loads((ROOT/f'i1_hy_{panel}.json').read_text())
    ids = [r['i'] for r in entries]
    if len(set(ids)) != size or len(ids) != size or any(
            not 0 <= r['i'] < len(items) or items[r['i']]['id'] != r['id'] for r in entries):
        raise ValueError(panel+' requires the original target_v1 item order')
    return ids


def preview(runner, items, ids, version):
    rows = []
    invalid = []
    for i in ids:
        row = dict(i=i, source=items[i]['source'])
        try:
            row['selection'] = runner.extract(i, items[i])
        except ValueError as exc:
            # Finish the text-only audit without feeding malformed slots downstream.
            if version != 'extract' or not (runner.folder/f'{i:04d}.hy.extract.json').is_file():
                raise
            row.update(selection=None, error=str(exc))
            invalid.append(i)
        if version == 'evidence':
            row['note'], row['state'] = runner.evidence(i, items[i])
            if row['selection']:
                record = json.loads((runner.folder/f'{i:04d}.hy.rewrite.json').read_text())
                row['slot'] = parse_stage('rewrite', record['final'])
        rows.append(row)
        print(dumps(row), flush=True)
    save(runner.folder/f'{version}.{len(ids)}.json', rows)
    if invalid:
        raise RuntimeError('invalid selections retained for review: '+str(invalid))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--version', choices=['api','hybrid','both','extract','evidence'], required=True)
    ap.add_argument('--panel', choices=['default','debug8','transfer16'], default='default')
    ap.add_argument('--local', choices=['8B','4B'], default='8B')
    ap.add_argument('--items', type=Path, default=ITEMS)
    ap.add_argument('--prompts', type=Path, default=PROMPTS)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--reuse-from', type=Path, help='prior run with matching data and inference code')
    ap.add_argument('--count', type=int, help='prefix of frozen order (default 8, transfer16 uses 16)')
    ap.add_argument('--run', action='store_true', help='actually send HY requests and run selected Judges')
    args = ap.parse_args()
    if args.count is None:
        args.count = 16 if args.panel=='transfer16' else 8
    if not args.items.is_file():
        ap.error('Missing data. Restore the private I1 kit as described in START_HERE.md')
    items = list(map(json.loads,args.items.read_text().splitlines()))
    for item in items:
        item['images'] = [[str(args.items.resolve().parent / path) for path in group]
                          for group in item['images']]
    order = panel_order(items, args.panel)
    if len({t['id'] for t in items})!=len(items) or not 1<=args.count<=len(order):
        ap.error('duplicate ids or invalid count')
    ids = order[:args.count]
    prompts = json.loads(args.prompts.read_text())
    if set(prompts) != set(FIELDS) and not (
            set(prompts) == set(FIELDS) | {'extract_schema'} and
            prompts['extract_schema'] == 'grounded_v3'):
        ap.error('unexpected prompt keys')
    model = Path(os.environ.get('I1_MODEL_DIR', ROOT.parent.parent / ('Qwen3-VL-'+args.local+'-Thinking'))).expanduser().resolve()
    backends = {'api':['hy'],'hybrid':[args.local],'both':['hy',args.local]}.get(args.version, [])
    # The same folder can be used for the two versions or a longer prefix.
    manifest = dict(code={s:sha((ROOT/s).read_bytes()) for s in
                         ['i1_hy.py','i1_judge_core.py']},
                    system=system, prompts=prompts, endpoint=ENDPOINT, hy=MODEL,
                    aux_think=AUX_THINK, aux_limit=AUX_LIMIT,
                    items_sha=sha(args.items.read_bytes()), panel=args.panel, order=order, limit=limit)
    if args.reuse_from:
        if args.reuse_from.resolve()==args.out.resolve():
            ap.error('use a different output folder for a prompt variant')
        previous=json.loads((args.reuse_from/'manifest.json').read_text())
        for key in manifest:
            if key!='prompts' and previous.get(key)!=manifest[key]:
                ap.error('incompatible prior run: '+key)
    manifest['reuse_from']=str(args.reuse_from.resolve()) if args.reuse_from else None
    for i in ids:
        t=items[i]
        if t['gold'] not in ('A','B') or len(t['responses'])!=2 or len(t['images'])!=3:
            ap.error(f'invalid input {i}')
        if backends:
            judge_input(t)
    print(dumps(dict(version=args.version, model=MODEL, aux_think=AUX_THINK, aux_limit=AUX_LIMIT, panel=args.panel, backends=backends, count=len(ids), ids=ids,
                     sources=Counter(items[i]['source'] for i in ids), execute=args.run)))
    if not args.run:
        return
    if not api_key():
        ap.error('set I1_API_KEY for the selected endpoint (HY4_API_KEY only for HY)')
    if args.local in backends:
        gpu=os.environ.get('CUDA_VISIBLE_DEVICES','')
        if not gpu.isdigit() or int(gpu)==1:
            ap.error('set CUDA_VISIBLE_DEVICES to one available GPU other than 1')
        if not (model/'config.json').exists():
            ap.error('missing local model '+str(model))
    args.out.mkdir(parents=True,exist_ok=True)
    with (args.out/'lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        path=args.out/'manifest.json'
        if path.exists() and json.loads(path.read_text())!=manifest:
            ap.error('configuration changed; choose a new --out')
        save(path,manifest)
        runner=Run(args.out,prompts,model,args.reuse_from)
        if not backends:
            preview(runner, items, ids, args.version)
            return
        for backend in backends:
            rows=[]
            for i in ids:
                row=runner.pair(i,items[i],backend)
                rows.append(row)
                print(backend,i,row['state'],flush=True)
            report=summary(rows,args.out,backend)
            save(args.out/f'{backend}.{len(ids)}.json',dict(pairs=rows,**report))
            print(dumps(report))


if __name__=='__main__':
    main()
