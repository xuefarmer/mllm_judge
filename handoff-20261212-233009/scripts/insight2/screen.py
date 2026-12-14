#!/usr/bin/env python3
"""insight2 / VL-RewardBench screening.

Input : data/insight2_vlrb/screen_worksheet.json  (187 candidates)
        data/vl_rewardbench/data/test-00000-of-00001.parquet (cross-check human_ranking)
Output: data/insight2_vlrb/screen_decisions.jsonl (per-row decision + audit fields)
        data/insight2_vlrb/screen_summary.json

Validity rules (a row is KEEP iff all hold):
  R1 image file exists
  R2 gt is verifiable: gt is an option letter present in the query choices,
     OR gt is a value that maps uniquely to one choice letter,
     OR (open-value format) gt carries a numeric value
  R3 pref answer is extractable and matches gt (letter equality, or |dv|<=tol)
  R4 wrong answer is extractable and differs from gt
Cross-check: pref/wrong assignment direction vs parquet human_ranking (report only).
Stratification (not a filter): arm = proxy_pos (n_wrong_only_nums>=1) / proxy_zero.
"""
import json, re, os, sys, math
from collections import Counter, defaultdict

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
WS = os.path.join(ROOT, 'data/insight2_vlrb/screen_worksheet.json')
PQ = os.path.join(ROOT, 'data/vl_rewardbench/data/test-00000-of-00001.parquet')
OUT_DEC = os.path.join(ROOT, 'data/insight2_vlrb/screen_decisions.jsonl')
OUT_SUM = os.path.join(ROOT, 'data/insight2_vlrb/screen_summary.json')

# ---------- choice parsing ----------
def parse_choices(query):
    m = re.search(r'(?:Choices|Options):\s*\n?(.*)$', query, re.S)
    if not m:
        return None
    choices = {}
    for line in m.group(1).strip().splitlines():
        mm = re.match(r'\s*\(?([A-J])\)?\s*[:：\.]\s*(.+?)\s*$', line)
        if mm:
            choices[mm.group(1)] = mm.group(2)
    return choices or None

# ---------- value normalisation ----------
def floats_in(s):
    s = s.replace(',', '').replace('−', '-')
    return [float(x) for x in re.findall(r'[-+]?\d+\.?\d*(?:[eE][-+]?\d+)?', s)]

def expand_sqrt(t):
    """4√3 / 4\\sqrt{3} -> 6.928..., √122 / \\sqrt{122} -> 11.045... (pure-numeric args only)"""
    t = re.sub(r'(\d+(?:\.\d+)?)\s*√\s*\{?(\d+(?:\.\d+)?)\}?',
               lambda m: repr(float(m.group(1)) * math.sqrt(float(m.group(2)))), t)
    t = re.sub(r'√\s*\{?(\d+(?:\.\d+)?)\}?',
               lambda m: repr(math.sqrt(float(m.group(1)))), t)
    t = re.sub(r'(\d+(?:\.\d+)?)\s*\\sqrt\s*\{\s*(\d+(?:\.\d+)?)\s*\}',
               lambda m: repr(float(m.group(1)) * math.sqrt(float(m.group(2)))), t)
    t = re.sub(r'\\sqrt\s*\{\s*(\d+(?:\.\d+)?)\s*\}',
               lambda m: repr(math.sqrt(float(m.group(1)))), t)
    return t

def safe_number(s):
    """float value of s only when s is unambiguously a single quantity
    (plain number, number+unit, '<word> = number+unit', \\sqrt{N} or a√b); else None."""
    t = s.strip().replace('$', '')
    t = expand_sqrt(t)
    t = re.sub(r'\\(?:mathrm|text|mathbf)\s*\{[^}]*\}', ' ', t)
    t = t.replace('\\!', ' ').replace('\\,', ' ').replace('\\;', ' ').replace('~', ' ')
    t = re.sub(r'\^?\\?circ|°|掳', '', t)
    t = t.replace('−', '-').replace(',', '')
    t = re.sub(r'([a-zA-Z]{1,4})\s*\^\s*\{?\d+\}?', r'\1', t)  # cm^3 -> cm
    t = re.sub(r'\s*\^\s*\{?\d+\}?', '', t)                    # stray unit exponents ^{3}
    t = t.strip()
    m = re.fullmatch(r'\\sqrt\{?\s*([-+]?\d+\.?\d*)\s*\}?', t)
    if m:
        return math.sqrt(float(m.group(1)))
    m = re.fullmatch(r'[a-zA-Z]+\s*=\s*(.+)', t)  # x = 8 cm / VOLUME = 944.07 cm^3
    if m:
        t = m.group(1).strip()
    m = re.fullmatch(r'([-+]?\d+(?:\.\d+)?)\s*[a-zA-Z]{0,4}', t)
    return float(m.group(1)) if m else None

def norm_str(s):
    s = s.lower()
    s = re.sub(r'\\(?:mathrm|text|mathbf|left|right|,|;|!|\s)\b?', '', s)
    s = s.replace('$', '').replace(' ', '').replace('{', '').replace('}', '')
    s = re.sub(r'\^?\\?circ|°|掳', '', s)
    return s

def close(a, b, rtol=1e-3, atol=1e-6):
    return abs(a - b) <= max(atol, rtol * max(abs(a), abs(b)))

def gt_to_letter(gt, choices):
    """map a value-form gt to a unique choice letter; None if impossible"""
    gv = safe_number(gt)
    ngt = norm_str(gt)
    hits = []
    for L, txt in choices.items():
        cv = safe_number(txt)
        if gv is not None and cv is not None and close(gv, cv):
            hits.append(L)
        elif ngt and norm_str(txt) == ngt:
            hits.append(L)
    return hits[0] if len(set(hits)) == 1 else None

# ---------- answer extraction ----------
def extract_letter(resp, valid_letters):
    window = resp[-400:]
    cands = []  # (pos, letter)
    pats = [
        r'(?i)(?:correct\s+)?(?:answer|option|choice)\s*(?:is|:)?\s*[:=\-]?\s*[\(\*\\]*\s*(?:boxed\{)?\s*\(?([A-J])\)?\b',
        r'(?m)^\s*\(?([A-J])\)?\s*[:：\.、]\s*\S',
        r'[\(\s\*]([A-J])[\)\*]?\s*[:：]\s*\S',
        r'boxed\{\\?(?:text\{)?\s*\(?([A-J])\)?\s*\}?\}',
    ]
    for i, p in enumerate(pats):
        for m in re.finditer(p, window):
            L = m.group(1).upper()
            if L in valid_letters:
                cands.append((i, m.start(1), L))
    if not cands:
        return None
    # explicit "answer/option is X" (pattern 0) wins; otherwise latest position
    p0 = [c for c in cands if c[0] == 0]
    pool = p0 if p0 else cands
    pool.sort(key=lambda c: c[1])
    return pool[-1][2]

def extract_value(resp):
    m = list(re.finditer(r'(?i)final\s+value\s*[:：]?\s*(.+)', resp))
    if m:  # 'Final value:' present -> trust only that segment, never fall through
        fv = floats_in(expand_sqrt(m[-1].group(1)))
        return fv[-1] if fv else None
    window = resp[-200:]
    window = re.sub(r'\^\{?\\?(?:circ|degree)\}?', '', window)  # 62^\circ -> 62
    window = re.sub(r'(?<=[a-zA-Z}\)])\s*\^\s*\{?\d+\}?', '', window)  # cm^3, x^2 unit exponents
    fv = floats_in(expand_sqrt(window))
    return fv[-1] if fv else None

def extract_answer(resp, choices):
    """returns dict(kind='letter'|'value'|None, letter=..., value=...)"""
    if choices:
        L = extract_letter(resp, set(choices))
        if L:
            return {'kind': 'letter', 'letter': L, 'value': None}
    v = extract_value(resp)
    if v is not None:
        rec = {'kind': 'value', 'letter': None, 'value': v}
        if choices:
            hits = [c for c, t in choices.items()
                    if safe_number(t) is not None and close(v, safe_number(t))]
            if len(set(hits)) == 1:
                rec['letter'] = hits[0]
        return rec
    return {'kind': None, 'letter': None, 'value': None}

# ---------- row verification ----------
def verify(r):
    reasons = []
    if not os.path.exists(os.path.join(ROOT, r['image'])):
        reasons.append('image_missing')
    gt = r['gt'].strip().upper()
    choices = parse_choices(r['query'])
    gt_is_letter = bool(re.fullmatch(r'[A-J]', gt))

    gt_letter, gt_value = None, None
    if choices and gt_is_letter:
        if gt not in choices:
            reasons.append('gt_not_in_choices')
        else:
            gt_letter = gt
    elif choices:
        gt_letter = gt_to_letter(r['gt'], choices)
        if gt_letter is None:
            reasons.append('gt_unmapped')
    else:
        gt_value = safe_number(r['gt'])
        if gt_value is None:
            reasons.append('gt_unverifiable')

    wa = extract_answer(r['wrong'], choices)
    pa = extract_answer(r['pref'], choices)

    def matches_gt(ans):
        if gt_letter:
            return ans['letter'] == gt_letter if ans['letter'] else None
        if gt_value is not None and ans['value'] is not None:
            return close(ans['value'], gt_value)
        return None

    pm, wm = matches_gt(pa), matches_gt(wa)
    if pm is None:
        reasons.append('pref_unparsed' if pa['kind'] is None else 'pref_unverifiable')
    elif not pm:
        reasons.append('pref_mismatch_gt')
    if wm is None:
        reasons.append('wrong_unparsed' if wa['kind'] is None else 'wrong_unverifiable')
    elif wm:
        reasons.append('wrong_matches_gt')

    keep = not reasons
    return keep, reasons, {
        'choices': sorted(choices) if choices else None,
        'gt_letter': gt_letter, 'gt_value': gt_value,
        'wrong_ans': wa, 'pref_ans': pa,
        'pref_matches_gt': pm, 'wrong_matches_gt': wm,
        'format': 'mc' if choices else 'open_value',
    }

# ---------- parquet cross-check ----------
def load_parquet_check():
    try:
        import pyarrow.parquet as pq
        t = pq.read_table(PQ, columns=['id', 'models', 'human_ranking'])
        idx = {}
        for i in range(t.num_rows):
            idx[t['id'][i].as_py()] = (t['models'][i].as_py(), t['human_ranking'][i].as_py())
        return idx
    except Exception as e:
        print(f'[warn] parquet cross-check skipped: {e}', file=sys.stderr)
        return {}

def main():
    ws = json.load(open(WS))
    pq_idx = load_parquet_check()
    decisions, summary = [], Counter()
    by_source = defaultdict(Counter)
    for r in ws:
        keep, reasons, audit = verify(r)
        # cross-check direction
        xq = None
        key = r['row_id'] if r['row_id'] in pq_idx else re.sub(r'-\d+$', '', r['row_id'])
        if key in pq_idx:
            models, ranking = pq_idx[key]
            try:
                wi, pi = models.index(r['wrong_model']), models.index(r['pref_model'])
                xq = 'consistent' if ranking[pi] < ranking[wi] else 'INCONSISTENT'
            except (ValueError, IndexError, TypeError):
                xq = 'unverifiable'
        arm = 'proxy_pos' if r['n_wrong_only_nums'] >= 1 else 'proxy_zero'
        decisions.append({
            'row_id': r['row_id'], 'qid': r['qid'], 'source': r['source'],
            'keep': keep, 'drop_reasons': reasons, 'arm': arm,
            'n_wrong_only_nums': r['n_wrong_only_nums'],
            'xcheck_human_ranking': xq, **audit,
        })
        summary['keep' if keep else 'drop'] += 1
        for x in reasons:
            summary[f'reason:{x}'] += 1
        by_source[r['source']]['keep' if keep else 'drop'] += 1
        if xq:
            summary[f'xcheck:{xq}'] += 1

    with open(OUT_DEC, 'w') as f:
        for d in decisions:
            f.write(json.dumps(d, ensure_ascii=False) + '\n')
    out = {
        'n_total': len(decisions),
        'summary': dict(summary),
        'by_source': {k: dict(v) for k, v in by_source.items()},
        'kept_by_arm': dict(Counter(d['arm'] for d in decisions if d['keep'])),
        'kept_by_format': dict(Counter(d['format'] for d in decisions if d['keep'])),
    }
    json.dump(out, open(OUT_SUM, 'w'), ensure_ascii=False, indent=2)
    print(json.dumps(out, ensure_ascii=False, indent=2))

if __name__ == '__main__':
    main()
