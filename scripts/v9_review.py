"""Lock delivery attribution, prepare blinded text tasks, then evaluate completed labels."""
import argparse
from collections import Counter
import csv
from datetime import timedelta
from hashlib import sha256
import json
from pathlib import Path

from ashare_event.common import ROOT, parse_time, read_json, write_csv
from ashare_event.v4_news import load_news
from scripts.v6_data import bounds, locked_write
from scripts.v8_data import BATCH, validate_anchor
from scripts.v9_delivery import PriorDeliveries, attribution
from scripts.v9_metrics import evaluate

SCOPE = ROOT/'runs/20261226-v9-scope'
OUT = ROOT/'runs/20261227-v9-review'
STAGES = dict(early=('validation','holdout'), late=('forward','repeat'))


def hash_file(p):
    return sha256(p.read_bytes()).hexdigest()


def lock():
    prereg = read_json(SCOPE/'文本判读登记.json')['state']['sha256']
    for key, val in prereg.items():
        if hash_file(SCOPE/key) != val:
            raise PermissionError('Changed sampling or protocol file '+key)
    files = [SCOPE/'文本判读登记.json', BATCH/'manifest.json', ROOT/'scripts/v6_plan.json']
    files += [ROOT/'scripts'/f for f in ('v9_delivery.py','v9_metrics.py','v9_review.py','v8_data.py','v6_data.py')]
    for n in ('provenance','screening','news'):
        p = BATCH/(n+'.jsonl')
        if hash_file(p) != read_json(BATCH/'manifest.json')[n+'_sha256']:
            raise PermissionError('Archive hash mismatch '+n)
        files.append(p)
    locked_write(OUT/'rules.json',dict(code={p.relative_to(ROOT).as_posix():hash_file(p) for p in files},
                 eligibility='Verify directly stated completed supply. Keep all old labels for comparison. '
                             'Observed in timestamp order, grouped within 72h. No synthetic issuer for unmatched news.',
                 blinded='Independent decisions by issuer for all sampled stories mixed with targeted positives. '
                         'Excluded no-match articles and supplemental reviews are tallied separately.'))


def stable(path, value):
    raw = (json.dumps(value,ensure_ascii=False,sort_keys=True,indent=2)+'\n').encode()
    if not path.exists():
        path.parent.mkdir(exist_ok=True,parents=True)
        with path.open('xb') as f:
            f.write(raw)
    if path.read_bytes() != raw:
        raise ValueError('File differs from first pass '+path.name)


def source_rows():
    events = load_news(BATCH)
    def lines(name):
        with (BATCH/(name+'.jsonl')).open(encoding='utf8') as f:
            return [json.loads(s) for s in f]
    source, prior = lines('provenance'), lines('screening')
    if not len(events) == len(source) == len(prior):
        raise ValueError('Incomplete source')
    limits = {s:bounds(s)[1]-timedelta(days=14) for s in ('train',*STAGES['early'],*STAGES['late'])}
    for e,a,k in sorted(zip(events,source,prior),key=lambda t:(t[1]['anchor'],t[0]['published_at'],t[0]['id'])):
        at = validate_anchor(e,a)
        if k['id']!=e['id']:
            raise ValueError('Misaligned reference screen')
        yield e,a['anchor'],set(k['codes']),at>=limits[e['split']]


def make(stage):
    lock()
    if stage=='late':
        if not (OUT/'early/complete.json').exists():
            raise PermissionError('Finish early adjudication first')
        finish('early')
    folder = OUT/stage
    with (SCOPE/'分层抽样原件.csv').open(encoding='utf-8-sig') as f:
        sample = {r['编号']:r for r in csv.DictReader(f) if r['阶段'] in STAGES[stage]}
    duplicate = PriorDeliveries()
    key,blind,all_rows = {},[],[]
    for e,anchor,old,reserve in source_rows():
        if e['split'] not in STAGES[stage]:
            continue
        uid = e['id']
        candidates = {m['code']:m for m in e['issuer_matches']}
        preds = {}
        for code,m in candidates.items():
            why,c = attribution(e,m)
            if c:
                group = duplicate.accept(uid,anchor,c)
                why = 'confirmed' if group==uid else 'retelling'
                c = {**c,'group':group}
            preds[code] = dict(reason=why, evidence=c, v9=why=='confirmed', v8=code in old)
        if reserve:
            continue
        all_rows.append(dict(id=uid,split=e['split'],anchor=anchor,legacy=sorted(old),pairs=preds))
        if uid not in sample and not any(p['v9'] for p in preds.values()):
            continue
        tok = sha256(('blinded-v9-01|'+uid).encode()).hexdigest()[:12]
        if tok in key:
            raise ValueError('Blind identifier collision')
        info = sample.get(uid)
        key[tok] = dict(id=uid,split=e['split'],pairs=preds,
                        probability=float(info['纳入概率']) if info else None,
                        stratum=info['类别'] if info else None)
        blind.append(dict(key=tok,title=e['title'],body=e['content'],
                          companies={code:m['name'] for code,m in candidates.items()}))
    if not set(sample).issubset({r['id'] for r in key.values()}):
        raise ValueError('Sample row omitted')
    stable(folder/'blind.json',sorted(blind,key=lambda r:r['key']))
    stable(folder/'key.json',key)
    stable(folder/'all.json',all_rows)
    locked_write(folder/'tasks.json',{n:hash_file(folder/(n+'.json')) for n in ('blind','key','all')})
    print(stage,'blind articles',len(blind))


def unpack(keys,answers):
    if set(keys)!=set(answers):
        raise ValueError('Incomplete label set')
    records=[]
    for token,k in keys.items():
        verdict = answers[token]
        if not isinstance(verdict.get('reason'),str) or not verdict['reason'].strip():
            raise ValueError('Missing label reason '+token)
        yes, uncertain = set(verdict.get('yes',[])),set(verdict.get('uncertain',[]))
        if yes & uncertain or (yes|uncertain)-set(k['pairs']):
            raise ValueError('Invalid issuer label '+token)
        for code,p in k['pairs'].items():
            truth = 'yes' if code in yes else 'uncertain' if code in uncertain else 'no'
            records.append(dict(id=k['id'],split=k['split'],stratum=k['stratum'],probability=k['probability'],
                                code=code,truth=truth,note=verdict['reason'],v8=p['v8'],v9=p['v9'],
                                reason=p['reason']))
    return records


def finish(stage):
    lock()
    folder = OUT/stage
    for n,h in read_json(folder/'tasks.json')['state'].items():
        if hash_file(folder/(n+'.json'))!=h:
            raise PermissionError('Changed audit inputs '+n)
    labels = folder/'labels.json'
    locked = read_json(folder/'key.json')
    records = unpack(locked,read_json(labels))
    universe = read_json(folder/'all.json')
    metrics, diagnostics = [], {}
    for split in STAGES[stage]:
        pool = [r for r in records if r['split']==split and r['probability']]
        frame = [r for r in universe if r['split']==split]
        census = [r for r in records if r['split']==split and r['v9']]
        if len(census)!=sum(p['v9'] for r in frame for p in r['pairs'].values()):
            raise ValueError('Incomplete review of positive signals')
        diagnostics[split] = dict(articles=len(frame),old=sum(bool(r['legacy']) for r in frame),
            new=sum(any(p['v9'] for p in r['pairs'].values()) for r in frame),
            union=sum(bool(r['legacy']) or any(p['v9'] for p in r['pairs'].values()) for r in frame),
            sampled_without_matches=sum(r['split']==split and not r['pairs'] for r in locked.values()),
            census=dict(Counter(r['truth'] for r in census)))
        for stratum in ['all']+sorted({r['stratum'] for r in pool}):
            for variant in ('v8','v9'):
                rows=[dict(r,predicted=r[variant]) for r in pool if stratum=='all' or stratum==r['stratum']]
                metrics.append(dict(split=split,stratum=stratum,screen=variant,**evaluate(rows)))
    locked_write(folder/'complete.json',dict(tasks=hash_file(folder/'tasks.json'),labels=hash_file(labels),
                 rules=hash_file(OUT/'rules.json'),diagnostics=diagnostics,metrics=metrics))
    write_csv(folder/'文本逐对核验.csv',records)
    write_csv(folder/'分层指标.csv',metrics)
    print(stage, diagnostics)


if __name__=='__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('action',choices=['make','finish'])
    ap.add_argument('stage',choices=list(STAGES))
    args=ap.parse_args()
    (make if args.action=='make' else finish)(args.stage)
