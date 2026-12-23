"""Dated, disjoint incremental cohorts. Price acquisition is stage-gated."""
import json
from collections import defaultdict
from datetime import timedelta

from ashare_event.common import ROOT, digest, parse_time, read_json, write_json
from ashare_event.cycle_market import covered_samples, load_calendar, load_price_data, price_windows
from ashare_event.incremental_cycle import fingerprint, source_fingerprints
from ashare_event.incremental_data import archive_usage
from ashare_event.v4_data import V3, V4Client, calendar_for, map_event
from ashare_event.v4_news import load_news
from ashare_event.v4_pipeline import time_now
from scripts.v5_data import BLIND, EDGES, EXTRA, OUT as V5, POOL, enrich
from scripts.v5_train import SETTINGS

OUT = ROOT/'runs/20261223-v6'
BATCH = ROOT/'data/batches/v6_extra'
DESIGN = ROOT/'scripts/v6_plan.json'
CFG = read_json(DESIGN)
SPLITS = CFG['splits']
OLD = [POOL,EXTRA,BLIND]


def bounds(split):
    i = SPLITS.index(split)
    return tuple(parse_time(s) for s in CFG['bounds'][i:i+2])


def locked_write(path, payload):
    if path.exists():
        if read_json(path)['state'] != payload:
            raise PermissionError('Frozen record differs: '+path.name)
    else:
        write_json(path, dict(time=time_now(),state=payload))


def input_proof():
    files = [DESIGN, V3, EDGES, V5/'freeze.json', V5/'model.json']
    files += [V5/('labels_'+s+'_0.json') for s in SPLITS[:-1]]
    files += [p/file for p in OLD+[BATCH] for file in ['manifest.json','news.jsonl']]
    files += [BATCH/'provenance.jsonl',BATCH/'schedule.json']
    files += [ROOT/'scripts'/n for n in ['v5_data.py','v5_train.py','v6_collect.py','v6_data.py',
                                         'v6_factors.py','v6_model.py','v6_cycle.py']]
    return {**source_fingerprints(), **{p.relative_to(ROOT).as_posix():fingerprint(p) for p in files}}


def register():
    if (OUT/'plan.json').exists():
        if read_json(OUT/'plan.json')['state']['inputs'] != input_proof():
            raise PermissionError('Registered research inputs differ')
        return
    news = load_news(BATCH)
    existing = [e for pool in OLD for e in load_news(pool)]
    for key in ('id','content_hash','event_group'):
        keys = {e[key] for e in news}
        if len(keys)!=len(news) or keys.intersection(e[key] for e in existing):
            raise ValueError('Overlapping supplement: '+key)
    locked_write(OUT/'plan.json',dict(inputs=input_proof(),design=CFG,count=len(news),prior=len(existing)))


def mapping(split):
    left, end = bounds(split)
    cutoff = end - timedelta(days=CFG['signal_reserve_days'])
    with (BATCH/'provenance.jsonl').open(encoding='utf8') as fp:
        anchors = {r['id']:parse_time(r['anchor']) for r in map(json.loads,fp)}
    rows, audit = [], []
    feature_config, edges = read_json(V3)['feature_config'],read_json(EDGES)['edges']
    for e in load_news(BATCH):
        pub = parse_time(e['published_at'])
        if (left<=pub<end) != (e['split']==split):
            raise ValueError('Misdated article')
        if e['split']!=split:
            continue
        at = anchors[e['id']]
        if (e['prior_status']!='unseen' or not pub<=parse_time(e['modified_at'])<=at
                or at>pub+timedelta(minutes=CFG['publication_delay'])):
            raise ValueError('Retrospective or revised input')
        stocks = [c for c in map_event(e,SETTINGS[1],feature_config,edges) if c['eligible']]
        active = bool(stocks) and pub<cutoff
        audit.append(dict(id=e['id'],admitted=active,codes=[c['code'] for c in stocks],
                          reason='reserve' if pub>=cutoff else 'mapped' if stocks else 'unmapped'))
        if active:
            rows.append({**e,'candidates':stocks,'probability':1.0,'origin':'v6_extra'})
    return rows,audit


def calendar(split, client):
    if split=='repeat':
        return load_calendar(client,parse_time('2026-06-01'),parse_time('2026-12-18'))
    return calendar_for(split,client,SETTINGS[1])


def dependency(split):
    paths = [OUT/'plan.json']
    if split in ('forward','repeat'):
        paths += [OUT/'selection.json',OUT/'lock_forward.json']
    if split=='repeat':
        paths += [OUT/'forward_summary.json',OUT/'lock_repeat.json']
    return {f.name:fingerprint(f) for f in paths}


def acquire(split):
    if not (OUT/'plan.json').exists():
        raise PermissionError('Register before acquisition')
    register()
    if split in ('forward','repeat'):
        from scripts.v6_cycle import verify_lock
        verify_lock(split)
    key = dependency(split)
    rows,audit = mapping(split)
    left,end = bounds(split)
    requests = list(price_windows(rows,end,CFG['market_buffer_days']))
    stage = OUT/split
    manifest = stage/'market.json'
    state = dict(dependencies=key,selection=digest(audit),windows=len(requests))
    locked_write(stage/'access.json',state)
    if manifest.exists():
        if read_json(manifest)['state']!=state:
            raise PermissionError('Prices already collected under another lock')
        return
    print('acquire',split,len(audit),'articles',len(rows),'events',len(requests),'windows',flush=True)
    archive_usage([dict(news_id=e['id'],event_group=e['event_group'],split=split,code=c['code'],
                        return_exposed=True,purpose='v6_'+split) for e in rows for c in e['candidates']],
                  BATCH.name,OUT.name)
    client = V4Client(end)
    errors = []
    try:
        calendar(split,client)
        for i,(code,start,stop,_) in enumerate(requests,1):
            try:
                load_price_data(client,code,start,stop)
            except PermissionError:
                raise
            except (OSError,ValueError,RuntimeError) as exc:
                errors.append(dict(code=code,start=start.isoformat(),error=str(exc)))
                write_json(stage/'errors.json',errors)
                if len(errors)>=5:
                    raise
            if i%25==0 or i==len(requests):
                print(split,i,'/',len(requests),'errors',len(errors),flush=True)
        if errors:
            raise RuntimeError('Resolve market gaps before analysis')
        write_json(manifest,dict(state=state,time=time_now(),audit=audit,
                                 files={str(p.relative_to(ROOT)):fingerprint(p) for p in sorted(client.used_files)}))
    finally:
        client.close()


def add_factors(events,pool):
    """Supply only strictly earlier, already observable history for this issuer."""
    from scripts.v6_factors import v6_features
    batches = {e['id']:e for e in events}
    seen = defaultdict(list)
    observed = set()
    for article in load_news(pool):
        pub = parse_time(article['published_at'])
        if article['id'] in batches:
            observed.add(article['id'])
            for c in batches[article['id']]['candidates']:
                history = [p for p in seen[c['code']] if
                           pub-timedelta(days=30)<=parse_time(p['published_at'])<pub and
                           parse_time(p['modified_at'])<pub]
                c['features'].update(v6_features(article,c,history))
        for issuer in article['issuer_matches']:
            seen[issuer['code']].append(article)
    if observed!=set(batches):
        raise ValueError('Missing source articles for factors')


def supplemental(split):
    stage = OUT/split
    rows,audit = mapping(split)
    left,end = bounds(split)
    data = read_json(stage/'market.json')
    state = read_json(stage/'access.json')['state']
    if (data['state']!=state or state['dependencies']!=dependency(split)
            or data['audit']!=audit or state['selection']!=digest(audit)):
        raise PermissionError('Market replay does not match the registration')
    client = V4Client(end,data['files'])
    try:
        days = calendar(split,client)
        samples,coverage = covered_samples(rows,client,days,end,
                               {**SETTINGS[1],'market_buffer_days':CFG['market_buffer_days']})
    finally:
        client.close()
    write_json(stage/'coverage.json',coverage)
    enrich(rows,BATCH,end,client.past)
    add_factors(rows,BATCH)
    prices = {(s['news']['id'],s['candidate']['code']):s for s in samples}
    return rows,prices,days,left,end


def original():
    """The V5 development labels are immutable. Never import the old June-November evaluation."""
    rows = [r for s in SPLITS[:-1] for r in read_json(V5/('labels_'+s+'_0.json'))]
    for pool,periods in [(POOL,SPLITS[:3]),(EXTRA,['forward'])]:
        events = {}
        for row in rows:
            if row['source_period'] in periods and 'features' in row:
                e = events.setdefault(row['news_id'],{'id':row['news_id'],'candidates':[]})
                e['candidates'].append(row)
        add_factors(list(events.values()),pool)
    return rows
