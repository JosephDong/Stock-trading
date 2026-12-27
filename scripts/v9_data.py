"""Price-free qualification and bounded, replayable market inputs for V9."""
from collections import defaultdict
from datetime import timedelta

from ashare_event.common import ROOT, digest, parse_time, read_json, write_json
from ashare_event.cycle_market import covered_samples, load_price_data, price_windows
from ashare_event.incremental_cycle import fingerprint
from ashare_event.incremental_data import archive_usage
from ashare_event.strategy_a_v2 import pair_features
from ashare_event.v4_data import V3, V4Client, map_event
from ashare_event.v4_factors import v4_features
from ashare_event.v4_news import load_news
from ashare_event.v4_pipeline import time_now
from scripts.v6_cycle import immutable
from scripts.v6_data import EDGES, SPLITS, SETTINGS, bounds, calendar, locked_write
from scripts.v8_data import union, validate_anchor
from scripts.v8_mapping import map_intraday
from scripts.v9_collect import BATCH, MANIFEST, _lines
from scripts.v9_context import extended
from scripts.v9_delivery import PriorDeliveries

OUT=ROOT/'runs/20261227-v9'
DESIGN=ROOT/'scripts/v9_design.json'
PLAN=read_json(DESIGN)


def latency(published, anchor):
    if anchor is None:
        return {'observed_intraday':0.,'observation_lag':0.}
    pub, seen = parse_time(published), parse_time(anchor)
    seconds = (seen-pub).total_seconds()
    if pub.date()!=seen.date() or not 0<=seconds<=5400:
        raise ValueError('Unusable publication/observation interval')
    return {'observed_intraday':1.,'observation_lag':seconds/5400.}


def qualify(article, anchor, args, prior):
    base, factors, edges=args
    legacy=map_event(article,*args)
    precision=map_intraday(article,*args)
    picks={p['code']:p for p in union(legacy,precision)}
    diagnostics=[]
    for issuer in article['issuer_matches']:
        reason,claim=extended(article,issuer)
        if not claim:
            continue
        code=issuer['code']
        group=prior.accept(article['id'],anchor,claim)
        if group!=article['id']:
            reason='retelling'
            picks.pop(code,None)
        elif code not in picks:
            info=pair_features(article,issuer,factors,1-article['novelty_similarity'])
            if any(info['features'][k] for k in ('negated','limited_impact','identity_mismatch','customer_role')):
                reason='blocked_by_role'
            else:
                picks[code]=dict(code=code,name=issuer['name'],known_from=issuer['known_from'],
                    role=info['role'],expert_score=info['expert_score'],features=info['features'],
                    eligible=True,v3_eligible=False,route='direct',legacy=False,precision=False,
                    evidence_type=claim['source'],match=reason)
        diagnostics.append(dict(code=code,reason=reason,group=group,claim=claim))
    for c in picks.values():
        c['features'].update(latency(article['published_at'],anchor))
    return [picks[k] for k in sorted(picks)],diagnostics,[c['code'] for c in legacy if c['eligible']]


def mapping():
    events=load_news(BATCH)
    sources,screen=_lines('provenance'),_lines('screening')
    if not len(sources)==len(events)==len(screen):
        raise ValueError('Incomplete publication history')
    for name in ('provenance','screening'):
        if fingerprint(BATCH/(name+'.jsonl'))!=read_json(MANIFEST)[name+'_sha256']:
            raise PermissionError('Changed news archive')
    args=SETTINGS[1],read_json(V3)['feature_config'],read_json(EDGES)['edges']
    by_split, audit, prior={s:[] for s in SPLITS}, [], PriorDeliveries()
    for e,a,old in zip(events,sources,screen):
        at=validate_anchor(e,a)
        left,end=bounds(e['split'])
        if not left<=parse_time(e['published_at'])<=at<end:
            raise ValueError('Wrong partition')
        candidates,claims,codes=qualify(e,a['anchor'],args,prior)
        if old['id']!=e['id'] or old['codes']!=codes:
            raise PermissionError('Unreproduced historical eligibility')
        if not (codes or candidates or claims):
            continue
        reserve=at>=end-timedelta(days=PLAN['reserve_days'])
        audit.append(dict(id=e['id'],split=e['split'],anchor=a['anchor'],reserve=reserve,
                          legacy=codes,codes=[c['code'] for c in candidates],claims=claims))
        if candidates and not reserve:
            by_split[e['split']].append({**e,'candidates':candidates,'anchor':a['anchor'],
                                        'origin':'v9_intraday','probability':1.})
    return by_split,audit


def register_universe():
    if PLAN['splits']!=SPLITS:
        raise ValueError('Inconsistent split calendar')
    events,audit=mapping()
    counts={s:len(rows) for s,rows in events.items()}
    state=dict(manifest=fingerprint(MANIFEST),design=fingerprint(DESIGN),audit=digest(audit),
               selections={s:digest(rows) for s,rows in events.items()},counts=counts,
               ready=all(counts[s]>=PLAN['min_events'] for s in PLAN['review']))
    locked_write(OUT/'universe.json',state)
    immutable(OUT/'mapping.json',audit)
    for s,rows in events.items():
        immutable(OUT/s/'events.json',rows)
    print('V9 pre-price counts',counts,'delivery evidence',sum(len(a['claims']) for a in audit),flush=True)
    return state


def inputs(split):
    state=read_json(OUT/'universe.json')['state']
    rows=read_json(OUT/split/'events.json')
    if (not state['ready'] or state['selections'][split]!=digest(rows) or
          state['manifest']!=fingerprint(MANIFEST) or state['design']!=fingerprint(DESIGN) or
          state['audit']!=digest(read_json(OUT/'mapping.json'))):
        raise PermissionError('Insufficient candidates or changed approval set')
    return rows


def access(split):
    paths=[OUT/'universe.json',OUT/'training_plan.json']
    if split!='train':
        paths.extend([OUT/split/'models.json',OUT/SPLITS[SPLITS.index(split)-1]/'receipt.json'])
    return {p.relative_to(OUT).as_posix():fingerprint(p) for p in paths}


def acquire(split):
    events=inputs(split)
    state=access(split)
    stage=OUT/split
    locked_write(stage/'access.json',state)
    if (stage/'market.json').exists():
        if read_json(stage/'market.json')['state']!=state:
            raise PermissionError('Price dependency mismatch')
        return
    archive_usage([dict(news_id=r['id'],event_group=r['event_group'],split=split,code=c['code'],
                       return_exposed=True,purpose='v9_'+split) for r in events for c in r['candidates']],
                  BATCH.name,OUT.name)
    end=bounds(split)[1]
    requests=list(price_windows(events,end,PLAN['buffer_days']))
    client=V4Client(end)
    try:
        calendar(split,client)
        for i,(code,start,stop,_) in enumerate(requests,1):
            load_price_data(client,code,start,stop)
            if i%10==0 or i==len(requests):
                print('prices',split,i,'/',len(requests),flush=True)
        write_json(stage/'market.json',dict(state=state,time=time_now(),
                files={str(p.relative_to(ROOT)):fingerprint(p) for p in sorted(client.used_files)}))
    finally:
        client.close()


def panel(split):
    events=inputs(split)
    left,right=bounds(split)
    stage=OUT/split
    data=read_json(stage/'market.json')
    if data['state']!=access(split) or read_json(stage/'access.json')['state']!=data['state']:
        raise PermissionError('Unverifiable price access')
    client=V4Client(right,data['files'])
    try:
        days=calendar(split,client)
        samples,cov=covered_samples(events,client,days,right,{**SETTINGS[1],'market_buffer_days':PLAN['buffer_days']})
    finally:
        client.close()
    immutable(stage/'coverage.json',cov)
    history,index=defaultdict(list),{e['id']:e for e in events}
    for e,a in zip(load_news(BATCH),_lines('provenance')):
        pub=parse_time(e['published_at'])
        if pub>=right:
            break
        obs=validate_anchor(e,a)
        for c in index.get(e['id'],{}).get('candidates',[]):
            daily=client.past[c['code']]
            prior=[daily[d] for d in sorted(daily) if (pub-timedelta(days=45)).date().isoformat()<=d<pub.date().isoformat()]
            reports=[r for at,r in history[c['code']] if at<pub]
            c['features'].update(v4_features(e,c,prior,reports))
        for issuer in e['issuer_matches']:
            history[issuer['code']].append((obs,e))
    prices={(s['news']['id'],s['candidate']['code']):s for s in samples}
    return events,prices,days,left,right


if __name__=='__main__':
    register_universe()
