"""Recompute labels for alternative sale plans. No maximization across realized paths."""
from statistics import mean

import numpy as np

from ashare_event.common import parse_time, read_json
from ashare_event.cycle_training import label_pairs
from ashare_event.research_a import ready_rows
from ashare_event.v4_model import at_quantile, families, fit
from scripts.v5_train import SETTINGS
from scripts.v6_data import CFG, V3
from scripts.v7_account import PLAN, rule
from scripts.v7_panel import _archive


def labels(part,split):
    events,prices,days,left,right=part
    fields=families(read_json(V3)['features'])['news']
    output={}
    for e in events:
        for c in e['candidates']:
            key=(e['id'],c['code'])
            if key in output:
                raise ValueError('Two labels for same pair')
            output[key]=dict(news_id=e['id'],code=c['code'],published_at=e['published_at'],
                       event_group=e['event_group'],split='train',period=split,origin=e['origin'],
                       features={k:c['features'][k] for k in fields},paths={})
    original,extra,_=_archive(split)
    oracle={(r['news_id'],r['code']):r for r in original+extra}
    if set(oracle)!=set(output):
        raise ValueError('Coverage does not match original approval set')
    for mode in PLAN['contest']:
        _,status=label_pairs(events,prices,days,right,rule(mode),SETTINGS[1],
                             {**SETTINGS[2],'execution_mode':'interval_confirmed'})
        for r in status:
            key=(r['news_id'],r['code'])
            if mode==PLAN['baseline']:
                old=oracle[key]
                # Match the old simulator's genuine observations, not its internal split names.
                for name in ['status','target','label_entry_at','label_exit_at','observed_until','label_status']:
                    if old.get(name)!=r.get(name):
                        raise ValueError('Non-reproduced baseline path %s %s'%(key,name))
            output[key]['paths'][mode]={k:r.get(k) for k in ['status','label_status','label_entry_at',
                'label_exit_at','target','severe','deployed_return','observed_until','net_return_label']}
        if any(mode not in r['paths'] for r in output.values()):
            raise ValueError('Missing timing path')
        print('labels',split,mode,len(status),flush=True)
    return list(output.values())


def targets(rows,cut,variant,mode):
    if variant not in PLAN['variants'] or mode not in PLAN['contest']:
        raise ValueError('Unregistered outcome definition')
    policies=PLAN['contest'] if variant=='robust' else [PLAN['baseline'] if variant=='fixed' else mode]
    enriched=[]
    for item in rows:
        if parse_time(item['published_at'])>=cut:
            continue
        observed=[item['paths'][p] for p in policies]
        mature=all(r['status']=='mature' and r['observed_until'] and
                   parse_time(r['observed_until'])<cut for r in observed)
        if variant=='robust' and mature and not any(r['label_status']=='closed' for r in observed):
            mature=False
        if not mature:
            enriched.append({**item,'status':'pending_or_unavailable'})
            continue
        y=[p['target'] for p in observed]
        target=(.5*mean(y)+.5*min(y)) if variant=='robust' else y[0]
        enriched.append({**item,'status':'mature','observed_until':max(p['observed_until'] for p in observed),
                         'target':target})
    return ready_rows(enriched,cut)


def fit_model(history,cut,variant,mode,future=()):
    known=targets(history,cut,variant,mode)
    if not known or {r['event_group'] for r in known}.intersection(future):
        raise PermissionError('Invalid expanding window')
    if len({(r['news_id'],r['code']) for r in known})!=len(known):
        raise ValueError('Reused exposure')
    available=families(read_json(V3)['features'])['news']
    base=at_quantile(fit(known,available,CFG['alpha'],SETTINGS[0]),CFG['included_quantile'])
    return {**base,'family':variant,'rule':rule(mode),'fit_events':len({r['event_group'] for r in known}),
            'purpose':'historical_research_only','cutoff':cut.isoformat()}


def same_predictor(refit,prior):
    if refit['features']!=prior['features'] or refit['fit_pairs']!=prior['fit_pairs']:
        return False
    return all(np.allclose(refit[k],prior[k],rtol=1e-10,atol=1e-12)
               for k in ('weights','scale','mean','intercept','threshold'))
