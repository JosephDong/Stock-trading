"""Expanding-window V9 refit with unchanged controls and archive observation timing."""
import argparse
from platform import python_version

from ashare_event.common import ROOT, read_json, parse_time
from ashare_event.incremental_cycle import fingerprint, source_fingerprints
from ashare_event.research_a import ready_rows
from ashare_event.v4_model import at_quantile, families, fit
from scripts.v6_cycle import immutable
from scripts.v6_data import V3, locked_write
from scripts.v7_account import OUT as V7
from scripts.v7_cycle import stored_labels
from scripts.v7_training import targets
from scripts.v8_cycle import replay
from scripts.v8_data import OUT as V8, PLAN as P8
from scripts.v8_training import combine, labels, rule
from scripts.v9_data import (OUT, PLAN, DESIGN, SETTINGS, SPLITS, BATCH, acquire, bounds, inputs,
                             latency, panel, register_universe)


def lock():
    if not (OUT/'universe.json').exists():
        register_universe()
    for split in SPLITS:
        inputs(split)
    if SETTINGS[0]['min_feature_support']!=PLAN['min_support'] or set(PLAN['variants'])!={'base','refit','lag','all'}:
        raise ValueError('Design does not match implementation')
    paths=[ROOT/'scripts'/p for p in ['v9_cycle.py','v9_data.py','v9_delivery.py','v9_context.py',
              'v9_collect.py','v8_training.py','v8_mapping.py','v8_cycle.py','v8_data.py','v8_design.json',
              'v7_training.py','v7_cycle.py','v7_rules.py','v6_cycle.py','v6_data.py','v5_train.py','v6_plan.json']]
    paths += [DESIGN,V3,V8/'next_models.json',OUT/'universe.json',BATCH/'manifest.json']
    paths += [V7/'labels'/(s+'.json') for s in SPLITS]+[V8/s/'labels.json' for s in SPLITS]
    paths += [V8/s/'models.json' for s in SPLITS[1:]]
    for s in SPLITS:
        v8_record=read_json(V8/s/'receipt.json')['files']
        for k in (['labels'] if s=='train' else ['labels','models']):
            if fingerprint(V8/s/(k+'.json'))!=v8_record[k]:
                raise ValueError('Changed previous model or labels')
    locked_write(OUT/'training_plan.json',dict(python=python_version(),settings=PLAN,
           sources={**source_fingerprints(),**{p.relative_to(ROOT).as_posix():fingerprint(p) for p in paths}}))


def annotated(r):
    if r['origin'] in ('v8_intraday','v9_intraday'):
        extra=latency(r['source_published_at'],r['published_at'])
        if r['origin']=='v9_intraday' and any(r['features'][k]!=v for k,v in extra.items()):
            raise PermissionError('Changed observation interval')
    else:
        extra=latency(r['published_at'],None)
    return {**r,'features':{**r['features'],**extra}}


def merge_new(previous,new,cut,future):
    extra=ready_rows(new,cut)
    if set(r['event_group'] for r in previous).intersection(r['event_group'] for r in extra):
        raise PermissionError('Duplicate event across archives')
    rows=previous+extra
    if len({(r['news_id'],r['code']) for r in rows})!=len(rows):
        raise PermissionError('Duplicate training pair')
    if any(r['event_group'] in future or parse_time(r['published_at'])>=cut or
           parse_time(r['observed_until'])>=cut or r['status']!='mature' for r in rows):
        raise PermissionError('Unresolved, overlapping or future training observation')
    return [annotated(r) for r in rows]


def train(split):
    final=split=='next'
    past=SPLITS if final else SPLITS[:SPLITS.index(split)]
    cut=bounds('repeat')[1] if final else bounds(split)[0]
    future=set() if final else {e['event_group'] for e in inputs(split)}
    old=targets([r for s in past for r in stored_labels(s)],cut,'fixed','0-144')
    prior=combine(old,[r for s in past for r in read_json(V8/s/'labels.json')],cut,future)
    new=[r for s in past for r in read_json(OUT/s/'labels.json')]
    cohort=merge_new(prior,new,cut,future)
    fields=families(read_json(V3)['features'])['news'] + P8['clock_features']
    def learn(rows,variant):
        factors=fields+(PLAN['new_features'] if variant=='lag' else [])
        fitted=at_quantile(fit(rows,factors,PLAN['alpha'],SETTINGS[0]),PLAN['quantile'])
        return dict(fitted,fit_events=len(set(r['event_group'] for r in rows)),intraday_pairs=len(rows)-len(old),
                    family=variant,cutoff=cut.isoformat(),rule=rule('observed'),purpose='historical_research_only')
    ref=read_json(V8/'next_models.json' if final else V8/split/'models.json')['clock']
    if learn(prior,'clock')!=ref:
        raise ValueError('Unreproduced V8 reference '+split)
    return dict(base=ref,refit=learn(cohort,'refit'),lag=learn(cohort,'lag'))


def gate(metrics):
    arms=[metrics[k+s] for k in ('base','refit','lag') for s in ('','_stress')]
    pairs=[(metrics['lag'+s],metrics[k+s]) for k in ('base','refit') for s in ('','_stress')]
    return dict(size=all(m['filled_events']>=PLAN['min_events'] for m in arms),
        complete=all(m['marking_complete'] and not m['open_positions'] and not m['missing_or_partial']
                     and not m['delayed_exits'] for m in arms),
        risk=all(a['risk_value']>max(0,b['risk_value']) for a,b in pairs),
        severity=all(a['closed_trades'] and b['closed_trades'] and
                a['severe_loss_trades']*b['closed_trades']<=b['severe_loss_trades']*a['closed_trades']
                for a,b in pairs))


def stage(split):
    folder=OUT/split
    files=['events','access','market','coverage','labels']
    metrics={}
    if split!='train':
        immutable(folder/'models.json',train(split))
        models=read_json(folder/'models.json')
        files.append('models')
    acquire(split)
    part=panel(split)
    if split!='train':
        for variant in PLAN['variants']:
            # Every arm sees the same qualified universe and the same observation clock.
            key='all_fast' if variant=='all' else 'clock'
            model={} if variant=='all' else {key:models[variant]}
            ordinary=replay(part,model,key)
            stressed=replay(part,model,key,True)
            if ordinary['selected']!=stressed['selected']:
                raise PermissionError('Stress changed stock selection')
            for name,result in [(variant,ordinary),(variant+'_stress',stressed)]:
                immutable(folder/(name+'.json'),result)
                metrics[name]=result['metrics']
                files.append(name)
    outcomes=labels(part)
    immutable(folder/'labels.json',outcomes)
    immutable(folder/'receipt.json',dict(metrics=metrics,
              files={name:fingerprint(folder/(name+'.json')) for name in files}))
    print(split,len(outcomes),'labels',sum(r['status']=='mature' for r in outcomes),'mature',
          'lag trades',metrics.get('lag',{}).get('closed_trades'),flush=True)
    return metrics


def main(register_only=False):
    lock()
    if register_only:
        return
    results={s:stage(s) for s in SPLITS}
    checks={s:gate(results[s]) for s in PLAN['review']}
    immutable(OUT/'decision.json',dict(by_split=checks,passed=all(all(v.values()) for v in checks.values())))
    immutable(OUT/'next_models.json',train('next'))
    print('review',checks)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--register',action='store_true')
    main(parser.parse_args().register)
