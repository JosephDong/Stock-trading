"""Retire both 2026 review cohorts after V6 is finalized. No scores are backdated."""
from collections import Counter
from pathlib import Path

from ashare_event.common import ROOT, digest, parse_time, read_json, write_csv, write_json
from ashare_event.cycle_training import label_pairs
from ashare_event.cycle_market import covered_samples
from ashare_event.incremental_cycle import fingerprint
from ashare_event.incremental_data import archive_usage
from ashare_event.research_a import ready_rows
from ashare_event.v4_pipeline import time_now
from scripts.v5_train import SETTINGS, trading_rule
from scripts.v5_update import NEXT as FIRST_UPDATE, retired_inputs
from scripts.v6_cycle import history, immutable, verify_lock
from scripts.v6_data import (BATCH, BLIND, CFG, OUT, V3, V5, V4Client, add_factors, bounds, calendar,
                             enrich, mapping, original, register)
from scripts.v6_model import at_quantile, families, fit, hurdle, predict

NEXT=OUT.parent/'20261223-v6-next'


def closed_proof():
    register()
    keys = [OUT/'model.json',OUT/'selection.json']
    for split in ['forward','repeat']:
        verify_lock(split)
        path=OUT/(split+'_summary.json')
        stage=read_json(path)
        if stage['primary']!=read_json(OUT/'selection.json')['primary']:
            raise PermissionError('Primary was switched')
        if split=='repeat' and stage.get('action') not in ('cash','simulation_only'):
            raise PermissionError('No final disposition')
        for name,value in stage['files'].items():
            if fingerprint(OUT/name)!=value:
                raise PermissionError('Evaluation result changed')
        keys.append(path)
    first=read_json(FIRST_UPDATE/'receipt.json')
    if first['sources']!=retired_inputs() or first['labels_sha256']!=fingerprint(FIRST_UPDATE/'labels.json'):
        raise PermissionError('Prior V5 incremental outcomes changed')
    keys += [FIRST_UPDATE/'receipt.json',FIRST_UPDATE/'labels.json',Path(__file__).resolve()]
    return {k.relative_to(ROOT).as_posix():fingerprint(k) for k in keys}


def retired_v5():
    records=read_json(FIRST_UPDATE/'labels.json')
    if read_json(V5/'model.json')['rule']!=trading_rule(0):
        raise ValueError('Entry rules differ')
    events={}
    for r in records:
        if 'features' in r:
            events.setdefault(r['news_id'],dict(id=r['news_id'],candidates=[]))['candidates'].append(r)
    add_factors(list(events.values()),BLIND)
    return records


def retired_v6():
    # Read the registered observations without writing to any reviewed directory.
    rows,audit=mapping('repeat')
    _,end=bounds('repeat')
    market=read_json(OUT/'repeat/market.json')
    if audit!=market['audit']:
        raise ValueError('Review mapping changed')
    client=V4Client(end,market['files'])
    try:
        days=calendar('repeat',client)
        samples,coverage=covered_samples(rows,client,days,end,
                {**SETTINGS[1],'market_buffer_days':CFG['market_buffer_days']})
    finally:
        client.close()
    if coverage!=read_json(OUT/'repeat/coverage.json'):
        raise ValueError('Market coverage changed')
    enrich(rows,BATCH,end,client.past)
    add_factors(rows,BATCH)
    prices={(s['news']['id'],s['candidate']['code']):s for s in samples}
    _,status=label_pairs(rows,prices,days,end,trading_rule(0),SETTINGS[1],
                        {**SETTINGS[2],'execution_mode':'interval_confirmed'})
    return [{**r,'origin':'v6_extra','source_period':'review_retired'} for r in status]


def models_fit(data, family, cut):
    from scripts.v6_factors import DESCRIPTIONS
    if family not in ['R1','R2','R3'] or not data:
        raise ValueError('Invalid challenger or empty cohort')
    if len({(r['news_id'],r['code']) for r in data})!=len(data):
        raise ValueError('Two labels for the same article and security')
    if any(r['split']!='train' or parse_time(r['published_at'])>=cut for r in data):
        raise ValueError('Late or misclassified example')
    known=ready_rows(data,cut)
    groups=families(read_json(V3)['features'])
    fields=groups['news'] if family=='R1' else groups['full']+list(DESCRIPTIONS)
    if family=='R3':
        model=hurdle(known,fields,CFG['hurdle'])
        used=[r for r in known if r['label_status']=='closed' and r['entry_cash']>0]
    else:
        model=at_quantile(fit(known,fields,CFG['alpha'],SETTINGS[0]),CFG['included_quantile'])
        used=known
    if parse_time(model['last_outcome'])>=cut:
        raise ValueError('Unresolved outcome entered training')
    result={**model,'family':family,'cutoff':cut.isoformat(),'purpose':'historical_research_only',
            'fit_events':len({r['event_group'] for r in used}),'rule':trading_rule(0)}
    return result,used


def update():
    proof=closed_proof()
    if (NEXT/'receipt.json').exists():
        record=read_json(NEXT/'receipt.json')
        if record['proof']!=proof or any(fingerprint(NEXT/f)!=s for f,s in record['files'].items()):
            raise ValueError('Existing update differs')
        return record
    previous=read_json(OUT/'model.json')
    base=original()+history('repeat')
    base_model,_=models_fit(base,previous['family'],parse_time(previous['cutoff']))
    if digest(base_model)!=digest(previous):
        raise PermissionError('Base weights do not reproduce')
    prior,new = retired_v5(),retired_v6()
    groups=[{r['event_group'] for r in cohort} for cohort in [base,prior,new]]
    if sum(map(len,groups))!=len(set().union(*groups)):
        raise ValueError('An event group would be reused')
    cut=parse_time(CFG['bounds'][-1])
    model,used=models_fit(base+prior+new,previous['family'],cut)
    model['evaluation_status']='awaiting_new_holdout'
    if model['fit_pairs']<=previous['fit_pairs'] or model['fit_hash']==previous['fit_hash']:
        raise ValueError('No new observations contributed')
    immutable(NEXT/'model.json',model)
    immutable(NEXT/'labels.json',new)
    loaded=read_json(NEXT/'model.json')
    if any(predict(r,loaded)!=predict(r,model) for r in used):
        raise ValueError('Stored model differs')
    for cohort,pool in [(prior,BLIND),(new,BATCH)]:
        archive_usage([dict(news_id=r['news_id'],code=r['code'],event_group=r['event_group'],
                            status=r['status'],purpose='post_review_refit',return_exposed=True) for r in cohort],
                      pool.name,NEXT.name)
    values=[]
    for name in sorted(set(previous['features'])|set(model['features'])):
        record={'因子':name}
        for label,m in [('检验前',previous),('追加后',model)]:
            if name in m['features']:
                i=m['features'].index(name)
                record[label+'系数']=m['weights'][i]
                if 'risk' in m:
                    record[label+'重亏对数几率系数']=m['risk']['weights'][i]
        record['系数变动']=record.get('追加后系数',0)-record.get('检验前系数',0)
        values.append(record)
    write_csv(NEXT/'增量训练系数.csv',sorted(values,key=lambda r:-abs(r['系数变动'])))
    files=['model.json','labels.json','增量训练系数.csv']
    receipt=dict(created=time_now(),proof=proof,files={f:fingerprint(NEXT/f) for f in files},
                 before=previous['fit_pairs'],after=model['fit_pairs'],family=model['family'],
                 origins=[sum(r['event_group'] in group for r in used) for group in groups],
                 new_status=dict(Counter(r['status'] for r in new)),tested=False)
    write_json(NEXT/'receipt.json',receipt)
    return receipt


if __name__=='__main__':
    print({k:v for k,v in update().items() if k not in ('proof','files')})
