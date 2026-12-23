"""Rolling development and two later evaluations on supplemental CLS articles."""
import argparse
from math import sqrt
from statistics import mean, stdev

from ashare_event.common import digest, parse_time, read_json, write_json
from ashare_event.incremental_cycle import fingerprint
from ashare_event.v4_report import paired_intervals
from scripts.v5_train import measure, pooled
from scripts.v6_data import (CFG, OUT, SPLITS, V5, acquire, bounds, locked_write, original,
                             register, supplemental)
from scripts.v6_model import make_labels, replay, segment, train


def choose(folds):
    if set(folds)!=set(CFG['folds']):
        raise ValueError('Only the five scheduled development periods can affect selection')
    summary = {k:pooled([f[k] for f in folds.values()]) for k in CFG['variants']}
    primary,changes = 'R1',[]
    for k in ['R2','R3']:
        diff = [f[k]['risk_value']-f[primary]['risk_value'] for f in folds.values()]
        wins = sum(d>0 for d in diff)
        se = stdev(diff)/sqrt(len(diff))
        m = summary[k]
        use = (m['trades']>=CFG['min_development_trades'] and m['complete'] and wins>=3
               and m['severe_rate']<=summary[primary]['severe_rate'] and mean(diff)>se)
        changes.append(dict(incumbent=primary,candidate=k,adopt=use,mean=mean(diff),se=se,wins=wins))
        if use:
            primary=k
    return dict(primary=primary,development=summary,changes=changes)


def immutable(path,data):
    if path.exists():
        if digest(read_json(path))!=digest(data):
            raise PermissionError('Changed result at '+str(path))
    else:
        write_json(path,data)


def score_block(part,suite,folder,stress=False):
    summary={}
    for k,model in suite.items():
        account = replay(part,model)
        immutable(folder/(k+'.json'),account)
        summary[k]=measure(account)
        if stress:
            adverse = replay(part,model,True)
            if account['selected']!=adverse['selected']:
                raise ValueError('Cost sensitivity changed incoming signals')
            immutable(folder/(k+'_stress.json'),adverse)
            summary[k+'_stress']=measure(adverse)
    return summary


def traceback_files(paths):
    return {p.relative_to(OUT).as_posix():fingerprint(p) for p in paths}


def assertions(split):
    if split not in ('forward','repeat'):
        raise ValueError('Not an evaluation stage')
    selection=read_json(OUT/'selection.json')
    saved=read_json(OUT/'fold_metrics.json')
    if selection!=choose(saved):
        raise PermissionError('Incorrect development selection')
    prefix = SPLITS[:SPLITS.index(split)]
    paths = [OUT/f for f in ['plan.json','selection.json','fold_metrics.json']]
    paths += [OUT/s/f for s in prefix for f in ['market.json','labels.json']]
    paths += [OUT/split/'models.json']
    if split=='repeat':
        paths += [OUT/'forward_summary.json',OUT/'forward/models.json',OUT/'lock_forward.json',OUT/'model.json']
    return dict(primary=selection['primary'],proof=traceback_files(paths))


def verify_lock(split):
    if read_json(OUT/('lock_'+split+'.json'))['state']!=assertions(split):
        raise PermissionError('Evaluation inputs changed')


def history(split):
    return [r for name in SPLITS[:SPLITS.index(split)] for r in read_json(OUT/name/'labels.json')]


def develop(old):
    if (OUT/'selection.json').exists():
        if read_json(OUT/'selection.json')!=choose(read_json(OUT/'fold_metrics.json')):
            raise PermissionError('Altered model selection')
        return
    folds,extra={},[]
    for split in SPLITS[:3]:
        acquire(split)
        data = supplemental(split)
        rows = make_labels(data,split)
        immutable(OUT/split/'labels.json',rows)
        extra.extend(rows)
        starts = [parse_time(t) for t in CFG['folds'] if data[3]<=parse_time(t)<data[4]]
        for start,stop in zip(starts,starts[1:]+[data[4]]):
            name = start.date().isoformat()
            folder=OUT/'folds'/name
            part = segment(data,start,stop)
            suite = train(old,extra,start,part[0])
            immutable(folder/'models.json',suite)
            folds[name] = score_block(part,read_json(folder/'models.json'),folder)
            print(name,'new events',len(part[0]),'training pairs',suite['R1']['fit_pairs'],flush=True)
    immutable(OUT/'fold_metrics.json',folds)
    selected = choose(folds)
    immutable(OUT/'selection.json',selected)
    print('primary',selected['primary'],flush=True)


def check(m):
    return (m['filled_events']>=CFG['min_confirmation_trades'] and m['marking_complete']
            and not m['open_positions'] and not m['missing_or_partial'])


def gate(keys,primary):
    base,stress,reference=keys[primary],keys[primary+'_stress'],keys['V5']
    return dict(size_and_coverage=all(check(m) for m in [base,stress,reference]),
                risk=base['risk_value']>0 and stress['risk_value']>0,
                severe=base['severe_loss_trades']/max(1,base['closed_trades'])<=
                       reference['severe_loss_trades']/max(1,reference['closed_trades']))


def confirm(split,old):
    stage=OUT/split
    primary=read_json(OUT/'selection.json')['primary']
    record=OUT/(split+'_summary.json')
    if record.exists():
        verify_lock(split)
        result=read_json(record)
        for n,sha in result['files'].items():
            if fingerprint(OUT/n)!=sha:
                raise PermissionError('Changed evaluation history')
        return result
    if split=='repeat':
        verify_lock('forward')
    suite = train(old,history(split),bounds(split)[0],[])
    if split=='repeat':
        previous=read_json(V5/'model.json')
        if any(previous[k]!=suite['V5'][k] for k in ['weights','features','mean','scale','threshold','fit_hash']):
            raise ValueError('V5 reproduction failed')
        immutable(OUT/'model.json',suite[primary])
    immutable(stage/'models.json',suite)
    locked_write(OUT/('lock_'+split+'.json'),assertions(split))
    acquire(split)
    part = supplemental(split)
    if not part[0]:
        raise ValueError('No articles for the registered evaluation')
    keys = score_block(part,read_json(stage/'models.json'),stage,True)
    paths = [stage/(k+'.json') for k in keys]+[stage/'market.json',stage/'coverage.json']
    result = dict(primary=primary,metrics=keys,checks=gate(keys,primary))
    if split=='forward':
        immutable(stage/'labels.json',make_labels(part,split))
        paths.append(stage/'labels.json')
    else:
        a,b=[read_json(stage/(k+'.json')) for k in (primary,'V5')]
        ranges=[paired_intervals(a,b,{**CFG,'bootstrap_blocks':w}) for w in CFG['bootstrap_blocks']]
        result['intervals']=ranges
        result['checks']['forward']=all(read_json(OUT/'forward_summary.json')['checks'].values())
        result['checks']['paired']=all(r['vs_matched'][0]>0 for r in ranges)
        result['action']='simulation_only' if all(result['checks'].values()) else 'cash'
    result['files']=traceback_files(paths)
    immutable(record,result)
    print(split,primary,'trades',keys[primary]['closed_trades'],'gates',result['checks'],flush=True)
    return result


def main(action):
    if action=='register' or not (OUT/'plan.json').exists():
        from scripts.v6_collect import verify
        verify()
    register()
    if action=='register':
        return
    old=original()
    develop(old)
    if action=='development':
        return
    confirm('forward',old)
    if action=='all':
        confirm('repeat',old)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=['register','development','forward','all'])
    main(p.parse_args().action)
