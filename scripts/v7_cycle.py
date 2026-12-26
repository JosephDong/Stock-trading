"""Retrospective B timing selection, then separate A retraining, then dated replays."""
import platform

from ashare_event.common import ROOT, parse_time, read_json
from ashare_event.incremental_cycle import fingerprint
from ashare_event.v4_report import paired_intervals
from scripts.v6_cycle import immutable
from scripts.v6_data import OUT as V6, locked_write
from scripts.v6_update import NEXT as V6_NEXT, closed_proof
from scripts.v7_account import MODES, PLAN, OUT, pick, replay, check_review, rule
from scripts.v7_panel import panel, segment
from scripts.v7_training import labels, fit_model, same_predictor


def registration():
    if closed_proof()!=read_json(V6_NEXT/'receipt.json')['proof']:
        raise PermissionError('Review reports or code changed')
    if read_json(V6/'selection.json')['primary']!='R1':
        raise PermissionError('The registered V6 comparator is not R1')
    paths=[ROOT/'scripts'/('v7_'+k) for k in ['design.json','panel.py','account.py','rules.py',
                                             'training.py','cycle.py']]
    paths+=[V6_NEXT/'receipt.json',V6/'selection.json',V6/'plan.json']
    paths+=[V6/'folds'/d/'models.json' for d in PLAN['development']+['2025-02-21','2025-09-15']]
    paths+=[V6/d/'models.json' for d in PLAN['review']]
    locked_write(OUT/'plan.json',dict(settings=PLAN,files={p.relative_to(ROOT).as_posix():fingerprint(p)
                 for p in paths},python=platform.python_version()))


def stored_labels(split):
    return read_json(OUT/'labels'/(split+'.json'))


def resolve(part,split):
    path=OUT/'labels'/(split+'.json')
    if not path.exists():
        immutable(path,labels(part,split))
    return stored_labels(split)


def previous(key):
    folder=V6/key if key in PLAN['review'] else V6/'folds'/key
    return read_json(folder/'models.json')[read_json(V6/'selection.json')['primary']]


def phase(part,models,policies,folder,identical_signals=False):
    immutable(folder/'models.json',models)
    restored=read_json(folder/'models.json')
    metrics={}
    frozen=None
    for name,mode in policies.items():
        base=replay(part,restored[name],mode)
        stress=replay(part,restored[name],mode,True)
        if base['selected']!=stress['selected']:
            raise ValueError('Changed signal inputs in stress control')
        if frozen is None:
            frozen=base['selected']
        if identical_signals and base['selected']!=frozen:
            raise ValueError('Timing treatment changed stock ranking')
        immutable(folder/(name+'.json'),base)
        immutable(folder/(name+'_stress.json'),stress)
        metrics[name],metrics[name+'_stress']=base['metrics'],stress['metrics']
    return metrics


def develop():
    part=panel('train')
    history=resolve(part,'train')
    metrics={}
    starts=[parse_time(t) for t in PLAN['development']]
    for left,right in zip(starts,starts[1:]+[part[4]]):
        data=segment(part,left,right,PLAN['reserve_days'])
        name=left.date().isoformat()
        base=previous(name)
        refit=fit_model(history,left,'fixed',PLAN['baseline'],[e['event_group'] for e in data[0]])
        if not same_predictor(refit,base):
            raise ValueError('Old fitted score changed in development '+name)
        metrics[name]=phase(data,{m:{**base,'rule':rule(m)} for m in MODES},
                            {m:m for m in MODES},OUT/'development'/name,True)
        print('timing block',name,len(data[0]),flush=True)
    immutable(OUT/'timing.json',metrics)
    selected=pick(metrics,'B')
    locked_write(OUT/'choice_B.json',dict(plan=fingerprint(OUT/'plan.json'),selection=selected,
                 labels=fingerprint(OUT/'labels/train.json'),scores=fingerprint(OUT/'timing.json')))
    print('timing',selected,flush=True)


def prior_labels(through):
    splits=['train']+PLAN['validation']+PLAN['review']
    return [r for s in splits[:splits.index(through)] for r in stored_labels(s)]


def verify_choice(timing):
    name,stage=('timing','B') if timing else ('scoring','A')
    receipt=read_json(OUT/('choice_'+stage+'.json'))['state']
    path=OUT/(name+'.json')
    if (receipt['selection']!=pick(read_json(path),stage) or receipt['scores']!=fingerprint(path)
            or receipt['plan']!=fingerprint(OUT/'plan.json')):
        raise PermissionError('Selection changed')
    if timing and receipt['labels']!=fingerprint(OUT/'labels/train.json'):
        raise PermissionError('Changed timing labels')
    if not timing:
        if receipt['choice_B']!=fingerprint(OUT/'choice_B.json') or any(
                fingerprint(OUT/'labels'/(s+'.json'))!=h for s,h in receipt['labels'].items()):
            raise PermissionError('Changed scoring inputs')
    return receipt['selection']['chosen']


def bundle(split,mode,part):
    cut=part[3]
    history=prior_labels(split)
    future={e['event_group'] for e in part[0]}
    models={v:fit_model(history,cut,v,mode,future) for v in PLAN['variants']}
    original=previous(split if split in PLAN['review'] else cut.date().isoformat())
    if not same_predictor(models['fixed'],original):
        raise ValueError('Inconsistent historical fit '+split)
    models['baseline']=original
    return models


def comparison(split,mode):
    part=panel(split)
    models=bundle(split,mode,part)
    stage=OUT/split
    policies={k:mode for k in models}
    policies['baseline']=PLAN['baseline']
    results=phase(part,models,policies,stage)
    # Only after every prediction and stress result was written, make the labels
    # available for a strictly subsequent fit. The review period is already exposed.
    resolve(part,split)
    print('scoring block',split,len(part[0]),flush=True)
    return results


def validate(mode):
    metrics={split:comparison(split,mode) for split in PLAN['validation']}
    immutable(OUT/'scoring.json',metrics)
    choice=pick(metrics,'A')
    locked_write(OUT/'choice_A.json',dict(plan=fingerprint(OUT/'plan.json'),selection=choice,
                 labels={s:fingerprint(OUT/'labels'/(s+'.json')) for s in PLAN['validation']},
                 choice_B=fingerprint(OUT/'choice_B.json'),scores=fingerprint(OUT/'scoring.json')))
    print('scoring',choice,flush=True)


def reconstruct(split,mode,variant):
    from scripts.v7_rules import audit_exits
    stage=OUT/split
    variants=[*PLAN['variants'],'baseline']
    names=[v+suffix for v in variants for suffix in ('','_stress')]
    files=[stage/(n+'.json') for n in names]+[stage/'lock.json',stage/'models.json',OUT/'labels'/(split+'.json')]
    suite=read_json(stage/'models.json')
    if set(suite)!=set(variants) or suite['baseline']!=previous(split):
        raise PermissionError('Wrong review predictors')
    metrics={}
    for n in names:
        account=read_json(stage/(n+'.json'))
        expected=rule(PLAN['baseline'] if n.startswith('baseline') else mode)
        if account['rule']!=expected or suite[n.split('_')[0]]['rule']!=expected:
            raise PermissionError('Unexpected timing rule')
        audit=audit_exits(account,expected)
        metrics[n]=account['metrics']
        if any(metrics[n][k]!=v for k,v in audit.items()):
            raise PermissionError('Exit reconciliation changed')
    checks=check_review(metrics['baseline'],metrics[variant],metrics[variant+'_stress'])
    a,b=[read_json(stage/(k+'.json')) for k in [variant,'baseline']]
    bands=[paired_intervals(a,b,{**PLAN,'bootstrap_blocks':w}) for w in PLAN['bootstrap_blocks']]
    if split=='repeat':
        checks['earlier']=all(read_json(OUT/'forward/summary.json')['checks'].values())
        checks['paired']=all(r['vs_matched'][0]>0 for r in bands)
        if read_json(OUT/'model.json')!=suite[variant]:
            raise PermissionError('Primary model changed')
        files.append(OUT/'model.json')
    proof={p.relative_to(OUT).as_posix():fingerprint(p) for p in files}
    record=dict(metrics=metrics,checks=checks,intervals=bands,proof=proof,primary=variant,mode=mode)
    if split=='repeat':
        record['action']='simulation_only' if all(checks.values()) else 'cash'
    return record


def review(split,mode,variant):
    if split not in PLAN['review'] or (mode,variant)!=(verify_choice(True),verify_choice(False)):
        raise PermissionError('Wrong period or comparison')
    stage=OUT/split
    dependencies=[OUT/'choice_A.json',OUT/'choice_B.json',OUT/'plan.json']
    if split=='repeat':
        dependencies+=[OUT/'forward/summary.json',OUT/'labels/forward.json']
    locked_write(stage/'lock.json',dict(mode=mode,variant=variant,
                 hashes={str(f.relative_to(OUT)):fingerprint(f) for f in dependencies}))
    path=stage/'summary.json'
    if not path.exists():
        comparison(split,mode)
        if split=='repeat':
            immutable(OUT/'model.json',read_json(stage/'models.json')[variant])
    record=reconstruct(split,mode,variant)
    immutable(path,record)
    print(split,mode,variant,record['checks'],flush=True)
    return record


def main():
    registration()
    if not (OUT/'choice_B.json').exists():
        develop()
    mode=verify_choice(True)
    if not (OUT/'choice_A.json').exists():
        validate(mode)
    variant=verify_choice(False)
    for split in PLAN['review']:
        review(split,mode,variant)


if __name__=='__main__':
    main()
