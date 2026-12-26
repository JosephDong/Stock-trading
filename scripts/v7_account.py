"""Cash-constrained V7 replay without changing any previous engine or receipt."""
from datetime import timedelta
from statistics import mean, stdev
from math import sqrt

from ashare_event.account import run_account
from ashare_event.common import ROOT, parse_time, read_json
from ashare_event.v4_model import decide
from scripts.v5_train import SETTINGS, measure
from scripts.v7_rules import audit_exits, rule_for

OUT = ROOT/'runs/20261223-v7-checked'
PLAN = read_json(ROOT/'scripts/v7_design.json')
MODES = [f'{w}-{h}' for w in PLAN['open_wait'] for h in PLAN['horizons']]


def rule(mode):
    if mode not in MODES:
        raise ValueError('Unexpected timing policy')
    return rule_for(*map(int,mode.split('-')))


def replay(part,model,policy,stress=False):
    cfg,execution,_=SETTINGS
    if stress:
        execution={**execution,'slippage':cfg['stress_slippage']}
    rows, prices, days, left, right=part
    if model.get('cutoff') and parse_time(model['cutoff'])>left or parse_time(model['last_outcome'])>=left:
        raise ValueError('Model has future training exposure')
    selected,scores=decide(rows,model,'fitted',cfg['account']['max_stocks_per_event'])
    samples,signals,gaps=[],[],[]
    for e in selected:
        for c in e['candidates']:
            key=e['id'],c['code']
            signals.append(key)
            sample=prices.get(key)
            if sample:
                samples.append({**sample,'news':e})
            if not sample or sample['coverage']['gap_days']:
                gaps.append(key)
    instructions=rule(policy)
    account={**cfg['account'],'market_days':days,'severe_loss_threshold':PLAN['severe_loss']}
    result=run_account(samples,instructions,execution,account,left,right-timedelta(microseconds=1))
    audit=audit_exits(result,instructions)
    closed=[t for t in result['trades'] if t['status']=='closed']
    severe=sum(-t['net_profit'] for t in closed if t['return_on_deployed_cash']<=-PLAN['severe_loss'])
    m=result['metrics']
    risk=m['total_return']-cfg['severe_loss_cost']*severe/m['initial_cash']-cfg['drawdown_cost']*abs(m['max_drawdown'])
    m.update(signals=len(signals),missing_or_partial=len(gaps),severe_amount=severe,risk_value=risk,
             deployed=sum(t['entry_cash'] for t in closed),
             cash_days=sum(e['market_value'] for e in result['daily_equity']),
             avg_holding=mean(t['holding_hours'] for t in closed) if closed else None,**audit)
    result.update(scores=scores,selected=signals,incomplete=gaps,rule=instructions)
    result['metrics']=measure(result)
    return result


def valid(m):
    return bool(m['marking_complete'] and not m['open_positions'] and not m['missing_or_partial']
                and not m['t1_violations'] and not m['delayed_over_144h_trades'])


def compare(stages,baseline,challenger):
    before=[r[baseline] for r in stages.values()]
    after=[r[challenger] for r in stages.values()]
    diff=[a['risk_value']-b['risk_value'] for a,b in zip(after,before)]
    stress=mean(r[challenger+'_stress']['risk_value']-r[baseline+'_stress']['risk_value'] for r in stages.values())
    n0,n1=[sum(m['closed_trades'] for m in side) for side in (before,after)]
    severe0,severe1=[sum(m['severe_loss_trades'] for m in side) for side in (before,after)]
    clean=all(valid(r[k]) for r in stages.values() for k in (baseline,challenger,baseline+'_stress',challenger+'_stress'))
    allowed=(clean and n0>0 and n1>=PLAN['min_count_fraction']*n0 and severe1*n0<=severe0*n1 and stress>0)
    return dict(delta=mean(diff),wins=sum(d>1e-12 for d in diff),se=stdev(diff)/sqrt(len(diff)),
                stress=stress,basic=allowed,before=n0,after=n1,severe_before=severe0,severe_after=severe1,
                complete=clean)


def pick(stages,selection):
    is_b=selection=='B'
    if selection not in ('A','B') or set(stages)!=set(PLAN['development' if is_b else 'validation']):
        raise ValueError('Selection contains a period outside its registered window')
    candidates=PLAN['contest' if is_b else 'variants']
    baseline=candidates[0]
    chosen,maximum=baseline,0.
    details={}
    for key in candidates[1:]:
        comparison=compare(stages,baseline,key)
        score=comparison['delta']-(comparison['se'] if is_b else 0.)
        eligible=comparison['basic'] and comparison['wins']>=2 and score>1e-12
        details[key]={**comparison,'eligible':eligible}
        if eligible and score>maximum:
            chosen,maximum=key,score
    return dict(chosen=chosen,challengers=details)


def check_review(previous,active,stress):
    return dict(complete=all(valid(m) for m in (previous,active,stress)),
                size=all(m['filled_events']>=PLAN['min_review_events'] for m in (previous,active,stress)),
                risk=min(active['risk_value'],stress['risk_value'])>0,
                severity=active['severe_loss_trades']*previous['closed_trades']<=
                         previous['severe_loss_trades']*active['closed_trades'])
