"""Sequential V8 checkpoints. One stage cannot fetch prices before its scores are locked."""
from datetime import timedelta
from platform import python_version

from ashare_event.account import run_account
from ashare_event.common import ROOT, parse_time, read_json
from ashare_event.incremental_cycle import account_audit, fingerprint
from ashare_event.v4_model import decide
from scripts.v6_cycle import immutable
from scripts.v6_data import OUT as V6, locked_write
from scripts.v7_account import OUT as V7
from scripts.v7_rules import _reconcile
from scripts.v8_data import OUT, PLAN, SETTINGS, SPLITS, acquire, inputs, panel, register
from scripts.v8_training import labels, refit, rule, signal


def lock():
    if not (OUT/'mapping.json').exists() or not all((OUT/s/'events.json').exists() for s in SPLITS):
        register()
    files = [OUT/'plan.json', V6/'selection.json']
    files += [V7/'labels'/(s+'.json') for s in SPLITS]
    files += [V6/'folds'/d/'models.json' for d in ('2025-02-21','2025-09-15')]
    files += [V6/s/'models.json' for s in PLAN['review']]
    files += [ROOT/'scripts'/('v'+n+'.py') for n in
              ('7_account','7_training','7_rules','7_cycle','8_training','8_cycle')]
    inputs('train')
    locked_write(OUT/'training_plan.json', dict(files={p.relative_to(ROOT).as_posix():fingerprint(p)
                                               for p in files}, python=python_version()))


def choose(rows, models, key, left):
    if key not in PLAN['models']:
        raise ValueError('Unregistered portfolio')
    old = key.startswith('old_')
    model = models.get('old' if old else key)
    if model and (parse_time(model['cutoff']) > left or parse_time(model['last_outcome']) >= left):
        raise PermissionError('Model not available')
    subset = []
    for row in rows:
        cs = [c for c in row['candidates'] if (c['legacy'] if old else
              c['precision'] if key == 'direct' else True)]
        if cs:
            subset.append(signal({**row,'candidates':cs},'slow' if key.endswith('_slow') else 'observed'))
    maximum = SETTINGS[0]['account']['max_stocks_per_event']
    if not model:
        # The union arm includes even a negative expert score. Rank only if over capacity.
        picks = [{**e, 'candidates':sorted(e['candidates'],key=lambda c:(-c['expert_score'],c['code']))[:maximum]}
                 for e in subset]
        return picks, [dict(id=e['id'],code=c['code'],score=c['expert_score'],threshold=None,eligible=True)
                       for e in subset for c in e['candidates']]
    return decide(subset, model, 'fitted', maximum)


def replay(part, models, key, stress=False):
    rows, prices, days, left, end = part
    cfg, execution, _ = SETTINGS
    if stress:
        execution = {**execution, 'slippage':cfg['stress_slippage']}
    rules = rule('slow' if key.endswith('_slow') else 'observed')
    selected, scores = choose(rows, models, key, left)
    samples, signals, gaps = [], [], []
    by_id = {e['id']:e for e in selected}
    for e in selected:
        for c in e['candidates']:
            pair = e['id'], c['code']
            signals.append(list(pair))
            s = prices.get(pair)
            if not s or s['coverage']['gap_days']:
                gaps.append(list(pair))
            if s:
                samples.append({**s,'news':e,'candidate':c})
    acct = {**cfg['account'], 'market_days':days, 'severe_loss_threshold':PLAN['severe_loss']}
    result = run_account(samples, rules, execution, acct, left, end-timedelta(microseconds=1))
    account_audit(result)
    _reconcile(result)
    for t in result['events'] + result['trades']:
        e = by_id[t['news_id']]
        t.update(source_published_at=e['source_published_at'], anchor=e['anchor'])
    for t in result['trades']:
        order, entry = map(parse_time, [t['entry_order_at'],t['entry_at']])
        minimum = max(parse_time(t['anchor']) + timedelta(minutes=5),
                      parse_time(t['published_at']) + timedelta(minutes=rules['entry_minutes']))
        if order < minimum or entry != order + timedelta(minutes=5):
            raise ValueError('Early order or premature recognition')
    closed = [t for t in result['trades'] if t['status']=='closed']
    severe = sum(-t['net_profit'] for t in closed if t['return_on_deployed_cash'] <= -PLAN['severe_loss'])
    m = result['metrics']
    risk = m['total_return']-cfg['severe_loss_cost']*severe/m['initial_cash']-cfg['drawdown_cost']*abs(m['max_drawdown'])
    m.update(risk_value=risk, signals=len(signals), missing_or_partial=len(gaps), severe_amount=severe,
             same_day_entries=sum(t['entry_at'][:10] == t['source_published_at'][:10] for t in result['trades']))
    return {**result,'selected':signals,'scores':scores,'incomplete':gaps,'rule':rules}


def check(metrics):
    key, ref = PLAN['primary'], PLAN['reference']
    pairs = [(metrics[key+s],metrics[ref+s]) for s in ('','_stress')]
    all_runs = [m for pair in pairs for m in pair]
    return dict(size=all(m['filled_events'] >= PLAN['min_review_events'] for m in all_runs),
                coverage=all(m['marking_complete'] and not m['missing_or_partial'] and
                             not m['open_positions'] and not m['delayed_exits'] for m in all_runs),
                return_and_risk=all(a['risk_value'] > max(0., b['risk_value']) for a,b in pairs),
                severity=all(a['closed_trades'] and b['closed_trades'] and
                 a['severe_loss_trades']*b['closed_trades'] <= b['severe_loss_trades']*a['closed_trades']
                 for a,b in pairs))


def stage(split):
    folder = OUT/split
    seed = split == 'train'
    if not seed:
        immutable(folder/'models.json', refit(split))
        models = read_json(folder/'models.json')
    acquire(split)
    part = panel(split)
    metrics, files, orders = {}, ['events','coverage','market','access','labels'], {}
    if not seed:
        files.append('models')
        for name in PLAN['models']:
            for stress in (False,True):
                key = name + ('_stress' if stress else '')
                result = replay(part, models, name, stress)
                if stress and result['selected'] != orders[name]:
                    raise ValueError('Stress modified selection')
                orders[key] = result['selected']
                immutable(folder/(key+'.json'), result)
                metrics[key] = result['metrics']
                files.append(key)
        if any(orders[k+'_fast'] != orders[k+'_slow'] for k in ('old','all')):
            raise ValueError('Unequal timing pairs')
    outcomes = labels(part)
    immutable(folder/'labels.json', outcomes)
    immutable(folder/'receipt.json', dict(metrics=metrics,
               files={k:fingerprint(folder/(k+'.json')) for k in files}))
    print(split, 'labels',len(outcomes),'mature',sum(r['status']=='mature' for r in outcomes),
          'clock trades',metrics.get('clock',{}).get('closed_trades'), flush=True)
    return metrics


def main():
    lock()
    results = {s:stage(s) for s in SPLITS}
    checks = {s:check(results[s]) for s in PLAN['review']}
    decision = dict(by_split=checks,passed=all(all(values.values()) for values in checks.values()))
    immutable(OUT/'decision.json', decision)
    immutable(OUT/'next_models.json', refit('next'))
    print(decision, flush=True)


if __name__ == '__main__':
    main()
