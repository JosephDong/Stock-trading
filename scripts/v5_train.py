"""Three prespecified executable-label refits. No V5 evaluation prices are needed here."""
import platform
from collections import Counter
from datetime import timedelta
from math import sqrt
from statistics import mean, stdev

import numpy as np

from ashare_event.common import ROOT, digest, parse_time, read_json, write_csv, write_json
from ashare_event.cycle_training import label_pairs
from ashare_event.incremental_cycle import fingerprint, source_fingerprints
from ashare_event.research_a import ready_rows
from ashare_event.strategy_a_v2 import predict_candidate
from ashare_event.v4_model import at_quantile, eligible_events, evaluate, families, fit, inputs, rule_for
from ashare_event.v4_pipeline import time_now
from scripts.v5_data import (BLIND, EDGES, EXTRA, OLD, OUT, PLAN, POOL, PREVIOUS, V3, blind_mapping,
                             division)
from scripts.v5_open import DESCRIPTIONS, decision_time, opening_features

SETTINGS = inputs()
WAIT = PLAN['challenger_wait']
VARIANTS = {'R1': 0, 'R2': WAIT, 'R3': WAIT}


def provenance():
    paths = [ROOT / 'scripts' / ('v5_' + name + '.py') for name in ('train', 'open', 'data', 'collect')]
    paths += [PREVIOUS, EDGES, V3, OLD/'freeze.json', BLIND/'provenance.jsonl']
    paths += [pool/name for pool in [POOL, EXTRA, BLIND] for name in ('manifest.json','news.jsonl')]
    paths += [OLD/('market_' + split + '.json') for split in PLAN['development']]
    return {**source_fingerprints(), **{p.relative_to(ROOT).as_posix(): fingerprint(p) for p in paths}}


def register():
    if (OUT/'freeze.json').exists() or (OUT/'access.json').exists():
        raise PermissionError('This run is locked. Use a different run for further research.')
    previous = read_json(OLD/'freeze.json')
    if (read_json(PREVIOUS) != previous['suite'][previous['primary']]['model'] or
            any(fingerprint(OLD/name) != sha for name, sha in previous['files'].items())):
        raise ValueError('Prior frozen artifacts differ')
    for split in ['test','forward']:
        key = 'holdout' if split == 'test' else split
        if fingerprint(OLD/('market_'+key+'.json')) != read_json(OLD/(split+'_access.json'))['market_sha256']:
            raise ValueError('Old evaluation inputs changed')
    path = OUT/'plan.json'
    state = {'design': PLAN, 'inputs': provenance(), 'python': platform.python_version(), 'numpy': np.__version__}
    if not path.exists():
        write_json(path, {'registered': time_now(), **state})
    elif any(read_json(path).get(k) != v for k,v in state.items()):
        raise PermissionError('Changed plan or inputs. Do not overwrite a previous fit.')


def trading_rule(wait):
    rule = rule_for(PLAN['delay'], SETTINGS[2])
    rule.pop('id')
    rule['open_wait'] = wait
    return {**rule, 'id': digest(rule)[:12]}


def with_opening(part, wait):
    events, prices, calendar, start, end = part
    out = []
    for e in events:
        at = parse_time(e['published_at'])
        decision = decision_time(at, calendar, PLAN['delay'], wait)
        if decision >= end:
            raise ValueError('Decision crosses boundary. Increase the reserve.')
        expires = at + timedelta(hours=SETTINGS[2]['entry_signal_hours'])
        stocks = []
        for c in e['candidates']:
            sample = prices.get((e['id'], c['code'])) if decision < expires else None
            values = opening_features(sample, decision)
            stocks.append({**c, 'features': {**c['features'], **values}})
        out.append({**e, 'candidates': stocks, 'decision_at': decision.isoformat()})
    return out, prices, calendar, start, end


def labels(part, wait):
    events, prices, days, _, end = part
    cfg, execution, training = SETTINGS
    if any(e['split'] not in PLAN['development'] for e in events):
        raise PermissionError('Labels are restricted to previously exposed development news')
    _, status = label_pairs(eligible_events(events), prices, days, end, trading_rule(wait), execution,
                            {**training, 'execution_mode': cfg['account']['execution_mode']})
    return [{**r, 'source_period': events[0]['split']} for r in status]


def fit_one(status, cut, variant, excluded=()):
    known = ready_rows([r for r in status if parse_time(r['published_at']) < cut], cut)
    if (not known or any(r['source_period'] not in PLAN['development'] for r in known)
            or set(excluded).intersection(r['event_group'] for r in known)):
        raise ValueError('Empty fit or invalid date/group overlap')
    names = families(read_json(V3)['features'])['news']
    if variant == 'R3':
        names += list(DESCRIPTIONS)
    model = fit(known, names, PLAN['alpha'], SETTINGS[0])
    model = at_quantile(model, PLAN['quantile'])
    return {**model, 'family': variant, 'rule': trading_rule(VARIANTS[variant]),
            'entry_minutes': PLAN['delay'], 'fit_events': len({r['event_group'] for r in known}),
            'cutoff': cut.isoformat(), 'purpose': 'historical_research_only'}


def replay(part, model, stress=False, wait=None):
    rule = model['rule'] if wait is None else trading_rule(wait)
    account = evaluate(part, model, 'fitted', PLAN['delay'], SETTINGS, stress, rule=rule)
    if 'open_wait' in rule and rule['open_wait']:
        decisions = {e['id']: e['decision_at'] for e in part[0]}
        for trade in account['trades']:
            if trade['entry_order_at'] < decisions[trade['news_id']]:
                raise ValueError('Order predates observable features')
    return account


def measure(result):
    closed = [t for t in result['trades'] if t['status'] == 'closed']
    early = [t for t in closed if t['exit_reason']=='stop_loss' and
             str(t.get('trigger_at',''))[:10] == t['entry_at'][:10]]
    return {**result['metrics'], 'same_day_stop': len(early)}


def run_fold(part, history, start, stop, name):
    events, prices, days, _, _ = part
    subset = [e for e in events if start <= parse_time(e['published_at']) <
              stop - timedelta(days=PLAN['reserve_days'])]
    # The source may span several inner folds. Never gate on later coverage gaps.
    required = {(e['id'], c['code']) for e in subset for c in e['candidates']}
    bounded = {}
    for key in required.intersection(prices):
        s = prices[key]
        gaps = [d for d in s['coverage']['gap_days'] if parse_time(d) < stop]
        bounded[key] = {**s, 'coverage': {**s['coverage'], 'gap_days': gaps},
                        'bars': [b for b in s['bars'] if b['end'] < stop],
                        'raw_bars': [b for b in s['raw_bars'] if b['end'] < stop]}
    block = subset, bounded, days, start, stop
    daily = with_opening(block, WAIT)
    result = {}
    for variant, wait in VARIANTS.items():
        model = fit_one(history[wait], start, variant, {e['event_group'] for e in subset})
        write_json(OUT/'folds'/name/(variant+'_model.json'), model)
        data = daily if wait else block
        account = replay(data, model)
        result[variant] = measure(account)
        write_json(OUT/'folds'/name/(variant+'.json'), account)
        if variant == 'R1':
            for minutes in PLAN['same_signals_waits'][1:]:
                changed = replay(with_opening(block, minutes), model, wait=minutes)
                if changed['selected'] != account['selected']:
                    raise ValueError('Timing control changed signals')
                result['wait_%d'%minutes] = measure(changed)
        if name == 'forward':
            result[variant+'_stress'] = measure(replay(data, model, stress=True))
    return result


def pooled(metrics):
    count = sum(m['closed_trades'] for m in metrics)
    severe = sum(m['severe_loss_trades'] for m in metrics)
    return dict(trades=count, severe=severe, severe_rate=severe/max(1,count),
                same_day_stop=sum(m['same_day_stop'] for m in metrics),
                profit=sum(m['closed_net_profit'] for m in metrics),
                risk_mean=mean(m['risk_value'] for m in metrics),
                complete=all(m['marking_complete'] and not m['open_positions'] and
                             not m['missing_or_partial'] for m in metrics))


def choose(folds):
    if len(folds) != 5 or 'forward' in folds or 'blind' in folds:
        raise ValueError('Selection requires exactly five development folds')
    summary = {key: pooled([fold[key] for fold in folds.values()]) for key in next(iter(folds.values()))}
    primary, trials = 'R1', []
    for variant in ('R2','R3'):
        difference = [f[variant]['risk_value'] - f[primary]['risk_value'] for f in folds.values()]
        a, b = summary[variant], summary[primary]
        wins, se = sum(d > 0 for d in difference), stdev(difference) / sqrt(len(difference))
        promote = (a['complete'] and a['trades'] >= PLAN['min_development_fills'] and
                   mean(difference) > se and wins > len(difference)/2 and a['severe_rate'] <= b['severe_rate'])
        trials.append(dict(candidate=variant, incumbent=primary, wins=wins, difference=mean(difference),
                           standard_error=se, promoted=promote))
        if promote:
            primary = variant
    return dict(primary=primary, trials=trials, summary=summary)


def reproduce(part, split):
    reference = read_json(OLD/(split+'_news.json'))
    actual = evaluate(part, read_json(PREVIOUS), 'fitted', PLAN['delay'], SETTINGS)
    keys = ['ledger','selected','trades','metrics','daily_equity']
    mismatch = [k for k in keys if digest(actual[k]) != digest(reference[k])]
    if mismatch:
        raise ValueError('V4 reproduction failed: %s %s' % (split, mismatch))
    return {k: digest(actual[k]) for k in keys}


def process(split, history, folds):
    part = division(split)
    replica = reproduce(part, split) if split != 'train' else None
    events, prices, days, left, end = part
    subset = [e for e in events if parse_time(e['published_at']) < end-timedelta(days=PLAN['reserve_days'])]
    permitted = subset, prices, days, left, end
    for wait in history:
        batch = labels(with_opening(permitted, wait) if wait else permitted, wait)
        write_json(OUT/('labels_%s_%d.json'%(split,wait)), batch)
        history[wait].extend(batch)
        print(split, wait, Counter(r['status'] for r in batch), flush=True)
    starts = [parse_time(t) for t in SETTINGS[0]['development_folds']] if split=='train' else [left]
    for start, stop in zip(starts, starts[1:] + [end]):
        key = start.date().isoformat() if split=='train' else split
        folds[key] = run_fold(part, history, start, stop, key)
        print(key, 'complete', flush=True)
    return replica


def train():
    register()
    history, folds, replicas = {0: [], WAIT: []}, {}, {}
    for split in PLAN['development'][:-1]:
        replicas[split] = process(split, history, folds)
    decision = choose(folds)
    write_json(OUT/'selection.json', {**decision, 'folds': folds})
    replicas['forward'] = process('forward', history, folds)
    write_json(OUT/'parity.json', replicas)
    write_json(OUT/'forward.json', folds['forward'])
    future, audit = blind_mapping()
    cut = parse_time(PLAN['blind_start'])
    for variant, wait in VARIANTS.items():
        model = fit_one(history[wait], cut, variant, {e['event_group'] for e in future})
        path = OUT/('model_'+variant+'.json')
        write_json(path, model)
        loaded = read_json(path)
        if any(predict_candidate(r, model) != predict_candidate(r, loaded)
               for r in ready_rows(history[wait], cut)):
            raise ValueError('Reconstructed score differs')
        if variant == decision['primary']:
            write_json(OUT/'model.json', model)
    write_json(OUT/'blind_mapping.json', audit)
    write_csv(OUT/'滚动训练汇总.csv', [dict(分段=k, 方案=n, 成交=m['closed_trades'], 严重亏损=m['severe_loss_trades'],
              当天触发止损=m['same_day_stop'], 净盈亏=m['closed_net_profit'], 风险得分=m['risk_value'],
              未结=m['open_positions'], 行情不全=m['missing_or_partial']) for k,f in folds.items() for n,m in f.items()])
    print('Selected', decision, flush=True)


if __name__ == '__main__':
    train()
