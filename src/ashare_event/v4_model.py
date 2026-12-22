"""Rolling forecast selection and common-account evaluation of point-in-time event scores."""
from collections import Counter
from datetime import timedelta

import numpy as np

from .account import run_account
from .common import ROOT, digest, parse_time, read_json
from .cycle_training import label_pairs
from .incremental_cycle import account_audit
from .research_a import ready_rows
from .strategy_a_v2 import predict_candidate
from .train_executable_a import frozen_rules
from .train_strategy_a import fit_ridge
from .v4_data import V3, CFG
from .v4_factors import GROUPS


def inputs():
    return (read_json(CFG), read_json(ROOT / 'configs/default.json'),
            read_json(ROOT / 'configs/executable_a_training.json'))


def rule_for(delay, training):
    rule = {**frozen_rules(training)['V2_learned'], 'entry_minutes': delay}
    rule.pop('id')
    return {**rule, 'id': digest(rule)[:12]}


def families(base):
    extra = [key for group, keys in GROUPS.items() if group != 'market' for key in keys]
    return {'refit': list(base), 'news': [*base, *extra], 'full': [*base, *extra, *GROUPS['market']]}


def fit(rows, features, alpha, cfg):
    if not rows or any(r['status'] != 'mature' or r['split'] != 'train' for r in rows):
        raise ValueError('Only fully resolved training rows can be used')
    chosen, supports = [], {}
    for name in features:
        frequency = Counter(r['features'][name] for r in rows)
        supports[name] = len(rows) - max(frequency.values())
        if supports[name] >= cfg['min_feature_support']:
            chosen.append(name)
    if not chosen:
        raise ValueError('No supported training feature')
    model = fit_ridge(rows, chosen, alpha)
    scores = [predict_candidate(r, model) for r in rows]
    return {**model, 'support': supports, 'fit_pairs': len(rows), 'fit_hash': digest(
            [(r['news_id'], r['code'], r['target']) for r in rows]),
            'last_outcome': max(r['observed_until'] for r in rows),
            'thresholds': {str(q): float(np.quantile(scores, q)) for q in cfg['quantiles']}}


def at_quantile(model, q):
    return {**model, 'threshold': model['thresholds'][str(q)], 'selection_quantile': q}


def eligible_events(events):
    result = []
    for e in events:
        cs = [c for c in e['candidates'] if c['eligible']]
        if cs:
            result.append({**e, 'candidates': cs})
    return result


def labels_for(division, delay, settings):
    cfg, execution, training = settings
    rows, available, calendar, _, end = division
    enriched = {**training, 'execution_mode': cfg['account']['execution_mode']}
    return label_pairs(eligible_events(rows), available, calendar, end, rule_for(delay, training), execution, enriched)


def decide(events, model, mode, maximum):
    decisions, scores = [], []
    for e in events:
        fitted = model[e['id']] if mode == 'fold' else model
        ranked = []
        for c in e['candidates']:
            if mode in ('expert', 'all'):
                score, floor = c['expert_score'], (60.0 if mode == 'expert' else 0.0)
            else:
                score, floor = predict_candidate(c, fitted), fitted['threshold']
            allowed = c['v3_eligible'] if mode == 'old' else c['eligible']
            if allowed and score >= floor:
                ranked.append((score, c))
            scores.append({'id': e['id'], 'code': c['code'], 'score': score, 'threshold': floor, 'eligible': allowed})
        best = [c for _, c in sorted(ranked, key=lambda x: (-x[0], x[1]['code']))[:maximum]]
        if best:
            decisions.append({**e, 'candidates': best})
    return decisions, scores


def evaluate(division, model, mode, delay, settings, stress=False, *, rule=None):
    cfg, execution, training = settings
    if stress:
        execution = {**execution, 'slippage': cfg['stress_slippage']}
    rows, prices, calendar, left, end = division
    selected, scores = decide(rows, model, mode, cfg['account']['max_stocks_per_event'])
    samples, signals, gaps = [], [], []
    for e in selected:
        for c in e['candidates']:
            key = e['id'], c['code']
            signals.append(key)
            s = prices.get(key)
            if s:
                samples.append({**s, 'news': e})
            if not s or s['coverage']['gap_days']:
                gaps.append(key)
    account = {**cfg['account'], 'market_days': calendar, 'severe_loss_threshold': cfg['risk_minimum']}
    result = run_account(samples, rule if rule is not None else rule_for(delay, training),
                         execution, account, left, end-timedelta(microseconds=1))
    account_audit(result)
    m = result['metrics']
    severe_amount = sum(-t['net_profit'] for t in result['trades'] if t['status']=='closed' and
                        t['return_on_deployed_cash'] <= -cfg['risk_minimum'])
    m.update(missing_or_partial=len(gaps), signals=len(signals), severe_amount=severe_amount,
             risk_value=m['total_return'] - cfg['severe_loss_cost'] * severe_amount / m['initial_cash']
             - cfg['drawdown_cost'] * abs(m['max_drawdown']))
    return {**result, 'selected': signals, 'incomplete': gaps, 'scores': scores}


def safe(m, minimum):
    return (m['filled_events'] >= minimum and not m['missing_or_partial'] and m['marking_complete']
            and not m['open_positions'])


def rank(m, minimum):
    return (safe(m, minimum), m['marking_complete'] and not m['open_positions'],
            -m['missing_or_partial'], m['risk_value'], -m['severe_loss_trades'], m['total_return'])


def rolling(division, rows, delay, settings):
    cfg = settings[0]
    events, prices, calendar, left, end = division
    starts = [parse_time(t) for t in cfg['development_folds']] + [end]
    if starts != sorted(set(starts)) or starts[0] <= left:
        raise ValueError('Invalid rolling block dates')
    blocks, periods = [], []
    for cut, stop in zip(starts, starts[1:]):
        known = ready_rows(rows, cut)
        future = [e for e in events if cut <= parse_time(e['published_at']) < stop]
        if not known or not future or {r['event_group'] for r in known} & {e['event_group'] for e in future}:
            raise ValueError('Invalid training or prediction block')
        periods.append({'start': cut.isoformat(), 'end': stop.isoformat(), 'examples': len(known),
                        'latest_outcome': max(r['observed_until'] for r in known),
                        'events': [r['id'] for r in future]})
        blocks.append((known, future))
    forward = ([row for _, future in blocks for row in future], prices, calendar, starts[0], end)
    results, winners = [], {}
    for family, features in families(read_json(V3)['features']).items():
        for alpha in cfg['alphas']:
            fitted = [(fit(known, features, alpha, cfg), future) for known, future in blocks]
            for q in cfg['quantiles']:
                by_id = {}
                for model, future in fitted:
                    calibrated = at_quantile(model, q)
                    by_id.update({e['id']: calibrated for e in future})
                acct = evaluate(forward, by_id, 'fold', delay, settings)
                metric = acct['metrics']
                choice = {'family': family, 'delay': delay, 'alpha': alpha, 'quantile': q, 'metrics': metric}
                results.append(choice)
                priority = rank(metric, cfg['min_training_fills']) + (alpha, q)
                if family not in winners or priority > winners[family][0]:
                    winners[family] = (priority, choice, acct)
    return periods, results, winners


def final_fit(rows, chosen, settings):
    family, delay = chosen['family'], chosen['delay']
    features = families(read_json(V3)['features'])[family]
    model = fit(rows, features, chosen['alpha'], settings[0])
    return {**at_quantile(model, chosen['quantile']), 'family': family, 'entry_minutes': delay,
            'rule': rule_for(delay, settings[2]), 'purpose': 'historical_research_only'}
