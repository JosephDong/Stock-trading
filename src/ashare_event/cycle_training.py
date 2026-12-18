"""Training-only executable labels and preregistered ridge variants."""
from collections import Counter, defaultdict
from datetime import timedelta

import numpy as np

from .account import run_account
from .backtest import first_market_open
from .common import parse_time
from .strategy_a_v2 import predict_candidate
from .train_executable_a import executable_target
from .train_strategy_a import fit_ridge


def label_pairs(rows, prices, calendar, cutoff, rule, execution, config):
    valid, status = [], []
    for row in rows:
        published = parse_time(row['published_at'])
        first = first_market_open(published + timedelta(minutes=max(execution['processing_minutes'], rule['entry_minutes'])), calendar)
        if first is None:
            raise ValueError('Exchange calendar must extend beyond the searched signals')
        expires = min(first + timedelta(hours=execution['entry_expiry_hours']), published + timedelta(hours=rule['entry_signal_hours']))
        event = []
        for c in row['candidates']:
            record = {'news_id': row['id'], 'event_group': row['event_group'], 'published_at': row['published_at'],
                      'split': 'train', 'code': c['code'], 'name': c['name'], 'pi': row['probability'],
                      'origin': row.get('origin', 'incremental')}
            sample = prices.get((row['id'], c['code']))
            if sample is None:
                event.append({**record, 'status': 'missing_market_data'})
                continue
            observation = sample['coverage']
            stop = min(cutoff, parse_time(observation['price_through']) + timedelta(days=1)) - timedelta(microseconds=1)
            budget = execution['event_capital']
            isolated = {**sample, 'news': {**row, 'candidates': [c]}}
            acct = {'initial_cash': budget, 'event_budget': budget, 'max_position_fraction': 1,
                    'max_positions': 1, 'max_stocks_per_event': 1, 'market_days': calendar}
            if config.get('execution_mode'):
                acct['execution_mode'] = config['execution_mode']
                acct['market_days'] = [d for d in calendar if published.date() <= d <= stop.date() + timedelta(days=10)]
            result = run_account([isolated], rule, execution,
                                 acct, published, stop)
            trade = result['trades'][0] if result['trades'] else {'status': 'unfilled', 'net_return': 0.0}
            observed_until = parse_time(trade['exit_at']) if trade['status'] == 'closed' else expires
            if trade['status'] == 'open_at_data_end' or observed_until >= cutoff or observed_until.date().isoformat() > observation['price_through']:
                event.append({**record, 'status': 'pending_or_boundary', 'observed_until': observed_until.isoformat()})
            elif any(published.date().isoformat() <= day <= observed_until.date().isoformat() for day in observation['gap_days']):
                event.append({**record, 'status': 'partial_market_data', 'observed_until': observed_until.isoformat()})
            else:
                target = executable_target(trade, config)
                if config.get('execution_mode'):
                    capital = trade.get('entry_cash', 0.)
                    actual = trade.get('return_on_deployed_cash', 0.)
                    severe = actual <= -config['severe_loss_threshold']
                    # Keep loss severity on actual invested capital, P&L on the common event budget.
                    penalty = config['realized_excess_loss_penalty'] * max(0., -actual-config['severe_loss_threshold'])
                    penalty += config['adverse_excess_loss_penalty'] * target['adverse_excess_loss']
                    target.update(deployed_return=actual, entry_cash=capital, severe=severe,
                                  target=trade['net_return'] - penalty * capital / budget)
                event.append({**c, **record, **target, 'status': 'mature',
                              'observed_until': observed_until.isoformat(), 'label_entry_at': trade.get('entry_at'), 'label_exit_at': trade.get('exit_at')})
        if event and all(e['status'] == 'mature' for e in event):
            valid.extend(event)
        status.extend({**entry, 'complete_event': all(e['status'] == 'mature' for e in event)} for entry in event)
    return valid, status


def training_weights(rows):
    groups = Counter(r['event_group'] for r in rows)
    weights = np.array([(1.0 / r['pi'] if r['origin'] == 'incremental' else 1.0) / groups[r['event_group']] for r in rows])
    # Normalize effective sample mass to keep alpha units comparable to equal weighting.
    return weights * len(groups) / weights.sum()


def ridge(rows, features, alpha, variant, config):
    if any(row['split'] != 'train' for row in rows):
        raise ValueError('Fitting requires training rows only')
    # Event groups can be referenced under more than one provider ID.
    prepared = [{**row, 'news_id': row['event_group']} for row in rows]
    weighted = variant in ('r2', 'r3')
    model = fit_ridge(prepared, features, alpha, training_weights(prepared) if weighted else None)
    if variant != 'r3':
        return model
    blocks = defaultdict(list)
    for row in prepared:
        day = parse_time(row['published_at']).date()
        blocks[(day - timedelta(days=day.weekday())).isoformat()].append(row)
    names = sorted(blocks)
    rng = np.random.RandomState(config['seed'])
    signs = []
    for i in range(config['bootstrap_repeats']):
        resample = [{**row, 'event_group': '%d/%s' % (index, row['event_group'])}
                    for index, key in enumerate(rng.choice(names, len(names))) for row in blocks[key]]
        fit = fit_ridge(resample, features, alpha, training_weights(resample))
        w = np.array(fit['weights'])
        signs.append((w > 1e-10).astype(float) - (w < -1e-10).astype(float))
    stability = abs(np.mean(signs, axis=0))
    return {**model, 'weights': (np.array(model['weights']) * stability).tolist(),
            'sign_stability_multipliers': stability.tolist(), 'bootstrap_unit': 'publication_week'}


def threshold_grid(rows, features, config, variant):
    for alpha in config['ridge_alphas']:
        fitted = ridge(rows, features, alpha, variant, config)
        scores = [predict_candidate(row, fitted) for row in rows if row['eligible']]
        if not scores:
            raise ValueError('Training set has no semantically eligible pair')
        for quantile in config['selection_quantiles']:
            yield {**fitted, 'selection_quantile': quantile, 'threshold': float(np.quantile(scores, quantile))}
