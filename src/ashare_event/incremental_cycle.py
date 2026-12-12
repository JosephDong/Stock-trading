"""Run one research batch with a separate, one-time retrospective evaluation."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timedelta
from hashlib import sha256
from pathlib import Path
import platform
import subprocess
import sys

import numpy as np

from .account import run_account
from .common import CHINA, ROOT, digest, parse_time, read_json, write_csv, write_json
from .cycle_market import SplitMarketClient, covered_samples, load_calendar
from .cycle_report import write_selected, write_summary
from .cycle_selection import prepare_selection, proportional_random_pool, ranks, selection_counts
from .cycle_training import label_pairs, threshold_grid
from .incremental_data import archive_screening, archive_usage, collect_incremental
from .train_executable_a import frozen_rules


BASELINES = ('V1', 'V2_expert', 'V2_old')
SPLITS = ('train', 'validation', 'holdout')


def settings():
    cycle = read_json(ROOT / 'configs/incremental_cycle.json')
    return cycle, read_json(ROOT / 'configs/default.json'), read_json(ROOT / 'configs/executable_a_training.json')


def fingerprint(path):
    return sha256(path.read_bytes()).hexdigest()


def bounds(split, cycle, execution):
    starts = (execution['start'], cycle['training_end_exclusive'], cycle['validation_end_exclusive'])
    ends = (cycle['training_end_exclusive'], cycle['validation_end_exclusive'], cycle['holdout_account_end_exclusive'])
    index = SPLITS.index(split)
    return parse_time(starts[index]), parse_time(ends[index])


def prepare(directory):
    cycle, execution, training = settings()
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    registered = directory / 'registration.json'
    legacy = ROOT / cycle['legacy_run']
    model_path = ROOT / cycle['legacy_model_run'] / 'model.json'
    inputs = [ROOT / 'data/news_1000.json', legacy / 'selected_news.json', legacy / 'historical_universe.json',
              legacy / 'relations_snapshot.json', model_path, model_path.with_name('training_labels.json')]
    preregistered = {'settings': cycle, 'execution': execution, 'training': training,
                     'rules': frozen_rules(training), 'inputs_sha256': {str(p.relative_to(ROOT)): fingerprint(p) for p in inputs},
                     'legacy_exposure': 'All original selected events are previously exposed. Only existing archived training labels can be reused.',
                     'isolation': 'process only; historical holdout price access is gated by stage and clipped dates',
                     'clock': 'Asia/Shanghai, natural hours', 'free_data': True,
                     'selection_statistic': 'daily mean net return - 2 * max(0, -mean bottom 20% days)',
                     'adoption': 'strict J improvement; no increase in severe losses, drawdown or missing selected pairs; minimum five filled validation events',
                     'controls': 'frozen same-flow V1/V2 expert/V2 learned, V2 execution control, stratified equal-count train sample, cash',
                     'agent_article_body_reads': 0, 'token_usage': None, 'resource_proxy': 'article count, logged requests and elapsed stage times'}
    if registered.exists():
        existing = read_json(registered)
        if any(existing.get(key) != value for key, value in preregistered.items()):
            raise ValueError('Frozen registration differs; choose a new development directory')
    else:
        write_json(registered, {**preregistered, 'registered_at': datetime.now(CHINA).isoformat()})
    if all((directory / ('selection_' + s + '.json')).is_file() for s in SPLITS) and (directory / 'selection_summary.json').is_file():
        return directory
    fresh = collect_incremental(execution, cycle['batch_id'], cycle['candidate_count'])
    old_news = read_json(inputs[0])['news']
    exposed = read_json(inputs[1])
    if len(fresh) != cycle['candidate_count'] or len({r['id'] for r in fresh}) != len(fresh) or len({r['content_hash'] for r in fresh}) != len(fresh):
        raise ValueError('Expected an exactly complete, unique batch')
    if {r['id'] for r in old_news} & {r['id'] for r in fresh} or {r['content_hash'] for r in old_news} & {r['content_hash'] for r in fresh}:
        raise ValueError('Previously screened news in the new batch')
    splits, screening = prepare_selection(fresh, old_news, {r['id'] for r in exposed}, read_json(inputs[2]),
                                          read_json(inputs[3]), read_json(model_path), execution, cycle)
    archive_screening(screening, cycle['batch_id'], cycle['version'])
    archive_usage([{'id': n['id'], 'event_group': n['event_group'], 'split': n['split'], 'code': c['code'],
                    'purpose': 'legacy_exposure', 'return_exposed': True, 'label_status': 'legacy_used'}
                   for n in exposed for c in n['candidates']], 'legacy', directory.name)
    archive_usage([{'id': r['id'], 'event_group': r['event_group'], 'split': 'holdout', 'purpose': 'sealed_candidate',
                    'return_exposed': False, 'label_status': 'sealed', 'features_version': cycle['version']}
                   for r in splits.get('holdout', [])], cycle['batch_id'], directory.name)
    for split in SPLITS:
        write_json(directory / ('selection_' + split + '.json'), splits.get(split, []))
    batch = read_json(ROOT / 'data/batches' / cycle['batch_id'] / 'manifest.json')
    summary = {'batch_id': cycle['batch_id'], 'candidate_count': len(fresh), 'legacy_id_overlap': batch['legacy_id_overlap'],
               'legacy_hash_overlap': batch['legacy_hash_overlap'], 'whitelist_count': batch['whitelist_count'],
               'historical_text_safe': batch['historical_text_safe_count'], 'raw_by_split': dict(Counter(r['split'] for r in screening)),
               'selection': selection_counts(screening), 'initial_train_enrollment': sum(r['sampled'] for r in splits.get('train', [])),
               'partitions_sha256': {s: fingerprint(directory / ('selection_' + s + '.json')) for s in SPLITS}}
    write_json(directory / 'selection_summary.json', summary)
    print('selection', summary['selection'], 'training enrollments', summary['initial_train_enrollment'], flush=True)
    return directory


def load_split(directory, split, cycle, execution, legacy_rows=(), preflight=False, replay=False):
    if split == 'holdout' and not (directory / 'freeze.json').is_file():
        raise PermissionError('Holdout access requires a frozen development result')
    path = directory / ('selection_' + split + '.json')
    if read_json(directory / 'selection_summary.json')['partitions_sha256'][split] != fingerprint(path):
        raise ValueError('Unrecognized selection file for ' + split)
    rows = read_json(path)
    if split != 'train':
        market_rows = [{**row, 'candidates': [c for c in row['candidates'] if c['eligible'] or c['v1_score'] > 0]} for row in rows]
    else:
        market_rows = [*rows, *legacy_rows]
    lower, upper = bounds(split, cycle, execution)
    if replay:
        if split == 'holdout' and read_json(directory / 'holdout_access.json')['status'] != 'complete':
            raise PermissionError('Replay requires a previously released period')
        original = read_json(directory / ('market_' + split + '.json'))
        client = SplitMarketClient(upper, original['files_sha256'])
    else:
        client = SplitMarketClient(upper)
    try:
        calendar = load_calendar(client, parse_time(execution['start']) - timedelta(days=12),
                                 parse_time(cycle['holdout_account_end_exclusive']) + timedelta(days=25))
        samples, coverage = covered_samples(market_rows, client, calendar, upper, execution)
        if not replay:
            tag = ('prefetch_' if preflight else '') + split
            write_csv(directory / ('coverage_' + tag + '.csv'), coverage)
            write_json(directory / ('market_' + tag + '.json'), {'new_requests': client.requests,
                       'retrieved_at': datetime.now(CHINA).isoformat(), 'split_end_exclusive': upper.isoformat(),
                       'files_sha256': {str(p.relative_to(ROOT)): fingerprint(p) for p in sorted(client.used_files) if p.is_file()},
                       'coverage': dict(Counter(c['status'] for c in coverage))})
    finally:
        client.close()
    return rows, {(s['news']['id'], s['candidate']['code']): s for s in samples}, calendar, lower, upper


def prefetch(directory):
    directory = prepare(directory)
    cycle, execution, _ = settings()
    for split in ('train', 'validation'):
        load_split(directory, split, cycle, execution, preflight=True)


def rule_for(variant, rules, common):
    return rules['V2_learned'] if common or variant not in ('V1', 'V2_expert') else rules[variant]


def account_audit(result):
    """Reconcile the engine's output independently of its cash accumulator."""
    metrics = result['metrics']
    running = metrics['initial_cash']
    buys, holdings = {}, {}
    for row in result['ledger']:
        key = (row.get('news_id'), row.get('code'))
        if row['action'] == 'buy':
            if key in buys or row['code'] in holdings:
                raise ValueError('Duplicate buy fill for event/stock')
            buys[key] = parse_time(row['at'])
            holdings[row['code']] = row['equivalent_units']
            running -= row['gross'] + row['fee']
        if row['action'] == 'sell':
            if key not in buys or parse_time(row['at']).date() <= buys[key].date():
                raise ValueError('Missing buy or T+1 violation')
            units = holdings.get(row['code'], 0) - row['equivalent_units']
            if units < -1e-8 or abs(units - row['remaining_equivalent_units']) > 1e-8:
                raise ValueError('Sell quantity does not reconcile')
            if units <= 1e-8:
                del holdings[row['code']]
            else:
                holdings[row['code']] = units
            running += row['gross'] - row['fee']
        if running < -1e-7 or abs(row['cash'] - running) > 1e-6 or abs(row['equity'] - row['market_value'] - row['cash']) > 1e-6:
            raise ValueError('Inconsistent cash flow or net asset value')
    if abs(running - metrics['ending_cash']) > 1e-6 or len(buys) != metrics['filled_trades']:
        raise ValueError('Ending cash or buy count does not reconcile')
    open_positions = {row['code']: row['equivalent_units'] for row in result['open_positions']}
    if holdings.keys() != open_positions.keys() or any(abs(units - open_positions[code]) > 1e-8 for code, units in holdings.items()):
        raise ValueError('Open holdings do not reconcile')
    net_profit = sum(t['net_profit'] if t['status'] == 'closed' else t['unrealized_and_realized_profit'] for t in result['trades'])
    if abs(metrics['initial_cash'] + net_profit - metrics['ending_equity']) > 1e-6:
        raise ValueError('Final equity does not reconcile with realized and marked gains')
    for trade in result['trades']:
        entry, deadline = map(parse_time, (trade['entry_at'], trade['exit_deadline']))
        if deadline - entry != timedelta(hours=144):
            raise ValueError('Holding deadline differs from 144 natural hours')
    return True


def account_result(division, variant, model, cycle, execution, training, common=False, *, fold_models=None):
    rows, available, calendar, lower, upper = division
    selected, samples, missing, uncertain = [], [], [], []
    for row in rows:
        scoring_model = fold_models[row['id']] if fold_models is not None else model
        candidates = ranks(row['candidates'], variant, scoring_model, cycle['v2_expert_threshold'], cycle['account']['max_stocks_per_event'])
        for candidate in candidates:
            key = (row['id'], candidate['code'])
            selected.append({'news_id': row['id'], 'code': candidate['code']})
            sample = available.get(key)
            if sample is None:
                missing.append(key)
            else:
                if sample['coverage']['gap_days']:
                    uncertain.append(key)
                samples.append({**sample, 'news': {**row, 'candidates': candidates}})
    rule = rule_for(variant, frozen_rules(training), common)
    result = run_account(samples, rule, execution, {**cycle['account'], 'market_days': calendar}, lower, upper - timedelta(microseconds=1))
    account_audit(result)
    result['selected'] = selected
    result['missing'] = missing
    result['uncertain'] = uncertain
    result['rule'] = rule
    result['metrics'].update(signal_events=len({p['news_id'] for p in selected}), signal_pairs=len(selected),
                             missing_signal_pairs=len(missing), partial_signal_pairs=len(uncertain),
                             exchange_sessions=sum(lower.date() <= d < upper.date() for d in calendar),
                             mapped_events=len(rows))
    if result['metrics']['exchange_sessions'] != result['metrics']['trading_days']:
        raise ValueError('Account omitted cash-only exchange sessions')
    return result


def can_deploy(metrics, training):
    return (metrics['objective'] is not None and metrics['filled_events'] >= training['minimum_validation_filled_events'] and metrics['objective'] > 0
            and not metrics['missing_signal_pairs'] and not metrics['partial_signal_pairs'])


def grid_search(rows, val, trial, old_model, cycle, execution, training):
    tested, best, best_key = [], None, None
    for model in threshold_grid(rows, old_model['features'], training, trial):
        result = account_result(val, trial, model, cycle, execution, training)
        metrics = result['metrics']
        passed = metrics['filled_events'] >= training['minimum_validation_filled_events']
        tested.append({'alpha': model['alpha'], 'quantile': model['selection_quantile'], 'threshold': model['threshold'], 'metrics': metrics})
        objective = metrics['objective'] if metrics['objective'] is not None else float('-inf')
        key = (metrics['objective'] is not None, passed, not (metrics['missing_signal_pairs'] or metrics['partial_signal_pairs']),
               objective, -metrics['severe_loss_trades'] - metrics['severe_open_losses'],
               metrics['max_drawdown'], -model['alpha'], -model['selection_quantile'])
        if best_key is None or key > best_key:
            best = ({**model, 'feature_config': old_model['feature_config'], 'version': cycle['version'] + '/' + trial}, result)
            best_key = key
    return best, tested


def improves(candidate, incumbent, training):
    return (candidate['objective'] is not None and candidate['filled_events'] >= training['minimum_validation_filled_events']
            and (incumbent['objective'] is None or candidate['objective'] > incumbent['objective'] + 1e-12)
            and candidate['severe_loss_trades'] + candidate['severe_open_losses'] <= incumbent['severe_loss_trades'] + incumbent['severe_open_losses']
            and candidate['max_drawdown'] >= incumbent['max_drawdown'] - 1e-12
            and candidate['missing_signal_pairs'] <= incumbent['missing_signal_pairs']
            and candidate['partial_signal_pairs'] <= incumbent['partial_signal_pairs'])


def source_fingerprints():
    sources = sorted((ROOT / 'src/ashare_event').glob('*.py')) + sorted((ROOT / 'configs').glob('*.json'))
    return {str(path.relative_to(ROOT).as_posix()): fingerprint(path) for path in sources}


def legacy_signals(model_dir, cycle):
    events = {}
    for row in read_json(model_dir / 'training_labels.json'):
        if row['split'] != 'train' or parse_time(row['published_at']) >= parse_time(cycle['training_end_exclusive']):
            continue
        event = events.setdefault(row['news_id'], {'id': row['news_id'], 'event_group': row['event_group'],
                                  'title': row['title'], 'published_at': row['published_at'], 'split': 'train',
                                  'origin': 'legacy', 'probability': None, 'candidates': []})
        event['candidates'].append({k: row[k] for k in ('code', 'name', 'features', 'eligible', 'expert_score', 'role')})
    return list(events.values())


def develop(directory):
    from .research_a import train_research, evaluate_research

    directory = prepare(directory)
    if (directory / 'freeze.json').exists():
        raise PermissionError('Development is closed for the frozen batch')
    cycle, execution, training = settings()
    model_dir = ROOT / cycle['legacy_model_run']
    old_model = read_json(model_dir / 'model.json')
    rules = frozen_rules(training)
    prior = legacy_signals(model_dir, cycle)
    amendment = directory / 'predevelopment_amendment.json'
    if not amendment.exists():
        write_json(amendment, {'recorded_at': datetime.now(CHINA).isoformat(),
                   'change': 'single-stock labels for both legacy and incremental rows use the shared execution engine, including sell liquidity',
                   'comparison': 'legacy-only refit with same execution, grid, inputs and validation flow isolates sample growth',
                   'sampling_audit': 'One title used a security name unavailable at release time during recruitment; this article failed the original whitelist and was not used in scoring, labels, or trading.'})
    train_division = load_split(directory, 'train', cycle, execution, prior)
    raw, prices, calendar, _, train_cut = train_division
    valid, status = label_pairs(raw, prices, calendar, train_cut, rules['V2_learned'], execution, training)
    old_rows, legacy_status = label_pairs(prior, prices, calendar, train_cut, rules['V2_learned'], execution, training)
    write_json(directory / 'training_label_status.json', [*status, *legacy_status])
    enrolled = {row['id'] for row in raw if row['sampled']}
    staged = [r for r in valid if r['news_id'] in enrolled]
    fresh_ids = {r['news_id'] for r in staged}
    mature = {r['news_id'] for r in valid}
    random_ids = proportional_random_pool([r for r in raw if r['id'] in mature], len(fresh_ids), cycle['seed'])
    combined = [*old_rows, *staged]
    if not staged:
        raise ValueError('No new mature independent training events')
    if len(random_ids) != len(fresh_ids) or any(parse_time(r['observed_until']) >= train_cut for r in staged):
        raise ValueError('Random control size or label time constraint failed')
    write_json(directory / 'training_rows.json', combined)
    write_json(directory / 'training_control_ids.json', sorted(random_ids))
    research = train_research(directory / 'research', combined, train_division, prior, old_model, cycle, execution, training)
    archive_usage([{'id': r['news_id'], 'code': r['code'], 'purpose': 'fit', 'split': 'train', 'label_status': 'mature',
                    'event_group': r['event_group'], 'features_version': research['V3']['feature_config']['version'],
                    'return_exposed': True} for r in staged], cycle['batch_id'], directory.name + '/research')
    val = load_split(directory, 'validation', cycle, execution)
    baselines = {v: account_result(val, v, old_model, cycle, execution, training) for v in BASELINES}
    common = {v: account_result(val, v, old_model, cycle, execution, training, common=True) for v in BASELINES}
    for v, result in baselines.items():
        write_json(directory / ('validation_%s.json' % v), result)
    incumbent = 'V2_old'
    metrics = {v: result['metrics'] for v, result in baselines.items()}
    models = {'V2_old': old_model}
    rounds = []
    (legacy_model, legacy_result), legacy_trials = grid_search(old_rows, val, 'legacy_control', old_model, cycle, execution, training)
    write_json(directory / 'legacy_control.json', {'model': legacy_model, 'metrics': legacy_result['metrics'], 'trials': legacy_trials})
    random_rows = old_rows + [r for r in valid if r['news_id'] in random_ids]
    (random_model, random_result), random_trials = grid_search(random_rows, val, 'random_control', old_model, cycle, execution, training)
    write_json(directory / 'random_control.json', {'model': random_model, 'metrics': random_result['metrics'], 'trials': random_trials})
    for hypothesis in cycle['rounds']:
        trial = hypothesis['id']
        (model, result), tested = grid_search(combined, val, trial, old_model, cycle, execution, training)
        metrics[trial], models[trial] = result['metrics'], model
        summary = {**hypothesis, 'compared_with': incumbent, 'model': model, 'metrics': metrics[trial],
                   'trials': tested, 'retained': improves(metrics[trial], metrics[incumbent], training),
                   'train_events': len({r['event_group'] for r in combined}), 'train_pairs': len(combined),
                   'audit': {'train_labels_precede_cutoff': True, 'account_cash_and_t_plus_one': True,
                             'validation_ends_before_holdout': True, 'code': digest(source_fingerprints())}}
        if summary['retained']:
            incumbent = trial
        summary['incumbent_after_round'] = incumbent
        write_json(directory / (trial + '.json'), summary)
        write_json(directory / ('validation_' + trial + '.json'), result)
        rounds.append({key: summary[key] for key in ('id', 'hypothesis', 'compared_with', 'retained', 'incumbent_after_round', 'metrics')})
        value = metrics[trial]['objective']
        print(trial, 'J', round(value, 8) if value is not None else 'unresolved', 'filled', metrics[trial]['filled_events'], 'retained', summary['retained'], flush=True)
        archive_usage([{'id': r['news_id'], 'code': r['code'], 'purpose': 'fit', 'split': 'train', 'label_status': 'mature',
                        'event_group': r['event_group'], 'features_version': cycle['version'], 'return_exposed': True}
                       for r in staged], cycle['batch_id'], directory.name + '/' + trial)
    validated_ids = {news_id for news_id, _ in val[1]}
    archive_usage([{'id': row['id'], 'event_group': row['event_group'], 'purpose': 'development_validation', 'split': 'validation',
                    'features_version': cycle['version'], 'return_exposed': row['id'] in validated_ids, 'label_status': 'account_evaluated'}
                   for row in val[0]], cycle['batch_id'], directory.name)
    champion = 'V2_final'
    metrics[champion] = metrics[incumbent]
    models[champion] = models[incumbent]
    # Every new fit remains replayable even when all deployment decisions are cash.
    research_results, _ = evaluate_research(val, research, cycle, execution, training)
    for name, result in research_results.items():
        write_json(directory / ('validation_' + name + '.json'), result)
        metrics[name] = result['metrics']
    models.update(research)
    decisions = {v: 'trade' if can_deploy(metrics[v], training) else 'cash' for v in (*BASELINES, champion)}
    decisions.update({name: 'research_only' for name in (*research, *(r['id'] for r in rounds))})
    new_data = {'initial_train_enrollment': len(enrolled), 'new_mature_events': len(fresh_ids), 'new_mature_pairs': len(staged),
                'legacy_train_events': len({r['event_group'] for r in old_rows}), 'legacy_train_pairs': len(old_rows),
                'below_threshold_mature_events': len({r['news_id'] for r in staged if r['pi'] < 1}),
                'mature_equal_count_control': len(random_ids), 'all_mature_training_events': len(mature),
                'pair_label_status': dict(Counter(r['status'] for r in status))}
    developed = {'champion': incumbent, 'models': models, 'rounds': rounds, 'validation': metrics,
                 'validation_common': {v: result['metrics'] for v, result in common.items()}, 'training_counts': new_data,
                 'legacy_only_same_execution_control': legacy_result['metrics'], 'stratified_random_control': random_result['metrics'],
                 'decisions': decisions, 'research_candidate': 'V3',
                 'source_files_sha256': source_fingerprints(), 'training_sha256': fingerprint(directory / 'training_rows.json'),
                 'python': sys.version, 'numpy': np.__version__, 'platform': platform.platform(),
                 'git_base': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=str(ROOT), text=True).strip(),
                 'finished_at': datetime.now(CHINA).isoformat()}
    write_json(directory / 'development.json', developed)
    return developed


def audit(directory, development):
    cycle, execution, training = settings()
    for split in ('train', 'validation'):
        _, upper = bounds(split, cycle, execution)
        path = directory / ('market_' + split + '.json')
        market = read_json(path)
        if parse_time(market['split_end_exclusive']) != upper:
            raise ValueError('Market access scope for ' + split + ' changed')
        for cache_name, expected in market['files_sha256'].items():
            cache = ROOT / cache_name
            if not cache.is_file() or fingerprint(cache) != expected:
                raise ValueError('Market provenance mismatch: ' + cache_name)
            if cache.parent.name not in ('minute5', 'daily'):
                continue
            cached = read_json(cache)
            if parse_time(cached['arguments']['end_date']) >= upper or any(parse_time(r['date']) >= upper for r in cached['rows']):
                raise PermissionError('Market cache contains prices beyond the development split')
    try:
        blocked = SplitMarketClient(parse_time(cycle['validation_end_exclusive']))
        blocked.cached('daily', 'guard-probe', 'query_history_k_data_plus', end_date=cycle['validation_end_exclusive'])
    except PermissionError:
        pass
    else:
        raise ValueError('Cross-partition request reached the price provider')
    finally:
        blocked.close()
    rows = read_json(directory / 'training_rows.json')
    if any(row['split'] != 'train' or parse_time(row.get('observed_until') or row.get('label_exit_at') or row['published_at']) >= parse_time(cycle['training_end_exclusive']) for row in rows):
        raise ValueError('Training rows include cross-boundary labels')
    if (directory / 'market_holdout.json').exists():
        raise PermissionError('Holdout price access already observed before freezing')
    if development['source_files_sha256'] != source_fingerprints() or development['training_sha256'] != fingerprint(directory / 'training_rows.json'):
        raise ValueError('Development code or input changed before freezing')
    for variant in development['decisions']:
        if variant == 'V2_final':
            continue
        account_audit(read_json(directory / ('validation_' + variant + '.json')))
    for suffix in ('', '_r2', '_r3'):
        if development['models']['V3' + suffix] != read_json(directory / 'research' / ('model' + suffix + '.json')):
            raise ValueError('The newly fitted research model changed before freeze')
    for row in development['rounds']:
        trial = read_json(directory / (row['id'] + '.json'))
        if len(trial['trials']) != len(training['ridge_alphas']) * len(training['selection_quantiles']):
            raise ValueError('Round did not complete the preregistered search grid')
    for name, expected in read_json(directory / 'registration.json')['inputs_sha256'].items():
        if fingerprint(ROOT / name) != expected:
            raise ValueError('Registered original input changed: ' + name)
    report = {'status': 'passed', 'checks': ['cash_fees_holdings_and_equity_reconciled', 'T+1', '144_natural_hours', 'nine_trials_per_round',
              'original_inputs_unchanged', 'new_holdout_prices_not_loaded_before_freeze', 'cross_split_market_query_denied',
              'no_cross_boundary_training_labels', 'development_sources_unchanged'],
              'isolation': 'procedural with guarded market loader; shared host, no independent OS permissions',
              'development_sha256': fingerprint(directory / 'development.json'), 'checked_at': datetime.now(CHINA).isoformat()}
    write_json(directory / 'audit.json', report)
    return report


def freeze(directory):
    if (directory / 'freeze.json').exists():
        return read_json(directory / 'freeze.json')
    dev = read_json(directory / 'development.json')
    verification = audit(directory, dev)
    state = {'development_sha256': verification['development_sha256'], 'source_sha256': dev['source_files_sha256'],
             'registration_sha256': fingerprint(directory / 'registration.json'), 'models': dev['models'], 'decisions': dev['decisions'],
             'champion': dev['champion'], 'audit': verification, 'frozen_at': datetime.now(CHINA).isoformat()}
    write_json(directory / 'freeze.json', state)
    return state


def evaluate(directory):
    directory = Path(directory)
    if (directory / 'result.json').exists():
        print('Existing frozen evaluation:', directory / 'result.json', flush=True)
        return read_json(directory / 'result.json')
    state = freeze(directory)
    if state['source_sha256'] != source_fingerprints() or state['development_sha256'] != fingerprint(directory / 'development.json') or state['registration_sha256'] != fingerprint(directory / 'registration.json'):
        raise ValueError('Changes after the freeze block evaluation')
    receipt = directory / 'holdout_access.json'
    access = {'started_at': datetime.now(CHINA).isoformat(), 'freeze_sha256': fingerprint(directory / 'freeze.json'), 'status': 'running'}
    if receipt.exists():
        previous = read_json(receipt)
        if previous['freeze_sha256'] != access['freeze_sha256'] or previous['status'] != 'running':
            raise PermissionError('Prior holdout release requires the same unfinished evaluation')
        access = previous
    write_json(receipt, access)
    cycle, execution, training = settings()
    division = load_split(directory, 'holdout', cycle, execution)
    models = state['models']
    variants = tuple(state['decisions'])
    if 'V3' in models:
        from .research_a import enrich_events
        division = (enrich_events(division[0]), *division[1:])
    candidate = {v: account_result(division, v, models.get(v), cycle, execution, training) for v in variants}
    common = {v: account_result(division, v, models.get(v), cycle, execution, training, common=True) for v in variants}
    cash = account_result(([], {}, *division[2:]), 'V1', None, cycle, execution, training)
    deployment = {v: candidate[v] if action == 'trade' else cash
                  for v, action in state['decisions'].items() if action != 'research_only'}
    for name, results in [('candidate', candidate), ('common_v2_rule', common), ('deployment', deployment)]:
        for variant, result in results.items():
            write_json(directory / ('holdout_%s_%s.json' % (name, variant)), result)
    pair_count, output_count = write_selected(directory, division, candidate, execution)
    detailed = {'candidate': {v: r['metrics'] for v, r in candidate.items()},
                'common_v2_rule': {v: r['metrics'] for v, r in common.items()},
                'deployment': {v: r['metrics'] for v, r in deployment.items()},
                'selected_unique_pairs': pair_count, 'selected_output_rows': output_count,
                'selected_unique_events': len({p['news_id'] for r in candidate.values() for p in r['selected']}),
                'frozen_deployment': state['decisions'], 'retrospective': True}
    dev = read_json(directory / 'development.json')
    training = {r['news_id']: r for r in read_json(directory / 'training_rows.json') if r['origin'] == 'incremental'}
    locations = read_json(directory / 'selection_train.json')
    write_csv(directory / '新增训练入选新闻.csv', [{'新闻名称': row['title'], '来源': row['source'], '原文': row['url'],
              '新闻出现时间': row['published_at'], '股票': ','.join(c['code'] for c in row['candidates']),
              '纳入概率': row['probability'], '抽样层': row['stratum']} for row in locations if row['id'] in training])
    write_summary(directory, read_json(directory / 'selection_summary.json'), dev, detailed)
    observed = {news_id for news_id, _ in division[1]}
    archive_usage([{'id': row['id'], 'event_group': row['event_group'], 'purpose': 'frozen_holdout_once', 'split': 'holdout',
                   'features_version': cycle['version'], 'return_exposed': row['id'] in observed, 'label_status': 'account_evaluated'}
                   for row in division[0]], cycle['batch_id'], directory.name)
    write_json(directory / 'result.json', detailed)
    write_json(receipt, {**access, 'status': 'complete', 'released_at': datetime.now(CHINA).isoformat(),
                         'result_sha256': fingerprint(directory / 'result.json')})
    print('completed retrospective holdout:', pair_count, 'selected stock pairs', flush=True)
    return detailed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('prepare', 'prefetch', 'develop', 'freeze', 'evaluate'))
    parser.add_argument('--output', default=str(ROOT / 'runs/20261211-incremental-cycle-01'))
    args = parser.parse_args()
    stages = {'prepare': prepare, 'prefetch': prefetch, 'develop': develop, 'freeze': freeze, 'evaluate': evaluate}
    stages[args.stage](Path(args.output))


if __name__ == '__main__':
    main()
