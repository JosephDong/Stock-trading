"""Separate price acquisition, training, model lock and retrospective evaluation."""
import argparse
from collections import Counter
from datetime import datetime
import platform
import subprocess
import time

import numpy as np

from .common import CHINA, ROOT, parse_time, read_json, write_csv, write_json
from .incremental_cycle import fingerprint, source_fingerprints
from .incremental_data import archive_usage
from .strategy_a_v2 import predict_candidate
from .v4_data import CFG, POOL, EXTRA, RUN, V3, partition, prefetch
from .v4_model import evaluate, final_fit, inputs, labels_for, rank, rolling, safe


def time_now():
    return datetime.now(CHINA).isoformat()


def inputs_hash():
    return {'settings': fingerprint(CFG), 'news': fingerprint(POOL/'news.jsonl'),
            'extra': fingerprint(EXTRA/'news.jsonl'), 'extra_manifest': fingerprint(EXTRA/'manifest.json'),
            'pool': fingerprint(POOL/'manifest.json'), 'prior': fingerprint(V3),
            'relations': fingerprint(ROOT/'runs/20261210-215347/relations_snapshot.json'),
            'sources': source_fingerprints()}


def register(output):
    if any((output / name).exists() for name in ('freeze.json','market_holdout.json','market_forward.json')):
        raise PermissionError('Development already closed')
    path = output / 'plan.json'
    plan = {'inputs': inputs_hash(), 'settings': read_json(CFG),
            'baseline': 'frozen V3 coefficients, current point-in-time issuer pool, common interval fills',
            'search': 'per family choose delay, alpha and quantile on expanding forecasts in train only',
            'primary': 'choose one family by risk_value on validation after data coverage and minimum fills',
            'risk_value': 'account net return - severe trade loss amount / initial balance - 0.25 * |max drawdown|',
            'test': 'previously unscreened historical articles, same time regime as earlier research',
            'controls': 'fixed full-model alpha, quantile and delay for sample and feature comparisons; identical full-model signals for timing',
            'activation': 'retain earlier daily J gate and require positive base and stressed risk on validation',
            'status': 'historical simulation only'}
    if path.exists():
        if read_json(path)['plan'] != plan:
            raise ValueError('The registered inputs changed')
    else:
        write_json(path, {'plan': plan, 'time': time_now()})


def log_usage(output, rows, purpose, split):
    archive_usage([{'news_id': str(r['id']), 'event_group': r['event_group'], 'split': split,
                    'code': c['code'], 'return_exposed': True, 'purpose': purpose, 'features_version': 'v4'}
                   for r in rows for c in r['candidates']], EXTRA.name if split == 'forward' else POOL.name, output.name)


def train(output):
    register(output)
    if (output / 'trained.json').exists():
        raise PermissionError('This development fit has already finished')
    settings = inputs()
    cfg = settings[0]
    division = partition('train', output)
    articles = division[0]
    log_usage(output, articles, 'training_pool', 'train')
    winners, summaries = {}, {}
    for delay in cfg['entry_minutes']:
        path = output / ('fit_%d.json' % delay)
        if path.exists():
            record = read_json(path)
            if (record['plan'] != fingerprint(output/'plan.json') or
                    record['market'] != fingerprint(output/'market_train.json') or
                    record['labels'] != fingerprint(output/('labels_%d.json'%delay))):
                raise ValueError('Saved development data changed')
        else:
            mature, status = labels_for(division, delay, settings)
            if not mature or any(parse_time(r['observed_until']) >= division[4] for r in mature):
                raise ValueError('Missing or cross-boundary training labels')
            write_json(output / ('labels_%d.json' % delay), status)
            periods, trials, best = rolling(division, mature, delay, settings)
            models = {}
            for family, (_, choice, replay) in best.items():
                model = final_fit(mature, choice, settings)
                file = output / ('model_%s_%d.json' % (family, delay))
                write_json(file, model)
                restored = read_json(file)
                if any(predict_candidate(r, restored) != predict_candidate(r, model) for r in mature):
                    raise ValueError('Model round-trip mismatch')
                write_json(output / ('rolling_%s_%d.json' % (family, delay)), replay)
                models[family] = {'choice': choice, 'model': model}
            record = {'models': models, 'periods': periods, 'trials': trials, 'training_pairs': len(mature),
                      'plan': fingerprint(output/'plan.json'), 'market': fingerprint(output/'market_train.json'),
                      'labels': fingerprint(output/('labels_%d.json'%delay)),
                      'training_events': len({r['event_group'] for r in mature}),
                      'status': dict(Counter(r['status'] for r in status)), 'reload_verified': True}
            write_json(path, record)
        summaries[str(delay)] = {k:record[k] for k in ('training_events','training_pairs','status')}
        for family, item in record['models'].items():
            priority = rank(item['choice']['metrics'], cfg['min_training_fills']) + (delay,)
            if family not in winners or priority > winners[family][0]:
                winners[family] = priority, item
        print('delay',delay,summaries[str(delay)],flush=True)
    write_json(output / 'trained.json', {'models': {k:v[1] for k,v in winners.items()}, 'counts': summaries,
               'labels': {p.name:fingerprint(p) for p in output.glob('labels_*.json')},
               'input_hash': fingerprint(output / 'plan.json'), 'market': fingerprint(output/'market_train.json'),
               'completed': time_now()})


def models_with_controls(trained, cfg, output):
    delay = cfg['baseline_entry_minutes']
    models = {name: {'mode': 'fitted', 'model': item['model'], 'delay': item['choice']['delay']}
              for name, item in trained['models'].items()}
    models.update({'old': {'mode': 'old', 'model': read_json(V3), 'delay': delay},
                   'matched': {'mode': 'fitted', 'model': read_json(V3), 'delay': delay},
                   'expert': {'mode': 'expert', 'model': None, 'delay': delay},
                   'all': {'mode': 'all', 'model': None, 'delay': delay}})
    choice = trained['models']['full']['choice']
    delay = choice['delay']
    rows = [r for r in read_json(output / ('labels_%d.json' % delay)) if r['complete_event']]
    used = {r['id'] for r in read_json(output/'market_train.json')['selection'] if r['prior_status']=='used'}
    for name, family, sample in [('prior_only','refit',[r for r in rows if r['news_id'] in used]),
                                 ('same_refit','refit',rows), ('same_news','news',rows)]:
        model = final_fit(sample, {**choice,'family':family}, inputs())
        models[name] = {'mode': 'fitted', 'model': model, 'delay': delay}
    for minutes in cfg['entry_minutes']:
        models['delay_%d'%minutes] = {**models['full'], 'delay': minutes}
    return models


def run_accounts(split, output, suite, settings):
    division = partition(split, output)
    rows = division[0]
    if any(r['prior_status'] != 'unseen' for r in rows):
        raise ValueError('Previously screened event in evaluation')
    log_usage(output, rows, 'historical_replay', split)
    metrics = {}
    decisions = {}
    for e in rows:
        for c in e['candidates']:
            decisions[e['id'],c['code']] = {'日期': e['published_at'], '新闻': e['title'], '来源': e['url'],
                '股票': c['name'], '代码': c['code'], '原规则通过': c['v3_eligible'], '新规则通过': c['eligible'],
                '最后输入行情日': c['last_input_day']}
    for name, info in suite.items():
        for stress in (False, True):
            key = name + ('_stress' if stress else '')
            account = evaluate(division, info['model'], info['mode'], info['delay'], settings, stress)
            write_json(output / (split + '_' + key + '.json'), account)
            metrics[key] = account['metrics']
            if stress:
                continue
            signals = set(account['selected'])
            trades = {(t['news_id'],t['code']): t for t in account['trades']}
            for score in account['scores']:
                pair = score['id'], score['code']
                decisions[pair].update({name+'分数': score['score'], name+'入选': pair in signals,
                                        name+'净盈亏': trades.get(pair,{}).get('net_profit')})
    write_csv(output / (split + '_逐条评分.csv'), list(decisions.values()))
    return metrics


def freeze(output):
    register(output)
    settings = inputs()
    cfg = settings[0]
    trained = read_json(output / 'trained.json')
    if (trained['input_hash'] != fingerprint(output / 'plan.json') or any(
            fingerprint(output/file) != expected for file, expected in trained['labels'].items()) or
            trained['market'] != fingerprint(output / 'market_train.json')):
        raise ValueError('Training inputs changed')
    suite = models_with_controls(trained, cfg, output)
    metrics = run_accounts('validation', output, suite, settings)
    def priority(name):
        adequate = safe(trained['models'][name]['choice']['metrics'], cfg['min_training_fills'])
        covered = safe(metrics[name], cfg['min_validation_fills'])
        return (adequate and covered, *rank(metrics[name], cfg['min_validation_fills']), metrics[name+'_stress']['risk_value'])
    key = max(trained['models'], key=priority)
    base, stressed = metrics[key], metrics[key+'_stress']
    allow = bool(priority(key)[0] and safe(base, cfg['min_validation_fills']) and
                 safe(stressed, cfg['min_validation_fills']) and base['objective'] is not None and
                 base['objective'] > 0 and base['risk_value'] > 0 and stressed['risk_value'] > 0)
    state = {'time': time_now(), 'primary': key, 'suite': suite, 'metrics': metrics,
             'action': 'simulate' if allow else 'cash', 'inputs': inputs_hash(),
             'files': {f:fingerprint(output/f) for f in ('plan.json','market_train.json','trained.json','market_validation.json')}}
    write_json(output / 'model.json', suite[key]['model'])
    write_json(output / 'freeze.json', state)
    print('fixed primary', key, 'action', state['action'], flush=True)


def verify(output):
    state = read_json(output/'freeze.json')
    if (inputs_hash() != state['inputs'] or
            any(fingerprint(output/f) != h for f,h in state['files'].items()) or
            read_json(output/'model.json') != state['suite'][state['primary']]['model']):
        raise PermissionError('The frozen experiment changed')
    return state


def test(output, period='holdout'):
    state = verify(output)
    prefix = {'holdout':'test', 'forward':'forward'}[period]
    path = output / (prefix + '_access.json')
    result = output / (prefix + '_metrics.json')
    key = fingerprint(output/'freeze.json')
    if path.exists():
        receipt = read_json(path)
        if receipt['freeze'] != key:
            raise PermissionError('Test already opened for another model')
        if receipt['status'] == 'complete':
            if (fingerprint(result) != receipt['metrics_sha256'] or
                    fingerprint(output/('market_'+period+'.json')) != receipt['market_sha256']):
                raise ValueError('Results changed')
            return
    else:
        write_json(path, {'freeze': key, 'status': 'running', 'started': time_now()})
    prefetch(period, EXTRA if period == 'forward' else POOL, output)
    verify(output)
    metrics = run_accounts(period, output, state['suite'], inputs())
    write_json(result, metrics)
    write_json(path, {**read_json(path), 'status': 'complete', 'end': time_now(),
                     'market_sha256': fingerprint(output/('market_'+period+'.json')),
                     'metrics_sha256': fingerprint(result)})
    print('test complete', state['primary'], metrics[state['primary']]['filled_trades'], flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=('collect','pool','extra','cache-train','cache-validation',
                                         'train','freeze','test','forward','report'))
    stage = parser.parse_args().stage
    if stage == 'collect':
        from .v4_collect import collect
        collect()
        return
    if stage == 'pool':
        from .v4_news import build_batch, load_news
        print(len(load_news(POOL)) if POOL.exists() else build_batch()['retained'])
        return
    if stage == 'extra':
        from .v4_forward import prepare
        print(prepare())
        return
    if stage.startswith('cache-'):
        prefetch(stage.split('-')[1])
        return
    if stage == 'report':
        from .v4_report import report
        report(RUN)
        return
    start = time.monotonic()
    history = RUN / 'history.json'
    events = read_json(history) if history.exists() else []
    events.append({'stage': stage, 'started': time_now(), 'python': platform.python_version(), 'numpy': np.__version__,
                   'device': 'cpu', 'status': 'running', 'git': subprocess.check_output(
                       ['git','rev-parse','HEAD'], cwd=str(ROOT), text=True).strip(),
                   'dirty': bool(subprocess.check_output(['git','status','--porcelain'], cwd=str(ROOT)).strip())})
    write_json(history, events)
    try:
        {'train':train, 'freeze':freeze, 'test':test, 'forward':lambda out:test(out,'forward')}[stage](RUN)
        events[-1]['status'] = 'complete'
    except Exception as exc:
        events[-1].update(status='failed', error=str(exc))
        raise
    finally:
        events[-1].update(finished=time_now(), elapsed_seconds=time.monotonic()-start)
        write_json(history, events)


if __name__ == '__main__':
    main()
