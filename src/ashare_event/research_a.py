"""Update the research model on each batch, independently of trading activation."""
from collections import defaultdict
from datetime import datetime
import platform
import subprocess

import numpy as np

from .common import CHINA, ROOT, digest, parse_time, read_json, write_csv, write_json
from .cycle_training import threshold_grid
from .incremental_data import screened_articles
from .strategy_a_v2 import disclosure_features, predict_candidate


def enrich_events(news, legacy_articles=None):
    """Attach features to the same candidate stocks used by the original experiment."""
    legacy_articles = legacy_articles or {}
    articles = dict(legacy_articles)
    references = [n for n in news if n['id'] not in legacy_articles]
    if references:
        articles.update({r['id']: r for r in screened_articles(references)})
    enriched = []
    for event in news:
        article = articles[event['id']]
        if not article['historical_text_safe'] or article['published_at'] != event['published_at']:
            raise ValueError('Unsafe article revision or mismatched publication time')
        candidates = []
        for c in event['candidates']:
            updated = {**c['features'], **disclosure_features(article, c)}
            candidates.append({**c, 'features': updated})
        enriched.append({**event, 'candidates': candidates})
    return enriched


def ready_rows(rows, cutoff):
    """Withhold whole events when even one stock label is unresolved at cutoff."""
    blocked = {r['event_group'] for r in rows if r.get('status') != 'mature' or r.get('split') != 'train' or
               not r.get('observed_until') or
               parse_time(r['observed_until']) >= cutoff or parse_time(r['published_at']) >= cutoff}
    return [r for r in rows if r['event_group'] not in blocked]


def model_grid(rows, config, training, variant='r1'):
    models = threshold_grid(rows, list(config['factors']), training, variant)
    return {(m['alpha'], m['selection_quantile']): m for m in models}


def walk_forward(rows, division, starts, config, cycle, execution, training, variant='r1'):
    from .incremental_cycle import account_result

    events, prices, calendar, lower, upper = division
    boundaries = [parse_time(value) for value in starts] + [upper]
    if boundaries != sorted(set(boundaries)) or boundaries[0] <= lower:
        raise ValueError('Forward validation periods must lie within training')
    assignments, folds, predicted = defaultdict(dict), [], []
    for start, end in zip(boundaries, boundaries[1:]):
        train = ready_rows(rows, start)
        future = [e for e in events if start <= parse_time(e['published_at']) < end]
        if not train or not future:
            raise ValueError('Empty temporal fold')
        if {r['event_group'] for r in train} & {e['event_group'] for e in future}:
            raise ValueError('An event cannot appear in both parts of a fold')
        fits = model_grid(train, config, training, variant)
        for key, model in fits.items():
            assignments[key].update({e['id']: model for e in future})
        predicted.extend(future)
        folds.append({'start': start.isoformat(), 'end_exclusive': end.isoformat(),
                      'last_label': max(r['observed_until'] for r in train),
                      'fit_events': len({r['event_group'] for r in train}), 'fit_pairs': len(train),
                      'prediction_ids': [e['id'] for e in future]})
    # One account across all prediction blocks so boundary dates never liquidate positions.
    forward = (predicted, prices, calendar, boundaries[0], upper)
    trials, best = [], None
    for (alpha, quantile), by_event in assignments.items():
        result = account_result(forward, 'research', None, cycle, execution, training, fold_models=by_event)
        m = result['metrics']
        complete = m['objective'] is not None and not (m['missing_signal_pairs'] or m['partial_signal_pairs'])
        enough = m['filled_events'] >= training['minimum_validation_filled_events']
        trial = {'alpha': alpha, 'quantile': quantile, 'metrics': m, 'sufficient_coverage': complete and enough}
        trials.append(trial)
        if not complete:
            continue
        key = (enough, m['objective'], -m['severe_loss_trades'] - m['severe_open_losses'],
               m['max_drawdown'], alpha, quantile)
        if best is None or key > best[0]:
            best = key, trial, result
    if best is None:
        raise ValueError('No forward account has complete prices and marks')
    return {'variant': variant, 'folds': folds, 'trials': trials, 'chosen': best[1]}, best[2]


def factor_checks(rows, division, cfg, expanded, cycle, execution, training, chosen, full):
    """Diagnostic only. Keep the chosen penalty and quantile fixed, refit each fold."""
    fixed = {**training, 'ridge_alphas': [chosen['alpha']], 'selection_quantiles': [chosen['quantile']]}
    results = {}
    def record(name, replay):
        signals = lambda r: {(pair['news_id'], pair['code']) for pair in r['selected']}
        results[name] = {'metrics': replay['metrics'], 'selected': replay['selected'],
                         'different_signals': len(signals(replay) ^ signals(full))}
    record('完整 V3', full)
    extra = list(cfg['extra_factors'])
    for label, remove in [('保留原有因子', extra)] + [('去掉 ' + key, [key]) for key in extra]:
        features = {k: v for k, v in expanded['factors'].items() if k not in remove}
        _, replay = walk_forward(rows, division, cfg['forward_starts'], {'factors': features}, cycle, execution, fixed)
        record(label, replay)
    return results


def train_research(directory, rows, train_division, legacy_events, prior, cycle, execution, training):
    """Select the model solely from chronological forecasts inside the training block."""
    cfg = read_json(ROOT / 'configs/strategy_a_v3.json')
    base = prior['feature_config']
    expanded = {**base, 'version': cfg['version'], 'factors': {**base['factors'], **cfg['extra_factors']}}
    if len(ready_rows(rows, train_division[4])) != len(rows):
        raise ValueError('All final labels must have matured before the development block')
    legacy_ids = {event['id'] for event in legacy_events}
    legacy = {r['id']: r for r in read_json(ROOT / cycle['legacy_run'] / 'selected_news.json') if r['id'] in legacy_ids}
    events = enrich_events([*train_division[0], *legacy_events], legacy)
    events.sort(key=lambda e: (e['published_at'], e['id']))
    features = {(e['id'], c['code']): c['features'] for e in events for c in e['candidates']}
    enriched = [{**r, 'features': features[(r['news_id'], r['code'])]} for r in rows]
    if any(r['features'][name] != original['features'][name]
           for r, original in zip(enriched, rows) for name in base['factors']):
        raise ValueError('Feature expansion must preserve all baseline factors')
    source = (events, *train_division[1:])
    directory.mkdir(parents=True, exist_ok=True)
    models = {}
    def refit(name, sample, feature_config, selected, variant):
        fixed = {**training, 'ridge_alphas': [selected['alpha']], 'selection_quantiles': [selected['quantile']]}
        model = model_grid(sample, feature_config, fixed, variant)[selected['alpha'], selected['quantile']]
        models[name] = {**model, 'feature_config': feature_config, 'version': cfg['version'] + '/' + name,
                        'training_events': len({r['event_group'] for r in sample}), 'training_pairs': len(sample),
                        'train_until_exclusive': train_division[4].isoformat(), 'input_hash': digest(sample),
                        'purpose': 'research', 'decision': 'research_only'}
    # R1 is the primary specification. R2 and R3 test sensitivity to the sampling weights.
    for variant in ('r1', 'r2', 'r3'):
        suffix = '' if variant == 'r1' else '_' + variant
        search, forward = walk_forward(enriched, source, cfg['forward_starts'], expanded, cycle, execution, training, variant)
        chosen = search['chosen']
        if variant == 'r1':
            refit('legacy_refit', [r for r in enriched if r['origin'] == 'legacy'], base, chosen, 'r1')
            refit('pooled_refit', enriched, base, chosen, 'r1')
            checks = factor_checks(enriched, source, cfg, expanded, cycle, execution, training, chosen, forward)
            write_json(directory / 'factor_checks.json', checks)
        name = 'V3' + suffix
        refit(name, enriched, expanded, chosen, variant)
        write_json(directory / ('forward_search' + suffix + '.json'), search)
        write_json(directory / ('forward_account' + suffix + '.json'), forward)
        path = directory / ('model' + suffix + '.json')
        write_json(path, models[name])
        loaded = read_json(path)
        if any(predict_candidate(r, loaded) != predict_candidate(r, models[name]) for r in enriched):
            raise ValueError('Reload changed research scores')
    write_json(directory / 'controls.json', {name: models[name] for name in ('legacy_refit', 'pooled_refit')})
    write_json(directory / 'training_features.json', enriched)
    return models


def parameter_rows(models, training_rows):
    final = models['V3']
    result = []
    for i, name in enumerate(final['features']):
        row = {'因子': name, '含义': final['feature_config']['factors'][name],
               '训练非零对数': sum(r['features'][name] != 0 for r in training_rows)}
        for key, model in models.items():
            # Express each coefficient at one V3 standard deviation for comparability.
            if name in model['features']:
                j = model['features'].index(name)
                row[key] = model['weights'][j] * final['scale'][i] / model['scale'][j]
            else:
                row[key] = None
        result.append(row)
    return result


def compare_decisions(events, models, results, split):
    selected = {key: {(p['news_id'], p['code']) for p in result['selected']} for key, result in results.items()}
    trades = {key: {(p['news_id'], p['code']): p for p in result['trades']} for key, result in results.items()}
    rows = []
    for event in events:
        for c in event['candidates']:
            key = event['id'], c['code']
            row = {'期间': split, '新闻': event['title'], '时间': event['published_at'], '链接': event['url'],
                   '股票': c['name'], '代码': c['code'], '语义通过': c['eligible']}
            for name, model in models.items():
                row[name + '预测效用'] = predict_candidate(c, model)
                row[name + '入选'] = key in selected[name]
                trade = trades[name].get(key)
                row[name + '净盈亏元'] = trade['net_profit'] if trade else None
            rows.append(row)
    return rows


def evaluate_research(division, models, cycle, execution, training):
    from .incremental_cycle import account_result

    enriched = (enrich_events(division[0]), *division[1:])
    return {name: account_result(enriched, name, model, cycle, execution, training)
            for name, model in models.items()}, enriched


def replay_research(source, output):
    """Revisit a completed batch in a different directory, never changing the original evaluation."""
    from .incremental_cycle import (can_deploy, fingerprint, legacy_signals, load_split, source_fingerprints)

    registration = read_json(source / 'registration.json')
    cycle, execution, training = (registration[k] for k in ('settings', 'execution', 'training'))
    receipt = read_json(source / 'holdout_access.json')
    if (receipt['status'] != 'complete' or receipt['freeze_sha256'] != fingerprint(source / 'freeze.json')
            or receipt['result_sha256'] != fingerprint(source / 'result.json')):
        raise PermissionError('Only completed, verified historical runs can be replayed')
    frozen = read_json(source / 'freeze.json')
    if frozen['registration_sha256'] != fingerprint(source / 'registration.json'):
        raise ValueError('Registration archive changed')
    if frozen['development_sha256'] != fingerprint(source / 'development.json'):
        raise ValueError('Development archive changed')
    original = read_json(source / 'development.json')
    if original['training_sha256'] != fingerprint(source / 'training_rows.json'):
        raise ValueError('Training file changed')
    for relative, expected in registration['inputs_sha256'].items():
        if fingerprint(ROOT / relative) != expected:
            raise ValueError('Training source changed: ' + relative)
    if source.resolve() == output.resolve() or source.resolve() in output.resolve().parents:
        raise ValueError('Save research replay outside the frozen experiment')
    output.mkdir(parents=True, exist_ok=False)
    manifest = {'status': 'running', 'started_at': datetime.now(CHINA).isoformat(), 'source': source.name,
                'source_receipt': receipt, 'study': 'retrospective on previously exposed periods; no deployment change',
                'python': platform.python_version(), 'numpy': np.__version__, 'device': 'CPU', 'network_calls': 0,
                'source_files': source_fingerprints(), 'source_git': subprocess.check_output(
                    ['git', 'rev-parse', 'HEAD'], cwd=str(ROOT), text=True).strip(),
                'source_dirty': bool(subprocess.check_output(['git', 'status', '--porcelain'], cwd=str(ROOT), text=True).strip()),
                'selection': 'three expanding training windows, pooled account J, five fills for coverage; same alpha and quantile for controls',
                'settings': read_json(ROOT / 'configs/strategy_a_v3.json')}
    write_json(output / 'manifest.json', manifest)
    try:
        prior = frozen['models']['V2_old']
        old_events = legacy_signals(ROOT / cycle['legacy_model_run'], cycle)
        division = load_split(source, 'train', cycle, execution, old_events, replay=True)
        rows = read_json(source / 'training_rows.json')
        trained = train_research(output, rows, division, old_events, prior, cycle, execution, training)
        models = {'V2_old': prior, **{name: read_json(source / (name + '.json'))['model'] for name in ('r1', 'r2', 'r3')}, **trained}
        manifest.update(fit_finished_at=datetime.now(CHINA).isoformat(), research_model_sha256=fingerprint(output / 'model.json'),
                        models={name: digest(model) for name, model in models.items()})
        write_json(output / 'manifest.json', manifest)
        write_csv(output / '参数对照.csv', parameter_rows(models, read_json(output / 'training_features.json')))
        comparisons, metrics = [], {}
        for split, label in [('validation', '开发验证'), ('holdout', '已查看留出期回放')]:
            original_division = load_split(source, split, cycle, execution, replay=True)
            results, enriched = evaluate_research(original_division, models, cycle, execution, training)
            comparisons.extend(compare_decisions(enriched[0], models, results, label))
            metrics[split] = {key: result['metrics'] for key, result in results.items()}
            for name, result in results.items():
                if name == 'V2_old' or (split == 'validation' and name in ('r1', 'r2', 'r3')):
                    prefix = 'validation_' if split == 'validation' else 'holdout_candidate_'
                    archived = read_json(source / (prefix + name + '.json'))
                    if result['selected'] != archived['selected'] or result['trades'] != archived['trades']:
                        raise ValueError('Reference decisions or trades failed to reproduce: ' + name)
                write_json(output / (split + '_' + name + '.json'), result)
        write_csv(output / '新闻与交易变化.csv', comparisons)
        write_json(output / 'metrics.json', metrics)
        manifest.update(status='complete', validation_passes_original_gate=can_deploy(metrics['validation']['V3'], training),
                        completed_at=datetime.now(CHINA).isoformat(), reload_verified=True, baseline_trades_verified=True)
        write_research_report(output, models, comparisons, metrics, training)
    except Exception as exc:
        manifest.update(status='failed', error=str(exc))
        raise
    finally:
        write_json(output / 'manifest.json', manifest)
    return output


def write_research_report(output, models, comparisons, metrics, training):
    names = {'V2_old': '旧 V2', 'r1': '原补样等权', 'r2': '原概率加权', 'r3': '原稳定性收缩',
             'legacy_refit': '旧样本重拟合', 'pooled_refit': '新旧样本重拟合', 'V3': 'V3 等权',
             'V3_r2': 'V3 概率加权', 'V3_r3': 'V3 稳定性收缩'}
    model = models['V3']
    validation = [r for r in comparisons if r['期间'] == '开发验证' and r['语义通过']]
    search = read_json(output / 'forward_search.json')
    forward = search['chosen']['metrics']
    eligible = sum(r['sufficient_coverage'] for r in search['trials'])
    positive = sum(r['sufficient_coverage'] and r['metrics']['objective'] > 0 for r in search['trials'])
    original = ('r1', 'r2', 'r3')
    same = all(row[name + '入选'] for row in validation for name in original)
    lines = ['# 策略 A · 新参数与交易变化', '',
             '本次研究版以 %d 个事件、%d 个新闻—股票对拟合 %d 项因子。增加公告渠道、投资者互动披露和周末发布三个指标。'
             % (model['training_events'], model['training_pairs'], len(model['features'])), '',
             '开发验证中有 %d 个组合通过语义筛选，最低成交要求为 %d 个事件。%s'
             % (len(validation), training['minimum_validation_filled_events'], '原三轮都选中了全部组合。' if validation and same else ''), '',
             'V3 将选参移入训练期。每个时间段只用此前已完成的标签拟合，将各段预测接入同一账户，再按日净收益和最差 20%% 交易日的损失选择参数。选中岭回归惩罚系数 α=%g，训练分位=%g，预测效用门槛=%.9f。'
             % (model['alpha'], model['selection_quantile'], model['threshold']), '',
             '训练期滚动选参有 %d 组达到覆盖要求，其中 %d 组风险目标为正。选中组合成交 %d 笔，净收益 %+.3f%%，严重亏损 %d 笔。早期入选样本带有原全窗口排序的选择偏差。'
             % (eligible, positive, forward['filled_trades'], 100 * forward['total_return'], forward['severe_loss_trades']), '',
             '## 三轮重新训练', '',
             '等权为主模型，另外两轮检验结果对样本权重的敏感程度。三轮分别在训练期滚动选参。', '',
             '| 拟合方式 | α | 分位 | 最终效用门槛 | 训练期滚动成交 | 滚动净收益率 | 严重亏损笔数 |',
             '|---|---:|---:|---:|---:|---:|---:|']
    for suffix in ('', '_r2', '_r3'):
        key = 'V3' + suffix
        fit = models[key]
        m = read_json(output / ('forward_search' + suffix + '.json'))['chosen']['metrics']
        lines.append('| %s | %g | %g | %.9f | %d | %+.3f%% | %d |' % (names[key], fit['alpha'],
                     fit['selection_quantile'], fit['threshold'], m['filled_trades'], 100 * m['total_return'],
                     m['severe_loss_trades']))
    lines += ['', '## 新因子有没有改变选股', '',
             '固定 V3 选出的惩罚系数和分位，在同一训练期内逐次去掉因子并重新拟合。信号变化数按新增和移除的新闻—股票对合计。此表仅作诊断。', '',
             '| 训练期滚动回放 | 相对完整 V3 的信号变化数 | 成交笔数 | 净收益率 | 严重亏损笔数 |',
             '|---|---:|---:|---:|---:|']
    for name, row in read_json(output / 'factor_checks.json').items():
        m = row['metrics']
        lines.append('| %s | %d | %d | %+.3f%% | %d |' % (name, row['different_signals'],
                     m['filled_trades'], 100 * m['total_return'], m['severe_loss_trades']))
    lines += ['', '## 十万元账户回放', '',
             '| 版本 | 开发验证成交笔数 | 开发验证扣费净盈亏（元） | 已查看留出期成交笔数 | 已查看留出期扣费净盈亏（元） |',
             '|---|---:|---:|---:|---:|']
    for name in models:
        v, h = (metrics[s][name] for s in ('validation', 'holdout'))
        lines.append('| %s | %d | %+.2f | %d | %+.2f |' %
                     (names[name], v['filled_trades'], v['ending_equity'] - v['initial_cash'],
                      h['filled_trades'], h['ending_equity'] - h['initial_cash']))
    lines += ['', '旧样本重拟合、新旧样本重拟合、V3 等权三组固定相同的 α 和分位。先看加入新样本的变化，再看加入三个因子的变化。分位对应的绝对门槛随训练分数重算。', '',
              '## 开发验证逐笔核对', '', '| 股票 | 旧 V2 | 原第一轮 | V3 | V3 预测效用 |',
              '|---|---:|---:|---:|---:|']
    for row in validation:
        values = []
        for name in ('V2_old', 'r1', 'V3'):
            profit = row[name + '净盈亏元']
            values.append('%+.2f 元' % profit if profit is not None else ('未平仓或未成交' if row[name + '入选'] else '未选'))
        lines.append('| %s | %s | %s | %s | %.9f |' % (row['股票'], *values, row['V3预测效用']))
    lines.append('')
    for split in ('开发验证', '已查看留出期回放'):
        candidates = [r for r in comparisons if r['期间'] == split and r['语义通过']]
        if candidates and not any(r['V3入选'] for r in candidates):
            top = max(candidates, key=lambda r: r['V3预测效用'])
            lines.append('%s通过语义筛选的 %d 对中，最高分为%s的 %.9f，低于门槛 %.9f。V3 没有发出买入信号。' %
                         (split, len(candidates), top['股票'], top['V3预测效用'], model['threshold']))
            lines.append('')
    lines += ['此前已查看这两个历史时间段。以上用于比较新旧参数的决策差异，不能作为新的独立测试。V3 为研究模型，原冻结账户的决定单独保留。',
              '', '各版系数按 V3 的一个训练标准差折算。公告和互动渠道依赖新闻正文措辞，周末指标仅根据发布时间计算。详见 [参数对照](参数对照.csv) 和 [逐条结果](新闻与交易变化.csv)。', '']
    (output / '研究结果.md').write_text('\n'.join(lines), encoding='utf-8')
