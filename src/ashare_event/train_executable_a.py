"""Retrain V2 factors from executable, fixed-rule net P&L and severe losses."""
from __future__ import annotations

import contextlib
import hashlib
import platform
import statistics
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

from .backtest import simulate
from .common import CHINA, ROOT, digest, parse_time, read_json, write_csv, write_json
from .labels import build_samples
from .short_windows import OfflineMarketClient, VARIANTS, evaluate_rule, variant_samples
from .strategy_a_v2 import apply_model, predict_candidate
from .train_strategy_a import fit_ridge, bootstrap_weights


NAMES = {'V1': 'V1', 'V2_expert': 'V2专家', 'V2_learned': 'V2短期重训'}


def frozen_rules(config):
    rules = {}
    for variant, values in config['rules'].items():
        rule = {**values, 'holding_hours': config['holding_hours'],
                'entry_signal_hours': config['entry_signal_hours'],
                'exit_before_closed_deadline': config['exit_before_closed_deadline']}
        rule['id'] = digest(rule)[:12]
        rules[variant] = rule
    return rules


def executable_target(trade, config):
    if trade['net_return'] is None:
        raise ValueError('Cannot train on an unresolved exit')
    net = trade['net_return']
    threshold = config['severe_loss_threshold']
    realized_excess = max(0.0, -net - threshold)
    adverse_excess = max(0.0, -trade.get('max_adverse_return', 0.0) - threshold)
    utility = net - config['realized_excess_loss_penalty'] * realized_excess - config['adverse_excess_loss_penalty'] * adverse_excess
    return {'target': utility, 'net_return_label': net, 'realized_excess_loss': realized_excess,
            'adverse_excess_loss': adverse_excess, 'label_status': trade['status']}


def label_rows(samples, rows, rule, execution, config):
    lookup = {(r['news_id'], r['code']): r for r in rows}
    output, trades = [], []
    for sample in samples:
        # Potential action on this pair uses a full single-stock event budget. Validation
        # and final comparison reallocate and resimulate after the actual A selections.
        singleton = {**sample, 'news': {**sample['news'], 'candidates': [sample['candidate']]}}
        trade = simulate(singleton, rule, execution)
        features = lookup[(sample['news']['id'], sample['candidate']['code'])]
        label = executable_target(trade, config)
        output.append({**features, 'previous_price_response_target': features['target'], **label,
                       'label_entry_at': trade.get('entry_at'), 'label_exit_at': trade.get('exit_at'),
                       'label_max_adverse_return': trade.get('max_adverse_return', 0.0),
                       'label_rule_id': rule['id'], 'label_budget': execution['event_capital']})
        trades.append({**trade, 'label_role': 'single_stock_potential_action'})
    return output, trades


def masks_for(rows, model):
    return {(r['news_id'], r['code']): {'V1': True,
            'V2_expert': bool(r['eligible'] and r['expert_score'] >= 60),
            'V2_learned': bool(r['eligible'] and predict_candidate(r, model) >= model['threshold'])}
            for r in rows}


def add_risk_details(result, threshold):
    trades, events = result['trades'], result['events']
    m = result['metrics']
    realized = [e for e in events if e['net_return'] is not None]
    m.update(severe_loss_events=sum(e['net_return'] <= -threshold for e in realized),
             severe_loss_rate=sum(e['net_return'] <= -threshold for e in realized) / len(realized) if realized else None,
             worst_held_adverse_return=min([t.get('max_adverse_return', 0.0) for t in trades] or [0.0]),
             delayed_over_144h_trades=sum(t.get('exit_delayed_beyond_holding_limit', False) for t in trades),
             blocked_sell_trades=sum(t.get('blocked_sell_observations', 0) > 0 for t in trades),
             max_holding_hours=max([t.get('holding_hours', 0.0) for t in trades] or [0.0]))
    return result


def evaluate(samples, selected, masks, variant, rule, execution, threshold, split):
    subset = variant_samples(samples, masks, variant, split)
    result = evaluate_rule(subset, rule, execution, [n for n in selected if n['split'] == split])
    return add_risk_details(result, threshold)


def pct(value):
    return '—' if value is None else '%+.2f%%' % (value * 100)


def write_pairs_table(directory, rows, model, masks, results):
    lookup = {(variant, t['news_id'], t['code']): t for variant, parts in results.items()
              for result in parts.values() for t in result['trades']}
    lines = ['# 108个新闻—股票组合：可执行短期目标重训复核', '',
             '训练标签来自固定V2规则下单股独占一万元的潜在动作，重训只使用train行；validation、test和purged行仅在冻结后生成诊断标签。三版实际选股后的交易重新分配事件预算，因此多股事件的实际收益可能不同于单股标签。', '',
             '144小时从实际买入起算，T+1、休市预先退出及跌停阻塞规则见比较报告。表中交易结果为候选回放；验证动作为现金时，部署收益为零。预测效用不是上涨概率。', '',
             '| 新闻 | 股票 | 划分 | 单股潜在动作净收益 | 持仓最大不利变动 | 训练目标U | 模型预测U | V1／专家／重训入选 | V1候选交易 | V2专家候选交易 | V2重训候选交易 |',
             '|---|---|---|---:|---:|---:|---:|---|---|---|---|']
    for r in sorted(rows, key=lambda r: (r['published_at'], r['news_id'], r['code'])):
        key = (r['news_id'], r['code'])
        values = ['[%s](https://www.cls.cn/detail/%s)<br>%s' % (r['title'], r['news_id'], r['published_at']),
                  '%s（%s）' % (r['name'], r['code']), r['split'], pct(r['net_return_label']),
                  pct(r['label_max_adverse_return']), pct(r['target']), pct(predict_candidate(r, model)),
                  '／'.join('是' if masks[key][v] else '否' for v in VARIANTS)]
        for v in VARIANTS:
            t = lookup.get((v, *key))
            if r['split'] == 'purged':
                value = '边界排除'
            elif not masks[key][v]:
                value = '不入选'
            elif t is None:
                value = '缺失记录'
            elif t['status'] == 'closed':
                value = '%s<br>买%s<br>卖%s<br>%s，持有%.2fh%s' % (pct(t['net_return']), t['entry_at'], t['exit_at'], t['exit_reason'], t['holding_hours'], '，被动超时' if t['exit_delayed_beyond_holding_limit'] else '')
            else:
                value = '未成交' if t['status'] == 'unfilled' else '数据末尚未退出'
            values.append(value)
        lines.append('| ' + ' | '.join(str(v).replace('|', '\\|').replace('\n', ' ') for v in values) + ' |')
    (directory / 'news_108.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')


def report(directory, config, rules, model, results, common_results, rows, old_model, decisions):
    lines = ['# V2按可执行净收益与严重亏损重训：144小时持仓', '',
             '复用原100条新闻、108个股票组合及现有行情缓存；原始新闻与旧实验均保留。采用原57／19／20个事件划分，另4个边界事件不用于拟合或评价。22个新闻因子及语义排除沿用V2，实际重估回归系数、标准化参数和筛选阈值。', '',
             '## 冻结交易规则', '',
             '入场和止盈止损沿用上一轮赢家，统一从实际买入时点起最多144个自然小时。V1：新闻发布后30分钟、止盈5%／止损3%；两版V2：发布后180分钟、止盈3%／止损2%。休市等待顺延至可交易时点，不代表开盘后再等待相同分钟数。', '',
             '买入当日禁止卖出，最早下一交易日；止盈止损触发后按下一可交易区间尝试执行。同区间同时止盈止损时优先按止损处理。跌停开盘保守视为无法卖出，待后续可成交开盘再卖；停牌同样不假设成交。', '',
             '144小时若落在休市时，使用已知交易所日历安排在期限之前最近一个五分钟执行时点退出，避免主动拖过上限；停牌、跌停或整段假期仍可能造成被动延期，保留真实成交时间、阻塞次数、延期和损失。入场信号七个自然日失效仅约束新买入，不将持仓上限改为新闻后七天。', '',
             '沿用每事件一万元、按实际选股等权分配、最低佣金5元、佣金万三、过户费十万分之一、卖出印花税万五、单边千分之一滑点和前一根成交量1%参与上限。公司行为用复权近似。', '',
             '## 训练目标与选择', '',
             '先对每个训练新闻—股票对，在冻结V2交易规则下假设独占一万元事件预算，生成可执行潜在动作的净收益r和最大持仓不利变动MAE。未成交的动作收益记零；无法退出的动作禁止作为已完成收益训练。标签不是事后最高价或七天终点价格。', '',
             '训练效用 U = r − 2×max(0, −r−5%) − max(0, −MAE−5%)。5%是本轮预先规定的严重亏损诊断线，系数均在配置中公开；它允许把T+1中无法兑现止损的深度浮亏计入风险。', '',
             '以训练事件等权的L2线性回归拟合U，仅训练集拟合标准化。验证在预设alpha=1／10／100、训练分数分位=0／0.5／0.75的九个组合中，按重新实际成交后的“平均净收益−2×最差20%事件平均亏损”选择，至少五个验证成交事件。多股票重新分配资金并重算费用，不直接拼接单股标签。', '',
             '模型、阈值及三版现金／交易动作在计算测试交易和测试标签前冻结落盘。对训练事件重采样100次诊断系数稳定性，不参与选参。当前留出样本已经被多次查看，因此仍为回顾性时间留出。', '',
             '冻结重训参数：alpha=%s，训练分位=%s，效用阈值=%.6f。' % (model['alpha'], model['selection_quantile'], model['threshold']), '',
             '## 各版原止盈止损下的可执行比较', '',
             '每行以该划分全部事件为共同分母，未入选和未成交记零；各事件独立预算，并未模拟共享资金账户。下表为候选规则诊断，部署动作见后表。', '',
             '| 划分 | 策略A | 总事件 | 入选／成交事件 | 平均净收益 | 最差事件 | 最差20%均值 | 风险目标 | 严重亏损事件≥5% | 最差持仓不利变动 | 超144h交易 |',
             '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for split in ['train', 'validation', 'test']:
        for variant in VARIANTS:
            m = results[variant][split]['metrics']
            lines.append('| %s | %s | %s | %s／%s | %s | %s | %s | %s | %s | %s | %s |' % (split, NAMES[variant], m['events'], m['selected_events'], m.get('filled_events', 0), pct(m.get('mean_net_return')), pct(m.get('worst_return')), pct(m.get('tail_mean_return')), pct(m.get('objective')), m['severe_loss_events'], pct(m['worst_held_adverse_return']), m['delayed_over_144h_trades']))
    lines.extend(['', '## 完全相同交易规则下的控制比较', '',
                  '为隔离A的筛选差异，三版统一使用V2的180分钟入场、144小时持仓、止盈3%／止损2%；不重新调参。', '',
                  '| 划分 | 策略A | 入选／成交事件 | 平均净收益 | 最差事件 | 尾部均值 | 风险目标 |', '|---|---|---:|---:|---:|---:|---:|'])
    for split in ['validation', 'test']:
        for variant in VARIANTS:
            m = common_results[variant][split]['metrics']
            lines.append('| %s | %s | %s／%s | %s | %s | %s | %s |' % (split, NAMES[variant], m['selected_events'], m.get('filled_events', 0), pct(m.get('mean_net_return')), pct(m.get('worst_return')), pct(m.get('tail_mean_return')), pct(m.get('objective'))))
    lines.extend(['', '## 验证阶段冻结动作', '', '| 策略A | 验证风险目标 | 冻结动作 |', '|---|---:|---|'])
    for v in VARIANTS:
        lines.append('| %s | %s | %s |' % (NAMES[v], pct(decisions[v]['validation_objective']), '交易候选' if decisions[v]['decision'] == 'trade' else '现金'))
    lines.extend(['', '现金动作的部署收益为零，候选测试平均收益不作为已部署盈利。', '',
                  '## 验证失败案例', '',
                  '下列为每版最差验证事件，用于暴露严重损失；未据此回头更改因子或模型参数。', '',
                  '| 策略A | 最差验证新闻 | 净收益 | 持仓最大不利变动 |', '|---|---|---:|---:|'])
    for v in VARIANTS:
        completed = [e for e in results[v]['validation']['events'] if e['net_return'] is not None]
        if completed:
            worst = min(completed, key=lambda e: e['net_return'])
            lines.append('| %s | %s | %s | %s |' % (NAMES[v], worst['title'], pct(worst['net_return']), pct(worst['max_adverse_return'])))
    lines.extend(['', '## 实际学习系数', '',
                  '系数单位为因子增加一个训练标准差时，预测效用改变的百分点。旧系数换算到相同标准差单位；系数是条件关联，非经济因果效应。训练没有变化的因子不估计，语义排除仍单独生效。重采样区间只作小样本稳定性诊断。', '',
                  '| 因子 | 解释 | 旧系数 | 新系数 | 重采样95%区间 | 状态 |', '|---|---|---:|---:|---|---|'])
    for i, name in enumerate(model['features']):
        old = old_model['weights'][i] / old_model['scale'][i] * model['scale'][i]
        stability = model['weight_stability'][name]
        lines.append('| %s | %s | %+.4f | %+.4f | [%+.4f, %+.4f] | %s |' % (name, model['feature_config']['factors'][name], old * 100, model['weights'][i] * 100, stability['lower_95'] * 100, stability['upper_95'] * 100, '无变化，未估计' if name in model['constant_in_train'] else '训练拟合'))
    lines.extend(['', '## 文件与限制', '',
                  '`training_labels.json`只含训练标签；`dataset_executable.json`保留最终108对诊断标签；`label_trades.csv`记录单股潜在动作；`trades.csv`、`event_results.csv`记录实际筛选后分配预算的交易。`model.json`含权重、规则、阈值、数据指纹；`validation_search.json`记录九组比较，`decisions.json`记录冻结动作。逐条复核见`news_108.md`。', '',
                  '- 原V1全窗口高分样本具有选择偏差，原测试价格已经被查看；重训结果无法提供全新独立泛化证据。',
                  '- V2的经营证据语义门槛未放宽，名称联想等短炒事件仍可能漏选。本轮实际训练22个因子权重，没有训练语言模型或把全部1000条新闻当作有交易标签。',
                  '- 1000条原新闻均按新权重重新评分；权重拟合只使用原训练部分的可执行价格标签，未补采新闻或行情，无付费计算及外部数据上传。',
                  '- 五分钟OHLCV无法还原排队，跌停执行采用保守近似，止损价与144小时都无法保证在市场受阻时实现。独立事件预算不等于可执行组合年化回报。',
                  '- 不用测试表现回头改门槛、严重亏损线或止盈止损。若验证风险目标不达标，保留现金动作。', '',
                  '[交易所规则第3.1.4条](https://www.sse.com.cn/lawandrules/sselawsrules2025/stocks/exchange/c/c_20260424_10816482.shtml)用于核对交收前卖出限制；停牌和跌停阻塞的模拟细节以逐笔记录为准。', ''])
    (directory / 'report.md').write_text('\n'.join(lines), encoding='utf-8')


def run(output=None, smoke=False):
    directory = Path(output) if output else ROOT / 'runs' / (datetime.now(CHINA).strftime('%Y%m%d-%H%M%S') + '-a-executable-144h')
    directory.mkdir(parents=True, exist_ok=False)
    config = read_json(ROOT / 'configs/executable_a_training.json')
    execution = read_json(ROOT / 'configs/default.json')
    source = ROOT / 'runs/20261210-215347'
    old_source = ROOT / 'runs/20261211-145015-strategy-a-v2'
    old_rows = read_json(old_source / 'dataset.json')
    old_model = read_json(old_source / 'model.json')
    selected = read_json(source / 'selected_news.json')
    if smoke:
        selected = [r for r in selected if r['split'] == 'train'][:12] + [r for r in selected if r['split'] == 'validation']
    rules = frozen_rules(config)
    manifest = {'status': 'running', 'started_at': datetime.now(CHINA).isoformat(), 'config': config, 'execution': execution,
                'mode': 'smoke' if smoke else 'full', 'python': sys.version, 'python_executable': sys.executable, 'numpy': np.__version__,
                'platform': platform.platform(), 'command': ' '.join(sys.argv), 'device': 'CPU', 'cost': 0, 'network_calls': 0,
                'git_commit_before_run': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=str(ROOT), text=True).strip(),
                'git_dirty_before_run': bool(subprocess.check_output(['git', 'status', '--porcelain'], cwd=str(ROOT), text=True).strip()),
                'selected_hash': digest(selected), 'source_dataset_hash': digest(old_rows), 'previous_model_hash': digest(old_model),
                'test_scope': 'retrospective temporal holdout already inspected', 'frozen_rules': rules}
    write_json(directory / 'manifest.json', manifest)
    client = OfflineMarketClient()
    try:
        with (directory / 'price_load.log').open('w', encoding='utf-8') as log, contextlib.redirect_stdout(log):
            samples, _, coverage = build_samples(selected, client, execution)
        write_csv(directory / 'coverage.csv', coverage)
        if len(samples) != sum(len(n['candidates']) for n in selected):
            raise RuntimeError('Incomplete cached price coverage')
        train_samples = [s for s in samples if s['news']['split'] == 'train']
        train_rows, label_trades = label_rows(train_samples, old_rows, rules['V2_learned'], execution, config)
        write_json(directory / 'training_labels.json', train_rows)
        assert all(r['split'] == 'train' for r in train_rows)
        boundaries = [parse_time(n['published_at']) for n in selected if n['split'] == 'validation']
        if boundaries:
            assert all(not r['label_exit_at'] or parse_time(r['label_exit_at']) < min(boundaries) for r in train_rows)
        features = old_model['features']
        trials, candidates = [], []
        for alpha in config['ridge_alphas']:
            fitted = fit_ridge(train_rows, features, alpha)
            eligible_scores = [predict_candidate(r, fitted) for r in train_rows if r['eligible']]
            if not eligible_scores:
                raise ValueError('No semantically eligible training rows')
            for quantile in config['selection_quantiles']:
                model = {**fitted, 'selection_quantile': quantile,
                         'threshold': float(np.quantile(eligible_scores, quantile)), 'feature_config': old_model['feature_config']}
                masks = masks_for(old_rows, model)
                result = evaluate(samples, selected, masks, 'V2_learned', rules['V2_learned'], execution, config['severe_loss_threshold'], 'validation')
                trials.append({'alpha': alpha, 'selection_quantile': quantile, 'threshold': model['threshold'], 'validation': result['metrics']})
                if result['metrics'].get('objective') is not None and result['metrics'].get('filled_events', 0) >= config['minimum_validation_filled_events']:
                    candidates.append((result['metrics']['objective'], result['metrics']['worst_return'], -alpha, -quantile, model))
        write_json(directory / 'validation_search.json', trials)
        if not candidates:
            raise RuntimeError('No model meets validation coverage; trials saved without relaxing the requirement')
        model = max(candidates, key=lambda t: t[:4])[-1]
        model.update(version=config['version'], target='executable_net_return_minus_severe_realized_and_held_losses',
                     training_config=config, execution_rule=rules['V2_learned'], execution_config=execution,
                     training_ids=sorted({r['news_id'] for r in train_rows}), source_selected_hash=digest(selected),
                     forecast_scope='conditional on V1 selected historical sample', test_used_for_selection=False,
                     source_universe_hash=old_model['source_universe_hash'], source_relations_hash=old_model['source_relations_hash'])
        model['weight_stability'] = bootstrap_weights(train_rows, model, config)
        masks = masks_for(old_rows, model)
        results = {v: {} for v in VARIANTS}
        common_results = {v: {} for v in VARIANTS}
        decisions = {}
        for variant in VARIANTS:
            for split in ['train', 'validation']:
                results[variant][split] = evaluate(samples, selected, masks, variant, rules[variant], execution, config['severe_loss_threshold'], split)
                common_results[variant][split] = evaluate(samples, selected, masks, variant, rules['V2_learned'], execution, config['severe_loss_threshold'], split)
            val = results[variant]['validation']['metrics']
            passed = val.get('objective') is not None and val['objective'] > 0 and val.get('filled_events', 0) >= config['minimum_validation_filled_events']
            decisions[variant] = {'decision': 'trade' if passed else 'cash', 'validation_objective': val.get('objective'), 'rule': rules[variant], 'test_used_for_selection': False}
        model['decision'] = decisions['V2_learned']['decision']
        write_json(directory / 'model.json', model)
        write_json(directory / 'decisions.json', decisions)
        reloaded = read_json(directory / 'model.json')
        assert masks_for(old_rows, reloaded) == masks
        # All model and action choices are now frozen. Only now simulate test labels/trades.
        for variant in VARIANTS:
            results[variant]['test'] = evaluate(samples, selected, masks, variant, rules[variant], execution, config['severe_loss_threshold'], 'test')
            common_results[variant]['test'] = evaluate(samples, selected, masks, variant, rules['V2_learned'], execution, config['severe_loss_threshold'], 'test')
        remaining_samples = [s for s in samples if s['news']['split'] != 'train']
        remaining_rows, remaining_trades = label_rows(remaining_samples, old_rows, rules['V2_learned'], execution, config)
        rows = train_rows + remaining_rows
        label_trades.extend(remaining_trades)
        write_json(directory / 'dataset_executable.json', rows)
        write_csv(directory / 'label_trades.csv', label_trades)
        write_json(directory / 'metrics.json', {v: {s: result['metrics'] for s, result in parts.items()} for v, parts in results.items()})
        write_json(directory / 'execution_results.json', results)
        write_json(directory / 'common_rule_results.json', common_results)
        write_csv(directory / 'trades.csv', [{**t, 'strategy_a': v, 'deployed_decision': decisions[v]['decision']} for v, parts in results.items() for r in parts.values() for t in r['trades']])
        write_csv(directory / 'event_results.csv', [{**e, 'strategy_a': v, 'deployed_decision': decisions[v]['decision'], 'deployed_net_return': e['net_return'] if decisions[v]['decision'] == 'trade' else 0.0} for v, parts in results.items() for r in parts.values() for e in r['events']])
        predictions = [{**{k: r[k] for k in ['news_id', 'code', 'name', 'title', 'split', 'target', 'net_return_label', 'label_max_adverse_return', 'eligible']},
                        'prediction': predict_candidate(r, reloaded), **masks[(r['news_id'], r['code'])]} for r in rows]
        write_csv(directory / 'predictions.csv', predictions)
        annotated = read_json(old_source / 'scored_news.json')
        scored = apply_model(annotated, reloaded)
        assert scored == apply_model(annotated, model)
        write_json(directory / 'scored_news.json', scored)
        write_csv(directory / 'factor_weights.csv', [{'factor': name, 'description': model['feature_config']['factors'][name], 'weight_per_train_sd': model['weights'][i], 'train_mean': model['mean'][i], 'train_sd': model['scale'][i], **model['weight_stability'][name]} for i, name in enumerate(features)])
        report(directory, config, rules, model, results, common_results, rows, old_model, decisions)
        write_pairs_table(directory, rows, model, masks, results)
        manifest.update(status='complete', finished_at=datetime.now(CHINA).isoformat(), labelled_pairs=len(rows),
                        training_pairs=len(train_rows), training_events=len(model['training_ids']), usable_pairs=len(samples),
                        split_event_counts={s: sum(n['split'] == s for n in selected) for s in ['train', 'validation', 'test', 'purged']},
                        model_hash=digest(model), training_label_hash=digest(train_rows), reload_verified=True,
                        rescored_news=len(scored), accepted_news=sum(bool(r['candidates']) for r in scored))
        print('COMPLETE', directory, flush=True)
        print('PARAMETERS', model['alpha'], model['selection_quantile'], model['threshold'], flush=True)
        for variant in VARIANTS:
            print('VALIDATION', variant, results[variant]['validation']['metrics'], flush=True)
            print('TEST', variant, results[variant]['test']['metrics'], flush=True)
        print('DECISIONS', decisions, flush=True)
    except Exception as exc:
        manifest.update(status='failed', error=str(exc), finished_at=datetime.now(CHINA).isoformat())
        raise
    finally:
        manifest['market_cache_hashes'] = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in client.used_files if p.exists()}
        snapshot = directory / 'source_snapshot'
        snapshot.mkdir()
        paths = list((ROOT / 'src/ashare_event').glob('*.py')) + [ROOT / 'configs/executable_a_training.json', ROOT / 'configs/default.json', ROOT / 'run.ps1']
        manifest['source_hashes'] = {}
        for path in paths:
            raw = path.read_bytes()
            manifest['source_hashes'][str(path.relative_to(ROOT))] = hashlib.sha256(raw).hexdigest()
            (snapshot / path.name).write_bytes(raw)
        write_json(directory / 'manifest.json', manifest)
        client.close()
    return directory
