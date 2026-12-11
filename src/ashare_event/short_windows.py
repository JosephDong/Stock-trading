"""Short event paths and implementable exits, with frozen Strategy-A selections."""
from __future__ import annotations

import collections
import contextlib
import hashlib
import itertools
import math
import platform
import statistics
import subprocess
import sys
from datetime import datetime, timedelta
from pathlib import Path

from .backtest import aggregate_events, metrics, simulate
from .common import CHINA, ROOT, digest, parse_time, read_json, write_csv, write_json
from .labels import build_samples
from .market import MarketClient
from .strategy_a_v2 import predict_candidate


VARIANTS = ['V1', 'V2_expert', 'V2_learned']
NAMES = {'V1': 'V1 原规则', 'V2_expert': 'V2 专家规则', 'V2_learned': 'V2 学习权重'}


class OfflineMarketClient(MarketClient):
    def cached(self, category, key, method, **kwargs):
        exact = ROOT / 'data/raw/market' / category / (key + '.json')
        if category == 'calendar' and not exact.exists():
            for path in sorted((ROOT / 'data/raw/market/calendar').glob('*.json')):
                payload = read_json(path)
                bounds = payload['arguments']
                if bounds['start_date'] <= kwargs['start_date'] and bounds['end_date'] >= kwargs['end_date']:
                    self.used_files.add(path)
                    return [r for r in payload['rows'] if kwargs['start_date'] <= r['calendar_date'] <= kwargs['end_date']]
        return super().cached(category, key, method, **kwargs)

    def query(self, method, **kwargs):
        raise RuntimeError('Offline reevaluation: missing cache for ' + method)


def rule_grid(config):
    rules = []
    for delay, hours, style in itertools.product(config['entry_minutes'], config['holding_hours'], config['exit_styles']):
        rule = {**style, 'entry_minutes': delay, 'holding_hours': hours,
                'holding_days': hours / 24, 'maximum_event_hours': config['maximum_event_hours']}
        rule['id'] = digest(rule)[:12]
        rules.append(rule)
    return rules


def selection_masks(rows, frozen_model):
    result = {}
    for row in rows:
        key = (row['news_id'], row['code'])
        result[key] = {
            'V1': True,
            'V2_expert': bool(row['eligible'] and row['expert_score'] >= 60),
            'V2_learned': bool(row['eligible'] and predict_candidate(row, frozen_model) >= frozen_model['threshold'])}
    return result


def path_labels(sample, config):
    published = parse_time(sample['news']['published_at'])
    base = sample['baseline']['close']
    end = published + timedelta(hours=config['maximum_event_hours'])
    bars = [b for b in sample['bars'] if b['start'] >= published and b['end'] <= end and b['volume'] > 0]
    common = {'news_id': sample['news']['id'], 'code': sample['candidate']['code'],
              'name': sample['candidate']['name'], 'title': sample['news']['title'],
              'published_at': sample['news']['published_at'], 'split': sample['news']['split'],
              'baseline_at': sample['baseline']['end'].isoformat(),
              'baseline_raw_price': base / sample['baseline'].get('adjustment_factor', 1)}
    windows = []
    for hours in config['natural_hours']:
        target = published + timedelta(hours=hours)
        window = [b for b in bars if b['end'] <= target]
        peak = max(window, key=lambda b: b['high']) if window else None
        close_peak = max(window, key=lambda b: b['close']) if window else None
        windows.append({**common, 'hours': hours, 'target_at': target.isoformat(),
                        'status': 'observed' if window else 'no_trading_observation', 'bars': len(window),
                        'endpoint_at': window[-1]['end'].isoformat() if window else None,
                        'endpoint_return': window[-1]['close'] / base - 1 if window else None,
                        'peak_high_return': peak['high'] / base - 1 if peak else None,
                        'peak_close_return': close_peak['close'] / base - 1 if close_peak else None,
                        'trough_return': min(b['low'] for b in window) / base - 1 if window else None,
                        'peak_bar_end': peak['end'].isoformat() if peak else None})
    peak_index = max(range(len(bars)), key=lambda i: bars[i]['high']) if bars else None
    peak = bars[peak_index] if bars else None
    peak_return = peak['high'] / base - 1 if peak else None
    threshold = config['gain_thresholds'][0]
    first = next((b for b in bars if b['close'] / base - 1 >= threshold), None)
    # Start the subsequent search after the peak bar: intrabar high/low ordering is unknown.
    half_retrace = next((b for b in bars[peak_index + 1:] if b['close'] <= base * (1 + peak_return / 2)), None) if peak_return is not None and peak_return > 0 else None
    episode = []
    if first:
        episode = [b for b in bars if b['start'] >= first['end']]
    episode_end = next((b for b in episode if b['close'] / base - 1 < threshold), None)
    first_after = next((b for b in sample['bars'] if b['start'] >= published and b['volume'] > 0), None)
    summary = {**common, 'first_trading_at': first_after['start'].isoformat() if first_after else None,
               'first_trading_delay_hours': (first_after['start'] - published).total_seconds() / 3600 if first_after else None,
               'observed_bars_7d': len(bars), 'peak_high_return': peak_return,
               'peak_close_return': max(b['close'] / base - 1 for b in bars) if bars else None,
               'peak_at': peak['end'].isoformat() if peak else None,
               'peak_delay_hours': (peak['end'] - published).total_seconds() / 3600 if peak else None,
               'first_2pct_close_at': first['end'].isoformat() if first else None,
               'first_2pct_delay_hours': (first['end'] - published).total_seconds() / 3600 if first else None,
               'first_2pct_trading_minutes': sum(b['end'] <= first['end'] for b in bars) * 5 if first else None,
               'episode_end_at': episode_end['end'].isoformat() if episode_end else None,
               'first_episode_hours': (episode_end['end'] - first['end']).total_seconds() / 3600 if episode_end else None,
               'episode_right_censored': bool(first and not episode_end),
               'half_retrace_at': half_retrace['end'].isoformat() if half_retrace else None,
               'hours_peak_to_half_retrace': (half_retrace['end'] - peak['end']).total_seconds() / 3600 if half_retrace else None,
               'half_retrace_right_censored': bool(peak_return is not None and peak_return > 0 and not half_retrace),
               'end_7d_return': bars[-1]['close'] / base - 1 if bars else None,
               'peak_then_flat_or_loss': bool(peak_return is not None and peak_return >= .03 and bars[-1]['close'] <= base)}
    for t in config['gain_thresholds']:
        hit = next((b for b in bars if b['high'] / base - 1 >= t), None)
        close_hit = next((b for b in bars if b['close'] / base - 1 >= t), None)
        name = str(int(round(t * 100))) + 'pct'
        summary['hit_high_' + name] = bool(hit)
        summary['hit_close_' + name] = bool(close_hit)
        summary['first_high_' + name + '_at'] = hit['end'].isoformat() if hit else None
    return summary, windows


def variant_samples(samples, masks, variant, split):
    selected = [s for s in samples if s['news']['split'] == split and masks[(s['news']['id'], s['candidate']['code'])][variant]]
    groups = collections.defaultdict(list)
    for sample in selected:
        groups[sample['news']['id']].append(sample['candidate'])
    # Each strategy allocates the full event budget across its own accepted stocks.
    return [{**s, 'news': {**s['news'], 'candidates': groups[s['news']['id']]}} for s in selected]


def evaluate_rule(samples, rule, execution, all_news):
    trades = [simulate(sample, rule, execution) for sample in samples]
    events = aggregate_events(trades)
    active = {e['news_id'] for e in events}
    conditional = metrics(events, execution)
    for row in all_news:
        if row['id'] not in active:
            events.append({'news_id': row['id'], 'title': row['title'], 'split': row['split'],
                           'net_return': 0.0, 'filled': False, 'incomplete': False, 'max_adverse_return': 0.0,
                           'not_selected': True})
    portfolio = metrics(events, execution)
    portfolio.update(selected_events=len(active), selected_pairs=len(samples), conditional=conditional,
                     unresolved=sum(t['status'] == 'open_at_data_end' for t in trades),
                     exit_after_event_window=sum(t.get('exit_after_event_window', False) for t in trades),
                     median_holding_hours=statistics.median([t['holding_hours'] for t in trades if t['status'] == 'closed']) if any(t['status'] == 'closed' for t in trades) else None)
    return {'rule': rule, 'metrics': portfolio, 'trades': trades, 'events': events}


def path_metrics(summaries, windows, masks, variant, split, config):
    selected = [s for s in summaries if s['split'] == split and masks[(s['news_id'], s['code'])][variant]]
    keys = {(r['news_id'], r['code']) for r in selected}
    result = {'events': len({s['news_id'] for s in selected}), 'pairs': len(selected), 'windows': []}
    observable = [s for s in selected if s['observed_bars_7d'] > 0]
    result.update(observable_pairs=len(observable), no_observation_pairs=len(selected) - len(observable))
    # Descriptive path statistics are pair-level; trade P&L below is event-level.
    for h in config['natural_hours']:
        values = [w for w in windows if w['hours'] == h and (w['news_id'], w['code']) in keys and w['status'] == 'observed']
        result['windows'].append({'hours': h, 'observed_pairs': len(values), 'no_observation_pairs': len(selected) - len(values),
                                  'mean_endpoint_return': statistics.mean(v['endpoint_return'] for v in values) if values else None,
                                  'mean_peak_high_return': statistics.mean(v['peak_high_return'] for v in values) if values else None,
                                  'mean_peak_close_return': statistics.mean(v['peak_close_return'] for v in values) if values else None,
                                  'hit_3pct_high': sum(v['peak_high_return'] >= .03 for v in values) / len(values) if values else None})
    for k in ['hit_high_2pct', 'hit_high_3pct', 'hit_high_5pct', 'hit_high_10pct', 'hit_close_3pct', 'peak_then_flat_or_loss']:
        result[k] = sum(s[k] for s in observable) / len(observable) if observable else None
    peak = [s['peak_delay_hours'] for s in selected if s['peak_high_return'] is not None and s['peak_high_return'] > 0]
    first = [s['first_2pct_delay_hours'] for s in selected if s['first_2pct_delay_hours'] is not None]
    retrace = [s['hours_peak_to_half_retrace'] for s in selected if s['hours_peak_to_half_retrace'] is not None]
    result.update(median_positive_peak_hours=statistics.median(peak) if peak else None,
                  median_first_2pct_close_hours=statistics.median(first) if first else None,
                  median_peak_half_retrace_hours_observed_only=statistics.median(retrace) if retrace else None,
                  half_retrace_observed_pairs=len(retrace), half_retrace_right_censored_pairs=sum(s['half_retrace_right_censored'] for s in selected))
    return result


def pct(value):
    return '—' if value is None else '%+.2f%%' % (100 * value)


def number(value):
    return '—' if value is None else '%.2f' % value


def describe_rule(rule):
    exit_text = '到期退出'
    if rule.get('trailing_activation'):
        exit_text = '涨%s激活，较已知峰值回撤%s退出，止损%s' % (pct(rule['trailing_activation']), pct(rule['trailing_drawdown']), pct(rule['stop_loss']))
    elif rule['take_profit'] is not None:
        exit_text = '止盈%s／止损%s' % (pct(rule['take_profit']), pct(rule['stop_loss']))
    return '等待%s分钟，最多持有%s自然小时，%s' % (rule['entry_minutes'], rule['holding_hours'], exit_text)


def write_report(directory, config, frozen, path_results, execution_results, summaries, masks):
    lines = ['# 三版策略 A 的短期反应与可执行交易复评', '',
             '评价对象是原 Markdown 表中的 100 条新闻、108 个股票组合。三版 A 的分数、语义排除和门槛沿用已冻结结果，本轮没有重新训练 A 或按价格更改关联。原表保持原样，新表另存。', '',
             '## 为什么改变评价', '',
             '第七天终点涨幅会漏掉先涨后跌的机会；窗口最高价又只能事后知道，不能当成已实现利润。本轮分开报告短涨是否出现、何时出现及回吐，以及按预先固定交易规则实际能否成交获利。只有后者用于交易风险评价。', '',
             '自然窗口为 0.5、1、3、6、24、48、72、120、168 小时。路径只读窗口内完整五分钟 K 线；休市窗口无新交易标记为无观测，不将下一交易日价格提前装入短窗口。下一可交易时刻另列。它与原表“目标休市顺延取价”的口径不同，原表不覆盖。', '',
             '路径涨幅仍以新闻出现时价格为基准，非交易时段使用最近交易时段收盘价。另记录首次五分钟收盘达到 +2%、峰值、峰值后回吐一半涨幅的时间及尚未回吐的截尾状态。2%、3%、5%、10% 为预设诊断阈值，不是按结果挑出的阈值。', '',
             '## 退出与成交规则', '',
             'A 股按 T+1，刚买入股票不能因数小时后冲高就假设当天卖出。比较等待 5／30／180 分钟、持有 3／6／24／48／72／120／168 自然小时、四类退出，共 84 套预设规则。四类退出为固定到期、止盈3%止损2%、止盈5%止损3%、涨3%后激活峰值回撤1.5%退出且止损3%。', '',
             '回撤线仅用此前已完成 K 线峰值；触发后下一个可交易区间尝试卖出。T+1、停牌、涨跌停可能延迟退出并扩大亏损。最迟退出目标为新闻发布后七个自然日，信号失效后不再新买；无法卖出的持仓保留实际退出及延期标记。', '',
             '沿用 1 万元／事件，最多三股，最低佣金5元、佣金万三、双边过户费十万分之一、卖出印花税万五、单边千分之一滑点和前一根成交量1%参与率。公司行为用复权近似；个股行情保留原缓存，未补采新闻或行情。', '',
             '每版 A 在训练集按“平均净收益 − 2×最差20%事件平均亏损”保留三套规则，再在验证集至少五个成交事件中选择。没有通过覆盖条件则冻结现金；验证风险目标非正也冻结现金。所有赢家与动作在读取测试交易指标前落盘。', '',
             '为公平比较，未被 A 选中的新闻收益记为零，总事件数相同；同时保留入选事件条件统计。各事件独立模拟，允许事件窗口重叠，没有模拟共享资金账户或证明年化收益。', '',
             '## 共同退出规则：只比较 A 的筛选', '',
             '统一等待5分钟、最长持有48自然小时、止盈5%／止损3%。下表均为扣费后的事件预算收益，未入选事件记零。', '',
             '| 划分 | 策略 A | 总事件 | 入选／成交事件 | 平均净收益 | 最差事件 | 最差20%均值 | 风险目标 |',
             '|---|---|---:|---:|---:|---:|---:|---:|']
    for split in ['train', 'validation', 'test']:
        for variant in VARIANTS:
            m = execution_results[variant]['reference'][split]['metrics']
            lines.append('| %s | %s | %s | %s／%s | %s | %s | %s | %s |' % (split, NAMES[variant], m['events'], m['selected_events'], m.get('filled_events', 0), pct(m.get('mean_net_return')), pct(m.get('worst_return')), pct(m.get('tail_mean_return')), pct(m.get('objective'))))
    lines.extend(['', '## 各版 A 的训练／验证选定退出', '', '| 策略 A | 冻结规则 | 验证动作 |', '|---|---|---|'])
    for variant in VARIANTS:
        model = frozen[variant]
        lines.append('| %s | %s | %s |' % (NAMES[variant], describe_rule(model['rule']) if model['rule'] else '覆盖不足，未选择', '交易候选' if model['decision'] == 'trade' else '现金'))
    lines.extend(['', '以下保留候选规则诊断表现；现金动作的部署收益为零，不能把候选测试表现当作部署盈利。', '',
                  '| 划分 | 策略 A | 入选／成交事件 | 候选平均净收益 | 成交事件胜率 | 最差事件 | 最差20%均值 | 风险目标 | 持有时长中位数h |',
                  '|---|---|---:|---:|---:|---:|---:|---:|---:|'])
    for split in ['train', 'validation', 'test']:
        for variant in VARIANTS:
            result = execution_results[variant]['chosen'].get(split)
            if result is None:
                continue
            m = result['metrics']
            closed = [e['net_return'] for e in result['events'] if e['filled'] and e['net_return'] is not None]
            lines.append('| %s | %s | %s／%s | %s | %s | %s | %s | %s | %s |' % (split, NAMES[variant], m['selected_events'], m.get('filled_events', 0), pct(m.get('mean_net_return')), pct(sum(r > 0 for r in closed) / len(closed)) if closed else '—', pct(m.get('worst_return')), pct(m.get('tail_mean_return')), pct(m.get('objective')), number(m['median_holding_hours'])))
    lines.extend(['', '## 短涨路径：不等同于能赚到', '',
                  '以下为时间留出样本的新闻—股票组合统计，比例以有交易观测的组合为分母，同时显示无观测数量。冲高按窗口内最高价，仅为事后走势诊断；“收盘达3%”要求至少一个五分钟收盘达到，仍不保证可买卖。', '',
                  '| 策略 A | 入选／有观测组合 | 七天内冲高≥3% | 五分钟收盘曾≥3% | 冲高≥5% | 冲高≥3%后七天回到基准或更低 | 首次收盘+2%中位h | 正峰值中位h |',
                  '|---|---:|---:|---:|---:|---:|---:|---:|'])
    for variant in VARIANTS:
        m = path_results['test'][variant]
        lines.append('| %s | %s／%s | %s | %s | %s | %s | %s | %s |' % (NAMES[variant], m['pairs'], m['observable_pairs'], pct(m['hit_high_3pct']), pct(m['hit_close_3pct']), pct(m['hit_high_5pct']), pct(m['peak_then_flat_or_loss']), number(m['median_first_2pct_close_hours']), number(m['median_positive_peak_hours'])))
    lines.extend(['', '| 策略 A | 自然小时 | 有交易／无观测组合 | 平均窗口终点涨幅 | 平均最高价涨幅（事后） | 冲高≥3%比例 |', '|---|---:|---:|---:|---:|---:|'])
    for variant in VARIANTS:
        for w in path_results['test'][variant]['windows']:
            lines.append('| %s | %s | %s／%s | %s | %s | %s |' % (NAMES[variant], w['hours'], w['observed_pairs'], w['no_observation_pairs'], pct(w['mean_endpoint_return']), pct(w['mean_peak_high_return']), pct(w['hit_3pct_high'])))
    lines.extend(['', '## 七天终点会漏掉的走势案例', '',
                  '以下按历史路径列出冲高至少3%后在七天窗口末回到新闻基准或更低的部分样本，仅演示评价差异，不证明涨跌由该新闻造成。', '',
                  '| 新闻 | 股票 | 窗口最高涨幅 | 七天窗口末涨幅 | 峰值时点 |', '|---|---|---:|---:|---|'])
    reversals = sorted([s for s in summaries if s['peak_then_flat_or_loss']], key=lambda s: -s['peak_high_return'])[:5]
    for s in reversals:
        lines.append('| %s | %s | %s | %s | %s |' % (s['title'], s['name'], pct(s['peak_high_return']), pct(s['end_7d_return']), s['peak_at']))
    lines.extend(['', '## 全部108行逐条复评', '',
                  '完整逐条表见 `short_window_news_108.md`，包含三版入选与否、窗口冲高、启动及回吐、各版冻结候选交易结果与实际买卖时点。原始机器记录见 path_windows.csv、path_summary.csv、trades.csv。', '',
                  '## 解释边界', '',
                  '- 正确评价应同时看机会识别和成交后净收益；本轮不再以平均七天终点涨幅单独判断交易策略是否有效。事后选每条新闻最高点卖出的结果不作为盈利证据。',
                  '- 三版 A 固定不变，V2 学习权重仍来自上一轮四窗口收益／回撤标签；本轮没有把它改名成按短涨目标重新训练的模型。后续可用训练集内可执行短期收益更新 A 标签后另立版本。',
                  '- 经济受益与交易性联想是不同机制。V2 的法人及经营证据过滤可能排除名称联想事件；本次固定样本无法估计这类漏选的全市场机会，也没有因为后来上涨而倒填关联。',
                  '- 原全部测试新闻和价格均已查看，本轮属于回顾性时间留出；多次查看、V1事后高分样本选择、共同市场行情及并发消息影响均限制泛化与因果解释。',
                  '- 反应持续时长只是本样本价格路径描述，不是已识别的事件因果效应寿命。未回吐的样本保留截尾标记，不能只从已回吐者推断所有新闻的平均寿命。',
                  '- 五分钟 OHLCV 不能还原逐笔成交和排队。窗口内最高价、涨停前买入及精确峰顶卖出均不保证可执行。', '',
                  '## 参考与核验', '',
                  '[交易所交易规则](https://www.sse.com.cn/lawandrules/sselawsrules2025/stocks/exchange/c/c_20260424_10816482.shtml)用于核对交收前卖出限制。',
                  '[九阳股份2025-11-17公告](https://vip.stock.finance.sina.com.cn/corp/view/vCB_AllBulletinDetail.php?id=11610893)可核对异动及无股权关系披露；这不证明完全没有其他业务往来，亦不在本次固定样本内追加该案例。', ''])
    (directory / 'report.md').write_text('\n'.join(lines), encoding='utf-8')


def write_news_table(directory, selected, summaries, windows, masks, frozen, results):
    window_map = collections.defaultdict(dict)
    for row in windows:
        window_map[(row['news_id'], row['code'])][row['hours']] = row
    trade_map = {}
    for variant in VARIANTS:
        for result in results[variant]['chosen'].values():
            if result:
                for trade in result['trades']:
                    trade_map[(variant, trade['news_id'], trade['code'])] = trade
    source = {r['id']: r for r in selected}
    lines = ['# 原108行新闻的短期波动与交易复评', '',
             '三版 A 使用冻结筛选。本表为历史诊断，未入选记“不入选”；入选但未成交、未选择规则分别注明。候选净收益按每事件一万元、当次所选股票等权分配；若该版验证动作是现金，实行动作收益为零。', '',
             '窗口最高涨幅为事后最高价相对新闻基准的变化，不能当作成交盈利。无交易用“无观测”。持续时长和峰值为自然小时；交易结果含费用、滑点与 T+1。', '',
             '| 新闻名称 | 来源／发布时间 | 股票 | 划分 | V1／V2专家／V2学习入选 | 3h最高涨幅 | 24h最高涨幅 | 48h最高涨幅 | 72h最高涨幅 | 七天最高涨幅 | 七天窗口末涨幅 | 首次收盘+2%时点 | 峰值时点 | 回吐一半涨幅时点 | V1候选净收益／买卖时点 | V2专家候选净收益／买卖时点 | V2学习候选净收益／买卖时点 |',
             '|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---|---|---|---|---|---|']
    for row in summaries:
        key = (row['news_id'], row['code'])
        news = source[row['news_id']]
        values = [row['title'], '[财联社](https://www.cls.cn/detail/%s)<br>%s' % (row['news_id'], row['published_at']),
                  '%s（%s）' % (row['name'], row['code']), row['split'], '／'.join('是' if masks[key][v] else '否' for v in VARIANTS)]
        values.extend(pct(window_map[key][h]['peak_high_return']) if window_map[key][h]['status'] == 'observed' else '无观测' for h in [3, 24, 48, 72])
        values.extend([pct(row['peak_high_return']), pct(row['end_7d_return']), row['first_2pct_close_at'] or '未达到', row['peak_at'] or '无观测',
                       row['half_retrace_at'] or ('七天内未回吐／截尾' if row['half_retrace_right_censored'] else '无正峰值')])
        for variant in VARIANTS:
            t = trade_map.get((variant, *key))
            if row['split'] == 'purged':
                text = '边界排除'
            elif not masks[key][variant]:
                text = '不入选'
            elif not frozen[variant]['rule']:
                text = '验证覆盖不足，未选择规则'
            elif not t:
                text = '缺失交易记录'
            elif t['status'] == 'closed':
                text = '%s<br>买%s<br>卖%s<br>%s%s' % (pct(t['net_return']), t['entry_at'], t['exit_at'], t['exit_reason'], '；验证动作现金' if frozen[variant]['decision'] == 'cash' else '')
            else:
                text = '未成交' if t['status'] == 'unfilled' else '数据末未退出'
            values.append(text)
        lines.append('| ' + ' | '.join(str(v).replace('|', '\\|').replace('\n', ' ') for v in values) + ' |')
    (directory / 'short_window_news_108.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')


def run_short_windows(output=None, smoke=False):
    directory = Path(output) if output else ROOT / 'runs' / (datetime.now(CHINA).strftime('%Y%m%d-%H%M%S') + '-short-windows')
    directory.mkdir(parents=True, exist_ok=False)
    config = read_json(ROOT / 'configs/short_window_evaluation.json')
    execution = read_json(ROOT / 'configs/default.json')
    source = ROOT / 'runs/20261210-215347'
    a_source = ROOT / 'runs/20261211-145015-strategy-a-v2'
    selected = read_json(source / 'selected_news.json')
    dataset = read_json(a_source / 'dataset.json')
    a_model = read_json(a_source / 'model.json')
    masks = selection_masks(dataset, a_model)
    if smoke:
        selected = [r for r in selected if r['split'] == 'train'][:5]
    manifest = {'status': 'running', 'started_at': datetime.now(CHINA).isoformat(), 'mode': 'smoke' if smoke else 'full',
                'command': ' '.join(sys.argv), 'python': sys.version, 'executable': sys.executable, 'platform': platform.platform(),
                'git_commit_before_run': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=str(ROOT), text=True).strip(),
                'config': config, 'execution': execution, 'selected_hash': digest(selected), 'a_model_hash': digest(a_model),
                'a_dataset_hash': digest(dataset), 'network_calls': 0, 'cost': 0, 'test_scope': 'retrospective temporal holdout already inspected',
                'selection_counts': {v: {s: sum(masks[(r['news_id'], r['code'])][v] for r in dataset if r['split'] == s) for s in ['train', 'validation', 'test', 'purged']} for v in VARIANTS}}
    write_json(directory / 'manifest.json', manifest)
    client = OfflineMarketClient()
    try:
        with (directory / 'price_load.log').open('w', encoding='utf-8') as log, contextlib.redirect_stdout(log):
            samples, labels, coverage = build_samples(selected, client, execution)
        if len(samples) != sum(len(n['candidates']) for n in selected):
            raise RuntimeError('Incomplete cached market data; inspect coverage')
        write_csv(directory / 'coverage.csv', coverage)
        summaries, windows = [], []
        for sample in samples:
            summary, window = path_labels(sample, config)
            summary['selections'] = masks[(summary['news_id'], summary['code'])]
            summaries.append(summary)
            windows.extend(window)
        write_csv(directory / 'path_summary.csv', summaries)
        write_csv(directory / 'path_windows.csv', windows)
        write_json(directory / 'selections.json', [{'news_id': key[0], 'code': key[1], **m} for key, m in masks.items()])
        all_by_split = {s: [n for n in selected if n['split'] == s] for s in ['train', 'validation', 'test']}
        paths = {s: {v: path_metrics(summaries, windows, masks, v, s, config) for v in VARIANTS} for s in ['train', 'validation', 'test', 'purged', 'all']}
        # Populate an explicit all-sample panel without changing the original splits.
        paths['all'] = {v: path_metrics([{**r, 'split': 'all'} for r in summaries], windows, masks, v, 'all', config) for v in VARIANTS}
        write_json(directory / 'path_metrics.json', paths)
        if smoke:
            manifest.update(status='complete', finished_at=datetime.now(CHINA).isoformat(), news_count=len(selected), usable_pairs=len(samples), path_windows=len(windows))
            return directory
        rules = rule_grid(config)
        reference = {**config['shared_reference'], 'id': 'shared_reference'}
        training_search, validation_search, frozen, results, cache = {}, {}, {}, {}, {}
        # Only training and validation trades are simulated in this phase.
        for variant in VARIANTS:
            results[variant] = {'reference': {}, 'chosen': {}}
            training_search[variant] = []
            for rule in rules:
                result = evaluate_rule(variant_samples(samples, masks, variant, 'train'), rule, execution, all_by_split['train'])
                training_search[variant].append({'rule': rule, 'metrics': result['metrics']})
            valid_train = [r for r in training_search[variant] if r['metrics'].get('objective') is not None and r['metrics'].get('filled_events', 0) >= config['minimum_validation_filled_events']]
            finalists = sorted(valid_train, key=lambda r: (-r['metrics']['objective'], r['rule']['id']))[:config['training_finalists']]
            validation_search[variant] = []
            for row in finalists:
                result = evaluate_rule(variant_samples(samples, masks, variant, 'validation'), row['rule'], execution, all_by_split['validation'])
                validation_search[variant].append({'rule': row['rule'], 'metrics': result['metrics']})
                cache[(variant, row['rule']['id'])] = result
            eligible = [r for r in validation_search[variant] if r['metrics'].get('objective') is not None and r['metrics'].get('filled_events', 0) >= config['minimum_validation_filled_events']]
            winner = max(eligible, key=lambda r: (r['metrics']['objective'], r['rule']['id'])) if eligible else None
            frozen[variant] = {'rule': winner['rule'] if winner else None,
                               'decision': 'trade' if winner and winner['metrics']['objective'] > 0 else 'cash',
                               'validation_objective': winner['metrics']['objective'] if winner else None,
                               'reason': 'nonpositive_validation_objective' if winner and winner['metrics']['objective'] <= 0 else 'insufficient_validation_coverage' if not winner else 'positive_validation_objective',
                               'test_used_for_selection': False}
            print('SELECTED', variant, frozen[variant], flush=True)
        write_json(directory / 'training_search.json', training_search)
        write_json(directory / 'validation_search.json', validation_search)
        write_json(directory / 'frozen_models.json', frozen)
        frozen = read_json(directory / 'frozen_models.json')
        # Frozen models now exist on disk. Test execution is first evaluated below.
        all_trades, all_events = [], []
        for variant in VARIANTS:
            for split in ['train', 'validation', 'test']:
                subset = variant_samples(samples, masks, variant, split)
                results[variant]['reference'][split] = evaluate_rule(subset, reference, execution, all_by_split[split])
                if frozen[variant]['rule'] is not None:
                    result = evaluate_rule(subset, frozen[variant]['rule'], execution, all_by_split[split])
                    results[variant]['chosen'][split] = result
                    all_trades.extend({**t, 'strategy_a': variant, 'deployed_decision': frozen[variant]['decision']} for t in result['trades'])
                    all_events.extend({**e, 'strategy_a': variant, 'deployed_decision': frozen[variant]['decision'],
                                       'deployed_net_return': e['net_return'] if frozen[variant]['decision'] == 'trade' else 0.0} for e in result['events'])
            print('TEST', variant, results[variant]['chosen'].get('test', {}).get('metrics'), flush=True)
        write_json(directory / 'execution_results.json', results)
        write_csv(directory / 'trades.csv', all_trades)
        write_csv(directory / 'event_results.csv', all_events)
        write_report(directory, config, frozen, paths, results, summaries, masks)
        write_news_table(directory, selected, summaries, windows, masks, frozen, results)
        manifest.update(status='complete', finished_at=datetime.now(CHINA).isoformat(), news_count=len(selected),
                        usable_pairs=len(samples), path_windows=len(windows), rules_per_variant=len(rules),
                        frozen_model_hash=digest(frozen), split_event_counts={s: len(n) for s, n in all_by_split.items()},
                        source_a_weights_unchanged=True, reload_verified=True)
        print('COMPLETE', directory, flush=True)
    except Exception as exc:
        manifest.update(status='failed', error=str(exc), finished_at=datetime.now(CHINA).isoformat())
        raise
    finally:
        manifest['market_cache_hashes'] = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in client.used_files if p.exists()}
        snapshot = directory / 'source_snapshot'
        snapshot.mkdir()
        source_paths = list((ROOT / 'src/ashare_event').glob('*.py')) + [ROOT / 'configs/short_window_evaluation.json', ROOT / 'configs/default.json', ROOT / 'run.ps1']
        manifest['source_hashes'] = {}
        for path in source_paths:
            raw = path.read_bytes()
            manifest['source_hashes'][str(path.relative_to(ROOT))] = hashlib.sha256(raw).hexdigest()
            (snapshot / path.name).write_bytes(raw)
        write_json(directory / 'manifest.json', manifest)
        client.close()
    return directory
