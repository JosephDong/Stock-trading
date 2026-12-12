"""Small user-facing reports backed by the full experiment and ledger files."""
from collections import defaultdict
from datetime import datetime

from .common import CHINA, write_csv
from .labels import label_sample


NAMES = {'V1': 'V1', 'V2_expert': 'V2专家', 'V2_old': '旧V2学习', 'V2_final': '本轮冻结V2',
         'V3': 'V3 新增因子', 'legacy_refit': '旧样本同参数', 'pooled_refit': '新旧样本同参数',
         'V3_r2': 'V3 概率加权', 'V3_r3': 'V3 稳定性收缩',
         'r1': '等权补样', 'r2': '抽样概率加权', 'r3': '训练周块收缩'}


def percent(value):
    return '—' if value is None else '%+.3f%%' % (value * 100)


def write_selected(directory, division, results, execution):
    rows, samples = division[:2]
    news = {r['id']: r for r in rows}
    alternatives = defaultdict(dict)
    for variant, result in results.items():
        trades = {(t['news_id'], t['code']): t for t in result['trades']}
        events = {(t['news_id'], t['code']): t for t in result['events']}
        for selected in result['selected']:
            key = (selected['news_id'], selected['code'])
            alternatives[key][variant] = trades.get(key) or events.get(key) or {'status': 'missing_market_data'}
    output = []
    for (news_id, code), variants in sorted(alternatives.items(), key=lambda item: (news[item[0][0]]['published_at'], item[0])):
        row = news[news_id]
        candidate = next(c for c in row['candidates'] if c['code'] == code)
        sample = samples.get((news_id, code))
        horizons = {item['horizon_hours']: item['return'] for item in label_sample(sample, execution)} if sample and sample['baseline'] else {}
        for variant, trade in variants.items():
            output.append({'新闻名称': row['title'], '来源': row['source'], '原文': row['url'], '新闻出现时间': row['published_at'],
                           '股票名称': candidate['name'], '代码': code, '策略': NAMES[variant], '状态': trade['status'],
                           '3小时涨幅': horizons.get(3), '1天涨幅': horizons.get(24), '3天涨幅': horizons.get(72), '7天涨幅': horizons.get(168),
                           '模拟买入': trade.get('entry_at'), '模拟卖出': trade.get('exit_at'), '股数': trade.get('quantity'),
                           '净盈亏元': trade.get('net_profit'), '投入资金净收益率': trade.get('return_on_deployed_cash'),
                           '费用元': trade.get('fees'), '退出或未成交原因': trade.get('exit_reason') or trade.get('reason'),
                           '期末浮动及已实现盈亏元': trade.get('unrealized_and_realized_profit')})
    write_csv(directory / '留出期入选新闻与模拟交易.csv', output)
    return len(alternatives), len(output)


def write_summary(directory, selection, development, final):
    counts = development['training_counts']
    lines = ['# 首个增量大轮 · 模拟投资结果', '',
             '2023-12-10 至 2025-12-10，财联社免费历史新闻。新增 %s 条候选，旧样本 ID 和正文哈希重复均为 0。白名单命中 %s 条。'
             % (selection['candidate_count'], selection['whitelist_count']), '',
             '按固定日期划分候选 %s／%s／%s 条。训练纳入 %s 条待标注，最终有 %s 个新增独立事件、%s 个新闻—股票对成熟并进入共用训练集。'
             % (*[selection['raw_by_split'][split] for split in ('train', 'validation', 'holdout')], counts['initial_train_enrollment'], counts['new_mature_events'], counts['new_mature_pairs']),
             '三轮同时复用 %s 个既有训练事件，新增成熟事件中 %s 个来自低分随机探索；等规模分层随机对照见 `random_control.json`。'
             % (counts['legacy_train_events'], counts['below_threshold_mature_events']), '',
             '## 开发验证', '', '| 轮次 | 主要变化 | 日收益风险目标 J | 成交事件 | 决定 |', '|---|---|---:|---:|---|']
    old = development['validation']['V2_old']
    lines.append('| 基准 | 冻结旧V2 | %s | %d | 起点 |' % (percent(old['objective']), old['filled_events']))
    for row in development['rounds']:
        lines.append('| %s | %s | %s | %d | %s |' % (row['id'].upper(), NAMES[row['id']], percent(row['metrics']['objective']),
                                                       row['metrics']['filled_events'], '采纳' if row['retained'] else '保留此前版本'))
    lines += ['', '## 冻结后的回顾性留出账户', '',
              '每套策略从 100,000 元开始共用账户内现金，模拟仅做多，计入滑点与交易费用。行情观测取至 2025-12-25，新闻截止 2025-12-10。', '',
              '| 策略 | 候选账户净收益 | 净盈亏（元） | 最大回撤 | 最差20%交易日均值 | 买入／已平仓 | 验证时冻结动作 | 冻结动作净收益 |',
              '|---|---:|---:|---:|---:|---:|---|---:|']
    for key, metric in final['candidate'].items():
        lines.append('| %s | %s | %+.2f | %s | %s | %d／%d | %s | %s |' % (
            NAMES[key], percent(metric['total_return']), metric['ending_equity'] - metric['initial_cash'], percent(metric['max_drawdown']),
            percent(metric['tail_mean_return']), metric['filled_trades'], metric['closed_trades'],
            {'cash': '现金', 'trade': '交易', 'research_only': '研究回放'}[development['decisions'][key]],
            '—' if development['decisions'][key] == 'research_only' else percent(final['deployment'][key]['total_return'])))
    lines += ['', '入选新闻与逐笔结果见 [CSV](留出期入选新闻与模拟交易.csv)。同交易规则对照、日净值和账本保存在本目录，`audit.json` 记录核对。', '',
              '留出期属于回顾性评价。共享目录下的价格入口按阶段和日期控制。历史分层采样对标题含上市公司进行倾斜，全市场新闻的纳入概率未知。五分钟行情用于近似执行，无法确认实际排队成交。', '',
              '平台未提供精确 token 用量。正文采样和打分由本地批处理完成，正文未送入实验调用。耗时和行情调用量以各阶段记录为准。', '']
    (directory / '模拟投资结果.md').write_text('\n'.join(lines), encoding='utf-8')
