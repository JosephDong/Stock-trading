"""Offline V8 comparisons from completed, independently reset replay accounts."""
from datetime import timedelta
from statistics import mean

from ashare_event.common import read_json, write_csv
from scripts.v8_data import OUT, PLAN, SETTINGS, SPLITS, bounds


NAMES = {'old_slow': '原模型慢入', 'old_fast': '原模型快入',
         'all_slow': '全候选慢入', 'all_fast': '全候选快入',
         'direct': '严格主体', 'pooled': '合并重训', 'clock': '时段重训'}
CHECKS = {'size': '成交事件数', 'coverage': '行情与结算', 'return_and_risk': '风险分',
          'severity': '重亏率比较'}
BLOCKS = SPLITS[1:]
REVIEW = PLAN['review']
TOTAL = '2026 合计'
CASES = {'': '常规', '_stress': '压力'}


def period(split):
    if split == TOTAL:
        return split
    left, end = bounds(split)
    return f'{left:%Y-%m-%d} 至 {end - timedelta(days=1):%Y-%m-%d}'


def _index(rows, id_field='news_id'):
    return {(row[id_field], row['code']): row for row in rows}


def details(split, news, accounts):
    """Keep each selected pair once, including signals absent from the price panel."""
    universe = {(e['id'], c['code']): (e, c) for e in news for c in e['candidates']}
    pairs = {k: set(map(tuple, a['selected'])) for k, a in accounts.items()}
    for k in NAMES:
        if pairs[k] != pairs[k + '_stress']:
            raise ValueError('Stress changed selection: ' + k)
    for group in ('old', 'all'):
        if pairs[group + '_slow'] != pairs[group + '_fast']:
            raise ValueError('Timing changed selection: ' + group)
    selected = set.union(*pairs.values())
    by_pair = {}
    for uid, code in sorted(selected, key=lambda p: (universe[p][0]['published_at'], p)):
        e, c = universe[uid, code]
        by_pair[uid, code] = dict(阶段=split, 新闻名称=e['title'], 来源=e['source'],
                                  新闻出现时间=e['published_at'], 采样时点=e['anchor'],
                                  上市公司名称=c['name'], 股票代码=code, 新闻编号=uid,
                                  原文=e.get('url'), 主体证据=c.get('evidence_type'),
                                  匹配路径=c.get('match'))
        by_pair[uid, code].update({name + '入选': '是' if (uid, code) in pairs[k] else '否'
                                   for k, name in NAMES.items()})
    for k, name in NAMES.items():
        a = accounts[k]
        events, trades = _index(a['events']), _index(a['trades'])
        scores = _index(a['scores'], 'id')
        incomplete = set(map(tuple, a.get('incomplete', [])))
        for pair, row in by_pair.items():
            pick = pair in pairs[k]
            event, trade = events.get(pair, {}), trades.get(pair, {})
            row[name + '状态'] = trade.get('status', event.get('status', '缺行情' if pick else ''))
            row[name + '行情缺口'] = ('是' if pair in incomplete else '否') if pick else ''
            row[name + '下单时间'] = trade.get('entry_order_at')
            row[name + '买入时间'] = trade.get('entry_at')
            row[name + '卖出时间'] = trade.get('exit_at')
            row[name + '原因'] = trade.get('exit_reason', event.get('reason'))
            row[name + '投入元'] = trade.get('entry_cash')
            row[name + '模拟净盈亏元'] = trade.get('net_profit')
            row[name + '未平估值盈亏元'] = trade.get('unrealized_and_realized_profit')
            if k in ('pooled', 'clock'):
                row[name + '评分'] = scores.get(pair, {}).get('score')
                row[name + '门槛'] = scores.get(pair, {}).get('threshold')
    return list(by_pair.values())


def summary(split, key, suffix, metrics):
    def count(field):
        return sum(m[field] for m in metrics)

    closed, severe = count('closed_trades'), count('severe_loss_trades')
    return dict(阶段=split, 账户区间=period(split), 方案=NAMES[key], 标识=key, 滑点情景=CASES[suffix],
                信号对=count('signals'), 成交事件=count('filled_events'), 买入笔数=count('filled_trades'),
                新闻当日买入=count('same_day_entries'), 平仓=closed, 重亏=severe,
                重亏率=severe / closed if closed else None, 平仓净盈亏元=count('closed_net_profit'),
                权益变动元=count('ending_equity') - count('initial_cash'),
                分段平均风险分=mean(m['risk_value'] for m in metrics),
                分段最差回撤=min(m['max_drawdown'] for m in metrics),
                未平=count('open_positions'), 超期平仓=count('delayed_exits'),
                行情缺口=count('missing_or_partial'), 估值完整=all(m['marking_complete'] for m in metrics))


def markdown(rows, models, counts, decision):
    outcome = '仅进入后续模拟观察' if decision['passed'] else '未通过复核，保持空仓'
    cfg, execution, _ = SETTINGS
    lines = ['# 盘中新闻与 A 股模拟交易回放', '', f'**{outcome}。** '
             '两段 2026 年行情与既往研究重叠，新增新闻仍属历史回放，不能视为独立的未来检验。仅作模拟研究。', '',
             f'每段、每个方案独立重置 {cfg["account"]["initial_cash"]:,.0f} 元账户。'
             f'每段末尾预留 {PLAN["reserve_days"]} 天，不再接纳新信号。'
             '合计只加总两段笔数和金额，不跨段持仓或复利。', '',
             '## 2026 年分段结果', '',
             '慢入从原文发布起等 180 分钟，快入和其余三种方案从预定采样点起等 5 分钟。'
             '同组快慢方案使用相同信号。采样时点不代表真实历史送达时间。'
             '买卖在完整五分钟区间结束时确认，遵守 T+1，可能无法成交。', '',
             f'常规和压力情景的单边滑点分别为 {execution["slippage"]:.2%} 和 {cfg["stress_slippage"]:.2%}。'
             '下表盈亏均为扣费后平仓金额，单位为元。信号按新闻与股票的配对计数，成交事件按新闻去重。'
             '重亏指单笔平仓损失至少占投入的 5%。', '',
             '| 账户区间 | 方案 | 信号 | 成交事件 | 当日买入 | 平仓 | 重亏 | 常规净盈亏 | 压力净盈亏 |',
             '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for s in [*REVIEW, TOTAL]:
        for k in NAMES:
            a, b = (rows[s, k, suffix] for suffix in CASES)
            lines.append(f'| {period(s)} | {NAMES[k]} | {a["信号对"]} | {a["成交事件"]} | '
                         f'{a["新闻当日买入"]} | {a["平仓"]} | {a["重亏"]} | '
                         f'{a["平仓净盈亏元"]:.2f} | {b["平仓净盈亏元"]:.2f} |')

    lines += ['', '## 三组对照', '']
    for first, second, label in [('old_slow', 'old_fast', '原模型快入相对慢入'),
                                 ('all_slow', 'all_fast', '全候选快入相对慢入'),
                                 ('all_fast', 'direct', '严格主体相对全候选快入'),
                                 ('pooled', 'clock', '时段重训相对合并重训')]:
        a, b = (rows[TOTAL, k, ''] for k in (first, second))
        lines.append(f'- {label}，常规平仓从 {a["平仓"]} 笔变为 {b["平仓"]} 笔，'
                     f'净盈亏差额 {b["平仓净盈亏元"] - a["平仓净盈亏元"]:+.2f} 元。')
    lines += ['', '严格主体要求新闻中有直接证据。全候选按专家分排序并受账户容量限制。'
              '**零成交或信号稀疏无法证明风险低，也不能据此认定筛选有效。**', '',
              '两个重训模型每段开始前只用此前已成熟的历史标签和新增盘中标签。'
              '时段重训额外考察原文在早盘、午休和午后发布的指示变量。下表为标准化系数，不代表收益率。', '',
              '| 账户区间 | 候选新闻 | 合并重训因子数 | 时段重训因子数 | 早盘 | 午休 | 午后 |',
              '|---|---:|---:|---:|---:|---:|---:|']
    for s in REVIEW:
        base, clock = models[s]['pooled'], models[s]['clock']
        if len(clock['features']) != len(clock['weights']):
            raise ValueError('Clock feature and coefficient counts differ')
        w = dict(zip(clock['features'], clock['weights']))
        values = ' | '.join(f'{w[k]:+.6f}' if k in w else '未入模' for k in PLAN['clock_features'])
        lines.append(f'| {period(s)} | {counts[s]} | {len(base["features"])} | {len(w)} | {values} |')
    lines += ['', '## 复核条件', '',
              f'合并与时段重训在每段、每个滑点情景均须至少成交 {PLAN["min_review_events"]} 个事件，'
              '行情和估值完整，无未平仓和超期平仓。时段重训的风险分须为正且高于合并重训，重亏率不得升高。'
              '风险分为账户收益率扣除重亏金额占初始资金比例和四分之一最大回撤幅度。', '']
    for s in REVIEW:
        failed = [name for k, name in CHECKS.items() if not decision['by_split'][s][k]]
        result = '、'.join(failed) + '未通过' if failed else '全部通过'
        a, b = (rows[s, k, ''] for k in ('pooled', 'clock'))
        size = f'仅有 {counts[s]} 条候选新闻，即使全部成交也达不到门槛。' if counts[s] < PLAN['min_review_events'] else ''
        lines.append(f'- {period(s)}，{result}。{size}合并与时段重训常规风险分分别为 '
                     f'{a["分段平均风险分"]:.3%} 和 {b["分段平均风险分"]:.3%}。')
    lines += ['', '[分段汇总](分段汇总.csv) 含两段 2025 年诊断和两段 2026 年复核，两种滑点分列记录。'
              '合计行的风险分取两段均值，回撤取较差一段。'
              '[新闻与交易明细](新闻与交易明细.csv) 按常规滑点列示，时间为北京时间，未平仓的估值盈亏单列。']
    return '\n'.join(lines) + '\n'


def build():
    decision = read_json(OUT / 'decision.json')
    metrics, models, counts, trades = {}, {}, {}, []
    for s in BLOCKS:
        folder = OUT / s
        news = read_json(folder / 'events.json')
        models[s] = read_json(folder / 'models.json')
        counts[s] = len(news)
        accounts = {k + x: read_json(folder / (k + x + '.json')) for k in NAMES for x in CASES}
        trades.extend(details(s, news, accounts))
        metrics[s] = {k: a['metrics'] for k, a in accounts.items()}
    rows = {}
    for s in [*BLOCKS, TOTAL]:
        parts = REVIEW if s == TOTAL else [s]
        for k in NAMES:
            for suffix in CASES:
                rows[s, k, suffix] = summary(s, k, suffix, [metrics[t][k + suffix] for t in parts])
    return markdown(rows, models, counts, decision), list(rows.values()), trades


def render():
    body, rows, trades = build()
    write_csv(OUT / '分段汇总.csv', rows)
    write_csv(OUT / '新闻与交易明细.csv', trades)
    (OUT / '研究结果.md').write_text(body, encoding='utf8')


if __name__ == '__main__':
    render()
