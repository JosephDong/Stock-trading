"""Offline, post-trade decomposition of the seven already observed V5 R1 accounts.

Run python -m scripts.v6_reaction. No scores, labels or orders are changed.
All times are exchange local. Ratios are fractions, monetary values are CNY.
"""
from __future__ import annotations

from collections import defaultdict
from contextlib import redirect_stdout
from datetime import datetime, time, timedelta
from math import isclose, isfinite
from pathlib import Path
from shutil import copyfile
from statistics import mean, median
from tempfile import TemporaryDirectory
from typing import NamedTuple
from unittest.mock import patch
import io
import platform
import time as timer

from ashare_event.account import _valid_candle
from ashare_event.common import CHINA, ROOT, digest, parse_time, read_json, write_csv, write_json
from ashare_event.incremental_cycle import fingerprint
from ashare_event.market import MarketClient
from scripts.v5_data import OUT, PLAN, division
from scripts.v5_open import decision_time
from scripts.v5_test import verify_access
from scripts.v5_train import SETTINGS, replay

HERE = ROOT / 'runs/20261223-v6-reaction'
BAR = timedelta(minutes=5)


class Quote(NamedTuple):
    at: datetime
    raw: float
    factor: float
    source: str

    def change(self, previous):
        if previous is None:
            return None
        return self.raw * self.factor / (previous.raw * previous.factor) - 1


def in_session(at, days):
    return at.date() in days and (time(9, 30) <= at.time() < time(11, 30)
                                  or time(13) <= at.time() < time(15))


class Prices:
    """Use the factor for each observed day, derived by V5 from that day's opens."""

    def __init__(self, sample, days):
        self.days = days
        self.daily = sample['daily']
        self.raw = {b['start']: b for b in sample['raw_bars']}
        self.factor = {b['start']: b['adjustment_factor'] for b in sample['bars']}

    def quote(self, start, source):
        b = self.raw.get(start)
        day = self.daily.get(start.date().isoformat())
        factor = self.factor.get(start)
        if (not b or not day or day.get('tradestatus') != '1' or day.get('adjustflag', '3') != '3'
                or b['end'] != start + BAR or not factor or not isfinite(factor) or factor <= 0):
            return None
        if source == '日收盘':
            price = float(day.get('close') or 0)
        elif source == '区间开盘':
            # Positive interval volume is a retrospective check against placeholder opens.
            if not isfinite(b['volume']) or b['volume'] <= 0:
                return None
            price = b['open']
        elif not _valid_candle(b, day):
            return None
        elif source == '成交均价':
            price = b['amount'] / b['volume']
            if not b['low'] - 1e-6 <= price <= b['high'] + 1e-6:
                return None
        else:
            price = b['close']
        if not isfinite(price) or price <= 0:
            return None
        return Quote(start if source == '区间开盘' else b['end'], price, factor, source)

    def before(self, at):
        """Latest scheduled completed interval. Never silently substitute an older mark."""
        today = at.date() in self.days
        if today and time(9, 35) <= at.time() < time(15):
            end = at.replace(minute=at.minute // 5 * 5, second=0, microsecond=0)
            if time(11, 30) <= end.time() < time(13, 5):
                end = end.replace(hour=11, minute=30)
            return self.quote(end - BAR, '五分钟收盘')
        day = at.date() if today and at.time() >= time(15) else max(
            (d for d in self.days if d < at.date()), default=None)
        if day is not None:
            return self.quote(datetime.combine(day, time(14, 55), tzinfo=CHINA), '日收盘')


def check(a, b):
    if not isclose(a, b, abs_tol=1e-7, rel_tol=1e-10):
        raise ValueError(f'Ledger mismatch {a} vs {b}')


def cash_flow(trade, fills):
    """Reconcile all sell installments to actual paid cash, including buy-side costs."""
    buy, *sells = fills
    if (trade['status'] != 'closed' or buy['action'] != 'buy' or not sells
            or any(f['action'] != 'sell' for f in sells) or len(sells) != trade['exit_fills']
            or buy['order_at'] != trade['entry_order_at'] or buy['at'] != trade['entry_at']
            or sells[-1]['at'] != trade['exit_at']
            or any(parse_time(f['at']) - parse_time(f['order_at']) != BAR for f in fills)):
        raise ValueError('Unclosed or inconsistent execution intervals')
    paid = trade['entry_cash']
    gross = sum(f['gross'] for f in sells) - buy['gross']
    fees = sum(f['fee'] for f in fills)
    slip = sum(f['slippage_cost'] for f in fills)
    check(buy['gross'], trade['quantity'] * trade['entry_price'])
    check(buy['gross'] + buy['fee'], paid)
    check(fees, trade['fees'])
    check(gross - fees, trade['net_profit'])
    check((gross - fees) / paid, trade['return_on_deployed_cash'])
    return dict(实际投入元=paid, 毛盈亏元=gross, 买入费用元=buy['fee'], 卖出费用元=fees-buy['fee'],
                双边税费元=fees-slip, 双边滑点元=slip, 总成本元=fees, 净盈亏元=trade['net_profit'],
                毛盈亏占投入=gross/paid, 成本占投入=fees/paid, 成交后净收益率=trade['return_on_deployed_cash'],
                卖出明细=[{k: f[k] for k in ('order_at', 'at', 'raw_price', 'gross', 'fee')} for f in sells])


def classify(change):
    if change is None:
        return '缺失', '缺失'
    magnitude = round(abs(change), 12)
    direction = '平' if magnitude == 0 else '涨' if change > 0 else '跌'
    return direction, '不足1%' if magnitude < .01 else '1%至不足3%' if magnitude < .03 else '至少3%'


def detail(key, t, sample, days, fills):
    px = Prices(sample, days)
    published = parse_time(t['published_at'])
    target = published + timedelta(minutes=PLAN['delay'])
    queued = decision_time(published, days, PLAN['delay'], 0)
    start = parse_time(t['entry_order_at'])
    mark = px.before(published)
    opening = px.quote(queued, '区间开盘')
    entry = px.quote(start, '成交均价')
    if (not entry or entry.at != parse_time(t['entry_at']) or start < queued
            or parse_time(sample['news']['published_at']) != published):
        raise ValueError('Trade not matched to its original sample and interval')
    check(entry.raw, t['entry_price'])
    check(entry.factor, t['quantity'] / fills[0]['equivalent_units'])
    move = entry.change(mark)
    direction, size = classify(move)
    on_clock = in_session(target, days)
    next_day = next((d for d in days if d > published.date()), None)
    return dict(阶段=key, 新闻编号=t['news_id'], 代码=t['code'], 简称=t['name'], 发布=t['published_at'],
                参考时点=mark and mark.at, 参考口径=mark and mark.source, 原始参考价=mark and mark.raw,
                参考日因子=mark and mark.factor, 三小时到点=target, 到点在交易时段=on_clock,
                首个下单时点=queued, 区间开盘参考价=opening and opening.raw,
                开盘参考因子=opening and opening.factor, 参考至开盘涨幅=opening and opening.change(mark),
                买入开始=start, 买入确认=entry.at, 实际下一交易日上午=start.date() == next_day and start.time() < time(11, 30),
                买入均价=entry.raw, 买入日因子=entry.factor, 开盘至买入涨幅=entry.change(opening),
                跨因子变化=mark and abs(entry.factor / mark.factor - 1) > 1e-5,
                买入前原始涨幅=mark and entry.raw / mark.raw - 1, 买入前复权涨幅=move,
                方向=direction, 变幅=size, 退出原因=t['exit_reason'], 卖出确认=t['exit_at'],
                **cash_flow(t, fills))


def partition(split, folder, rows, checks):
    with redirect_stdout(io.StringIO()):
        events, prices, days, left, end = division(split, folder)
    starts = [parse_time(d) for d in SETTINGS[0]['development_folds']] if split == 'train' else [left]
    for start, stop in zip(starts, starts[1:] + [end]):
        key = start.date().isoformat() if split == 'train' else split
        base = folder if split == 'blind' else OUT/'folds'/key
        account = read_json(base/('blind_R1.json' if split == 'blind' else 'R1.json'))
        model = read_json(base/('model_R1.json' if split == 'blind' else 'R1_model.json'))
        subset = events if split == 'blind' else [
            e for e in events if start <= parse_time(e['published_at']) < stop-timedelta(days=PLAN['reserve_days'])]
        actual = replay((subset, prices, days, start, stop), model)
        fields = ('ledger', 'trades', 'selected')
        if any(digest(actual[f]) != digest(account[f]) for f in fields):
            raise ValueError('V5 replay drift in ' + key)
        metrics = account['metrics']
        if metrics['open_positions'] or metrics['missing_or_partial'] or not metrics['marking_complete']:
            raise ValueError('Incomplete account ' + key)
        fills = defaultdict(list)
        for f in account['ledger']:
            if f['action'] in ('buy', 'sell'):
                fills[f['news_id'], f['code']].append(f)
        for t in account['trades']:
            pair = t['news_id'], t['code']
            rows.append(detail(key, t, prices[pair], days, fills.pop(pair)))
        if fills:
            raise ValueError('Unmatched ledger rows')
        checks[key] = {**{f: digest(account[f]) for f in fields}, 'model': digest(model),
                       'trades_count': len(account['trades'])}
        print(key, len(account['trades']), 'verified', flush=True)


def collect():
    started = timer.perf_counter()
    if verify_access()['status'] != 'complete':
        raise PermissionError('Only completed V5 experiments may be inspected')
    rows, checks = [], {}
    with TemporaryDirectory() as tmp, patch.object(MarketClient, 'query', side_effect=PermissionError('Offline')):
        for path in OUT.glob('*.json'):
            copyfile(path, Path(tmp)/path.name)
        for split in [*PLAN['development'], 'blind']:
            partition(split, Path(tmp), rows, checks)
    if len(checks) != 7 or len({(r['新闻编号'], r['代码']) for r in rows}) != len(rows):
        raise ValueError('Missing account or duplicate trade')
    return rows, dict(v5_checks=checks, access=fingerprint(OUT/'access.json'), python=platform.python_version(),
                      seconds=timer.perf_counter()-started, collected=datetime.now(CHINA).isoformat())

EARLY = '前六段'
FINAL = '2026年6月22日至11月底'


def summary(name, group, rows):
    def values(key):
        return [r[key] for r in rows if r[key] is not None]

    def average(key):
        nums = values(key)
        return mean(nums) if nums else None

    pre = values('买入前复权涨幅')
    opening = values('参考至开盘涨幅')
    net = values('成交后净收益率')
    return dict(样本=name, 分组=group, 笔数=len(rows), 有效参考笔数=len(pre), 有效开盘笔数=len(opening),
                开盘参考涨幅均值=average('参考至开盘涨幅'), 开盘至买入均值=average('开盘至买入涨幅'),
                买入前均值=average('买入前复权涨幅'), 买入前中位数=median(pre) if pre else None,
                买入前绝对涨跌幅均值=mean(map(abs, pre)) if pre else None,
                毛盈亏占投入均值=average('毛盈亏占投入'), 成本占投入均值=average('成本占投入'),
                买入后净均值=mean(net), 买入后净中位数=median(net), 净亏笔数=sum(v < 0 for v in net),
                严重亏损笔数=sum(v <= -.05 for v in net), 投入元=sum(values('实际投入元')),
                毛盈亏元=sum(values('毛盈亏元')), 税费元=sum(values('双边税费元')),
                滑点元=sum(values('双边滑点元')), 总成本元=sum(values('总成本元')), 净盈亏元=sum(values('净盈亏元')))


def groups(rows):
    for key in dict.fromkeys(r['阶段'] for r in rows):
        yield summary(key, '本段', [r for r in rows if r['阶段'] == key])
    for name in (EARLY, FINAL):
        part = [r for r in rows if (r['阶段'] == 'blind') == (name == FINAL)]
        yield summary(name, '全部', part)
        for flag in ('实际下一交易日上午', '到点在交易时段'):
            matched = [r for r in part if r[flag]]
            if matched:
                yield summary(name, flag, matched)
        for sign in ('涨', '平', '跌', '缺失'):
            signed = [r for r in part if r['方向'] == sign]
            if signed:
                yield summary(name, sign, signed)
        for size in ('不足1%', '1%至不足3%', '至少3%'):
            subset = [r for r in part if r['变幅'] == size]
            if subset:
                yield summary(name, size, subset)
            for sign in ('涨', '平', '跌'):
                signed = [r for r in subset if r['方向'] == sign]
                if signed:
                    yield summary(name, sign+size, signed)


def render(rows, meta):
    stats = list(groups(rows))
    write_csv(HERE/'逐笔拆解.csv', rows)
    write_csv(HERE/'分组统计.csv', stats)
    write_json(HERE/'核验.json', {**meta, 'source': fingerprint(Path(__file__)),
                              'command': 'python -m scripts.v6_reaction',
                              'outputs': {p.name: fingerprint(p) for p in (HERE/'逐笔拆解.csv', HERE/'分组统计.csv')}})

    def table(condition, fields):
        header = fields.split()
        lines = ['| ' + ' | '.join(header) + ' |', '|' + '---|' * len(header)]
        for stat in filter(condition, stats):
            def show(k):
                v = stat[k]
                if v is None:
                    return '缺失'
                if isinstance(v, float):
                    return f'{v:,.2f}' if k.endswith('元') else f'{v:.3%}'
                return str(v)
            lines.append('| ' + ' | '.join(map(show, header)) + ' |')
        return '\n'.join(lines)

    totals = [s for s in stats if s['分组'] == '全部']
    first, last = totals
    next_morning = sum(r['实际下一交易日上午'] for r in rows)
    roll = sum(not r['到点在交易时段'] for r in rows)
    opening = sum(r['实际下一交易日上午'] and parse_time(r['买入开始']).time() == time(9, 30) for r in rows)
    shifted = sum(bool(r['跨因子变化']) for r in rows)
    daily = sum(r['参考口径'] == '日收盘' for r in rows)
    intraday = sum(r['参考口径'] == '五分钟收盘' for r in rows)
    report = [
        '# V5 R1 模拟成交前后价格与盈亏拆解',
        f'七段共 {len(rows)} 笔已平仓交易，重放信号、成交和资金流水逐段与存档一致。'
        f'前六段买入前平均变动 {first["买入前均值"]:.3%}，买入后平均净收益 {first["买入后净均值"]:.3%}。'
        f'末段分别为 {last["买入前均值"]:.3%} 和 {last["买入后净均值"]:.3%}。'
        '末段在扣除税费和滑点前已出现亏损，仅凭这些成交无法判断提前买入会改善结果。',
        '## 三小时到点与成交时间',
        f'发布后满 180 自然分钟时，有 {roll} 笔处于休市。{next_morning} 笔在下一交易日上午买入，'
        f'其中 {opening} 笔在 09:30 至 09:35 成交。'
        '取到点后首个可下单的五分钟区间开盘价作参考，休市时顺延，盘中向上对齐区间起点。'
        '休市期间没有连续报价。开盘参考价不保证能成交，正式买价用原账户实际买入区间的成交额除以成交量。',
        table(lambda s: s['分组'] in ('全部', '实际下一交易日上午', '到点在交易时段'),
              '样本 分组 笔数 开盘参考涨幅均值 开盘至买入均值 买入前均值 买入前中位数 买入前绝对涨跌幅均值 买入后净均值'),
        f'发布时采用最近已完成的常规五分钟收盘价 {intraday} 笔，午休取 11:30。'
        f'盘后、休市或开盘尚无完整区间时采用最近一个已收盘交易日的官方收盘价 {daily} 笔。'
        f'各时点原价分别乘以当日开盘价对应的后复权因子。参考至买入间因子相对变化超过 0.001% 的有 {shifted} 笔。'
        '逐笔表另列未复权涨跌幅。各段价格比逐笔相乘衔接，表内均值不可直接相加。',
        '## 实际投入与交易成本',
        table(lambda s: s['分组'] == '全部', '样本 笔数 毛盈亏元 税费元 滑点元 总成本元 净盈亏元 毛盈亏占投入均值 成本占投入均值 买入后净均值'),
        '投入按买入金额加买方费用计算。毛盈亏按原账本复权等价持股的全部卖出金额减买入金额计算。'
        '每笔净收益等于毛盈亏减去双边佣金、过户费、卖出印花税和双边滑点后除以投入。'
        '表中收益率逐笔等权，金额按原账户直接加总，投入不同会造成均值和总额的差异。净亏达到实际投入的 5% 计一次严重亏损。',
        '## 按发布参考价至买入均价的复权涨跌分组',
        table(lambda s: s['分组'] in ('涨', '平', '跌', '不足1%', '1%至不足3%', '至少3%'),
              '样本 分组 笔数 买入前均值 买入后净均值 买入后净中位数 净亏笔数 净盈亏元'),
        '方向和绝对变幅各自分组。同一笔交易分别计入这两个维度。更细的方向与幅度交叉分组见统计表。',
        '## 逐段核对',
        table(lambda s: s['分组'] == '本段', '样本 笔数 有效参考笔数 有效开盘笔数 买入前均值 买入后净均值 净亏笔数 净盈亏元'),
        '末段沿用账本代号 blind，对应 2026 年 6 月 22 日至 11 月底的新闻。七段数据都已观察，'
        '仅统计模拟成交并平仓的组合，未计入被跳过的信号。行情变化还包含同一时段的大盘、行业与其他消息影响。'
        '不能据此估计新闻已被定价的比例，也不能把这些分组当作新交易规则的独立检验。',
        '[逐笔拆解](逐笔拆解.csv) · [分组统计](分组统计.csv) · [核验记录](核验.json)。'
        'CSV 涨跌幅及收益率均为小数。时间均为北京时间。'
    ]
    (HERE/'买入前后拆解.md').write_text('\n\n'.join(report)+'\n', encoding='utf8')


if __name__ == '__main__':
    render(*collect())
