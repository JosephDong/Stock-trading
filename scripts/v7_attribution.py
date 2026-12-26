"""Read-only attribution of the already exposed V7 buffer receipts. No model or replay."""
import csv
import io
from collections import defaultdict
from math import fsum

from ashare_event.common import ROOT, parse_time, read_json
from scripts.v7_rules import _check, _reconcile

DIRECTORY = ROOT / 'runs/20261223-v7-buffer'
PLAN = read_json(ROOT / 'scripts/v7_design.json')
WINDOWS = {'2024–25': PLAN['development'] + PLAN['validation'], '2026': PLAN['review']}
POLICIES = {'基线': 'baseline', '仅改时限': 'early_96', '筛选': 'guarded_96'}
BLOCK = {'buffer': '退出余量不足', 't1': 'T+1 不可行', 'calendar': '日历不全', None: ''}
EXIT = {'holding_deadline': '到期', 'take_profit': '止盈', 'stop_loss': '止损'}
CSV_NAME = '逐笔成交归因.csv'
REPORT_NAME = '成交归因复核.md'


def index(records, fields=('news_id', 'code')):
    result = {tuple(t[k] for k in fields): t for t in records}
    if len(result) != len(records):
        raise ValueError('Duplicate attribution key')
    return result


def severe(trade):
    return bool(trade and trade['return_on_deployed_cash'] <= -PLAN['severe_loss'])


def audit(account, receipt):
    """Check the signal universe, every final sale, totals and original segment result."""
    m = account['metrics']
    if (m['open_positions'] or m['missing_or_partial'] or m['t1_violations']
            or not m['marking_complete']):
        raise ValueError('Incomplete or invalid account')
    selected = list(map(tuple, account['selected']))
    admitted = list(map(tuple, account.get('admitted', selected)))
    events, trades = index(account['events']), index(account['trades'])
    if (len(set(selected)) != len(selected) or len(admitted) != len(events)
            or set(admitted) != events.keys() or not events.keys() <= set(selected)
            or {k for k, e in events.items() if e['status'] == 'closed'} != trades.keys()):
        raise ValueError('Signals and executions differ')
    sales = _reconcile(account)
    for key, t in trades.items():
        fills = sales[key]
        if (t['status'] != 'closed' or len(fills) != t['exit_fills'] or not fills
                or parse_time(fills[-1]['at']) != parse_time(t['exit_at'])):
            raise ValueError('Incomplete final sale')
        _check(fsum(f['gross'] - f['fee'] for f in fills) - t['entry_cash'], t['net_profit'], 'profit')
        _check(t['net_profit'] / t['entry_cash'], t['return_on_deployed_cash'], 'return')
    losses = [t for t in trades.values() if severe(t)]
    profit = fsum(t['net_profit'] for t in trades.values())
    _check(profit, m['ending_cash'] - m['initial_cash'], 'cash difference')
    _check(-fsum(t['net_profit'] for t in losses), m['severe_amount'], 'loss amount')
    for key, value, field in [
        ('signals', len(selected), 'signals'), ('denied', len(selected)-len(admitted), 'blocked_signals'),
        ('closed', len(trades), 'closed_trades'), ('severe', len(losses), 'severe_loss_trades'),
        ('profit', profit, 'closed_net_profit'),
        ('late', sum(t['holding_hours'] > 144 for t in trades.values()), 'delayed_over_144h_trades')
    ]:
        _check(value, m.get(field, 0), field)
        _check(value, receipt[key], key)
    return events, trades


def category(before, after, blocked):
    if blocked:
        if after:
            raise ValueError('A rejected signal filled')
        return '直接拦截' if before else '拦截但原未成交'
    if not before:
        return '仅筛选组成交' if after else '两边均未成交'
    if not after:
        return '通过但仅基线成交'
    if any(before[k] != after[k] for k in ('entry_at', 'entry_price')):
        raise ValueError('Different entries require separate analysis')
    timing = '同刻' if before['exit_at'] == after['exit_at'] else (
        '提前' if parse_time(after['exit_at']) < parse_time(before['exit_at']) else '延后')
    return timing + '退出，' + ('同量' if before['quantity'] == after['quantity'] else '异量')


def pair(accounts, receipts):
    base, early, guarded = (accounts[n] for n in POLICIES)
    if any((a['selected'], a['scores']) != (base['selected'], base['scores']) for a in (early, guarded)):
        raise ValueError('Different signals or scores')
    screens = index(guarded['screen'], ('news_id',))
    if (early['admitted'] != base['selected'] or
            guarded['admitted'] != [k for k in base['selected'] if not screens[k[0],]['blocked_reason']]):
        raise ValueError('Screen differs from admission')
    checked = {n: audit(a, receipts[n]) for n, a in accounts.items()}
    for k in map(tuple, base['selected']):
        screen = screens[k[0],]
        blocked = BLOCK[screen['blocked_reason']]
        event = checked['基线'][0][k]
        b, g = (checked[n][1].get(k) for n in ('基线', '筛选'))
        day = (b or g)['entry_at'][:10] if b or g else ''
        row = {'事件ID': k[0], '代码': k[1], '简称': event['name'], '发布时间': event['published_at'],
               '归因买入日': day, '类别': category(b, g, blocked), '日历拦截': blocked,
               '最少确认时点数': screen['minimum_slots']}
        for name, (events, trades) in checked.items():
            t = trades.get(k, {})
            row[name+'结果'] = EXIT[t['exit_reason']] if t else events[k]['reason'] if k in events else blocked
            for label, field in [('买入', 'entry_at'), ('数量', 'quantity'), ('投入元', 'entry_cash'),
                                 ('计划退出', 'scheduled_exit_at'), ('卖完', 'exit_at'), ('持仓小时', 'holding_hours'),
                                 ('卖出笔数', 'exit_fills'), ('净盈亏元', 'net_profit'), ('投入收益率', 'return_on_deployed_cash')]:
                row[name+label] = t.get(field)
            row[name+'重亏'] = int(severe(t))
        row['净差元'] = (row['筛选净盈亏元'] or 0) - (row['基线净盈亏元'] or 0)
        row['少重亏笔数'] = row['基线重亏'] - row['筛选重亏']
        row['提前卖完小时'] = ((parse_time(b['exit_at']) - parse_time(g['exit_at'])).total_seconds()/3600
                              if b and g else None)
        yield row


def load_rows():
    receipts = index(read_json(DIRECTORY / 'results.json'), ('period', 'stress', 'policy'))
    for window, periods in WINDOWS.items():
        for stress, slip in [(False, '常规'), (True, '双倍')]:
            for period in periods:
                suffix = '_stress.json' if stress else '.json'
                accounts = {n: read_json(DIRECTORY / period / (p+suffix)) for n, p in POLICIES.items()}
                expected = {n: receipts[period, stress, p] for n, p in POLICIES.items()}
                rows = list(pair(accounts, expected))
                _check(fsum(r['净差元'] for r in rows), expected['筛选']['profit'] - expected['基线']['profit'],
                       'attributed profit')
                for r in rows:
                    yield {'时期': window, '滑点': slip, '分段': period, **r}


def groups(rows, field):
    result = defaultdict(list)
    for r in rows:
        result[r[field]].append(r)
    return result


def total(rows, field):
    return fsum(r[field] or 0 for r in rows)


def outcome(rows, name):
    n = sum(bool(r[name+'买入']) for r in rows)
    count = int(total(rows, name+'重亏'))
    amount = -fsum(r[name+'净盈亏元'] for r in rows if r[name+'重亏'])
    return n, count, abs(amount), total(rows, name+'净盈亏元')


def concentration(rows):
    """Signed contributions grouped by actual entry date, largest magnitude first."""
    days = groups([r for r in rows if r['归因买入日']], '归因买入日')
    result = [(day, total(items, '净差元'), int(total(items, '少重亏笔数'))) for day, items in days.items()]
    return sorted(result, key=lambda item: (-abs(item[1]), item[0]))


def report(rows):
    normal = [r for r in rows if r['滑点'] == '常规']
    windows = groups(normal, '时期')
    cases = [(w, s, part) for w, section in groups(rows, '时期').items()
             for s, part in groups(section, '滑点').items()]
    lines = [
        '# V7 成交归因复核（内部）', '',
        '常规滑点下，2026 年少亏主要来自日历拦截。基线中 7 笔重亏因退出余量不足被挡，'
        '其中 4 笔在同一天买入。只改卖出计划时，2026 年重亏笔数没有下降。'
        '两个分段的筛选组最终都亏损。', '',
        '2024–25 年拦下 2 笔重亏，仓位变化又带来 2 笔新重亏。成交笔数减少，重亏占比上升。'
        '这两段历史已用于检查方案，归因只描述原始模拟，不构成新的验证，也不用于修改买卖条件。', '',
        '## 三组账户对照', '',
        '各列按 144 小时基线 → 仅改为 96 小时 → 96 小时加日历筛选排列。'
        '重亏指扣费后净盈亏除以实际投入现金 ≤ −5%，重亏金额是这些交易的亏损绝对值之和。'
        '每段独立以 10 万元起步，表内元数直接相加。下文净差均为筛选组减基线，正数表示改善。', '',
        '| 时期 | 滑点 | 成交 | 重亏笔数 | 重亏率 | 重亏金额（元） | 净盈亏（元） | 净差（元） |',
        '|---|---|---:|---:|---:|---:|---:|---:|']
    for window, slip, part in cases:
        outcomes = [outcome(part, n) for n in POLICIES]
        values = [[str(n), str(c), f'{c/n:.2%}', f'{a:.2f}', f'{p:.2f}'] for n, c, a, p in outcomes]
        cells = ' | '.join(' → '.join(column) for column in zip(*values))
        lines.append(f"| {window} | {slip} | {cells} | {total(part, '净差元'):+.2f} |")
    lines.extend(['', '同一信号集下，先只改时限，再加入日历筛选。常规滑点下分两步记录账户净盈亏变化。', ''])
    for window, part in windows.items():
        b, e, g = [outcome(part, n)[3] for n in POLICIES]
        lines.append(f'- {window} 年先变动 {e-b:+.2f} 元，再变动 {g-e:+.2f} 元。')
    lines.extend(['', '## 哪些成交改变了结果', '',
                  '下表直接比较两个端点，用原分段、消息 ID 和股票代码配对。常规滑点下，'
                  '所有共同成交的买入时刻和价格一致。数量变化单列。'
                  '在通过日历筛选却只成交一边的记录中，另一边均因仓位数上限未成交。'
                  '这些替代成交无法一一对应到某个释放仓位的订单。', '',
                  '| 类别 | 2024–25 笔数 | 重亏变化 | 净差（元） | 2026 笔数 | 重亏变化 | 净差（元） |',
                  '|---|---:|---:|---:|---:|---:|---:|'])
    for category_name in ('直接拦截', '通过但仅基线成交', '仅筛选组成交', '同刻退出，同量', '同刻退出，异量',
                          '提前退出，同量', '提前退出，异量', '共同成交小计', '合计'):
        cells = []
        for part in windows.values():
            subset = [r for r in part if r['类别'] == category_name]
            if category_name == '共同成交小计':
                subset = [r for r in part if r['基线买入'] and r['筛选买入']]
            if category_name == '合计':
                subset = [r for r in part if r['归因买入日']]
            b, g = (outcome(subset, n) for n in ('基线', '筛选'))
            cells.append(f"{len(subset)} | {b[1]} → {g[1]} | {total(subset, '净差元'):+.2f}")
        lines.append('| ' + category_name + ' | ' + ' | '.join(cells) + ' |')
    lines.extend(['', '合计笔数按至少一边成交的配对计，已包含共同成交小计。拦截但原本就未成交的信号不贡献净差。', ''])
    for window, part in windows.items():
        blocked = [r for r in part if r['日历拦截']]
        severe_block = [r for r in blocked if r['基线重亏']]
        early = [r for r in part if (r['提前卖完小时'] or 0) > 0]
        reasons = '、'.join(f"原{label} {len(items)} 笔（{total(items, '净差元'):+.2f} 元）"
                           for label, items in groups(early, '基线结果').items())
        lines.append(f"- {window} 年共挡下 {len(blocked)} 个信号，其中 {sum(bool(r['基线买入']) for r in blocked)} 笔"
                     f"原有成交。被挡重亏贡献 {total(severe_block, '净差元'):+.2f} 元。共同成交中 {len(early)} 笔"
                     f"提前卖完，均按计划到期退出，合计 {total(early, '净差元'):+.2f} 元。其中{reasons}。")
    lines.extend(['', '2024–25 年新增重亏来自同一天买入的博俊科技和朝阳科技，合计亏损 1530.51 元。'
                  '2026 年北纬科技两边均重亏，筛选组多亏 38.43 元。因此重亏总额的降幅小于被挡重亏金额。', '',
                  '上述共同成交的净差与前一节只改时限的账户净差口径不同。前者仅看两个端点都买入的交易，'
                  '后者包含账户腾出仓位引起的连带变化。退出按最后一笔卖出成交确认时间比较，部分卖出也计入净盈亏。', '',
                  '基线中超过 144 小时的 4 笔都在 2024–25 年，其中亚光股份、星光股份、中天科技被挡，'
                  '烽火电子提前卖完。2026 年基线无超时，不能将当年改善归为消除超时。', '',
                  '## 重亏的去向（常规滑点）', '',
                  '| 买入日 | 消息 ID | 代码及简称 | 类别 | 基线净盈亏（元） | 筛选净盈亏（元） |',
                  '|---|---|---|---|---:|---:|'])
    for r in normal:
        if r['基线重亏'] or r['筛选重亏']:
            money = ['—' if v is None else f'{v:.2f}' for v in (r['基线净盈亏元'], r['筛选净盈亏元'])]
            lines.append(f"| {r['归因买入日']} | {r['事件ID']} | {r['代码']} {r['简称']} | {r['类别']} | "
                         f"{money[0]} | {money[1]} |")
    lines.extend(['', '## 是否集中在少数日期', '',
                  '按实际买入日合并同日配对，按每日净差绝对值降序取前两日。保留原有仓位路径，只在账面减去对应贡献。'
                  '余下金额用于观察集中性，无法代表删去这些交易后重新模拟的结果。', '',
                  '| 时期 | 滑点 | 第一日及净差（元） | 第二日及净差（元） | 扣首日余差（元） | 扣两日余差（元） | 扣两日后少重亏（笔） |',
                  '|---|---|---:|---:|---:|---:|---:|'])
    for w, s, part in cases:
        (d1, a, x), (d2, b, y) = concentration(part)[:2]
        delta = total(part, '净差元')
        remaining = int(total(part, '少重亏笔数')) - x - y
        lines.append(f'| {w} | {s} | {d1} {a:+.2f} | {d2} {b:+.2f} | {delta-a:+.2f} | {delta-a-b:+.2f} | {remaining} |')
    review = windows['2026']
    fraction = fsum(a for _, a, _ in concentration(review)[:2]) / total(review, '净差元')
    segments = '，'.join(f"{k} 为 {total(v, '净差元'):+.2f} 元" for k, v in groups(review, '分段').items())
    lines.extend(['', f'常规滑点下，2026 年 {segments}。10 月 27 日和 8 月 18 日合计贡献两段净差的 '
                  f'{fraction:.1%}，扣掉两日后仍有改善。2024 年 9 月 10 日被挡的德福科技一笔交易，'
                  '错过的净盈利已超过全期净差的绝对值。两期结果都容易受少数交易日影响。', '',
                  '逐段核对了信号、实际买卖流水、到账现金、净盈亏、重亏和超时笔数。所有差额在未舍入时计算，'
                  '表内四舍五入到分。双倍滑点独立配对，两个滑点情景共享市场样本。历史重建的交易日历不能保证未来如期卖出。', '',
                  f'[全部信号与三组执行明细]({CSV_NAME}) · [原分段结果](分段结果.csv) · [原复核说明](退出余量复核.md)'])
    return '\n'.join(lines) + '\n'


def write_once(path, payload):
    if path.exists():
        if path.read_bytes() != payload:
            raise ValueError('Existing attribution differs: ' + str(path))
    else:
        with path.open('xb') as stream:
            stream.write(payload)


def main():
    rows = list(load_rows())
    table = io.StringIO(newline='')
    writer = csv.DictWriter(table, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    markdown = report(rows)
    write_once(DIRECTORY / CSV_NAME, table.getvalue().encode('utf-8-sig'))
    write_once(DIRECTORY / REPORT_NAME, markdown.encode('utf-8'))
    print(len(rows), 'paired signal rows verified')


if __name__ == '__main__':
    main()
