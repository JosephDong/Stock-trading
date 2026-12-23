"""Daily R1 allocation on previously observed samples. No fitting or market downloads."""
from collections import Counter
from datetime import datetime, timedelta
from math import isclose, isfinite
from pathlib import Path
from random import Random
from shutil import copyfile
from statistics import mean
from subprocess import check_output
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import NamedTuple
import platform

import numpy as np

from ashare_event.common import CHINA, ROOT, digest, parse_time, read_json, write_csv, write_json
from ashare_event.incremental_cycle import fingerprint
from ashare_event.v4_model import decide
from scripts.v5_data import OUT, PLAN, division
from scripts.v5_open import decision_time
from scripts.v5_test import verify_access
from scripts.v5_train import SETTINGS, replay

CAP = ROOT / 'runs/20261223-v6-cap'
HERE = ROOT / 'runs/20261223-v6-daily'
CALIBRATION = SETTINGS[0]['development_folds'][0]
SEEDS = tuple(range(20261223, 20261223 + 32))
FIRST, TOP, RANDOM, ORIGINAL = '最早', '最高分', '随机', '原R1'
COSTS = ('正常', '双倍滑点')


class Signal(NamedTuple):
    at: datetime
    published: datetime
    key: tuple
    score: float


def first_slots(selected, scores, calendar, rule):
    """Form the earliest simultaneous set per day. No price or fill data enter."""
    values = {(s['id'], s['code']): s['score'] for s in scores}
    groups, audit = {}, []
    for event in selected:
        published = parse_time(event['published_at'])
        at = decision_time(published, calendar, rule['entry_minutes'], rule['open_wait'])
        if not published <= parse_time(event['modified_at']) <= at:
            raise ValueError('News revision not observable at submission')
        expired = at >= published + timedelta(hours=rule['entry_signal_hours'])
        for c in event['candidates']:
            key = event['id'], c['code']
            signal = Signal(at, published, key, values[key])
            if not isfinite(signal.score):
                raise ValueError('Invalid score')
            audit.append((signal, expired))
            if not expired:
                groups.setdefault(at.date(), []).append(signal)
    slots = {}
    for day, group in sorted(groups.items()):
        first = min(s.at for s in group)
        slots[day] = sorted((s for s in group if s.at == first), key=lambda s: (s.published, s.key))
    return slots, audit


def pick(pool, policy, seed=None):
    # Stable tie-break and independent draws by date, including when earlier days change.
    if policy == FIRST:
        return pool[0]
    if policy == TOP:
        return max(pool, key=lambda s: s.score)
    if policy == RANDOM and seed is not None:
        return Random('%d/%s' % (seed, pool[0].at.date())).choice(pool)
    raise ValueError('Unknown policy or missing seed')


def blocks(split):
    # division writes coverage. Redirect every split, including the locked V5 evaluation.
    with TemporaryDirectory(dir=str(HERE)) as tmp:
        if split == 'blind':
            for p in OUT.glob('*.json'):
                copyfile(p, Path(tmp) / p.name)
        rows, prices, calendar, left, end = division(split, Path(tmp))
    starts = list(map(parse_time, SETTINGS[0]['development_folds'])) if split == 'train' else [left]
    for start, stop in zip(starts, starts[1:] + [end]):
        name = start.date().isoformat() if split == 'train' else split
        upper = stop if split == 'blind' else stop - timedelta(days=PLAN['reserve_days'])
        events = [e for e in rows if start <= parse_time(e['published_at']) < upper]
        yield name, (events, prices, calendar, start, stop)


def verify_account(result, path):
    past = read_json(path)
    for field in ('ledger', 'selected', 'trades', 'events', 'daily_equity', 'metrics'):
        if digest(result[field]) != digest(past[field]):
            raise ValueError('Reproduction failed: %s / %s' % (path, field))
    return digest(result['ledger'])


def outcome(event, trade, signal):
    filled = trade is not None
    if filled != (event['status'] == 'closed'):
        raise ValueError('Entry status and closed trades disagree')
    blocked = event['blocked_buy_observations']
    # Expiration is checked before a new attempt. Capacity rejection ends an attempt.
    retries = max(0, blocked - int(event['status'] == 'unfilled'))
    if filled:
        order = parse_time(trade['entry_order_at'])
        if order < signal.at or parse_time(trade['entry_at']) != order + timedelta(minutes=5):
            raise ValueError('Unexpected execution clock')
    return dict(状态=event['status'], 原因=event['reason'], 买入受阻次数=blocked, 重试次数=retries,
                重试成交=int(filled and blocked > 0), 跨日成交=int(filled and order.date() > signal.at.date()),
                成交下单时刻=trade['entry_order_at'] if filled else '', 成交=int(filled),
                实投=trade['entry_cash'] if filled else 0., 净盈亏=trade['net_profit'] if filled else 0.,
                重亏=int(filled and trade['return_on_deployed_cash'] <= -SETTINGS[0]['risk_minimum']))


def summarize(result, signals):
    m = result['metrics']
    if m['open_positions'] or not m['marking_complete'] or m['missing_or_partial']:
        raise ValueError('Incomplete account')
    trades = {(t['news_id'], t['code']): t for t in result['trades']}
    details = {}
    for e in result['events']:
        key = e['news_id'], e['code']
        details[key] = outcome(e, trades.get(key), signals[key])
    if set(details) != set(signals) or set(result['selected']) != set(signals):
        raise ValueError('Admission changed')
    missed = Counter(d['原因'] for d in details.values() if not d['成交'])
    entries = Counter(t['entry_at'][:10] for t in trades.values())
    totals = {k: sum(d[k] for d in details.values()) for k in
              ('成交', '实投', '净盈亏', '重亏', '买入受阻次数', '重试次数', '重试成交', '跨日成交')}
    if (not isclose(totals['净盈亏'], m['closed_net_profit'], abs_tol=1e-7)
            or totals['重亏'] != m['severe_loss_trades'] or totals['成交'] + sum(missed.values()) != len(signals)):
        raise ValueError('Outcome totals disagree')
    info = dict(新信号=len(signals), **totals, 未成交=sum(missed.values()), 未成交原因=dict(missed),
                重试信号=sum(d['重试次数'] > 0 for d in details.values()), 单日最多买入=max(entries.values(), default=0),
                重亏金额=m['severe_amount'], 持仓元日=sum(d['market_value'] for d in result['daily_equity']),
                最大回撤=m['max_drawdown'], 含滑点交易成本=sum(t['fees'] for t in trades.values()),
                滑点成本=sum(r.get('slippage_cost', 0.) for r in result['ledger']), 流水摘要=digest(result['ledger']))
    return info, details


def screen(selected, allowed):
    kept = []
    for event in selected:
        candidates = [c for c in event['candidates'] if (event['id'], c['code']) in allowed]
        if candidates:
            kept.append({**event, 'candidates': candidates})
    return kept


def run_block(name, part, accounts, pairs, candidates):
    folder = OUT if name == 'blind' else OUT / 'folds' / name
    model = read_json(folder / ('model.json' if name == 'blind' else 'R1_model.json'))
    reference = folder / ('blind_R1.json' if name == 'blind' else 'R1.json')
    if (model['family'] != 'R1' or parse_time(model['last_outcome']) >= part[3]
            or model['rule']['open_wait'] or model['rule']['entry_minutes'] != PLAN['delay']):
        raise ValueError('R1 or training cutoff changed')
    selected, scores = decide(part[0], model, 'fitted', SETTINGS[0]['account']['max_stocks_per_event'])
    slots, audit = first_slots(selected, scores, part[2], model['rule'])
    original = {s.key: s for s, expired in audit}
    policies = [(FIRST, None), (TOP, None)] + [(RANDOM, seed) for seed in SEEDS]
    plans = {(p, seed): [pick(pool, p, seed) for pool in slots.values()] for p, seed in policies}
    counts = Counter(s.key for seed in SEEDS for s in plans[RANDOM, seed])
    for s, expired in audit:
        group = slots.get(s.at.date(), [])
        status = '已过期' if expired else ('首时点' if s in group else '当日稍后')
        candidates.append(dict(阶段=name, 下单时刻=s.at.isoformat(), 发布=s.published.isoformat(),
                               新闻=s.key[0], 代码=s.key[1], 得分=s.score, 资格=status, 随机入选次数=counts[s.key]))
    parity = dict(阶段=name, 开始=part[3], 截止不含=part[4], 模型=digest(model), 原信号=digest(sorted(original)),
                  首时点日数=len(slots), 有选择日数=sum(len(g) > 1 for g in slots.values()))
    for stress, cost in enumerate(COSTS):
        raw = replay(part, model, stress=bool(stress))
        if not stress:
            parity['V5原账'] = verify_account(raw, reference)
            parity['前次原账'] = verify_account(raw, CAP / 'accounts' / (name + '_0.json'))
        base, _ = summarize(raw, original)
        accounts.append(dict(阶段=name, 成本=cost, 策略=ORIGINAL, 种子=None, **base))
        outcomes, cache = {}, {}
        for (policy, seed), plan in plans.items():
            allowed = {s.key: s for s in plan}
            if len(allowed) != len(slots):
                raise ValueError('Daily slot budget changed')
            key = tuple(allowed)
            if key not in cache:
                result = replay((screen(selected, allowed), *part[1:]), model, stress=bool(stress))
                if policy == FIRST and not stress:
                    parity['前次首信号'] = verify_account(result, CAP / 'accounts' / (name + '_1.json'))
                cache[key] = summarize(result, allowed)
            info, details = cache[key]
            outcomes[policy, seed] = {s.at.date(): details[s.key] for s in plan}
            accounts.append(dict(阶段=name, 成本=cost, 策略=policy, 种子=seed, **info))
        for day, pool in slots.items():
            first, top = pick(pool, FIRST), pick(pool, TOP)
            row = dict(阶段=name, 成本=cost, 日期=day.isoformat(), 时点=first.at.strftime('%H:%M'),
                       候选数=len(pool), 换选=int(first.key != top.key))
            for policy, choice in ((FIRST, first), (TOP, top)):
                data = dict(新闻=choice.key[0], 代码=choice.key[1], 得分=choice.score, **outcomes[policy, None][day])
                row.update({policy + k: v for k, v in data.items()})
            row['配对差额'] = row['最高分净盈亏'] - row['最早净盈亏']
            for k in ('净盈亏', '成交', '重亏', '重试次数'):
                row['随机均值' + k] = mean(outcomes[RANDOM, seed][day][k] for seed in SEEDS)
            pairs.append(row)
    return parity


def old_coverage():
    return {str(p.relative_to(ROOT)): fingerprint(p) for folder in (OUT, CAP)
            for p in folder.glob('coverage_*.json')}


def collect():
    t = perf_counter()
    HERE.mkdir(exist_ok=True)
    if verify_access()['status'] != 'complete':
        raise PermissionError('Only previously opened results are permitted')
    coverage = old_coverage()
    meta = dict(run=HERE.name, started=datetime.now(CHINA), command='python -m scripts.v6_daily',
                commit=check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT).decode().strip(),
                dirty=bool(check_output(['git', 'status', '--porcelain'], cwd=ROOT)),
                python=platform.python_version(), numpy=np.__version__, seeds=SEEDS, device='CPU',
                inputs={p.name: fingerprint(p) for p in (OUT/'freeze.json', OUT/'access.json',
                                                          ROOT/'scripts/v6_cap.py')},
                coverage=coverage, calibration=CALIBRATION, blocks=[])
    accounts, pairs, candidates = [], [], []
    for split in [*PLAN['development'], 'blind']:
        for name, part in blocks(split):
            meta['blocks'].append(run_block(name, part, accounts, pairs, candidates))
            print(name, 'verified', round(perf_counter() - t, 1), flush=True)
            del part
    if coverage != old_coverage():
        raise ValueError('Archived coverage changed')
    write_csv(HERE/'分段账户.csv', accounts)
    write_csv(HERE/'每日对照.csv', pairs)
    write_csv(HERE/'候选信号.csv', candidates)
    meta.update(elapsed=perf_counter()-t, script=fingerprint(Path(__file__)),
                tests=fingerprint(ROOT/'tests/test_v6_daily.py'))
    write_json(HERE/'复核记录.json', meta)
    return accounts, pairs, candidates


def total(rows, key):
    return sum(r[key] for r in rows)


def aggregate(accounts, cost, policy):
    rows = [r for r in accounts if r['成本'] == cost and r['策略'] == policy]
    n = len(SEEDS) if policy == RANDOM else 1
    if len(rows) != 6 * n or len({(r['阶段'], r['种子']) for r in rows}) != len(rows):
        raise ValueError('Unexpected fold or seed count')
    keys = ('新信号', '成交', '未成交', '重试信号', '重试次数', '重试成交', '跨日成交', '重亏', '重亏金额',
            '实投', '持仓元日', '含滑点交易成本', '滑点成本', '净盈亏')
    values = {k: total(rows, k)/n for k in keys}
    return dict(成本=cost, 策略=policy, **values, 重亏率=values['重亏']/values['成交'],
                万元持仓日盈亏=10000*values['净盈亏']/values['持仓元日'],
                单日最多买入=max(r['单日最多买入'] for r in rows))


def report(accounts, pairs, candidates):
    accounts, pairs, candidates = ([r for r in rows if r['阶段'] != CALIBRATION]
                                   for rows in (accounts, pairs, candidates))
    summary = {(c, p): aggregate(accounts, c, p) for c in COSTS for p in (FIRST, TOP, RANDOM, ORIGINAL)}
    write_csv(HERE/'账户汇总.csv', list(summary.values()))
    base = COSTS[0]
    early, top, rand = (summary[base, p] for p in (FIRST, TOP, RANDOM))
    days = [r for r in pairs if r['成本'] == base]
    contested = [r for r in days if r['候选数'] > 1]
    changed = [r for r in days if r['换选']]
    both = [r for r in changed if r['最早成交'] and r['最高分成交']]
    single = [r for r in changed if r['最早成交'] != r['最高分成交']]
    diff = top['净盈亏'] - early['净盈亏']
    extremes = sorted(changed, key=lambda r: -r['配对差额'])[:2]
    status = Counter(r['资格'] for r in candidates)
    for (cost, policy), row in summary.items():
        if policy == ORIGINAL:
            continue
        matched = [r for r in pairs if r['成本'] == cost]
        prefix = '随机均值' if policy == RANDOM else policy
        if (row['新信号'] != len(matched) or
                any(not isclose(row[k], total(matched, prefix + k), abs_tol=1e-7) for k in ('净盈亏', '成交', '重亏'))):
            raise ValueError('Daily comparison does not reconcile with accounts')
    text = [
        '# 每日只收一个信号，最早与最高分各表现如何？', '',
        '后六段合计，最高分方案亏损 %.2f 元，比最早方案少亏 %.2f 元，比随机均值少亏 %.2f 元。'
        '折算到每万元持仓一天，最高分方案亏损 %.2f 元，随机均值亏损 %.2f 元。'
        '最高分和最早方案选股不同的 %d 天中，只有 %d 天双方都成交，这些天的净差额合计 %+.2f 元。'
        '现有记录不足以确认按分数排序有稳定优势。' %
        (-top['净盈亏'], diff, top['净盈亏']-rand['净盈亏'], -top['万元持仓日盈亏'], -rand['万元持仓日盈亏'],
         len(changed), len(both), total(both, '配对差额')), '',
        '## 何时可以选', '',
        '使用已观察的 V5 各期 R1 权重、门槛及每条新闻最多三只的原入选清单。'
        '2024 年 6 月起的首段只用于校准及核对，其余六段从 2024 年 9 月起，各自以 10 万元启动，金额直接相加。'
        '七段的原始流水、成交、入选、事件状态、每日权益及指标均已与 V5 及上次复核原账、首信号账逐项核对。'
        '批次名称 blind 沿用旧档标记，所有结果均为回顾性诊断。', '',
        '以新闻发布时间加 180 自然分钟后第一个可下单的五分钟区间起点为准。'
        '只比较每日最早时点已到时的新闻与股票组合。最早方案按发布时间、新闻编号和股票代码排序，最高分同分时沿用该顺序。'
        '随机方案在这一集合内等概率抽一个，按种子和日期分别抽取。'
        '沿用原快照与发布时间假设，校验改稿时间不晚于下单时点。实际新闻接收延迟仍无法从全部旧批次还原。', '',
        '后六段 R1 入选 %d 个组合，其中 %d 个下单前已过期，%d 个在当日名额确定后才到时，'
        '其余 %d 个分布在 %d 天。%d 天只有一个候选，%d 天可选，其中 %d 天两种规则选中不同组合。' %
        (len(candidates), status['已过期'], status['当日稍后'], status['首时点'], len(days),
         len(days)-len(contested), len(contested), len(changed)), '',
        '## 账户表现', '',
        '每日一个新名额，预算上限 1 万元。未成交不递补。原 R1 无每日限制，仅供核账。'
        '重亏指单笔净亏损达到实际投入的 5%。收盘持仓市值按交易日相加得到持仓元日，平仓日盘中时长未计入。'
        '成本含税费与滑点。正常和压力回放的单边滑点分别为 0.1% 和 0.2%，两次使用同一选择清单。', '',
        '| 滑点场景 | 方案 | 成交 | 重亏 | 重亏率 | 累计投入元 | 持仓元日 | 成本元 | 净盈亏元 | 每万元持仓日盈亏元 |',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for (cost, policy), r in summary.items():
        fmt = '%.2f' if policy == RANDOM else '%d'
        text.append('| %s | %s | %s | %s | %.2f%% | %.0f | %.0f | %.2f | %.2f | %.2f |' %
                    (cost, '随机均值' if policy == RANDOM else policy, fmt % r['成交'], fmt % r['重亏'], r['重亏率']*100,
                     r['实投'], r['持仓元日'], r['含滑点交易成本'], r['净盈亏'], r['万元持仓日盈亏']))
    text += ['', '随机行取 %d 组完整账户的均值，重亏率用汇总重亏数除以汇总成交数。'
             '种子从 %d 到 %d。相同选择的账户复用同次回放结果。以下随机范围只描述抽签差异，不能估计未来收益区间。'
             % (len(SEEDS), min(SEEDS), max(SEEDS)), '']
    for cost in COSTS:
        random_rows = [r for r in accounts if r['成本'] == cost and r['策略'] == RANDOM]
        pnl = [total([r for r in random_rows if r['种子'] == s], '净盈亏') for s in SEEDS]
        wins = sum(x > summary[cost, TOP]['净盈亏'] for x in pnl)
        text.append('- %s下，随机净盈亏从 %.2f 至 %.2f 元，中位数 %.2f 元，%d 组高于最高分方案。'
                    % ('正常滑点' if cost == base else cost, min(pnl), max(pnl), np.median(pnl), wins))
    text += ['', '分段净盈亏均按正常滑点计算。', '',
             '| 阶段 | 有多个候选的天数 | 换选天数 | 最早元 | 最高分元 | 随机均值元 | 最高分减最早元 |',
             '|---|---:|---:|---:|---:|---:|---:|']
    for name in dict.fromkeys(r['阶段'] for r in days):
        group = [r for r in days if r['阶段'] == name]
        text.append('| %s | %d | %d | %.2f | %.2f | %.2f | %+.2f |' %
                    (name, sum(r['候选数'] > 1 for r in group), total(group, '换选'), total(group, '最早净盈亏'),
                     total(group, '最高分净盈亏'), total(group, '随机均值净盈亏'), total(group, '配对差额')))
    text += ['', '## 哪些日子产生了差异', '',
             '按新信号所属日期归集完整交易净额，未成交记零。下表使用正常滑点，差额等于最高分减最早。'
             '账户资金、股数取整和持仓会影响后续交易，即使两组当天选中同一只股票，净额也可能不同。', '',
             '| 范围 | 天数 | 最早元 | 最高分元 | 随机均值元 | 配对差额元 | 高于 / 持平 / 低于最早 |',
             '|---|---:|---:|---:|---:|---:|---:|']
    for label, group in [('只有一个候选', [r for r in days if r['候选数'] == 1]), ('有多个候选', contested),
                         ('其中换选', changed), ('换选且双方成交', both), ('换选且一方成交', single),
                         ('换选且都未成交', [r for r in changed if not r['最早成交'] and not r['最高分成交']])]:
        deltas = [round(r['配对差额'], 8) for r in group]
        text.append('| %s | %d | %.2f | %.2f | %.2f | %+.2f | %d / %d / %d |' %
                    (label, len(group), total(group, '最早净盈亏'), total(group, '最高分净盈亏'),
                     total(group, '随机均值净盈亏'), total(group, '配对差额'),
                     sum(d > 0 for d in deltas), deltas.count(0.), sum(d < 0 for d in deltas)))
    text += ['', '有多个候选的交易日，最早与最高分分别重亏 %d 笔和 %d 笔。'
             '差额最大的两天为 %s，合计 %+.2f 元。若只从总差额中扣除这两天的贡献，余下 %+.2f 元。'
             '这一算术分解保留原账户路径，只用于说明集中程度。' %
             (total(contested, '最早重亏'), total(contested, '最高分重亏'),
              '、'.join(r['日期'] for r in extremes), total(extremes, '配对差额'), diff-total(extremes, '配对差额')),
             '', '## 未成交与重试', '',
             '交易区间结束才确认成交。行情受阻后原信号可在有效期内继续尝试，最多至首次可下单后 24 小时且受发布后 168 小时限制。'
             '到期检查不算重试，原信号重试不另占新名额。以下按正常滑点统计。', '']
    for policy, row in ((FIRST, early), (TOP, top)):
        missed = Counter(r[policy+'原因'] for r in days if not r[policy+'成交'])
        text.append('- %s方案未成交 %d 个，其中预算或现金不足最低买入量 %d 个，到期 %d 个。'
                    '%d 个信号共重试 %d 次，重试后成交 %d 个，跨日成交 %d 个。' %
                    (policy, row['未成交'], missed['cash_or_budget_below_minimum_lot'], missed['entry_expired'],
                     row['重试信号'], row['重试次数'], row['重试成交'], row['跨日成交']))
    text += ['', '## 复核材料', '',
             '在具备原始本地归档的项目根目录，将 src 与项目根目录加入 PYTHONPATH 后运行 '
             '`python -m scripts.v6_daily`。运行 `python -m unittest discover -s tests -p test_v6_daily.py` 可复核合成边界案例。', '',
             '[账户汇总](账户汇总.csv) · [分段账户及种子](分段账户.csv) · [每日对照](每日对照.csv) · '
             '[候选信号](候选信号.csv) · [复核记录](复核记录.json)']
    (HERE/'每日名额复核.md').write_text('\n'.join(text) + '\n', encoding='utf8')


if __name__ == '__main__':
    report(*collect())
