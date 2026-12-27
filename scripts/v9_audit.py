"""Offline V9 receipt, signal and account reconciliation. No market client or refit."""
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from datetime import timedelta
from math import isclose, isfinite

from ashare_event.backtest import commission, first_market_open
from ashare_event.common import parse_time, read_json, write_csv, write_json
from ashare_event.incremental_cycle import account_audit, fingerprint
from ashare_event.strategy_a_v2 import predict_candidate
from scripts.v6_data import SPLITS, SETTINGS, bounds
from scripts.v7_rules import _reconcile
from scripts.v8_training import rule
from scripts.v9_data import OUT, PLAN, access, inputs

NAMES = ('base', 'refit', 'lag', 'all')
KEYS = tuple(n + suffix for n in NAMES for suffix in ('', '_stress'))
CFG, EXEC, _ = SETTINGS
LIMIT = CFG['risk_minimum']
BAR = timedelta(minutes=5)
CEILING = timedelta(hours=144)
RULE = rule('observed')


def check(condition, message):
    if not condition:
        raise ValueError(message)


def close(actual, expected, name):
    check(type(actual) in (int, float) and isfinite(actual) and isclose(actual, expected, abs_tol=1e-7, rel_tol=0),
          f'{name} mismatch: {actual} vs {expected}')


def pair(row):
    return row['news_id'], row['code']


def index(rows):
    result = {pair(r): r for r in rows}
    check(len(result) == len(rows), 'Duplicate news/stock pair')
    return result


def universe(events, coverage, labels, split):
    left, right = bounds(split)
    pairs = {}
    check(len({e['id'] for e in events}) == len(events), 'Duplicate news')
    for e in events:
        pub, at = map(parse_time, (e['published_at'], e['anchor']))
        edit = parse_time(e.get('modified_at', e['published_at']))
        check(e['split'] == split and left <= pub <= edit <= min(at, pub + BAR)
              and pub.date() == at.date() and at <= pub + timedelta(minutes=90)
              and at < right - timedelta(days=PLAN['reserve_days']), 'Invalid publication or observation time')
        for c in e['candidates']:
            key = e['id'], c['code']
            check(key not in pairs, 'Repeated candidate')
            pairs[key] = e, c
    check(pairs.keys() == coverage.keys() == labels.keys(), 'Candidate, coverage or label mismatch')
    unresolved = {uid for (uid, _), r in labels.items() if r['status'] != 'mature'}
    for key, (e, c) in pairs.items():
        r, cov = labels[key], coverage[key]
        check(r['published_at'] == e['anchor'] and r['source_published_at'] == e['published_at']
              and r['event_group'] == e['event_group'] and r['name'] == c['name'], 'Label source mismatch')
        check(r['complete_event'] == (e['id'] not in unresolved), 'Incomplete group marked complete')
        if cov['status'] == 'missing':
            check(r['status'] == 'missing_market_data' and cov['reason'], 'Missing coverage mismatch')
            continue
        anchor = parse_time(e['anchor'])
        through = parse_time(cov['price_through'])
        gaps = cov['gap_days']
        check(cov['status'] == ('partial' if gaps else 'available') and cov['bars'] > 0
              and anchor.date() <= through.date() < right.date(), 'Incorrect market coverage')
        until = parse_time(r['observed_until'])
        if r['status'] == 'pending_or_boundary':
            continue
        check(anchor <= until < right and until.date() <= through.date(), 'Outcome outside period')
        partial = any(anchor.date() <= parse_time(d).date() <= until.date() for d in gaps)
        check(r['status'] == ('partial_market_data' if partial else 'mature'), 'Label coverage mismatch')
        if partial:
            continue
        check(r['severe'] == (r['deployed_return'] <= -LIMIT), 'Label severity mismatch')
        if r['label_status'] == 'closed':
            entry, exit_at = map(parse_time, (r['label_entry_at'], r['label_exit_at']))
            check(entry >= anchor + 2*BAR and entry.date() < exit_at.date() and exit_at == until
                  and r['entry_cash'] > 0, 'Invalid isolated trade time')
        else:
            check(r['label_status'] == 'unfilled' and not r['label_entry_at'] and not r['label_exit_at']
                  and not r['entry_cash'] and not r['deployed_return'], 'Invalid unfilled label')
    return pairs


def check_scores(scores, model, pairs, labels):
    """Unresolved labels have no enriched features, so only their threshold is checkable."""
    for s in scores:
        key = s['id'], s['code']
        check(key in pairs and isfinite(s['score']), 'Unknown or invalid score')
        candidate = pairs[key][1]
        check(s['eligible'] == candidate['eligible'], 'Eligibility differs from event')
        if model is None:
            check(s['threshold'] is None, 'Unexpected threshold on all candidates')
            close(s['score'], candidate['expert_score'], 'expert score')
        else:
            close(s['threshold'], model['threshold'], 'model threshold')
            if labels[key]['status'] == 'mature':
                close(s['score'], predict_candidate(labels[key], model), 'model score')


def check_selection(account, pairs, coverage):
    selected = list(map(tuple, account['selected']))
    scores = {(s['id'], s['code']): s for s in account['scores']}
    check(len(scores) == len(account['scores']) and scores.keys() == pairs.keys(), 'Invalid score set')
    ranked = defaultdict(list)
    for (uid, code), s in scores.items():
        if s['eligible'] and (s['threshold'] is None or s['score'] >= s['threshold']):
            ranked[uid].append((-s['score'], code))
    expected = {(uid, code) for uid, group in ranked.items()
                for _, code in sorted(group)[:CFG['account']['max_stocks_per_event']]}
    check(len(selected) == len(expected) and set(selected) == expected, 'Selection differs from scores')
    gaps = [k for k in selected if coverage[k]['status'] != 'available']
    check(list(map(tuple, account['incomplete'])) == gaps, 'Selected price gaps differ')
    events = index(account['events'])
    check(events.keys() == {k for k in selected if coverage[k]['status'] != 'missing'},
          'Signal without corresponding account event')
    counts = Counter(uid for uid, _ in selected)
    trades = index(account['trades'])
    check(trades.keys() == {k for k, r in events.items() if r['status'] in ('closed', 'open_at_data_end')},
          'Trade without corresponding filled signal')
    for key, r in events.items():
        e, c = pairs[key]
        for row in ([r, trades[key]] if key in trades else [r]):
            check(row['status'] == r['status'] and row['title'] == e['title'] and row['name'] == c['name']
                  and row['split'] == e['split'] and row['event_group'] == e['event_group']
                  and row['source_published_at'] == e['published_at'] and row['anchor'] == e['anchor']
                  and parse_time(row['published_at']) == parse_time(e['anchor'])
                  and row['rule_id'] == RULE['id'], 'Trade or event source mismatch')
            close(row['budget'], CFG['account']['event_budget']/counts[e['id']], 'event budget')
    return events, trades


def check_ledger(account, trades, slots, end, stress):
    account_audit(account)
    sales = _reconcile(account)
    ledger = account['ledger']
    check(ledger[-1]['action'] == 'end_mark' and parse_time(ledger[-1]['at']) == end, 'Wrong end mark')
    slip = CFG['stress_slippage'] if stress else EXEC['slippage']
    past, cash, held, peak = None, CFG['account']['initial_cash'], set(), 0
    blocked, day_end = Counter(), {}
    for row in ledger[:-1]:
        at, action, code = parse_time(row['at']), row['action'], row['code']
        check(at in slots and (past is None or at >= past), 'Non-market or out-of-sequence fill')
        if at != past:
            past, free, occupied = at, cash, held.copy()
        check(pair(row) in trades, 'Unmatched ledger row')
        t = trades[pair(row)]
        cash = row['cash']
        if action == 'sell_blocked':
            check(code in held and at.date() > parse_time(t['entry_at']).date(), 'Invalid sell attempt')
            blocked[pair(row)] += 1
            continue
        check(action in ('buy', 'sell') and row['raw_price'] > 0, 'Invalid fill')
        shares = row['quantity'] if action == 'buy' else row['equivalent_raw_shares']
        check(0 < shares <= row['capacity_shares'] + 1e-8, 'Over capacity')
        gross = shares * row['raw_price']
        close(row['gross'], gross, 'fill amount')
        close(row['slippage_cost'], gross*slip, 'slippage')
        tax = EXEC['sell_stamp_duty'] if action == 'sell' else 0
        close(row['fee'], commission(gross, EXEC) + gross*(tax + EXEC['transfer_fee_rate'] + slip), 'fee')
        if action == 'buy':
            free -= row['reserved_cash']
            check(code not in occupied and len(occupied) < CFG['account']['max_positions']
                  and free >= -1e-7 and gross + row['fee'] <= row['reserved_cash'] + 1e-7
                  and row['reserved_cash'] <= t['budget'] + 1e-7, 'Invalid interval reservation')
            occupied.add(code)
            held.add(code)
            peak = max(peak, len(held))
            check(t['entry_price'] == row['raw_price'] and shares == t['quantity'], 'Wrong buy details')
            close(t['entry_cost'], gross, 'buy amount')
        elif row['remaining_equivalent_units'] <= 1e-8:
            held.remove(code)
        day_end[at.date().isoformat()] = cash, len(held)
    check(all(count <= trades[k]['blocked_sell_observations'] for k, count in blocked.items()),
          'Missing blocked observations')
    check(peak == account['metrics']['max_positions'], 'Peak holdings mismatch')
    cash, count = CFG['account']['initial_cash'], 0
    for day in account['daily_equity']:
        cash, count = day_end.get(day['date'], (cash, count))
        close(day['cash'], cash, 'daily cash')
        check(day['positions'] == count, 'Daily holdings mismatch')
        if count == 0:
            close(day['market_value'], 0, 'flat account value')
    return sales


def check_trade(t, event, fills, days, ticks, end):
    entry, order, anchor = map(parse_time, (t['entry_at'], t['entry_order_at'], t['anchor']))
    deadline = entry + CEILING
    scheduled = ticks[bisect_right(ticks, deadline)-1] if days[-1] >= deadline.date() else deadline
    next_day = next((d for d in days if d > entry.date()), None)
    check(order >= anchor + BAR and entry == order + BAR and entry <= parse_time(event['entry_expiry'])
          and entry < anchor + timedelta(hours=RULE['entry_signal_hours'])
          and event['entry_at'] == t['entry_at'] and event['quantity'] == t['quantity'], 'Invalid buy clock')
    check(parse_time(t['exit_deadline']) == deadline and parse_time(t['scheduled_exit_at']) == scheduled,
          'Wrong 144h schedule')
    check(t['earliest_sell_date'] == (next_day.isoformat() if next_day else None), 'Wrong T+1 calendar')
    closed = t['status'] == 'closed'
    final = parse_time(t['exit_at']) if closed else end
    reason = t['exit_reason'] if closed else t['pending_exit_reason']
    check(len(fills) == t['exit_fills'] and reason == event['reason']
          and all(f['reason'] == reason for f in fills), 'Wrong sale count or reason')
    close(t['fees'], t['entry_fee'] + sum(f['fee'] for f in fills), 'trade fees')
    profit = sum(f['gross'] - f['fee'] for f in fills) - t['entry_cash']
    if closed:
        check(fills and t['exit_at'] == event['exit_at'] == fills[-1]['at']
              and t['exit_price'] == fills[-1]['raw_price'], 'Wrong final execution')
        trigger = parse_time(t['trigger_at'])
        if reason == 'holding_deadline':
            # An order for the purchase interval itself cannot be submitted retroactively.
            check(trigger == ticks[max(bisect_right(ticks, entry), bisect_left(ticks, scheduled))] - BAR,
                  'Wrong deadline trigger')
        else:
            check(reason in ('take_profit', 'stop_loss') and entry < trigger < scheduled, 'Bad exit trigger')
        first = max(trigger + BAR, parse_time(next_day).replace(hour=9, minute=35))
        attempts = bisect_right(ticks, final) - bisect_left(ticks, first)
        check(first <= parse_time(fills[0]['at']) and len({f['at'] for f in fills}) == len(fills)
              and attempts == len(fills) + t['blocked_sell_observations'], 'Unexplained sale delay')
        check(t['exit_delayed_beyond_holding_limit'] == (final > deadline), 'Bad delay flag')
        close(t['deadline_delay_hours'], max(0, (final-deadline).total_seconds()/3600), 'delay')
        close(t['holding_hours'], (final-entry).total_seconds()/3600, 'holding hours')
        close(t['net_profit'], profit, 'closed profit')
        close(event['net_profit'], profit, 'event profit')
        close(t['return_on_deployed_cash'], profit/t['entry_cash'], 'deployed return')
        close(t['net_return'], profit/t['budget'], 'budget return')
    else:
        check(t['net_profit'] is None and t['net_return'] is None and entry <= parse_time(t['mark_at']) <= end,
              'Unresolved trade treated as settled')
        close(t['unrealized_and_realized_profit'], profit + t['marked_value'], 'marked profit')
    causes = []
    if final > deadline:
        if not next_day or next_day > deadline.date():
            causes.append('T+1及休市')
        if t['blocked_sell_observations']:
            causes.append('卖出受阻')
        if len(fills) > int(closed):
            causes.append('分批卖出')
        check(causes, 'Unexplained 144h overrun')
    return '、'.join(causes)


def detail(name, source, t, fills, coverage, delay, end):
    closed = t['status'] == 'closed'
    final = parse_time(t['exit_at']) if closed else end
    profit = t['net_profit'] if closed else t['unrealized_and_realized_profit']
    return dict(分段=t['split'], 方案=name, 滑点情景='压力' if name.endswith('_stress') else '常规',
                新闻编号=t['news_id'], 新闻标题=source['title'], 来源=source.get('source'), 链接=source.get('url'),
                原发布时间=source['published_at'], 采样时间=source['anchor'],
                股票代码=t['code'], 股票名称=t['name'], 行情覆盖=coverage['status'], 状态=t['status'],
                买入下单时间=t['entry_order_at'], 买入时间=t['entry_at'], 买入价=t['entry_price'],
                买入股数=t['quantity'], 投入元=t['entry_cash'], 计划卖出时间=t['scheduled_exit_at'],
                持仓截止时间=t['exit_deadline'], 卖出触发=t.get('exit_reason', t.get('pending_exit_reason')),
                首次卖出下单时间=fills[0]['order_at'] if fills else None, 卖出时间=t.get('exit_at'),
                卖出成交次数=len(fills), 卖出受阻次数=t['blocked_sell_observations'],
                全部卖出成交时间=' | '.join(f['at'] for f in fills),
                持仓小时=(final-parse_time(t['entry_at'])).total_seconds()/3600,
                超过144小时=bool(delay), 延期原因=delay,
                延期小时=max(0, (final-parse_time(t['exit_deadline'])).total_seconds()/3600),
                费用含滑点元=t['fees'], 平仓净盈亏元=t['net_profit'], 未平仓估值盈亏元=None if closed else profit,
                投入收益率=profit/t['entry_cash'], 平仓重亏=profit/t['entry_cash'] <= -LIMIT if closed else None,
                未平仓估值重亏=None if closed else profit/t['entry_cash'] <= -LIMIT)


def audit_account(account, name, split, pairs, coverage):
    m = account['metrics']
    check(account['rule'] == RULE and account['assumptions']['execution_mode'] == 'interval_confirmed',
          'Wrong execution rule')
    left, right = bounds(split)
    end = right - timedelta(microseconds=1)
    daily = account['daily_equity']
    days = [parse_time(row['date']).date() for row in daily]
    check(days and days == sorted(set(days)) and left.date() <= days[0] <= days[-1] < right.date(),
          'Invalid calendar')
    ticks = [parse_time(d).replace(hour=h, minute=minute) + BAR*i for d in days
             for h, minute in ((9, 30), (13, 0)) for i in range(1, 25)]
    events, trades = check_selection(account, pairs, coverage)
    sales = check_ledger(account, trades, set(ticks), end, name.endswith('_stress'))
    rows = []
    for k, e in events.items():
        anchor = parse_time(e['anchor'])
        first = first_market_open(anchor + BAR, days)
        expiry = min(first + timedelta(hours=EXEC['entry_expiry_hours']),
                     anchor + timedelta(hours=RULE['entry_signal_hours'])) if first else anchor + BAR
        check(parse_time(e['entry_target']) == anchor + BAR and parse_time(e['entry_expiry']) == expiry,
              'Incorrect order window')
        if k in trades:
            t = trades[k]
            delay = check_trade(t, e, sales[k], days, ticks, end)
            rows.append(detail(name, pairs[k][0], t, sales[k], coverage[k], delay, end))
        else:
            check(e['status'] in ('skipped', 'unfilled') and e['reason'], 'Unexplained non-fill')
    initial = CFG['account']['initial_cash']
    peak, prev, drawdown = initial, initial, 0
    for d in daily:
        close(d['equity'], d['cash'] + d['market_value'], 'daily equity')
        close(d['daily_return'], d['equity']/prev - 1, 'daily return')
        prev, peak = d['equity'], max(peak, d['equity'])
        drawdown = min(drawdown, prev/peak - 1)
    close(prev, m['ending_equity'], 'last mark')
    severe = [r for r in rows if r['平仓重亏']]
    loss = -sum(r['平仓净盈亏元'] for r in severe)
    total = m['ending_equity']/initial - 1
    expected = dict(initial_cash=initial, signals=len(account['selected']), selected_pairs=len(events),
                    missing_or_partial=len(account['incomplete']), trading_days=len(days),
                    filled_events=len({uid for uid, _ in trades}), filled_trades=len(rows),
                    skipped_pairs=sum(e['status']=='skipped' for e in events.values()),
                    unfilled_pairs=sum(e['status']=='unfilled' for e in events.values()),
                    closed_net_profit=sum(r['平仓净盈亏元'] or 0 for r in rows),
                    severe_loss_trades=len(severe), severe_amount=loss,
                    severe_open_losses=sum(bool(r['未平仓估值重亏']) for r in rows),
                    blocked_sell_observations=sum(r['卖出受阻次数'] for r in rows),
                    partial_sell_fills=sum(r['卖出成交次数'] - int(r['状态']=='closed') for r in rows),
                    delayed_exits=sum(r['超过144小时'] and r['状态']=='closed' for r in rows),
                    same_day_entries=sum(r['原发布时间'][:10]==r['买入时间'][:10] for r in rows),
                    total_return=total, max_drawdown=drawdown,
                    risk_value=total-CFG['severe_loss_cost']*loss/initial-CFG['drawdown_cost']*abs(drawdown))
    for field, expected_value in expected.items():
        close(m[field], expected_value, field)
    check(m['marking_complete'] == (not any(p['stale'] for p in account['open_positions'])),
          'Inconsistent final marking')
    return dict(metrics=m, delay_reasons=dict(Counter(r['延期原因'] for r in rows if r['延期原因'])),
                open_over_144h=sum(r['超过144小时'] and r['状态']!='closed' for r in rows),
                max_holding_hours=max((r['持仓小时'] for r in rows), default=0),
                t1_violations=0), rows


def validate(split):
    folder = OUT / split
    receipt = read_json(folder/'receipt.json')
    keys = () if split == 'train' else KEYS
    required = {'market', 'coverage', 'labels', 'events', 'access'}
    if keys:
        required.update(('models', *keys))
    check(set(receipt['metrics']) == set(keys) and required <= receipt['files'].keys(), 'Incomplete receipt')
    for key, expected in receipt['files'].items():
        if not key.isidentifier() or fingerprint(folder/(key+'.json')) != expected:
            raise PermissionError(f'Invalid receipt for {split}/{key}')
    check(access(split) == read_json(folder/'access.json')['state'] == read_json(folder/'market.json')['state'],
          'Market access lock mismatch')
    events = inputs(split)
    labels = index(read_json(folder/'labels.json'))
    coverage = index(read_json(folder/'coverage.json'))
    pairs = universe(events, coverage, labels, split)
    accounts, rows = {}, []
    if keys:
        models = read_json(folder/'models.json')
        left = bounds(split)[0]
        for name in NAMES:
            model = None if name == 'all' else models[name]
            if name != 'all':
                check(parse_time(model['last_outcome']) < parse_time(model['cutoff']) <= left,
                      'Model outcome crosses cutoff')
            for suffix in ('', '_stress'):
                key = name + suffix
                a = read_json(folder/(key+'.json'))
                check(a['metrics'] == receipt['metrics'][key], 'Metrics differ from receipt')
                if suffix:
                    check((a['selected'], a['scores']) == normal, 'Stress modified signals')
                else:
                    check_scores(a['scores'], model, pairs, labels)
                    normal = a['selected'], a['scores']
                try:
                    accounts[key], details = audit_account(a, key, split, pairs, coverage)
                except ValueError as exc:
                    raise ValueError(f'{split}/{key}: {exc}') from exc
                rows.extend(details)
    return dict(receipt=fingerprint(folder/'receipt.json'), events=len(events), pairs=len(pairs),
                coverage=dict(Counter(r['status'] for r in coverage.values())),
                labels=dict(Counter(r['status'] for r in labels.values())), accounts=accounts), rows


def main():
    splits, rows = {}, []
    for split in SPLITS:
        splits[split], details = validate(split)
        rows.extend(details)
    report = dict(splits=splits, accounts=sum(len(s['accounts']) for s in splits.values()),
                  trades=len(rows), severe_loss_threshold=LIMIT, hard_limit_hours=144,
                  scope='回执、模型时点、候选与标签、交易及账务核对。未重新拉取或重放行情。')
    path = OUT/'逐笔明细.csv'
    if rows:
        write_csv(path, rows)
    else:
        # common.write_csv emits an .empty.json sidecar. Keep a readable CSV even with no fills.
        path.write_text('分段,方案,滑点情景,新闻编号,新闻标题,来源,链接,原发布时间,采样时间,股票代码,股票名称,行情覆盖,状态,'
                        '买入下单时间,买入时间,买入价,买入股数,投入元,计划卖出时间,持仓截止时间,卖出触发,首次卖出下单时间,'
                        '卖出时间,卖出成交次数,卖出受阻次数,全部卖出成交时间,持仓小时,超过144小时,延期原因,延期小时,'
                        '费用含滑点元,平仓净盈亏元,未平仓估值盈亏元,投入收益率,平仓重亏,未平仓估值重亏\n', encoding='utf-8-sig')
    write_json(OUT/'账户核验.json', report)
    print('V9 verified', report['accounts'], 'accounts,', len(rows), 'trades')


if __name__ == '__main__':
    main()
