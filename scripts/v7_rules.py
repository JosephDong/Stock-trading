"""V7 strategy B rules shared by label_pairs and the interval-confirmed account.

The engine's holding_hours sets the planned exit. A shorter plan never
redefines the 144-hour ceiling. Use a common exchange calendar extending
through the deadlines, including the first session after a closure.
"""
from collections import defaultdict
from datetime import time, timedelta
from math import isclose

from ashare_event.backtest import last_market_open_before
from ashare_event.common import digest, parse_time
from ashare_event.incremental_cycle import account_audit

HARD_LIMIT_HOURS = 144
HORIZONS = (24, 48, HARD_LIMIT_HOURS)
OPEN_WAITS = (0, 15, 30, 60)
_BAR = timedelta(minutes=5)


def rule_for(open_wait=0, horizon=HARD_LIMIT_HOURS):
    """Construct a stable rule ID using the exact V5 fields and units."""
    if type(open_wait) is not int or open_wait not in OPEN_WAITS:
        raise ValueError('open_wait must be 0, 15, 30 or 60 minutes')
    if type(horizon) is not int or horizon not in HORIZONS:
        raise ValueError('horizon must be 24, 48 or 144 natural hours')
    rule = dict(entry_minutes=180, take_profit=.03, stop_loss=.02,
                holding_hours=horizon, entry_signal_hours=168,
                exit_before_closed_deadline=True, open_wait=open_wait)
    return {**rule, 'id': digest(rule)[:12]}


def _check(actual, expected, field):
    if not isclose(actual, expected, abs_tol=1e-6, rel_tol=0):
        raise ValueError('Account mismatch in ' + field)


def _reconcile(account):
    """Check the unmodified interval ledger, including partial exits and open risk."""
    metrics = account['metrics']
    trades = {(t['news_id'], t['code']): t for t in account['trades']}
    if len(trades) != len(account['trades']) or len(trades) != metrics['filled_trades']:
        raise ValueError('Duplicate or missing trade')
    cash = metrics['initial_cash']
    bought, held, sales = set(), {}, defaultdict(list)
    for row in account['ledger']:
        action = row['action']
        if action in ('buy', 'sell'):
            key = row['news_id'], row['code']
            trade = trades[key]
            order, at = map(parse_time, (row['order_at'], row['at']))
            if at != order + _BAR or row['equivalent_units'] <= 0:
                raise ValueError('Invalid five-minute fill')
            if action == 'buy':
                if (key in bought or row['code'] in held or at != parse_time(trade['entry_at']) or
                        order != parse_time(trade['entry_order_at'])):
                    raise ValueError('Duplicate or inconsistent entry')
                bought.add(key)
                held[row['code']] = (row['news_id'], row['equivalent_units'])
                _check(row['fee'], trade['entry_fee'], 'entry fee')
                _check(row['gross'] + row['fee'], trade['entry_cash'], 'entry cash')
                cash -= row['gross'] + row['fee']
            else:
                if (row['code'] not in held or held[row['code']][0] != row['news_id'] or
                        order.date() <= parse_time(trade['entry_at']).date()):
                    raise ValueError('T+1 violation or missing buy')
                left = held[row['code']][1] - row['equivalent_units']
                _check(left, row['remaining_equivalent_units'], 'remaining shares')
                if left < -1e-8:
                    raise ValueError('Oversold holding')
                if left <= 1e-8:
                    del held[row['code']]
                else:
                    held[row['code']] = (row['news_id'], left)
                sales[key].append(row)
                cash += row['gross'] - row['fee']
        if cash < -1e-7:
            raise ValueError('Negative account cash')
        _check(cash, row['cash'], 'cash')
        _check(cash + row['market_value'], row['equity'], 'equity')
    positions = {(p['news_id'], p['code']): p for p in account['open_positions']}
    if (bought != trades.keys() or len(held) != len(positions) or len(held) != metrics['open_positions']
            or len(held) + metrics['closed_trades'] != len(trades)):
        raise ValueError('Unreconciled purchases or holdings')
    for code, (news_id, units) in held.items():
        key = news_id, code
        if key not in positions or trades[key]['status'] != 'open_at_data_end':
            raise ValueError('Missing open trade')
        _check(units, positions[key]['equivalent_units'], 'open shares')
        _check(positions[key]['marked_value'], trades[key]['marked_value'], 'open value')
    _check(sum(t['fees'] for t in trades.values()), metrics['fees'], 'total fees')
    _check(cash, metrics['ending_cash'], 'ending cash')
    _check(cash + sum(p['marked_value'] for p in account['open_positions']),
           metrics['ending_equity'], 'ending equity')
    return sales


def legal_schedule(trade):
    """T+1 lower bound on the planned fill, subject to calendar and quote coverage.

    The engine can arm a Friday deadline at Friday's close for a weekend
    target. It cannot sell Friday's purchase until the next session. No
    known next session means the exit is still unresolved.
    """
    if not trade['earliest_sell_date']:
        return None
    first = parse_time(trade['earliest_sell_date']).replace(hour=9, minute=35)
    return max(first, parse_time(trade['scheduled_exit_at']))


def audit_exits(account, rule):
    """Return additional metrics without changing raw dates, fills or P&L."""
    horizon = rule['holding_hours']
    if rule != rule_for(rule['open_wait'], horizon) or account['assumptions'].get('execution_mode') != 'interval_confirmed':
        raise ValueError('V7 requires a registered rule and interval-confirmed execution')
    sales = _reconcile(account)
    if horizon == HARD_LIMIT_HOURS:
        account_audit(account)
    days = [parse_time(d['date']).date() for d in account['daily_equity']]
    end = parse_time(account['ledger'][-1]['at'])
    result = dict(planned_holding_hours=horizon, hard_limit_hours=HARD_LIMIT_HOURS,
                  planned_early_exits=0, delayed_past_plan=0, delayed_over_144h_trades=0,
                  open_over_144h_trades=0, t1_deferred_schedules=0, blocked_sell_trades=0,
                  max_holding_hours=0., max_delay_over_144h_hours=0., t1_violations=0)
    for trade in account['trades']:
        entry, order = map(parse_time, (trade['entry_at'], trade['entry_order_at']))
        pub = parse_time(trade['published_at'])
        opening = order.replace(hour=9, minute=30, second=0, microsecond=0)
        if (trade['rule_id'] != rule['id'] or entry != order + _BAR or
                order < pub + timedelta(minutes=rule['entry_minutes']) or
                order < opening + timedelta(minutes=rule['open_wait']) or
                entry >= pub + timedelta(hours=rule['entry_signal_hours'])):
            raise ValueError('Inconsistent entry rule or timing')
        plan = entry + timedelta(hours=horizon)
        ceiling = entry + timedelta(hours=HARD_LIMIT_HOURS)
        scheduled = parse_time(trade['scheduled_exit_at'])
        if parse_time(trade['exit_deadline']) != plan or not entry <= scheduled <= plan:
            raise ValueError('Incorrect planned deadline')
        # A truncated calendar must never imply that its last date was a
        # pre-holiday close. Recompute only when the target is covered.
        if days and days[-1] >= plan.date():
            if scheduled != last_market_open_before(plan - _BAR, days) + _BAR:
                raise ValueError('Incorrect calendar schedule')
        elif scheduled < plan and scheduled.time() != time(15):
            raise ValueError('Premature schedule outside market close')
        legal = legal_schedule(trade)
        next_day = next((d for d in days if d > entry.date()), None)
        if next_day and trade['earliest_sell_date'] != next_day.isoformat():
            raise ValueError('Invalid T+1 calendar')
        result['t1_deferred_schedules'] += scheduled.date() == entry.date()
        result['blocked_sell_trades'] += trade['blocked_sell_observations'] > 0
        fills = sales[trade['news_id'], trade['code']]
        if len(fills) != trade['exit_fills']:
            raise ValueError('Inconsistent number of sales')
        for fill in fills:
            at = parse_time(fill['at'])
            if legal is None or at.date() < parse_time(trade['earliest_sell_date']).date():
                raise ValueError('T+1 violation')
            if fill['reason'] == 'holding_deadline' and at < legal:
                raise ValueError('Premature scheduled exit')
        proceeds = sum(f['gross'] - f['fee'] for f in fills)
        _check(trade['entry_fee'] + sum(f['fee'] for f in fills), trade['fees'], 'fees')
        if trade['status'] == 'open_at_data_end':
            result['open_over_144h_trades'] += end > ceiling
            _check(proceeds + trade['marked_value'] - trade['entry_cash'],
                   trade['unrealized_and_realized_profit'], 'open profit')
            continue
        exit_at = parse_time(trade['exit_at'])
        reason = trade['exit_reason']
        if (trade['status'] != 'closed' or not fills or parse_time(fills[-1]['at']) != exit_at or exit_at > end or
                reason not in ('holding_deadline', 'take_profit', 'stop_loss') or
                any(f['reason'] != reason for f in fills) or
                parse_time(trade['trigger_at']) > parse_time(fills[0]['order_at'])):
            raise ValueError('Invalid exit trigger or fill')
        if exit_at > legal and not trade['blocked_sell_observations'] and len(fills) == 1:
            raise ValueError('Unexplained delay after first legal scheduled exit')
        hours = (exit_at - entry).total_seconds() / 3600
        _check(hours, trade['holding_hours'], 'holding hours')
        _check(max(0., hours - horizon), trade['deadline_delay_hours'], 'planned delay')
        _check(proceeds - trade['entry_cash'], trade['net_profit'], 'closed profit')
        result['planned_early_exits'] += horizon < HARD_LIMIT_HOURS and reason == 'holding_deadline'
        result['delayed_past_plan'] += exit_at > plan
        result['delayed_over_144h_trades'] += exit_at > ceiling
        result['max_holding_hours'] = max(result['max_holding_hours'], hours)
    result['max_delay_over_144h_hours'] = max(0., result['max_holding_hours'] - HARD_LIMIT_HOURS)
    _check(result['delayed_past_plan'], account['metrics']['delayed_exits'], 'delayed exits')
    return result
