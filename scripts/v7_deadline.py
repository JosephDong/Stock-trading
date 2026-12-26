"""Supplementary calendar-only controls for fixed V6 signals. No fitting or I/O.

run_account accepts one holding horizon per portfolio, so the second and
third controls plan sales at 96 natural hours (144 minus a weekend) for
everyone. This is not a per-trade "third-to-last bar" scheduler. The guard
rejects a whole news event if even one possible entry lacks three legal
exchange intervals from that plan through 144h, inclusive. These are
opportunities only: limits, suspension or partial sales can still cause
overruns. The exchange schedule is assumed known at publication.
"""
from bisect import bisect_left, bisect_right
from datetime import datetime, time, timedelta
from statistics import mean

from ashare_event.account import _merge_feeds, run_account
from ashare_event.common import CHINA, digest, parse_time
from ashare_event.v4_model import decide
from scripts.v5_train import SETTINGS, measure
from scripts.v7_account import PLAN
from scripts.v7_rules import _check, _reconcile, audit_exits, rule_for

POLICIES = ('t1_144', 'early_96', 'guarded_96')
_BAR = timedelta(minutes=5)
_LIMIT = timedelta(hours=144)
_PLAN = timedelta(hours=96)
_MIN_SLOTS = 3


def rule(policy):
    if policy not in POLICIES:
        raise ValueError('Unknown deadline control')
    base = rule_for(0, 144)
    if policy == 't1_144':
        return base
    base.pop('id')
    base['holding_hours'] = 96
    return {**base, 'id': digest(base)[:12]}


class Calendar:
    """Ordered exchange confirmations, independent of any stock's quotes."""

    def __init__(self, days):
        dates = sorted({parse_time(d).date() for d in days})
        self.ends = [datetime.combine(d, start, tzinfo=CHINA) + i * _BAR
                     for d in dates for start in (time(9, 30), time(13)) for i in range(1, 25)]

    def entries(self, published):
        # Confirmations include first order + 24h but exclude publication + 168h.
        first = bisect_left(self.ends, published + timedelta(minutes=180) + _BAR)
        if first == len(self.ends):
            return None
        expiry = self.ends[first] - _BAR + timedelta(hours=24)
        last = min(bisect_right(self.ends, expiry),
                   bisect_left(self.ends, published + timedelta(hours=168)))
        return self.ends[first:last]

    def window(self, entry, horizon):
        """Return first T+1, raw schedule and count of usable exchange slots."""
        next_midnight = datetime.combine(entry.date() + timedelta(days=1), time.min, tzinfo=CHINA)
        first = bisect_left(self.ends, next_midnight)
        last = bisect_right(self.ends, entry + _LIMIT)
        scheduled = bisect_right(self.ends, entry + horizon) - 1
        t1 = self.ends[first] if first < len(self.ends) else None
        target = entry + horizon
        # Match the engine's calendar truncation safeguard, even in the
        # unscreened control. A missing future date cannot prove a closure.
        raw = self.ends[scheduled] if self.ends[-1].date() >= target.date() else target
        return t1, raw, max(0, last - max(first, scheduled))

    def screen(self, event, policy):
        horizon = timedelta(hours=rule(policy)['holding_hours'])
        possible = self.entries(parse_time(event['published_at']))
        earliest, t1s = {}, {}
        for fill in possible or []:
            earliest.setdefault(fill.date().isoformat(), fill)
        covered = possible is not None and (not possible or self.ends[-1] >= possible[-1] + _LIMIT)
        minimum, issue = None, None
        if not covered:
            issue = 'calendar'
        elif possible:
            for day, fill in earliest.items():
                t1 = self.window(fill, horizon)[0]
                t1s[day] = t1.isoformat() if t1 else None
                if t1 is None or t1 > fill + _LIMIT:
                    issue = 't1'
            # A session boundary can change the slot count within one date.
            minimum = min(self.window(t, horizon)[2] for t in possible)
            if issue is None and policy == 'guarded_96' and minimum < _MIN_SLOTS:
                issue = 'buffer'
        blocked = issue if policy != 'early_96' else None
        return dict(news_id=event['id'], published_at=event['published_at'],
                    possible_entries=len(possible or []), calendar_complete=covered,
                    earliest_by_date={d: t.isoformat() for d, t in earliest.items()},
                    first_t1_by_date=t1s, minimum_slots=minimum, blocked_reason=blocked)


def _samples(selected, prices, checks):
    """Retain the same pooled observations for every admitted ticker."""
    signals, admitted, gaps, raw, kept, rejected_codes = [], [], [], [], [], set()
    counts = dict(calendar=0, t1=0, buffer=0)
    for event in selected:
        reason = checks[event['id']]['blocked_reason']
        for candidate in event['candidates']:
            key = event['id'], candidate['code']
            signals.append(key)
            sample = prices.get(key)
            if not sample or sample['coverage']['gap_days']:
                gaps.append(key)
            if reason:
                counts[reason] += 1
                rejected_codes.add(key[1])
            else:
                admitted.append(key)
            if sample:
                raw.append({**sample, 'news': event})
                if not reason:
                    kept.append(raw[-1])
    # Rejected events never become orders. A rejected event's price window
    # can still supply observations for a previously admitted holding.
    last = {s['candidate']['code']: i for i, s in enumerate(kept)
            if s['candidate']['code'] in rejected_codes}
    merged = _merge_feeds([s for s in raw if s['candidate']['code'] in last])
    for code, i in last.items():
        kept[i] = {**merged[code], 'news': kept[i]['news'], 'candidate': kept[i]['candidate']}
    return kept, signals, admitted, gaps, counts


def _audit_96(account, calendar, policy):
    sales = _reconcile(account)
    end = parse_time(account['ledger'][-1]['at'])
    result = dict(planned_holding_hours=96, hard_limit_hours=144, planned_early_exits=0,
                  delayed_past_plan=0, delayed_over_144h_trades=0, open_over_144h_trades=0,
                  t1_deferred_schedules=0, blocked_sell_trades=0, max_holding_hours=0.,
                  max_delay_over_144h_hours=0., t1_violations=0)
    for trade in account['trades']:
        entry = parse_time(trade['entry_at'])
        t1, raw, slots = calendar.window(entry, _PLAN)
        if (trade['rule_id'] != rule(policy)['id'] or
                entry not in calendar.entries(parse_time(trade['published_at'])) or
                parse_time(trade['exit_deadline']) != entry + _PLAN or
                parse_time(trade['scheduled_exit_at']) != raw or
                (policy == 'guarded_96' and slots < _MIN_SLOTS)):
            raise ValueError('Incorrect entry, planned exit or calendar guard')
        result['t1_deferred_schedules'] += raw.date() == entry.date()
        result['blocked_sell_trades'] += trade['blocked_sell_observations'] > 0
        fills = sales[trade['news_id'], trade['code']]
        for fill in fills:
            at = parse_time(fill['at'])
            if not t1 or at < t1 or (fill['reason'] == 'holding_deadline' and at < raw):
                raise ValueError('Premature sale')
        proceeds = sum(f['gross'] - f['fee'] for f in fills)
        _check(len(fills), trade['exit_fills'], 'exit fills')
        if trade['status'] == 'open_at_data_end':
            result['open_over_144h_trades'] += end > entry + _LIMIT
            _check(proceeds + trade['marked_value'] - trade['entry_cash'],
                   trade['unrealized_and_realized_profit'], 'open profit')
            continue
        exit_at = parse_time(trade['exit_at'])
        if (not fills or parse_time(fills[-1]['at']) != exit_at or
                parse_time(trade['trigger_at']) > parse_time(fills[0]['order_at']) or
                (exit_at > max(t1, raw) and not trade['blocked_sell_observations'] and len(fills) == 1)):
            raise ValueError('Inconsistent sale or unexplained delay')
        _check(proceeds - trade['entry_cash'], trade['net_profit'], 'net profit')
        hours = (exit_at - entry).total_seconds() / 3600
        _check(hours, trade['holding_hours'], 'holding time')
        result['planned_early_exits'] += trade['exit_reason'] == 'holding_deadline'
        result['delayed_past_plan'] += exit_at > entry + _PLAN
        result['delayed_over_144h_trades'] += exit_at > entry + _LIMIT
        result['max_holding_hours'] = max(result['max_holding_hours'], hours)
    result['max_delay_over_144h_hours'] = max(0., result['max_holding_hours'] - 144)
    _check(result['delayed_past_plan'], account['metrics']['delayed_exits'], 'delayed exits')
    return result


def replay(part, model, policy, stress=False):
    """Run one independent shared account on the unchanged ranking and signal set."""
    instructions = rule(policy)
    cfg, execution, _ = SETTINGS
    if (execution['processing_minutes'] > 180 or execution['entry_expiry_hours'] != 24 or
            cfg['account']['execution_mode'] != 'interval_confirmed'):
        raise ValueError('Unexpected execution parameters')
    if stress:
        execution = {**execution, 'slippage': cfg['stress_slippage']}
    rows, prices, days, left, right = part
    if (model.get('cutoff') and parse_time(model['cutoff']) > left) or parse_time(model['last_outcome']) >= left:
        raise ValueError('Model has future training exposure')
    selected, scores = decide(rows, model, 'fitted', cfg['account']['max_stocks_per_event'])
    calendar = Calendar(days)
    checks = {e['id']: calendar.screen(e, policy) for e in selected}
    samples, signals, admitted, gaps, counts = _samples(selected, prices, checks)
    settings = {**cfg['account'], 'market_days': days, 'severe_loss_threshold': PLAN['severe_loss']}
    account = run_account(samples, instructions, execution, settings, left, right - timedelta(microseconds=1))
    audit = (audit_exits(account, instructions) if policy == 't1_144'
             else _audit_96(account, calendar, policy))
    closed = [t for t in account['trades'] if t['status'] == 'closed']
    severe = sum(-t['net_profit'] for t in closed if t['return_on_deployed_cash'] <= -PLAN['severe_loss'])
    m = account['metrics']
    risk = (m['total_return'] - cfg['severe_loss_cost'] * severe / m['initial_cash']
            - cfg['drawdown_cost'] * abs(m['max_drawdown']))
    m.update(signals=len(signals), admitted_signals=len(admitted), blocked_signals=sum(counts.values()),
             blocked_t1_signals=counts['t1'], blocked_buffer_signals=counts['buffer'],
             blocked_calendar_signals=counts['calendar'], missing_or_partial=len(gaps),
             severe_amount=severe, risk_value=risk, deployed=sum(t['entry_cash'] for t in closed),
             cash_days=sum(e['market_value'] for e in account['daily_equity']),
             avg_holding=mean(t['holding_hours'] for t in closed) if closed else None, **audit)
    account.update(scores=scores, selected=signals, admitted=admitted, incomplete=gaps,
                   rule=instructions, policy=policy, screen=list(checks.values()))
    account['metrics'] = measure(account)
    return account
