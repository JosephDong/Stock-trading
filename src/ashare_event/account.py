"""Chronological, cash-constrained account simulation on five-minute observations.

Adjusted equivalent shares model reinvested corporate actions; they are not a
literal reconstruction of dividend cash, tax, or share-registration dates.
"""
from __future__ import annotations

import math
from datetime import date, datetime, time, timedelta
from statistics import mean

from .backtest import (can_trade, commission, execution_price, first_market_open,
                       last_market_open_before, order_quantity)
from .common import CHINA, parse_time


def _moment(value, end=False):
    if isinstance(value, datetime):
        return value.replace(tzinfo=CHINA) if value.tzinfo is None else value.astimezone(CHINA)
    if isinstance(value, date):
        return datetime.combine(value, time.max if end else time.min, tzinfo=CHINA)
    if len(str(value)) == 10:
        return datetime.combine(parse_time(str(value)).date(), time.max if end else time.min, tzinfo=CHINA)
    return parse_time(value)


def _days(values):
    return sorted({value if isinstance(value, date) and not isinstance(value, datetime)
                   else _moment(value).date() for value in values})


def _feed(sample):
    raw = {bar['start']: bar for bar in sample['raw_bars']}
    bars = sorted((bar for bar in sample['bars'] if bar['start'] in raw), key=lambda b: b['start'])
    return {**sample, 'bars': bars, 'raw_bars': [raw[b['start']] for b in bars],
            'lookup': {b['start']: i for i, b in enumerate(bars)},
            'starts': [b['start'] for b in bars]}


def _merge_feeds(samples):
    """Continue a security across event windows without reading future candles.

    This joins supplied market observations, not news or selection metadata.
    Gaps remain gaps: it never synthesizes a post-suspension resumption price.
    """
    grouped = {}
    for sample in samples:
        code = sample['candidate']['code']
        target = grouped.setdefault(code, {'source': sample, 'observations': {}, 'daily': {},
                                           'unsupported_trade_days': set()})
        target['daily'].update(sample['daily'])
        target['unsupported_trade_days'].update(sample.get('unsupported_trade_days', set()))
        raw = {b['start']: b for b in sample['raw_bars']}
        for adjusted in sample['bars']:
            at = adjusted['start']
            if at not in raw:
                continue
            prior = target['observations'].get(at)
            if prior is not None:
                # Silent adjustment-base changes would create a fictitious return.
                for old, new in [(prior[0], adjusted), (prior[1], raw[at])]:
                    if any(abs(float(old[key]) - float(new[key])) > 1e-6 * max(1., abs(float(old[key])))
                           for key in ('open', 'high', 'low', 'close', 'volume')):
                        raise ValueError('conflicting overlapping market bars for ' + code + ' at ' + at.isoformat())
            else:
                target['observations'][at] = (adjusted, raw[at])
    result = {}
    for code, group in grouped.items():
        observations = sorted(group['observations'].items())
        result[code] = _feed({**group['source'], 'bars': [pair[0] for _, pair in observations],
                              'raw_bars': [pair[1] for _, pair in observations], 'daily': group['daily'],
                              'unsupported_trade_days': group['unsupported_trade_days']})
    return result


def run_account(samples, rule, execution_config, account_config, start=None, end=None):
    """Run one independent shared account, including skipped signals and open risk.

    ``start``/``end`` delimit observation and signal admission, with date-only
    ``end`` inclusive. No positions are imported across independent calls.
    account_config.market_days can supply the common calendar for cash baselines.
    A signal encountering account capacity is rejected, rather than deferred
    until its retrospective optimum. Market non-executability retries until the
    fixed signal expiry. Sell attempts precede buy attempts at a common timestamp.
    """
    cfg = {'processing_minutes': 5, 'entry_expiry_hours': 24, 'event_capital': 10000,
           'commission_rate': .0003, 'minimum_commission': 5., 'transfer_fee_rate': .00001,
           'sell_stamp_duty': .0005, 'slippage': .001, 'participation_limit': .01,
           'tail_fraction': .2, 'risk_penalty': 2.}
    cfg.update(execution_config)
    acct = {'initial_cash': 100000., 'event_budget': cfg['event_capital'],
            'max_position_fraction': .1, 'max_positions': 5, 'max_stocks_per_event': 3}
    acct.update(account_config or {})
    # Support the descriptive configuration spelling used by experiment scripts.
    acct['event_budget'] = (account_config or {}).get('event_capital', acct['event_budget'])
    acct['max_positions'] = (account_config or {}).get('max_holdings', acct['max_positions'])
    unique = {}
    for sample in samples:
        unique.setdefault((sample['news']['id'], sample['candidate']['code']), sample)
    samples = list(unique.values())
    feeds = _merge_feeds(samples)
    calendar = _days(acct.get('market_days', []) or [day for s in samples for day in
                     s.get('market_days', list(s['daily']))])
    if start is None:
        start = min([_moment(s['news']['published_at']).replace(hour=0, minute=0, second=0, microsecond=0)
                     for s in samples] or [datetime.combine(calendar[0], time.min, tzinfo=CHINA) if calendar
                                           else datetime(2023, 12, 10, tzinfo=CHINA)])
    left = _moment(start)
    if end is None:
        end = max([b['end'] for s in samples for b in s['bars']] or
                  [datetime.combine(calendar[-1], time(15), tzinfo=CHINA) if calendar else left])
    right = _moment(end, end=True)
    if right < left:
        raise ValueError('account end precedes start')
    initial = float(acct['initial_cash'])
    if initial <= 0:
        raise ValueError('initial_cash must be positive')
    cash, positions, events, trades, ledger, daily = initial, {}, [], [], [], []

    def nav():
        return cash + sum(p['units'] * p['mark'] for p in positions.values())

    def record(at, action, **fields):
        ledger.append({'at': at.isoformat(), 'action': action, 'cash': cash,
                       'market_value': nav() - cash, 'equity': nav(), **fields})

    signals = []
    counts = {}
    for sample in samples:
        news, candidate = sample['news'], sample['candidate']
        pub = _moment(news['published_at'])
        if not left <= pub <= right:
            continue
        count = counts.setdefault(news['id'], min(acct['max_stocks_per_event'],
                                                 len(news.get('candidates', [])) or
                                                 sum(s['news']['id'] == news['id'] for s in samples)))
        admitted = sum(e['news_id'] == news['id'] for e in events) < acct['max_stocks_per_event']
        target = pub + timedelta(minutes=max(cfg['processing_minutes'], rule['entry_minutes']))
        first = first_market_open(target, calendar)
        expiry = first + timedelta(hours=cfg['entry_expiry_hours']) if first else target
        signal_hours = rule.get('entry_signal_hours')
        if signal_hours is not None:
            expiry = min(expiry, pub + timedelta(hours=signal_hours))
        event = {'news_id': news['id'], 'event_group': news.get('event_group', news['id']),
                 'title': news.get('title', ''), 'published_at': pub.isoformat(),
                 'code': candidate['code'], 'name': candidate.get('name', candidate['code']),
                 'split': news.get('split'), 'rule_id': rule.get('id'),
                 'budget': float(acct['event_budget']) / max(1, count),
                 'entry_target': target.isoformat(), 'entry_expiry': expiry.isoformat(),
                 'status': 'pending' if admitted else 'skipped',
                 'reason': None if admitted else 'event_candidate_limit', 'blocked_buy_observations': 0}
        events.append(event)
        if admitted:
            feed = feeds[candidate['code']]
            signals.append({'event': event, 'sample': feed, 'target': target, 'expiry': expiry,
                            'pub': pub, 'priority': (pub, news['id'], candidate['code'])})
    signals.sort(key=lambda s: (s['target'], s['priority']))
    # Exchange slots exist even when every particular security is suspended.
    ticks = []
    for day in calendar:
        for hour, minute in [(9, 30), (13, 0)]:
            base = datetime.combine(day, time(hour, minute), tzinfo=CHINA)
            ticks.extend(base + timedelta(minutes=5 * i) for i in range(24))
        ticks.append(datetime.combine(day, time(15), tzinfo=CHINA))
    ticks = sorted({t for t in ticks if left <= t <= right} | {right})
    pending_signals, cursor, previous_equity = [], 0, initial
    blocked_sells, partial_sells = 0, 0
    max_open, max_exposure, max_gross = 0, 0., 0.
    for at in ticks:
        # Ingest only candles whose entire interval is already observable.
        for code in sorted(positions):
            p = positions[code]
            feed, bars = p['sample'], p['sample']['bars']
            while p['completed_cursor'] < len(bars) and bars[p['completed_cursor']]['end'] <= at:
                bar = bars[p['completed_cursor']]
                raw_bar = feed['raw_bars'][p['completed_cursor']]
                p['completed_cursor'] += 1
                if bar['start'] < p['entry_time']:
                    continue
                if raw_bar['volume'] <= 0 or raw_bar['open'] <= 0:
                    continue  # Zero-volume provider placeholders are not observed prices.
                p['mark'], p['mark_at'] = bar['close'], bar['end']
                p['worst'] = min(p['worst'], bar['low'] / p['adjusted_entry'] - 1)
                if p['pending'] is None:
                    stop = rule.get('stop_loss') is not None and bar['low'] / p['adjusted_entry'] - 1 <= -rule['stop_loss']
                    take = rule.get('take_profit') is not None and bar['high'] / p['adjusted_entry'] - 1 >= rule['take_profit']
                    if stop or take:
                        p['pending'] = 'stop_loss' if stop else 'take_profit'
                        p['trigger_at'], p['ambiguous'] = bar['end'], bool(stop and take)
            index = feed['lookup'].get(at)
            if index is not None and feed['raw_bars'][index]['volume'] > 0 and feed['raw_bars'][index]['open'] > 0:
                p['mark'], p['mark_at'] = bars[index]['open'], at
                p['worst'] = min(p['worst'], p['mark'] / p['adjusted_entry'] - 1)
            if at >= p['scheduled'] and p['pending'] is None:
                p['pending'], p['trigger_at'] = 'holding_deadline', at

        # Pending sales have priority; unsuccessful/partial sales keep occupying risk.
        for code in sorted(list(positions)):
            p = positions[code]
            if not p['pending'] or at.date() <= p['entry_time'].date():
                continue
            # 15:00 and an arbitrary end boundary are marking observations,
            # not executable five-minute opening slots.
            if not (time(9, 30) <= at.time() <= time(11, 25) or time(13) <= at.time() <= time(14, 55)):
                continue
            feed = p['sample']
            index = feed['lookup'].get(at)
            blocked = index is None or feed['raw_bars'][index]['open'] <= 0 or not can_trade(feed, index, 'sell')
            cap = 0
            if not blocked:
                previous = index - 1
                if previous >= 0 and feed['bars'][previous]['end'] <= at:
                    cap = math.floor(feed['raw_bars'][previous]['volume'] * cfg['participation_limit'])
                blocked = cap <= 0
            if blocked:
                blocked_sells += 1
                p['blocked'] += 1
                if p['first_blocked'] is None:
                    p['first_blocked'] = at.isoformat()
                if p.get('last_blocked_day') != at.date():
                    record(at, 'sell_blocked', code=code, news_id=p['trade']['news_id'], reason='missing_or_nonexecutable_bar_or_volume')
                    p['last_blocked_day'] = at.date()
                continue
            raw, adjusted = feed['raw_bars'][index], feed['bars'][index]
            factor = adjusted['open'] / raw['open']
            nominal = p['units'] * factor
            sold = nominal if nominal <= cap + 1e-8 else order_quantity(cap, code)
            if sold <= 0:
                blocked_sells += 1
                p['blocked'] += 1
                continue
            units = min(p['units'], sold / factor)
            opening = execution_price(feed, index, 'sell', cfg)
            gross = units * factor * opening
            fee = commission(gross, cfg) + gross * (cfg['sell_stamp_duty'] + cfg['transfer_fee_rate'])
            cash += gross - fee
            p['units'] -= units
            p['proceeds'] += gross - fee
            p['fees'] += fee
            p['fills'] += 1
            record(at, 'sell', code=code, news_id=p['trade']['news_id'], raw_price=opening,
                   equivalent_units=units, equivalent_raw_shares=units * factor, gross=gross, fee=fee,
                   remaining_equivalent_units=p['units'], reason=p['pending'])
            if p['units'] <= 1e-8:
                trade = p['trade']
                profit = p['proceeds'] - p['entry_cash']
                trade.update(status='closed', exit_at=at.isoformat(), exit_price=opening,
                             net_profit=profit, net_return=profit / trade['budget'],
                             return_on_deployed_cash=profit / p['entry_cash'], fees=p['fees'],
                             exit_reason=p['pending'], trigger_at=p['trigger_at'].isoformat(),
                             max_adverse_return=p['worst'], ambiguous_intrabar=p['ambiguous'],
                             blocked_sell_observations=p['blocked'], first_blocked_sell_at=p['first_blocked'],
                             holding_hours=(at - p['entry_time']).total_seconds() / 3600,
                             deadline_delay_hours=max(0., (at - p['deadline']).total_seconds() / 3600),
                             exit_delayed_beyond_holding_limit=at > p['deadline'], exit_fills=p['fills'])
                p['event'].update(status='closed', reason=p['pending'], exit_at=at.isoformat(),
                                  net_profit=profit, net_return=trade['net_return'])
                del positions[code]
            else:
                partial_sells += 1

        while cursor < len(signals) and signals[cursor]['target'] <= at:
            pending_signals.append(signals[cursor])
            cursor += 1
        pending_signals.sort(key=lambda s: s['priority'])
        still_pending = []
        for signal in pending_signals:
            event, feed = signal['event'], signal['sample']
            code = event['code']
            if at > signal['expiry'] or (rule.get('entry_signal_hours') is not None and
                    at >= signal['pub'] + timedelta(hours=rule['entry_signal_hours'])):
                event.update(status='unfilled', reason='entry_expired')
                continue
            if code in positions:
                event.update(status='skipped', reason='already_held_no_add_no_deadline_reset')
                continue
            index = feed['lookup'].get(at)
            if index is None or index == 0 or feed['raw_bars'][index]['open'] <= 0 or not can_trade(feed, index, 'buy'):
                event['blocked_buy_observations'] += 1
                still_pending.append(signal)
                continue
            if len(positions) >= acct['max_positions']:
                event.update(status='skipped', reason='position_count_limit')
                continue
            budget = min(event['budget'], nav() * acct['max_position_fraction'], cash)
            opening = execution_price(feed, index, 'buy', cfg)
            quantity = order_quantity((budget - cfg['minimum_commission']) /
                                      (opening * (1 + cfg['commission_rate'] + cfg['transfer_fee_rate'])), code)
            prior = feed['raw_bars'][index - 1]
            liquid = order_quantity(prior['volume'] * cfg['participation_limit'], code) if prior['end'] <= at else 0
            quantity = min(quantity, liquid)
            if quantity <= 0:
                reason = 'cash_or_budget_below_minimum_lot' if liquid else 'previous_completed_bar_liquidity'
                event.update(status='skipped', reason=reason)
                continue
            gross = quantity * opening
            fee = commission(gross, cfg) + gross * cfg['transfer_fee_rate']
            if gross + fee > budget + 1e-8:
                event.update(status='skipped', reason='cash_or_budget_including_fees')
                continue
            adjusted, raw = feed['bars'][index], feed['raw_bars'][index]
            factor = adjusted['open'] / raw['open']
            deadline = at + timedelta(hours=rule.get('holding_hours', rule.get('holding_days', 6) * 24))
            scheduled = last_market_open_before(deadline, calendar) if rule.get('exit_before_closed_deadline', True) else deadline
            # Do not invent a premature deadline if the supplied calendar ends early.
            if not calendar or calendar[-1] < deadline.date():
                scheduled = deadline
            trade = {key: event[key] for key in ['news_id', 'event_group', 'title', 'published_at', 'code', 'name', 'split', 'rule_id', 'budget']}
            trade.update(status='open', entry_at=at.isoformat(), entry_price=opening, quantity=quantity,
                         entry_cost=gross, entry_fee=fee, entry_cash=gross + fee,
                         exit_deadline=deadline.isoformat(), scheduled_exit_at=(scheduled or deadline).isoformat(),
                         earliest_sell_date=next((d.isoformat() for d in calendar if d > at.date()), None),
                         corporate_actions_method='reinvested-adjusted-equivalent-shares')
            trades.append(trade)
            cash -= gross + fee
            positions[code] = {'sample': feed, 'event': event, 'trade': trade, 'entry_time': at,
                               'units': quantity / factor, 'mark': adjusted['open'], 'mark_at': at,
                               'adjusted_entry': opening * factor, 'entry_cash': gross + fee,
                               'completed_cursor': index, 'deadline': deadline, 'scheduled': scheduled or deadline,
                               'pending': None, 'trigger_at': None, 'ambiguous': False,
                               'worst': min(0., raw['open'] / opening - 1), 'proceeds': 0.,
                               'fees': fee, 'blocked': 0, 'first_blocked': None, 'fills': 0}
            event.update(status='filled', reason=None, entry_at=at.isoformat(), quantity=quantity)
            record(at, 'buy', code=code, news_id=event['news_id'], raw_price=opening,
                   quantity=quantity, equivalent_units=quantity / factor, gross=gross, fee=fee, event_budget=event['budget'])
        pending_signals = still_pending
        equity = nav()
        max_open = max(max_open, len(positions))
        exposure = (equity - cash) / equity if equity > 0 else 0.
        max_exposure = max(max_exposure, exposure)
        max_gross = max(max_gross, equity - cash)
        if at.time() == time(15) or at == right:
            if at.date() not in calendar:
                continue
            expected_mark = at if at.time() == time(15) else last_market_open_before(at, calendar)
            stale = [code for code, p in positions.items() if expected_mark and p['mark_at'] < expected_mark]
            row = {'date': at.date().isoformat(), 'at': at.isoformat(), 'cash': cash,
                   'market_value': equity - cash, 'equity': equity, 'daily_return': equity / previous_equity - 1,
                   'exposure': exposure, 'positions': len(positions), 'stale_positions': stale}
            if daily and daily[-1]['date'] == row['date']:
                row['daily_return'] = equity / (daily[-2]['equity'] if len(daily) > 1 else initial) - 1
                daily[-1] = row
            else:
                daily.append(row)
            previous_equity = equity

    for signal in pending_signals + signals[cursor:]:
        signal['event'].update(status='unfilled', reason='entry_not_observed_before_account_end')
    last_market_day = max([d for d in calendar if left.date() <= d <= right.date()] or [left.date()])
    expected_final_mark = (datetime.combine(last_market_day, time(15), tzinfo=CHINA)
                           if right.date() > last_market_day or right.time() >= time(15)
                           else last_market_open_before(right, calendar))
    stale_positions, open_rows = [], []
    for code, p in positions.items():
        value = p['units'] * p['mark']
        stale = bool(expected_final_mark and p['mark_at'] < expected_final_mark)
        if stale:
            stale_positions.append(code)
        p['trade'].update(status='open_at_data_end', net_return=None, net_profit=None,
                          unrealized_and_realized_profit=p['proceeds'] + value - p['entry_cash'],
                          marked_value=value, mark_at=p['mark_at'].isoformat(), equivalent_units=p['units'],
                          fees=p['fees'], max_adverse_return=p['worst'], blocked_sell_observations=p['blocked'],
                          first_blocked_sell_at=p['first_blocked'], exit_fills=p['fills'],
                          pending_exit_reason=p['pending'])
        p['event'].update(status='open_at_data_end', reason=p['pending'])
        open_rows.append({'code': code, 'news_id': p['trade']['news_id'], 'marked_value': value,
                          'mark_at': p['mark_at'].isoformat(), 'stale': stale,
                          'entry_at': p['entry_time'].isoformat(), 'exit_deadline': p['deadline'].isoformat(),
                          'pending_exit_reason': p['pending'], 'equivalent_units': p['units']})
    record(right, 'end_mark', open_positions=len(positions))
    returns = [row['daily_return'] for row in daily]
    count = max(1, math.ceil(len(returns) * cfg['tail_fraction']))
    tail_mean = mean(sorted(returns)[:count]) if returns else 0.
    tail_loss = max(0., -tail_mean)
    peak, drawdown = initial, 0.
    for row in daily:
        peak = max(peak, row['equity'])
        drawdown = min(drawdown, row['equity'] / peak - 1)
    closed = [t for t in trades if t['status'] == 'closed']
    severe = acct.get('severe_loss_threshold', .05)
    metrics = {'initial_cash': initial, 'ending_equity': nav(), 'ending_cash': cash,
               'total_return': nav() / initial - 1, 'max_drawdown': drawdown,
               'mean_daily_return': mean(returns) if returns else 0., 'tail_count': min(count, len(returns)),
               'tail_mean_return': tail_mean, 'tail_loss': tail_loss,
               'objective': ((mean(returns) if returns else 0.) - cfg['risk_penalty'] * tail_loss)
                            if not stale_positions else None,
               'marking_complete': not stale_positions, 'stale_open_positions': stale_positions,
               'unresolved_open_positions': len(positions),
               'trading_days': len(daily), 'selected_pairs': len(events), 'filled_trades': len(trades),
               'filled_events': len({t['news_id'] for t in trades}), 'closed_trades': len(closed),
               'open_positions': len(positions), 'skipped_pairs': sum(e['status'] == 'skipped' for e in events),
               'unfilled_pairs': sum(e['status'] == 'unfilled' for e in events),
               'closed_net_profit': sum(t['net_profit'] for t in closed),
               'worst_trade_return': min([t['return_on_deployed_cash'] for t in closed] or [0.]),
               'worst_adverse_return': min([t['max_adverse_return'] for t in trades] or [0.]),
               'closed_win_rate': sum(t['net_profit'] > 0 for t in closed) / len(closed) if closed else None,
               'blocked_sell_observations': blocked_sells, 'partial_sell_fills': partial_sells,
               'max_positions': max_open, 'max_exposure': max_exposure, 'max_market_value': max_gross,
               'mean_daily_exposure': mean(row['exposure'] for row in daily) if daily else 0.,
               'fees': sum(t['fees'] for t in trades),
               'severe_loss_trades': sum(t['return_on_deployed_cash'] <= -severe for t in closed),
               'severe_open_losses': sum(t['unrealized_and_realized_profit'] / t['entry_cash'] <= -severe
                                         for t in trades if t['status'] != 'closed'),
               'severe_adverse_trades': sum(t['max_adverse_return'] <= -severe for t in trades),
               'delayed_exits': sum(parse_time(t['exit_at']) > parse_time(t['exit_deadline']) for t in closed),
               'turnover_amount': sum(r['gross'] for r in ledger if r['action'] in ('buy', 'sell'))}
    return {'trades': trades, 'events': events, 'daily_equity': daily, 'metrics': metrics, 'ledger': ledger,
            'open_positions': open_rows,
            'assumptions': {'cash_settlement': 'sale proceeds reusable for purchases immediately; T+1 applies to stock resale',
                            'corporate_actions': 'reinvested-adjusted-equivalent-shares; fractional equivalents, not exact dividend ledger',
                            'volume': 'both sides capped at 1% (configurable) of last completed raw five-minute bar volume',
                            'missing_quotes': 'carry last observable mark; never force liquidation',
                            'opening_quote_proxy': 'positive raw open and nonzero-volume bar certify a historical opening observation; zero-volume placeholders are missing quotes; completed-bar volume alone sizes orders',
                            'priority': 'completed bars, sell orders by code, buy signals by publication/id/code',
                            'intrabar': 'stop precedes take when ambiguous; execute no earlier than completed bar end',
                            'capacity': 'reject signal at first executable entry if capacity/cash fails',
                            'max_drawdown': 'daily closing equity; max_exposure also observed at five-minute slots'}}
