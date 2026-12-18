"""Causal order timing and conservative five-minute execution checks."""
import copy
import unittest
from datetime import timedelta

from ashare_event.account import run_account
from ashare_event.common import parse_time
from ashare_event.incremental_cycle import account_audit


def bar(at, price=10., high=None, low=None, shares=1000000, vwap=None):
    start = parse_time(at)
    return {'start': start, 'end': start + timedelta(minutes=5),
            'open': price, 'high': price if high is None else high,
            'low': price if low is None else low, 'close': price,
            'volume': shares, 'amount': shares * (price if vwap is None else vwap)}


def sample(news_id='a', code='sh.600000', published='2024-01-02 09:00', bars=None):
    candidate = {'code': code, 'name': code}
    bars = bars or [bar('2023-12-29 14:55'), bar('2024-01-02 09:30'),
                    bar('2024-01-02 09:35', high=10.60), bar('2024-01-02 14:55'),
                    bar('2024-01-03 09:30', 10.5), bar('2024-01-03 09:35', 10.5)]
    days = ('2023-12-29', '2024-01-02', '2024-01-03', '2024-01-04', '2024-01-05',
            '2024-01-08', '2024-01-09', '2024-01-10', '2024-01-11', '2024-01-12', '2024-01-15')
    return {'news': {'id': news_id, 'published_at': published, 'candidates': [candidate]},
            'candidate': candidate, 'raw_bars': bars, 'bars': copy.deepcopy(bars),
            'daily': {day: {'tradestatus': '1', 'preclose': '10', 'isST': '0'} for day in days},
            'market_days': [parse_time(d).date() for d in days]}


def execute(rows, end='2024-01-03', cfg=None, **account):
    rule = {'entry_minutes': 30, 'take_profit': .05, 'stop_loss': .03,
            'holding_hours': 144, 'entry_signal_hours': 168, 'exit_before_closed_deadline': True}
    actual = run_account(rows, rule, {'slippage': 0., **(cfg or {})},
                         {'execution_mode': 'interval_confirmed', **account}, '2024-01-02', end)
    account_audit(actual)
    return actual


class IntervalAccountTests(unittest.TestCase):
    def test_entry_waits_for_full_interval_after_target(self):
        # There is no completed interval yet at a non-grid account boundary.
        self.assertFalse(execute([sample()], '2024-01-02 09:34:59')['trades'])
        r = execute([sample(published='2024-01-02 09:00:01')], '2024-01-02 09:40')
        trade = r['trades'][0]
        self.assertEqual(trade['entry_order_at'], '2024-01-02T09:35:00+08:00')
        self.assertEqual(trade['entry_at'], '2024-01-02T09:40:00+08:00')
        self.assertEqual(trade['exit_deadline'], '2024-01-08T09:40:00+08:00')
        self.assertEqual(r['assumptions']['execution_mode'], 'interval_confirmed')

    def test_partial_future_bar_cannot_affect_positions_or_marks(self):
        current = sample()
        reference = execute([current], '2024-01-02 09:39:59')
        for key in ('raw_bars', 'bars'):
            current[key][2] = bar('2024-01-02 09:35', price=9., low=9.)
        self.assertEqual(execute([current], '2024-01-02 09:39:59'), reference)

    def test_ignore_entry_interval_extrema_and_wait_for_next_interval_after_stop(self):
        s = sample(bars=[bar('2023-12-29 14:55'), bar('2024-01-02 09:30', high=10.9, low=9.1),
                         bar('2024-01-02 14:55'), bar('2024-01-03 09:30', low=9.5),
                         bar('2024-01-03 09:35', 9.65)])
        r = execute([s])
        trade = r['trades'][0]
        self.assertEqual(trade['exit_reason'], 'stop_loss')
        self.assertEqual(trade['trigger_at'], '2024-01-03T09:35:00+08:00')
        self.assertEqual(trade['exit_at'], '2024-01-03T09:40:00+08:00')
        self.assertEqual(trade['exit_price'], 9.65)
        self.assertAlmostEqual(trade['max_adverse_return'], -.05)

    def test_t_plus_one_partial_sale_uses_both_volume_caps(self):
        s = sample()
        s['raw_bars'][0] = bar('2023-12-29 14:55', shares=30000)
        s['raw_bars'][4] = bar('2024-01-03 09:30', 10.5, shares=20000)
        r = execute([s])
        trade = r['trades'][0]
        self.assertEqual(trade['quantity'], 300)
        sales = [v for v in r['ledger'] if v['action'] == 'sell']
        self.assertEqual([v['equivalent_raw_shares'] for v in sales], [200., 100.])
        self.assertEqual([v['capacity_shares'] for v in sales], [200, 200])
        self.assertEqual(sales[0]['order_at'], '2024-01-03T09:30:00+08:00')
        self.assertEqual(sales[0]['at'], '2024-01-03T09:35:00+08:00')
        self.assertEqual(trade['exit_fills'], 2)

    def test_volume_cannot_create_a_fill_larger_than_the_market(self):
        s = sample()
        s['raw_bars'][1] = bar('2024-01-02 09:30', shares=1)
        self.assertEqual(execute([s], '2024-01-02 09:35')['trades'], [])
        s = sample()
        s['raw_bars'][4] = bar('2024-01-03 09:30', 10.5, shares=1)
        r = execute([s], '2024-01-03 09:35')
        self.assertEqual(r['metrics']['closed_trades'], 0)
        self.assertEqual(r['metrics']['blocked_sell_observations'], 1)

    def test_no_simultaneous_round_trip_or_reuse_of_sale_proceeds(self):
        same = sample('b', published='2024-01-03 09:00')
        r = execute([sample(), same])
        self.assertEqual(r['metrics']['filled_trades'], 1)
        self.assertEqual(r['events'][1]['reason'], 'already_held_no_add_no_deadline_reset')
        other = sample('c', code='sh.600001', published='2024-01-03 09:00')
        r = execute([sample(), other], initial_cash=10000., max_position_fraction=1.)
        self.assertEqual(r['metrics']['filled_trades'], 1)
        self.assertEqual(r['events'][1]['reason'], 'cash_or_budget_below_minimum_lot')
        other['news']['published_at'] = '2024-01-03 09:05'
        r = execute([sample(), other], initial_cash=10000., max_position_fraction=1.)
        self.assertEqual(r['trades'][1]['entry_at'], '2024-01-03T09:40:00+08:00')
        self.assertEqual(r['trades'][1]['quantity'], 900)

    def test_reservations_do_not_depend_on_future_order_rejections(self):
        first, second = sample(), sample('b', 'sh.600001')
        first['raw_bars'][1] = bar('2024-01-02 09:30', shares=0)
        r = execute([first, second], '2024-01-02 09:35', max_positions=1)
        self.assertEqual(r['trades'], [])
        self.assertEqual(r['events'][1]['reason'], 'position_count_limit')

    def test_vwap_price_and_slippage_reconcile_once(self):
        s = sample()
        s['raw_bars'][1] = bar('2024-01-02 09:30', high=10.2, vwap=10.1)
        s['bars'][1] = dict(s['raw_bars'][1])
        s['bars'][2]['high'] = s['raw_bars'][2]['high'] = 10.7
        r = execute([s], cfg={'slippage': .001})
        trade = r['trades'][0]
        self.assertAlmostEqual(trade['entry_price'], 10.1)
        self.assertEqual(trade['quantity'], 900)
        expected = 900 * (10.5 - 10.1) - 10 - 900 * (10.1 * .00101 + 10.5 * .00151)
        self.assertAlmostEqual(trade['net_profit'], expected)
        self.assertAlmostEqual(r['metrics']['ending_cash'], 100000 + expected)
        self.assertAlmostEqual(sum(o.get('slippage_cost', 0) for o in r['ledger']), 900 * 20.6 * .001)

    def test_no_fills_at_bad_vwap_or_limit_touch(self):
        for quote in [bar('2024-01-02 09:30', vwap=1.), bar('2024-01-02 09:30', high=11.)]:
            s = sample()
            s['raw_bars'][1] = quote
            self.assertFalse(execute([s], '2024-01-02 09:35')['trades'])
        for reason in ('limit', 'suspended', 'excluded'):
            s = sample()
            if reason == 'limit':
                s['raw_bars'][4] = bar('2024-01-03 09:30', 10.5, low=9.)
            elif reason == 'suspended':
                s['daily']['2024-01-03']['tradestatus'] = '0'
            else:
                s['unsupported_trade_days'] = {'2024-01-03'}
            r = execute([s], '2024-01-03 09:35')
            self.assertEqual(r['metrics']['closed_trades'], 0)
            if reason == 'suspended':
                self.assertIsNone(r['metrics']['objective'])

    def test_end_of_day_close_is_not_visible_before_1500(self):
        s = sample()
        s['daily']['2024-01-02']['close'] = '9.90'
        before = execute([s], '2024-01-02 14:59:59')
        after = execute([s], '2024-01-02 15:00')
        self.assertAlmostEqual(before['open_positions'][0]['marked_value'], 9000.)
        self.assertAlmostEqual(after['open_positions'][0]['marked_value'], 8910.)

    def test_weekend_deadline_uses_last_interval_confirmation(self):
        s = sample(published='2024-01-08 09:00',
                   bars=[bar('2024-01-05 14:55'), bar('2024-01-08 09:30'),
                         bar('2024-01-12 14:50'), bar('2024-01-12 14:55')])
        trade = execute([s], '2024-01-15')['trades'][0]
        self.assertEqual(trade['exit_deadline'], '2024-01-14T09:35:00+08:00')
        self.assertEqual(trade['scheduled_exit_at'], '2024-01-12T15:00:00+08:00')
        self.assertEqual(trade['exit_at'], trade['scheduled_exit_at'])
        self.assertEqual(trade['exit_reason'], 'holding_deadline')

    def test_calendar_boundary_is_not_a_fictitious_sale(self):
        s = sample()
        s['market_days'] = s['market_days'][:2]
        r = execute([s], '2024-01-02')
        self.assertEqual(r['trades'][0]['exit_deadline'], r['trades'][0]['scheduled_exit_at'])
        self.assertEqual(r['metrics']['open_positions'], 1)
