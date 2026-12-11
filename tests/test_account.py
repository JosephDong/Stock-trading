import copy
import unittest
from datetime import timedelta

from ashare_event.account import run_account
from ashare_event.common import parse_time


def candle(at, price=10., high=None, low=None, volume=1000000, factor=1.):
    start = parse_time(at)
    return {'start': start, 'end': start + timedelta(minutes=5), 'open': price,
            'high': high if high is not None else price, 'low': low if low is not None else price,
            'close': price, 'volume': volume, 'amount': volume * price, 'adjustment_factor': factor}


def make_sample(news_id='one', code='sh.600000', published='2024-01-02T09:00:00+08:00', bars=None, days=None):
    days = days or ['2024-01-02', '2024-01-03', '2024-01-04', '2024-01-05', '2024-01-08', '2024-01-09']
    bars = bars or [candle('2024-01-02T09:25:00+08:00'),
                    candle('2024-01-02T09:30:00+08:00', high=10.6),
                    candle('2024-01-02T09:35:00+08:00'),
                    candle('2024-01-03T09:30:00+08:00', 10.5),
                    candle('2024-01-03T09:35:00+08:00', 10.5)]
    candidate = {'code': code, 'name': code}
    return {'news': {'id': news_id, 'event_group': news_id, 'title': news_id, 'split': 'test',
                     'published_at': published, 'candidates': [candidate]},
            'candidate': candidate, 'bars': copy.deepcopy(bars), 'raw_bars': copy.deepcopy(bars),
            'baseline': bars[0], 'daily': {d: {'tradestatus': '1', 'preclose': '10', 'isST': '0'} for d in days},
            'market_days': [parse_time(d).date() for d in days]}


class SharedAccountTests(unittest.TestCase):
    def setUp(self):
        self.execution = {'processing_minutes': 5, 'entry_expiry_hours': 24, 'event_capital': 10000,
                          'commission_rate': .0003, 'minimum_commission': 5., 'transfer_fee_rate': .00001,
                          'sell_stamp_duty': .0005, 'slippage': 0., 'participation_limit': .01}
        self.rule = {'id': 'fixed', 'entry_minutes': 30, 'take_profit': .05, 'stop_loss': .03,
                     'holding_hours': 144, 'entry_signal_hours': 168, 'exit_before_closed_deadline': True}

    def run_account(self, samples, config=None, end='2024-01-03'):
        return run_account(samples, self.rule, self.execution, config or {}, start='2024-01-02', end=end)

    def test_hand_computed_cash_fees_and_t_plus_one(self):
        result = self.run_account([make_sample()])
        trade = result['trades'][0]
        # 900 shares at 10, purchase fee 5 + .09; sale at 10.5,
        # sale fee 5 + 9450 * (.0005 + .00001).
        expected = 9450 - 9000 - 5.09 - (5 + 9450 * .00051)
        self.assertEqual(trade['quantity'], 900)
        self.assertEqual(trade['exit_at'], '2024-01-03T09:30:00+08:00')
        self.assertAlmostEqual(trade['net_profit'], expected)
        self.assertAlmostEqual(result['metrics']['ending_cash'], 100000 + expected)
        self.assertEqual(result['metrics']['open_positions'], 0)
        for row in result['ledger']:
            self.assertAlmostEqual(row['cash'] + row['market_value'], row['equity'])

    def test_shared_cash_max_five_names_and_fixed_order(self):
        samples = [make_sample(str(i), 'sh.60000' + str(i)) for i in range(6)]
        # Reverse input must not change common-timestamp signal priority.
        a = self.run_account(samples)
        b = self.run_account(list(reversed(samples)))
        self.assertEqual(a['trades'], b['trades'])
        self.assertEqual(a['metrics']['filled_trades'], 5)
        self.assertEqual(a['metrics']['max_positions'], 5)
        self.assertEqual(a['events'][-1]['reason'], 'position_count_limit')
        self.assertGreaterEqual(min(row['cash'] for row in a['ledger']), 0)

    def test_duplicate_stock_does_not_add_or_reset_deadline(self):
        one = make_sample()
        two = make_sample('two', published='2024-01-02T09:05:00+08:00')
        result = self.run_account([one, two])
        self.assertEqual(len(result['trades']), 1)
        self.assertEqual(result['events'][1]['reason'], 'already_held_no_add_no_deadline_reset')
        self.assertEqual(result['trades'][0]['exit_deadline'], '2024-01-08T09:30:00+08:00')

    def test_event_budget_divided_and_failed_stock_not_redistributed(self):
        one, two = make_sample(), make_sample(code='sh.600001')
        candidates = [one['candidate'], two['candidate']]
        one['news']['candidates'] = two['news']['candidates'] = candidates
        for bar in two['raw_bars']:
            bar['open'] = 11.  # all buy openings locked at upper limit
        result = self.run_account([one, two])
        self.assertEqual(len(result['trades']), 1)
        self.assertEqual(result['trades'][0]['budget'], 5000)
        self.assertEqual(result['trades'][0]['quantity'], 400)

    def test_volume_is_previous_completed_bar_and_partial_sales_release_only_proceeds(self):
        sample = make_sample()
        sample['raw_bars'][0]['volume'] = sample['bars'][0]['volume'] = 20000
        sample['raw_bars'][2]['volume'] = sample['bars'][2]['volume'] = 10000
        # Entry cap 200 shares; first sale cap 100; second sale closes remaining 100.
        result = self.run_account([sample])
        self.assertEqual(result['trades'][0]['quantity'], 200)
        self.assertEqual(result['trades'][0]['exit_fills'], 2)
        self.assertEqual(result['trades'][0]['exit_at'], '2024-01-03T09:35:00+08:00')
        self.assertEqual(result['metrics']['partial_sell_fills'], 1)

    def test_limit_down_does_not_release_cash_and_open_not_falsely_closed(self):
        sample = make_sample()
        for bar in sample['bars'][3:] + sample['raw_bars'][3:]:
            bar.update(open=9., high=9., low=9., close=9.)
        result = self.run_account([sample])
        self.assertEqual(result['metrics']['closed_trades'], 0)
        self.assertEqual(result['metrics']['open_positions'], 1)
        self.assertEqual(result['trades'][0]['status'], 'open_at_data_end')
        self.assertAlmostEqual(result['metrics']['ending_cash'], 100000 - 9005.09)
        self.assertAlmostEqual(result['metrics']['ending_equity'], 100000 - 9005.09 + 8100)
        self.assertGreater(result['metrics']['blocked_sell_observations'], 0)

    def test_weekend_deadline_uses_exchange_calendar_last_slot(self):
        days = ['2024-01-08', '2024-01-09', '2024-01-10', '2024-01-11', '2024-01-12', '2024-01-15']
        bars = [candle('2024-01-08T09:25:00+08:00'), candle('2024-01-08T09:30:00+08:00'),
                candle('2024-01-12T14:50:00+08:00'), candle('2024-01-12T14:55:00+08:00')]
        sample = make_sample(published='2024-01-08T09:00:00+08:00', bars=bars, days=days)
        result = run_account([sample], self.rule, self.execution, {}, '2024-01-08', '2024-01-15')
        trade = result['trades'][0]
        self.assertEqual(trade['exit_deadline'], '2024-01-14T09:30:00+08:00')
        self.assertEqual(trade['exit_at'], '2024-01-12T14:55:00+08:00')
        self.assertLessEqual(trade['holding_hours'], 144)

    def test_completed_bar_trigger_never_executes_at_same_bar_open(self):
        sample = make_sample(bars=[candle('2024-01-02T09:25:00+08:00'),
                                   candle('2024-01-02T09:30:00+08:00'),
                                   candle('2024-01-03T09:30:00+08:00', high=10.6),
                                   candle('2024-01-03T09:35:00+08:00', 10.4)])
        result = self.run_account([sample])
        self.assertEqual(result['trades'][0]['trigger_at'], '2024-01-03T09:35:00+08:00')
        self.assertEqual(result['trades'][0]['exit_at'], '2024-01-03T09:35:00+08:00')
        self.assertEqual(result['trades'][0]['exit_price'], 10.4)

    def test_adjusted_equivalent_shares_cash_and_nav_reconcile(self):
        sample = make_sample()
        # Two-for-one equivalent: raw price 5.25, adjusted price 10.5.
        for bar in sample['raw_bars'][3:]:
            bar.update(open=5.25, high=5.25, low=5.25, close=5.25)
        for bar in sample['bars'][3:]:
            bar['adjustment_factor'] = 2.
        sample['daily']['2024-01-03']['preclose'] = '5'
        result = self.run_account([sample])
        sale = next(row for row in result['ledger'] if row['action'] == 'sell')
        self.assertAlmostEqual(sale['equivalent_raw_shares'], 1800)
        self.assertAlmostEqual(sale['gross'], 9450)
        self.assertAlmostEqual(result['metrics']['ending_equity'],
                               100000 + result['trades'][0]['net_profit'])

    def test_cash_calendar_includes_no_news_days(self):
        result = self.run_account([], {'market_days': ['2024-01-02', '2024-01-03', '2024-01-04']}, end='2024-01-04')
        self.assertEqual(len(result['daily_equity']), 3)
        self.assertEqual(result['metrics']['objective'], 0)
        self.assertEqual(result['metrics']['total_return'], 0)
        self.assertTrue(all(row['equity'] == 100000 for row in result['daily_equity']))

    def test_same_security_later_window_continues_suspended_position(self):
        first = make_sample()
        for bar in first['bars'][3:] + first['raw_bars'][3:]:
            bar.update(open=9., high=9., low=9., close=9.)
        # A later event window carries Jan 4 publicly observable resumption bars.
        # Its Jan 9 news is outside the admission boundary and cannot trade.
        second = make_sample('later', published='2024-01-09T09:00:00+08:00',
                             bars=[candle('2024-01-04T09:30:00+08:00', 9.2),
                                   candle('2024-01-04T09:35:00+08:00', 9.2)])
        result = self.run_account([first, second], end='2024-01-04')
        self.assertEqual(len(result['events']), 1)
        self.assertEqual(result['trades'][0]['exit_at'], '2024-01-04T09:30:00+08:00')
        self.assertEqual(result['metrics']['open_positions'], 0)
        self.assertGreater(result['trades'][0]['blocked_sell_observations'], 0)

    def test_missing_post_window_prices_never_imply_complete_low_risk_result(self):
        sample = make_sample()
        for bar in sample['bars'][3:] + sample['raw_bars'][3:]:
            bar.update(open=9., high=9., low=9., close=9.)
        result = self.run_account([sample], end='2024-01-09')
        self.assertFalse(result['metrics']['marking_complete'])
        self.assertEqual(result['metrics']['stale_open_positions'], ['sh.600000'])
        self.assertIsNone(result['metrics']['objective'])
        self.assertEqual(result['trades'][0]['status'], 'open_at_data_end')

    def test_zero_volume_placeholder_neither_fills_nor_triggers_a_future_price(self):
        bars = [candle('2024-01-02T09:25:00+08:00'),
                candle('2024-01-02T09:30:00+08:00'),
                candle('2024-01-02T09:35:00+08:00', price=1, low=0, volume=0),
                candle('2024-01-03T09:30:00+08:00'),
                candle('2024-01-03T09:35:00+08:00')]
        result = self.run_account([make_sample(bars=bars)])
        self.assertEqual(result['metrics']['closed_trades'], 0)
        self.assertIsNone(result['trades'][0]['pending_exit_reason'])
        self.assertAlmostEqual(result['trades'][0]['max_adverse_return'], 0)

    def test_current_bar_volume_size_does_not_change_entry_quantity(self):
        sample = make_sample()
        baseline = self.run_account([sample])
        sample['bars'][1]['volume'] = sample['raw_bars'][1]['volume'] = 1
        low_current_volume = self.run_account([sample])
        self.assertEqual(baseline['trades'][0]['quantity'], low_current_volume['trades'][0]['quantity'])

    def test_overlapping_conflicting_adjustment_series_is_rejected(self):
        one, two = make_sample(), make_sample('two')
        two['bars'][1]['open'] *= 2
        with self.assertRaisesRegex(ValueError, 'conflicting overlapping'):
            self.run_account([one, two])


if __name__ == '__main__':
    unittest.main()
