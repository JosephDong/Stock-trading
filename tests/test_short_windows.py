import copy
import unittest

from ashare_event.backtest import simulate
from ashare_event.common import ROOT, parse_time, read_json
from ashare_event.short_windows import path_labels, variant_samples, evaluate_rule, rule_grid, path_metrics
from test_temporal_rules import bar, sample


class ShortWindows(unittest.TestCase):
    def setUp(self):
        self.config = read_json(ROOT / 'configs/short_window_evaluation.json')
        self.execution = read_json(ROOT / 'configs/default.json')

    def data(self):
        s = sample()
        s['baseline'] = s['bars'][0]
        return s

    def test_closed_three_hour_window_does_not_import_next_day_price(self):
        s = self.data()
        s['news']['published_at'] = '2024-01-05T16:00:00+08:00'
        summary, windows = path_labels(s, self.config)
        short = next(w for w in windows if w['hours'] == 3)
        self.assertEqual(short['status'], 'no_trading_observation')
        self.assertIsNone(short['peak_high_return'])
        self.assertEqual(summary['first_trading_at'], '2024-01-08T09:30:00+08:00')

    def test_window_cannot_include_partial_bar_or_prices_after_deadline(self):
        s = self.data()
        s['news']['published_at'] = '2024-01-05T09:57:00+08:00'
        s['bars'][1].update(high=1000)
        s['bars'].append(bar('2024-01-13T10:00:00+08:00', high=10000))
        summary, _ = path_labels(s, self.config)
        self.assertLess(summary['peak_high_return'], 1)

    def test_peak_followed_by_reversal_is_still_a_short_gain(self):
        s = self.data()
        s['bars'][1].update(high=11, close=10.8)
        s['bars'][2].update(close=10.3)
        summary, _ = path_labels(s, self.config)
        self.assertTrue(summary['hit_high_5pct'])
        self.assertTrue(summary['peak_then_flat_or_loss'])
        self.assertEqual(summary['half_retrace_at'], s['bars'][2]['end'].isoformat())

    def test_three_hour_exit_is_delayed_by_t_plus_one(self):
        s = self.data()
        rule = dict(id='short', entry_minutes=5, holding_hours=3, take_profit=None, stop_loss=None, maximum_event_hours=168)
        result = simulate(s, rule, self.execution)
        self.assertEqual(result['status'], 'closed')
        self.assertEqual(result['entry_at'][:10], '2024-01-05')
        self.assertEqual(result['exit_at'][:10], '2024-01-08')
        self.assertGreater(result['deadline_delay_hours'], 0)

    def test_trailing_stop_does_not_use_current_bar_high_retroactively(self):
        s = self.data()
        s['bars'][1].update(high=11, low=10, close=10.9)
        s['bars'][2].update(open=10.9, high=11, low=10.9, close=11)
        s['bars'][3].update(open=10.9, high=10.9, low=10.8, close=10.8)
        s['bars'].append(bar('2024-01-08T09:35:00+08:00', opening=10.8, high=10.8, low=10.7, close=10.8))
        rule = dict(id='trail', entry_minutes=5, holding_hours=168, take_profit=None, stop_loss=None,
                    trailing_activation=.03, trailing_drawdown=.015, maximum_event_hours=168)
        result = simulate(s, rule, self.execution)
        self.assertEqual(result['exit_reason'], 'trailing_drawdown')
        self.assertEqual(result['trigger_at'], s['bars'][3]['end'].isoformat())
        self.assertEqual(result['exit_at'], s['bars'][4]['start'].isoformat())

    def test_expired_event_cannot_buy_on_late_resumption(self):
        s = self.data()
        s['news']['published_at'] = '2023-12-20T10:00:00+08:00'
        rule = dict(id='expired', entry_minutes=5, holding_hours=3, take_profit=None, stop_loss=None, maximum_event_hours=168)
        self.assertEqual(simulate(s, rule, self.execution)['status'], 'unfilled')

    def test_selected_stock_gets_the_event_budget_without_rejected_stock(self):
        s = self.data()
        s['news']['candidates'].append({'code': 'sz.000001', 'name': 'other'})
        masks = {('one', 'sh.600000'): {'V2_expert': True}}
        selected = variant_samples([s], masks, 'V2_expert', 'test')
        self.assertEqual(len(selected[0]['news']['candidates']), 1)
        self.assertEqual(len(s['news']['candidates']), 2)

    def test_rejected_event_is_kept_as_cash_in_common_denominator(self):
        result = evaluate_rule([], {}, self.execution, [dict(id='x', title='not selected', split='test')])
        self.assertEqual(result['metrics']['events'], 1)
        self.assertEqual(result['metrics']['mean_net_return'], 0)
        self.assertEqual(result['metrics']['selected_events'], 0)

    def test_preset_grid_has_eighty_four_rules(self):
        rules = rule_grid(self.config)
        self.assertEqual(len(rules), 84)
        self.assertEqual(len({r['id'] for r in rules}), 84)

    def test_missing_path_observation_is_not_counted_as_price_failure(self):
        first = self.data()
        first['bars'][1]['high'] = 11
        second = self.data()
        second['news']['id'] = 'two'
        second['news']['published_at'] = '2023-12-01T00:00:00+08:00'
        summaries, windows = [], []
        for s in [first, second]:
            summary, w = path_labels(s, self.config)
            summaries.append(summary)
            windows.extend(w)
        masks = {('one', 'sh.600000'): {'V1': True}, ('two', 'sh.600000'): {'V1': True}}
        m = path_metrics(summaries, windows, masks, 'V1', 'test', self.config)
        self.assertEqual(m['pairs'], 2)
        self.assertEqual(m['observable_pairs'], 1)
        self.assertEqual(m['no_observation_pairs'], 1)
        self.assertEqual(m['hit_high_3pct'], 1)
