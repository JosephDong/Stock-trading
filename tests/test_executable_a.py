import copy
import unittest

from ashare_event.backtest import last_market_open_before, simulate
from ashare_event.common import ROOT, parse_time, read_json
from ashare_event.train_executable_a import executable_target, frozen_rules
from test_temporal_rules import bar, sample


class ExecutableTraining(unittest.TestCase):
    def setUp(self):
        self.config = read_json(ROOT / 'configs/executable_a_training.json')
        self.execution = read_json(ROOT / 'configs/default.json')

    def test_labels_use_executable_net_and_severe_losses(self):
        label = executable_target({'net_return': -.08, 'max_adverse_return': -.12, 'status': 'closed'}, self.config)
        self.assertAlmostEqual(label['target'], -.08 - 2 * .03 - .07)
        small = executable_target({'net_return': -.02, 'max_adverse_return': -.03, 'status': 'closed'}, self.config)
        self.assertAlmostEqual(small['target'], -.02)

    def test_unresolved_trade_is_not_a_training_profit(self):
        with self.assertRaises(ValueError):
            executable_target({'net_return': None, 'status': 'open_at_data_end'}, self.config)

    def test_frozen_thresholds_unchanged_and_hold_is_144(self):
        rules = frozen_rules(self.config)
        self.assertEqual(rules['V1']['take_profit'], .05)
        self.assertEqual(rules['V1']['stop_loss'], .03)
        self.assertEqual(rules['V2_learned']['take_profit'], .03)
        self.assertEqual(rules['V2_learned']['stop_loss'], .02)
        self.assertTrue(all(r['holding_hours'] == 144 for r in rules.values()))
        self.assertTrue(all('maximum_event_hours' not in r for r in rules.values()))

    def test_weekend_deadline_uses_previous_market_slot(self):
        dates = [parse_time(d).date() for d in ['2024-01-04', '2024-01-05', '2024-01-08']]
        target = parse_time('2024-01-06T10:00:00+08:00')
        self.assertEqual(last_market_open_before(target, dates), parse_time('2024-01-05T14:55:00+08:00'))

    def test_six_day_hold_counts_from_fill_and_exits_before_closed_deadline(self):
        s = sample()
        s['news']['published_at'] = '2023-12-29T16:00:00+08:00'
        s['bars'] = [bar('2023-12-29T14:55:00+08:00'), bar('2024-01-02T09:30:00+08:00'),
                     bar('2024-01-08T09:30:00+08:00')]
        s['raw_bars'] = copy.deepcopy(s['bars'])
        s['daily'] = {d: dict(tradestatus='1', preclose='10', isST='0') for d in ['2023-12-29', '2024-01-02', '2024-01-08']}
        s['market_days'] = [parse_time(d).date() for d in s['daily']]
        rule = dict(id='six_days', entry_minutes=5, holding_hours=144, take_profit=None, stop_loss=None, exit_before_closed_deadline=True, entry_signal_hours=168)
        t = simulate(s, rule, self.execution)
        self.assertEqual(t['entry_at'], '2024-01-02T09:30:00+08:00')
        self.assertEqual(t['exit_deadline'], '2024-01-08T09:30:00+08:00')
        self.assertEqual(t['holding_hours'], 144)

    def test_limit_down_delays_exit_and_records_overrun(self):
        s = sample()
        s['news']['published_at'] = '2024-01-02T09:30:00+08:00'
        s['bars'] = [bar('2024-01-02T09:30:00+08:00'), bar('2024-01-02T09:35:00+08:00'),
                     bar('2024-01-08T09:35:00+08:00', opening=9, high=9, low=9, close=9),
                     bar('2024-01-08T09:40:00+08:00', opening=9.1, high=9.2, low=9.1, close=9.1)]
        s['raw_bars'] = copy.deepcopy(s['bars'])
        s['daily'] = {d: dict(tradestatus='1', preclose='10', isST='0') for d in ['2024-01-02', '2024-01-08']}
        s['market_days'] = [parse_time(d).date() for d in s['daily']]
        rule = dict(id='locked', entry_minutes=5, holding_hours=144, take_profit=None, stop_loss=None, exit_before_closed_deadline=True)
        t = simulate(s, rule, self.execution)
        self.assertEqual(t['exit_at'], '2024-01-08T09:40:00+08:00')
        self.assertEqual(t['blocked_sell_observations'], 1)
        self.assertTrue(t['exit_delayed_beyond_holding_limit'])
        self.assertAlmostEqual(t['deadline_delay_hours'], 5 / 60)
