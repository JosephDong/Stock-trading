"""Synthetic order clocks, closures, cash and liquidity for the supplementary controls."""
import copy
from datetime import timedelta
import unittest

from ashare_event.common import parse_time
from scripts.v7_account import replay as baseline
from scripts.v7_deadline import Calendar, POLICIES, replay, rule
from tests.test_v7_rules import DAYS, sample, update_bar


WEEK = DAYS + ('2024-01-10', '2024-01-11', '2024-01-12', '2024-01-15', '2024-01-16')
FRIDAY = WEEK[3:]
MODEL = dict(last_outcome='2023-12-29', features=['score'], mean=[0.], scale=[1.],
             weights=[1.], intercept=0., threshold=.5)


def panel(*samples, end=None):
    for s in samples:
        s['candidate'].update(eligible=True, features={'score': 1.})
    rows = [s['news'] for s in samples]
    prices = {(s['news']['id'], s['candidate']['code']): s for s in samples}
    days = sorted({d for s in samples for d in s['market_days']})
    return (rows, prices, days, parse_time(days[0]),
            parse_time(end) if end else parse_time(days[-1]) + timedelta(days=1))


class DeadlineControlTests(unittest.TestCase):
    def test_all_controls_reuse_fixed_scores_and_original_144_reconciles(self):
        part = panel(sample(FRIDAY))
        before = copy.deepcopy(part)
        original = baseline(part, MODEL, '0-144')
        for policy in POLICIES:
            run = replay(part, MODEL, policy)
            stress = replay(part, MODEL, policy, True)
            for key in ('scores', 'selected'):
                self.assertEqual(original[key], run[key])
                self.assertEqual(run[key], stress[key])
            self.assertEqual(run['selected'], run['admitted'])
            self.assertEqual(run['screen'], stress['screen'])
            self.assertGreater(stress['metrics']['fees'], run['metrics']['fees'])
            self.assertEqual(run['rule']['entry_minutes'], 180)
            self.assertEqual(run['rule']['open_wait'], 0)
            self.assertEqual(run['rule']['take_profit'], .03)
            self.assertEqual(run['rule']['stop_loss'], .02)
            if policy == 't1_144':
                self.assertEqual(original['ledger'], run['ledger'])
                self.assertEqual(original['trades'], run['trades'])
            else:
                self.assertEqual(run['trades'][0]['holding_hours'], 96)
        self.assertEqual(part, before)
        with self.assertRaises(ValueError):
            rule('unregistered')
        with self.assertRaises(ValueError):
            replay(part, {**MODEL, 'last_outcome': '2024-01-05'}, 'early_96')

    def test_second_possible_buy_date_blocks_even_if_first_buy_would_fill(self):
        days = ('2024-02-07', '2024-02-08', '2024-02-19', '2024-02-20')
        # The first order is 09:35, so tomorrow's 09:35 confirmation is still valid.
        part = panel(sample(days, '2024-02-07 06:30:01'))
        unguarded = replay(part, MODEL, 'early_96')
        self.assertEqual(parse_time(unguarded['trades'][0]['entry_at']), parse_time('2024-02-07 09:40'))
        for policy in ('t1_144', 'guarded_96'):
            run = replay(part, MODEL, policy)
            audit = run['screen'][0]
            self.assertEqual(audit['possible_entries'], 48)
            self.assertEqual(list(audit['earliest_by_date']), list(days[:2]))
            self.assertEqual(parse_time(audit['first_t1_by_date'][days[1]]), parse_time('2024-02-19 09:35'))
            self.assertEqual(run['metrics']['blocked_t1_signals'], 1)
            self.assertEqual(run['selected'], unguarded['selected'])
            self.assertFalse(run['admitted'])
            self.assertFalse(run['trades'])
        # A 09:30 first order expires before the next day's first confirmation.
        earlier = replay(panel(sample(days, '2024-02-07 06:30')), MODEL, 't1_144')
        self.assertEqual(list(earlier['screen'][0]['earliest_by_date']), [days[0]])
        self.assertEqual(earlier['metrics']['blocked_signals'], 0)

    def test_three_confirmations_include_deadline_but_never_count_closed_hours(self):
        # Tuesday -> Saturday plan; Friday 15:00 then Monday 09:35 and 09:40.
        for pub, slots in [('06:30', 2), ('06:30:01', 3)]:
            part = panel(sample(WEEK, '2024-01-02 ' + pub))
            guarded = replay(part, MODEL, 'guarded_96')
            self.assertEqual(guarded['screen'][0]['minimum_slots'], slots)
            self.assertEqual(guarded['metrics']['blocked_buffer_signals'], int(slots < 3))
            unguarded = replay(part, MODEL, 'early_96')
            self.assertEqual(parse_time(unguarded['trades'][0]['exit_at']), parse_time('2024-01-05 15:00'))
            self.assertEqual(unguarded['metrics']['blocked_signals'], 0)
        # Monday's earliest entry has 48 opportunities. The closing fill has one.
        monday = panel(sample(WEEK[4:]))
        self.assertEqual(replay(monday, MODEL, 'guarded_96')['screen'][0]['minimum_slots'], 1)

    def test_calendar_screen_never_depends_on_quotes_or_returns(self):
        part = panel(sample(FRIDAY))
        absent = (part[0], {}, *part[2:])
        for policy in POLICIES:
            actual, missing = replay(part, MODEL, policy), replay(absent, MODEL, policy)
            self.assertEqual(actual['admitted'], missing['admitted'])
            self.assertEqual(actual['screen'], missing['screen'])
            self.assertEqual(missing['metrics']['missing_or_partial'], 1)
        short = panel(sample(FRIDAY[:2]))
        for policy in ('t1_144', 'guarded_96'):
            self.assertEqual(replay(short, MODEL, policy)['metrics']['blocked_calendar_signals'], 1)
        unscreened = replay(short, MODEL, 'early_96')
        self.assertEqual(unscreened['metrics']['open_positions'], 1)
        self.assertEqual(unscreened['metrics']['blocked_signals'], 0)

    def test_rejected_news_does_not_remove_an_existing_holdings_quotes(self):
        first = sample(FRIDAY[:1])
        second = sample(FRIDAY[1:])
        second['news'].update(id='b', event_group='b')
        part = panel(first, second)
        guarded, unguarded = [replay(part, MODEL, p) for p in ('guarded_96', 'early_96')]
        self.assertEqual(len(guarded['selected']), 2)
        self.assertEqual(guarded['admitted'], [('a', 'sh.600000')])
        self.assertEqual(guarded['metrics']['blocked_buffer_signals'], 1)
        self.assertEqual(guarded['trades'], unguarded['trades'])
        self.assertEqual(guarded['trades'][0]['holding_hours'], 96.)

    def test_ten_minute_partial_exit_delay_is_separate_from_ceiling(self):
        s = sample(FRIDAY)
        for day in ('2024-01-09', '2024-01-11'):
            update_bar(s, day + ' 09:30', volume=20000)
        part = panel(s)
        for policy in POLICIES:
            result = replay(part, MODEL, policy)
            m = result['metrics']
            self.assertEqual(result['trades'][0]['exit_fills'], 3)
            self.assertEqual(m['delayed_past_plan'], 1)
            self.assertEqual(m['delayed_over_144h_trades'], int(policy == 't1_144'))
            self.assertAlmostEqual(m['max_delay_over_144h_hours'], 10/60 if policy == 't1_144' else 0.)

    def test_t1_and_stop_priority_unchanged_no_forced_exit_at_ceiling(self):
        s = sample(FRIDAY)
        update_bar(s, '2024-01-05 09:35', low=9.5, high=10.5)
        for d in ('2024-01-08', '2024-01-09', '2024-01-10'):
            s['daily'][d]['tradestatus'] = '0'
        update_bar(s, '2024-01-11 09:30', low=9.)
        pending = replay(panel(s, end='2024-01-11 09:38'), MODEL, 'guarded_96')
        self.assertEqual(pending['metrics']['open_over_144h_trades'], 1)
        self.assertEqual(pending['trades'][0]['pending_exit_reason'], 'stop_loss')
        sold = replay(panel(s), MODEL, 'guarded_96')
        self.assertEqual(sold['metrics']['delayed_over_144h_trades'], 1)
        self.assertEqual(sold['metrics']['blocked_sell_trades'], 1)
        self.assertEqual(sold['trades'][0]['exit_reason'], 'stop_loss')
        self.assertEqual(parse_time(sold['trades'][0]['exit_at']), parse_time('2024-01-11 09:40'))

    def test_seven_day_entry_signal_expires_strictly(self):
        calendar = Calendar(['2024-01-02', '2024-01-09', '2024-01-10', '2024-01-16'])
        self.assertEqual(calendar.entries(parse_time('2024-01-02 14:00'))[-1],
                         parse_time('2024-01-09 13:55'))
        closed = Calendar(['2024-01-02', '2024-01-10', '2024-01-16'])
        self.assertEqual(closed.entries(parse_time('2024-01-02 14:00')), [])


if __name__ == '__main__':
    unittest.main()
