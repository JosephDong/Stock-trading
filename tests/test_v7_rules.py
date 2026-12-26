"""Synthetic sessions only. Compare shared-account fills to isolated training labels."""
import copy
from datetime import timedelta
import unittest

from ashare_event.account import run_account
from ashare_event.common import parse_time
from ashare_event.cycle_training import label_pairs
from scripts.v5_train import SETTINGS, trading_rule
from scripts.v7_rules import HORIZONS, OPEN_WAITS, audit_exits, legal_schedule, rule_for


DAYS = ('2024-01-02', '2024-01-03', '2024-01-04', '2024-01-05', '2024-01-08', '2024-01-09')


def sample(days=DAYS, published=None):
    candidate = dict(code='sh.600000', name='synthetic')
    news = dict(id='a', event_group='a', probability=1., candidates=[candidate],
                published_at=published or days[0] + ' 06:00', split='train')
    starts = [parse_time(days[0] + ' 14:55') - timedelta(days=1)]
    for day in days:
        for start in ('09:30', '13:00'):
            starts.extend(parse_time(day + ' ' + start) + timedelta(minutes=5*i) for i in range(24))
    bars = [dict(start=t, end=t + timedelta(minutes=5), open=10., high=10., low=10.,
                 close=10., volume=1000000, amount=10000000.) for t in starts]
    return dict(news=news, candidate=candidate, raw_bars=bars, bars=copy.deepcopy(bars),
                daily={d: dict(tradestatus='1', preclose='10', isST='0') for d in days},
                market_days=[parse_time(d).date() for d in days],
                coverage=dict(price_through=days[-1], gap_days=[]))


def update_bar(s, when, **fields):
    for key in ('bars', 'raw_bars'):
        bar = next(b for b in s[key] if b['start'] == parse_time(when))
        bar.update(fields)
        bar['amount'] = bar['open'] * bar['volume']


def replay(s, rule, end=None):
    account = run_account([s], rule, SETTINGS[1], dict(execution_mode='interval_confirmed'),
                          end=end or s['coverage']['price_through'])
    return account, audit_exits(account, rule)


def labels(s, rule, cutoff='2024-01-10'):
    return label_pairs([s['news']], {('a', 'sh.600000'): s}, s['market_days'],
                       parse_time(cutoff), rule, SETTINGS[1],
                       {**SETTINGS[2], 'execution_mode': 'interval_confirmed'})


class StrategyBTests(unittest.TestCase):
    def test_fixed_grid_baseline_and_fee_adjusted_labels(self):
        s = sample()
        ids = set()
        self.assertEqual(rule_for(), trading_rule(0))
        for wait in OPEN_WAITS:
            self.assertEqual(rule_for(wait, 144), trading_rule(wait))
            for horizon in HORIZONS:
                with self.subTest(wait=wait, horizon=horizon):
                    rule = rule_for(wait, horizon)
                    ids.add(rule['id'])
                    account, audit = replay(s, rule)
                    t = account['trades'][0]
                    entry = parse_time('2024-01-02 09:35') + timedelta(minutes=wait)
                    self.assertEqual(parse_time(t['entry_at']), entry)
                    self.assertEqual(parse_time(t['exit_at']), entry + timedelta(hours=horizon))
                    self.assertEqual(t['quantity'], 900)
                    fees = 10 + 9000 * (.00101 + .00151)
                    self.assertAlmostEqual(t['fees'], fees)
                    self.assertAlmostEqual(t['net_profit'], -fees)
                    self.assertEqual(audit['planned_early_exits'], int(horizon < 144))
                    self.assertEqual(audit['delayed_past_plan'], 0)
                    valid, _ = labels(s, rule)
                    self.assertEqual(valid[0]['label_exit_at'], t['exit_at'])
                    self.assertAlmostEqual(valid[0]['target'], -fees / 10000)
        self.assertEqual(len(ids), 12)
        for args in [(5, 24), (0, 0), (False, 144), (0, 72), (0, 168)]:
            with self.assertRaises(ValueError):
                rule_for(*args)

    def test_publication_delay_remains_binding_after_opening_wait(self):
        account, _ = replay(sample(published='2024-01-02 07:00:01'), rule_for(30, 24))
        self.assertEqual(parse_time(account['trades'][0]['entry_order_at']), parse_time('2024-01-02 10:05'))

    def test_friday_weekend_target_never_sells_on_buy_date(self):
        for horizon in (24, 48):
            s = sample(DAYS[3:])
            rule = rule_for(60, horizon)
            account, audit = replay(s, rule)
            t = account['trades'][0]
            self.assertEqual(parse_time(t['scheduled_exit_at']), parse_time('2024-01-05 15:00'))
            self.assertEqual(legal_schedule(t), parse_time('2024-01-08 09:35'))
            self.assertEqual(parse_time(t['exit_at']), legal_schedule(t))
            self.assertEqual(labels(s, rule)[0][0]['label_exit_at'], t['exit_at'])
            self.assertEqual(audit['t1_deferred_schedules'], 1)
            self.assertEqual(audit['delayed_past_plan'], 1)
            self.assertEqual(audit['delayed_over_144h_trades'], 0)

    def test_legal_pre_weekend_exit_uses_complete_friday_close(self):
        week = ('2024-01-08', '2024-01-09', '2024-01-10', '2024-01-11', '2024-01-12', '2024-01-15')
        for horizon, days in [(48, week[3:]), (144, week)]:
            account, audit = replay(sample(days), rule_for(0, horizon))
            t = account['trades'][0]
            self.assertEqual(parse_time(t['exit_at']), parse_time('2024-01-12 15:00'))
            self.assertEqual(t['scheduled_exit_at'], t['exit_at'])
            self.assertEqual(audit['delayed_past_plan'], 0)

    def test_long_closure_can_exceed_ceiling_even_without_blocked_orders(self):
        s = sample(('2024-02-08', '2024-02-19'))
        for horizon in HORIZONS:
            account, audit = replay(s, rule_for(0, horizon))
            self.assertEqual(account['trades'][0]['holding_hours'], 264.)
            self.assertEqual(audit['blocked_sell_trades'], 0)
            self.assertEqual(audit['delayed_over_144h_trades'], 1)
            self.assertEqual(audit['max_delay_over_144h_hours'], 120.)

    def test_suspension_and_limit_touch_never_force_liquidation(self):
        s = sample()
        for day in DAYS[1:4]:
            s['daily'][day]['tradestatus'] = '0'
        update_bar(s, '2024-01-08 09:30', low=9.)
        for horizon in HORIZONS:
            rule = rule_for(0, horizon)
            pending, audit = replay(s, rule, '2024-01-08 09:37')
            self.assertEqual(pending['metrics']['open_positions'], 1)
            self.assertEqual(audit['open_over_144h_trades'], 1)
            self.assertEqual(audit['delayed_over_144h_trades'], 0)
            account, audit = replay(s, rule)
            self.assertEqual(audit['delayed_over_144h_trades'], 1)
            self.assertEqual(audit['blocked_sell_trades'], 1)
            self.assertAlmostEqual(audit['max_delay_over_144h_hours'], 5/60)
            self.assertEqual(parse_time(account['trades'][0]['exit_at']), parse_time('2024-01-08 09:40'))

    def test_pending_take_and_stop_keep_priority_through_blocked_partial_sales(self):
        for low, reason in [(10., 'take_profit'), (9.7, 'stop_loss')]:
            s = sample()
            update_bar(s, '2024-01-02 09:35', low=low, high=10.4)
            update_bar(s, '2024-01-03 09:30', low=9.)
            update_bar(s, '2024-01-03 09:35', volume=20000)
            rule = rule_for(0, 24)
            pending, _ = replay(s, rule, '2024-01-03 09:40')
            self.assertEqual(pending['trades'][0]['pending_exit_reason'], reason)
            self.assertEqual(pending['open_positions'][0]['equivalent_units'], 700.)
            account, audit = replay(s, rule)
            t = account['trades'][0]
            self.assertEqual(t['exit_reason'], reason)
            self.assertEqual(t['exit_fills'], 3)
            self.assertEqual(parse_time(t['trigger_at']), parse_time('2024-01-02 09:40'))
            self.assertEqual(audit['planned_early_exits'], 0)
            self.assertEqual(audit['delayed_past_plan'], 1)
            self.assertEqual(audit['delayed_over_144h_trades'], 0)

    def test_truncated_calendar_and_strict_cutoff_keep_labels_pending(self):
        s = sample(DAYS[2:4])
        rule = rule_for(0, 48)
        account, _ = replay(s, rule)
        t = account['trades'][0]
        self.assertEqual(t['scheduled_exit_at'], t['exit_deadline'])
        self.assertEqual(t['status'], 'open_at_data_end')
        self.assertFalse(labels(s, rule)[0])
        s['market_days'].append(parse_time('2024-01-08').date())
        self.assertFalse(labels(s, rule, '2024-01-05 15:00')[0])
        self.assertEqual(len(labels(s, rule, '2024-01-05 15:00:01')[0]), 1)

    def test_shared_account_reconciles_two_codes_with_different_exits(self):
        first, second = sample(), sample()
        second['candidate']['code'] = 'sh.600001'
        second['news'].update(id='b', event_group='b')
        update_bar(first, '2024-01-02 09:35', high=10.5)
        rule = rule_for(0, 48)
        for end, count in [('2024-01-03', 1), ('2024-01-04', 2)]:
            account = run_account([first, second], rule, SETTINGS[1],
                                  dict(execution_mode='interval_confirmed'), end=end)
            audit = audit_exits(account, rule)
            self.assertEqual(account['metrics']['closed_trades'], count)
            self.assertEqual(account['metrics']['open_positions'], 2 - count)
            self.assertEqual(audit['planned_early_exits'], count - 1)
            self.assertEqual(audit['t1_violations'], 0)

    def test_audit_is_read_only_and_rejects_inconsistent_fills_and_deadlines(self):
        rule = rule_for(0, 24)
        account, _ = replay(sample(), rule)
        original = copy.deepcopy(account)
        audit_exits(account, rule)
        self.assertEqual(account, original)
        for field in ('exit_deadline', 'scheduled_exit_at'):
            broken = copy.deepcopy(account)
            broken['trades'][0][field] = '2024-01-02 15:00'
            with self.assertRaises(ValueError):
                audit_exits(broken, rule)
        sale = next(r for r in account['ledger'] if r['action'] == 'sell')
        sale['fee'] += 1.
        with self.assertRaises(ValueError):
            audit_exits(account, rule)
        sale.update(order_at='2024-01-02 14:55', at='2024-01-02 15:00')
        with self.assertRaisesRegex(ValueError, 'T[+]1'):
            audit_exits(account, rule)


if __name__ == '__main__':
    unittest.main()
