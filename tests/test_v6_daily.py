"""Synthetic admission clocks and retry accounting. No original data required."""
from datetime import timedelta
import unittest

from ashare_event.common import parse_time
from scripts.v6_daily import FIRST, RANDOM, SEEDS, TOP, Signal, first_slots, outcome, pick, screen


DAYS = [parse_time(d).date() for d in ('2026-07-03', '2026-07-06', '2026-07-07')]
RULE = dict(entry_minutes=180, open_wait=0, entry_signal_hours=168)


def event(uid, when, *codes):
    return dict(id=uid, published_at=when, modified_at=when, candidates=[dict(code=c) for c in codes])


def slots(events, values):
    scores = [dict(id=e['id'], code=c['code'], score=values[e['id']])
              for e in events for c in e['candidates']]
    return first_slots(events, scores, DAYS, RULE)


class AdmissionTests(unittest.TestCase):
    def test_only_eligible_at_order_start_even_when_next_order_precedes_confirmation(self):
        events = [event('x', '2026-07-03 16:00', 'b'), event('y', '2026-07-06 06:30', 'a'),
                  event('z', '2026-07-06 06:30:01', 'c'), event('w', '2026-07-06 09:31', 'd')]
        scores = dict(x=-.001, y=0., z=10., w=20.)
        groups, audit = slots(events[::-1], scores)
        self.assertEqual(len(audit), 4)
        group = groups[DAYS[1]]
        self.assertEqual([s.key for s in group], [('x', 'b'), ('y', 'a')])
        self.assertEqual(group[0].at, parse_time('2026-07-06 09:30'))
        self.assertEqual(pick(group, FIRST).key, ('x', 'b'))
        self.assertEqual(pick(group, TOP).key, ('y', 'a'))
        earlier, _ = slots(events[:2], scores)
        self.assertEqual(group, earlier[DAYS[1]])
        self.assertEqual({pick(group, RANDOM, seed) for seed in SEEDS}, set(group))
        self.assertEqual([pick(group, RANDOM, seed) for seed in SEEDS],
                         [pick(earlier[DAYS[1]], RANDOM, seed) for seed in SEEDS])

    def test_tied_scores_and_times_break_by_news_then_code(self):
        group = slots([event('b', '2026-07-06 09:10', 'a'),
                       event('a', '2026-07-06 09:10', 'z', 'c')], dict(a=1., b=1.))[0][DAYS[1]]
        self.assertEqual(pick(group, TOP), pick(group, FIRST))
        self.assertEqual(group[0].key, ('a', 'c'))
        self.assertEqual(group[0].at, parse_time('2026-07-06 13:00'))

    def test_expired_signal_has_no_slot(self):
        groups, audit = slots([event('old', '2026-06-26 09:30', 'a')], dict(old=1.))
        self.assertEqual(groups, {})
        self.assertTrue(audit[0][1])

    def test_ignore_future_revision_by_rejecting_the_run(self):
        edited = dict(event('a', '2026-07-06 06:00', 'b'), modified_at='2026-07-06 09:31')
        with self.assertRaises(ValueError):
            slots([edited], dict(a=1.))

    def test_one_slot_preserves_original_candidates_and_never_backfills(self):
        events = [event('a', '2026-07-06 08:00', 'x', 'y'), event('b', '2026-07-06 09:30', 'z')]
        admitted = screen(events, {('a', 'x')})
        self.assertEqual(len(admitted), 1)
        self.assertEqual(admitted[0]['candidates'], [{'code': 'x'}])
        self.assertEqual(len(events[0]['candidates']), 2)


class RetryTests(unittest.TestCase):
    def setUp(self):
        self.signal = Signal(parse_time('2026-07-06 10:00'), parse_time('2026-07-06 07:00'), ('a', 'x'), .1)

    def test_expiry_is_not_an_attempt(self):
        event = dict(status='unfilled', reason='entry_expired', blocked_buy_observations=48)
        d = outcome(event, None, self.signal)
        self.assertEqual((d['重试次数'], d['净盈亏'], d['成交']), (47, 0., 0))
        self.assertEqual(outcome(dict(event, blocked_buy_observations=0), None, self.signal)['重试次数'], 0)
        skipped = dict(status='skipped', reason='position_count_limit', blocked_buy_observations=1)
        self.assertEqual(outcome(skipped, None, self.signal)['重试次数'], 1)

    def test_cross_day_retry_confirmation_and_severity(self):
        event = dict(status='closed', reason='stop_loss', blocked_buy_observations=42)
        order = parse_time('2026-07-07 09:30')
        trade = dict(entry_order_at=order, entry_at=order + timedelta(minutes=5),
                     entry_cash=8000., net_profit=-400., return_on_deployed_cash=-.05)
        d = outcome(event, trade, self.signal)
        self.assertEqual((d['重试次数'], d['重试成交'], d['跨日成交'], d['重亏']), (42, 1, 1, 1))
        with self.assertRaises(ValueError):
            outcome(event, dict(trade, entry_at=order), self.signal)


if __name__ == '__main__':
    unittest.main()
