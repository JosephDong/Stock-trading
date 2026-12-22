"""Synthetic regular and post-close bars. No historical prices are read."""
import unittest
from datetime import timedelta

from ashare_event.account import run_account
from ashare_event.common import parse_time
from ashare_event.cycle_market import covered_samples


DATES = ('2026-07-06', '2026-07-07')
CALENDAR = [parse_time(day).date() for day in DATES]


def bar(start, shares=100000):
    return {'start': start, 'end': start + timedelta(minutes=5),
            'open': 10., 'high': 10., 'low': 10., 'close': 10.,
            'volume': shares, 'amount': 10. * shares}


class Market:
    adjust_on_open = True

    def __init__(self):
        self.rows = [bar(parse_time(day + ' ' + start) + timedelta(minutes=5 * i))
                     for day in DATES for start in ('09:30', '13:00') for i in range(24)]
        self.rows[47] = bar(parse_time('2026-07-06 14:55'), 30000)

    def bars(self, code, start, end):
        return sorted(self.rows, key=lambda row: row['start'])

    def daily(self, code, start, end, adjustflag='3'):
        return [{'date': day, 'code': code, 'preclose': '10', 'open': '10',
                 'close': '10.10' if day == DATES[1] else '10', 'tradestatus': '1',
                 'isST': '0', 'adjustflag': adjustflag} for day in DATES]

    def cached(self, *args, **kwargs):
        return [{'ipoDate': '2020-01-02'}]


def samples(market):
    news = [{'id': 'a', 'published_at': '2026-07-06 16:00',
             'candidates': [{'code': 'sh.600000'}]}]
    return covered_samples(news, market, CALENDAR, parse_time('2026-07-08'),
                           {'market_buffer_days': 18})


class SessionTests(unittest.TestCase):
    def test_out_of_session_prints_do_not_change_coverage_or_previous_volume(self):
        market = Market()
        reference = samples(market)
        for day in DATES:
            for at in ('09:25', '09:31', '11:30', '12:55', '15:00', '15:05', '15:25'):
                market.rows.append(bar(parse_time(day + ' ' + at), 1))
        feeds, coverage = samples(market)
        self.assertEqual((feeds, coverage), reference)
        self.assertEqual(coverage[0]['gap_days'], [])
        self.assertEqual(coverage[0]['bars'], 96)
        self.assertEqual(feeds[0]['baseline']['end'], parse_time('2026-07-06 15:00'))
        result = run_account(feeds, {'entry_minutes': 180}, {'slippage': 0.},
                             {'market_days': CALENDAR, 'execution_mode': 'interval_confirmed'},
                             DATES[0], DATES[1])
        trade = result['trades'][0]
        self.assertEqual(trade['entry_at'], '2026-07-07T09:35:00+08:00')
        self.assertEqual(trade['quantity'], 300)
        self.assertEqual(trade['entry_price'], 10.)
        self.assertEqual(trade['marked_value'], 3030.)  # Official close, not the final bar price.

    def test_nonstandard_or_duplicate_bar_cannot_replace_missing_slot(self):
        for kind in ('after_close', 'duplicate', 'short'):
            with self.subTest(kind=kind):
                market = Market()
                missing = market.rows.pop(3)
                market.rows.append({'after_close': bar(parse_time('2026-07-06 15:05')),
                                    'duplicate': market.rows[0].copy(),
                                    'short': {**missing, 'end': missing['end'] - timedelta(seconds=1)}}[kind])
                feeds, coverage = samples(market)
                self.assertEqual(coverage[0]['gap_days'], [DATES[0]])
                self.assertEqual(len(feeds[0]['bars']), 95)
                self.assertEqual(len(feeds[0]['raw_bars']), 95)

    def test_conflicting_duplicate_rejects_inconsistent_feed(self):
        market = Market()
        market.rows.append(bar(market.rows[0]['start'], 1))
        feeds, coverage = samples(market)
        self.assertEqual(feeds, [])
        self.assertEqual(coverage[0]['status'], 'missing')
        self.assertIn('Conflicting five-minute observations', coverage[0]['reason'])
