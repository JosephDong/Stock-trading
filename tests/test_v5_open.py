"""Synthetic exchange clock and point-in-time tests for V5 opening signals."""
import math
import unittest
from datetime import timedelta

from ashare_event.common import parse_time
from scripts.v5_open import DESCRIPTIONS, decision_time, opening_features


DAY = '2024-01-08'


def at(clock):
    return parse_time(DAY + ' ' + clock)


def candle(start, price=10., high=10., low=10., close=10., shares=100, vwap=10.):
    return {'start': start, 'end': start + timedelta(minutes=5),
            'open': price, 'high': high, 'low': low, 'close': close,
            'volume': shares, 'amount': shares * vwap}


def sample():
    bars = [candle(at('09:30'), 10.5, 10.8, 10.4, 10.7, 100, 10.6),
            candle(at('09:35'), 10.7, 10.7, 10.2, 10.3, 200, 10.4),
            candle(at('09:40'), 10.3, 10.3, 9.9, 10., 300, 10.1)]
    return {'candidate': {'code': 'sh.600000'}, 'raw_bars': bars,
            'daily': {DAY: {'tradestatus': '1', 'preclose': '10', 'adjustflag': '3'}}}


class DecisionClock(unittest.TestCase):
    calendar = [at('10:00').date(), '2024-01-05', '2024-01-09', DAY]

    def test_wait_is_a_floor_after_rollover(self):
        for wait, expected in [(0, '09:30'), (15, '09:45'), (30, '10:00'), (60, '10:30')]:
            self.assertEqual(decision_time('2024-01-05 18:30', self.calendar, 180, wait), at(expected))
        self.assertEqual(decision_time('2024-01-07T23:10:01Z', self.calendar, 180, 15), at('10:15'))
        self.assertEqual(decision_time(at('07:10'), self.calendar, 180, 60), at('10:30'))

    def test_last_order_starts_and_lunch(self):
        for published, expected in [('08:25', '11:25'), ('08:25:00.000001', '13:00'),
                                    ('09:30', '13:00'), ('10:00:01', '13:05'), ('11:55', '14:55')]:
            self.assertEqual(decision_time(at(published), self.calendar, 180, 30), at(expected))
        self.assertEqual(decision_time(at('11:55:01'), self.calendar, 180, 15),
                         parse_time('2024-01-09 09:45'))

    def test_no_fabricated_order_or_negative_delay(self):
        for delay, wait in [(180, 0), (-1, 15), (180, -1), (180, float('nan'))]:
            with self.assertRaises(ValueError):
                decision_time(at('14:00'), [DAY], delay, wait)


class OpeningFeatures(unittest.TestCase):
    def assert_missing(self, row, clock='09:45'):
        result = opening_features(row, at(clock))
        self.assertEqual(list(result), list(DESCRIPTIONS))
        self.assertEqual(result, {k: float(k == 'open_missing') for k in DESCRIPTIONS})

    def test_no_open_quote_at_order_start(self):
        self.assert_missing(sample(), '09:30')
        self.assert_missing(sample(), '09:34:59')
        self.assert_missing(None)
        self.assert_missing({})
        self.assertEqual(opening_features(sample(), at('09:35'))['open_missing'], 0.)

    def test_gap_reversal_and_share_weighted_confirmation(self):
        row = sample()
        row['raw_bars'].reverse()
        f = opening_features(row, at('09:45'))
        self.assertEqual(list(f), list(DESCRIPTIONS))
        self.assertTrue(all(type(v) is float and math.isfinite(v) for v in f.values()))
        self.assertEqual(f['open_missing'], 0.)
        self.assertAlmostEqual(f['open_gap'], .05)
        self.assertAlmostEqual(f['open_return'], 10 / 10.5 - 1)
        self.assertAlmostEqual(f['open_drawdown'], 10 / 10.8 - 1)
        self.assertAlmostEqual(f['open_vwap_return'], 10 / ((1060 + 2080 + 3030) / 600) - 1)
        self.assertAlmostEqual(f['open_range'], .9 / 10.5)

    def test_execution_candle_and_daily_outcomes_are_invisible(self):
        row = sample()
        before = opening_features(row, at('09:45'))
        row['daily'][DAY].update(open=1, close=3, high=8, low=2, amount=0, volume=0, pctChg=80)
        row['daily']['2024-01-09'] = {'preclose': -1}
        row['bars'] = [candle(at('09:30'), price=1000.)]
        row['coverage'] = {'gap_days': [DAY]}
        row['unsupported_trade_days'] = {'2024-01-09'}
        row['raw_bars'].extend([candle(parse_time('2024-01-05 14:55'), shares=0),
                                candle(at('09:45'), high=400., low=.01, shares=0),
                                {'end': at('10:00')}, {'end': parse_time('2024-01-09 09:35')}])
        self.assertEqual(opening_features(row, at('09:45')), before)
        self.assertEqual(opening_features(row, at('09:49:59')), before)
        self.assert_missing(row, '09:50')

    def test_missing_invalid_or_duplicate_slot_is_not_a_flat_price(self):
        for index in range(3):
            row = sample()
            row['raw_bars'].pop(index)
            self.assert_missing(row)
        row = sample()
        row['raw_bars'].append(row['raw_bars'][0])
        self.assert_missing(row)
        for key, value in [('volume', 0), ('low', float('nan')), ('high', 1), ('amount', 0),
                           ('close', 0), ('amount', float('inf')), ('end', at('09:39')),
                           ('adjustment_factor', 2.), ('adjustflag', '1'), ('code', 'sz.000001')]:
            with self.subTest(key=key, value=value):
                row = sample()
                row['raw_bars'][1][key] = value
                self.assert_missing(row)

    def test_suspension_and_unknown_or_adjusted_reference(self):
        for key, value in [('preclose', 0), ('preclose', 'nan'), ('preclose', ''), ('tradestatus', '0'),
                           ('adjustflag', '1'), ('date', '2024-01-09'), ('code', 'sz.000001')]:
            row = sample()
            row['daily'][DAY][key] = value
            self.assert_missing(row)
        self.assert_missing({**sample(), 'unsupported_trade_days': {DAY}})
        self.assert_missing({**sample(), 'daily': {'2024-01-05': {'close': 12}}})

    def test_lunch_break_and_flat_market(self):
        row = sample()
        row['raw_bars'] = [candle(at('09:30') + timedelta(minutes=5 * i)) for i in range(24)]
        self.assertEqual(opening_features(row, at('13:00')), dict.fromkeys(DESCRIPTIONS, 0.))
        self.assert_missing(row, '13:05')
        row['raw_bars'].append(candle(at('13:00'), high=10.2, close=10.2))
        self.assertAlmostEqual(opening_features(row, at('13:05'))['open_return'], .02)


if __name__ == '__main__':
    unittest.main()
