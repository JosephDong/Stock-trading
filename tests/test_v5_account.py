"""Synthetic common-account checks for the opening wait and dated ST limits."""
import unittest
from datetime import timedelta

from ashare_event.account import run_account
from ashare_event.backtest import can_trade, execution_price, price_limit
from ashare_event.common import parse_time


def bar(start, price=10., high=None, low=None):
    start = parse_time(start)
    return {'start': start, 'end': start + timedelta(minutes=5),
            'open': price, 'high': high or price, 'low': low or price, 'close': price,
            'volume': 1000000, 'amount': price * 1000000}


def sample(published='2024-01-05 20:13:12.345', code='sh.600000', news_id='a', bars=None):
    if bars is None:
        bars = [bar('2024-01-05 14:55')]
        for day in ('2024-01-08', '2024-01-09'):
            bars.extend(bar(day + ' ' + at) for at in ('09:30', '09:45', '10:00', '10:30'))
    candidate = {'code': code}
    days = sorted({b['start'].date().isoformat() for b in bars})
    return {'news': {'id': news_id, 'published_at': published, 'candidates': [candidate]},
            'candidate': candidate, 'bars': bars, 'raw_bars': bars, 'market_days': days,
            'daily': {day: {'preclose': '10', 'tradestatus': '1', 'isST': '0'} for day in days}}


def replay(samples, wait=None, end='2024-01-09 10:35', execution=None, **options):
    rule = {'entry_minutes': 180, 'entry_signal_hours': 168, 'holding_hours': 144,
            'stop_loss': .02, 'take_profit': .03, **options}
    if wait is not None:
        rule['open_wait'] = wait
    return run_account(samples, rule, execution or {}, {'execution_mode': 'interval_confirmed'}, end=end)


class OpeningWait(unittest.TestCase):
    def test_original_account_unchanged_at_zero(self):
        row = sample()
        original = replay([row])
        self.assertEqual(original, replay([row], 0))
        self.assertEqual(original['events'][0]['entry_target'], '2024-01-05T23:13:12.345000+08:00')
        # Even with zero strategy delay the five-minute processing floor applies.
        result = replay([sample('2024-01-08 09:26')], 0, entry_minutes=0)
        self.assertEqual(result['trades'][0]['entry_order_at'], '2024-01-08T09:45:00+08:00')
        self.assertEqual(result['events'][0]['blocked_buy_observations'], 2)

    def test_all_waits_have_common_publication_and_expiry(self):
        row = sample()
        for wait in (0, 15, 30, 60):
            result = replay([row], wait)
            event, trade = result['events'][0], result['trades'][0]
            start = parse_time('2024-01-08 09:30') + timedelta(minutes=wait)
            self.assertEqual(event['published_at'], '2024-01-05T20:13:12.345000+08:00')
            self.assertEqual(event['entry_expiry'], '2024-01-09T09:30:00+08:00')
            if wait:
                self.assertEqual(event['entry_target'], start.isoformat())
            self.assertEqual(trade['entry_order_at'], start.isoformat())
            self.assertEqual(trade['entry_at'], (start + timedelta(minutes=5)).isoformat())
            self.assertEqual(event['blocked_buy_observations'], 0)

    def test_priority_remains_publication_then_id(self):
        older = sample('2024-01-05 20:00', news_id='z')
        newer = sample('2024-01-05 20:01', news_id='a')
        result = replay([newer, older], 30)
        self.assertEqual([t['news_id'] for t in result['trades']], ['z'])
        self.assertEqual(result['events'][0]['reason'], 'already_held_no_add_no_deadline_reset')

    def test_wait_applies_to_next_day_retry_after_intraday_signal(self):
        row = sample('2024-01-08 10:00:01')
        row['daily']['2024-01-08']['tradestatus'] = '0'
        result = replay([row], 60)
        self.assertEqual(result['events'][0]['entry_target'], '2024-01-08T13:05:00+08:00')
        self.assertEqual(result['events'][0]['entry_expiry'], '2024-01-09T13:05:00+08:00')
        self.assertEqual(result['trades'][0]['entry_order_at'], '2024-01-09T10:30:00+08:00')

    def test_wait_cannot_extend_expiry_or_signal_life(self):
        row = sample()
        row['daily']['2024-01-08']['tradestatus'] = '0'
        for wait in (0, 15, 30, 60):
            result = replay([row], wait)
            self.assertFalse(result['trades'])
            self.assertEqual(result['events'][0]['reason'], 'entry_expired')
        row = sample('2024-01-08 05:45:00.123')
        result = replay([row], 30, entry_signal_hours=4)
        self.assertFalse(result['trades'])
        self.assertEqual(result['events'][0]['entry_expiry'], '2024-01-08T09:45:00.123000+08:00')

    def test_stop_waits_for_t_plus_one_but_exits_have_no_open_wait(self):
        row = sample(bars=[bar('2024-01-08 10:25'), bar('2024-01-08 10:30'),
                           bar('2024-01-08 10:35', low=9.5), bar('2024-01-08 10:40', 9.6),
                           bar('2024-01-09 09:30', 9.4)])
        trade = replay([row], 60)['trades'][0]
        self.assertEqual(trade['trigger_at'], '2024-01-08T10:40:00+08:00')
        self.assertEqual(trade['exit_at'], '2024-01-09T09:35:00+08:00')
        self.assertEqual(trade['exit_reason'], 'stop_loss')


class MainBoardLimits(unittest.TestCase):
    def test_effective_date_applies_only_to_main_board_st(self):
        for day, ratio in [('2026-07-03', .05), ('2026-07-06', .10)]:
            for code in ('sh.600000', 'sz.000001'):
                self.assertEqual(price_limit(code, {'isST': '1', 'date': day}), ratio)
                self.assertEqual(price_limit(code, {'isST': '0', 'date': day}), .10)
            for code in ('sh.688000', 'sz.300001', 'sz.301001'):
                self.assertEqual(price_limit(code, {'isST': '1', 'date': day}), .20)
        self.assertEqual(price_limit('sh.600000', {'isST': '1'}), .05)

    def test_proxy_and_confirmed_fill_use_bar_date_without_daily_date_field(self):
        for day, tradable in [('2026-07-03', False), ('2026-07-06', True)]:
            row = sample(day + ' 06:00', bars=[bar('2026-07-02 14:55'),
                         bar(day + ' 09:30', 10.5), bar(day + ' 09:35', 9.5)])
            row['daily'][day]['isST'] = '1'
            self.assertEqual(can_trade(row, 1, 'buy'), tradable)
            self.assertEqual(can_trade(row, 2, 'sell'), tradable)
            self.assertAlmostEqual(execution_price(row, 1, 'buy', {'slippage': .01}),
                                   10.605 if tradable else 10.5)
            self.assertAlmostEqual(execution_price(row, 2, 'sell', {'slippage': .01}),
                                   9.405 if tradable else 9.5)
            row['bars'][1] = bar(day + ' 09:30', 10.4, high=10.5)
            self.assertTrue(can_trade(row, 1, 'buy'))
            self.assertEqual(bool(replay([row], 0, end=day + ' 09:35')['trades']), tradable)


if __name__ == '__main__':
    unittest.main()
