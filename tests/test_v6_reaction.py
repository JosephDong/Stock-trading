"""Synthetic boundary, corporate action and settlement checks. No historical reads."""
from datetime import timedelta
from unittest import TestCase
from unittest.mock import patch

from ashare_event.common import parse_time
from scripts.v6_reaction import Prices, cash_flow, classify, collect, detail, in_session, summary


FRIDAY, MONDAY = '2024-01-05', '2024-01-08'
DAYS = [parse_time(d).date() for d in (FRIDAY, MONDAY)]


def candle(start, opening, close):
    start = parse_time(start)
    return dict(start=start, end=start+timedelta(minutes=5), open=opening, close=close,
                low=min(opening, close), high=max(opening, close), volume=100, amount=50*(opening+close))


def sample():
    raw = [candle(FRIDAY+' 14:55', 9., 9.9), candle(MONDAY+' 09:30', 5., 5.2),
           candle(MONDAY+' 09:35', 5.2, 5.4), candle(MONDAY+' 11:25', 5.3, 5.5),
           candle(MONDAY+' 13:00', 5.5, 5.6), candle(MONDAY+' 14:55', 5.7, 5.8)]
    return dict(news={'published_at': FRIDAY+' 20:00'}, raw_bars=raw,
                bars=[{**bar, 'adjustment_factor': 1. if i == 0 else 2.} for i, bar in enumerate(raw)],
                daily={FRIDAY: dict(tradestatus='1', close='10'), MONDAY: dict(tradestatus='1', close='5.9')})


def transaction():
    def fill(day, start, action, gross):
        at = parse_time(day + ' ' + start)
        return dict(action=action, order_at=at.isoformat(), at=(at+timedelta(minutes=5)).isoformat(),
                    equivalent_units=50, gross=gross, fee=5., slippage_cost=.5, raw_price=5.1)
    fills = [fill(MONDAY, '09:30', 'buy', 510), fill('2024-01-09', '09:30', 'sell', 300),
             fill('2024-01-09', '09:35', 'sell', 250)]
    t = dict(news_id='1', name='X', code='X', published_at=FRIDAY+' 20:00', status='closed',
             entry_at=fills[0]['at'], entry_order_at=fills[0]['order_at'], quantity=100,
             entry_cash=515., entry_price=5.1, fees=15., exit_at=fills[-1]['at'], exit_fills=2,
             net_profit=25., return_on_deployed_cash=25/515, exit_reason='test')
    return t, fills


class ReferencePrice(TestCase):
    def test_off_hours_and_first_incomplete_interval_use_official_close(self):
        prices = Prices(sample(), DAYS)
        for when in [FRIDAY+' 15:00', '2024-01-07 12:00', MONDAY+' 09:34:59']:
            q = prices.before(parse_time(when))
            self.assertEqual((q.at, q.raw, q.factor), (parse_time(FRIDAY+' 15:00'), 10., 1.))
        self.assertEqual(prices.before(parse_time(MONDAY+' 15:00')).raw, 5.9)

    def test_current_bar_and_daily_close_are_not_used(self):
        s = sample()
        s['daily'][MONDAY]['close'] = '999'
        s['raw_bars'][2]['close'] = 999.
        prices = Prices(s, DAYS)
        for clock in ['09:35', '09:39:59']:
            self.assertEqual(prices.before(parse_time(MONDAY+' '+clock)).raw, 5.2)
        for clock in ['11:30', '12:51', '13:04:59']:
            self.assertEqual(prices.before(parse_time(MONDAY+' '+clock)).raw, 5.5)
        self.assertEqual(prices.before(parse_time(MONDAY+' 13:05')).raw, 5.6)

    def test_missing_marks_are_not_forward_filled(self):
        s = sample()
        s['bars'][1]['adjustment_factor'] = float('nan')
        px = Prices(s, DAYS)
        self.assertIsNone(px.before(parse_time(MONDAY+' 09:35')))
        self.assertIsNone(px.before(parse_time(MONDAY+' 11:24')))
        self.assertIsNone(px.before(parse_time(FRIDAY+' 09:34')))

    def test_cross_day_split_and_opening_are_separate_from_fill(self):
        trade, fills = transaction()
        row = detail('demo', trade, sample(), DAYS, fills)
        self.assertFalse(row['到点在交易时段'])
        self.assertEqual(row['首个下单时点'], parse_time(MONDAY+' 09:30'))
        self.assertTrue(row['实际下一交易日上午'])
        self.assertTrue(row['跨因子变化'])
        self.assertAlmostEqual(row['买入前原始涨幅'], -.49)
        self.assertAlmostEqual(row['参考至开盘涨幅'], 0.)
        self.assertAlmostEqual(row['买入前复权涨幅'], .02)
        self.assertAlmostEqual(row['开盘至买入涨幅'], .02)

    def test_order_clock_excludes_breaks(self):
        for clock in ['09:30', '11:29:59', '13:00', '14:59:59']:
            self.assertTrue(in_session(parse_time(MONDAY+' '+clock), DAYS))
        for clock in ['09:29', '11:30', '12:55', '15:00']:
            self.assertFalse(in_session(parse_time(MONDAY+' '+clock), DAYS))


class Settlement(TestCase):
    def test_full_split_sale_and_cost_identity(self):
        t, fills = transaction()
        row = cash_flow(t, fills)
        self.assertEqual(row['毛盈亏元'], 40.)
        self.assertEqual(row['双边税费元'], 13.5)
        self.assertEqual(row['双边滑点元'], 1.5)
        self.assertAlmostEqual(row['毛盈亏占投入'] - row['成本占投入'], 25/515)
        self.assertEqual(len(row['卖出明细']), 2)
        with self.assertRaises(ValueError):
            cash_flow(t, fills[:-1])
        fills[1]['gross'] += 1
        with self.assertRaises(ValueError):
            cash_flow(t, fills)

    def test_price_gaps_do_not_drop_settled_trades(self):
        t, fills = transaction()
        s = sample()
        del s['daily'][FRIDAY]
        row = detail('demo', t, s, DAYS, fills)
        stats = summary('demo', 'all', [row])
        self.assertEqual(stats['笔数'], 1)
        self.assertEqual(stats['有效参考笔数'], 0)
        self.assertIsNone(stats['买入前均值'])
        self.assertEqual(stats['净盈亏元'], 25.)
        self.assertEqual(row['方向'], '缺失')

    def test_sign_and_boundary_roundoff(self):
        self.assertEqual(classify(0.), ('平', '不足1%'))
        self.assertEqual(classify(.99-1), ('跌', '1%至不足3%'))
        self.assertEqual(classify(.03), ('涨', '至少3%'))
        self.assertEqual(classify(None), ('缺失', '缺失'))

    @patch('scripts.v6_reaction.division')
    @patch('scripts.v6_reaction.verify_access', return_value={'status': 'running'})
    def test_incomplete_experiment_rejected_before_market(self, verify, load):
        with self.assertRaises(PermissionError):
            collect()
        verify.assert_called_once()
        load.assert_not_called()
