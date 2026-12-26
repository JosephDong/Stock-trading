"""Synthetic pairing checks, independent of the private V7 receipts."""
import unittest

from scripts.v7_attribution import POLICIES, category, concentration, index, pair, severe
from tests.test_v7_deadline import FRIDAY, MODEL, WEEK, baseline, panel, replay, sample


def inputs(days):
    part = panel(sample(days))
    accounts, receipts = {}, {}
    for name, policy in POLICIES.items():
        account = baseline(part, MODEL, '0-144') if policy == 'baseline' else replay(part, MODEL, policy)
        accounts[name] = account
        m = account['metrics']
        receipts[name] = dict(signals=m['signals'], denied=m.get('blocked_signals', 0),
                              closed=m['closed_trades'], severe=m['severe_loss_trades'],
                              profit=m['closed_net_profit'], late=m['delayed_over_144h_trades'])
    return accounts, receipts


class AttributionTests(unittest.TestCase):
    def test_joint_key_is_unique(self):
        events = [dict(news_id='1', code='a'), dict(news_id='1', code='b'), dict(news_id='2', code='b')]
        self.assertEqual(len(index(events)), 3)
        with self.assertRaises(ValueError):
            index(events + events[:1])

    def test_screened_trade_has_no_guarded_pnl(self):
        accounts, receipts = inputs(WEEK)
        row, = pair(accounts, receipts)
        self.assertEqual(row['类别'], '直接拦截')
        self.assertIsNone(row['筛选净盈亏元'])
        self.assertEqual(row['净差元'], -row['基线净盈亏元'])
        self.assertIsNone(row['提前卖完小时'])
        self.assertTrue(row['仅改时限买入'])

    def test_earlier_exit_and_quantity_changes_are_separate(self):
        accounts, receipts = inputs(FRIDAY)
        row, = pair(accounts, receipts)
        self.assertEqual(row['类别'], '提前退出，同量')
        self.assertEqual(row['提前卖完小时'], 48)
        t = accounts['基线']['trades'][0]
        self.assertEqual(category(t, {**t, 'quantity': t['quantity']+100}, ''), '同刻退出，异量')
        self.assertEqual(category(t, None, ''), '通过但仅基线成交')
        self.assertEqual(category(None, t, ''), '仅筛选组成交')
        with self.assertRaises(ValueError):
            category(t, t, 'buffer')
        with self.assertRaises(ValueError):
            category(t, {**t, 'entry_price': t['entry_price']+1}, '')

    def test_mismatched_signals_ledger_and_snapshot_are_rejected(self):
        accounts, receipts = inputs(FRIDAY)
        accounts['筛选']['selected'] = []
        with self.assertRaisesRegex(ValueError, 'signals'):
            list(pair(accounts, receipts))
        accounts, receipts = inputs(FRIDAY)
        receipts['基线']['profit'] += 1
        with self.assertRaisesRegex(ValueError, 'profit'):
            list(pair(accounts, receipts))
        receipts['基线']['profit'] -= 1
        accounts['基线']['ledger'][0]['cash'] += 1
        with self.assertRaisesRegex(ValueError, 'cash'):
            list(pair(accounts, receipts))

    def test_severity_threshold_and_signed_entry_date_contributions(self):
        self.assertTrue(severe({'return_on_deployed_cash': -.05}))
        self.assertFalse(severe({'return_on_deployed_cash': -.04999}))
        self.assertFalse(severe(None))
        rows = [{'归因买入日': day, '净差元': pnl, '少重亏笔数': c}
                for day, pnl, c in [('a', -20, -1), ('b', 10, 1), ('a', 7, 0), ('', 0, 0)]]
        self.assertEqual(concentration(rows), [('a', -13, -1), ('b', 10, 1)])


if __name__ == '__main__':
    unittest.main()
