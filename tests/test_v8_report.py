import unittest
from copy import deepcopy
from unittest.mock import patch

from scripts import v8_report as report


def sample():
    news = [dict(id='n', title='样例', source='测试社', published_at='2026-02-03T10:05:00+08:00',
                 anchor='2026-02-03T10:35:00+08:00',
                 candidates=[dict(name='甲', code='A'), dict(name='乙', code='B')])]
    trade = dict(news_id='n', code='A', status='closed', entry_at='2026-02-03T10:45:00+08:00',
                 exit_at='2026-02-04T11:05:00+08:00', net_profit=12.)
    metrics = dict(signals=2, filled_events=1, filled_trades=1, same_day_entries=1,
                   closed_trades=1, severe_loss_trades=0, closed_net_profit=12.,
                   ending_equity=100012., initial_cash=100000., risk_value=.0001, max_drawdown=-.00008,
                   open_positions=0, delayed_exits=0, missing_or_partial=1, marking_complete=True)
    account = dict(selected=[['n', 'A'], ['n', 'B']], trades=[trade], metrics=metrics,
                   events=[dict(news_id='n', code='A', status='closed')],
                   scores=[dict(id='n', code='A', score=.1, threshold=.05)], incomplete=[['n', 'B']])
    accounts = {k + suffix: deepcopy(account) for k in report.NAMES for suffix in report.CASES}
    for suffix in report.CASES:
        direct = accounts['direct' + suffix]
        direct.update(selected=[], trades=[], events=[], scores=[], incomplete=[])
        direct['metrics'].update(signals=0, filled_events=0, filled_trades=0, same_day_entries=0,
                                 closed_trades=0, closed_net_profit=0., ending_equity=100000.,
                                 risk_value=0., max_drawdown=0., missing_or_partial=0)
    return news, accounts


class V8ReportTests(unittest.TestCase):
    def test_detail_is_one_row_per_selected_pair_even_without_prices(self):
        news, accounts = sample()
        a, b = report.details('forward', news, accounts)
        self.assertEqual((a['新闻出现时间'], a['采样时点']), (news[0]['published_at'], news[0]['anchor']))
        self.assertEqual((a['上市公司名称'], a['来源'], b['股票代码']), ('甲', '测试社', 'B'))
        self.assertEqual((a['时段重训评分'], a['时段重训模拟净盈亏元']), (.1, 12.))
        self.assertEqual((b['严格主体入选'], b['合并重训入选'], b['合并重训状态']), ('否', '是', '缺行情'))
        self.assertIsNone(b['合并重训模拟净盈亏元'])
        self.assertIsNone(b['合并重训买入时间'])

    def test_mismatched_timing_or_stress_signals_rejected(self):
        news, accounts = sample()
        accounts['all_fast']['selected'].pop()
        with self.assertRaisesRegex(ValueError, 'Stress'):
            report.details('forward', news, accounts)
        accounts['all_fast_stress']['selected'].pop()
        with self.assertRaisesRegex(ValueError, 'Timing'):
            report.details('forward', news, accounts)

    def test_report_aggregates_only_review_blocks_and_separates_stress(self):
        news, accounts = sample()
        checks = {k: False for k in report.CHECKS}
        decision = dict(passed=False, by_split={s: checks for s in report.REVIEW})
        models = dict(pooled=dict(features=['x'], weights=[1.]),
                      clock=dict(features=['x', 'morning_release'], weights=[1., -.012]))
        accounts['clock_stress']['metrics'].update(closed_net_profit=-4., ending_equity=99996.)
        fixtures = dict(decision=decision, events=news, models=models, **accounts)
        with patch.object(report, 'read_json', side_effect=lambda p: fixtures[p.stem]):
            body, rows, details = report.build()
        self.assertEqual(len(details), 8)
        self.assertEqual(len(rows), 70)
        totals = {(r['标识'], r['滑点情景']): r for r in rows if r['阶段'] == report.TOTAL}
        self.assertEqual(totals['clock', '常规']['平仓净盈亏元'], 24.)
        self.assertEqual(totals['clock', '压力']['权益变动元'], -8.)
        self.assertAlmostEqual(totals['clock', '常规']['分段平均风险分'], .0001)
        self.assertIsNone(totals['direct', '常规']['重亏率'])
        for phrase in ('保持空仓', '独立重置', '无法证明风险低', '-0.012000', '未入模'):
            self.assertIn(phrase, body)
