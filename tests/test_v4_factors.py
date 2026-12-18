import math
import unittest
from statistics import pstdev

from ashare_event.common import ROOT, read_json
from ashare_event.v4_factors import DESCRIPTIONS, GROUPS, v4_features


def article(title='公告', content='', **changes):
    return {**dict(title='示例股份：' + title, content=content, published_at='2024-06-22T15:05:00+08:00',
                   historical_text_safe=True), **changes}


def past_days(count=10):
    return [dict(date='2024-06-%02d' % (d + 1), code='sz.000001', adjustflag='3', tradestatus='1',
                 preclose='10', close='10.1', pctChg='1', amount='100000000', volume='5000000')
            for d in range(count)]


class V4Factors(unittest.TestCase):
    company = dict(name='示例股份', code='sz.000001', role='actor')

    def detail(self, title, content='', days=()):
        return v4_features(article(title, content), self.company, days)

    def test_fixed_numeric_schema_disjoint_from_earlier_factors(self):
        f = self.detail('公告')
        keys = [k for group in GROUPS.values() for k in group]
        old = read_json(ROOT / 'configs/strategy_a_v2.json')['factors']
        extra = read_json(ROOT / 'configs/strategy_a_v3.json')['extra_factors']
        self.assertEqual(len(keys), len(set(keys)))
        self.assertFalse(set(keys) & (set(old) | set(extra)))
        self.assertEqual(set(f), set(keys))
        self.assertEqual(set(f), set(DESCRIPTIONS))
        self.assertTrue(all(type(v) is float and math.isfinite(v) for v in f.values()))
        self.assertTrue(all(v == 1 for k, v in f.items() if k.endswith('_missing')))

    def test_income_growth_interval_uses_conservative_end_and_correct_metric(self):
        for title, floor in (('预计净利润同比增长45.05％—55.41％', .4505),
                             ('净利预增90%-130%', .9),
                             ('预计净利同比下降50.62%至64.87%', -.6487),
                             ('净利润同比预降30到45%', -.45)):
            with self.subTest(title=title):
                f = self.detail(title)
                self.assertAlmostEqual(f['profit_yoy_floor'], floor)
                self.assertEqual(f['profit_forecast'], 1)
                self.assertEqual(f['profit_yoy_missing'], 0)
        f = self.detail('披露年报', '营业收入2.1亿元，同比增长100%；净利润5,157.38万元，同比增长34.14%。')
        self.assertAlmostEqual(f['profit_yoy_floor'], .3414)
        self.assertEqual(f['profit_forecast'], 0)
        self.assertEqual(self.detail('营收同比增长15%，净利润6000万元')['profit_yoy_missing'], 1)
        self.assertEqual(self.detail('净利润同比增长0%')['profit_yoy_missing'], 0)
        self.assertEqual(self.detail('前三季度净利预计同比增长37%～45%')['profit_yoy_floor'], .37)
        self.assertEqual(self.detail('预计一季度净利润同比扭亏', '上年同期净亏损200万元。')['cashflow_warning'], 0)

    def test_order_ratio_needs_own_contract_and_revenue_denominator(self):
        f = self.detail('中标工程项目', '本项目中标金额占公司2023年度经审计营业收入的18.11%。')
        self.assertAlmostEqual(f['order_revenue_ratio'], .1811)
        self.assertEqual(f['order_revenue_missing'], 0)
        f = self.detail('中标工程项目', '中标价为13.79亿元，约占公司最近一期经审计营业收入的37%。')
        self.assertAlmostEqual(f['order_revenue_ratio'], .37)
        for title in ['中标60亿元销售合同', '中标合同占客户营业收入的15%', '广告收入占公司上年度营收的51%',
                      '合同金额占上年净利润的60%', '未中标合同占公司营收的7%']:
            self.assertEqual(self.detail(title)['order_revenue_missing'], 1)

    def test_capital_action_uses_disclosed_lower_bound_relative_to_turnover(self):
        for title, days in [('拟以8,000万元-1.2亿元回购股份', .8), ('控股股东提议3至5亿元增持', 3.),
                            ('实控人拟增持不低于1亿元', 1.), ('拟增持股份190万至250万元', .019)]:
            with self.subTest(title=title):
                f = self.detail(title, days=past_days())
                self.assertAlmostEqual(f['buying_days'], days)
                self.assertEqual(f['buying_days_missing'], 0)
        self.assertEqual(self.detail('拟以1亿元回购股份')['buying_days_missing'], 1)
        for title in ['拟回购公司股份不超过5亿元', '拟回购1000万股', '签署2亿元股票回购专项贷款合同',
                      '拟以1亿港元回购股份', '拟以8000万元回购H股', '终止拟增持1亿元的计划']:
            self.assertEqual(self.detail(title, days=past_days())['buying_days_missing'], 1)

    def test_separates_execution_from_proposal_and_warning(self):
        self.assertEqual(self.detail('产品已批量供货')['confirmed_delivery'], 1)
        self.assertEqual(self.detail('公司近日收到中标通知书')['confirmed_delivery'], 1)
        for title in ['未收到中标通知书', '预中标环卫服务项目', '预计明年量产', '尚未实现量产']:
            self.assertEqual(self.detail(title)['confirmed_delivery'], 0)
        self.assertEqual(self.detail('预计明年量产')['pending_execution'], 1)
        self.assertEqual(self.detail('相关项目尚未贡献收入')['cashflow_warning'], 1)

    def test_does_not_credit_another_stock(self):
        news = article('预计净利润同比增长45%，拟以1亿元回购股份', '合作方其他股份已批量供货')
        for candidate in [{**self.company, 'name': '其他股份'}, {**self.company, 'role': 'customer'},
                          {**self.company, 'indirect': True}]:
            f = v4_features(news, candidate, past_days())
            self.assertEqual((f['profit_yoy_missing'], f['buying_days_missing'], f['confirmed_delivery']), (1, 1, 0))

    def test_trailing_history_is_stock_specific_and_strictly_earlier(self):
        now = article('产品已批量供货')
        earlier = {**now, 'published_at': '2024-06-20'}
        history = [earlier, {**now, 'published_at': '2024-04-12'},
                   {**earlier, 'historical_text_safe': False}, {**earlier, 'modified_at': '2024-06-25'}]
        f = v4_features(now, self.company, [], history)
        self.assertEqual(f['issuer_repeat_30d'], 1)
        self.assertAlmostEqual(f['issuer_news_30d'], math.log(2))
        for other in [now, {**now, 'published_at': '2024-06-25'}, {**earlier, 'code': 'sz.000099'}]:
            with self.assertRaises(ValueError):
                v4_features(now, self.company, [], [other])
        with self.assertRaises(ValueError):
            v4_features({**now, 'historical_text_safe': False}, self.company, [])

    def test_market_uses_daily_changes_and_only_traded_days(self):
        days = past_days()
        days[1]['pctChg'] = ''
        days[-1].update(pctChg='-5', amount='200000000')
        days.append({**days[-1], 'date': '2024-06-11', 'tradestatus': '0'})
        days.append({**days[-1], 'date': '2024-06-12', 'tradestatus': '1', 'volume': '0'})
        f = self.detail('公告', days=days)
        self.assertAlmostEqual(f['momentum_5d'], .95 * 1.01 ** 4 - 1)
        self.assertAlmostEqual(f['last_change'], -.05)
        self.assertAlmostEqual(f['volatility_10d'], pstdev([.01] * 9 + [-.05]))
        self.assertAlmostEqual(f['turnover_log_5d'], math.log(2.2))
        self.assertAlmostEqual(f['turnover_surge'], 2 / 1.2 - 1)

    def test_invalid_fields_do_not_imply_zeros_or_extend_window(self):
        days = past_days()
        days[-3].update(amount='inf', pctChg='NaN', preclose='')
        f = self.detail('公告', days=days)
        self.assertEqual(f['returns_5d_missing'], 1)
        self.assertEqual(f['turnover_5d_missing'], 1)
        self.assertEqual(f['volatility_10d_missing'], 1)
        self.assertTrue(all(math.isfinite(v) for v in f.values()))

    def test_market_rejects_same_day_future_unsorted_and_adjusted_inputs(self):
        now = article(published_at='2024-06-21T23:00:00Z')
        for days in [[{'date': '2024-06-22'}], [{'date': '2024-06-23', 'tradestatus': '0'}],
                     [{'date': '2024-06-12', 'adjustflag': '2'}], [{'date': '2024-06-12', 'code': 'sz.002594'}],
                     list(reversed(past_days())), [past_days()[0]] * 2]:
            with self.assertRaises(ValueError):
                v4_features(now, self.company, days)
