import math
import unittest

from ashare_event.common import ROOT, read_json
from ashare_event.v4_factors import DESCRIPTIONS as V4
from scripts.v6_factors import DESCRIPTIONS, v6_features


def article(title, body='', **other):
    return {**dict(title='示例股份：' + title, content=body,
                   published_at='2024-06-22T15:05:00+08:00', historical_text_safe=True), **other}


class V6Factors(unittest.TestCase):
    issuer = dict(name='示例股份', code='company', role='actor')

    def features(self, title, body='', **kw):
        return v6_features(article(title, body), self.issuer, **kw)

    def test_schema_and_finite_outputs(self):
        older = set(read_json(ROOT / 'configs/strategy_a_v2.json')['factors'])
        older.update(read_json(ROOT / 'configs/strategy_a_v3.json')['extra_factors'])
        self.assertFalse((older | V4.keys()) & DESCRIPTIONS.keys())
        self.assertLessEqual(len(DESCRIPTIONS), 10)
        for title in ['公告', '预计净利' + '9' * 400 + '亿元', '中标2.3亿元工程项目']:
            f = self.features(title)
            self.assertEqual(f.keys(), DESCRIPTIONS.keys())
            self.assertTrue(all(type(v) is float and math.isfinite(v) for v in f.values()))

    def test_company_and_shareholder_actions(self):
        for title, execution, holder in [
                ('已回购20亿元股份', 1, 0), ('董事长提议以2亿元-4亿元回购股份', -1, 0),
                ('拟以5000万元-1亿元回购股份', -.5, 0), ('拟回购800万股-1600万股', -.5, 0),
                ('控股股东累计增持5689.22万股', 1, 1), ('实控人拟增持不低于1亿元', -.5, 1),
                ('股东拟减持不超过2%股份', 0, -1), ('股东承诺不减持', 0, 0),
                ('签署2亿元股票回购专项借款合同', 0, 0), ('控股股东获得增持贷款承诺函', 0, 0),
                ('逆回购', 0, 0), ('终止拟回购1亿元股份计划', 0, 0),
                ('斥资2000万港元回购H股', 0, 0), ('获增持评级', 0, 0)]:
            with self.subTest(title=title):
                f = self.features(title)
                self.assertEqual((f['equity_execution'], f['holder_change']), (execution, holder))
        f = self.features('控股股东拟增持8000万元至1.5亿元公司股份', '公司控股股东于4月18日增持公司股份92.6万股。')
        self.assertEqual(f['equity_execution'], 1)
        f = self.features('收到4.2亿元贷款承诺函用于股票回购', '公司将根据回购股份方案积极实施回购公司股份。')
        self.assertEqual(f['equity_execution'], 0)

    def test_repurchase_purpose(self):
        for body, flag in [('用于注销并减少注册资本', 1), ('用于实施员工持股计划或股权激励', -1),
                           ('用于注销并减少注册资本及实施股权激励', 0)]:
            self.assertEqual(self.features('拟回购公司股份', body)['repurchase_use'], flag)

    def test_profit_amount_and_stage(self):
        f = self.features('预计上半年净利同比增长60.61%-107.85%',
                          '预计2024年半年度实现归属于母公司所有者的净利润2550万元到3300万元。')
        self.assertEqual(f['profit_release'], -1)
        self.assertAlmostEqual(f['profit_floor_log'], math.log1p(25.5))
        for title, body, stage, value in [
                ('一季度净利预计扭亏', '预计净利润8,000万元—1.2亿元。上年同期净亏损200万元。', -1, 80),
                ('2023年净利润同比增长12.59%', '发布业绩快报，净利润27.8亿元。', .5, 2780),
                ('上半年净利同比增长30%', '发布半年度报告，净利润319,388,863.24元。', 1, 319.38886324),
                ('预计一季度净利润同比扭亏', '上年同期净利润600万元。扣非净利润20万元。', -1, 0),
                ('2024年年报净利润同比增长', '2023年净利润8亿元；2024年净利润9亿元。与此前业绩预告一致。', 1, 900),
                ('净利增长', '客户净利润20亿元，扣非净利润5亿元。', 0, 0)]:
            with self.subTest(title=title):
                f = self.features(title, body)
                self.assertEqual(f['profit_release'], stage)
                self.assertAlmostEqual(f['profit_floor_log'], math.log1p(value))

    def test_quarter_is_distinct_from_cumulative_and_other_metrics(self):
        body = ('发布2024年第三季度报告，前三季度实现营业收入17.72亿元，同比增长18.65%；'
                '归属于上市公司股东的净利润2.15亿元，同比增长61.20%。其中，第三季度实现'
                '营业收入6.42亿元，同比增长12.94%；净利润7137.76万元，同比增长42.58%。')
        for period, amount, growth in [('第三季度', 71.3776, .1294), ('前三季度', 215, .1865)]:
            f = self.features(period + '净利润同比增长', body)
            self.assertAlmostEqual(f['profit_floor_log'], math.log1p(amount))
            self.assertAlmostEqual(f['sales_yoy'], growth)
        f = self.features('净利润同比增长85%', '营业收入40.36亿元，同比下滑4.42%；净利润2亿元，同比增长85%。')
        self.assertAlmostEqual(f['sales_yoy'], -.0442)
        self.assertEqual(self.features('净利同比增长20%', '客户营业收入增长20%。')['sales_yoy'], 0)

    def test_profit_driver_is_evidence_not_a_sentiment_score(self):
        for body, result in [('客户订单稳步增长，毛利率提升。', 1),
                             ('本次净利润增长主要系公司持有股票公允价值变动所致。', -1),
                             ('扣除非经常性损益后的净利润盈利1800万元，比上年同期下降34%。', -1),
                             ('订单增长，同时收到政府补助。', 0), ('销量尚未增长。', 0),
                             ('管理层对公司前景很有信心。', 0)]:
            self.assertEqual(self.features('预计净利润同比增长200%', body)['profit_driver'], result)

    def test_order_confirmation_and_attribution(self):
        for title, body, status, amount in [
                ('中标约1.31亿元国家电网采购项目', '', 1, 131),
                ('中标轨道交通项目', '中标金额为2.35亿元。', 1, 235),
                ('中标污水处理项目', '项目计划总投资1.36亿元，中标金额2.49元/m3。', 1, 0),
                ('子公司签订约10.11亿元销售合同', '', 1, 1011),
                ('第二季度新签订单金额61.38亿元', '中标未签订单金额33.14亿元。', 1, 6138),
                ('联合中标65.6亿元工程总承包项目', '', 1, 0),
                ('中标2.18亿美元海外重大项目', '折合人民币约15.51亿元。', 1, 0),
                ('预中标约5.15亿元项目', '', -.5, 0), ('获得项目定点通知书', '预计销售额23亿元。', -.5, 0),
                ('中标1.53亿元项目', '公司尚未签订该项目的正式合同。', -.5, 0),
                ('中标3-4亿元充电桩项目', '项目中标通知不构成实质性订单。', -1, 0),
                ('尚未形成商业订单', '', -1, 0), ('未收到中标通知书', '', -1, 0),
                ('客户中标12亿元项目', '', 0, 0), ('作为采购方签订2亿元供货合同', '', 0, 0)]:
            with self.subTest(title=title):
                f = self.features(title, body)
                self.assertEqual(f['award_status'], status)
                self.assertAlmostEqual(f['award_amount_log'], math.log1p(amount))

    def test_history_uses_only_prior_30_days_for_this_issuer(self):
        title = '拟以3500万元-6000万元回购股份'
        old = article('董事长提议以3500万元至6000万元回购股份', published_at='2024-05-23T15:05:00+08:00')
        def score(*history):
            return self.features(title, previous=history)['prior_topic_30d']

        self.assertEqual(score(old), 2)
        self.assertEqual(score({**old, 'title': '示例股份：拟以5000万元回购股份'}), 1)
        self.assertEqual(score({**old, 'title': '示例股份：股东拟增持3500万元至6000万元'}), 0)
        for change in (dict(published_at='2024-05-23T15:04:59+08:00'),
                       dict(published_at='2024-06-22T07:05:00Z'), dict(published_at='2024-06-23'),
                       dict(modified_at='2024-06-22T15:05:00+08:00'), dict(historical_text_safe=False),
                       dict(code='other'), dict(issuer_matches=[dict(code='other')]), dict(title='其他公司：' + title)):
            self.assertEqual(score({**old, **change}), 0, change)

    def test_role_and_safety(self):
        row = article('中标2亿元项目')
        for changes in [dict(name='其他公司'), dict(role='customer'), dict(role='indirect'),
                        dict(indirect=True), dict(route='dated_relation')]:
            self.assertFalse(any(v6_features(row, {**self.issuer, **changes}).values()))
        with self.assertRaises(ValueError):
            v6_features({**row, 'historical_text_safe': False}, self.issuer)
