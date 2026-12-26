"""Short, price-free fixtures drawn from and varied around the older CLS archive."""
import unittest
from copy import deepcopy

from ashare_event.common import ROOT, read_json
from ashare_event.news import whitelisted
from ashare_event.v4_data import map_event
from scripts.v8_mapping import map_intraday


BASE = read_json(ROOT/'configs/default.json')
FEATURES = read_json(ROOT/'configs/strategy_a_v2.json')
FEATURES['factors'].update(read_json(ROOT/'configs/strategy_a_v3.json')['extra_factors'])


def story(name, headline, body, code='sz.000001'):
    title = name + headline
    text = '【' + title + '】财联社4月8日电，' + body
    return dict(title=title, content=text, historical_text_safe=True,
                published_at='2025-04-08T10:00:00+08:00', novelty_similarity=.1,
                whitelist_eligible=whitelisted(title + ' ' + text, BASE),
                issuer_matches=[dict(name=name, code=code, known_from='2024-01-01')])


def match(article):
    return map_intraday(article, BASE, FEATURES, [])


class IntradayText(unittest.TestCase):
    def test_ticker_in_announcement_must_match(self):
        text = '预计一季度净利润同比增长86.04%'
        for ticker, ok in [('(000001.SZ)', True), ('（000001）', True),
                           ('(000002.SZ)', False), ('(000001.SH)', False)]:
            e = story('示例股份', '：'+text, '示例股份'+ticker+'午间公告称，'+text)
            self.assertEqual(bool(match(e)), ok)

    def test_legacy_finance_preserves_features_and_schema(self):
        for text in ('预计一季度净利润同比增长86.04%', '拟回购18亿元公司股份', '控股股东已增持100万股'):
            event = story('示例股份', '：' + text, '示例股份公告，' + text)
            before = deepcopy(event)
            [old] = map_event(event, BASE, FEATURES, [])
            [result] = match(event)
            self.assertEqual(result, dict(old, intraday_route='legacy', evidence='announcement'))
            self.assertEqual(before, event)

    def test_financing_claim_must_match_issuer_and_action(self):
        for body in ('乙方科技预计净利润同比增长86.04%', '公司净利润同比下降', '公司拟回购1亿元股份'):
            with self.subTest(body=body):
                self.assertFalse(match(story('示例股份', '：预计净利润同比增长86.04%', '示例股份公告，' + body)))

    def test_attributed_orders_and_new_delivery(self):
        rows = [
            ('艾森股份', '：低温PSPI获客户订单', '据艾森股份官微消息，公司获得来自行业知名客户的订单。', 'legacy', 'issuer'),
            ('银轮股份', '具身智能热管理产品量产 配套国内头部机器人厂商',
             '据银轮股份消息，公司热管理产品顺利量产，正式配套国内头部机器人厂商。', 'commercial', 'issuer'),
            ('洪田股份', '旗下洪镭光学首台HL-P20直写光刻机通过客户验收',
             '洪田股份间接控股子公司洪镭光学官微消息，设备收到客户验收通过报告。', 'subsidiary', 'issuer'),
            ('艾芬达', '子公司浙江云芯获北美头部机器人企业订单',
             '据浙江云芯机器人官微消息，艾芬达控股子公司浙江云芯机器人首批订单已排入产线。', 'subsidiary', 'issuer'),
            ('示例股份', '旗下星光科技获客户订单', '示例股份公告，公司全资子公司星光科技获客户订单。', 'subsidiary', 'announcement'),
            ('示例股份', '：新款产品已完成交付', '记者从示例股份处获悉，公司已完成交付。', 'commercial', 'reporter'),
            ('示例股份', '：新药获得上市许可', '国家药监局批准示例股份新药上市。', 'regulatory', 'regulator'),
            ('万润股份', '：光刻胶材料实现批量供应', '万润股份在互动平台表示，材料实现批量供应。', 'commercial', 'investor_qa'),
            ('方大炭素', '：6N级石墨已实现批量供货', '方大炭素在业绩说明会上表示，已实现批量供货。', 'commercial', 'investor_briefing'),
        ]
        for name, headline, body, route, source in rows:
            with self.subTest(name=name, headline=headline):
                article = story(name, headline, body)
                [r] = match(article)
                self.assertTrue(r['eligible'])
                self.assertEqual((r['intraday_route'], r['evidence']), (route, source))
                self.assertEqual(r['route'], 'direct')
                self.assertEqual(r['features'].keys(), FEATURES['factors'].keys())
                legacy = any(c['eligible'] for c in map_event(article, BASE, FEATURES, []))
                self.assertEqual(legacy, route == 'legacy')

    def test_no_chatter_denial_plans_or_confused_roles(self):
        for title in [
                '尚无印度地区尼帕病毒检测订单', '已获订单传闻不实', '尚未完成客户适配选型',
                '股价涨超10% 已获客户订单', '板块拉升 公司中标', '机构研报称已获客户订单',
                '预计明年实现量产', '拟中标组件集采订单', '有望获得订单', '已签署战略合作协议',
                '建设完成mSSD月产能百万交付能力', '已进入苹果供应链', '供应商获客户订单',
                '获中标候选人公示', '参股公司已获客户订单', '回购贷款承诺函金额1亿元',
                '净利润同比下降50%', '拟增持股份', '据悉已获订单', '已获意向订单', '客户中标工程']:
            with self.subTest(title=title):
                self.assertFalse(match(story('示例股份', '：' + title, '示例股份公告，' + title)))

    def test_no_unattributed_or_unverified_action(self):
        for text in ('示例股份获得订单。', '示例股份公告，公司正处于合作洽谈中。',
                     '据示例股份消息，公司有望获得订单。', '示例股份公告，公司已交付样品。',
                     '示例股份公告，没有任何相关订单。'):
            self.assertFalse(match(story('示例股份', '：已获客户订单', text)))
        for text in ('示例股份公告，星光科技获客户订单。',
                     '示例股份公告，公司全资子公司星辉科技获客户订单。'):
            self.assertFalse(match(story('示例股份', '旗下星光科技获客户订单', text)))

    def test_attribution_and_actor_belong_to_the_action(self):
        for body in (
                '示例股份公告，公司近期经营平稳。另据报道，乙方科技已获客户订单。',
                '示例股份公告，公司近期经营平稳，乙方科技已获客户订单。',
                '示例股份公告，乙方科技已获客户订单。',
                '示例股份公告，公司的客户已获订单。',
                '据示例股份消息，公司供应商近日已获客户订单。',
                '据示例股份合作方消息，公司已获客户订单。',
                '示例股份合作方在互动平台表示，公司已获客户订单。',
                '示例股份参加展会，乙方科技在互动平台表示，公司已获客户订单。',
                '示例股份公告，公司正推进项目。公司已获客户订单。',
                '公司已获客户订单。示例股份披露了财务数据。'):
            with self.subTest(body=body):
                self.assertFalse(match(story('示例股份', '：已获客户订单', body)))
        for body in ('示例股份披露，公司已获客户订单。另据报道，乙方科技参加了展会。',
                     '示例股份公告，公司签订3,000万元订单。',
                     '其他公司参加了展会。示例股份在互动平台表示，已获客户订单。'):
            with self.subTest(body=body):
                self.assertTrue(match(story('示例股份', '：已获客户订单', body)))

    def test_reject_disputed_or_unverified_claims(self):
        for suffix in ('与事实不符', '不符合事实', '并不属实', '有待核实', '尚待确认', '未经证实', '未得到证实', '仅为假设'):
            with self.subTest(suffix=suffix):
                body = '据示例股份消息，公司已获客户订单的说法' + suffix + '。'
                self.assertFalse(match(story('示例股份', '：已获客户订单', body)))
        self.assertTrue(match(story('示例股份', '：已获客户订单', '据示例股份官微消息，公司已获客户订单。')))

    def test_named_subsidiary_must_be_the_controlled_actor(self):
        for headline, body in (
                ('旗下星光科技完成交付', '示例股份公告，公司全资子公司星辉科技已完成交付。'),
                ('旗下星光科技完成交付', '示例股份公告，公司全资子公司星光科技成立，星辉科技已完成交付。'),
                ('旗下星光科技获客户订单', '示例股份公告，公司全资子公司星辉科技获客户订单。星光科技为其客户。'),
                ('旗下星光科技获客户订单', '示例股份公告，公司全资子公司星辉科技的客户星光科技获客户订单。'),
                ('旗下星光科技获客户订单', '据星辉科技官微消息，示例股份控股子公司星光科技已获客户订单。'),
                ('旗下星光科技获客户订单', '据示例股份控股子公司星光科技合作方官微消息，公司已获客户订单。'),
                ('旗下星光科技获客户订单', '示例股份公告，公司全资子公司星光科技的客户已获订单。')):
            with self.subTest(body=body):
                self.assertFalse(match(story('示例股份', headline, body)))
        for body in ('示例股份公告，公司全资子公司星光科技已完成交付。',
                     '据示例股份控股子公司星光科技官微消息，公司已完成交付。',
                     '据星光科技官微消息，示例股份控股子公司星光科技已完成交付。'):
            with self.subTest(body=body):
                self.assertTrue(match(story('示例股份', '旗下星光科技完成交付', body)))

    def test_identity_and_publication_clock(self):
        article = story('示例股份', '：获客户订单', '据示例股份消息，已获客户订单。')
        self.assertTrue(match(article))
        self.assertFalse(match(dict(article, historical_text_safe=False)))
        c = article['issuer_matches'][0]
        future = dict(c, known_from='2025-04-08T10:00:01+08:00')
        self.assertFalse(match(dict(article, issuer_matches=[future])))
        self.assertFalse(match(dict(article, issuer_matches=[c, dict(c, code='other')])))
        self.assertFalse(match(story('机器人', '获得订单', '据机器人消息，公司获得订单。')))
        self.assertFalse(match(story('比亚迪', '电子获客户订单', '据比亚迪电子消息，已获客户订单。', 'sz.002594')))
        self.assertFalse(match(story('航天科技', '集团中标项目', '据航天科技集团消息，公司中标项目。', 'sz.000901')))
        other = story('示例股份', '：乙方科技中标项目', '示例股份公告，乙方科技中标项目。')
        other['issuer_matches'].append(dict(c, name='乙方科技', code='other'))
        self.assertFalse(match(other))
        edge = dict(c, products=['订单'], subjects=['示例股份'])
        self.assertFalse(map_intraday(dict(article, issuer_matches=[]), BASE, FEATURES, [edge]))


if __name__ == '__main__':
    unittest.main()

