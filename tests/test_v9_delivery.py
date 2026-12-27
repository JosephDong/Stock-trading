import unittest
from datetime import timedelta

from ashare_event.common import parse_time
from scripts.v9_delivery import PriorDeliveries, attribution

ACTOR = dict(code='sz.000001',name='示例股份',known_from='2024-01-01')


def classify(body,title='示例股份已向客户供货',**kwargs):
    event = dict(title=title,content='【'+title+'】财联社4月8日电，'+body,
                 issuer_matches=[ACTOR],historical_text_safe=True,published_at='2025-04-08T13:01:01+08:00')
    return attribution({**event,**kwargs},ACTOR)


class DeliveryTest(unittest.TestCase):
    def test_completed_direct_and_reporter(self):
        k,c = classify('据示例股份官微消息，经过验证，示例股份成为甲方集团M53电池国内独家供货商，M53电池已经实现批量供货。')
        self.assertEqual((k,c['milestone'],c['product'],c['customer'],c['amount']),
                         ('confirmed','bulk','M53电池','甲方集团',None))
        k,c = classify('记者从示例股份获悉，由公司生产的“专用组件”在交付客户后完成性能测试。')
        self.assertEqual((c['product'],c['source']),('专用组件','reporter'))

    def test_denial_old_news_and_intentions(self):
        for text in ['本公司预计完成交付','此前已完成交付','我们的产品即将批量供货','尚未实现批量供货',
                     '关于公司已交付的说法不属实','已完成交付准备','仅具备批量供货能力','计划正式供货',
                     '客户已完成交付','供应商已经向公司交付','公司取得定点通知书','产品正在研发',
                     '参股公司已批量供货','合作方已经交付','公司暂停供货，复产后将批量供货',
                     '经营平稳。另一企业已实现批量供货','产品未向该客户批量供货']:
            with self.subTest(text=text):
                self.assertIsNone(classify('示例股份公告，'+text)[1])

    def test_reporter_prefix_and_market_summary(self):
        self.assertIsNone(classify('示例股份发布数据显示，产业链已实现批量供货。')[1])
        self.assertIsNone(classify('示例股份资产公司公告，零件已交付。')[1])
        self.assertIsNone(classify('据示例股份官网消息，公司已实现批量供货。','示例股份发布数据显示，零件出货')[1])
        self.assertIsNone(classify('示例股份公告，公司已交付。','概念股涨停')[1])
        self.assertIsNone(classify('示例股份公告，乙方科技已交付。')[1])

    def test_named_subsidiary(self):
        title = '示例股份全资子公司星光科技已批量供货'
        self.assertTrue(classify('示例股份公告，公司全资子公司星光科技已批量供货。',title)[1])
        for rel in ('参股公司星光科技','控股子公司星河科技','子公司星光科技'):
            self.assertIsNone(classify('示例股份公告，公司'+rel+'已批量供货。',title)[1])

    def test_publication_and_ticker(self):
        for ticker in ('(000001.SH)','（000002）'):
            self.assertIsNone(classify('示例股份'+ticker+'公告，公司已交付。')[1])
        self.assertTrue(classify('示例股份(000001.SZ)公告，公司已交付。')[1])
        self.assertIsNone(classify('示例股份公告，公司已交付。',published_at='2023-01-01')[1])
        self.assertIsNone(classify('示例股份公告，公司已交付。',historical_text_safe=False)[1])

    def test_repetition(self):
        f = PriorDeliveries()
        def add(uid,hours,**kwargs):
            claim = dict(code='sh.600001',product='M53电池',milestone='bulk',amount=None)
            at = parse_time('2024-01-01')+timedelta(hours=hours)
            return f.accept(uid,at.isoformat(),{**claim,**kwargs})
        self.assertEqual(add('1',0),'1')
        self.assertEqual(add('2',1,product='M-53电池'),'1')
        self.assertEqual(add('3',2,milestone='single'),'3')
        self.assertEqual(add('4',3,amount='100万元'),'4')
        self.assertEqual(add('5',4,amount='100万元'),'4')
        self.assertEqual(add('6',4,product=None),'6')
        self.assertEqual(add('7',4,product=None),'7')
        self.assertEqual(add('8',72),'1')
        self.assertEqual(add('9',76),'9')
        with self.assertRaises(ValueError):
            add('10',75)
