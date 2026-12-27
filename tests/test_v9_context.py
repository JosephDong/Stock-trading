import unittest
from scripts.v9_context import extended
from scripts.v9_delivery import attribution


class ContextTest(unittest.TestCase):
    def story(self,following,title='演示股份：经营情况',more=()):
        issuer=dict(name='演示股份',code='sh.600001',known_from='2024-01-01')
        e=dict(title=title,content='【'+title+'】财联社8月1日电，演示股份在机构调研中表示，现有厂房已启用。'+following,
               issuer_matches=[issuer,*more],historical_text_safe=True,published_at='2024-08-01')
        return e,issuer

    def test_followup(self):
        args=self.story('公司重要客户的机柜项目已完成批量供货，预计订单下月增长。')
        self.assertIsNone(attribution(*args)[1])
        how,c=extended(*args)
        self.assertEqual((how,c['sentence_distance']),('attributed_context',1))
        args=self.story('经营有所改善。在本季度，产能饱和，实现稳定批量出货。','演示股份：已稳定批量出货')
        self.assertEqual(extended(*args)[1]['sentence_distance'],2)

    def test_claim_boundary(self):
        for text in ['下一阶段，公司预计批量供货。','公司已正式供货准备就绪。','公司尚未批量供货。',
                     '公司客户已实现批量供货。','公司供应商已完成交付。','公司旗下子公司已供货。',
                     '另据报道，其他公司已交付。','公司已获订单。市场保持稳定。公司已实现批量供货。',
                     '公司计划逐步实现批量供货。','据悉，公司已交付。','其他企业已交付。',
                     '公司客户甲方实业已交付。']:
            with self.subTest(text=text):
                self.assertIsNone(extended(*self.story(text))[1])

    def test_wrong_source(self):
        args=self.story('公司已批量交付。','甲方公司表示经营稳定')
        self.assertIsNone(extended(*args)[1])
        args=self.story('公司依靠另一股份已批量交付。',more=[dict(name='另一股份',code='sh.600002')])
        self.assertIsNone(extended(*args)[1])
