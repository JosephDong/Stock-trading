import unittest

import numpy as np

from ashare_event.common import ROOT, read_json
from ashare_event.strategy_a_v2 import pair_features, annotate_news, predict_candidate
from ashare_event.train_strategy_a import fit_ridge, event_weights, evaluate


class EconomicFeatures(unittest.TestCase):
    def setUp(self):
        self.config = read_json(ROOT / 'configs/strategy_a_v2.json')

    def detail(self, title, name='示例股份', code='sz.000001', content=''):
        news = dict(title=title, content=content, historical_text_safe=True)
        return pair_features(news, dict(name=name, code=code), self.config)

    def test_commercialization_negation_is_not_positive_production(self):
        r = self.detail('示例股份：合成生物项目尚不具备产业化的条件')
        self.assertFalse(r['eligible'])
        self.assertEqual(r['features']['commercialization'], 0)
        self.assertEqual(r['features']['negated'], 1)

    def test_supplier_and_customer_have_different_benefit_paths(self):
        title = '示例股份：客户汽车有多款车型在公司定点'
        supplier = self.detail(title)
        customer = self.detail(title, '客户汽车')
        self.assertTrue(supplier['eligible'])
        self.assertFalse(customer['eligible'])
        self.assertGreater(supplier['features']['revenue_channel'], customer['features']['revenue_channel'])
        self.assertLess(supplier['features']['commercialization'], 1)

    def test_supplier_of_customer_phrase_does_not_reverse_the_roles(self):
        title = '安利股份：比亚迪有多款车型在公司定点'
        r = self.detail(title, '比亚迪', 'sz.002594', '公司当前是比亚迪供应商，已进入比亚迪供应链体系。')
        self.assertEqual(r['role'], 'customer')
        self.assertFalse(r['eligible'])

    def test_geographic_policy_does_not_identify_listed_issuer(self):
        r = self.detail('上海临港：鼓励依法建设制氢加氢一体站', '上海临港', 'sh.600848', '临港新片区管委会发布政策')
        self.assertFalse(r['eligible'])
        self.assertEqual(r['features']['identity_mismatch'], 1)

    def test_parent_group_is_not_same_named_listed_firm(self):
        r = self.detail('航天科技集团一院推出制氢装备', '航天科技', 'sz.000901')
        self.assertFalse(r['eligible'])

    def test_local_government_mou_without_operating_obligation_is_weak(self):
        r = self.detail('南京市政府与示例股份签署战略合作协议', content='双方探索储能领域合作。')
        self.assertFalse(r['eligible'])
        self.assertEqual(r['features']['framework_only'], 1)

    def test_big_nominal_order_is_not_fabricated_relative_materiality(self):
        r = self.detail('示例股份：签署60亿元销售合同')
        self.assertEqual(r['features']['relative_materiality'], 0)
        self.assertEqual(r['features']['materiality_missing'], 1)
        self.assertEqual(r['features']['quantified_business'], 1)

    def test_explicit_issuer_revenue_ratio_is_a_separate_factor(self):
        r = self.detail('示例股份：中标合同占公司上年度营业收入的10%')
        self.assertAlmostEqual(r['features']['relative_materiality'], .5)

    def test_clinical_approval_does_not_mean_commercial_production(self):
        r = self.detail('示例股份：药物临床试验获批')
        self.assertTrue(r['eligible'])
        self.assertLess(r['features']['commercialization'], .5)

    def test_old_revised_news_cannot_reduce_historical_novelty(self):
        rows = [dict(id='1', title='示例股份：量产交付', content='', published_at='2024-01-01T10:00:00+08:00', historical_text_safe=False, url=''),
                dict(id='2', title='示例股份：量产交付', content='', published_at='2024-01-02T10:00:00+08:00', historical_text_safe=True, url='')]
        result = annotate_news(rows, [], {'edges': []}, {}, self.config)
        self.assertEqual(result[1]['novelty_similarity'], 0)

    def test_fitting_rejects_validation_rows(self):
        rows = [dict(split='validation', news_id='1', features={'f': 1}, target=1)]
        with self.assertRaises(ValueError):
            fit_ridge(rows, ['f'], 1)

    def test_scaler_uses_train_only_and_constant_is_not_estimated(self):
        rows = [dict(split='train', news_id=str(i), features={'f': x, 'constant': 5}, target=2*x)
                for i, x in enumerate([0., 1., 2.])]
        model = fit_ridge(rows, ['f', 'constant'], 1)
        self.assertEqual(model['mean'], [1., 5.])
        self.assertEqual(model['weights'][1], 0)
        self.assertTrue(np.isfinite(predict_candidate({'features': {'f': 100., 'constant': 5}}, model)))

    def test_multi_stock_event_has_unit_weight(self):
        rows = [{'news_id': 'one'}, {'news_id': 'one'}, {'news_id': 'two'}]
        self.assertEqual(event_weights(rows).tolist(), [.5, .5, 1.])

    def test_empty_evaluation_remains_reportable(self):
        metric = evaluate([], [], [], self.config)
        self.assertEqual(metric['accepted_pairs'], 0)
        self.assertIsNone(metric['mean_7d_return'])
