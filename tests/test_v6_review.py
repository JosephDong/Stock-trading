import unittest
from unittest.mock import patch

from ashare_event.common import parse_time
from scripts.v6_model import make_labels
from scripts.v6_report import attribution, calibration, detail
from scripts.v6_update import models_fit


class ReviewTests(unittest.TestCase):
    def test_review_labels_not_used_during_selection(self):
        with self.assertRaises(PermissionError):
            make_labels(([],{},[],None,None),'repeat')

    def test_post_review_rejects_duplicates_and_future_observations(self):
        row=dict(news_id='1',code='A',published_at='2026-01-01',split='train')
        with self.assertRaisesRegex(ValueError,'Two labels'):
            models_fit([row,row],'R1',parse_time('2026-03-01'))
        with self.assertRaisesRegex(ValueError,'Late'):
            models_fit([row],'R1',parse_time('2026-01-01'))

    def test_post_review_only_complete_groups(self):
        rows=[dict(news_id=str(i),event_group=str(i),code='A',split='train',published_at='2026-01-01',
                   observed_until='2026-01-03',features={'f':i},status='mature',target=i/1000) for i in range(20)]
        rows.append({**rows[0],'code':'B','observed_until':'2026-01-05'})
        with patch('scripts.v6_update.read_json',return_value={'features':['f']}), \
                patch('scripts.v6_update.families',return_value={'news':['f']}):
            model,used=models_fit(rows,'R1',parse_time('2026-01-05'))
        self.assertEqual(model['fit_events'],19)
        self.assertNotIn('0',[r['news_id'] for r in used])

    def test_paired_attribution_reconciles_and_excludes_open_risk(self):
        def ledger(values):
            return dict(metrics=dict(ending_equity=100000+sum(values.values())),
                        trades=[dict(news_id=i,code='A',status='closed',net_profit=v) for i,v in values.items()])
        a,b=ledger({1:-10,2:23}),ledger({1:1,3:5})
        self.assertEqual([r['差额'] for r in attribution(a,b)],[11,-23,5])
        b['metrics']['ending_equity']+=10
        with self.assertRaises(ArithmeticError):
            attribution(a,b)
        b['trades'][0]['status']='open_at_data_end'
        self.assertEqual(attribution(a,b),[])

    def test_unfilled_not_counted_as_benign(self):
        scores=[dict(id=i,code='A',score=1.,threshold=.1,estimated_severe_probability=.1) for i in [1,2]]
        account=dict(scores=scores,trades=[dict(news_id=1,code='A',status='closed',return_on_deployed_cash=-.05)],
                     events=[],selected=[(1,'A'),(2,'A')])
        self.assertEqual(calibration(account)['实际发生率'],1)
        self.assertAlmostEqual(calibration(account)['Brier分数'],.81)
        titles={i:dict(published_at='2026-01-01',title='test') for i in [1,2]}
        self.assertEqual(len(list(detail(account,titles))),2)
