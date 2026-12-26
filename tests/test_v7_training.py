from copy import deepcopy
import unittest

from ashare_event.common import parse_time
from scripts.v7_account import MODES, PLAN, check_review, pick, rule
from scripts.v7_training import fit_model, targets


def observation():
    source=dict(status='mature',observed_until='2025-01-03',label_status='closed',target=.015)
    return dict(news_id='n',event_group='g',code='A',published_at='2025-01-01',split='train',
                paths={m:deepcopy(source) for m in PLAN['contest']})


def metrics():
    return dict(marking_complete=True,open_positions=0,missing_or_partial=0,t1_violations=0,
                delayed_over_144h_trades=0,risk_value=.01,severe_loss_trades=2,closed_trades=20,filled_events=19)


class TrainingTests(unittest.TestCase):
    def test_no_policy_peeking(self):
        record=observation()
        record['paths']['60-24']['target']=-.025
        cut=parse_time('2025-01-04')
        self.assertAlmostEqual(targets([record],cut,'matched','60-24')[0]['target'],-.025)
        self.assertAlmostEqual(targets([record],cut,'fixed','60-24')[0]['target'],.015)
        self.assertAlmostEqual(targets([record],cut,'robust','60-24')[0]['target'],-.01)
        record['paths']['60-24']['observed_until']='2025-01-04'
        self.assertFalse(targets([record],cut,'robust','0-144'))
        self.assertTrue(targets([record],cut,'fixed','0-144'))

    def test_all_stock_and_no_entry_policy(self):
        row=observation()
        cut=parse_time('2025-01-05')
        second=deepcopy(row)
        second['code']='B'
        for outcome in second['paths'].values():
            outcome.update(label_status='unfilled',target=0.)
        self.assertFalse(targets([row,second],cut,'robust','0-144'))
        self.assertEqual(len(targets([row,second],cut,'matched','0-144')),2)
        with self.assertRaises(PermissionError):
            fit_model([row],cut,'matched','0-144',['g'])

    def test_timing_selection_ignores_sensitivity(self):
        blocks={f:{k+stress:metrics() for k in MODES for stress in ('','_stress')} for f in PLAN['development']}
        for v in blocks.values():
            v['15-48']['risk_value']=1
            for k in ('60-144','60-144_stress'):
                v[k]['risk_value']=.02
                v[k]['severe_loss_trades']=3
        self.assertEqual(pick(blocks,'B')['chosen'],'0-144')
        for v in blocks.values():
            v['60-144']['severe_loss_trades']=1
        self.assertEqual(pick(blocks,'B')['chosen'],'60-144')
        with self.assertRaises(ValueError):
            pick({**blocks,'repeat':{}},'B')

    def test_both_validation_folds_and_stressed_gain_required(self):
        blocks={f:{k+stress:metrics() for k in PLAN['variants'] for stress in ('','_stress')}
                for f in PLAN['validation']}
        for v in blocks.values():
            v['robust']['risk_value']=.03
        self.assertEqual(pick(blocks,'A')['chosen'],'fixed')
        blocks['validation']['robust_stress']['risk_value']=.02
        self.assertEqual(pick(blocks,'A')['chosen'],'robust')
        blocks['holdout']['robust']['risk_value']=.01
        self.assertEqual(pick(blocks,'A')['chosen'],'fixed')

    def test_risk_checks(self):
        m=metrics()
        self.assertTrue(all(check_review(m,m,m).values()))
        self.assertFalse(check_review(m,dict(m,delayed_over_144h_trades=1),m)['complete'])
        self.assertFalse(check_review(m,dict(m,filled_events=14),m)['size'])
        self.assertFalse(check_review(m,m,dict(m,risk_value=0))['risk'])
        self.assertFalse(check_review(m,dict(m,severe_loss_trades=3),m)['severity'])
        with self.assertRaises(ValueError):
            rule('20-72')
