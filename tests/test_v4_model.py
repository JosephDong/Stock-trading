import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from ashare_event.common import ROOT, parse_time, read_json, write_json
from ashare_event.v4_collect import schedule
from ashare_event.v4_data import map_event, partition, prefetch, limits
from ashare_event.v4_model import decide, fit, at_quantile, rank, inputs, rule_for
from ashare_event.v4_report import paired_intervals
from ashare_event.v4_pipeline import verify
from ashare_event.incremental_cycle import fingerprint


class V4Study(unittest.TestCase):
    def setUp(self):
        self.cfg, self.base, self.training = inputs()
        self.feature_config = read_json(ROOT / 'configs/strategy_a_v2.json')
        self.event = {'title': '示例股份：拟以3000万元回购公司股份', 'content':'示例股份公告拟回购股份。',
                      'id':'1', 'published_at':'2024-01-02 19:30:00', 'historical_text_safe': True,
                      'issuer_matches':[{'name':'示例股份','code':'sz.000001','known_from':'2023-12-01'}],
                      'novelty_similarity':0.,'whitelist_eligible':True}

    def test_schedule_uses_only_calendar(self):
        days = ['2024-01-%02d'%i for i in range(2,12)]
        times = list(schedule(days,self.cfg))
        self.assertEqual(times,list(schedule(days[::-1],self.cfg)))
        self.assertEqual([s.date().isoformat() for s in times], days)
        self.assertEqual(sorted(t.strftime('%H:%M:%S') for t in times), sorted(self.cfg['anchors']*2))

    def test_identity_and_revision(self):
        def select(row):
            return map_event(row, self.base, self.feature_config, [])
        self.assertTrue(select(self.event)[0]['eligible'])
        self.assertFalse(select({**self.event, 'historical_text_safe':False}))
        declining = select({**self.event,'title':'示例股份：净利润同比下降，拟回购股份'})
        self.assertFalse(any(r['eligible'] for r in declining))
        self.event['issuer_matches'][0]['known_from'] = '2025-01-01'
        with self.assertRaises(ValueError):
            select(self.event)

    def test_ridge_uses_training_support_and_rejects_unresolved(self):
        rows = [{'news_id': str(i), 'code':'a', 'target':i/100,
                 'features':{'flat':0.,'rare':float(i==3),'ok':i%2},
                 'observed_until':'2024-04-01','status':'mature','split':'train'} for i in range(20)]
        model = at_quantile(fit(rows,['flat','rare','ok'],10,self.cfg),.75)
        self.assertEqual(model['features'],['ok'])
        self.assertEqual(model['support']['rare'],1)
        for change in ({'split':'holdout'},{'status':'pending'}):
            with self.assertRaises(ValueError):
                fit([{**rows[0], **change},*rows[1:]],['ok'],10,self.cfg)

    def test_news_can_never_bypass_semantic_filter(self):
        model = dict(features=['x'], mean=[0], scale=[1], weights=[1], intercept=0., threshold=.01)
        row = {**self.event,'candidates':[{'code':str(i), 'features':{'x':i},'eligible':i!=5,
                                          'v3_eligible': i==3} for i in range(6)]}
        signals, scores = decide([row],model,'fitted',2)
        self.assertEqual([c['code'] for c in signals[0]['candidates']],['4','3'])
        self.assertEqual(len(scores),6)
        self.assertEqual(decide([row],model,'old',2)[0][0]['candidates'][0]['code'],'3')
        self.assertEqual(decide([row],{'1':model},'fold',2)[0],signals)

    def test_keep_execution_parameters(self):
        for n in self.cfg['entry_minutes']:
            r = rule_for(n,self.training)
            self.assertEqual((r['entry_minutes'],r['holding_hours'],r['take_profit'],r['stop_loss']),(n,144,.03,.02))
        self.assertEqual(limits('train')[1],limits('validation')[0])
        self.assertEqual(limits('validation')[1],limits('holdout')[0])
        self.assertEqual(self.cfg['account']['execution_mode'],'interval_confirmed')

    def test_tail_and_coverage_precede_raw_gain(self):
        m = dict(filled_events=20,missing_or_partial=0,marking_complete=True,open_positions=0,
                 risk_value=.02,severe_loss_trades=0,total_return=.02)
        for change in [dict(missing_or_partial=1),dict(filled_events=2),dict(marking_complete=False),
                       dict(open_positions=1),dict(risk_value=-.02)]:
            self.assertLess(rank({**m,'total_return':.10,**change},15), rank(m,15))

    def test_paired_intervals_sample_same_days(self):
        series = {'daily_equity':[{'date':str(i),'daily_return':.01*(-1)**i} for i in range(24)]}
        self.assertEqual(paired_intervals(series,series,self.cfg)['vs_matched'],[0.,0.])
        with self.assertRaises(ValueError):
            paired_intervals(series,{'daily_equity':series['daily_equity'][1:]},self.cfg)

    def test_no_holdout_read_or_network_before_freeze(self):
        with TemporaryDirectory() as temp:
            path = Path(temp)
            with patch('ashare_event.v4_data.selection',side_effect=AssertionError('premature access')):
                for split in ('holdout','forward'):
                    with self.assertRaises(PermissionError):
                        partition(split,path)
                    with self.assertRaises(PermissionError):
                        prefetch(split,out=path)

    def test_reject_post_lock_mutation(self):
        with TemporaryDirectory() as temp, patch('ashare_event.v4_pipeline.inputs_hash',return_value='ok'):
            p = Path(temp)
            write_json(p/'model.json',{'a':1})
            write_json(p/'asset.json',{'x':2})
            state = {'inputs':'ok', 'files':{'asset.json':fingerprint(p/'asset.json')},
                     'primary':'full', 'suite':{'full':{'model':{'a':1}}}}
            write_json(p/'freeze.json',state)
            self.assertEqual(verify(p),state)
            write_json(p/'asset.json',{'x':3})
            with self.assertRaises(PermissionError):
                verify(p)
