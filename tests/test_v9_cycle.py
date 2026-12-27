import unittest
from datetime import timedelta
from unittest.mock import patch

from ashare_event.common import parse_time
from scripts.v9_cycle import gate, merge_new
from scripts.v9_data import latency, qualify
from scripts.v9_delivery import PriorDeliveries


def label(identifier='new',code='sh.600000',status='mature'):
    return dict(news_id=identifier, event_group=identifier,code=code,status=status,split='train',
                source_published_at='2025-02-11T09:30:00+08:00',
                published_at='2025-02-11T10:15:00+08:00',observed_until='2025-02-13',
                origin='v9_intraday',features=dict(observed_intraday=1.,observation_lag=.5))


class LatencyTests(unittest.TestCase):
    def test_unknown_is_not_a_zero_delay(self):
        moment='2026-01-01T11:00:00+08:00'
        self.assertEqual(latency(moment,None),{'observed_intraday':0.,'observation_lag':0.})
        self.assertEqual(latency(moment,moment),{'observed_intraday':1.,'observation_lag':0.})
        self.assertEqual(latency(moment,'2026-01-01T12:30:00+08:00')['observation_lag'],1.)
        for seconds in (-1,5401):
            with self.assertRaises(ValueError):
                latency(moment,(parse_time(moment)+timedelta(seconds=seconds)).isoformat())

    def test_vintage_and_new_features(self):
        past=dict(label('old'),origin='v5',features={})
        v8=dict(label('v8'),origin='v8_intraday',features={})
        known=merge_new([past,v8],[label()],parse_time('2025-02-21'),set())
        self.assertEqual([r['features']['observation_lag'] for r in known],[0.,.5,.5])
        self.assertEqual(past['features'],{})
        with self.assertRaises(PermissionError):
            merge_new([],[dict(label(),source_published_at='2025-02-11T09:40:00')],parse_time('2025-02-21'),set())

    def test_whole_unresolved_events_rejected(self):
        cut=parse_time('2025-02-21')
        self.assertEqual(merge_new([],[label(),label(code='sh.600002',status='pending')],cut,set()),[])
        self.assertEqual(merge_new([],[dict(label(),observed_until=cut.isoformat())],cut,set()),[])
        with self.assertRaises(PermissionError):
            merge_new([], [label()],cut,{'new'})
        with self.assertRaises(PermissionError):
            merge_new([label()],[label(code='sz.000001')],cut,set())
        with self.assertRaises(PermissionError):
            merge_new([], [label(),label()],cut,set())

    def test_same_observation_arms_only(self):
        m = dict(filled_events=15,closed_trades=15,marking_complete=True,open_positions=0,missing_or_partial=0,
                 delayed_exits=0,risk_value=.01,severe_loss_trades=1)
        runs={a+s:dict(m,risk_value=.02 if a=='lag' else .01) for a in ('base','lag','refit') for s in ('','_stress')}
        self.assertTrue(all(gate(runs).values()))
        for flag, delta in [('complete',{'delayed_exits':1}),('size',{'filled_events':14}),
                            ('severity',{'severe_loss_trades':2}),('risk',{'risk_value':.01})]:
            self.assertFalse(gate({**runs,'lag_stress':{**runs['lag_stress'],**delta}})[flag])
        self.assertFalse(gate({**runs,'refit':{**m,'closed_trades':0}})['severity'])

    def test_same_product_restatement(self):
        actor={'code':'sh.600000','name':'演示公司'}
        story=dict(id='1',published_at='2025-01-03T11:00:00',issuer_matches=[actor])
        eligible=dict(actor,features={},eligible=True)
        claim=dict(actor,product='A32',amount='200万元',milestone='bulk',source='official')
        prior=PriorDeliveries()
        with patch('scripts.v9_data.map_event',return_value=[eligible]), \
             patch('scripts.v9_data.map_intraday',return_value=[]), \
             patch('scripts.v9_data.extended',return_value=('confirmed',claim)):
            picked,_,_=qualify(story,'2025-01-03T11:30:00',({},{},[]),prior)
            self.assertEqual(len(picked),1)
            picked,log,_=qualify({**story,'id':'2'},'2025-01-03T11:30:00',({},{},[]),prior)
            self.assertFalse(picked)
            self.assertEqual(log[0]['group'],'1')
