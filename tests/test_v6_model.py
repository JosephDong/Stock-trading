from copy import deepcopy
from datetime import timedelta
import unittest

import numpy as np

from ashare_event.common import parse_time
from scripts.v6_cycle import choose, gate
from scripts.v6_model import CFG, hurdle, logistic, permitted, predict, segment, weights


def labeled(n=100):
    out = []
    for i in range(n):
        pub = parse_time('2024-01-01')+timedelta(days=i)
        x = (i%20-10)/10
        out.append(dict(news_id=str(i),event_group=str(i),source_period='train',split='train',
                        code='A',features={'x':x,'weak':int(i==1)},label_status='closed',status='mature',
                        entry_cash=8000,label_entry_at=pub.isoformat(),published_at=pub.isoformat(),
                        observed_until=(pub+timedelta(days=3)).isoformat(),severe=x<-.7,deployed_return=.07*x))
    return out


class V6ModelTests(unittest.TestCase):
    def test_group_maturity_before_cut(self):
        rows=labeled()
        cut=parse_time('2024-02-01')
        known=permitted(rows,cut,[])
        self.assertEqual(len(known),28)
        rows[27]['event_group']=rows[30]['event_group']
        self.assertEqual(len(permitted(rows,cut,[])),27)
        with self.assertRaises(ValueError):
            permitted(rows,cut,['3'])
        with self.assertRaises(ValueError):
            permitted([{**r,'source_period':'repeat'} for r in rows],cut,[])

    def test_filled_only_risk_fit(self):
        rows=labeled()
        m=hurdle(rows,['x','weak'],CFG['hurdle'])
        self.assertEqual(m['features'],['x'])
        zero=[{**r,'entry_cash':0,'label_status':'unfilled','severe':False} for r in rows]*2
        other=hurdle(rows+zero,['x','weak'],CFG['hurdle'])
        self.assertEqual(m['weights'],other['weights'])
        self.assertEqual(m['risk'],other['risk'])
        self.assertEqual(m['threshold'],other['threshold'])
        self.assertEqual(other['nonfills_omitted'],200)
        low,p=predict(rows[0],m)
        high,q=predict(rows[19],m)
        self.assertGreater(high,low)
        self.assertGreater(p,q)
        self.assertTrue(0<q<p<1)

    def test_day_weight_and_event_weight(self):
        rows=labeled(3)
        rows[1]['label_entry_at']=rows[0]['label_entry_at']
        rows.append(deepcopy(rows[0]))
        a,b,c,d=weights(rows)
        self.assertAlmostEqual(a+d,b)
        self.assertAlmostEqual(c/b,2**.5)
        self.assertAlmostEqual(a+b+c+d,3)

    def test_logit_intercept(self):
        y=np.array([0.,0.,0.,1.])
        m=logistic(np.zeros((4,2)),y,np.ones(4),1)
        self.assertAlmostEqual(m['intercept'],np.log(1/3))
        self.assertEqual(m['weights'],[0,0])
        with self.assertRaises(ValueError):
            logistic(np.zeros((4,2)),y*0,np.ones(4),1)

    def test_tail_buffer_and_gap_clipping(self):
        start,stop=parse_time('2024-01-01'),parse_time('2024-02-01')
        events=[{'id':str(i),'published_at':(start+timedelta(days=i)).isoformat(),
                 'candidates':[{'code':'A'}]} for i in range(31)]
        sample=dict(coverage=dict(gap_days=['2024-01-11','2024-02-01']),bars=[],raw_bars=[])
        block=segment((events,{('1','A'):sample},[],start,stop),start,stop)
        self.assertEqual(len(block[0]),17)
        self.assertEqual(block[1]['1','A']['coverage']['gap_days'],['2024-01-11'])

    def test_design_will_not_select_on_2026(self):
        metrics=dict(closed_trades=10, severe_loss_trades=0, same_day_stop=1,
                     closed_net_profit=10, risk_value=.1,marking_complete=True,
                     open_positions=0,missing_or_partial=0,filled_events=10)
        folds={t:{k:dict(metrics) for k in CFG['variants']} for t in CFG['folds']}
        self.assertEqual(choose(folds)['primary'],'R1')
        for v in folds.values():
            v['R2']['risk_value']+=.01
            v['R3'].update(risk_value=.5,severe_loss_trades=1)
        self.assertEqual(choose(folds)['primary'],'R2')
        with self.assertRaises(ValueError):
            choose({**folds,'repeat':next(iter(folds.values()))})
        check=gate({'R2':metrics,'R2_stress':dict(metrics,risk_value=-.1),'V5':metrics},'R2')
        self.assertFalse(check['size_and_coverage'])
        self.assertFalse(check['risk'])
