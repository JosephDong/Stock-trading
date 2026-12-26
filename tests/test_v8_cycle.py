"""Offline cases for V8 observation clocks, event isolation and conservative review."""
import unittest
from datetime import timedelta

from ashare_event.common import parse_time
from scripts.v8_data import PLAN, union, validate_anchor
from scripts.v8_training import clocks, combine, signal, rule
from scripts.v8_cycle import choose, check, replay


def sample():
    stamp = '2025-03-06T11:29:45+08:00'
    candidate = dict(code='sh.600001',name='示例股份',expert_score=2.,eligible=True,features={},
                     legacy=True,precision=False)
    return dict(id='demo',event_group='demo',title='示例公告',prior_status='unseen',published_at=stamp,
                modified_at=stamp,anchor='2025-03-06T11:30:00+08:00',candidates=[candidate])


class IntradayClock(unittest.TestCase):
    def test_revision_or_stale_archive(self):
        e = sample()
        anchor = validate_anchor(e,e)
        self.assertEqual(anchor,parse_time(e['anchor']))
        for seconds in [-16,5400]:
            with self.assertRaises(ValueError):
                validate_anchor(e,{**e,'anchor':(anchor+timedelta(seconds=seconds)).isoformat()})
        with self.assertRaises(ValueError):
            validate_anchor({**e,'modified_at':'2025-03-06T11:30:01+08:00'},e)
        with self.assertRaises(ValueError):
            validate_anchor({**e,'modified_at':'2025-03-06T11:34:46+08:00'},
                            {**e,'anchor':'2025-03-06T11:35:00+08:00'})

    def test_signal_does_not_modify_original_or_move_clock_features(self):
        e = sample()
        observed = signal(e,'observed')
        self.assertEqual(observed['published_at'],e['anchor'])
        self.assertEqual(observed['source_published_at'],e['published_at'])
        self.assertEqual(signal(e,'slow')['published_at'],e['published_at'])
        self.assertEqual(observed['candidates'][0]['features']['morning_release'],1.)
        self.assertFalse(e['candidates'][0]['features'])
        self.assertEqual(rule('slow')['entry_minutes'],180)
        self.assertEqual(rule('observed')['entry_minutes'],5)
        self.assertEqual(rule('observed')['holding_hours'],144)
        self.assertEqual(set(clocks(e['anchor'])),set(PLAN['clock_features']))
        for hm, active in [('09:30',0),('11:30',1),('13:00',2),('15:00',None)]:
            x = clocks('2025-03-06T'+hm+':00+08:00')
            self.assertEqual([v for v in x if x[v]],[] if active is None else [PLAN['clock_features'][active]])

    def test_union_preserves_dual_membership_and_new_issuers(self):
        c = sample()['candidates'][0]
        extra = {**c,'code':'sh.600002','name':'另一股份'}
        both, only = union([c],[c,extra])
        self.assertTrue(both['legacy'] and both['precision'])
        self.assertTrue(only['precision'] and not only['legacy'])
        with self.assertRaises(ValueError):
            union([c],[{**c,'name':'同名误配'}])

    def test_history_gates_whole_event(self):
        e = sample()
        r = dict(news_id='a',published_at=e['published_at'],event_group='a',code='x',features={},
                 observed_until='2025-03-07',status='mature',split='train')
        cut = parse_time('2025-03-08')
        self.assertFalse(combine([], [r,{**r,'code':'y','observed_until':cut.isoformat()}],cut,set()))
        self.assertEqual(len(combine([],[r],cut,set())),1)
        for old,new,future in [([r],[r],set()),([],[r],{'a'}),([],[r,r],set())]:
            with self.assertRaises(ValueError):
                combine(old,new,cut,future)

    def test_coverage_gap_does_not_remove_signal(self):
        e = sample()
        left,end = parse_time('2025-03-06'),parse_time('2025-03-07')
        data = [e],{},[left.date()],left,end
        for key in ('all_fast','all_slow'):
            result = replay(data,{},key)
            self.assertEqual(result['selected'],[['demo','sh.600001']])
            self.assertEqual(result['metrics']['missing_or_partial'],1)
            self.assertEqual(result['metrics']['filled_trades'],0)
        self.assertEqual(replay(data,{},'direct')['selected'],[])
        with self.assertRaises(PermissionError):
            choose([e],{'clock':dict(cutoff=end.isoformat())},'clock',left)

    def test_no_selection_on_low_support_or_stress_failure(self):
        def run(n, risk):
            return dict(filled_events=n,marking_complete=True,missing_or_partial=0,open_positions=0,
                        delayed_exits=0,risk_value=risk,closed_trades=n,severe_loss_trades=0)
        scores = {k+s:run(15,1 if k=='clock' else .2) for k in ('clock','pooled') for s in ('','_stress')}
        self.assertTrue(all(check(scores).values()))
        self.assertFalse(check({**scores,'clock':run(14,1)})['size'])
        self.assertFalse(check({**scores,'clock_stress':run(15,-.2)})['return_and_risk'])
        self.assertFalse(check({**scores,'clock':run(0,1)})['severity'])
        scores['clock']['delayed_exits']=1
        self.assertFalse(check(scores)['coverage'])


if __name__ == '__main__':
    unittest.main()
