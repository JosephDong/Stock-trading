import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from ashare_event.common import parse_time, write_json
from ashare_event.incremental_cycle import fingerprint
from scripts.v5_abstain import historical, screens
from scripts.v5_test import gate, verify_access
from scripts.v5_update import retired_inputs


class LockedComparison(unittest.TestCase):
    def test_new_fit_requires_a_completed_receipt(self):
        for stage in ['running','downloaded']:
            with patch('scripts.v5_update.verify_access',return_value={'status':stage}):
                with self.assertRaises(PermissionError):
                    retired_inputs()

    def test_no_reuse_after_lock_or_outcomes_change(self):
        state = {'primary': 'R1'}
        with tempfile.TemporaryDirectory() as directory, patch('scripts.v5_test.state', return_value=state):
            folder = Path(directory)
            write_json(folder/'freeze.json', {'state':state})
            write_json(folder/'out.json', {'signals':1})
            receipt = dict(freeze=fingerprint(folder/'freeze.json'), status='complete',
                           results={'out.json':fingerprint(folder/'out.json')})
            write_json(folder/'access.json', receipt)
            self.assertEqual(verify_access(folder), receipt)
            write_json(folder/'out.json', {'signals':2})
            with self.assertRaises(PermissionError):
                verify_access(folder)
            write_json(folder/'freeze.json', {'state':{'primary':'R2'}})
            with self.assertRaises(PermissionError):
                verify_access(folder)

    def test_gate_requires_both_intervals_and_positive_stress(self):
        m = dict(marking_complete=True, open_positions=0, missing_or_partial=0, filled_events=17,
                 risk_value=.03, severe_loss_trades=1, closed_trades=18)
        intervals = [dict(vs_matched=[.001,.02]), dict(vs_matched=[.003,.04])]
        self.assertTrue(all(gate(m,m,m,[m,m],intervals).values()))
        intervals[1]['vs_matched'][0] = -.001
        result = gate(m,{**m,'risk_value':0},m,[m,{**m,'risk_value':-.02}],intervals)
        self.assertFalse(result['paired'])
        self.assertFalse(result['forward'])
        self.assertFalse(result['risk'])

    def test_secondary_experiment_excludes_new_prices(self):
        with self.assertRaises(PermissionError):
            historical([{'source_period':'blind'}],parse_time('2026-12-19'))

    def test_positive_filter_and_weekly_votes_are_nested(self):
        model = dict(features=['x'],mean=[0],scale=[1],weights=[1],intercept=0,threshold=-.5)
        events = [dict(id='a',candidates=[dict(code=str(i),features={'x':x},eligible=True)
                                         for i,x in enumerate([-1,-.25,0,.1,.6])])]
        votes = screens(events,model,[model,model,{**model,'intercept':-.5},{**model,'intercept':-1}])
        self.assertEqual([v['reference'] for v in votes.values()],[False,True,True,True,True])
        self.assertEqual([v['positive'] for v in votes.values()],[False,False,False,True,True])
        self.assertEqual([v['stable'] for v in votes.values()],[False,False,False,False,True])
