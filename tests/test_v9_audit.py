"""Synthetic accounts only. Never load a real market manifest or run directory."""
import csv
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from ashare_event.common import parse_time, read_json, write_json
from ashare_event.incremental_cycle import fingerprint
from scripts import v9_audit as audit
from scripts.v8_cycle import replay
from scripts.v8_training import labels

PAIR = 'demo', 'sh.600001'
DATES = ('2025-03-04', '2025-03-05', '2025-03-06', '2025-03-07', '2025-03-10', '2025-03-11')
MODEL = dict(cutoff='2025-02-21', last_outcome='2025-02-20', features=['morning_release'],
             mean=[0], scale=[1], weights=[1], intercept=0, threshold=.5)


def fixture(days=DATES, missing=False, edits=None):
    left, right = audit.bounds('validation')
    calendar = [parse_time(d).date() for d in days]
    c = dict(code=PAIR[1], name='模拟股', features={}, eligible=True, expert_score=1.)
    e = dict(id=PAIR[0], event_group=PAIR[0], split='validation', title='模拟公告', source='模拟来源',
             published_at=days[0]+'T09:58:30+08:00', anchor=days[0]+'T09:59:59+08:00',
             probability=1., candidates=[c])
    cov = dict(news_id=PAIR[0], code=PAIR[1], status='missing', reason='simulated')
    if missing:
        return ([e], {}, calendar, left, right), cov
    bars = []
    for day in days:
        for start in ('09:30', '13:00'):
            for i in range(24):
                t = parse_time(day+' '+start) + i*audit.BAR
                price, volume = (edits or {}).get(t.strftime('%Y-%m-%d %H:%M'), (10., 1000000))
                bars.append(dict(start=t, end=t+audit.BAR, open=price, high=price, low=price,
                                 close=price, volume=volume, amount=volume*price))
    cov.update(status='available', bars=len(bars), gap_days=[], price_through=days[-1], reason='')
    sample = dict(news=e, candidate=c, coverage=cov, bars=bars, raw_bars=deepcopy(bars),
                  daily={d: dict(preclose='10', tradestatus='1', isST='0') for d in days})
    return ([e], {PAIR: sample}, calendar, left, right), cov


def run_case(**kwargs):
    part, cov = fixture(**kwargs)
    source = part[0][0]
    pairs = audit.universe([source], {PAIR: cov}, audit.index(labels(part)), 'validation')
    return replay(part, {}, 'all_fast'), pairs, {PAIR: cov}


def verify(args):
    a, pairs, coverage = args
    return audit.audit_account(a, 'all', 'validation', pairs, coverage)


class AuditTests(unittest.TestCase):
    def test_loss_uses_deployed_cash_and_observation_clock(self):
        args = run_case(edits={'2025-03-04 10:10': (9.7, 1000000), '2025-03-05 09:30': (9.51, 1000000)})
        before = deepcopy(args)
        report, rows = verify(args)
        self.assertEqual(args, before)
        self.assertEqual(report['metrics']['severe_loss_trades'], 1)
        self.assertGreater(rows[0]['平仓净盈亏元'], -500)
        self.assertTrue(rows[0]['平仓重亏'])
        self.assertEqual(rows[0]['买入下单时间'][11:16], '10:05')
        self.assertEqual(rows[0]['买入时间'][11:16], '10:10')
        self.assertEqual(rows[0]['原发布时间'][11:19], '09:58:30')
        self.assertEqual(rows[0]['采样时间'][11:19], '09:59:59')

    def test_gaps_are_not_removed(self):
        args = run_case(missing=True)
        report, rows = verify(args)
        self.assertEqual(report['metrics']['missing_or_partial'], 1)
        self.assertFalse(rows)
        args[0]['incomplete'].clear()
        with self.assertRaises(ValueError):
            verify(args)

    def test_late_causes_and_open_marks(self):
        for kwargs, cause in [
            (dict(days=(DATES[0], DATES[-1])), 'T+1及休市'),
            (dict(edits={'2025-03-10 10:05': (9., 1000000)}), '卖出受阻'),
            (dict(edits={'2025-03-10 10:05': (10., 20000)}), '分批卖出'),
        ]:
            with self.subTest(cause=cause):
                report, rows = verify(run_case(**kwargs))
                self.assertEqual(rows[0]['延期原因'], cause)
                self.assertEqual(report['metrics']['delayed_exits'], 1)
        report, rows = verify(run_case(days=DATES[:1]))
        self.assertEqual(report['open_over_144h'], 1)
        self.assertIsNone(rows[0]['平仓重亏'])
        self.assertIsNotNone(rows[0]['未平仓估值盈亏元'])

    def test_corrupt_clocks_cash_ledger_and_severity_rejected(self):
        args = run_case()
        for section, field, value in [('trades', 'source_published_at', '2025-03-04 08:00'),
                                      ('trades', 'exit_deadline', '2025-03-10 09:30'),
                                      ('trades', 'blocked_sell_observations', 1),
                                      ('trades', 'entry_cash', 10), ('ledger', 'cash', 1),
                                      ('ledger', 'reserved_cash', 0), ('ledger', 'equivalent_units', 100),
                                      ('metrics', 'severe_loss_trades', 1), ('metrics', 'risk_value', 1)]:
            with self.subTest(field=field), self.assertRaises(ValueError):
                changed = deepcopy(args)
                item = changed[0][section]
                (item if section == 'metrics' else item[0])[field] = value
                verify(changed)
        sale = args[0]['ledger'][1]
        sale.update(order_at='2025-03-04 10:15', at='2025-03-04 10:20')
        with self.assertRaisesRegex(ValueError, r'T\+1'):
            verify(args)

    def test_mature_label_timestamp_and_pair_must_match(self):
        part, cov = fixture()
        outcomes = labels(part)
        for mutation in [dict(published_at=part[0][0]['published_at']), dict(severe=True),
                         dict(code='unknown'), dict(observed_until=part[-1].isoformat())]:
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                audit.universe(part[0], {PAIR: cov}, audit.index([{**outcomes[0], **mutation}]), 'validation')

    def test_partial_history_after_exit_and_before_exit(self):
        part, cov = fixture()
        cov.update(status='partial', gap_days=[DATES[-1]])
        outcomes = audit.index(labels(part))
        self.assertEqual(outcomes[PAIR]['status'], 'mature')
        pairs = audit.universe(part[0], {PAIR: cov}, outcomes, 'validation')
        a = replay(part, {'clock': MODEL}, 'clock')
        report, _ = audit.audit_account(a, 'base', 'validation', pairs, {PAIR: cov})
        self.assertEqual(report['metrics']['missing_or_partial'], 1)
        cov.update(gap_days=[DATES[1]])
        with self.assertRaisesRegex(ValueError, 'Label coverage'):
            audit.universe(part[0], {PAIR: cov}, outcomes, 'validation')
        unresolved = audit.index(labels(part))
        self.assertEqual(unresolved[PAIR]['status'], 'partial_market_data')
        audit.universe(part[0], {PAIR: cov}, unresolved, 'validation')

    def test_mature_scores_and_daily_balances(self):
        part, cov = fixture()
        outcomes = audit.index(labels(part))
        pairs = audit.universe(part[0], {PAIR: cov}, outcomes, 'validation')
        a = replay(part, {'clock': MODEL}, 'clock')
        with self.assertRaisesRegex(ValueError, 'model score'):
            audit.check_scores(a['scores'], dict(MODEL, intercept=.1), pairs, outcomes)
        a['daily_equity'][0]['cash'] += 10
        a['daily_equity'][0]['market_value'] -= 10
        with self.assertRaisesRegex(ValueError, 'daily cash'):
            audit.audit_account(a, 'base', 'validation', pairs, {PAIR: cov})

    def test_stage_output_and_tampered_receipt(self):
        part, cov = fixture()
        with TemporaryDirectory() as temp, patch.object(audit, 'OUT', Path(temp)), \
                patch.object(audit, 'SPLITS', ['validation']), patch.object(audit, 'access', return_value={}), \
                patch.object(audit, 'inputs', return_value=part[0]):
            stage = Path(temp)/'validation'
            models = {k: MODEL for k in ('base', 'refit', 'lag')}
            files = dict(events=part[0], coverage=[cov], labels=labels(part), market=dict(state={}),
                         access=dict(state={}), models=models)
            for key in audit.KEYS:
                variant = 'all_fast' if key.startswith('all') else 'clock'
                files[key] = replay(part, {'clock':MODEL}, variant, key.endswith('_stress'))
            for key, value in files.items():
                write_json(stage/(key+'.json'), value)
            receipt = dict(metrics={k:files[k]['metrics'] for k in audit.KEYS},
                           files={k:fingerprint(stage/(k+'.json')) for k in files})
            write_json(stage/'receipt.json', receipt)
            audit.main()
            self.assertEqual(read_json(Path(temp)/'账户核验.json')['accounts'], 8)
            with (Path(temp)/'逐笔明细.csv').open(encoding='utf-8-sig') as f:
                self.assertEqual({r['方案'] for r in csv.DictReader(f)}, set(audit.KEYS))
            files['base_stress']['selected'] = []
            write_json(stage/'base_stress.json', files['base_stress'])
            receipt['files']['base_stress'] = fingerprint(stage/'base_stress.json')
            write_json(stage/'receipt.json', receipt)
            with self.assertRaisesRegex(ValueError, 'Stress modified'):
                audit.main()
            write_json(stage/'lag.json', {})
            with self.assertRaises(PermissionError):
                audit.main()


if __name__ == '__main__':
    unittest.main()
