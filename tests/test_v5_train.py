"""V5 training and account invariants using only synthetic labels and candles."""
import unittest
from datetime import timedelta
from unittest.mock import patch

from ashare_event.common import parse_time
from scripts import v5_train as study


def folds():
    def metric(risk):
        return dict(closed_trades=10, filled_events=10, severe_loss_trades=0, same_day_stop=0,
                    closed_net_profit=100000 * risk, risk_value=risk, marking_complete=True,
                    open_positions=0, missing_or_partial=0)

    names = study.SETTINGS[0]['development_folds'] + ['validation', 'holdout']
    return {name: {'R1': metric(.01), 'R2': metric(.02), 'R3': metric(.019),
                   'wait_15': metric(1.), 'wait_30': metric(2.), 'wait_60': metric(3.)}
            for name in names}


def development_rows():
    names = study.families(['x'])['news']
    return [dict(news_id=str(i), event_group=str(i), code='sh.600000', source_period='train',
                 published_at='2024-01-02', observed_until='2024-01-04', status='mature',
                 split='train', features={**dict.fromkeys(names, 0.), 'x': i}, target=i / 100)
            for i in range(21)]


def synthetic_part():
    days = [parse_time(day).date() for day in ('2024-01-05', '2024-01-08', '2024-01-09')]
    candidate = dict(name='Example', code='sh.600000', eligible=True, features={'x': 1.})
    event = dict(id='e', event_group='g', split='train', probability=1.,
                 published_at='2024-01-05 19:00', candidates=[candidate])
    starts = ([parse_time('2024-01-05 14:55')] +
              [parse_time('2024-01-08 09:30') + timedelta(minutes=5*i) for i in range(14)] +
              [parse_time('2024-01-09 09:30')])
    bars = [dict(start=t, end=t+timedelta(minutes=5), open=10., close=10., high=10., low=10.,
                 volume=1000000, amount=10000000.) for t in starts]
    bars[-2]['low'] = 9.6  # All four buys occur before this same-day stop.
    daily = {d.isoformat(): dict(preclose='10', tradestatus='1', isST='0') for d in days}
    sample = dict(news=event, candidate=candidate, bars=bars, raw_bars=bars, daily=daily,
                  coverage=dict(gap_days=[], price_through='2024-01-09'))
    return [event], {('e', candidate['code']): sample}, days, parse_time('2024-01-05'), parse_time('2024-01-10')


def fixed_model(wait=0):
    return dict(features=['x'], mean=[0.], scale=[1.], intercept=0., weights=[1.],
                threshold=1., rule=study.trading_rule(wait))


class TrainingTests(unittest.TestCase):
    def test_selection_record_precedes_forward_and_any_blind_mapping(self):
        recorded = {}

        class ReachedForward(Exception):
            pass

        def process(split, history, results):
            if split == 'forward':
                self.assertEqual(recorded['selection.json']['primary'], 'R2')
                self.assertEqual(set(recorded['selection.json']['folds']), set(folds()))
                raise ReachedForward()
            self.assertIn(split, ('train', 'validation', 'holdout'))
            results.update(folds())

        with patch.object(study, 'register'), patch.object(study, 'process', side_effect=process), \
                patch.object(study, 'write_json', side_effect=lambda p, obj: recorded.update({p.name: obj})), \
                patch.object(study, 'blind_mapping', side_effect=AssertionError('Early blind mapping')), \
                patch.object(study, 'division', side_effect=AssertionError('Unexpected price access')):
            with self.assertRaises(ReachedForward):
                study.train()

    def test_selection_rejects_final_periods_even_if_fold_count_is_five(self):
        for invalid in ('forward', 'blind'):
            data = folds()
            data[invalid] = data.pop('holdout')
            with self.assertRaises(ValueError):
                study.choose(data)

    def test_diagnostics_are_ineligible_and_challenger_must_clear_all_gates(self):
        data = folds()
        self.assertEqual(study.choose(data)['primary'], 'R2')
        for variant in ('R2', 'R3'):
            for entry in data.values():
                entry[variant]['severe_loss_trades'] = 1
        self.assertEqual(study.choose(data)['primary'], 'R1')
        for entry, difference in zip(data.values(), (.001, .001, .001, .001, -.003)):
            entry['R2'].update(risk_value=.01 + difference, severe_loss_trades=0)
        # Four small positive differences, but the mean is below one paired standard error.
        self.assertEqual(study.choose(data)['primary'], 'R1')

    def test_weights_and_quantile_use_only_fully_observed_event_groups(self):
        cut = parse_time('2024-06-01')
        rows = development_rows()
        invalid = [{**rows[0], 'news_id': 'late', 'event_group': 'late', 'target': 1000.,
                    'observed_until': cut.isoformat()},
                   {**rows[0], 'news_id': 'open', 'event_group': 'open', 'target': 1000.},
                   {**rows[0], 'news_id': 'open', 'event_group': 'open', 'code': 'sz.000001',
                    'status': 'pending_or_boundary'}]
        with patch.object(study, 'read_json', return_value={'features': ['x']}):
            model = study.fit_one(rows, cut, 'R1')
            self.assertEqual(study.fit_one(rows + invalid, cut, 'R1'), model)
            self.assertEqual(model['mean'], [10.])
            self.assertEqual(model['fit_events'], 21)
            self.assertAlmostEqual(model['threshold'], study.predict_candidate(rows[15], model))
            with self.assertRaises(ValueError):
                study.fit_one(rows, cut, 'R1', {rows[0]['event_group']})
            with self.assertRaises(ValueError):
                study.fit_one(rows + [{**rows[0], 'source_period': 'blind'}], cut, 'R1')

    def test_blind_labels_rejected_before_any_market_simulation(self):
        part = synthetic_part()
        part[0][0]['split'] = 'blind'
        with patch.object(study, 'label_pairs', side_effect=AssertionError('Blind labels requested')):
            with self.assertRaises(PermissionError):
                study.labels(part, 0)

    def test_expiry_before_reopening_prevents_future_opening_features(self):
        events, prices, calendar, _, end = synthetic_part()
        events[0]['published_at'] = '2023-12-30 18:00'
        # Calendar resumes on 8 January after the signal expired on 6 January.
        part = events, prices, calendar[1:], parse_time('2023-12-30'), end
        block = study.with_opening(part, study.WAIT)
        label, = study.labels(block, study.WAIT)
        self.assertEqual(label['label_status'], 'unfilled')
        self.assertLess(parse_time(label['observed_until']), parse_time(block[0][0]['decision_at']))
        self.assertEqual(label['features']['open_missing'], 1.)
        self.assertEqual(label['features']['open_gap'], 0.)

    def test_next_period_gaps_do_not_reject_inner_fold_signals(self):
        part = (*synthetic_part()[:4], parse_time('2024-01-24'))
        sample = next(iter(part[1].values()))
        sample['coverage']['price_through'] = '2024-01-23'
        stop = parse_time('2024-01-22')

        def model(history, start, variant, excluded):
            return fixed_model(study.VARIANTS[variant])

        with patch.object(study, 'fit_one', side_effect=model), patch.object(study, 'write_json'):
            for gap, expected in [('2024-01-22', 0), ('2024-01-09', 1)]:
                sample['coverage']['gap_days'] = [gap]
                result = study.run_fold(part, {0: [], study.WAIT: []}, part[3], stop, 'example')
                for metric in result.values():
                    self.assertEqual(metric['missing_or_partial'], expected)
                    self.assertEqual(metric['closed_trades'], 1)

    def test_wait_only_changes_order_timing_and_labels_reconcile(self):
        model = fixed_model()
        part = synthetic_part()
        for wait in (0, 15, 30, 60):
            with self.subTest(wait=wait):
                block = study.with_opening(part, wait)
                result = study.replay(block, model, wait=wait)
                self.assertEqual(result['selected'], [('e', 'sh.600000')])
                trade = result['trades'][0]
                decision = parse_time('2024-01-08 09:30') + timedelta(minutes=wait)
                self.assertEqual(trade['entry_order_at'], decision.isoformat())
                self.assertEqual(trade['entry_at'], (decision + timedelta(minutes=5)).isoformat())
                self.assertEqual(trade['exit_at'], '2024-01-09T09:35:00+08:00')
                self.assertEqual(study.measure(result)['same_day_stop'], 1)
                label, = study.labels(block, wait)
                self.assertEqual(label['label_entry_at'], trade['entry_at'])
                self.assertEqual(label['observed_until'], trade['exit_at'])
                self.assertAlmostEqual(label['net_return_label'], trade['net_return'])
