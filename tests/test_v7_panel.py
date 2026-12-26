from copy import deepcopy
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from ashare_event.common import parse_time
from scripts import v7_panel as data


def event(key, day, code='A'):
    return dict(id=key, event_group=key, content_hash='hash' + key, published_at=day,
                candidates=[dict(code=code, name='stock', eligible=True, features={'x': 1})])


def archived(row, **changes):
    return {'news_id': row['id'], 'code': row['candidates'][0]['code'], 'name': 'stock',
            'published_at': row['published_at'], 'event_group': row['event_group'],
            'features': {'x': 1}, 'status': 'mature', 'label_status': 'unfilled', **changes}


def price(row):
    dates = ['2025-01-02', '2025-01-03', '2025-01-21']
    bars = [dict(start=parse_time(d + 'T09:30'), end=parse_time(d + 'T09:35'), open=5.) for d in dates]
    return dict(news=row, candidate=row['candidates'][0], bars=bars, raw_bars=deepcopy(bars),
                daily={d: {'open': '5'} for d in dates}, unsupported_trade_days=set(dates),
                coverage=dict(price_through=dates[-1], gap_days=[dates[-1]], status='partial', bars=3))


class PanelTests(unittest.TestCase):
    def setUp(self):
        self.left, self.right = map(parse_time, ('2025-01-01', '2025-02-01'))
        self.first = event('n1', '2025-01-03')
        self.second = event('n2', '2025-01-07')
        self.days = [self.left.date() + timedelta(days=i) for i in range(31)]
        self.part = ([self.first, self.second], {('n1', 'A'): price(self.first)},
                     self.days, self.left, self.right)

    def test_missing_and_unfilled_are_admitted_without_labels_in_scoring_rows(self):
        missing = archived(self.second, status='missing_market_data')
        del missing['features']
        rows, prices, *_ = data._admitted(self.part, [archived(self.first), missing],
                                         'repeat', 'v5', {'x'})
        self.assertEqual([r['id'] for r in rows], ['n1', 'n2'])
        self.assertEqual(set(prices), {('n1', 'A')})
        self.assertIs(prices['n1', 'A']['news'], rows[0])
        self.assertEqual(rows[0]['split'], 'repeat')
        self.assertNotIn('status', rows[0]['candidates'][0])

    def test_strict_identity_and_feature_parity(self):
        first, second = archived(self.first), archived(self.second)
        for records in ([first], [first, second, second], [first, {**second, 'code': 'B'}],
                        [first, {**second, 'features': {'x': -1}}], [first, {**second, 'event_group': 'z'}]):
            with self.assertRaises(ValueError):
                data._admitted(self.part, records, 'train', 'v5', {'x'})
        with self.assertRaises(ValueError):
            data._admitted(self.part, [first, second], 'train', 'v5', {'x', 'absent'})
        self.first['candidates'][0]['last_input_day'] = '2025-01-03'
        with self.assertRaises(ValueError):
            data._admitted(self.part, [first, second], 'train', 'v5', {'x'})

    def test_source_specific_reserve_and_scratch_blind_replay(self):
        boundary = event('cut', (self.right - timedelta(days=14)).isoformat())
        self.first['candidates'].append(dict(code='B', eligible=False))
        with TemporaryDirectory() as tmp, patch.object(data.v5, 'OUT', Path(tmp)):
            def replay(name, folder):
                self.assertNotEqual(folder, Path(tmp))
                if name == 'blind':
                    self.assertEqual((folder / 'proof.json').read_text(), '{}')
                (folder / ('coverage_' + name + '.json')).write_text('[]')
                return [self.first, boundary], {}, self.days, self.left, self.right

            for name in ['coverage_blind', 'coverage_train', 'proof']:
                (Path(tmp) / (name + '.json')).write_text('{}' if name == 'proof' else '[]')
            with patch.object(data.v5, 'division', side_effect=replay):
                train, *_ = data._v5_part('train')
                repeat, *_ = data._v5_part('repeat')
            self.assertEqual([r['id'] for r in train], ['n1'])
            self.assertEqual([r['id'] for r in repeat], ['n1', 'cut'])
            self.assertEqual(len(train[0]['candidates']), 1)

    def test_union_period_sorted_and_duplicates_rejected(self):
        old = ([self.second], {}, self.days[:9], self.left, self.left + timedelta(days=9))
        new = ([self.first], {}, self.days[2:], self.left + timedelta(days=2), self.right)
        records = ([archived(self.second)], [archived(self.first)], {})
        with patch.object(data, '_archive', return_value=records), \
                patch.object(data, '_v5_part', return_value=old), \
                patch.object(data, '_v6_part', return_value=new), \
                patch.object(data, 'read_json', return_value={'features':['x']}), \
                patch.object(data, 'families', return_value={'news': ['x']}):
            rows, _, days, left, right = data.panel('train')
            self.assertEqual((days, left, right), (self.days, self.left, self.right))
            self.assertEqual([r['origin'] for r in rows], ['v6_extra', 'v5'])
            self.second['content_hash'] = self.first['content_hash']
            with self.assertRaisesRegex(ValueError, 'Duplicate event'):
                data.panel('train')
        with self.assertRaises(ValueError):
            data.panel('blind')

    def test_market_disagreement_fails_before_account_selection(self):
        for field in ('bars', 'raw_bars', 'daily'):
            first, other = price(self.first), price(self.second)
            overlapping = {('n1', 'A'): first, ('n2', 'A'): other}
            data._check_prices(overlapping)
            other[field]['2025-01-02' if field == 'daily' else 0]['open'] = 7.
            with self.assertRaisesRegex(ValueError, 'Conflicting'):
                data._check_prices(overlapping)

    def test_fold_clips_every_future_view_and_preserves_source(self):
        end = parse_time('2025-01-21')
        rows, prices, days, *_ = data.segment(self.part, self.left, end)
        self.assertEqual([r['id'] for r in rows], ['n1'])
        self.assertEqual(len(data.segment(self.part, self.left, end, 0)[0]), 2)
        sample = prices['n1', 'A']
        self.assertEqual(sample['coverage'], dict(price_through='2025-01-20', gap_days=[],
                                                  bars=2, status='available'))
        self.assertLess(max(days), end.date())
        self.assertIs(sample['market_days'], days)
        for field in ['daily', 'unsupported_trade_days']:
            self.assertNotIn('2025-01-21', sample[field])
        for field in ['bars', 'raw_bars']:
            self.assertEqual(len(sample[field]), 2)
        self.assertEqual(self.part[1]['n1', 'A']['coverage']['status'], 'partial')
        for left, right in [(self.left, self.right + timedelta(days=1)),
                            (self.left, end + timedelta(hours=1)), (end, end)]:
            with self.assertRaises(ValueError):
                data.segment(self.part, left, right)
