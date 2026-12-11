import random
import sqlite3
import tempfile
import unittest
import zlib
from pathlib import Path
from unittest.mock import patch

from ashare_event import incremental_data as inc
from ashare_event.common import digest, parse_time, read_json, write_json
from ashare_event.news import month_ranges, normalize


class IncrementalArchiveTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.patch = patch.object(inc, 'ROOT', self.root)
        self.patch.start()
        self.config = {
            'start': '2024-01-01T00:00:00+08:00',
            'end': '2024-01-31T23:59:59+08:00', 'seed': 7,
            'events': [{'name': 'order', 'keywords': ['订单']}],
            'subject_terms': ['公司'], 'processing_minutes': 5,
            'excluded_news_terms': [], 'page_size': 20,
            'max_pages_per_anchor': 1, 'request_pause_seconds': 0,
        }
        write_json(self.root / 'data/universe.json', [])

    def tearDown(self):
        self.patch.stop()
        self.temp.cleanup()

    def raw_rows(self):
        left, right = next(month_ranges(parse_time(self.config['start']), parse_time(self.config['end'])))
        rng = random.Random(self.config['seed'])
        rows = []
        for segment in range(4):
            lo = left + (right - left) * (segment / 4)
            hi = left + (right - left) * ((segment + 1) / 4)
            anchor = lo + (hi - lo) * rng.uniform(.2, .8)
            for offset in range(2):
                key = str(segment * 2 + offset)
                rows.append({'id': key, 'ctime': int(anchor.timestamp()) - offset - 10,
                             'title': '公司订单 ' + key, 'content': '公司取得订单 ' + key})
        return rows

    def test_bodies_once_revision_metadata_and_history_sources(self):
        row = normalize(self.raw_rows()[0], self.config)
        revision = dict(row, content='修订正文')
        for path, rows in [('data/news_1000.json', [row]),
                           ('data/news_initial_whitelist_attempt.json', [row]),
                           ('data/snapshots/old.json', [revision])]:
            write_json(self.root / path, {'news': rows})
        db = inc._connect()
        try:
            counts = inc._import_history(db, self.root)
            self.assertEqual(sum(counts.values()), 3)
            self.assertEqual(db.execute('SELECT COUNT(*) FROM bodies').fetchone()[0], 2)
            self.assertEqual(db.execute('SELECT COUNT(*) FROM articles').fetchone()[0], 2)
            self.assertEqual(db.execute('SELECT COUNT(*) FROM screenings').fetchone()[0], 3)
            restored = inc._load(db, [{'id': row['id'], 'content_hash': digest(row['content'])}])[0]
            self.assertEqual(restored['content'], row['content'])
            stored = db.execute('SELECT body FROM bodies WHERE hash=?', (row['content_hash'],)).fetchone()[0]
            self.assertEqual(zlib.decompress(stored).decode('utf-8'), row['content'])
        finally:
            db.close()

    def test_incremental_excludes_old_ids_hashes_and_reloads_without_network(self):
        rows = self.raw_rows()
        legacy_id = dict(rows[0], id='old-id', content='old content')
        legacy_hash = dict(rows[1], id='old-hash', content='duplicate body')
        write_json(self.root / 'data/news_1000.json', {'news': [normalize(legacy_id, self.config), normalize(legacy_hash, self.config)]})
        # Existing IDs with changed text, and new IDs with old text, both excluded.
        tempting = [dict(rows[0], id='old-id', content='changed body'),
                    dict(rows[0], id='new-id', content='duplicate body')]
        with patch.object(inc, '_cached_rows', return_value=tempting + rows), patch.object(inc, 'fetch_page', side_effect=AssertionError('unexpected network')):
            result = inc.collect_incremental(self.config, 'batch', 8)
        self.assertEqual(len(result), 8)
        self.assertEqual({r['id'] for r in result}, {str(i) for i in range(8)})
        self.assertEqual(len({r['content_hash'] for r in result}), 8)
        refs = read_json(self.root / 'data/batches/batch/candidates.json')['news_refs']
        self.assertTrue(all(set(r) == {'id', 'content_hash'} for r in refs))
        with patch.object(inc, 'fetch_page', side_effect=AssertionError('unexpected network')):
            self.assertEqual(inc.collect_incremental(self.config, 'batch', 8), result)
        self.assertEqual(read_json(self.root / 'data/batches/batch/manifest.json')['status'], 'complete')

    def test_failure_is_recorded_and_does_not_claim_complete(self):
        with patch.object(inc, '_cached_rows', return_value=[]), patch.object(inc, 'fetch_page', return_value=[]):
            with self.assertRaises(RuntimeError):
                inc.collect_incremental(self.config, 'short', 8)
        state = read_json(self.root / 'data/batches/short/manifest.json')
        self.assertEqual(state['status'], 'failed')
        self.assertEqual(state['accepted'], 0)

    def test_usage_and_decisions_are_idempotent_reference_only(self):
        record = {'id': 'one', 'event_group': 'group', 'split': 'train',
                  'purpose': 'fit', 'label_status': 'available',
                  'return_exposed': True, 'features_version': 'v2'}
        self.assertEqual(inc.archive_usage([record], 'batch', 'round1'), 1)
        self.assertEqual(inc.archive_usage([record], 'batch', 'round1'), 0)
        self.assertEqual(inc.archive_usage([record], 'batch', 'round2'), 1)
        with self.assertRaises(ValueError):
            inc.archive_usage([dict(record, content='forbidden')], 'batch', 'round1')
        decision = {'id': 'one', 'event_group': 'group', 'split': 'train',
                    'whitelist': True, 'reason': 'selected', 'sample_probability': .25,
                    'stratum': 'exploration', 'seed': 7, 'scores': {'v1': 1.2}}
        self.assertEqual(inc.archive_screening([decision], 'batch', 'v1'), 1)
        self.assertEqual(inc.archive_screening([decision], 'batch', 'v1'), 0)
        with sqlite3.connect(str(self.root / 'data/screened/news.sqlite')) as db:
            self.assertEqual(db.execute('SELECT news_id,split,sample_probability FROM decisions').fetchone(), ('one', 'train', .25))


if __name__ == '__main__':
    unittest.main()
