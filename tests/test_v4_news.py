import json
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path

from ashare_event.common import digest, parse_time, write_json
from ashare_event.v4_news import SnapshotIndex, build, load_news, prepare_rows, sha


class HistoricalNews(unittest.TestCase):
    def setUp(self):
        self.cfg = dict(start='2024-01-01', end='2024-12-31T23:59:59', processing_minutes=5,
                        events=[dict(name='order', keywords=['订单'])], subject_terms=['示例股份'])
        self.cycle = dict(training_end_exclusive='2024-05-01', validation_end_exclusive='2024-09-01',
                          legacy_run='historical')
        self.pool = [
            {'code': 'a', 'name': '示例股份', 'known_from': '2024-01-01'},
            {'code': 'b', 'name': '退市企业', 'known_from': '2024-01-01'},
            {'code': 'a', 'name': '新示例集团', 'known_from': '2024-06-01'},
            {'code': 'c', 'name': '首次上市', 'known_from': '2024-06-01'}]

    def article(self, uid, when, text, delay=0, title='示例股份与客户达成新产品采购订单'):
        t = int(parse_time(when).timestamp())
        return dict(id=uid, ctime=t, modified_time=t + delay, content=text, title=title)

    def process(self, items, **kwargs):
        return prepare_rows(items, self.pool, self.cfg, self.cycle, **kwargs)

    def test_historical_rename_and_delisting_at_snapshot(self):
        idx = SnapshotIndex(self.pool)
        def names(day):
            matched = idx.matches(dict(published_at=day, title='退市企业、首次上市',
                                       content='示例股份与新示例集团'))
            return [r['name'] for r in matched]
        self.assertEqual(names('2023-12-31'), [])
        self.assertEqual(names('2024-05-31T15:59:59Z'), ['示例股份', '退市企业'])
        self.assertEqual(names('2024-05-31T16:00:00Z'), ['新示例集团', '首次上市'])

    def test_first_safe_revision_chronology_and_splits(self):
        audit = []
        items = [self.article(i, date, str(i), lag) for i, (date, lag) in enumerate([
            ('2023-12-31', 0), ('2024-01-01', 300), ('2024-05-01', 0), ('2024-09-01', 0),
            ('2024-12-31T23:59:59', 0), ('2025-01-01', 0), ('2024-01-02', 301),
            ('2024-01-03', -1), ('2024-01-04', 0)])]
        items[-1].pop('modified_time')
        items.append(self.article(2, '2024-05-01', '改稿', 20))
        rows = self.process(items[::-1], audit=audit)
        self.assertEqual([r['id'] for r in rows], ['1', '2', '3', '4'])
        self.assertEqual([r['split'] for r in rows], ['train', 'validation', 'holdout', 'holdout'])
        self.assertEqual(rows[1]['content'], '2')
        self.assertEqual(len(audit), 6)
        self.assertEqual({r['reason'] for r in audit}, {'out_of_bounds', 'late_revision',
                                                      'unverified_revision_time', 'duplicate_id'})

    def test_duplicate_crossing_split_keeps_first_and_marks_prior_use(self):
        text = '示例股份本次签订供货合同总金额为5亿元，预计为公司未来经营业绩产生积极影响。'
        original = self.article(1, '2024-04-30', text)
        repeated = self.article(2, '2024-05-01', text)
        repost = self.article(3, '2024-05-02', '财联社5月2日电，' + text)
        changed = self.article(4, '2024-05-03', text.replace('5亿', '6亿'))
        cancelled = self.article(5, '2024-05-04', text + '现已终止。')
        later = self.article(6, '2024-08-01', '财联社8月1日电，' + text)
        audit = []
        rows = self.process([repost, original, repeated, changed, cancelled, later], audit=audit,
                            prior={'used_ids': {'3'}, 'screened_hashes': {digest(changed['content'])}})
        self.assertEqual([r['id'] for r in rows], ['1', '4', '5', '6'])
        self.assertEqual([r['reason'] for r in audit], ['duplicate_content', 'near_duplicate'])
        self.assertEqual([r['prior_status'] for r in rows], ['used', 'screened', 'unseen', 'unseen'])
        self.assertEqual(rows[0]['split'], 'train')
        self.assertEqual(rows[0]['event_group'], '1')
        self.assertEqual(self.process([original])[0], {**rows[0], 'prior_status': 'unseen'})
        self.assertEqual(self.process([repost], history=[rows[0]]), [])
        with self.assertRaises(ValueError):
            self.process([original], history=[rows[-1]])

    def test_combined_archive_is_read_only_and_verifies_hash(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_json(root / 'configs/default.json', self.cfg)
            write_json(root / 'configs/incremental_cycle.json', self.cycle)
            write_json(root / 'historical/historical_universe.json', self.pool)
            one = self.article(1, '2024-01-02', '甲')
            two = self.article(2, '2024-04-01', '乙')
            three = self.article(3, '2024-08-01', '丙')
            for folder, items in [('news', [one, two]), ('v4_bulletins', [two, three])]:
                write_json(root / ('data/raw/' + folder + '/sample.json'),
                           {'response': {'data': {'roll_data': items}}})
            screened, usage = root / 'data/screened/news.sqlite', root / 'data/used/usage.sqlite'
            screened.parent.mkdir()
            usage.parent.mkdir()
            with closing(sqlite3.connect(str(usage))) as db:
                db.executescript("CREATE TABLE usage(news_id TEXT); INSERT INTO usage VALUES('1');")
            with closing(sqlite3.connect(str(screened))) as db:
                db.executescript("CREATE TABLE screenings(id TEXT,hash TEXT);"
                                 "CREATE TABLE decisions(news_id TEXT,reason TEXT);"
                                 "INSERT INTO decisions VALUES('2','mapped');"
                                 "INSERT INTO screenings VALUES('3','screened');")
            initial = sha(screened), sha(usage)
            dest = root / 'output'
            summary = build(dest, root, include_extra=True)
            self.assertEqual(summary['raw_rows'], 4)
            self.assertEqual(summary['exclusions'], {'duplicate_id': 1})
            self.assertEqual([r['prior_status'] for r in load_news(dest)], ['used', 'used', 'screened'])
            self.assertEqual((sha(screened), sha(usage)), initial)
            with self.assertRaises(FileExistsError):
                build(dest, root, include_extra=True)
            (dest / 'news.jsonl').write_text(json.dumps({'id': 2}), encoding='utf-8')
            with self.assertRaises(ValueError):
                load_news(dest)
