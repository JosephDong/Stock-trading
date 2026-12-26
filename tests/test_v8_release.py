"""Exercise both standalone V8 releases without accessing any research archive."""
from datetime import timedelta
from hashlib import sha256
import json
import math
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZipFile

from ashare_event.common import parse_time, read_json
from scripts import build_v8_release as builder


def fixture(cutoff):
    keys = ['novelty', 'issuer_news_30d', 'issuer_repeat_30d', *builder.CLOCK]
    return dict(features=keys, mean=[0.] * 6, scale=[1.] * 6, weights=[.01, .02, .03, .04, .05, .06],
                intercept=0., alpha=10, constant_in_train=[], support=dict.fromkeys(keys, 20),
                fit_events=80, fit_pairs=100, intraday_pairs=20, fit_hash='0' * 64,
                last_outcome=(parse_time(cutoff) - timedelta(days=2)).isoformat(), cutoff=cutoff,
                thresholds={'0.5': 0., '0.75': .01, '0.9': .02}, threshold=.01, selection_quantile=.75,
                family='clock', rule=builder.RULE, purpose='historical_research_only')


class V8Release(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.work = Path(tmp.name)
        self.source = self.work / 'models.json'

    def publish(self, version='v8', cutoff=None):
        model = fixture(cutoff or builder.CUTOFF)
        self.source.write_text(json.dumps({'clock': model, 'pooled': {'private': 'omit-me'}}), encoding='utf8')
        directory = self.work / version
        archive = self.work / (version + '.zip')
        digest = builder.build(archive, self.source, directory)
        self.assertEqual(digest, sha256(archive.read_bytes()).hexdigest())
        self.offline = self.work / ('strategy-a-' + version)
        with ZipFile(archive) as z:
            self.assertTrue(all(name.startswith(self.offline.name + '/') for name in z.namelist()))
            self.assertTrue(all(b'omit-me' not in z.read(name) for name in z.namelist()))
            z.extractall(self.work)
        lines = (self.offline / 'SHA256SUMS.txt').read_text(encoding='utf8').splitlines()
        paths = sorted(p.relative_to(self.offline).as_posix() for p in self.offline.rglob('*')
                       if p.is_file() and p.name != 'SHA256SUMS.txt')
        self.assertEqual(lines, [sha256((self.offline / p).read_bytes()).hexdigest() + '  ' + p for p in paths])
        self.assertEqual(read_json(directory / 'model.json'), model)
        return directory, archive

    def score(self, payload, valid=True):
        path = self.work / 'input.json'
        path.write_text(json.dumps(payload), encoding='utf8')
        cmd = [sys.executable, '-B', '-I', '-S', '-X', 'utf8', 'score.py', str(path), '--features']
        run = subprocess.run(cmd, cwd=self.offline, capture_output=True, encoding='utf8')
        if valid:
            self.assertEqual(run.returncode, 0, run.stderr)
            return json.loads(run.stdout)
        self.assertNotEqual(run.returncode, 0)
        self.assertFalse(run.stdout)
        self.assertNotIn('Traceback', run.stderr)

    def test_two_cutoffs_isolated_and_reproducible(self):
        for version, cutoff in [('v8', builder.CUTOFF), ('v8-next', builder.NEXT_CUTOFF)]:
            directory, archive = self.publish(version, cutoff)
            other = self.work / (version + '-copy.zip')
            (directory / 'private.txt').write_text('omit-me', encoding='utf8')
            subprocess.run([sys.executable, '-B', '-I', '-S', str(Path(builder.__file__).resolve()), str(other),
                            '--directory', str(directory)], check=True, cwd=self.work, capture_output=True)
            self.assertEqual(archive.read_bytes(), other.read_bytes())
            with self.assertRaises(FileExistsError):
                builder.build(other, directory=directory)
            result = self.score(read_json(self.offline / 'example_features.json'))
            self.assertEqual(result['model'], self.offline.name)
            self.assertEqual(result['cutoff'], cutoff)
            self.assertFalse(result['trading_enabled'] or result['independently_tested'])
            if version == 'v8-next':
                self.assertEqual(result['evaluation_status'], 'awaiting_new_holdout')

    def test_bad_model_never_published(self):
        public, archive = self.work / 'published', self.work / 'bad.zip'
        model = fixture(builder.CUTOFF)
        for change in [dict(private='leak'), dict(family='pooled'), dict(last_outcome=model['cutoff']),
                       dict(rule=dict(builder.RULE, entry_minutes=180)), dict(intraday_pairs=101),
                       dict(weights=[]), dict(threshold=float('nan')), dict(cutoff='2026-10-01')]:
            self.source.write_text(json.dumps({'clock': {**model, **change}}), encoding='utf8')
            with self.subTest(change=change), self.assertRaises(ValueError):
                builder.build(archive, self.source, public)
        self.assertFalse(public.exists() or archive.exists())

    def test_news_and_vectors_use_publication_for_clock_and_anchor_for_delay(self):
        self.publish()
        raw = read_json(self.offline / 'example_news.json')
        vectors = read_json(self.offline / 'example_features.json')
        event, = self.score(raw)['events']
        self.assertEqual(parse_time(event['earliest_order_at']), parse_time(event['anchor']) + timedelta(minutes=5))
        row, = event['candidates']
        self.assertTrue(row['legacy'] and row['precision'])
        self.assertEqual(row['features']['lunch_release'], 1.)
        self.assertEqual(row['features']['afternoon_release'], 0.)
        self.assertAlmostEqual(row['utility'], .06)
        candidate = vectors['events'][0]['candidates'][0]
        for key in builder.CLOCK:
            candidate['features'].pop(key, None)
        scored, = self.score(vectors)['events'][0]['candidates']
        self.assertEqual(row['features'], scored['features'])
        self.assertEqual(row['utility'], scored['utility'])
        candidate['features']['afternoon_release'] = 1.
        self.score(vectors, False)
        story, = raw['news']
        prior = dict(story, id='earlier', title=raw['issuers'][0]['name'] + '公告年度会议安排',
                     content='公司公告，年度会议安排已公布。', published_at='2026-12-22T11:10:00+08:00',
                     modified_at='2026-12-22T11:11:00+08:00', anchor='2026-12-22T11:20:00+08:00')
        result = self.score(dict(raw, history=[prior]))
        self.assertAlmostEqual(result['events'][0]['candidates'][0]['features']['issuer_news_30d'], math.log(2))
        self.score(dict(raw, history=[dict(prior, anchor=story['published_at'])]), False)
        delivery = dict(story, title='示例精工：新款产品已完成交付', content='记者从示例精工处获悉，公司已完成交付。')
        direct, = self.score(dict(raw, news=[delivery]))['events'][0]['candidates']
        self.assertTrue(direct['precision'] and not direct['legacy'])
        self.assertEqual(direct['match'], 'commercial')

    def test_unsafe_times_and_missing_context_rejected(self):
        self.publish()
        raw = read_json(self.offline / 'example_news.json')
        vectors = read_json(self.offline / 'example_features.json')
        for data, key in [(raw, 'news'), (vectors, 'events')]:
            event, = data[key]
            pub = parse_time(event['published_at'])
            for field, delta in [('modified_at', -1), ('modified_at', 301), ('anchor', 0), ('anchor', 5401)]:
                bad = dict(event, **{field: (pub + timedelta(seconds=delta)).isoformat()})
                self.score({**data, key: [bad]}, False)
            old = {k: (parse_time(event[k]) - timedelta(days=365)).isoformat()
                   for k in ('published_at', 'modified_at', 'anchor')}
            self.score({**data, key: [{**event, **old}]}, False)
        for key in ('daily', 'history'):
            self.score({k: v for k, v in raw.items() if k != key}, False)
        issuer = raw['issuers'][0]
        self.score(dict(raw, issuers=[dict(issuer, known_from='2026-12-23')]), False)
        self.score(dict(raw, daily=[dict(code=issuer['code'], date='2026-12-22', amount=1)]), False)
        for path, payload in [('scoring_config.json', raw), ('model.json', vectors)]:
            with (self.offline / path).open('ab') as f:
                f.write(b' ')
            self.score(payload, False)


if __name__ == '__main__':
    unittest.main()
