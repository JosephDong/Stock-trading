"""Exercise the isolated V9 releases with synthetic inputs and no research archives."""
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
from scripts import build_v9_release as builder


def fixture(cutoff):
    keys = ['novelty', 'issuer_news_30d', 'issuer_repeat_30d', 'buying_days', *builder.CLOCK, *builder.LAG]
    return dict(features=keys, mean=[0.] * len(keys), scale=[1.] * len(keys),
                weights=[.01, .02, .03, .04, .05, .06, .07, .08, .09],
                intercept=0., alpha=10, constant_in_train=[], support=dict.fromkeys(keys, 20),
                fit_events=80, fit_pairs=100, intraday_pairs=20, fit_hash='0' * 64,
                last_outcome=(parse_time(cutoff) - timedelta(days=2)).isoformat(), cutoff=cutoff,
                thresholds={'0.5': 0., '0.75': .01, '0.9': .02}, threshold=.01, selection_quantile=.75,
                family='lag', rule=builder.RULE, purpose='historical_research_only')


def timed(row, pub, anchor, date='2026-12-22'):
    when = date + 'T' + pub + '+08:00'
    return dict(row, published_at=when, modified_at=when, anchor=date + 'T' + anchor + '+08:00')


class V9Release(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.work = Path(tmp.name)
        self.source = self.work / 'models.json'

    def publish(self, version='v9', cutoff=builder.CUTOFF):
        model = fixture(cutoff)
        self.source.write_text(json.dumps({'lag': model, 'base': {'private': 'omit-me'},
                                           'refit': {'article': 'omit-me'}}), encoding='utf8')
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
        self.assertEqual(list(read_json(directory / 'feature_names.json')), model['features'])
        self.raw = read_json(self.offline / 'example_news.json')
        self.vectors = read_json(self.offline / 'example_features.json')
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

    def test_both_versions_rebuild_in_isolation(self):
        for version, cutoff in [('v9', builder.CUTOFF), ('v9-next', builder.NEXT_CUTOFF)]:
            directory, archive = self.publish(version, cutoff)
            other = self.work / (version + '-copy.zip')
            (directory / 'private.txt').write_text('omit-me', encoding='utf8')
            subprocess.run([sys.executable, '-B', '-I', '-S', str(Path(builder.__file__).resolve()), str(other),
                            '--directory', str(directory)], check=True, cwd=self.work, capture_output=True)
            self.assertEqual(archive.read_bytes(), other.read_bytes())
            with self.assertRaises(FileExistsError):
                builder.build(other, directory=directory)
            result = self.score(self.vectors)
            self.assertEqual(result['model'], self.offline.name)
            self.assertEqual(result['family'], 'lag')
            self.assertEqual(result['cutoff'], cutoff)
            self.assertFalse(result['trading_enabled'] or result['independently_tested'])
            self.assertEqual(result['evaluation_status'], 'awaiting_new_holdout' if version.endswith('-next')
                             else 'historical_replay')

    def test_reject_invalid_or_private_model(self):
        public, archive = self.work / 'public', self.work / 'bad.zip'
        model = fixture(builder.CUTOFF)
        for change in [dict(article='omit-me'), dict(family='clock'), dict(last_outcome=model['cutoff']),
                       dict(rule=dict(builder.RULE, entry_minutes=180)), dict(intraday_pairs=19),
                       dict(weights=[]), dict(threshold=float('nan')), dict(cutoff='2026-10-01'),
                       dict(support=dict(model['support'], private=1)),
                       dict(features=model['features'][:-1], support=dict(model['support'], observation_lag=0),
                            mean=model['mean'][:-1], weights=model['weights'][:-1], scale=model['scale'][:-1])]:
            self.source.write_text(json.dumps({'lag': {**model, **change}}), encoding='utf8')
            with self.subTest(change=change), self.assertRaises(ValueError):
                builder.build(archive, self.source, public)
        self.source.write_text('{"lag": {}, "lag": ' + json.dumps(model) + '}', encoding='utf8')
        with self.assertRaises(ValueError):
            builder.build(archive, self.source, public)
        self.assertFalse(public.exists() or archive.exists())

    def test_news_and_precomputed_agree_and_reject_spoofed_time_features(self):
        self.publish()
        parsed = self.score(self.raw)
        self.assertEqual(parsed['history_scope'], 'supplied_only')
        event, = parsed['events']
        row, = event['candidates']
        self.assertFalse(row['legacy'] or row['precision'])
        self.assertEqual((row['match'], row['evidence_type']), ('attributed_context', 'earlier_statement'))
        self.assertAlmostEqual(row['utility'], .01 + .06 + .08 + .09 * 3299 / 5400)
        self.assertEqual(event['earliest_order_at'], '2026-12-22T13:24:59+08:00')
        candidate, = self.vectors['events'][0]['candidates']
        features = candidate['features']
        for key in (*builder.CLOCK, *builder.LAG):
            del features[key]
        self.assertEqual(self.score(self.vectors)['events'], parsed['events'])
        for key, value in [('observation_lag', 0.), ('observed_intraday', 0.), ('observed_intraday', True),
                           ('lunch_release', 0.), ('afternoon_release', 1.)]:
            features[key] = value
            self.score(self.vectors, False)
            del features[key]

    def test_four_anchors_and_inclusive_lag_bounds(self):
        self.publish()
        story, = self.raw['news']
        for pub, anchor, lag, clock in [('09:30:00', '09:59:59', 1799, 'morning_release'),
                                        ('10:00:00', '11:30:00', 5400, 'morning_release'),
                                        ('11:49:59', '13:19:59', 5400, 'lunch_release'),
                                        ('14:50:00', '14:50:00', 0, 'afternoon_release')]:
            with self.subTest(anchor=anchor):
                event, = self.score(dict(self.raw, news=[timed(story, pub, anchor)]))['events']
                features = event['candidates'][0]['features']
                self.assertEqual(features[clock], 1.)
                self.assertEqual(features['observed_intraday'], 1.)
                self.assertEqual(features['observation_lag'], lag / 5400)
                self.assertEqual(parse_time(event['earliest_order_at']),
                                 parse_time(event['anchor']) + timedelta(minutes=5))

    def test_history_delivery_suppression_and_expiry(self):
        self.publish()
        story, = self.raw['news']
        prior = timed(dict(story, id='prior', title='示例精工披露最新进展',
                           content='据示例精工官微消息，M-53电池已经实现批量供货。'), '10:45:00', '11:30:00')
        self.assertEqual(self.score(dict(self.raw, history=[prior]))['events'][0]['candidates'], [])
        for past in [timed(prior, '10:45:00', '11:30:00', '2026-12-18'),
                     dict(prior, content=prior['content'].replace('M-53', 'M-54'))]:
            result = self.score(dict(self.raw, history=[past]))
            candidate, = result['events'][0]['candidates']
            self.assertAlmostEqual(candidate['features']['issuer_news_30d'], math.log(2))
        denied = dict(story, content=story['content'].replace('已批量供货', '计划批量供货'))
        self.assertEqual(self.score(dict(self.raw, news=[denied]))['events'][0]['candidates'], [])

    def test_v8_routes_and_daily_context(self):
        self.publish()
        story, = self.raw['news']
        order = dict(story, title='示例精工：收到设备采购项目中标通知书',
                     content='示例精工公告，公司收到设备采购项目中标通知书，中标金额为1.2亿元。')
        candidate, = self.score(dict(self.raw, news=[order]))['events'][0]['candidates']
        self.assertTrue(candidate['legacy'] and candidate['precision'])
        direct = dict(story, title='示例精工：新款产品已完成交付', content='记者从示例精工处获悉，公司已完成交付。')
        candidate, = self.score(dict(self.raw, news=[direct]))['events'][0]['candidates']
        self.assertTrue(candidate['precision'] and not candidate['legacy'])
        buy = dict(story, title='示例精工：拟以1000万元回购公司股份', content='示例精工公告，公司拟以1000万元回购公司股份。')
        bars = [dict(code='sz.000000', date='2026-12-' + day, amount=2e7, volume=20000, adjustflag=3, tradestatus=1)
                for day in ('21', '18', '17', '16', '15')]
        result = self.score(dict(self.raw, news=[buy], daily=bars))
        self.assertEqual(result['events'][0]['candidates'][0]['features']['buying_days'], .5)

    def test_reject_unsafe_inputs_and_changed_files(self):
        self.publish()
        for data, key in [(self.raw, 'news'), (self.vectors, 'events')]:
            event, = data[key]
            for bad in [timed(event, '09:29:59', '09:59:59'), timed(event, '09:59:59', '11:30:00'),
                        timed(event, '11:30:01', '11:30:00'), timed(event, '12:25:00', '13:20:00'),
                        timed(event, '12:25:00', '13:19:59.001'), timed(event, '12:25:00', '13:19:59', '2025-12-22'),
                        dict(event, modified_at='2026-12-22T12:30:01+08:00'),
                        dict(event, modified_at='2026-12-22T12:24:59+08:00'),
                        dict(event, source_published_at=event['anchor']), dict(event, prior_status='used')]:
                self.score({**data, key: [bad]}, False)
        for key in ('daily', 'history'):
            self.score({k: v for k, v in self.raw.items() if k != key}, False)
        self.score(dict(self.raw, history=self.raw['news']), False)
        self.score(dict(self.raw, issuers=[dict(self.raw['issuers'][0], known_from='2026-12-23')]), False)
        self.score(dict(self.raw, daily=[dict(code='sz.000000', date='2026-12-22', amount=1)]), False)
        for path, payload in [('scoring_config.json', self.raw), ('model.json', self.vectors)]:
            with (self.offline / path).open('ab') as f:
                f.write(b' ')
            self.score(payload, False)


if __name__ == '__main__':
    unittest.main()
