"""Offline release tests. Only the optional parity check uses prior V5 development inputs."""
from copy import deepcopy
from hashlib import sha256
import json
import math
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from ashare_event.common import parse_time, read_json
from ashare_event.v4_data import map_event
from ashare_event.v4_factors import v4_features
from ashare_event.v4_news import prepare_rows
from scripts import build_v6_release as builder, v6_data, v6_model
from scripts.v6_factors import v6_features


def fixture():
    """Tiny synthetic schema fixture for public tests, independent of private training data."""
    return dict(features=['award_status'], mean=[0.], scale=[1.], weights=[.01], intercept=0., alpha=100,
                constant_in_train=[], support={'award_status': 20}, fit_events=100, fit_pairs=100,
                fit_hash='0' * 64, last_outcome='2026-05-30T10:30:00+08:00', cutoff='2026-06-22T00:00:00+08:00',
                threshold=0., selection_quantile=.75, family='R3', rule=v6_model.trading_rule(0),
                purpose='historical_research_only', risk=dict(intercept=-2., weights=[.2], alpha=10, steps=5),
                severe_examples=10, nonfills_omitted=3, severe_cost=.05)


class V6Release(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.work = Path(tmp.name)
        self.source = self.work / 'reviewed.json'
        self.public = self.work / 'published'
        self.archive = self.work / 'release.zip'
        self.offline = self.work / 'strategy-a-v6'

    def publish(self, model):
        self.source.write_bytes(builder._json(model))
        result = builder.build(self.archive, self.source, self.public)
        with ZipFile(self.archive) as archive:
            archive.extractall(self.work)
        return result

    def score(self, payload, valid=True):
        path = self.work / 'input.json'
        path.write_text(json.dumps(payload), encoding='utf-8')
        proc = subprocess.run([sys.executable, '-B', '-I', '-S', '-X', 'utf8', 'score.py', str(path), '--features'],
                              cwd=self.offline, capture_output=True, encoding='utf-8')
        if valid:
            self.assertEqual(proc.returncode, 0, proc.stderr)
            return json.loads(proc.stdout)
        self.assertNotEqual(proc.returncode, 0)
        self.assertFalse(proc.stdout)
        return proc.stderr

    def test_rebuild_is_identical_and_whitelisted(self):
        digest = self.publish(fixture())
        self.assertEqual({p.name for p in self.public.iterdir()}, {*builder.v4.FILES, '.gitattributes'})
        self.assertEqual((self.public / 'model.json').read_bytes(), self.source.read_bytes())
        self.assertEqual(digest, sha256(self.archive.read_bytes()).hexdigest())
        names = set(builder.v4.FILES)
        names.update('src/ashare_event/' + n + '.py'
                     for n in (*builder.v4.DEFINITIONS, 'v4_factors', 'v6_factors', '__init__'))
        with ZipFile(self.archive) as archive:
            self.assertEqual(set(archive.namelist()), {'strategy-a-v6/' + n for n in names | {'SHA256SUMS.txt'}})
        lines = (self.offline / 'SHA256SUMS.txt').read_text(encoding='utf-8').splitlines()
        self.assertEqual(lines, [sha256((self.offline / n).read_bytes()).hexdigest() + '  ' + n
                                 for n in sorted(names)])
        (self.public / 'private.json').write_text('never distribute')
        (self.public / 'score.py').write_text('raise ValueError()')
        copy = self.work / 'copy.zip'
        proc = subprocess.run([sys.executable, '-B', '-I', '-S', str(Path(builder.__file__).resolve()),
                               str(copy), '--directory', str(self.public)], cwd=self.work, check=True,
                              capture_output=True, encoding='utf-8')
        self.assertEqual(proc.stdout.strip(), digest)
        self.assertEqual(copy.read_bytes(), self.archive.read_bytes())
        with self.assertRaises(FileExistsError):
            builder.build(copy, directory=self.public)
        with self.assertRaises(FileExistsError):
            builder.build(self.work / 'new.zip', self.source, self.public)
        self.assertEqual((self.public / 'score.py').read_text(), 'raise ValueError()')

    def test_next_is_separate_and_untested(self):
        model = dict(fixture(), evaluation_status='awaiting_new_holdout')
        self.source.write_bytes(builder._json(model))
        next_path = self.work / 'v6-next'
        with patch.object(builder, 'NEXT', next_path), patch.object(builder, 'MODEL', self.public):
            with self.assertRaises(ValueError):
                builder.build(self.archive, self.source, self.public)
            digest = builder.build(self.archive, self.source)
        self.assertFalse(self.public.exists())
        self.assertEqual(digest, builder.build(self.work / 'copy.zip', directory=next_path))
        self.offline = self.work / 'strategy-a-v6-next'
        with ZipFile(self.archive) as archive:
            archive.extractall(self.work)
        result = self.score(read_json(self.offline / 'example_news.json'))
        self.assertEqual(result['model'], self.offline.name)
        self.assertFalse(result['independently_tested'])
        self.assertFalse(result['trading_enabled'])
        self.assertEqual(result['evaluation_status'], 'awaiting_new_holdout')
        guide = (next_path / 'README.md').read_text(encoding='utf-8')
        self.assertIn('尚未独立检验', guide)
        self.assertIn('--directory models/v6-next', guide)

    def test_invalid_metadata_is_rejected_before_publish(self):
        m = fixture()
        for patch_ in (dict(weights=[]), dict(private_data='hidden'), dict(family='R2'), dict(purpose='live'),
                       dict(scale=[0]), dict(threshold=float('inf')), dict(last_outcome=m['cutoff']),
                       dict(features=['open_gap']), dict(evaluation_status='independent'), dict(severe_cost=-1),
                       dict(support={'award_status': 12, 'private': 42}), dict(rule=dict(m['rule'], open_wait=30)),
                       dict(risk=dict(m['risk'], weights=[])), dict(risk=dict(m['risk'], intercept=float('nan'))),
                       dict(risk=dict(m['risk'], private='secret'))):
            with self.subTest(override=patch_), self.assertRaises(ValueError):
                self.source.write_text(json.dumps({**m, **patch_}), encoding='utf-8')
                builder.build(self.archive, self.source, self.public)
        self.source.write_text('{"family":"secret",' + json.dumps(m)[1:], encoding='utf-8')
        with self.assertRaises(ValueError):
            builder.build(self.archive, self.source, self.public)
        self.assertFalse(self.public.exists())
        self.assertFalse(self.archive.exists())

    def test_integrity_inputs_and_ranking(self):
        self.publish(fixture())
        raw = read_json(self.offline / 'example_news.json')
        events = read_json(self.offline / 'example_features.json')
        c = events['events'][0]['candidates'][0]
        self.score({**raw, **events}, False)
        self.score({'events': [{'candidates': [dict(c, eligible=1)]}]}, False)
        for features in ({}, {'award_status': True}, {'award_status': float('nan')}):
            bad = {'events': [{'candidates': [dict(c, features=features)]}]}
            self.assertIn('award_status', self.score(bad, False))
        events['events'][0]['candidates'] = [dict(c, code=s, eligible=s != 'A') for s in 'ECBAD']
        rows = self.score(events)['events'][0]['candidates']
        self.assertEqual([r['code'] for r in rows if r['selected']], ['B', 'C', 'D'])
        for filename, payload in [('scoring_config.json', raw), ('model.json', events)]:
            with (self.offline / filename).open('ab') as stream:
                stream.write(b'\n')
            self.assertIn('校验失败', self.score(payload, False))

    def test_research_parity_all_families_on_old_labels_only(self):
        if not (v6_data.V5 / 'labels_train_0.json').is_file():
            self.skipTest('Optional V5 development archive unavailable')
        suite = v6_model.train(v6_data.original(), [], parse_time('2026-06-22'), [])
        for family in ('R1', 'R2', 'R3'):
            with self.subTest(family=family):
                model = suite[family]
                self.public = self.work / family
                self.archive = self.work / (family + '.zip')
                self.publish(model)
                raw = read_json(self.offline / 'example_news.json')
                vectors = read_json(self.offline / 'example_features.json')
                result = self.score(raw)
                self.assertEqual(result['events'], self.score(vectors)['events'])
                self.assertEqual(result['family'], family)
                self.assertFalse(result['trading_enabled'])
                self.assertFalse(result['independently_tested'])
                self.assertEqual(result['rule']['open_wait'], 0)
                self.assertEqual(result['excluded'][0]['reason'], 'late_revision')
                self.assertEqual(list(read_json(self.public / 'feature_names.json')), model['features'])
                self.compare_factors(raw, model)

    def compare_factors(self, raw, model):
        def article(n, day, title, content):
            return dict(id=str(n), title='示例精工：' + title, content=content,
                        published_at=day + ' 18:00:00', modified_at=day + ' 18:01:00')

        raw['news'] = [article(1, '2024-10-17', '预计前三季度净利润同比增长25%', '公司公告，预计净利润2亿元。'),
                       article(2, '2024-10-23', '第三季度净利润同比增长42.58%',
                               '发布2024年第三季度报告，前三季度实现营业收入17.72亿元，同比增长18.65%；'
                               '净利润2.15亿元，同比增长61.20%。其中，第三季度实现营业收入6.42亿元，'
                               '同比增长12.94%；净利润7137.76万元，同比增长42.58%。')]
        raw['daily'] = [dict(code='sz.000000', date='2024-10-%02d' % day, volume=1800000, amount=day * 1e7,
                             adjustflag='3', tradestatus='1', pctChg=day / 10)
                        for day in (9, 10, 11, 14, 15, 16, 17, 18, 21, 22)]
        config = read_json(builder.v4.MODEL / 'scoring_config.json')
        base = dict(config['base'], start='2024-10-01', end='2024-11-01')
        items = [dict(r, ctime=r['published_at'], modified_time=r['modified_at']) for r in raw['news']]
        prev, current = prepare_rows(items, raw['issuers'], base, config['cycle'])
        c, = map_event(current, base, config['features'], config['relations'])
        c['features'].update(v4_features(current, c, raw['daily'], [prev]))
        c['features'].update(v6_features(current, c, [prev]))
        expected, probability = v6_model.predict(c, model)
        output = self.score(raw)['events'][1]
        row = output['candidates'][0]
        self.assertEqual(row['features'], {k: c['features'][k] for k in model['features']})
        self.assertAlmostEqual(row['utility'], expected, places=13)
        self.assertAlmostEqual(row['estimated_severe_probability'], probability, places=13)
        if model['family'] != 'R1':
            self.assertAlmostEqual(row['features']['sales_yoy'], .1294)
            self.assertAlmostEqual(row['features']['profit_floor_log'], math.log1p(71.3776))
            self.assertAlmostEqual(row['features']['last_change'], .022)
            self.assertEqual(row['features']['prior_topic_30d'], 1.)
        changed = deepcopy(raw)
        changed['daily'] += [dict(raw['daily'][-1], date=d, amount=1, pctChg=99)
                             for d in ('2024-10-23', '2024-10-24')]
        changed['issuers'].append(dict(code='sz.000000', name='后续更名', known_from='2024-10-24'))
        changed['news'].insert(0, article(3, '2024-10-24', '拟回购公司股份', '公司拟回购500万元股份。'))
        self.assertEqual(self.score(changed)['events'][1], output)


if __name__ == '__main__':
    unittest.main()
