"""Build only temporary fixtures from the public V4 weights, never the research run."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZipFile

from ashare_event.strategy_a_v2 import predict_candidate
from scripts import build_v5_release as builder


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def fixture(family, opening=()):
    model = read(builder.v4.MODEL / 'model.json')
    model.update(family=family, fit_events=1000, cutoff='2025-02-21')
    model['rule']['open_wait'] = 0 if family == 'R1' else 30
    for name in opening:
        model['features'].append(name)
        model['mean'].append(.02)
        model['scale'].append(.3)
        model['weights'].append(-.04)
    return model


class V5Release(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.work = Path(tmp.name)
        self.source = self.work / 'reviewed.json'
        self.public = self.work / 'published'
        self.archive = self.work / 'release.zip'
        self.offline = self.work / 'strategy-a-v5'

    def publish(self, model):
        self.source.write_text(json.dumps(model), encoding='utf-8')
        digest = builder.build(self.archive, self.source, self.public)
        with ZipFile(self.archive) as archive:
            archive.extractall(self.work)
        return digest

    def offline_score(self, payload, valid=True):
        (self.offline / 'input.json').write_text(json.dumps(payload), encoding='utf-8')
        proc = subprocess.run([sys.executable, '-B', '-I', '-S', '-X', 'utf8', 'score.py', 'input.json',
                               '--features'], cwd=self.offline, capture_output=True, encoding='utf-8')
        if valid:
            self.assertEqual(proc.returncode, 0, proc.stderr)
            return json.loads(proc.stdout)
        self.assertNotEqual(proc.returncode, 0)
        self.assertFalse(proc.stdout)
        return proc.stderr

    def test_public_source_rebuild_has_only_reviewed_files(self):
        digest = self.publish(fixture('R1'))
        self.assertEqual({p.name for p in self.public.iterdir()}, {*builder.v4.FILES, '.gitattributes'})
        self.assertEqual((self.public / 'model.json').read_bytes(), self.source.read_bytes())
        (self.public / 'private.json').write_text('not for release')
        copy = self.work / 'copy.zip'
        proc = subprocess.run([sys.executable, '-B', '-I', '-S', str(Path(builder.__file__).resolve()),
                               str(copy), '--directory', str(self.public)], cwd=self.work, check=True,
                              capture_output=True, encoding='utf-8')
        self.assertEqual(proc.stdout.strip(), digest)
        self.assertEqual(hashlib.sha256(copy.read_bytes()).hexdigest(), digest)
        names = set(builder.v4.FILES)
        names.update('src/ashare_event/' + k + '.py' for k in (*builder.v4.DEFINITIONS, 'v4_factors', '__init__'))
        with ZipFile(copy) as archive:
            self.assertEqual(set(archive.namelist()), {'strategy-a-v5/' + k for k in names | {'SHA256SUMS.txt'}})
        hashed = set()
        for line in (self.offline / 'SHA256SUMS.txt').read_text(encoding='utf-8').splitlines():
            h, name = line.split('  ')
            hashed.add(name)
            self.assertEqual(h, hashlib.sha256((self.offline / name).read_bytes()).hexdigest())
        self.assertEqual(hashed, names)
        with self.assertRaises(FileExistsError):
            builder.build(copy, directory=self.public)

    def test_news_and_vectors_match_research_without_external_packages(self):
        model = fixture('R3', builder.OPEN_NAMES)
        self.publish(model)
        self.assertEqual(list(read(self.public / 'feature_names.json')), model['features'])
        raw = read(self.offline / 'example_news.json')
        vectors = read(self.offline / 'example_features.json')
        expected = predict_candidate(vectors['events'][0]['candidates'][0], model)
        result = self.offline_score(raw)
        self.assertEqual(result['family'], 'R3')
        self.assertFalse(result['trading_enabled'])
        self.assertEqual(result['purpose'], 'historical_research_only')
        self.assertEqual(result['rule']['open_wait'], 30)
        self.assertEqual(result['excluded'][0]['reason'], 'late_revision')
        self.assertEqual(result['events'], self.offline_score(vectors)['events'])
        self.assertAlmostEqual(result['events'][0]['candidates'][0]['utility'], expected, places=13)
        raw['opening']['demo-1']['sz.000000']['open_missing'] = 1
        self.offline_score(raw, False)
        del raw['opening']
        self.assertIn('opening', self.offline_score(raw, False))
        features = vectors['events'][0]['candidates'][0]['features']
        del features['open_gap']
        self.assertIn('open_gap', self.offline_score(vectors, False))
        features['open_gap'] = float('nan')
        self.assertIn('open_gap', self.offline_score(vectors, False))

    def test_only_supported_opening_keys_are_required(self):
        self.publish(fixture('R3', ['open_gap']))
        raw = read(self.offline / 'example_news.json')
        supplied = raw['opening']['demo-1']['sz.000000']
        self.assertEqual(list(supplied), ['open_gap'])
        initial = self.offline_score(raw)
        supplied['positive_delta'] = 999.
        self.assertEqual(self.offline_score(raw), initial)
        del supplied['open_gap']
        self.assertIn('opening', self.offline_score(raw, False))

    def test_news_only_wait_and_model_integrity(self):
        self.publish(fixture('R2'))
        raw = read(self.offline / 'example_news.json')
        self.assertNotIn('opening', raw)
        result = self.offline_score(raw)
        self.assertEqual(result['rule']['open_wait'], 30)
        self.assertAlmostEqual(result['events'][0]['candidates'][0]['utility'], .011404778634278117)
        with (self.offline / 'model.json').open('ab') as fp:
            fp.write(b'\n')
        self.offline_score(raw, False)

    def test_invalid_model_is_rejected_before_publication(self):
        for override in ({'weights': []}, {'private_data': 'hidden'}, {'threshold': float('inf')},
                         {'purpose': 'live'}, {'family': 'R3'}):
            with self.assertRaises(ValueError):
                self.publish({**fixture('R1'), **override})
            self.assertFalse(self.public.exists())
            self.assertFalse(self.archive.exists())


if __name__ == '__main__':
    unittest.main()
