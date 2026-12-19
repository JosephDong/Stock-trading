import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from zipfile import ZipFile

from ashare_event.common import ROOT
from ashare_event.strategy_a_v2 import predict_candidate


def load_script(name, relative):
    spec = importlib.util.spec_from_file_location(name, ROOT/relative)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


score = load_script('release_score', 'models/v4/score.py')
builder = load_script('release_package', 'scripts/build_v4_release.py')


class ReleaseModel(unittest.TestCase):
    def test_standalone_matches_research(self):
        original = score.read(score.HERE/'example_features.json')
        model = score.load_model()
        self.assertEqual(len(model['features']), 29)
        self.assertEqual(set(model['features']), set(score.read(score.HERE/'feature_names.json')))
        candidate = original['events'][0]['candidates'][0]
        for key in model['features']:
            test = copy.deepcopy(candidate)
            test['features'][key] += .01
            self.assertAlmostEqual(score.predict(test['features'], model), predict_candidate(test,model), places=13)
        parsed = score.score(score.read(score.HERE/'example_news.json'),True)
        self.assertEqual(parsed['events'], score.score(original,True)['events'])
        self.assertEqual(parsed['excluded'][0]['reason'], 'late_revision')
        self.assertAlmostEqual(parsed['events'][0]['candidates'][0]['utility'], .011404778634278117)
        self.assertEqual(parsed['validation_action'], 'cash')
        self.assertFalse(parsed['trading_enabled'])

    def test_reject_incomplete_or_invalid_features(self):
        features = score.read(score.HERE/'example_features.json')['events'][0]['candidates'][0]['features']
        model = score.load_model()
        for v in [None, float('inf'),float('nan'),'1.0', True]:
            with self.assertRaises(ValueError):
                score.predict({**features,'novelty':v},model)
        with self.assertRaises(ValueError):
            score.predict({},model)

    def test_duplicate_and_future_history(self):
        payload = score.read(score.HERE/'example_news.json')
        expected = score.score(payload,True)['events']
        payload['daily'] = [{'code':'sz.000000','date':'2024-05-10','amount':1e9,'volume':100000},
                            {'code':'sz.000000','date':'2024-05-13','amount':1e10,'volume':100000}]
        payload['news'].append({**payload['news'][0],'id':'duplicate'})
        actual = score.score(payload, True)
        self.assertEqual(expected, actual['events'])
        self.assertIn('duplicate_content', [r['reason'] for r in actual['excluded']])

    def test_market_and_issuer_constraints(self):
        sample = score.read(score.HERE/'example_news.json')
        sample['issuers'][0]['known_from'] = '2024-05-11'
        self.assertEqual(score.score(sample)['events'][0]['candidates'], [])
        direct = score.read(score.HERE/'example_features.json')
        c = direct['events'][0]['candidates'][0]
        direct['events'][0]['candidates'] = [{**c,'code':str(i),'eligible':i!=0} for i in range(5)]
        result = score.score(direct)['events'][0]
        self.assertEqual([r['code'] for r in result['candidates'] if r['selected']],['1','2','3'])

    def test_artifact_works_without_external_libraries(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            package = root/'v4.zip'
            self.assertEqual(builder.build(package),builder.build(root/'copy.zip'))
            with ZipFile(package) as z:
                self.assertTrue(all(n.startswith('strategy-a-v4/') for n in z.namelist()))
                z.extractall(root)
            dest = root/'strategy-a-v4'
            for line in (dest/'SHA256SUMS.txt').read_text().splitlines():
                h, filename = line.split('  ')
                self.assertEqual(hashlib.sha256((dest/filename).read_bytes()).hexdigest(),h)
            for name in ('example_news.json','example_features.json'):
                subprocess.run([sys.executable,'-I','-S','score.py',name,'--features','--output','result-'+name],
                               cwd=dest,check=True)
                output = json.loads((dest/('result-'+name)).read_text(encoding='utf-8'))
                self.assertEqual(score.score(score.read(dest/name),True), output)
