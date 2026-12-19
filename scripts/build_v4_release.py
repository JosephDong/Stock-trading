"""Build the standalone predictor from reviewed, standard-library-only training functions."""
import argparse
import ast
import hashlib
from pathlib import Path
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED


ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / 'models/v4'
FILES = ('README.md', 'score.py', 'model.json', 'scoring_config.json', 'feature_names.json',
         'example_features.json', 'example_news.json')

# Explicit definitions prevent the release from bundling acquisition, account or training code.
DEFINITIONS = {
    'common': ('import json, hashlib\nfrom datetime import datetime, timedelta, timezone',
               'CHINA parse_time digest'),
    'news': ('import html, re\nfrom datetime import timedelta\nfrom .common import parse_time, digest',
             'clean_text classify whitelisted normalize'),
    'cycle_selection': ('from .common import parse_time', 'split_of'),
    'v4_news': ('import re, unicodedata\nfrom bisect import bisect_right\n'
                'from collections import Counter, defaultdict, deque\nfrom datetime import timedelta\n'
                'from .common import parse_time\nfrom .cycle_selection import split_of\n'
                'from .news import normalize, whitelisted',
                'WINDOW SnapshotIndex _exposure _key _grams _facts _Recent prepare_rows'),
    'strategy_a_v2': ('import re\nfrom .common import parse_time', 'any_term disclosure_features pair_features'),
    'v4_data': ('import re\nfrom .common import parse_time\nfrom .strategy_a_v2 import pair_features', 'map_event'),
}


def subset(name):
    path = ROOT / 'src/ashare_event' / (name + '.py')
    text = path.read_text(encoding='utf-8')
    if name == 'v4_factors':
        return text
    imports, definitions = DEFINITIONS[name]
    wanted = definitions.split()
    lines = text.splitlines()
    found = {}
    for node in ast.parse(text).body:
        if isinstance(node, (ast.ClassDef, ast.FunctionDef)):
            key = node.name
        elif isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            key = node.targets[0].id
        else:
            continue
        if key in wanted:
            found[key] = '\n'.join(lines[node.lineno-1:node.end_lineno])
    return '\n\n'.join(['from __future__ import annotations', imports] + [found[k] for k in wanted])+'\n'


def build(destination):
    entries = {k: (MODEL/k).read_bytes() for k in FILES}
    entries['src/ashare_event/__init__.py'] = b''
    for name in (*DEFINITIONS, 'v4_factors'):
        source = subset(name)
        compile(source, name, 'exec')
        entries['src/ashare_event/'+name+'.py'] = source.encode('utf-8')
    entries['SHA256SUMS.txt'] = ''.join(hashlib.sha256(b).hexdigest()+'  '+k+'\n'
                                        for k,b in sorted(entries.items())).encode('utf-8')
    with ZipFile(destination,'x') as archive:
        for name, data in sorted(entries.items()):
            archive.writestr(ZipInfo('strategy-a-v4/'+name), data, compress_type=ZIP_DEFLATED)
    return hashlib.sha256(destination.read_bytes()).hexdigest()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    print(build(parser.parse_args().output))
