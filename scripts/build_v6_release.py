"""Build the standalone research scorer from reviewed V6 coefficients and public sources."""
from __future__ import annotations

import argparse
import ast
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo


ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / 'models/v6'
NEXT = ROOT / 'models/v6-next'
if __name__ == '__main__':
    sys.path[:0] = [str(ROOT), str(ROOT / 'src')]

from ashare_event.common import digest, parse_time, read_json
from ashare_event.v4_factors import DESCRIPTIONS as V4_NAMES, GROUPS
from scripts import build_v4_release as v4
from scripts.v6_factors import DESCRIPTIONS as V6_NAMES


def _json(value):
    return (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n').encode('utf-8')


def _unique(pairs):
    # The original file is distributed byte-for-byte. Never hide extra data behind duplicate keys.
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError('Duplicate model key')
    return result


def _finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def _check(model, names):
    """Allow only the research schema, including the nested fit and risk metadata."""
    if not isinstance(model, dict) or model.get('family') not in ('R1', 'R2', 'R3'):
        raise ValueError('Expected a V6 research model')
    risk = model['family'] == 'R3'
    fields = set('features mean scale weights intercept alpha constant_in_train support fit_pairs fit_hash '
                 'last_outcome threshold selection_quantile family cutoff purpose fit_events rule'.split())
    fields.update(('risk', 'nonfills_omitted', 'severe_examples', 'severe_cost') if risk else ('thresholds',))
    if model.get('evaluation_status') == 'awaiting_new_holdout':
        fields.add('evaluation_status')
    if set(model) != fields or model['purpose'] != 'historical_research_only':
        raise ValueError('Unexpected metadata or non-research model')
    rule = read_json(v4.MODEL / 'model.json')['rule']
    del rule['id']
    rule['open_wait'] = 0
    if model['rule'] != {**rule, 'id': digest(rule)[:12]}:
        raise ValueError('V6 requires the original 180-minute rule with zero opening wait')
    if model['family'] == 'R1':
        names = set(names) - set(GROUPS['market']) - set(V6_NAMES)
    keys = model['features']
    if (not isinstance(keys, list) or not keys or not all(isinstance(k, str) and k in names for k in keys)
            or len(set(keys)) != len(keys)):
        raise ValueError('Unsupported or duplicate features')

    def vector(values):
        return isinstance(values, list) and len(values) == len(keys) and all(map(_finite, values))

    def count(n):
        return type(n) is int and n >= 0

    if (not all(vector(model[k]) for k in ('mean', 'scale', 'weights')) or min(model['scale']) <= 0
            or not all(_finite(model[k]) for k in ('intercept', 'threshold', 'alpha')) or model['alpha'] <= 0
            or model['selection_quantile'] != .75):
        raise ValueError('Invalid ridge coefficients, scale or threshold')
    support = model['support']
    if (not count(model['fit_events']) or not count(model['fit_pairs'])
            or not 0 < model['fit_events'] <= model['fit_pairs']
            or not isinstance(support, dict) or not set(keys) <= set(support) <= set(names)
            or not all(count(n) and n <= model['fit_pairs'] for n in support.values())
            or not isinstance(model['constant_in_train'], list)
            or any(k not in keys for k in model['constant_in_train'])
            or not isinstance(model['fit_hash'], str) or not re.fullmatch('[0-9a-f]{64}', model['fit_hash'])
            or not all(isinstance(model[k], str) for k in ('last_outcome', 'cutoff'))
            or parse_time(model['last_outcome']) >= parse_time(model['cutoff'])):
        raise ValueError('Inconsistent or forward-looking fitting metadata')
    if risk:
        head = model['risk']
        if (not isinstance(head, dict) or set(head) != {'weights', 'intercept', 'alpha', 'steps'}
                or not vector(head['weights']) or not _finite(head['intercept']) or not count(head['steps'])
                or not _finite(head['alpha']) or head['alpha'] <= 0 or model['severe_cost'] != .05
                or not count(model['nonfills_omitted']) or not count(model['severe_examples'])
                or not 0 < model['severe_examples'] < model['fit_pairs']):
            raise ValueError('Invalid severe-loss regression')
    else:
        levels = model['thresholds']
        if (not isinstance(levels, dict) or set(levels) != {'0.5', '0.75', '0.9'}
                or not all(map(_finite, levels.values())) or levels['0.75'] != model['threshold']):
            raise ValueError('Invalid ridge thresholds')


_INFERENCE = '''
def predict(features, model):
    z = []
    for k, center, scale in zip(model['features'], model['mean'], model['scale']):
        v = features.get(k)
        if type(v) not in (int, float) or not math.isfinite(v):
            raise ValueError('缺少有限数值因子 ' + k)
        z.append((v - center) / scale)

    def linear(head):
        value = head['intercept'] + math.fsum(a * b for a, b in zip(z, head['weights']))
        if not math.isfinite(value):
            raise ValueError('无效评分')
        return value

    net = linear(model)
    if 'risk' not in model:
        return net, None
    odds = max(-40., min(40., linear(model['risk'])))
    probability = 1. / (1. + math.exp(-odds))
    return net - model['severe_cost'] * probability, probability


def from_news(payload):
    src = HERE / 'src'
    if src.is_dir():
        sys.path.insert(0, str(src))
        from ashare_event.v6_factors import v6_features
    else:
        root = HERE.parents[1]
        sys.path[:0] = [str(root), str(root / 'src')]
        from scripts.v6_factors import v6_features
    from ashare_event.common import parse_time
    from ashare_event.v4_data import map_event
    from ashare_event.v4_factors import v4_features
    from ashare_event.v4_news import prepare_rows

    data = (HERE / 'scoring_config.json').read_bytes()
    if hashlib.sha256(data).hexdigest() != PROFILE_SHA256:
        raise ValueError('因子配置校验失败。')
    profile = json.loads(data)
    if not payload.get('issuers') or not payload.get('news'):
        raise ValueError('需要提供证券名称快照和新闻。')
    items = []
    for row in payload['news']:
        if not row.get('modified_at'):
            raise ValueError('请提供可核验的最后修改时间 modified_at。')
        items.append({'id': str(row['id']), 'ctime': row['published_at'], 'modified_time': row['modified_at'],
                      'title': row['title'], 'content': row['content']})
    times = [parse_time(r['ctime']) for r in items]
    base = {**profile['base'], 'start': min(times).isoformat(), 'end': max(times).isoformat()}
    excluded = []
    news = prepare_rows(items, payload['issuers'], base, profile['cycle'], audit=excluded)
    daily, history = defaultdict(list), defaultdict(list)
    for r in payload.get('daily', []):
        daily[r['code']].append(r)
    for prices in daily.values():
        prices.sort(key=lambda r: parse_time(r['date']))
    outputs = []
    for article in news:
        when = parse_time(article['published_at'])
        mapped = map_event(article, base, profile['features'], payload.get('relations', profile['relations']))
        candidates = [c for c in mapped if c['eligible']]
        for c in candidates:
            code = c['code']
            prices = [r for r in daily[code] if (when - timedelta(days=45)).date() <=
                      parse_time(r['date']).date() < when.date()]
            previous = [p for p in history[code] if
                        when - timedelta(days=30) <= parse_time(p['published_at']) < when
                        and parse_time(p['modified_at']) < when]
            c['features'].update(v4_features(article, c, prices, previous))
            c['features'].update(v6_features(article, c, previous))
        outputs.append({'id': article['id'], 'candidates': candidates})
        for issuer in article['issuer_matches']:
            history[issuer['code']].append(article)
    return outputs, excluded


def score(payload, include_features=False):
    model = load_model()
    if ('news' in payload) == ('events' in payload):
        raise ValueError('请在新闻和预计算因子两种输入中选择一种。')
    events, excluded = from_news(payload) if 'news' in payload else (payload['events'], [])
    results = []
    for event in events:
        assessed = []
        for c in event['candidates']:
            if type(c['eligible']) is not bool or not isinstance(c['features'], dict):
                raise ValueError('eligible 须为布尔值，features 须为因子字典。')
            value, probability = predict(c['features'], model)
            row = dict(code=c['code'], name=c.get('name'), eligible=c['eligible'], utility=value,
                       estimated_severe_probability=probability, selected=False)
            if include_features:
                row['features'] = {k: c['features'][k] for k in model['features']}
            assessed.append(row)
        assessed.sort(key=lambda r: (-r['utility'], r['code']))
        passing = [r for r in assessed if r['eligible'] and r['utility'] >= model['threshold']]
        for row in passing[:3]:
            row['selected'] = True
        results.append({'id': str(event['id']), 'candidates': assessed})
    return {'model': RELEASE, 'family': model['family'], 'purpose': model['purpose'],
            'cutoff': model['cutoff'], 'independently_tested': False,
            'evaluation_status': model.get('evaluation_status', 'historical_replay'),
            'trading_enabled': False, 'rule': model['rule'], 'threshold': model['threshold'],
            'events': results, 'excluded': excluded}
'''


def _scorer(name, model_data, config):
    original = (v4.MODEL / 'score.py').read_text(encoding='utf-8')
    methods = {node.name: ast.get_source_segment(original, node) for node in ast.parse(original).body
               if isinstance(node, ast.FunctionDef) and node.name in ('read', 'load_model', 'main')}
    header = f'''"""V6 offline historical research. No market feed or brokerage connection."""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import timedelta
import hashlib
import json
import math
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
RELEASE = {name!r}
MODEL_SHA256 = {sha256(model_data).hexdigest()!r}
PROFILE_SHA256 = {sha256(config).hexdigest()!r}'''
    source = '\n\n\n'.join([header, methods['read'], methods['load_model'], _INFERENCE.strip(),
                             methods['main'].replace('V4', 'V6'), "if __name__ == '__main__':\n    main()\n"])
    compile(source, 'score.py', 'exec')
    return source.encode('utf-8')


def _guide(name, model, example):
    if 'evaluation_status' in model:
        version = '追加重训版'
        note = '本版已纳入后续成熟标签，尚未独立检验。请勿将此前的回放成绩归给本版。'
    else:
        version = '历史回放版'
        note = '补充样本来自已观察过的市场时期，仅用于历史回放，不能视为独立时间外检验。'
    if 'risk' in model:
        formula = ('R3 仅用已成交并结清的样本拟合。第一组系数估计正收益封顶为 10% 的已投入资金净收益率，'
                   '第二组通过逻辑回归估计亏损至少 5% 的概率 `estimated_severe_probability`。'
                   '效用分等于第一项估计值减去该概率乘以 0.05。')
    else:
        formula = ('岭回归直接估计包含亏损惩罚的效用分。此方案未单独估计重亏概率，'
                   '`estimated_severe_probability` 为 null。')
    return f'''# 策略 A V6 {version}

{note}

方案 {model['family']} 使用 {len(model['features'])} 个因子，训练截止时间为 {model['cutoff']}（不含），共 {model['fit_events']:,} 个事件、{model['fit_pairs']:,} 个组合。仅供历史研究，`trading_enabled` 始终为 false。工具不联网、不下单，也不模拟成交和账户持仓。

## 快速验证

解压 `{name}.zip`，进入 `{name}` 目录。独立包只需 Python 3.8 及以上版本的标准库。

```sh
python score.py
python score.py example_news.json --features
python score.py example_features.json --output result.json
```

两种输入对同一虚构示例的 `utility` 均约为 {example['utility']:.9f}。新闻模式还会列出因修改过晚被排除的第二条新闻。输出文件须使用新名称。

## 输入约定

- `example_features.json` 演示直接评分。`eligible` 是资格核验结果，须填布尔值。按 `feature_names.json` 提供全部有限数值。请自行核对预计算数据的观测时间。
- `example_news.json` 演示原文评分。`news` 提供编号、标题、正文、首次发布时间和可核验的最后修改时间，默认北京时间。发布后超过五分钟修改的新闻会被排除。
- `issuers` 按生效日提供完整证券简称快照。`relations` 可替换内置的带日期关系，空列表仅做直接匹配。建议一并提供此前 30 个自然日的同批新闻，程序只使用输入中可见的历史，无法复原未提供的去重档案。
- `daily` 可提供发布日前 45 个自然日内的同股不复权日线。字段为 `code`、`date`、`volume`（股）、`amount`（元）、`tradestatus`（正常为 "1"）、`adjustflag`（不复权为 "3"）及 `pctChg`（涨 1% 填 1，也可提供 `close` 与 `preclose`）。当日及未来日线不参与计算。缺少有效交易日会影响 5 日成交额、动量或 10 日波动率等相关因子。

## 解读

输入因子按训练均值和标准差标准化。{formula}`utility` 供排序使用，不代表盈利概率。每条新闻在通过资格核验且达到门槛的候选中最多选三只，`selected` 仅为研究标记。历史模拟至少等待新闻发布后 180 个自然分钟，开盘无额外等待。

`SHA256SUMS.txt` 列出包内文件校验值。从完整项目源码根目录运行 `python scripts/build_v6_release.py {name}.zip --directory models/{name.split('strategy-a-')[1]}` 可重建独立包。直接在源码目录使用新闻模式需要先安装项目依赖。
'''.encode('utf-8')


def _examples(files):
    """Derive the vector example from the isolated parser and round-trip both interfaces."""
    with TemporaryDirectory() as tmp:
        stage = Path(tmp)
        for path, data in files.items():
            (stage / path).parent.mkdir(exist_ok=True, parents=True)
            (stage / path).write_bytes(data)

        def run(kind):
            filename = 'result-' + kind + '.json'
            subprocess.run([sys.executable, '-B', '-I', '-S', 'score.py', 'example_' + kind + '.json',
                            '--features', '--output', filename], cwd=stage, check=True)
            return read_json(stage / filename)['events']

        parsed = run('news')
        events = [{'id': e['id'], 'candidates': [{k: c[k] for k in ('code', 'name', 'eligible', 'features')}
                                                  for c in e['candidates']]} for e in parsed]
        files['example_features.json'] = _json({'events': events})
        (stage / 'example_features.json').write_bytes(files['example_features.json'])
        if run('features') != parsed:
            raise ValueError('Standalone scoring methods disagree')
        return parsed[0]['candidates'][0]


def _entries(model_path):
    data = model_path.read_bytes()
    model = json.loads(data, object_pairs_hook=_unique)
    profile = read_json(v4.MODEL / 'scoring_config.json')
    names = {**profile['features']['factors'], **V4_NAMES, **V6_NAMES}
    _check(model, names)
    name = 'strategy-a-v6-next' if 'evaluation_status' in model else 'strategy-a-v6'
    config = _json(profile)
    files = {'model.json': data, 'score.py': _scorer(name, data, config),
             'feature_names.json': _json({k: names[k] for k in model['features']}),
             'scoring_config.json': config, 'example_news.json': _json(read_json(v4.MODEL / 'example_news.json')),
             'src/ashare_event/__init__.py': b''}
    for module in (*v4.DEFINITIONS, 'v4_factors'):
        files['src/ashare_event/' + module + '.py'] = v4.subset(module).encode('utf-8')
    files['src/ashare_event/v6_factors.py'] = (ROOT / 'scripts/v6_factors.py').read_text(encoding='utf-8').encode()
    files['README.md'] = _guide(name, model, _examples(files))
    return name, files


def _publish(directory, files):
    public = {k: files[k] for k in v4.FILES}
    public['.gitattributes'] = b'* text eol=lf\nmodel.json -text whitespace=cr-at-eol\n'
    for name, data in public.items():
        path = directory / name
        if path.is_symlink() or path.exists() and path.read_bytes() != data:
            raise FileExistsError('Refusing to replace a different release file: ' + str(path))
    directory.mkdir(parents=True, exist_ok=True)
    for name, data in public.items():
        path = directory / name
        if not path.exists():
            with path.open('xb') as fp:
                fp.write(data)


def build(destination, model=None, directory=None):
    """Only an explicit reviewed model can populate a public directory."""
    destination = Path(destination)
    if destination.exists():
        raise FileExistsError(destination)
    source = Path(model) if model else Path(directory or MODEL) / 'model.json'
    name, files = _entries(source)
    target = NEXT if name == 'strategy-a-v6-next' else MODEL
    if model:
        directory = Path(directory) if directory else target
        if directory.resolve() in (MODEL.resolve(), NEXT.resolve()) and directory.resolve() != target.resolve():
            raise ValueError('Historical and refitted models require separate directories')
        _publish(directory, files)
    files['SHA256SUMS.txt'] = ''.join(f'{sha256(data).hexdigest()}  {path}\n'
                                      for path, data in sorted(files.items())).encode('utf-8')
    with ZipFile(destination, 'x') as archive:
        for path, data in sorted(files.items()):
            info = ZipInfo(name + '/' + path)
            info.create_system = 3
            archive.writestr(info, data, compress_type=ZIP_DEFLATED)
    return sha256(destination.read_bytes()).hexdigest()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--model', type=Path, help='Publish a reviewed V6 model and build its standalone ZIP.')
    parser.add_argument('--directory', type=Path, help='Public directory (models/v6 or models/v6-next).')
    args = parser.parse_args()
    print(build(args.output, args.model, args.directory))
