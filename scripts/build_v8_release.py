"""Publish one V8 clock model or rebuild its deterministic offline research ZIP."""
from __future__ import annotations

import argparse
import ast
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[1]
if __name__ == '__main__':
    sys.path[:0] = [str(ROOT), str(ROOT / 'src')]

from ashare_event.common import digest, parse_time, read_json
from ashare_event.v4_factors import DESCRIPTIONS, GROUPS
from scripts import build_v4_release as v4
from scripts.build_v6_release import _finite, _json, _publish, _unique


MODEL, NEXT = ROOT / 'models/v8', ROOT / 'models/v8-next'
CUTOFF, NEXT_CUTOFF = '2026-06-22T00:00:00+08:00', '2026-12-19T00:00:00+08:00'
CLOCK = {'morning_release': '工作日原文发布于 09:30 至 11:30 前',
         'lunch_release': '工作日原文发布于 11:30 至 13:00 前',
         'afternoon_release': '工作日原文发布于 13:00 至 15:00 前'}
RULE = dict(read_json(v4.MODEL / 'model.json')['rule'], open_wait=0, entry_minutes=5)
RULE.pop('id')
RULE['id'] = digest(RULE)[:12]


def _check(m, names):
    """Only aggregate fit metadata and numeric parameters may leave the run directory."""
    fields = set('features mean scale weights intercept alpha constant_in_train support fit_pairs fit_hash '
                 'last_outcome thresholds threshold selection_quantile fit_events intraday_pairs family '
                 'cutoff rule purpose'.split())
    if (not isinstance(m, dict) or set(m) != fields or m['family'] != 'clock'
            or m['purpose'] != 'historical_research_only' or m['rule'] != RULE
            or m['alpha'] != 10 or m['selection_quantile'] != .75):
        raise ValueError('Expected V8 clock research model with observation + 5 min rule')
    if (m['cutoff'] not in (CUTOFF, NEXT_CUTOFF) or not isinstance(m['last_outcome'], str)
            or parse_time(m['last_outcome']) >= parse_time(m['cutoff'])
            or not isinstance(m['fit_hash'], str) or not re.fullmatch('[0-9a-f]{64}', m['fit_hash'])
            or any(type(m[k]) is not int or not 0 < m[k] <= m['fit_pairs']
                   for k in ('fit_pairs', 'fit_events', 'intraday_pairs'))):
        raise ValueError('Unexpected cutoff, counts or immature labels')
    keys, support = m['features'], m['support']
    if (not isinstance(support, dict) or not set(CLOCK) <= set(support) <= set(names)
            or any(type(n) is not int or not 0 <= n <= m['fit_pairs'] for n in support.values())
            or not isinstance(keys, list) or not keys or any(not isinstance(k, str) for k in keys)
            or len(set(keys)) != len(keys) or set(keys) != {k for k, n in support.items() if n >= 8}
            or not isinstance(m['constant_in_train'], list) or any(k not in keys for k in m['constant_in_train'])):
        raise ValueError('Unexpected features or training support')
    levels = m['thresholds']
    for k in ('mean', 'weights', 'scale'):
        if not isinstance(m[k], list) or len(m[k]) != len(keys) or not all(map(_finite, m[k])):
            raise ValueError('Invalid coefficient vector ' + k)
    if (min(m['scale']) <= 0 or not _finite(m['intercept']) or not _finite(m['threshold'])
            or not isinstance(levels, dict) or set(levels) != {'0.5', '0.75', '0.9'}
            or not all(map(_finite, levels.values())) or levels['0.75'] != m['threshold']
            or not levels['0.5'] <= m['threshold'] <= levels['0.9']):
        raise ValueError('Invalid ridge scale, intercept or selection threshold')


def _functions(path, *names):
    source = path.read_text(encoding='utf-8')
    found = {node.name: ast.get_source_segment(source, node) for node in ast.parse(source).body
             if isinstance(node, ast.FunctionDef) and node.name in names}
    return '\n\n\n'.join(found[name] for name in names)


_INFERENCE = '''
def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'), object_pairs_hook=_unique)


def timing(row, cutoff=None):
    if not all(isinstance(row.get(k), str) and row[k] for k in ('published_at', 'modified_at', 'anchor')):
        raise ValueError('必须提供原始发布时间 published_at、最后修订时间 modified_at 和观测时间 anchor。')
    pub = parse_time(row['published_at'])
    at = validate_anchor({'prior_status': 'unseen', **row}, row)
    if (row.get('historical_text_safe', True) is not True or at > datetime.now(CHINA)
            or pub != parse_time(row.get('source_published_at', row['published_at']))
            or not '09:30:00' <= pub.strftime('%H:%M:%S') <= '14:50:00'
            or pub.weekday() >= 5 or cutoff and pub < parse_time(cutoff)):
        raise ValueError('无法核实历史可见性，或当前事件超出盘中评分时间范围。')
    return pub, at


def from_news(payload, model):
    from ashare_event.news import normalize, whitelisted
    from ashare_event.v4_data import map_event
    from ashare_event.v4_factors import v4_features
    from ashare_event.v4_news import SnapshotIndex, _Recent
    if (HERE / 'src').is_dir():
        from ashare_event.v8_mapping import map_intraday
    else:
        from scripts.v8_mapping import map_intraday

    data = (HERE / 'scoring_config.json').read_bytes()
    if hashlib.sha256(data).hexdigest() != PROFILE_SHA256:
        raise ValueError('因子配置校验失败。')
    profile = json.loads(data)
    if (not payload.get('issuers') or not isinstance(payload['news'], list) or len(payload['news']) != 1
            or any(not isinstance(payload.get(k), list) for k in ('history', 'daily'))):
        raise ValueError('请提供单条新闻、证券快照及显式的 history 和 daily 列表。')
    row = payload['news'][0]
    pub, _ = timing(row, model['cutoff'])
    edges = payload.get('relations', profile['relations'])
    if any(parse_time(r['known_from']) > pub for rows in (payload['issuers'], edges) for r in rows):
        raise ValueError('证券快照或关系晚于发布时间。')
    base, pool = profile['base'], SnapshotIndex(payload['issuers'])
    ids, hashes = set(), set()

    def article(item):
        e = normalize(dict(id=item['id'], ctime=item['published_at'], modified_time=item['modified_at'],
                           title=item['title'], content=item['content']), base)
        if not e['content'] or e['id'] in ids or e['content_hash'] in hashes:
            raise ValueError('新闻正文为空，或编号、正文重复。')
        ids.add(e['id'])
        hashes.add(e['content_hash'])
        return dict(e, issuer_matches=pool.matches(e))

    history, recent = defaultdict(list), _Recent()
    for item in sorted(payload['history'], key=lambda x: (parse_time(x['anchor']), str(x['id']))):
        _, seen = timing(item)
        if seen >= pub:
            raise ValueError('历史新闻须在当前原文发布前已观测到。')
        past = article(item)
        # Similarity expires by observation time. Issuer counts expire by publication time.
        recent.observe(dict(past, published_at=seen.isoformat()))
        for issuer in past['issuer_matches']:
            history[issuer['code']].append(past)
    e = article(row)
    group, similarity = recent.observe(e)
    if group != e['id']:
        raise ValueError('新闻与已提供的历史近似重复。')
    e.update(novelty_similarity=round(similarity, 8),
             whitelist_eligible=whitelisted(e['title'] + ' ' + e['content'], base))
    args = e, base, profile['features'], edges
    candidates = union(map_event(*args), map_intraday(*args))
    prices = defaultdict(list)
    for bar in payload['daily']:
        day = parse_time(bar['date']).date()
        if day >= pub.date():
            raise ValueError('日线须早于原文发布日。')
        if day >= (pub - timedelta(days=45)).date():
            prices[bar['code']].append(bar)
    for c in candidates:
        daily = sorted(prices[c['code']], key=lambda r: parse_time(r['date']))
        c['features'].update(v4_features(e, c, daily, history[c['code']]))
    return [dict(e, anchor=row['anchor'], candidates=candidates)]


def score(payload, include_features=False):
    model = load_model()
    raw = 'news' in payload
    if raw == ('events' in payload):
        raise ValueError('请在新闻和预计算因子两种输入中选择一种。')
    events = from_news(payload, model) if raw else payload['events']
    results, ids = [], set()
    for e in events:
        pub, at = timing(e, model['cutoff'])
        uid = str(e['id'])
        if uid in ids:
            raise ValueError('重复的事件编号。')
        ids.add(uid)
        assessed, codes = [], set()
        for c in e['candidates']:
            code, features = c['code'], c['features']
            if (not isinstance(code, str) or not code or code in codes or type(c['eligible']) is not bool
                    or not isinstance(features, dict) or parse_time(c.get('known_from', pub)) > pub):
                raise ValueError('证券代码、资格、时间或因子输入无效。')
            codes.add(code)
            session = clocks(e['published_at'])
            for key, value in session.items():
                if key in features and (type(features[key]) not in (int, float) or features[key] != value):
                    raise ValueError('时段因子与原始发布时间不一致。')
            values = {**features, **session}
            result = dict(code=code, name=c.get('name'), eligible=c['eligible'],
                          utility=predict(values, model), selected=False)
            for key in ('legacy', 'precision', 'evidence_type', 'match'):
                if key in c:
                    result[key] = c[key]
            if include_features:
                result['features'] = {k: values[k] for k in model['features']}
            assessed.append(result)
        assessed.sort(key=lambda c: (-c['utility'], c['code']))
        passing = [c for c in assessed if c['eligible'] and c['utility'] >= model['threshold']]
        for c in passing[:3]:
            c['selected'] = True
        earliest = at + timedelta(minutes=model['rule']['entry_minutes'])
        results.append(dict(id=uid, published_at=pub.isoformat(), modified_at=parse_time(e['modified_at']).isoformat(),
                            anchor=at.isoformat(), earliest_order_at=earliest.isoformat(), candidates=assessed))
    return dict(model=RELEASE, family=model['family'], purpose=model['purpose'], cutoff=model['cutoff'],
                evaluation_status='awaiting_new_holdout' if RELEASE.endswith('-next') else 'historical_replay',
                independently_tested=False, trading_enabled=False, rule=model['rule'], threshold=model['threshold'],
                history_scope='supplied_only' if raw else 'precomputed', events=results)
'''


def _scorer(name, model, config):
    header = f'''"""V8 research simulation. No feed or order routing."""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timedelta
import hashlib
import json
import math
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
RELEASE = {name!r}
MODEL_SHA256 = {sha256(model).hexdigest()!r}
PROFILE_SHA256 = {sha256(config).hexdigest()!r}
if (HERE / 'src').is_dir():
    sys.path.insert(0, str(HERE / 'src'))
else:
    sys.path[:0] = [str(HERE.parents[1]), str(HERE.parents[1] / 'src')]
from ashare_event.common import CHINA, parse_time'''
    base = v4.MODEL / 'score.py'
    source = '\n\n\n'.join([header, _functions(ROOT / 'scripts/build_v6_release.py', '_unique'),
                           _functions(base, 'load_model', 'predict'),
                           _functions(ROOT / 'scripts/v8_data.py', 'validate_anchor', 'union'),
                           _functions(ROOT / 'scripts/v8_training.py', 'clocks'), _INFERENCE.strip(),
                           _functions(base, 'main').replace('V4', 'V8'),
                           "if __name__ == '__main__':\n    main()\n"])
    compile(source, 'score.py', 'exec')
    return source.encode('utf-8')


def _examples(files):
    """Round-trip a fictitious noon report in a standard-library-only process."""
    demo = read_json(v4.MODEL / 'example_news.json')
    item = dict(demo['news'][0], published_at='2026-12-22T12:25:00+08:00',
                modified_at='2026-12-22T12:26:00+08:00', anchor='2026-12-22T13:30:00+08:00')
    files['example_news.json'] = _json(dict(issuers=demo['issuers'], news=[item], daily=[], history=[]))
    with TemporaryDirectory() as tmp:
        stage = Path(tmp)
        for name, data in files.items():
            (stage / name).parent.mkdir(parents=True, exist_ok=True)
            (stage / name).write_bytes(data)

        def run(kind):
            out = kind + '.json'
            subprocess.run([sys.executable, '-B', '-I', '-S', 'score.py', 'example_' + kind + '.json',
                            '--features', '--output', out], cwd=stage, check=True)
            return read_json(stage / out)['events']

        parsed = run('news')
        event, = parsed
        row, = event['candidates']
        candidate = {k: v for k, v in row.items() if k not in ('utility', 'selected')}
        vector = {k: event[k] for k in ('id', 'published_at', 'modified_at', 'anchor')}
        files['example_features.json'] = _json({'events': [dict(vector, candidates=[candidate])]})
        (stage / 'example_features.json').write_bytes(files['example_features.json'])
        if run('features') != parsed:
            raise ValueError('News and precomputed scoring disagree')
        return row['utility']


def _guide(name, m, utility):
    final = name.endswith('-next')
    note = ('追加重训版使用了第二段复核期内已结清的标签，尚未独立检验。此前回放成绩不能归给本版。'
            if final else '历史回放版用于第二段复核。市场日期与此前研究重叠，不能视为独立的未来检验。')
    return f'''# 策略 A V8 盘中新闻模拟评分

{note}

仅作离线模拟，不联网、不上传新闻或收益、不下单。程序只输出候选排序，不模拟成交或账户持仓。训练截止时间为 {m['cutoff']}（不含），共 {m['fit_events']:,} 个事件、{m['fit_pairs']:,} 个组合，含 {m['intraday_pairs']:,} 个新增盘中组合。模型使用 {len(m['features'])} 个因子。

## 本地验证

解压 `{name}.zip` 并进入 `{name}` 目录。只需 Python 3.9 及以上版本的标准库。

```sh
python -I -S score.py
python -I -S score.py example_news.json --features
python -I -S score.py example_features.json --output result.json
```

两种输入对同一虚构新闻的 `utility` 均约为 {utility:.9f}。输出文件名须未被占用。

## 时间和输入

- 两种模式均使用北京时间。时段因子取原始发布时间 `published_at`。观测时间 `anchor` 指这篇稿件可见的采样截止时刻，不代表经核实的送达时间。示例在午间 12:25 发布，12:26 修订，13:30 观测，仍按午间评分。模拟下单时间下界 `earliest_order_at` 为 13:35，实际还受交易日历和完整区间等约束。
- 当前稿件须在模型截止后发布。原始发布时间限周一至周五 09:30 至 14:50，程序不核验节假日。最后修订时间 `modified_at` 须介于发布和观测之间，距发布至多 5 分钟。观测不得晚于本机当前时间，须在同日且距发布至多 90 分钟。
- `example_features.json` 可一次提供多个事件。每只股票的 `eligible` 是已核验的布尔资格。按 `feature_names.json` 提供全部有限数值，时段因子可省略，填写时必须和发布时间一致。程序无法查证预计算因子是否使用未来信息，需自行核实其来源和可见时间。
- `example_news.json` 每次只评一篇。请提供截至发布时的完整证券简称快照 `issuers`，按 `known_from` 整批替换。`relations` 可替换内置的带日期关系。候选合并原资格和盘中直接证据资格，同股只计一次。输出 `legacy` 和 `precision` 标记两种来源。
- 必须显式提供 `history` 和 `daily`。前者填此前 30 天同批已保留的新闻，格式同当前稿件，每篇的观测时间必须严格早于当前发布时间。后者填发布日前 45 个自然日内不复权日线，字段为 `code`、`date`、`amount`（元）、`volume`（股）、`adjustflag`（3）和 `tradestatus`（正常为 1）。当日和未来日线会报错。
- 空列表只表示未提供记录。新闻模式的 `history_scope` 为 `supplied_only`，无法还原旧档案排重、同页筛选及遗漏的历史。输入不完整会影响新颖度、同股新闻及回购金额相对成交额等因子，不能据此复现完整回放。

模型按训练均值和尺度标准化，再用岭回归估计含亏损惩罚的效用分。它只用于排序。每个事件中通过资格和分数门槛的前三只标为 `selected`，同分按代码排序。`trading_enabled` 始终为 false。

`SHA256SUMS.txt` 列出包内文件校验值。可在项目根目录运行 `python -I -S scripts/build_v8_release.py {name}.zip --directory models/{name[len('strategy-a-'):]}` 重建。直接使用源码目录的新闻模式需安装项目依赖。
'''.encode('utf-8')


def _entries(source):
    raw = json.loads(source.read_bytes(), object_pairs_hook=_unique)
    model = raw['clock'] if isinstance(raw, dict) and 'clock' in raw else raw
    profile = read_json(v4.MODEL / 'scoring_config.json')
    names = {**profile['features']['factors'], **{k: v for k, v in DESCRIPTIONS.items()
                                                 if k not in GROUPS['market']}, **CLOCK}
    _check(model, names)
    name = 'strategy-a-v8-next' if model['cutoff'] == NEXT_CUTOFF else 'strategy-a-v8'
    data, config = _json(model), _json(profile)
    files = {'model.json': data, 'score.py': _scorer(name, data, config), 'scoring_config.json': config,
             'feature_names.json': _json({k: names[k] for k in model['features']}),
             'src/ashare_event/__init__.py': b''}
    for module in (*v4.DEFINITIONS, 'v4_factors'):
        files['src/ashare_event/' + module + '.py'] = v4.subset(module).encode('utf-8')
    files['src/ashare_event/v8_mapping.py'] = (ROOT / 'scripts/v8_mapping.py').read_text(encoding='utf-8').encode()
    files['README.md'] = _guide(name, model, _examples(files))
    return name, files


def build(destination, model=None, directory=None):
    destination = Path(destination)
    if destination.exists():
        raise FileExistsError(destination)
    source = Path(model) if model else Path(directory or MODEL) / 'model.json'
    name, files = _entries(source)
    target = NEXT if name.endswith('-next') else MODEL
    directory = Path(directory or target)
    if directory.resolve() in (MODEL.resolve(), NEXT.resolve()) and directory.resolve() != target.resolve():
        raise ValueError('Historical and refitted models require separate directories')
    if model:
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
    parser.add_argument('--model', type=Path, help='Publish clock from repeat/models.json or next_models.json.')
    parser.add_argument('--directory', type=Path, help='Public directory (models/v8 or models/v8-next).')
    args = parser.parse_args()
    print(build(args.output, args.model, args.directory))
