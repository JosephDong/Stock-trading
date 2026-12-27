"""Publish the V9 lag research model or rebuild its deterministic offline ZIP."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from textwrap import indent
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[1]
if __name__ == '__main__':
    sys.path[:0] = [str(ROOT), str(ROOT / 'src')]

from ashare_event.common import read_json
from ashare_event.v4_factors import DESCRIPTIONS, GROUPS
from scripts import build_v4_release as v4, build_v8_release as v8
from scripts.build_v6_release import _json, _publish, _unique
from scripts.build_v8_release import CLOCK, CUTOFF, NEXT_CUTOFF, RULE, _functions

MODEL, NEXT = ROOT / 'models/v9', ROOT / 'models/v9-next'
ANCHORS = ('09:59:59', '11:30:00', '13:19:59', '14:50:00')
LAG = {'observed_intraday': '有盘中观测时刻为 1，训练中无该时刻的历史样本为 0',
       'observation_lag': '原文发布至盘中观测的间隔秒数除以 5400，训练中无观测时刻时为 0'}


def _check(model, names):
    """The aggregate schema and the execution rule are shared with V8."""
    if not isinstance(model, dict) or model.get('family') != 'lag':
        raise ValueError('Expected the V9 lag research model')
    v8._check(dict(model, family='clock'), names)
    if not set(LAG) <= set(model['features']):
        raise ValueError('Missing V9 observation features')
    # Support is the number of rows differing from the most frequent value.
    seen = model['intraday_pairs']
    if model['support']['observed_intraday'] != min(seen, model['fit_pairs'] - seen):
        raise ValueError('Inconsistent V8 and V9 intraday pair count')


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
            or at.time().isoformat() not in ANCHORS
            or pub.weekday() >= 5 or cutoff and pub < parse_time(cutoff)):
        raise ValueError('无法核实历史可见性，或发布与观测时刻不在 V9 盘中范围内。')
    return pub, at


def from_news(payload, model):
    from ashare_event.news import normalize, whitelisted
    from ashare_event.strategy_a_v2 import pair_features
    from ashare_event.v4_data import map_event
    from ashare_event.v4_factors import v4_features
    from ashare_event.v4_news import SnapshotIndex, _Recent
    from scripts.v8_mapping import map_intraday
    from scripts.v9_context import extended
    from scripts.v9_delivery import PriorDeliveries

__QUALIFY__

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
    ids, hashes, titles = set(), set(), set()

    def article(item):
        e = normalize(dict(id=item['id'], ctime=item['published_at'], modified_time=item['modified_at'],
                           title=item['title'], content=item['content']), base)
        if not e['content'] or e['id'] in ids or e['content_hash'] in hashes or e['title'] in titles:
            raise ValueError('新闻正文为空，或编号、正文、标题重复。')
        ids.add(e['id'])
        hashes.add(e['content_hash'])
        titles.add(e['title'])
        return dict(e, issuer_matches=pool.matches(e))

    history, recent, prior = defaultdict(list), _Recent(), PriorDeliveries()
    for item in sorted(payload['history'], key=lambda x: (parse_time(x['anchor']), parse_time(x['published_at']),
                                                         str(x['id']))):
        _, seen = timing(item)
        if seen >= pub:
            raise ValueError('历史新闻须在当前原文发布前已观测到。')
        past = article(item)
        # Use the observation clock for similarity and claim expiry, publication for issuer counts.
        recent.observe(dict(past, published_at=seen.isoformat()))
        for issuer in past['issuer_matches']:
            history[issuer['code']].append(past)
            _, claim = extended(past, issuer)
            if claim:
                prior.accept(past['id'], item['anchor'], claim)
    e = article(row)
    group, similarity = recent.observe(e)
    if group != e['id']:
        raise ValueError('新闻与已提供的历史近似重复。')
    e.update(novelty_similarity=round(similarity, 8),
             whitelist_eligible=whitelisted(e['title'] + ' ' + e['content'], base))
    candidates, _, _ = qualify(e, row['anchor'], (base, profile['features'], edges), prior)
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
        session = {**clocks(e['published_at']), **latency(e['published_at'], e['anchor'])}
        assessed, codes = [], set()
        for c in e['candidates']:
            code, features = c['code'], c['features']
            if (not isinstance(code, str) or not code or code in codes or type(c['eligible']) is not bool
                    or not isinstance(features, dict) or parse_time(c.get('known_from', pub)) > pub):
                raise ValueError('证券代码、资格、时间或因子输入无效。')
            codes.add(code)
            for key, value in session.items():
                if key in features and (type(features[key]) not in (int, float) or features[key] != value):
                    raise ValueError('时段或观测因子与原始发布时间、观测时间不一致。')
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
    header = f'''"""V9 research simulation. No feed or order routing."""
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
ANCHORS = {ANCHORS!r}
MODEL_SHA256 = {sha256(model).hexdigest()!r}
PROFILE_SHA256 = {sha256(config).hexdigest()!r}
if (HERE / 'src').is_dir():
    sys.path.insert(0, str(HERE / 'src'))
else:
    sys.path[:0] = [str(HERE.parents[1]), str(HERE.parents[1] / 'src')]
from ashare_event.common import CHINA, parse_time'''
    base = v4.MODEL / 'score.py'
    # Keep the research-only imports out of inference and load mapping only for raw news.
    selection = _functions(ROOT / 'scripts/v9_data.py', 'qualify')
    source = '\n\n\n'.join([header, _functions(ROOT / 'scripts/build_v6_release.py', '_unique'),
                           _functions(base, 'load_model', 'predict'),
                           _functions(ROOT / 'scripts/v8_data.py', 'validate_anchor', 'union'),
                           _functions(ROOT / 'scripts/v8_training.py', 'clocks'),
                           _functions(ROOT / 'scripts/v9_data.py', 'latency'),
                           _INFERENCE.strip().replace('__QUALIFY__', indent(selection, '    ')),
                           _functions(base, 'main').replace('V4', 'V9'),
                           "if __name__ == '__main__':\n    main()\n"])
    compile(source, 'score.py', 'exec')
    return source.encode('utf-8')


def _examples(files):
    """Require the contextual delivery example to round-trip in the unpacked ZIP."""
    issuer = dict(code='sz.000000', name='示例精工', known_from='2024-01-01')
    item = dict(id='demo-1', title='示例精工：披露产线运营情况',
                content='示例精工在机构调研中表示，现有厂房已启用。公司 M53电池已批量供货。',
                published_at='2026-12-22T12:25:00+08:00', modified_at='2026-12-22T12:26:00+08:00',
                anchor='2026-12-22T13:19:59+08:00')
    files['example_news.json'] = _json(dict(issuers=[issuer], news=[item], daily=[], history=[]))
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
        if row['match'] != 'attributed_context':
            raise ValueError('Contextual delivery qualification failed')
        candidate = {k: v for k, v in row.items() if k not in ('utility', 'selected')}
        vector = {k: event[k] for k in ('id', 'published_at', 'modified_at', 'anchor')}
        files['example_features.json'] = _json({'events': [dict(vector, candidates=[candidate])]})
        (stage / 'example_features.json').write_bytes(files['example_features.json'])
        if run('features') != parsed:
            raise ValueError('News and precomputed scoring disagree')
        return row['utility']


def _guide(name, m, utility):
    note = ('追加重训版使用了第二段复核期内已结清的标签，尚未独立检验。此前回放成绩不能归给本版。'
            if name.endswith('-next') else '历史回放版用于第二段复核。市场日期与此前研究重叠，不能视为独立的未来检验。')
    return f'''# 策略 A V9 盘中新闻模拟评分

{note}

本程序仅供离线研究，不联网、不上传数据、不下单。它输出候选排序，不模拟成交或持仓。训练截止时间为 {m['cutoff']}（不含），共 {m['fit_events']:,} 个事件、{m['fit_pairs']:,} 个组合，其中 V8 与 V9 合计纳入 {m['intraday_pairs']:,} 个盘中组合。模型使用 {len(m['features'])} 个因子。

## 本地验证

解压 `{name}.zip` 并进入 `{name}` 目录。只需 Python 3.9 及以上版本的标准库。

```sh
python -B -I -S score.py
python -B -I -S score.py example_news.json --features
python -B -I -S score.py example_features.json --output result.json
```

两种输入对同一虚构新闻的 `utility` 均约为 {utility:.9f}。输出文件名须未被占用。

## 时间和输入

- 两种模式均使用北京时间。当前新闻须在模型截止后发布。原始发布时间 `published_at` 限周一至周五 09:30 至 14:50，程序不核验节假日。最后修订时间 `modified_at` 须介于发布和观测之间，距发布至多 5 分钟。
- `anchor` 是同日采样截止时刻，限 {'、'.join(ANCHORS)}，不得晚于本机当前时间。采样时间不能证明稿件实际送达时间。发布至观测的间隔须在 0 至 90 分钟内，含两端。
- 时段因子按原始发布时间计算。示例在午间 12:25 发布，12:26 修订，13:19:59 观测，仍属午间。`observed_intraday` 为 1，`observation_lag` 为 3299 / 5400。无观测记录的旧训练样本两项均为 0。模拟下单时间下界 `earliest_order_at` 为观测后 5 分钟，示例为 13:24:59。实际还受交易日历和完整区间等约束。
- `example_features.json` 可一次提供多个事件。每只股票的 `eligible` 是已核验的布尔资格。按 `feature_names.json` 提供全部有限数值，三个时段和两个观测因子可省略，填写时须与时间一致。程序无法查证预计算因子的可见时间或复核其选股、排重过程。
- `example_news.json` 每次只评一篇。请提供截至发布时的完整证券简称快照 `issuers`，按 `known_from` 整批替换。`relations` 可替换内置的带日期关系。候选合并原资格 `legacy`、盘中直接证据 `precision` 及可归属的交付声明，同股只计一次。虚构示例在公司表态后的下一句提及供货，`match` 为 `attributed_context`。文本归属不代表已独立核实交付。
- 必须显式提供 `history` 和 `daily`。前者填此前 30 天同批已保留的新闻，格式同当前稿件，观测时间必须严格早于当前发布时间。后者填发布日前 45 个自然日内不复权日线，字段为 `code`、`date`、`amount`（元）、`volume`（股）、`adjustflag`（3）和 `tradestatus`（正常为 1）。当日和未来日线会报错。
- 空列表表示未提供记录。新闻模式的 `history_scope` 为 `supplied_only`。程序仅在已提供的历史范围内检查相似稿和 72 小时内同股、同产品、同类交付的重复声明。单篇输入无法完整复刻旧档案排重、同页筛选和跨稿去重。遗漏历史还会影响新颖度、同股新闻及回购金额相对成交额等因子。

模型按训练均值和尺度标准化，再用岭回归估计含亏损惩罚的效用分，仅用于排序。每个事件中通过资格和分数门槛的前三只标为 `selected`，同分按代码排序。`trading_enabled` 始终为 false。

`SHA256SUMS.txt` 列出包内文件校验值。在项目根目录运行 `python -B -I -S scripts/build_v9_release.py {name}.zip --directory models/{name[len('strategy-a-'):]}` 可重建压缩包。直接使用源码目录的新闻模式需安装项目依赖。
'''.encode('utf-8')


def _entries(source):
    raw = json.loads(source.read_bytes(), object_pairs_hook=_unique)
    model = raw['lag'] if isinstance(raw, dict) and 'lag' in raw else raw
    profile = read_json(v4.MODEL / 'scoring_config.json')
    names = {**profile['features']['factors'], **{k: v for k, v in DESCRIPTIONS.items()
                                                 if k not in GROUPS['market']}, **CLOCK, **LAG}
    _check(model, names)
    name = 'strategy-a-v9-next' if model['cutoff'] == NEXT_CUTOFF else 'strategy-a-v9'
    data, config = _json(model), _json(profile)
    files = {'model.json': data, 'score.py': _scorer(name, data, config), 'scoring_config.json': config,
             'feature_names.json': _json({k: names[k] for k in model['features']}),
             'src/ashare_event/__init__.py': b'', 'src/scripts/__init__.py': b''}
    for module in (*v4.DEFINITIONS, 'v4_factors'):
        files['src/ashare_event/' + module + '.py'] = v4.subset(module).encode('utf-8')
    for module in ('v8_mapping', 'v9_context', 'v9_delivery'):
        path = 'scripts/' + module + '.py'
        files['src/' + path] = (ROOT / path).read_text(encoding='utf-8').encode('utf-8')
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
    parser.add_argument('--model', type=Path, help='Publish lag from runs/20261227-v9/repeat/models.json or next_models.json.')
    parser.add_argument('--directory', type=Path, help='Public directory (models/v9 or models/v9-next).')
    args = parser.parse_args()
    print(build(args.output, args.model, args.directory))
