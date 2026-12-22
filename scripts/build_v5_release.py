"""Publish a standalone V5 scorer from one reviewed model and public source files."""
from __future__ import annotations

import argparse
import ast
from hashlib import sha256
import json
import math
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo


ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / 'models/v5'
if __name__ == '__main__':
    sys.path[:0] = [str(ROOT), str(ROOT / 'src')]

from ashare_event.v4_factors import DESCRIPTIONS as V4_NAMES
from scripts import build_v4_release as v4
from scripts.v5_open import DESCRIPTIONS as OPEN_NAMES


def _read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def _json(value):
    return (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n').encode('utf-8')


def _check(model, names):
    """Reject unrelated training metadata and malformed coefficient arrays."""
    reference = _read(v4.MODEL / 'model.json')
    rule = model['rule']
    if (set(model) - set(reference) - {'fit_events', 'cutoff', 'evaluation_status'}
            or ('evaluation_status' in model and model['evaluation_status'] != 'awaiting_new_holdout')
            or set(rule) - set(reference['rule']) - {'open_wait'}
            or model.get('purpose') != 'historical_research_only'):
        raise ValueError('Unexpected metadata or non-research model')
    keys = model['features']
    family = model['family']
    if (family not in ('R1', 'R2', 'R3') or rule['open_wait'] != (0 if family == 'R1' else 30)
            or family != 'R3' and set(keys).intersection(OPEN_NAMES)):
        raise ValueError('Unknown model family or inconsistent opening policy')
    if not keys or len(set(keys)) != len(keys) or set(keys) - set(names):
        raise ValueError('Unsupported or duplicate features')
    values = [model['threshold'], model['intercept']]
    for name in ('mean', 'scale', 'weights'):
        if len(model[name]) != len(keys):
            raise ValueError('Coefficient array length mismatch')
        values.extend(model[name])
    if (not all(type(v) in (int, float) and math.isfinite(v) for v in values)
            or min(model['scale']) <= 0):
        raise ValueError('Invalid coefficients or normalization scale')


# The V4 extractor, normalizer, predictor and CLI are reused verbatim, with
# a fresh checksum and V5-specific opening inputs and result metadata.
_SCORE = '''
def score(payload, include_features=False):
    model = load_model()
    if ('news' in payload) == ('events' in payload):
        raise ValueError('请在新闻和预计算因子两种输入中选择一种。')
    raw_news = 'news' in payload
    events, excluded = from_news(payload) if raw_news else (payload['events'], [])
    results = []
    for event in events:
        uid = str(event['id'])
        assessed = []
        for c in event['candidates']:
            if type(c['eligible']) is not bool:
                raise ValueError('eligible 必须为布尔值。')
            values, code = c['features'], c['code']
            if raw_news and OPEN_KEYS:
                supplied = payload.get('opening', {}).get(uid, {}).get(code, {})
                if not isinstance(supplied, dict) or any(k not in supplied for k in OPEN_KEYS):
                    raise ValueError(f'缺少新闻 {uid}、证券 {code} 的已完成开盘因子，请检查 opening。')
                values = {**values, **{k: supplied[k] for k in OPEN_KEYS}}
            value = predict(values, model)
            if 'open_missing' in OPEN_KEYS:
                if values['open_missing'] not in (0, 1) or (values['open_missing'] == 1 and
                        any(values[k] for k in OPEN_KEYS if k != 'open_missing')):
                    raise ValueError('开盘缺失标记或对应因子值不一致。')
            row = dict(code=code, name=c.get('name'), eligible=c['eligible'], utility=value, selected=False)
            if include_features:
                row['features'] = {k: values[k] for k in model['features']}
            assessed.append(row)
        assessed.sort(key=lambda r: (-r['utility'], r['code']))
        passing = [r for r in assessed if r['eligible'] and r['utility'] >= model['threshold']]
        for row in passing[:3]:
            row['selected'] = True
        results.append({'id': uid, 'candidates': assessed})
    return {'model': 'strategy-a-v5', 'family': model['family'], 'purpose': model['purpose'],
            'trading_enabled': False, 'rule': model['rule'], 'threshold': model['threshold'],
            'events': results, 'excluded': excluded}
'''


def _scorer(digest, opening):
    original = (v4.MODEL / 'score.py').read_text(encoding='utf-8')
    functions = {node.name: ast.get_source_segment(original, node)
                 for node in ast.parse(original).body if isinstance(node, ast.FunctionDef)}
    header = f'''"""Standalone V5 research scoring. No live market or broker connection."""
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
MODEL_SHA256 = {digest!r}
OPEN_KEYS = {tuple(opening)!r}'''
    source = '\n\n\n'.join([header, functions['read'], functions['load_model'], functions['predict'],
                             functions['from_news'], _SCORE.strip(), functions['main'].replace('V4', 'V5'),
                             "if __name__ == '__main__':\n    main()\n"])
    compile(source, 'score.py', 'exec')
    return source.encode('utf-8')


def _guide(model, opening, example):
    rule = model['rule']
    extra = ''
    if opening:
        fields = '、'.join('`' + k + '`' for k in opening)
        extra = f'''
## 补充开盘数据

在新闻模式下，按 `opening[新闻编号][证券代码]` 提供 {fields}。每个候选均需显式填写。向量模式直接把这些字段放入 `features`。程序拒绝缺项，无法代为核实手填因子的观测时间。

只用下单时刻已经结束的当日五分钟线，午休不计。例中周五晚间发布，假定下周一正常交易，10:00 下单时只用 09:30 至 10:00 的六根线。前收采用当日可见的前收参考价，价格统一用未复权数据，累计均价等于累计成交额除以股数。涨跌幅按小数填写。若行情缺失、停牌或属于除权等排除日，已纳入模型的价格因子均显式填 0，若模型含 `open_missing` 则填 1。详情见 `feature_names.json`。
'''
    return f'''# 策略 A V5 离线研究模型

本模型采用 {model['family']} 方案，按 {len(model['features'])} 个因子为新闻与股票的组合评分。工具只用于历史研究，不提供实时行情，不连接券商，`trading_enabled` 始终为 false。

## 快速验证

解压 `strategy-a-v5.zip`，进入 `strategy-a-v5` 文件夹。独立包只需 Python 3.8 或更新版本的标准库。

```sh
python score.py
python score.py example_news.json --features
python score.py example_features.json --output result.json
```

两种输入对同一虚构示例应得到约 {example['utility']:.9f} 的 `utility`。第二条新闻因修改过晚被排除。输出文件须使用新名称。

## 准备输入

- `example_features.json` 演示直接输入。`eligible` 为布尔值，表示公司身份与事件资格是否已核验通过。`features` 需给出 `feature_names.json` 所列全部有限数值。
- `example_news.json` 演示从原文计算。`news` 提供唯一编号、标题、正文、首次发布时间及可核验的最后修改时间，默认北京时间。发布后超过五分钟修改的新闻会被排除。
- `issuers` 按生效日提供完整证券名称快照。可用 `relations` 替换公开的带日期关系，传入空列表只做直接匹配。建议一并输入此前 30 个自然日的新闻，供去重及计算新颖性。
- `daily` 可提供发布日之前的同股日线，填写 `code`、`date`、`volume`（股）、`amount`（元）、`tradestatus`（交易日用字符串 1）和 `adjustflag`（不复权用字符串 3）。缺少近五个有效交易日的成交额会影响回购或增持特征。
{extra}
## 解释结果

各因子按训练均值和标准差标准化，乘系数求和并加上截距，得到包含风险惩罚的效用分。分数不能直接解释为涨幅或盈利概率。通过资格审核且达到门槛的候选，每条新闻取分数最高的三只，`selected` 仅标记研究筛选结果。历史模拟设定为新闻后至少 {rule['entry_minutes']} 个自然分钟、开盘后至少 {rule['open_wait']} 分钟才可下单。工具不模拟成交、费用或账户持仓。

独立包附 `SHA256SUMS.txt`。下载完整项目源码后，可在根目录运行 `python scripts/build_v5_release.py strategy-a-v5.zip` 重建独立包。源码版直接输入因子只需标准库，直接运行新闻模式需要先安装根目录的项目依赖。
'''.encode('utf-8')


def _entries(model_path):
    data = model_path.read_bytes()
    model = json.loads(data)
    profile = _read(v4.MODEL / 'scoring_config.json')
    names = {**profile['features']['factors'], **V4_NAMES, **OPEN_NAMES}
    _check(model, names)
    opening = [k for k in model['features'] if k in OPEN_NAMES]
    news = _read(v4.MODEL / 'example_news.json')
    if opening:
        demo = {'open_gap': .02, 'open_return': 10.25 / 10.2 - 1, 'open_drawdown': 10.25 / 10.3 - 1,
                'open_vwap_return': 10.25 / 10.23 - 1, 'open_range': .2 / 10.2, 'open_missing': 0.}
        news['opening'] = {'demo-1': {'sz.000000': {k: demo[k] for k in opening}}}
    files = {'model.json': data, 'score.py': _scorer(sha256(data).hexdigest(), opening),
             'feature_names.json': _json({k: names[k] for k in model['features']}),
             'scoring_config.json': _json(profile), 'example_news.json': _json(news),
             'src/ashare_event/__init__.py': b''}
    for name in (*v4.DEFINITIONS, 'v4_factors'):
        files['src/ashare_event/' + name + '.py'] = v4.subset(name).encode('utf-8')
    # Generate the direct-input fixture using the actual isolated release parser.
    # It must score identically, even without site packages or the project on PATH.
    with TemporaryDirectory() as tmp:
        stage = Path(tmp)
        for name, data in files.items():
            (stage / name).parent.mkdir(exist_ok=True, parents=True)
            (stage / name).write_bytes(data)

        def run(kind):
            filename = 'result-' + kind + '.json'
            subprocess.run([sys.executable, '-B', '-I', '-S', 'score.py', 'example_' + kind + '.json',
                            '--features', '--output', filename], cwd=stage, check=True)
            return _read(stage / filename)['events']

        parsed = run('news')
        example = parsed[0]['candidates'][0]
        events = [{'id': e['id'], 'candidates': [{k: c[k] for k in ('code', 'name', 'eligible', 'features')}
                                                for c in e['candidates']]} for e in parsed]
        files['example_features.json'] = _json({'events': events})
        (stage / 'example_features.json').write_bytes(files['example_features.json'])
        if run('features') != parsed:
            raise ValueError('Standalone scoring methods disagree')
    files['README.md'] = _guide(model, opening, example)
    if model.get('evaluation_status') == 'awaiting_new_holdout':
        files['score.py'] = files['score.py'].replace(
            b"'model': 'strategy-a-v5'", b"'model': 'strategy-a-v5-next', 'independently_tested': False")
        guide = files['README.md'].decode('utf-8').replace('strategy-a-v5','strategy-a-v5-next')
        guide = guide.replace('# 策略 A V5 离线研究模型',
                              '# 策略 A V5 追加重训版\n\n本版已将原检验期的成熟标签纳入训练，尚未独立检验。')
        guide = guide.replace('strategy-a-v5-next.zip` 重建', 'strategy-a-v5-next.zip --directory models/v5-next` 重建')
        files['README.md'] = guide.encode('utf-8')
    return files


def build(destination, model=None, directory=MODEL):
    """Create a new ZIP. Only an explicit model input publishes the repository files."""
    destination, directory = Path(destination), Path(directory)
    if destination.exists():
        raise FileExistsError(destination)
    files = _entries(Path(model) if model else directory / 'model.json')
    if model:
        public = {k: files[k] for k in v4.FILES}
        public['.gitattributes'] = b'* text eol=lf\nmodel.json -text whitespace=cr-at-eol\n'
        for name, data in public.items():
            path = directory / name
            if path.exists() and path.read_bytes() != data:
                raise FileExistsError('Refusing to replace a different release file: ' + str(path))
        directory.mkdir(parents=True, exist_ok=True)
        for name, data in public.items():
            if not (directory / name).exists():
                with (directory / name).open('xb') as fp:
                    fp.write(data)
    files['SHA256SUMS.txt'] = ''.join(f'{sha256(data).hexdigest()}  {name}\n'
                                      for name, data in sorted(files.items())).encode('utf-8')
    name_prefix = ('strategy-a-v5-next/' if json.loads(files['model.json']).get('evaluation_status')
                   else 'strategy-a-v5/')
    with ZipFile(destination, 'x') as archive:
        for name, data in sorted(files.items()):
            archive.writestr(ZipInfo(name_prefix + name), data, compress_type=ZIP_DEFLATED)
    return sha256(destination.read_bytes()).hexdigest()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--model', type=Path, help='Publish a reviewed V5 model to --directory and build the ZIP.')
    parser.add_argument('--directory', type=Path, default=MODEL, help='Repository model directory.')
    args = parser.parse_args()
    print(build(args.output, args.model, args.directory))
