"""Offline inference for the frozen V4 research model. Never connects to a broker."""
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
MODEL_SHA256 = 'ae259627e6917679c46f2e4861877a55fbfe28b3589198cb2be70c3234f13e24'


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def load_model():
    data = (HERE / 'model.json').read_bytes()
    if hashlib.sha256(data).hexdigest() != MODEL_SHA256:
        raise ValueError('权重文件校验失败，请检查下载版本。')
    return json.loads(data)


def predict(features, model):
    """Use the order and the fitted location/scale supplied with the coefficients."""
    values = []
    for key, center, scale, weight in zip(model['features'], model['mean'], model['scale'], model['weights']):
        v = features.get(key)
        if type(v) not in (int, float) or not math.isfinite(v):
            raise ValueError('缺少有限数值因子 ' + key)
        values.append(((v - center) / scale) * weight)
    utility = model['intercept'] + math.fsum(values)
    if not math.isfinite(utility):
        raise ValueError('无效评分')
    return utility


def from_news(payload):
    """Use the same mapping and factor rules as training, with caller-supplied history."""
    src = HERE / 'src'
    if not src.is_dir():
        src = HERE.parents[1] / 'src'
    if str(src) not in sys.path:
        sys.path.insert(0, str(src))
    from ashare_event.common import parse_time
    from ashare_event.v4_data import map_event
    from ashare_event.v4_factors import v4_features
    from ashare_event.v4_news import prepare_rows

    profile = read(HERE / 'scoring_config.json')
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
    by_code = defaultdict(list)
    for r in payload.get('daily', []):
        by_code[r['code']].append(r)
    for rows in by_code.values():
        rows.sort(key=lambda r: r['date'])
    history = defaultdict(list)
    outputs = []
    for e in news:
        when = parse_time(e['published_at'])
        candidates = map_event(e, base, profile['features'], payload.get('relations', profile['relations']))
        for c in candidates:
            code = c['code']
            daily = [r for r in by_code[code] if (when - timedelta(days=45)).date() <=
                     parse_time(r['date']).date() < when.date()]
            past = [p for p in history[code] if parse_time(p['published_at']) < when]
            c['features'].update(v4_features(e, c, daily, past))
        outputs.append({'id': e['id'], 'candidates': candidates})
        for issuer in e['issuer_matches']:
            history[issuer['code']].append(e)
    return outputs, excluded


def score(payload, include_features=False):
    model = load_model()
    if 'news' in payload and 'events' in payload:
        raise ValueError('新闻与预计算因子只能选一种输入方式。')
    if 'news' in payload:
        events, excluded = from_news(payload)
    else:
        events, excluded = payload['events'], []
    results = []
    for event in events:
        assessed = []
        for c in event['candidates']:
            if type(c['eligible']) is not bool:
                raise ValueError('eligible 必须为布尔值。')
            value = predict(c['features'], model)
            row = {'code': c['code'], 'name': c.get('name'), 'eligible': c['eligible'],
                   'utility': value, 'selected': False}
            if include_features:
                row['features'] = {k: c['features'][k] for k in model['features']}
            assessed.append(row)
        ordered = sorted(assessed, key=lambda r: (-r['utility'],r['code']))
        passing = [r for r in ordered if r['eligible'] and r['utility'] >= model['threshold']]
        for r in passing[:3]:
            r['selected'] = True
        results.append({'id': str(event['id']), 'candidates': ordered})
    return {'model': 'strategy-a-v4-news-180', 'purpose': model['purpose'],
            'validation_action': 'cash', 'trading_enabled': False,
            'threshold': model['threshold'], 'events': results, 'excluded': excluded}


def main():
    parser = argparse.ArgumentParser(description='策略 A V4 离线研究评分，省略输入文件时使用虚构示例。')
    parser.add_argument('input', nargs='?', type=Path, default=HERE / 'example_features.json')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--features', action='store_true', help='打印实际参与评分的各个因子')
    args = parser.parse_args()
    try:
        output = score(read(args.input), args.features)
        rendered = json.dumps(output, ensure_ascii=False, indent=2, allow_nan=False)
        if args.output:
            with args.output.open('x', encoding='utf-8') as fp:
                fp.write(rendered + '\n')
        else:
            print(rendered)
    except (OSError, ValueError, KeyError, TypeError, ImportError, ArithmeticError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
