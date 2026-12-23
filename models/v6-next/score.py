"""V6 offline historical research. No market feed or brokerage connection."""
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
RELEASE = 'strategy-a-v6-next'
MODEL_SHA256 = '408d0625dcaca8cf63fcb3369b5355a68cba37251c9747dca778acdae67be297'
PROFILE_SHA256 = '456eabd5b54999d1fdca043536264b2885505f216fa620933df3c4222ea83b29'


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def load_model():
    data = (HERE / 'model.json').read_bytes()
    if hashlib.sha256(data).hexdigest() != MODEL_SHA256:
        raise ValueError('权重文件校验失败，请检查下载版本。')
    return json.loads(data)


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


def main():
    parser = argparse.ArgumentParser(description='策略 A V6 离线研究评分，省略输入文件时使用虚构示例。')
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
