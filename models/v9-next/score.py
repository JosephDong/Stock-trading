"""V9 research simulation. No feed or order routing."""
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
RELEASE = 'strategy-a-v9-next'
ANCHORS = ('09:59:59', '11:30:00', '13:19:59', '14:50:00')
MODEL_SHA256 = '5c0dbbae470f2d04111a403962d727eb64c52c38f78c8d0727b5e307c7c9f1b0'
PROFILE_SHA256 = '456eabd5b54999d1fdca043536264b2885505f216fa620933df3c4222ea83b29'
if (HERE / 'src').is_dir():
    sys.path.insert(0, str(HERE / 'src'))
else:
    sys.path[:0] = [str(HERE.parents[1]), str(HERE.parents[1] / 'src')]
from ashare_event.common import CHINA, parse_time


def _unique(pairs):
    # The original file is distributed byte-for-byte. Never hide extra data behind duplicate keys.
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError('Duplicate model key')
    return result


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


def validate_anchor(article, source):
    when, edit, at = map(parse_time, [article['published_at'], article['modified_at'], source['anchor']])
    if (source['id'] != article['id'] or article['prior_status'] != 'unseen'
            or not when <= edit <= min(at, when + timedelta(minutes=5))
            or not when.date() == at.date() or at > when + timedelta(minutes=90)):
        raise ValueError('Article not observable at the scheduled cutoff')
    return at


def union(legacy, precision):
    old = {c['code']: c for c in legacy if c['eligible']}
    direct = {c['code']: c for c in precision if c['eligible']}
    rows = []
    for code in sorted(set(old) | set(direct)):
        c = old.get(code) or direct[code]
        evidence = direct.get(code, {})
        if evidence and evidence['name'] != c['name']:
            raise ValueError('Conflicting issuer identity')
        rows.append({**c, 'legacy': code in old, 'precision': code in direct,
                     'evidence_type': evidence.get('evidence'), 'match': evidence.get('intraday_route')})
    return rows


def clocks(published):
    dt = parse_time(published)
    hm = dt.strftime('%H:%M:%S') if dt.weekday() < 5 else ''
    return dict(morning_release=float('09:30:00' <= hm < '11:30:00'),
                lunch_release=float('11:30:00' <= hm < '13:00:00'),
                afternoon_release=float('13:00:00' <= hm < '15:00:00'))


def latency(published, anchor):
    if anchor is None:
        return {'observed_intraday':0.,'observation_lag':0.}
    pub, seen = parse_time(published), parse_time(anchor)
    seconds = (seen-pub).total_seconds()
    if pub.date()!=seen.date() or not 0<=seconds<=5400:
        raise ValueError('Unusable publication/observation interval')
    return {'observed_intraday':1.,'observation_lag':seconds/5400.}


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

    def qualify(article, anchor, args, prior):
        base, factors, edges=args
        legacy=map_event(article,*args)
        precision=map_intraday(article,*args)
        picks={p['code']:p for p in union(legacy,precision)}
        diagnostics=[]
        for issuer in article['issuer_matches']:
            reason,claim=extended(article,issuer)
            if not claim:
                continue
            code=issuer['code']
            group=prior.accept(article['id'],anchor,claim)
            if group!=article['id']:
                reason='retelling'
                picks.pop(code,None)
            elif code not in picks:
                info=pair_features(article,issuer,factors,1-article['novelty_similarity'])
                if any(info['features'][k] for k in ('negated','limited_impact','identity_mismatch','customer_role')):
                    reason='blocked_by_role'
                else:
                    picks[code]=dict(code=code,name=issuer['name'],known_from=issuer['known_from'],
                        role=info['role'],expert_score=info['expert_score'],features=info['features'],
                        eligible=True,v3_eligible=False,route='direct',legacy=False,precision=False,
                        evidence_type=claim['source'],match=reason)
            diagnostics.append(dict(code=code,reason=reason,group=group,claim=claim))
        for c in picks.values():
            c['features'].update(latency(article['published_at'],anchor))
        return [picks[k] for k in sorted(picks)],diagnostics,[c['code'] for c in legacy if c['eligible']]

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


def main():
    parser = argparse.ArgumentParser(description='策略 A V9 离线研究评分，省略输入文件时使用虚构示例。')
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
