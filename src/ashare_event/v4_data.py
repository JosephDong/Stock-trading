"""Point-in-time mapping and price acquisition for the fourth news experiment."""
import argparse
import re
from collections import defaultdict
from datetime import timedelta

from .common import ROOT, parse_time, read_json, write_json
from .cycle_market import SplitMarketClient, covered_samples, load_calendar, price_windows, load_price_data
from .incremental_cycle import fingerprint
from .strategy_a_v2 import pair_features
from .v4_news import load_news

POOL = ROOT / 'data/batches/v4_pool'
EXTRA = ROOT / 'data/batches/v4_forward'
RUN = ROOT / 'runs/20261219-v4'
CFG = ROOT / 'configs/research_v4.json'
V3 = ROOT / 'runs/20261212-a-v3-reviewed/model.json'


def limits(split):
    cfg = read_json(CFG)
    if split == 'forward':
        return parse_time(cfg['extra_start']), parse_time(cfg['extra_end_exclusive'])
    bounds = [read_json(ROOT / 'configs/default.json')['start'], cfg['validation_start'],
              cfg['test_start'], cfg['end_exclusive']]
    k = ('train', 'validation', 'holdout').index(split)
    return parse_time(bounds[k]), parse_time(bounds[k+1])


def map_event(row, base, feature_config, edges):
    """Retain explicit positive developments. Never infer an issuer from a theme alone."""
    title, full = row['title'], row['title'] + ' ' + row['content']
    if not row['historical_text_safe'] or any(w in full[:140] for w in base['excluded_news_terms']):
        return []
    if re.search(r'早间公告|晚间公告|公告速递|机构调研纪要|异动快报|盘后公告|公告精选|公告一览|交易提示', title):
        return []
    matches = {r['code']: r for r in row['issuer_matches']}
    for edge in edges:
        if (parse_time(edge['known_from']) <= parse_time(row['published_at']) and
                any(t in full for t in edge['subjects']) and any(t in full for t in edge['products'])):
            matches.setdefault(edge['code'], {**edge, 'indirect': True})
    result = []
    for code, candidate in matches.items():
        name = candidate['name']
        if parse_time(candidate['known_from']) > parse_time(row['published_at']):
            raise ValueError('Forward issuer name')
        if any(v in title for v in base.get('distinct_entities', {}).get(code, [])):
            continue
        if name in base['ambiguous_company_names'] and not re.search(re.escape(name) + '[：:]', title):
            continue
        info = pair_features(row, candidate, feature_config, 1 - row['novelty_similarity'])
        f = info['features']
        legacy = bool(info['eligible'] and row['whitelist_eligible'])
        actor = bool(re.search(r'^' + re.escape(name) + r'[：:， ]', title))
        earnings = bool(re.search(r'净利(?:润)?[^。；]{0,15}(?:增长|增幅|预增|同比增|同比上升|扭亏)|扭亏为盈', title))
        acquisition = bool(re.search(r'(?:回购|增持).{0,18}(?:股|万元|亿元)|(?:万元|亿元).{0,14}(?:回购|增持)', title))
        alternative = (actor and (earnings or acquisition) and
                       not any(f[n] for n in ('negated','limited_impact','identity_mismatch')))
        negative = bool(re.search(r'减持|下滑|预降|预减|亏损|同比下降|同比减少|同比降|同比下滑|增持评级|未回购|未增持|停止|下调|被动稀释|不及预期|拟终止|回购注销|解除限售|下降超|不涉及', title))
        eligible = bool((info['eligible'] or alternative) and not negative and (actor or
                       candidate.get('indirect') or re.search(re.escape(name)+r'.{0,7}(公告|中标|签订|发布|获批|增持|回购|预增)', title)))
        if not (eligible or legacy):
            continue
        result.append({'code': code, 'name': name, 'known_from': candidate['known_from'],
                       'features': f, 'role': info['role'], 'expert_score': info['expert_score'],
                       'eligible': eligible, 'v3_eligible': legacy,
                       'route': 'direct' if not candidate.get('indirect') else 'dated_relation'})
    return result


def selection(split, pool=POOL):
    base = read_json(ROOT / 'configs/default.json')
    v3 = read_json(V3)['feature_config']
    edges = read_json(ROOT / 'runs/20261210-215347/relations_snapshot.json')['edges']
    lower, upper = limits(split)
    events, audit = [], []
    for row in load_news(pool):
        if row['split'] != split:
            continue
        if not lower <= parse_time(row['published_at']) < upper:
            raise ValueError('News assigned to incorrect partition')
        reason = 'mapped'
        if split != 'train' and row['prior_status'] != 'unseen':
            reason = 'previously_screened'
        candidates = map_event(row, base, v3, edges) if reason == 'mapped' else []
        if reason == 'mapped' and not candidates:
            reason = 'no_positive_mapping'
        audit.append({'id': row['id'], 'reason': reason, 'prior_status': row['prior_status'],
                      'codes': [c['code'] for c in candidates]})
        if candidates:
            events.append({**row, 'candidates': candidates, 'probability': 1.0})
    return events, audit


class V4Client(SplitMarketClient):
    adjust_on_open = True

    def __init__(self, end_exclusive, cache_manifest=None):
        super().__init__(end_exclusive, cache_manifest)
        self.past = defaultdict(dict)

    def daily(self, code, start, end, adjustflag='3'):
        if adjustflag == '3':
            start = start - timedelta(days=35)
        data = super().daily(code, start, end, adjustflag)
        if adjustflag == '3':
            self.past[code].update({d['date']: d for d in data})
        return data


def calendar_for(split, client, execution):
    if split == 'forward':
        return load_calendar(client, parse_time('2025-12-01'), parse_time('2026-06-30'))
    return load_calendar(client, parse_time(execution['start']) - timedelta(days=12),
                         parse_time(read_json(CFG)['end_exclusive']) + timedelta(days=25))


def prefetch(split, pool=POOL, out=RUN):
    if split in ('holdout','forward') and not (out / 'freeze.json').exists():
        raise PermissionError('Freeze model and rule before requesting test prices')
    if split in ('holdout','forward'):
        from .v4_pipeline import verify
        verify(out)
    rows, audit = selection(split, pool)
    print(split, len(audit), 'articles', len(rows), 'events',
          sum(c['eligible'] for r in rows for c in r['candidates']), 'V4 pairs', flush=True)
    _, upper = limits(split)
    execution = read_json(ROOT / 'configs/default.json')
    client = V4Client(upper)
    path = out / ('market_' + split + '.json')
    if path.exists():
        existing = read_json(path)
        if existing['selection'] != audit or existing['corpus'] != fingerprint(pool / 'news.jsonl'):
            raise ValueError('Selection changed, use a new output directory')
        if not existing['errors']:
            return
    try:
        calendar_for(split, client, execution)
        requests = list(price_windows(rows, upper, 18))
        errors = []
        for i, (code, start, end, _) in enumerate(requests, 1):
            try:
                load_price_data(client, code, start, end)
            except PermissionError:
                raise
            except (RuntimeError, ValueError, OSError) as exc:
                errors.append({'code': code, 'from': start.isoformat(), 'error': str(exc)})
                if len(errors) >= 6:
                    raise
            if i % 100 == 0 or i == len(requests):
                print(split, i, '/', len(requests), 'windows, errors', len(errors), flush=True)
        write_json(path, {'corpus': fingerprint(pool / 'news.jsonl'), 'selection': audit, 'errors': errors,
                          'files': {str(p.relative_to(ROOT)): fingerprint(p) for p in sorted(client.used_files)
                                    if p.is_file()}})
    finally:
        client.close()


def partition(split, out=RUN, pool=POOL):
    from .v4_factors import v4_features

    if split in ('holdout','forward') and not (out / 'freeze.json').exists():
        raise PermissionError('Test access requires a freeze')
    if split in ('holdout','forward'):
        from .v4_pipeline import verify
        verify(out)
    if split == 'forward':
        pool = EXTRA
    rows, audit = selection(split, pool)
    original = read_json(out / ('market_' + split + '.json'))
    if original['selection'] != audit or original['corpus'] != fingerprint(pool / 'news.jsonl'):
        raise ValueError('Market provenance mismatch')
    if original['errors']:
        raise ValueError('Resolve incomplete market requests before replay')
    left, right = limits(split)
    base = read_json(ROOT / 'configs/default.json')
    client = V4Client(right, original['files'])
    try:
        calendar = calendar_for(split, client, base)
        samples, coverage = covered_samples(rows, client, calendar, right, {**base, 'market_buffer_days': 18})
    finally:
        client.close()
    history, events = defaultdict(list), {e['id']: e for e in rows}
    for article in load_news(pool):
        when = parse_time(article['published_at'])
        if when >= right:
            break
        if article['id'] in events:
            for c in events[article['id']]['candidates']:
                code = c['code']
                daily = client.past[code]
                past = [daily[d] for d in sorted(daily) if
                        (when - timedelta(days=45)).date().isoformat() <= d < when.date().isoformat()]
                previous = [r for r in history[code] if parse_time(r['published_at']) < when]
                c['features'].update(v4_features(article, c, past, previous))
                c['last_input_day'] = past[-1]['date'] if past else None
        for issuer in article['issuer_matches']:
            history[issuer['code']].append(article)
    write_json(out / ('coverage_' + split + '.json'), coverage)
    available = {(s['news']['id'], s['candidate']['code']): s for s in samples}
    return rows, available, calendar, left, right


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('split', choices=['train','validation','holdout'])
    p.add_argument('--warm-cache', action='store_true')
    args = p.parse_args()
    if args.warm_cache and args.split == 'train':
        prefetch('train', POOL.with_name('v4_history'), RUN / 'warmup')
    elif not args.warm_cache:
        prefetch(args.split)
