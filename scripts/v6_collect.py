"""Collect a separately scheduled, retrospective CLS supplement. No price queries."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path
from unittest.mock import patch

from ashare_event import market, news
from ashare_event.common import CHINA, ROOT, log_event, parse_time, read_json, write_json
from ashare_event.v4_news import (WINDOW, SnapshotIndex, _Recent, _write_lines,
                                  load_news, prior_exposure, sha)
from scripts.v5_collect import CONFIG, PREFIX, _hashes, _page

RAW = ROOT / 'data/raw/v6_bulletins'
BATCH = ROOT / 'data/batches/v6_extra'
PLAN = BATCH / 'schedule.json'
FIRST, LAST = '2024-01-02', '2026-11-30'
ANCHORS = ('10:45:00', '14:05:00', '16:45:00', '18:00:00', '19:45:00', '21:15:00')
SNAPSHOTS = ('2023-12-08', '2024-07-01', '2025-01-02', '2025-07-01',
             '2025-12-31', '2026-04-01', '2026-06-18', '2026-09-30')
CALENDARS = ('2023-11-28_2026-01-20', '2025-12-01_2026-06-30', '2026-06-01_2026-12-18')
SPLITS = (('2025-02-21', 'train'), ('2025-09-15', 'validation'),
          ('2026-01-01', 'holdout'), ('2026-06-22', 'forward'))
PAGE_SIZE = 50
LAG = timedelta(minutes=180)
OLD_RAW = ('news', 'v4_bulletins', 'v4_forward', 'v5_bulletins')


def _failure(_, **details):
    log_event(RAW / 'failures.jsonl', **details)


def _reference():
    client = market.MarketClient()
    calendar, universe = {}, []
    try:
        for key in CALENDARS:
            start, end = key.split('_')
            data = client.cached('calendar', key, 'query_trade_dates', start_date=start, end_date=end)
            for row in data:
                d, flag = row['calendar_date'], row['is_trading_day']
                if flag not in ('0', '1') or calendar.setdefault(d, flag) != flag:
                    raise ValueError('Calendar conflict at ' + d)
        first, last = parse_time(FIRST), parse_time(LAST)
        dates = [(first + timedelta(days=i)).date().isoformat() for i in range((last-first).days+1)]
        days = [d for d in dates if calendar[d] == '1']
        if days[0] != FIRST or days[-1] != LAST:
            raise ValueError('Missing calendar boundary')
        for d in SNAPSHOTS:
            if calendar[d] != '1':
                raise ValueError('Snapshot on non-trading day ' + d)
            data = client.cached('universe', d, 'query_all_stock', day=d)
            known = (parse_time(d) + timedelta(days=1)).isoformat()
            issuers = [dict(code=r['code'], name=r['code_name'], known_from=known)
                       for r in data if r['code'].startswith(PREFIX)]
            if (len(issuers) < 5000 or len({r['code'] for r in issuers}) != len(issuers)
                    or not all(r['name'] for r in issuers)):
                raise ValueError('Incomplete issuer snapshot ' + d)
            universe.extend(issuers)
    finally:
        client.close()
    return days, universe, sorted(client.used_files)


def schedule(days):
    """One anchor per session, balanced within each six-session calendar block."""
    if days != sorted(set(days)):
        raise ValueError('Expected unique increasing trading days')
    times = {}
    for start in range(0, len(days), len(ANCHORS)):
        block = days[start:start+len(ANCHORS)]
        order = sorted(block, key=lambda d: hashlib.sha256(d.encode('ascii')).digest())
        for d, clock in zip(order, ANCHORS):
            times[d] = parse_time(d + 'T' + clock).isoformat()
    return [times[d] for d in days]


def _path(moment):
    return RAW / ('%d_%d.json' % (int(parse_time(moment).timestamp()), PAGE_SIZE))


def _freeze(days, sources):
    times = schedule(days)
    old = {p.name for name in OLD_RAW for p in (ROOT / 'data/raw' / name).glob('*.json')}
    if any(_path(t).name in old for t in times):
        raise ValueError('Existing CLS page collision')
    plan = dict(first=FIRST, last=LAST, page_size=PAGE_SIZE, sessions=days, schedule=times,
                anchors=list(ANCHORS), assignment='Rank ISO date SHA-256 within blocks of six sessions',
                probe=[times[0], times[len(times)//2], times[-1]], snapshots=list(SNAPSHOTS),
                maximum_anchor_lag_minutes=LAG.total_seconds()/60, split_end_exclusive=dict(
                    [(name, d) for d, name in SPLITS] + [('repeat', '2026-12-01')]),
                inputs=_hashes(sources + [CONFIG]))
    if PLAN.exists():
        if read_json(PLAN)['plan'] != plan:
            raise ValueError('Refusing to alter frozen acquisition plan')
    else:
        write_json(PLAN, dict(frozen_at=datetime.now(CHINA).isoformat(), plan=plan))
    return plan


def _fetch(moment, base):
    when = parse_time(moment)
    news.fetch_page(int(when.timestamp()), PAGE_SIZE, base, cache_dir=RAW)
    return _page(read_json(_path(moment)), when, PAGE_SIZE)


def collect(probe_only=False):
    with patch.object(market, 'log_event', _failure):
        days, universe, sources = _reference()
    plan = _freeze(days, sources)
    base = read_json(CONFIG)
    with patch.object(news, 'log_event', _failure):
        for moment in plan['probe']:
            items = _fetch(moment, base)
            anchor = parse_time(moment)
            valid = sum(bool(i.get('modified_time')) and
                        parse_time(i['ctime']) <= parse_time(i['modified_time']) <= anchor
                        <= parse_time(i['ctime']) + LAG for i in items)
            if not valid:
                raise ValueError('No timely records on probe page ' + moment)
            print('probe', moment, 'page', len(items), 'timely', valid, flush=True)
        if not probe_only:
            for i, moment in enumerate(plan['schedule'], 1):
                _fetch(moment, base)
                if i % 25 == 0 or i == len(days):
                    print('CLS pages', i, '/', len(days), flush=True)
    return plan, universe


OLD_BATCHES = ('v4_history', 'v4_pool', 'v4_forward', 'v5_blind')
EXPOSURE = BATCH / 'prior_exposure.json'
EDGES = ROOT / 'runs/20261210-215347/relations_snapshot.json'


def _prior():
    # The usage log is append-only across experiments. Preserve the exact exclusion
    # set for this one, without depending on later registration of V6 events.
    if not EXPOSURE.exists():
        stores = [ROOT / 'data/used/usage.sqlite', ROOT / 'data/screened/news.sqlite']
        original = _hashes(stores)
        exposure = {k: sorted(v) for k, v in prior_exposure().items()}
        if original != _hashes(stores):
            raise ValueError('Exposure store changed during export')
        write_json(EXPOSURE, dict(exported_at=datetime.now(CHINA).isoformat(),
                                  source_at_export=original, exposure=exposure))
    return read_json(EXPOSURE)['exposure']


def _split(at):
    return next((s for end, s in SPLITS if at.date().isoformat() < end), 'repeat')


def _timing(item, anchor, config):
    at = parse_time(item['ctime'])
    if not item.get('modified_time') or parse_time(item['modified_time']) < at:
        return 'unverified_revision_time'
    edit = parse_time(item['modified_time'])
    if edit > at + timedelta(minutes=config['processing_minutes']):
        return 'late_revision'
    if edit > anchor:
        return 'revision_after_anchor'
    if anchor > at + LAG:
        return 'stale_at_anchor'
    return None


def _archive(base, inputs):
    """Exact exclusion spans all prior archives. Similarity uses past observations only."""
    prior = _prior()
    ids = set(prior['used_ids']) | set(prior['screened_ids'])
    hashes = set(prior['used_hashes']) | set(prior['screened_hashes'])
    legacy = sorted((ROOT / 'data').glob('news*.json')) + sorted((ROOT / 'data/snapshots').glob('news*.json'))
    batches = [BATCH.parent / s for s in OLD_BATCHES]
    pages = sorted((p for folder in OLD_RAW for p in (ROOT / 'data/raw' / folder).glob('*.json')),
                   key=lambda p: (p.name, p.parent.name))
    inputs.update(_hashes([EXPOSURE] + legacy + pages + [
        folder / filename for folder in batches for filename in ('manifest.json', 'news.jsonl')]))
    for source in batches + legacy:
        for r in load_news(source) if source.is_dir() else read_json(source)['news']:
            ids.add(str(r['id']))
            hashes.add(r['content_hash'])
    # Use each previously available report at most once. The page cutoff, not
    # a later fetched_at timestamp, is the observation time in the replay.
    history = {}
    for path in pages:
        anchor = parse_time(int(path.stem.split('_')[0]))
        for item in read_json(path)['response']['data']['roll_data']:
            row = news.normalize(item, base)
            uid = row['id']
            ids.add(uid)
            hashes.add(row['content_hash'])
            if uid not in history and row['content'] and _timing(item, anchor, base) is None:
                history[uid] = (anchor, row)
    return ids, hashes, sorted(history.values(), key=lambda pair: (pair[0], pair[1]['id']))


def _build_rows(pages, universe, base, archive):
    prior_ids, prior_hashes, history = archive
    index, recent = SnapshotIndex(universe), _Recent()
    ids, hashes, events, audit, sources = {}, {}, [], [], []
    cursor = 0
    items = [(parse_time(item['ctime']), str(item['id']), anchor, i, item)
             for anchor, page in pages for i, item in enumerate(page)]
    for at, uid, anchor, i, item in sorted(items, key=lambda value: value[:4]):
        source = dict(id=uid, anchor=anchor.isoformat(), page=_path(anchor).name, index=i)
        group = None
        reason = _timing(item, anchor, base)
        if not FIRST <= at.date().isoformat() <= LAST:
            reason = 'out_of_bounds'
        if reason is None:
            row = news.normalize(item, base)
            h = row['content_hash']
            if not row['content']:
                reason = 'empty'
            elif uid in prior_ids:
                reason = 'archive_id'
            elif h in prior_hashes:
                reason = 'archive_content'
            elif uid in ids:
                reason, group = 'duplicate_id', ids[uid]
            elif h in hashes:
                reason, group = 'duplicate_content', hashes[h]
                ids[uid] = group
            else:
                # No lookahead into other batches. Their 30-day window runs from
                # the first eligible old cutoff strictly before this publication.
                while cursor < len(history) and history[cursor][0] < at:
                    seen, past = history[cursor]
                    recent.observe(dict(past, issuer_matches=index.matches(past),
                                        published_at=seen.isoformat()))
                    cursor += 1
                row['issuer_matches'] = index.matches(row)
                group, similarity = recent.observe(row)
                ids[uid] = hashes[h] = group
                if group == uid:
                    row.update(event_group=uid, novelty_similarity=round(similarity, 8),
                               prior_status='unseen', split=_split(at),
                               whitelist_eligible=news.whitelisted(row['title'] + ' ' + row['content'], base))
                    events.append(row)
                    sources.append(source)
                    continue
                reason = 'near_duplicate'
        audit.append(dict(source, published_at=at.isoformat(), reason=reason, event_group=group))
    return events, audit, sources


def _screen(events, base, inputs):
    from ashare_event.v4_data import V3, map_event
    inputs.update(_hashes([EDGES, V3]))
    config, edges = read_json(V3)['feature_config'], read_json(EDGES)['edges']
    result = []
    for row in events:
        candidates = map_event(row, base, config, edges)
        codes = [c['code'] for c in candidates if c['eligible']]
        result.append(dict(id=row['id'], split=row['split'], mapped=bool(candidates),
                           eligible=bool(codes), codes=codes,
                           reason='eligible' if codes else 'legacy_only' if candidates else 'no_positive_mapping'))
    return result


def _counts(events, audit, screening):
    return dict(retained=len(events), reasons=dict(Counter(r['reason'] for r in audit)),
                by_split=dict(Counter(r['split'] for r in events)),
                screening_reasons=dict(Counter(r['reason'] for r in screening)),
                mapped_by_split=dict(Counter(r['split'] for r in screening if r['mapped'])),
                eligible_by_split=dict(Counter(r['split'] for r in screening if r['eligible'])),
                eligible_pairs=sum(len(r['codes']) for r in screening),
                counts_by_month=dict(Counter(r['published_at'][:7] for r in events)),
                sampled_days=len({r['published_at'][:10] for r in events}),
                matches=sum(bool(r['issuer_matches']) for r in events))


def _lines(name):
    with (BATCH / (name + '.jsonl')).open(encoding='utf8') as f:
        return [json.loads(line) for line in f]


def _save(name, records):
    path = BATCH / (name + '.jsonl')
    if path.exists():
        if _lines(name) != records:
            raise ValueError('Existing V6 output differs: ' + name)
    else:
        temp = path.with_suffix('.' + str(time.time_ns()) + '.tmp')
        _write_lines(temp, records)
        temp.rename(path)
    return sha(path)


def _check(events, audit, sources, screening, plan, base):
    if not events or not len(events) == len(sources) == len(screening):
        raise ValueError('Incomplete V6 news batch')
    if (len({r['id'] for r in events}) != len(events)
            or len({r['content_hash'] for r in events}) != len(events)):
        raise ValueError('Duplicate V6 news')
    keys = {(m, i) for m in plan['schedule'] for i in range(PAGE_SIZE)}
    for r in sources + audit:
        key = (r['anchor'], r['index'])
        if key not in keys or r['page'] != _path(r['anchor']).name:
            raise ValueError('Invalid or repeated source position')
        keys.remove(key)
    if keys:
        raise ValueError('Missing source positions')
    last = None
    for r, src, decision in zip(events, sources, screening):
        at, edit, anchor = map(parse_time, (r['published_at'], r['modified_at'], src['anchor']))
        if (not r['id'] == src['id'] == decision['id'] == r['event_group']
                or not FIRST <= at.date().isoformat() <= LAST
                or not r['split'] == decision['split'] == _split(at)
                or not r['historical_text_safe'] or r['prior_status'] != 'unseen'
                or not at <= edit <= anchor <= at + LAG
                or edit > at + timedelta(minutes=base['processing_minutes'])
                or any(parse_time(i['known_from']) > at for i in r['issuer_matches'])
                or (last and at < last)):
            raise ValueError('V6 provenance, split or timing violation')
        last = at


def _check_hashes(inputs):
    for filename, expected in inputs.items():
        if sha(ROOT / filename) != expected:
            raise ValueError('Altered V6 input: ' + filename)


def verify():
    manifest = read_json(BATCH / 'manifest.json')
    _check_hashes(manifest['inputs'])
    _check_hashes(manifest['source_sha256'])
    plan = read_json(PLAN)['plan']
    events = load_news(BATCH)
    for name in ('exclusions', 'provenance', 'screening'):
        if sha(BATCH / (name + '.jsonl')) != manifest[name + '_sha256']:
            raise ValueError('Altered V6 ' + name)
    audit, sources, screening = map(_lines, ('exclusions', 'provenance', 'screening'))
    _check(events, audit, sources, screening, plan, read_json(CONFIG))
    counts = _counts(events, audit, screening)
    if (any(manifest[k] != v for k, v in counts.items()) or manifest['raw'] != len(events) + len(audit)
            or plan['schedule'] != schedule(plan['sessions']) or manifest['schedule'] != plan['schedule']):
        raise ValueError('V6 manifest mismatch')
    return counts


def prepare():
    if (BATCH / 'manifest.json').exists():
        return verify()
    started = time.monotonic()
    base, inputs = read_json(CONFIG), {}
    print('Indexing previously sampled CLS reports', flush=True)
    archive = _archive(base, inputs)
    plan, universe = collect()
    inputs.update(plan['inputs'])
    inputs.update(_hashes([PLAN] + [_path(t) for t in plan['schedule']]))
    pages = [(parse_time(t), _page(read_json(_path(t)), parse_time(t), PAGE_SIZE)) for t in plan['schedule']]
    print('Deduplicating, archive IDs', len(archive[0]), flush=True)
    events, audit, sources = _build_rows(pages, universe, base, archive)
    if any(r['id'] in archive[0] or r['content_hash'] in archive[1] for r in events):
        raise ValueError('Contamination from pre-existing news')
    screening = _screen(events, base, inputs)
    _check(events, audit, sources, screening, plan, base)
    _check_hashes(inputs)
    code = [Path(__file__).resolve(), ROOT / 'scripts/v5_collect.py'] + [
        ROOT / 'src/ashare_event' / (m + '.py') for m in
        ('v4_news', 'v4_data', 'strategy_a_v2', 'news', 'market', 'common')]
    outputs = {name + '_sha256': _save(name, rows) for name, rows in [
        ('news', events), ('exclusions', audit), ('provenance', sources), ('screening', screening)]}
    manifest = dict(
        status='complete', completed=datetime.now(CHINA).isoformat(), first=FIRST, last=LAST,
        sessions=len(plan['sessions']), schedule=plan['schedule'], pages=len(pages), page_size=PAGE_SIZE,
        raw=len(pages) * PAGE_SIZE, raw_ids=len({str(i['id']) for _, page in pages for i in page}),
        source='财联社历史电报，每个交易日按预定时刻取一页，限制为最近180分钟内可见的新闻。',
        caveat='同一历史区间内的补充样本，已排除旧稿及重复正文。覆盖率未知，样本受新闻密度、时段、'
               '旧样本覆盖和修订状态影响，可能存在事后回填。各时间段沿用研究分组，均不构成独立未来盲测。',
        processing_minutes=base['processing_minutes'], maximum_anchor_lag_minutes=LAG.total_seconds()/60,
        revision_rule='Require published <= modified <= min(page cutoff, published + processing time)',
        issuer_source='BaoStock query_all_stock, full replacement from next midnight, no tradeStatus filter',
        issuer_snapshots=list(SNAPSHOTS), issuer_counts=dict(Counter(r['known_from'] for r in universe)),
        archive_ids=len(archive[0]), archive_hashes=len(archive[1]), archive_history=len(archive[2]),
        dedup_window_days=WINDOW.days, split_end_exclusive=plan['split_end_exclusive'],
        dedup='Exclude exact ID or text hash from any earlier archive, including excluded rows. '
              'Old reports enter similarity history at their first verified cutoff strictly before publication. '
              'V6 reports are compared in publication and ID order within a single daily page.',
        screening='map_event with V3 feature_config and dated edges. Eligible excludes V3-only candidates.',
        command='python -m scripts.v6_collect', python=sys.version,
        inputs=inputs, source_sha256=_hashes(code), build_seconds=time.monotonic() - started,
        **_counts(events, audit, screening), **outputs)
    write_json(BATCH / 'manifest.json', manifest)
    return verify()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--probe', action='store_true')
    mode.add_argument('--collect-only', action='store_true')
    mode.add_argument('--verify', action='store_true')
    args = parser.parse_args()
    if args.probe or args.collect_only:
        collect(probe_only=args.probe)
    else:
        print(verify() if args.verify else prepare())
